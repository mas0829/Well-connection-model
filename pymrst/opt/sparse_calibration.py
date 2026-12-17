"""Sparse regularization, extended aquifer adjoint calibration, and iterative network pruning.

Implements Phase 2 Requirements R3 and R4 non-destructively inside ``pymrst/opt/``:

- :class:`SparseRegularizer`: Differentiable sparsity penalties over edge
  transmissibilities (and optional edge pore volumes) in scaled ``[0, 1]``
  optimization space (``"l1_phys"``, ``"smooth_l1"``, ``"scaled_l1"``, and
  ``"reweighted_l1"``) with exact analytic gradients matching
  ``ModelParameter.unscale``.
- :class:`AquiferCalibrationConfig` & :class:`ExtendedGPSNetCalibrator`:
  Extends :class:`~pymrst.opt.calibration.GPSNetCalibrator` for both legacy
  :class:`~pymrst.network.gpsnet.GPSNet` and :class:`~pymrst.opt.network_topology.DeadEndFreeGPSNet`,
  auto-enabling ``aquifer_pv`` and ``aquifer_trans`` parameters (using the
  canonical ``ModelParameter`` name workaround without editing locked core
  modules), supporting explicit fixed box-limit overrides, and integrating
  :class:`SparseRegularizer` consistently into objective evaluation, history
  logging, and post-calibration verification.
- :class:`PruningConfig`, :class:`SparsePruningResult`, and
  :func:`prune_and_refit_network`: Multi-round sparse calibration + iterative
  threshold pruning + unbiased physical refit preserving fixed Round-0 master
  bounds, prior anchors, relative permeability / fluid warm-starts, and well
  connectivity invariants.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from pymrst.ad.adjoint import ModelParameter, SimulationSetup, add_parameter
from pymrst.ad.fluid import ADIFluid
from pymrst.opt.calibration import CalibrationResult, GPSNetCalibrator, _LineSearchAbort
from pymrst.opt.diagnostics import compute_edge_phase_fluxes
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.history_matching import TikhonovPrior
from pymrst.opt.network_topology import DeadEndFreeGPSNet
from pymrst.opt.relperm import RelPermSpec

ArrayLike = Any

_SPARSE_MODES = ("l1_phys", "smooth_l1", "scaled_l1", "reweighted_l1")
_SCALINGS = ("linear", "log", "exp")


def _default_phys_ref(param: ModelParameter) -> np.ndarray:
    """Compute a positive physical reference scale per parameter from ``param.box_lims``."""
    n_p = int(param.n_param)
    u_mid = np.full(n_p, 0.5, dtype=np.float64)
    ref = np.asarray(param.unscale(u_mid), dtype=np.float64).ravel()
    ref = np.where(np.isfinite(ref) & (ref > 0.0), ref, 1.0)
    return ref


def _resolve_vector(
    val: Optional[ArrayLike], n_p: int, default_val: Union[float, np.ndarray], name: str
) -> np.ndarray:
    """Broadcast scalar or validate 1D vector of length ``n_p``."""
    if val is None:
        if np.ndim(default_val) == 0:
            return np.full(n_p, float(default_val), dtype=np.float64)
        arr = np.asarray(default_val, dtype=np.float64).ravel()
        if arr.size != n_p:
            raise ValueError(f"{name} default length ({arr.size}) != n_param ({n_p}).")
        return arr.copy()
    if np.ndim(val) == 0:
        return np.full(n_p, float(val), dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.size != n_p:
        raise ValueError(f"{name} length ({arr.size}) must match n_param ({n_p}).")
    return arr.copy()


class SparseRegularizer:
    """Sparsity-promoting regularizer over edge transmissibilities and optional pore volumes.

    Supported modes:
    - ``"l1_phys"``: ``lambda * sum_e w_e * (x_e(u_e) / x_ref,e)``
    - ``"smooth_l1"``: ``lambda * sum_e w_e * (sqrt((x_e(u_e) / x_ref,e)^2 + eps^2) - eps)``
    - ``"scaled_l1"``: ``lambda * sum_e w_e * u_e``
    - ``"reweighted_l1"``: ``lambda * sum_e w_e * (x_e(u_e) / x_ref,e)`` with
      ``w_e = 1 / (x_{e,prev} / x_ref,e + eps)``
    """

    def __init__(
        self,
        trans_slice: Optional[slice] = None,
        trans_param: Optional[ModelParameter] = None,
        weight_T: float = 0.0,
        mode: str = "l1_phys",
        pv_slice: Optional[slice] = None,
        pv_param: Optional[ModelParameter] = None,
        weight_pv: float = 0.0,
        *,
        n_params: Optional[int] = None,
        T_ref: Optional[ArrayLike] = None,
        pv_ref: Optional[ArrayLike] = None,
        weights_T: Optional[ArrayLike] = None,
        weights_pv: Optional[ArrayLike] = None,
        prev_T: Optional[ArrayLike] = None,
        prev_pv: Optional[ArrayLike] = None,
        eps: float = 1e-3,
    ) -> None:
        self.mode = str(mode).lower()
        if self.mode not in _SPARSE_MODES:
            raise ValueError(
                f"Unsupported sparse_mode {mode!r}; expected one of {_SPARSE_MODES}."
            )

        self.weight_T = float(weight_T)
        self.weight_pv = float(weight_pv)
        if not np.isfinite(self.weight_T) or self.weight_T < 0.0:
            raise ValueError(f"weight_T must be finite and >= 0, got {weight_T}.")
        if not np.isfinite(self.weight_pv) or self.weight_pv < 0.0:
            raise ValueError(f"weight_pv must be finite and >= 0, got {weight_pv}.")

        self.eps = float(eps)
        if not np.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps}.")

        self.n_params = None if n_params is None else int(n_params)
        if self.n_params is not None and self.n_params < 0:
            raise ValueError(f"n_params must be >= 0, got {n_params}.")

        if self.weight_T > 0.0 and (trans_slice is None or trans_param is None):
            raise ValueError("trans_slice and trans_param must be provided when weight_T > 0.")
        if self.weight_pv > 0.0 and (pv_slice is None or pv_param is None):
            raise ValueError("pv_slice and pv_param must be provided when weight_pv > 0.")

        self.trans_slice = trans_slice
        self.trans_param = trans_param
        self.pv_slice = pv_slice
        self.pv_param = pv_param

        if self.trans_param is not None:
            n_t = int(self.trans_param.n_param)
            self.T_ref = _resolve_vector(
                T_ref, n_t, _default_phys_ref(self.trans_param), "T_ref"
            )
            if np.any(~np.isfinite(self.T_ref)) or np.any(self.T_ref <= 0.0):
                raise ValueError("All T_ref entries must be finite and > 0.")
            if weights_T is not None:
                self.weights_T = _resolve_vector(weights_T, n_t, 1.0, "weights_T")
            elif prev_T is not None:
                prev_arr = _resolve_vector(prev_T, n_t, 1.0, "prev_T")
                if np.any(~np.isfinite(prev_arr)) or np.any(prev_arr < 0.0):
                    raise ValueError("All prev_T entries must be finite and >= 0.")
                self.weights_T = 1.0 / (prev_arr / self.T_ref + self.eps)
            else:
                self.weights_T = np.ones(n_t, dtype=np.float64)
            if np.any(~np.isfinite(self.weights_T)) or np.any(self.weights_T < 0.0):
                raise ValueError("All weights_T entries must be finite and >= 0.")
        else:
            self.T_ref = np.empty(0, dtype=np.float64)
            self.weights_T = np.empty(0, dtype=np.float64)

        if self.pv_param is not None:
            n_pv = int(self.pv_param.n_param)
            self.pv_ref = _resolve_vector(
                pv_ref, n_pv, _default_phys_ref(self.pv_param), "pv_ref"
            )
            if np.any(~np.isfinite(self.pv_ref)) or np.any(self.pv_ref <= 0.0):
                raise ValueError("All pv_ref entries must be finite and > 0.")
            if weights_pv is not None:
                self.weights_pv = _resolve_vector(weights_pv, n_pv, 1.0, "weights_pv")
            elif prev_pv is not None:
                prev_arr = _resolve_vector(prev_pv, n_pv, 1.0, "prev_pv")
                if np.any(~np.isfinite(prev_arr)) or np.any(prev_arr < 0.0):
                    raise ValueError("All prev_pv entries must be finite and >= 0.")
                self.weights_pv = 1.0 / (prev_arr / self.pv_ref + self.eps)
            else:
                self.weights_pv = np.ones(n_pv, dtype=np.float64)
            if np.any(~np.isfinite(self.weights_pv)) or np.any(self.weights_pv < 0.0):
                raise ValueError("All weights_pv entries must be finite and >= 0.")
        else:
            self.pv_ref = np.empty(0, dtype=np.float64)
            self.weights_pv = np.empty(0, dtype=np.float64)

    def _term_value_and_grad(
        self,
        u: np.ndarray,
        param: ModelParameter,
        weight: float,
        ref: np.ndarray,
        edge_weights: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        if weight <= 0.0 or u.size == 0:
            return 0.0, np.zeros(u.size, dtype=np.float64)

        if self.mode == "scaled_l1":
            g_u = weight * edge_weights
            val = float(np.sum(g_u * u))
            return val, g_u

        x_phys = np.asarray(param.unscale(u), dtype=np.float64).ravel()
        r = x_phys / ref

        if self.mode in ("l1_phys", "reweighted_l1"):
            val = float(weight * np.sum(edge_weights * r))
            g_phys = weight * edge_weights / ref
            g_u = np.asarray(param.scale_gradient(g_phys, x_phys), dtype=np.float64).ravel()
            return val, g_u

        # mode == "smooth_l1"
        rad = np.sqrt(r * r + self.eps * self.eps)
        val = float(weight * np.sum(edge_weights * (rad - self.eps)))
        g_phys = weight * edge_weights * (r / (ref * rad))
        g_u = np.asarray(param.scale_gradient(g_phys, x_phys), dtype=np.float64).ravel()
        return val, g_u

    def value_and_grad(self, pvec: ArrayLike) -> Tuple[float, np.ndarray]:
        """Evaluate ``(sparse_loss, grad_sparse)`` in scaled ``[0, 1]`` space."""
        p = np.asarray(pvec, dtype=np.float64).ravel()
        if self.n_params is not None and p.size != self.n_params:
            raise ValueError(f"Expected pvec of size {self.n_params}, got {p.size}.")

        grad = np.zeros(p.size, dtype=np.float64)
        total_val = 0.0

        if self.weight_T > 0.0 and self.trans_slice is not None and self.trans_param is not None:
            u_t = p[self.trans_slice]
            if u_t.size != int(self.trans_param.n_param):
                raise ValueError(
                    f"trans_slice produced size {u_t.size}, expected {self.trans_param.n_param}."
                )
            v_t, g_t = self._term_value_and_grad(
                u_t, self.trans_param, self.weight_T, self.T_ref, self.weights_T
            )
            total_val += v_t
            grad[self.trans_slice] += g_t

        if self.weight_pv > 0.0 and self.pv_slice is not None and self.pv_param is not None:
            u_pv = p[self.pv_slice]
            if u_pv.size != int(self.pv_param.n_param):
                raise ValueError(
                    f"pv_slice produced size {u_pv.size}, expected {self.pv_param.n_param}."
                )
            v_pv, g_pv = self._term_value_and_grad(
                u_pv, self.pv_param, self.weight_pv, self.pv_ref, self.weights_pv
            )
            total_val += v_pv
            grad[self.pv_slice] += g_pv

        return float(total_val), grad


@dataclass
class AquiferCalibrationConfig:
    """Configuration for virtual aquifer parameter calibration (``aquifer_pv``, ``aquifer_trans``)."""

    include_aquifer_pv: bool = True
    include_aquifer_trans: bool = True
    pv_aq_relative_limits: Tuple[float, float] = (0.01, 100.0)
    T_aq_relative_limits: Tuple[float, float] = (1e-4, 100.0)
    pv_aq_scaling: str = "log"
    T_aq_scaling: str = "log"
    lump_aquifer_T: Optional[bool] = None

    def __post_init__(self) -> None:
        self.include_aquifer_pv = bool(self.include_aquifer_pv)
        self.include_aquifer_trans = bool(self.include_aquifer_trans)
        self.pv_aq_scaling = str(self.pv_aq_scaling).lower()
        self.T_aq_scaling = str(self.T_aq_scaling).lower()
        if self.pv_aq_scaling not in _SCALINGS:
            raise ValueError(f"Unsupported pv_aq_scaling {self.pv_aq_scaling!r}.")
        if self.T_aq_scaling not in _SCALINGS:
            raise ValueError(f"Unsupported T_aq_scaling {self.T_aq_scaling!r}.")

        for lname, lim in (
            ("pv_aq_relative_limits", self.pv_aq_relative_limits),
            ("T_aq_relative_limits", self.T_aq_relative_limits),
        ):
            if len(lim) != 2:
                raise ValueError(f"{lname} must be a 2-tuple (lo, hi).")
            lo, hi = float(lim[0]), float(lim[1])
            if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
                raise ValueError(f"{lname} must satisfy 0 < lo < hi, got {lim}.")
        self.pv_aq_relative_limits = (
            float(self.pv_aq_relative_limits[0]),
            float(self.pv_aq_relative_limits[1]),
        )
        self.T_aq_relative_limits = (
            float(self.T_aq_relative_limits[0]),
            float(self.T_aq_relative_limits[1]),
        )
        if self.lump_aquifer_T is not None:
            self.lump_aquifer_T = bool(self.lump_aquifer_T)


class ExtendedGPSNetCalibrator(GPSNetCalibrator):
    """Extended discrete-adjoint calibrator supporting virtual aquifers, sparse regularization, and fixed box bounds."""

    def __init__(
        self,
        gpsnet: Any,
        setup: SimulationSetup,
        objective: Any,
        *,
        relperm_spec: Optional[RelPermSpec] = None,
        base_fluid: Optional[ADIFluid] = None,
        init_relperm_vals: Optional[Any] = None,
        include_pv: bool = True,
        include_wi: bool = True,
        include_trans: bool = True,
        pv_relative_limits: Tuple[float, float] = (0.01, 5.0),
        wi_relative_limits: Tuple[float, float] = (0.001, 20.0),
        t_relative_limits: Tuple[float, float] = (0.001, 100.0),
        pv_scaling: str = "linear",
        wi_scaling: str = "log",
        t_scaling: str = "log",
        pv_box_lims: Optional[ArrayLike] = None,
        t_box_lims: Optional[ArrayLike] = None,
        wi_box_lims: Optional[ArrayLike] = None,
        aquifer_config: Optional[AquiferCalibrationConfig] = None,
        aquifer_pv_box_lims: Optional[ArrayLike] = None,
        aquifer_t_box_lims: Optional[ArrayLike] = None,
        sparse_regularizer: Optional[SparseRegularizer] = None,
        sparse_weight_T: float = 0.0,
        sparse_weight_pv: float = 0.0,
        sparse_mode: str = "l1_phys",
        sparse_eps: float = 1e-3,
        sparse_T_ref: Optional[ArrayLike] = None,
        sparse_pv_ref: Optional[ArrayLike] = None,
        sparse_prev_T: Optional[ArrayLike] = None,
        sparse_prev_pv: Optional[ArrayLike] = None,
        prior: Optional[TikhonovPrior] = None,
        prior_weights: Union[float, Sequence[float], Dict[str, float]] = 0.0,
        prior_pvec: Optional[ArrayLike] = None,
        obj_scale: float = 1.0,
        max_iterations: int = 25,
        max_timestep_cuts: int = 6,
        abort_on_failure: bool = False,
        max_line_search_failures: int = 8,
    ) -> None:
        self.gpsnet = gpsnet
        self.base_setup = setup.copy()
        self.objective = objective
        self.relperm_spec = relperm_spec
        self.base_fluid: ADIFluid = (
            self.base_setup.model.fluid if base_fluid is None else base_fluid
        )

        self.include_pv = bool(include_pv)
        self.include_wi = bool(include_wi)
        self.include_trans = bool(include_trans)

        sw_t = float(sparse_weight_T)
        sw_pv = float(sparse_weight_pv)
        if not np.isfinite(sw_t) or sw_t < 0.0:
            raise ValueError(f"sparse_weight_T must be finite and >= 0, got {sparse_weight_T}.")
        if not np.isfinite(sw_pv) or sw_pv < 0.0:
            raise ValueError(f"sparse_weight_pv must be finite and >= 0, got {sparse_weight_pv}.")
        if sw_t > 0.0 and not self.include_trans:
            raise ValueError("sparse_weight_T > 0 requires include_trans=True.")
        if sw_pv > 0.0 and not self.include_pv:
            raise ValueError("sparse_weight_pv > 0 requires include_pv=True.")
        if sparse_regularizer is not None:
            if sparse_regularizer.weight_T > 0.0 and not self.include_trans:
                raise ValueError("sparse_regularizer with weight_T > 0 requires include_trans=True.")
            if sparse_regularizer.weight_pv > 0.0 and not self.include_pv:
                raise ValueError("sparse_regularizer with weight_pv > 0 requires include_pv=True.")
            if sw_t > 0.0 or sw_pv > 0.0:
                raise ValueError(
                    "Provide either sparse_regularizer or (sparse_weight_T, sparse_weight_pv), not both."
                )

        self.obj_scale = float(obj_scale)
        if not np.isfinite(self.obj_scale) or self.obj_scale <= 0.0:
            raise ValueError(f"obj_scale must be finite and > 0, got {obj_scale}.")

        self.max_iterations = int(max_iterations)
        self.max_timestep_cuts = int(max_timestep_cuts)
        self.abort_on_failure = bool(abort_on_failure)
        self.max_line_search_failures = max(1, int(max_line_search_failures))

        self.cell_edge, self.cell_ix = gpsnet.get_mapping("cells")
        self.face_edge, self.face_ix = gpsnet.get_mapping("faces")

        self.has_aquifer = bool(getattr(gpsnet, "has_aquifer", False))
        if self.has_aquifer:
            self.aquifer_config: Optional[AquiferCalibrationConfig] = (
                AquiferCalibrationConfig() if aquifer_config is None else aquifer_config
            )
            self.aq_cell_lump, self.aq_cell_ix = gpsnet.get_mapping("aquifer_cells")
            self.aq_face_lump, self.aq_face_ix = gpsnet.get_mapping("aquifer_faces")
            if self.aquifer_config.lump_aquifer_T is True and self.aq_face_ix.size > 0:
                self.aq_face_lump = np.zeros(self.aq_face_ix.size, dtype=np.intp)
            elif self.aquifer_config.lump_aquifer_T is False and self.aq_face_ix.size > 0:
                self.aq_face_lump = np.arange(self.aq_face_ix.size, dtype=np.intp)
        else:
            self.aquifer_config = aquifer_config
            self.aq_cell_lump = np.empty(0, dtype=np.intp)
            self.aq_cell_ix = np.empty(0, dtype=np.intp)
            self.aq_face_lump = np.empty(0, dtype=np.intp)
            self.aq_face_ix = np.empty(0, dtype=np.intp)

        self.include_aquifer_pv = bool(
            self.has_aquifer
            and self.aquifer_config is not None
            and self.aquifer_config.include_aquifer_pv
            and self.aq_cell_ix.size > 0
        )
        self.include_aquifer_trans = bool(
            self.has_aquifer
            and self.aquifer_config is not None
            and self.aquifer_config.include_aquifer_trans
            and self.aq_face_ix.size > 0
        )

        if not (
            self.include_pv
            or self.include_wi
            or self.include_trans
            or self.include_aquifer_pv
            or self.include_aquifer_trans
            or self.relperm_spec is not None
        ):
            raise ValueError(
                "At least one parameter group (pv, WI, T, aquifer_pv, aquifer_trans, or relperm_spec) must be active."
            )

        params: List[ModelParameter] = []
        if self.include_pv:
            params = add_parameter(
                params,
                self.base_setup,
                name="porevolume",
                scaling=pv_scaling,
                lumping=self.cell_edge,
                subset=self.cell_ix,
                relative_limits=pv_relative_limits,
                box_lims=pv_box_lims,
            )
        if self.include_wi:
            params = add_parameter(
                params,
                self.base_setup,
                name="conntrans",
                scaling=wi_scaling,
                relative_limits=wi_relative_limits,
                box_lims=wi_box_lims,
            )
        if self.include_trans:
            params = add_parameter(
                params,
                self.base_setup,
                name="transmissibility",
                scaling=t_scaling,
                lumping=self.face_edge,
                subset=self.face_ix,
                relative_limits=t_relative_limits,
                box_lims=t_box_lims,
            )
        if self.include_aquifer_pv:
            assert self.aquifer_config is not None
            p_aq_pv = ModelParameter(
                self.base_setup,
                name="porevolume",
                scaling=self.aquifer_config.pv_aq_scaling,
                lumping=self.aq_cell_lump,
                subset=self.aq_cell_ix,
                relative_limits=self.aquifer_config.pv_aq_relative_limits,
                box_lims=aquifer_pv_box_lims,
            )
            p_aq_pv.name = "aquifer_pv"
            params.append(p_aq_pv)
        if self.include_aquifer_trans:
            assert self.aquifer_config is not None
            p_aq_t = ModelParameter(
                self.base_setup,
                name="transmissibility",
                scaling=self.aquifer_config.T_aq_scaling,
                lumping=self.aq_face_lump,
                subset=self.aq_face_ix,
                relative_limits=self.aquifer_config.T_aq_relative_limits,
                box_lims=aquifer_t_box_lims,
            )
            p_aq_t.name = "aquifer_trans"
            params.append(p_aq_t)

        self.structural_params: List[ModelParameter] = params
        self._param_by_name: Dict[str, ModelParameter] = {
            p.name.lower(): p for p in self.structural_params
        }

        nw = len(self.base_setup.schedule.control[0].W or [])
        for p in self.structural_params:
            if p.name.lower() == "conntrans" and p.n_param != nw:
                raise ValueError(
                    f"ExtendedGPSNetCalibrator expects 1 WI parameter per well (n_param={p.n_param}, nw={nw})."
                )

        # Build group slices & initial scaled parameter vector
        self.group_slices: Dict[str, slice] = {}
        init_parts: List[np.ndarray] = []
        offset = 0
        for p in self.structural_params:
            gname = p.name.lower()
            n_p = int(p.n_param)
            self.group_slices[gname] = slice(offset, offset + n_p)
            p_s = gpsnet.get_scaled_parameter_vector(self.base_setup, [p], connscale=1.0)
            init_parts.append(p_s)
            offset += n_p

        if self.relperm_spec is not None:
            rp_init_phys = (
                self.relperm_spec.get_defaults()
                if init_relperm_vals is None
                else self.relperm_spec._resolve_vals(init_relperm_vals)[1]
            )
            rp_init_scaled = self.relperm_spec.scale(rp_init_phys)
            n_kr = int(self.relperm_spec.n_param)
            self.group_slices["relperm"] = slice(offset, offset + n_kr)
            init_parts.append(rp_init_scaled)
            offset += n_kr

        self.init_pvec: np.ndarray = (
            np.concatenate(init_parts).astype(np.float64)
            if init_parts
            else np.empty(0, dtype=np.float64)
        )
        self.n_params: int = int(self.init_pvec.size)

        # Precompute aquifer face groups matching self.aq_face_lump
        if self.include_aquifer_trans:
            n_aq_t = int(self._param_by_name["aquifer_trans"].n_param)
            self._aq_face_groups: List[np.ndarray] = [
                self.aq_face_ix[self.aq_face_lump == g] for g in range(n_aq_t)
            ]
        else:
            self._aq_face_groups = []

        # Tikhonov prior
        if prior is not None:
            self.prior: Optional[TikhonovPrior] = prior
        elif prior_weights is None:
            self.prior = None
        else:
            p_ref = (
                self.init_pvec.copy()
                if prior_pvec is None
                else np.asarray(prior_pvec, dtype=np.float64).ravel().copy()
            )
            candidate_prior = TikhonovPrior(
                p_ref,
                weights=prior_weights,
                group_slices=self.group_slices,
            )
            self.prior = (
                candidate_prior if np.any(candidate_prior.weights > 0.0) else None
            )

        # Sparse regularizer
        if sparse_regularizer is not None:
            self.sparse_regularizer: Optional[SparseRegularizer] = sparse_regularizer
        elif sw_t > 0.0 or sw_pv > 0.0:
            p_t_obj = self._param_by_name.get("transmissibility")
            p_pv_obj = self._param_by_name.get("porevolume")
            t_ref_use = (
                sparse_T_ref
                if sparse_T_ref is not None
                else (p_t_obj.get_parameter(self.base_setup) if p_t_obj is not None else None)
            )
            pv_ref_use = (
                sparse_pv_ref
                if sparse_pv_ref is not None
                else (p_pv_obj.get_parameter(self.base_setup) if p_pv_obj is not None else None)
            )
            self.sparse_regularizer = SparseRegularizer(
                trans_slice=self.group_slices.get("transmissibility"),
                trans_param=p_t_obj,
                weight_T=sw_t,
                mode=sparse_mode,
                pv_slice=self.group_slices.get("porevolume"),
                pv_param=p_pv_obj,
                weight_pv=sw_pv,
                n_params=self.n_params,
                T_ref=t_ref_use,
                pv_ref=pv_ref_use,
                prev_T=sparse_prev_T,
                prev_pv=sparse_prev_pv,
                eps=sparse_eps,
            )
        else:
            self.sparse_regularizer = None

    def _eval_regularization(
        self, p_clip: np.ndarray
    ) -> Tuple[float, float, float, np.ndarray]:
        """Return ``(total_reg, tikhonov_loss, sparse_loss, grad_reg)``."""
        grad_reg = np.zeros(self.n_params, dtype=np.float64)
        tikhonov_loss = 0.0
        sparse_loss = 0.0

        if self.prior is not None:
            t_val, t_grad = self.prior.value_and_grad(p_clip)
            tikhonov_loss = float(t_val)
            grad_reg += t_grad

        if self.sparse_regularizer is not None:
            s_val, s_grad = self.sparse_regularizer.value_and_grad(p_clip)
            sparse_loss = float(s_val)
            grad_reg += s_grad

        total_reg = float(tikhonov_loss + sparse_loss)
        return total_reg, tikhonov_loss, sparse_loss, grad_reg

    def evaluate_objective_and_grad(
        self,
        pvec: ArrayLike,
        *,
        return_details: bool = False,
    ) -> Any:
        """Evaluate ``(total_misfit, grad_total)`` with aquifer & sparse-regularization support."""
        p_clip = np.clip(np.asarray(pvec, dtype=np.float64).ravel(), 0.0, 1.0)
        setup_work, rp_vals = self.apply_pvec_to_setup(p_clip)
        adapter = FastOilWaterAdapter(setup_work.model)
        n_steps = int(setup_work.schedule.step.val.size)

        well_sols, states, rep = fast_simulate_schedule_ad(
            setup_work.state0,
            setup_work.model,
            setup_work.schedule,
            adapter=adapter,
            max_iterations=self.max_iterations,
            max_timestep_cuts=self.max_timestep_cuts,
        )
        if rep.get("Failure", False) or len(states) != n_steps:
            raise RuntimeError(
                f"Forward simulation failed during calibration (Failure={rep.get('Failure')}, "
                f"steps={len(states)}/{n_steps})."
            )

        data_misfit = self._evaluate_data_misfit(states, setup_work)
        rhs_fn = self._build_rhs_fn(setup_work, adapter.nc)
        relperm_deriv_fn = (
            self.relperm_spec.make_deriv_fn(rp_vals)
            if (self.relperm_spec is not None and rp_vals is not None)
            else None
        )

        # Build unified cell & face groups for edges + optional virtual aquifer
        cell_groups: List[np.ndarray] = []
        if self.include_pv:
            cell_groups.extend(self.gpsnet.graph.cell_ix)
        if self.include_aquifer_pv:
            cell_groups.append(self.aq_cell_ix)
        compute_pv = len(cell_groups) > 0

        face_groups: List[np.ndarray] = []
        if self.include_trans:
            face_groups.extend(self.gpsnet.graph.face_ix)
        if self.include_aquifer_trans:
            face_groups.extend(self._aq_face_groups)
        compute_trans = len(face_groups) > 0

        adj = fast_adjoint_multi_rhs(
            setup_work.state0,
            states,
            setup_work.model,
            setup_work.schedule,
            rhs_fn,
            adapter=adapter,
            compute_edge_trans_grad=compute_trans,
            edge_face_ix=face_groups if compute_trans else None,
            compute_pv_grad=compute_pv,
            cell_ix_lumps=cell_groups if compute_pv else None,
            compute_wi_grad=self.include_wi,
            compute_kr_grad=(self.relperm_spec is not None),
            relperm_deriv_fn=relperm_deriv_fn,
        )

        n_edges = int(self.gpsnet.graph.num_edges)
        grad_data = np.zeros(self.n_params, dtype=np.float64)

        for p in self.structural_params:
            lname = p.name.lower()
            sl = self.group_slices[lname]
            p_phys = p.unscale(p_clip[sl])
            if lname == "porevolume":
                g_phys = adj["dJ_dpv_edge"][:n_edges, 0]
            elif lname == "aquifer_pv":
                pv_off = n_edges if self.include_pv else 0
                g_phys = adj["dJ_dpv_edge"][pv_off:, 0]
            elif lname == "conntrans":
                g_phys = adj["dJ_dwi_well"][:, 0]
            elif lname == "transmissibility":
                dJ_dlnT = adj["dJ_dlnT_edge"][:n_edges, 0]
                g_phys = dJ_dlnT / np.maximum(p_phys, 1e-300)
            elif lname == "aquifer_trans":
                t_off = n_edges if self.include_trans else 0
                dJ_dlnT = adj["dJ_dlnT_edge"][t_off:, 0]
                g_phys = dJ_dlnT / np.maximum(p_phys, 1e-300)
            else:
                raise ValueError(f"Unsupported structural parameter {p.name!r}.")
            grad_data[sl] = p.scale_gradient(g_phys, p_phys)

        if self.relperm_spec is not None:
            assert rp_vals is not None
            sl_kr = self.group_slices["relperm"]
            g_kr_phys = adj["dJ_dtheta_kr"][:, 0]
            grad_data[sl_kr] = self.relperm_spec.scale_gradient(g_kr_phys, rp_vals)

        total_reg, tikhonov_loss, sparse_loss, grad_reg = self._eval_regularization(p_clip)
        total_misfit = float(data_misfit / self.obj_scale + total_reg)
        grad_total = grad_data / self.obj_scale + grad_reg

        if not np.isfinite(total_misfit) or not np.all(np.isfinite(grad_total)):
            raise RuntimeError("Non-finite objective or gradient encountered in adjoint evaluation.")

        if not return_details:
            return total_misfit, grad_total

        return (
            total_misfit,
            grad_total,
            {
                "data_misfit": float(data_misfit),
                "reg_loss": float(total_reg),
                "tikhonov_loss": float(tikhonov_loss),
                "sparse_loss": float(sparse_loss),
                "grad_data": grad_data,
                "grad_reg": grad_reg,
                "states": states,
                "well_sols": well_sols,
                "report": rep,
                "setup": setup_work,
            },
        )

    def _build_parameter_tables(
        self,
        init_pvec: np.ndarray,
        opt_pvec: np.ndarray,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Optional[Dict[str, float]], Optional[Dict[str, float]]]:
        well_names = [str(w.name) for w in (self.base_setup.schedule.control[0].W or [])]
        end_nodes = self.gpsnet.graph.end_nodes
        edge_labels = [
            "Edge_{:02d} ({}->{})".format(i, well_names[int(u)], well_names[int(v)])
            for i, (u, v) in enumerate(end_nodes)
        ]

        aq_spec = getattr(self.gpsnet, "aquifer_spec", None)
        aq_name = str(aq_spec.name) if aq_spec is not None else "AQUIFER"
        aq_targets = np.asarray(
            getattr(self.gpsnet.graph, "aquifer_target_nodes", np.empty(0, dtype=np.intp)),
            dtype=np.intp,
        ).ravel()

        param_units = {
            "porevolume": "m3",
            "conntrans": "m3/(s*Pa)",
            "transmissibility": "m3/(s*Pa)",
            "aquifer_pv": "m3",
            "aquifer_trans": "m3/(s*Pa)",
        }

        param_rows: List[Dict[str, Any]] = []
        param_summary: Dict[str, Dict[str, Any]] = {}

        for p in self.structural_params:
            gkey = p.name.lower()
            sl = self.group_slices[gkey]
            init_vals = p.unscale(init_pvec[sl])
            cal_vals = p.unscale(opt_pvec[sl])
            mults = cal_vals / np.maximum(init_vals, 1e-300)
            box_lo = np.broadcast_to(p.box_lims[:, 0], (p.n_param,)).astype(np.float64)
            box_hi = np.broadcast_to(p.box_lims[:, 1], (p.n_param,)).astype(np.float64)
            mult_lo = box_lo / np.maximum(init_vals, 1e-300)
            mult_hi = box_hi / np.maximum(init_vals, 1e-300)

            if gkey == "conntrans":
                entities = well_names
            elif gkey == "aquifer_pv":
                entities = [aq_name] if p.n_param == 1 else [f"{aq_name}_{i}" for i in range(p.n_param)]
            elif gkey == "aquifer_trans":
                if p.n_param == 1 and aq_targets.size > 1:
                    entities = [f"{aq_name}->ALL"]
                elif aq_targets.size == p.n_param:
                    entities = [f"{aq_name}->{well_names[int(t)]}" for t in aq_targets]
                else:
                    entities = [f"{aq_name}_conn_{i}" for i in range(p.n_param)]
            else:
                entities = edge_labels

            unit_str = param_units.get(gkey, "SI")

            n_at_lo = 0
            n_at_hi = 0
            for idx in range(p.n_param):
                at_lo = bool(abs(cal_vals[idx] - box_lo[idx]) <= 1e-4 * max(abs(box_lo[idx]), 1e-30))
                at_hi = bool(abs(cal_vals[idx] - box_hi[idx]) <= 1e-4 * max(abs(box_hi[idx]), 1e-30))
                if at_lo:
                    n_at_lo += 1
                if at_hi:
                    n_at_hi += 1
                param_rows.append(
                    {
                        "param_group": gkey,
                        "index": idx,
                        "entity": entities[idx],
                        "unit": unit_str,
                        "init_value": float(init_vals[idx]),
                        "cal_value": float(cal_vals[idx]),
                        "multiplier": float(mults[idx]),
                        "box_lo": float(box_lo[idx]),
                        "box_hi": float(box_hi[idx]),
                        "mult_lo": float(mult_lo[idx]),
                        "mult_hi": float(mult_hi[idx]),
                        "at_lower_bound": at_lo,
                        "at_upper_bound": at_hi,
                    }
                )
            param_summary[gkey] = {
                "count": int(p.n_param),
                "unit": unit_str,
                "init_min": float(np.min(init_vals)),
                "init_max": float(np.max(init_vals)),
                "cal_min": float(np.min(cal_vals)),
                "cal_max": float(np.max(cal_vals)),
                "mult_min": float(np.min(mults)),
                "mult_max": float(np.max(mults)),
                "mult_mean": float(np.mean(mults)),
                "mult_median": float(np.median(mults)),
                "n_at_lower": n_at_lo,
                "n_at_upper": n_at_hi,
            }

        init_rp_dict: Optional[Dict[str, float]] = None
        opt_rp_dict: Optional[Dict[str, float]] = None
        if self.relperm_spec is not None:
            sl_kr = self.group_slices["relperm"]
            init_vals = self.relperm_spec.unscale(init_pvec[sl_kr])
            cal_vals = self.relperm_spec.unscale(opt_pvec[sl_kr])
            init_rp_dict = {
                name: float(val)
                for name, val in zip(self.relperm_spec.active_params, init_vals)
            }
            opt_rp_dict = {
                name: float(val)
                for name, val in zip(self.relperm_spec.active_params, cal_vals)
            }
            mults = cal_vals / np.maximum(init_vals, 1e-300)
            box_lo = self.relperm_spec.box_lims[:, 0].astype(np.float64)
            box_hi = self.relperm_spec.box_lims[:, 1].astype(np.float64)
            mult_lo = box_lo / np.maximum(init_vals, 1e-300)
            mult_hi = box_hi / np.maximum(init_vals, 1e-300)

            n_at_lo = 0
            n_at_hi = 0
            for idx, pname in enumerate(self.relperm_spec.active_params):
                unit_str = "fraction" if pname in ("swcr", "sowcr") else "dimensionless"
                at_lo = bool(abs(cal_vals[idx] - box_lo[idx]) <= 1e-4 * max(abs(box_lo[idx]), 1e-30))
                at_hi = bool(abs(cal_vals[idx] - box_hi[idx]) <= 1e-4 * max(abs(box_hi[idx]), 1e-30))
                if at_lo:
                    n_at_lo += 1
                if at_hi:
                    n_at_hi += 1
                param_rows.append(
                    {
                        "param_group": "relperm",
                        "index": idx,
                        "entity": pname,
                        "unit": unit_str,
                        "init_value": float(init_vals[idx]),
                        "cal_value": float(cal_vals[idx]),
                        "multiplier": float(mults[idx]),
                        "box_lo": float(box_lo[idx]),
                        "box_hi": float(box_hi[idx]),
                        "mult_lo": float(mult_lo[idx]),
                        "mult_hi": float(mult_hi[idx]),
                        "at_lower_bound": at_lo,
                        "at_upper_bound": at_hi,
                    }
                )
            param_summary["relperm"] = {
                "count": int(self.relperm_spec.n_param),
                "unit": "mixed",
                "init_min": float(np.min(init_vals)),
                "init_max": float(np.max(init_vals)),
                "cal_min": float(np.min(cal_vals)),
                "cal_max": float(np.max(cal_vals)),
                "mult_min": float(np.min(mults)),
                "mult_max": float(np.max(mults)),
                "mult_mean": float(np.mean(mults)),
                "mult_median": float(np.median(mults)),
                "n_at_lower": n_at_lo,
                "n_at_upper": n_at_hi,
            }

        return param_rows, param_summary, init_rp_dict, opt_rp_dict

    def run(
        self,
        *,
        init_pvec: Optional[ArrayLike] = None,
        maxiter: int = 50,
        maxfun: int = 90,
        ftol: float = 1e-12,
        gtol: float = 1e-6,
        verbose: bool = False,
        step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> CalibrationResult:
        """Run L-BFGS-B calibration and verify post-calibration misfit parity with regularization."""
        p_start = (
            self.init_pvec.copy()
            if init_pvec is None
            else np.clip(np.asarray(init_pvec, dtype=np.float64).ravel().copy(), 0.0, 1.0)
        )
        if p_start.size != self.n_params:
            raise ValueError(f"Expected init_pvec of size {self.n_params}, got {p_start.size}.")

        bounds = [(0.0, 1.0)] * self.n_params
        history_rows: List[Dict[str, Any]] = []
        eval_cache: Dict[bytes, Tuple[float, float, float, float, float, float, float, int, float]] = {}

        state_box: Dict[str, Any] = {
            "eval_count": 0,
            "iter_count": 0,
            "best_pvec": p_start.copy(),
            "best_misfit": float("inf"),
            "best_data_misfit": float("inf"),
            "best_reg_loss": 0.0,
            "best_tikhonov_loss": 0.0,
            "best_sparse_loss": 0.0,
            "init_misfit": None,
            "init_data_misfit": None,
            "init_reg_loss": None,
            "init_tikhonov_loss": None,
            "init_sparse_loss": None,
            "last_eval": None,
            "consecutive_failures": 0,
        }
        t0 = time.time()

        def _obj_wrapped(pv: np.ndarray) -> Tuple[float, np.ndarray]:
            p_raw = np.asarray(pv, dtype=np.float64).ravel().copy()
            p_clip = np.clip(p_raw, 0.0, 1.0)
            state_box["eval_count"] += 1
            ev_idx = int(state_box["eval_count"])
            t_ev0 = time.time()

            try:
                misfit, grad_arr, det = self.evaluate_objective_and_grad(
                    p_clip, return_details=True
                )
            except Exception as exc:
                dt_ev = time.time() - t_ev0
                state_box["consecutive_failures"] += 1
                if (
                    ev_idx == 1
                    or not np.isfinite(state_box["best_misfit"])
                    or self.abort_on_failure
                    or state_box["consecutive_failures"] >= self.max_line_search_failures
                ):
                    raise _LineSearchAbort(str(exc))

                penalty = max(1e6, 100.0 * max(abs(float(state_box["best_misfit"])), 1.0))
                diff_best = p_clip - state_box["best_pvec"]
                norm_d = float(np.linalg.norm(diff_best))
                p_grad = (
                    (100.0 / max(norm_d, 1e-12)) * diff_best
                    if norm_d > 0.0
                    else np.zeros(self.n_params, dtype=np.float64)
                )
                if verbose:
                    print(
                        "[eval {:3d}] FAILED ({}) after {:.2f}s -> returning penalty {:.3e}".format(
                            ev_idx, str(exc), dt_ev, penalty
                        ),
                        flush=True,
                    )
                return float(penalty), p_grad

            state_box["consecutive_failures"] = 0
            dt_ev = time.time() - t_ev0
            cum_s = time.time() - t0
            data_misfit = float(det["data_misfit"])
            reg_loss = float(det["reg_loss"])
            tikhonov_loss = float(det["tikhonov_loss"])
            sparse_loss = float(det["sparse_loss"])
            grad_l2 = float(np.linalg.norm(grad_arr))
            grad_linf = float(np.max(np.abs(grad_arr))) if grad_arr.size > 0 else 0.0

            rec = (
                misfit,
                data_misfit,
                reg_loss,
                tikhonov_loss,
                sparse_loss,
                grad_l2,
                grad_linf,
                ev_idx,
                cum_s,
            )
            eval_cache[p_raw.tobytes()] = rec
            eval_cache[p_clip.tobytes()] = rec
            state_box["last_eval"] = rec

            if state_box["init_misfit"] is None:
                state_box["init_misfit"] = misfit
                state_box["init_data_misfit"] = data_misfit
                state_box["init_reg_loss"] = reg_loss
                state_box["init_tikhonov_loss"] = tikhonov_loss
                state_box["init_sparse_loss"] = sparse_loss

            if misfit < state_box["best_misfit"]:
                state_box["best_misfit"] = misfit
                state_box["best_data_misfit"] = data_misfit
                state_box["best_reg_loss"] = reg_loss
                state_box["best_tikhonov_loss"] = tikhonov_loss
                state_box["best_sparse_loss"] = sparse_loss
                state_box["best_pvec"] = p_clip.copy()

            if ev_idx == 1:
                iter0_row = {
                    "record_type": "iter",
                    "eval_idx": ev_idx,
                    "iter_idx": 0,
                    "misfit": misfit,
                    "data_misfit": data_misfit,
                    "reg_loss": reg_loss,
                    "tikhonov_loss": tikhonov_loss,
                    "sparse_loss": sparse_loss,
                    "grad_l2": grad_l2,
                    "grad_linf": grad_linf,
                    "eval_dt_s": dt_ev,
                    "cumulative_cal_s": cum_s,
                }
                history_rows.append(iter0_row)

            eval_row = {
                "record_type": "eval",
                "eval_idx": ev_idx,
                "iter_idx": int(state_box["iter_count"]),
                "misfit": misfit,
                "data_misfit": data_misfit,
                "reg_loss": reg_loss,
                "tikhonov_loss": tikhonov_loss,
                "sparse_loss": sparse_loss,
                "grad_l2": grad_l2,
                "grad_linf": grad_linf,
                "eval_dt_s": dt_ev,
                "cumulative_cal_s": cum_s,
            }
            history_rows.append(eval_row)
            if step_callback is not None:
                step_callback(eval_row)
            if verbose:
                print(
                    "[eval {:3d}] total={:.6e} data={:.6e} reg={:.3e} (sp={:.3e}) |g|_2={:.3e} dt={:.2f}s".format(
                        ev_idx, misfit, data_misfit, reg_loss, sparse_loss, grad_l2, dt_ev
                    ),
                    flush=True,
                )
            return float(misfit), grad_arr

        def _callback_fn(xk: np.ndarray) -> None:
            state_box["iter_count"] += 1
            it_idx = int(state_box["iter_count"])
            xk_raw = np.asarray(xk, dtype=np.float64).ravel()
            xk_clip = np.clip(xk_raw, 0.0, 1.0)
            cached = eval_cache.get(xk_raw.tobytes())
            if cached is None:
                cached = eval_cache.get(xk_clip.tobytes())
            if cached is None:
                cached = state_box["last_eval"]

            cum_s = time.time() - t0
            if cached is not None:
                (
                    misfit,
                    data_misfit,
                    reg_loss,
                    tikhonov_loss,
                    sparse_loss,
                    grad_l2,
                    grad_linf,
                    ev_idx,
                    _,
                ) = cached
            else:
                misfit = float(state_box["best_misfit"])
                data_misfit = float(state_box["best_data_misfit"])
                reg_loss = float(state_box["best_reg_loss"])
                tikhonov_loss = float(state_box["best_tikhonov_loss"])
                sparse_loss = float(state_box["best_sparse_loss"])
                grad_l2 = float("nan")
                grad_linf = float("nan")
                ev_idx = int(state_box["eval_count"])

            iter_row = {
                "record_type": "iter",
                "eval_idx": ev_idx,
                "iter_idx": it_idx,
                "misfit": misfit,
                "data_misfit": data_misfit,
                "reg_loss": reg_loss,
                "tikhonov_loss": tikhonov_loss,
                "sparse_loss": sparse_loss,
                "grad_l2": grad_l2,
                "grad_linf": grad_linf,
                "eval_dt_s": 0.0,
                "cumulative_cal_s": cum_s,
            }
            history_rows.append(iter_row)
            if step_callback is not None:
                step_callback(iter_row)
            if verbose:
                print(
                    "[iter {:3d}] eval={} total={:.6e} data={:.6e} sp={:.3e} |g|_2={:.3e} cum={:.2f}s".format(
                        it_idx, ev_idx, misfit, data_misfit, sparse_loss, grad_l2, cum_s
                    ),
                    flush=True,
                )

        line_search_aborted = False
        termination_reason = ""
        lbfgs_success = True
        try:
            res = minimize(
                _obj_wrapped,
                p_start,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                callback=_callback_fn,
                options={
                    "maxiter": int(maxiter),
                    "maxfun": int(maxfun),
                    "ftol": float(ftol),
                    "gtol": float(gtol),
                },
            )
            msg = (
                res.message.decode("utf-8", errors="replace")
                if isinstance(res.message, bytes)
                else str(res.message)
            )
            termination_reason = f"L-BFGS-B completed: {msg}"
            lbfgs_success = bool(res.success)
        except _LineSearchAbort as exc:
            line_search_aborted = True
            lbfgs_success = False
            termination_reason = f"LineSearchAbort (fallback to best_pvec): {exc}"
            if verbose:
                print(f"[ExtendedCalibrator] {termination_reason}", flush=True)

        elapsed_s = time.time() - t0

        opt_pvec = state_box["best_pvec"].copy()
        misfit_opt = float(state_box["best_misfit"])
        data_misfit_opt = float(state_box["best_data_misfit"])
        reg_loss_opt = float(state_box["best_reg_loss"])

        if not np.isfinite(misfit_opt):
            raise RuntimeError(
                f"Calibration failed to obtain any converged evaluation: {termination_reason}"
            )

        misfit_init = float(state_box["init_misfit"])
        data_misfit_init = float(state_box["init_data_misfit"])
        reg_loss_init = float(state_box["init_reg_loss"])

        # Post-calibration forward verification using unified regularization
        opt_setup, _ = self.apply_pvec_to_setup(opt_pvec)
        opt_adapter = FastOilWaterAdapter(opt_setup.model)
        opt_well_sols, opt_states, opt_rep = fast_simulate_schedule_ad(
            opt_setup.state0,
            opt_setup.model,
            opt_setup.schedule,
            adapter=opt_adapter,
            max_iterations=self.max_iterations,
            max_timestep_cuts=self.max_timestep_cuts,
        )
        n_steps = int(opt_setup.schedule.step.val.size)
        if opt_rep.get("Failure", False) or len(opt_states) != n_steps:
            raise RuntimeError(
                f"Post-calibration forward verification failed (Failure={opt_rep.get('Failure')}, "
                f"steps={len(opt_states)}/{n_steps})."
            )

        data_misfit_recomp = self._evaluate_data_misfit(opt_states, opt_setup)
        reg_recomp, _, _, _ = self._eval_regularization(opt_pvec)
        misfit_recomp = float(data_misfit_recomp / self.obj_scale + reg_recomp)
        recomp_diff = abs(misfit_recomp - misfit_opt)

        opt_rep["sparse_loss_init"] = float(state_box["init_sparse_loss"])
        opt_rep["sparse_loss_opt"] = float(state_box["best_sparse_loss"])
        opt_rep["tikhonov_loss_init"] = float(state_box["init_tikhonov_loss"])
        opt_rep["tikhonov_loss_opt"] = float(state_box["best_tikhonov_loss"])

        rel_drop_pct = 100.0 * (misfit_init - misfit_opt) / max(abs(misfit_init), 1e-30)
        data_rel_drop_pct = (
            100.0
            * (data_misfit_init - data_misfit_opt)
            / max(abs(data_misfit_init), 1e-30)
        )

        param_rows, param_summary, init_rp_dict, opt_rp_dict = self._build_parameter_tables(
            p_start, opt_pvec
        )

        overall_success = (not bool(opt_rep.get("Failure", False))) and (
            lbfgs_success or misfit_opt <= misfit_init
        )

        return CalibrationResult(
            opt_pvec=opt_pvec,
            init_pvec=p_start,
            opt_setup=opt_setup,
            opt_states=opt_states,
            opt_well_sols=opt_well_sols,
            opt_report=opt_rep,
            misfit_init=misfit_init,
            data_misfit_init=data_misfit_init,
            reg_loss_init=reg_loss_init,
            misfit_opt=misfit_opt,
            data_misfit_opt=data_misfit_opt,
            reg_loss_opt=reg_loss_opt,
            misfit_recomputed=misfit_recomp,
            data_misfit_recomputed=float(data_misfit_recomp),
            misfit_recompute_diff=float(recomp_diff),
            rel_drop_pct=float(rel_drop_pct),
            data_rel_drop_pct=float(data_rel_drop_pct),
            n_params=self.n_params,
            n_evals=int(state_box["eval_count"]),
            n_iters=int(state_box["iter_count"]),
            elapsed_s=float(elapsed_s),
            success=bool(overall_success),
            line_search_aborted=line_search_aborted,
            termination_reason=termination_reason,
            group_slices=dict(self.group_slices),
            history_rows=history_rows,
            parameter_rows=param_rows,
            parameter_summary=param_summary,
            opt_relperm_values=opt_rp_dict,
            init_relperm_values=init_rp_dict,
        )


@dataclass
class PruningConfig:
    """Configuration for sparse regularization, iterative edge pruning, and unbiased refit."""

    sparse_weight_T: float = 0.02
    sparse_weight_pv: float = 0.0
    sparse_mode: str = "scaled_l1"
    n_prune_rounds: int = 2
    rel_T_thresh: float = 0.05
    min_T_abs: float = 0.0
    rel_flow_thresh: float = 0.01
    require_both_T_and_flow: bool = False
    max_prune_fraction_per_round: float = 0.6
    preserve_well_connectivity: bool = True
    sparse_maxiter: int = 35
    sparse_maxfun: int = 60
    refit_maxiter: int = 40
    refit_maxfun: int = 75
    reweighted_l1_rounds: bool = False
    eps: float = 1e-3
    ftol: float = 1e-12
    gtol: float = 1e-6

    def __post_init__(self) -> None:
        self.sparse_weight_T = float(self.sparse_weight_T)
        self.sparse_weight_pv = float(self.sparse_weight_pv)
        if not np.isfinite(self.sparse_weight_T) or self.sparse_weight_T < 0.0:
            raise ValueError("PruningConfig.sparse_weight_T must be finite and >= 0.")
        if not np.isfinite(self.sparse_weight_pv) or self.sparse_weight_pv < 0.0:
            raise ValueError("PruningConfig.sparse_weight_pv must be finite and >= 0.")

        self.sparse_mode = str(self.sparse_mode).lower()
        if self.sparse_mode not in _SPARSE_MODES:
            raise ValueError(
                f"Unsupported PruningConfig.sparse_mode {self.sparse_mode!r}; expected one of {_SPARSE_MODES}."
            )

        self.n_prune_rounds = int(self.n_prune_rounds)
        if self.n_prune_rounds < 0:
            raise ValueError("PruningConfig.n_prune_rounds must be >= 0.")

        self.rel_T_thresh = float(self.rel_T_thresh)
        self.min_T_abs = float(self.min_T_abs)
        self.rel_flow_thresh = float(self.rel_flow_thresh)
        if not np.isfinite(self.rel_T_thresh) or self.rel_T_thresh < 0.0:
            raise ValueError("PruningConfig.rel_T_thresh must be finite and >= 0.")
        if not np.isfinite(self.min_T_abs) or self.min_T_abs < 0.0:
            raise ValueError("PruningConfig.min_T_abs must be finite and >= 0.")
        if not np.isfinite(self.rel_flow_thresh) or self.rel_flow_thresh < 0.0:
            raise ValueError("PruningConfig.rel_flow_thresh must be finite and >= 0.")

        self.max_prune_fraction_per_round = float(self.max_prune_fraction_per_round)
        if (
            not np.isfinite(self.max_prune_fraction_per_round)
            or self.max_prune_fraction_per_round < 0.0
            or self.max_prune_fraction_per_round > 1.0
        ):
            raise ValueError("PruningConfig.max_prune_fraction_per_round must lie in [0.0, 1.0].")

        self.require_both_T_and_flow = bool(self.require_both_T_and_flow)
        self.preserve_well_connectivity = bool(self.preserve_well_connectivity)
        self.reweighted_l1_rounds = bool(self.reweighted_l1_rounds)
        self.sparse_maxiter = max(1, int(self.sparse_maxiter))
        self.sparse_maxfun = max(1, int(self.sparse_maxfun))
        self.refit_maxiter = max(1, int(self.refit_maxiter))
        self.refit_maxfun = max(1, int(self.refit_maxfun))
        self.eps = float(self.eps)
        if not np.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError("PruningConfig.eps must be finite and > 0.")


@dataclass
class SparsePruningResult:
    """Structured outcome of multi-round sparse pruning and unbiased physical refit."""

    initial_n_edges: int
    final_n_edges: int
    kept_edge_indices_orig: np.ndarray
    pruned_edge_indices_orig: np.ndarray
    round_history: List[Dict[str, Any]]
    final_network: DeadEndFreeGPSNet
    final_setup: SimulationSetup
    final_calibration_result: CalibrationResult
    initial_calibration_result: CalibrationResult


def _compute_edge_cumulative_throughput(
    states: Sequence[Any],
    model: Any,
    gpsnet: DeadEndFreeGPSNet,
    schedule: Any,
) -> np.ndarray:
    """Compute orientation-independent total liquid throughput [m3] per edge."""
    flux_info = compute_edge_phase_fluxes(states, model, gpsnet, schedule=schedule)
    bWvW = flux_info["bWvW"]
    bOvO = flux_info["bOvO"]
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    E_cur = int(gpsnet.graph.num_edges)
    Q_all = np.zeros(E_cur, dtype=np.float64)
    for e in range(E_cur):
        f_ix = np.asarray(gpsnet.graph.face_ix[e], dtype=np.intp).ravel()
        if f_ix.size == 0 or bWvW.shape[1] == 0:
            continue
        tot_mag = np.abs(bWvW[:, f_ix]) + np.abs(bOvO[:, f_ix])
        mean_mag = np.mean(tot_mag, axis=1)
        Q_all[e] = float(np.sum(dts * mean_mag))
    return Q_all


def _select_edges_to_keep(
    T_cur: np.ndarray,
    Q_all: np.ndarray,
    end_nodes: np.ndarray,
    nw: int,
    connected_wells: Sequence[int],
    cfg: PruningConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select local edge indices to keep and prune while respecting caps & connectivity."""
    E_cur = int(T_cur.size)
    if E_cur <= 1 or cfg.max_prune_fraction_per_round <= 0.0:
        return np.arange(E_cur, dtype=np.intp), np.empty(0, dtype=np.intp)

    max_T = max(float(np.max(T_cur)), 1e-300)
    T_ratio = T_cur / max_T
    is_low_T = (T_cur < cfg.rel_T_thresh * max_T) | (T_cur <= cfg.min_T_abs)

    max_Q = float(np.max(Q_all)) if Q_all.size > 0 else 0.0
    if max_Q > 1e-15:
        Q_ratio = Q_all / max_Q
        is_low_flow = Q_ratio < cfg.rel_flow_thresh
    else:
        Q_ratio = np.ones(E_cur, dtype=np.float64)
        is_low_flow = np.zeros(E_cur, dtype=bool)

    if cfg.require_both_T_and_flow:
        cand_mask = is_low_T & is_low_flow
    else:
        cand_mask = is_low_T | is_low_flow

    cand_indices = np.flatnonzero(cand_mask)
    if cand_indices.size == 0:
        return np.arange(E_cur, dtype=np.intp), np.empty(0, dtype=np.intp)

    # Weakness score: lower score = deeper below threshold -> prune first
    scores = np.zeros(E_cur, dtype=np.float64)
    for e in cand_indices:
        t_sc = T_ratio[e] / max(cfg.rel_T_thresh, 1e-12) if cfg.rel_T_thresh > 0.0 else T_ratio[e]
        q_sc = (
            Q_ratio[e] / max(cfg.rel_flow_thresh, 1e-12)
            if (cfg.rel_flow_thresh > 0.0 and max_Q > 1e-15)
            else 1e9
        )
        if cfg.require_both_T_and_flow:
            scores[e] = max(t_sc, q_sc)
        else:
            scores[e] = min(t_sc, q_sc)
        if T_cur[e] <= cfg.min_T_abs:
            scores[e] = min(scores[e], -1.0)

    # Deterministic tie-breaking by (score, T_ratio, e)
    cand_sorted = sorted(
        [int(e) for e in cand_indices],
        key=lambda idx: (float(scores[idx]), float(T_ratio[idx]), int(idx)),
    )

    max_drop = int(np.floor(cfg.max_prune_fraction_per_round * float(E_cur)))
    max_drop = min(max_drop, E_cur - 1)
    if max_drop <= 0:
        return np.arange(E_cur, dtype=np.intp), np.empty(0, dtype=np.intp)

    edge_deg = np.zeros(nw, dtype=np.intp)
    for e in range(E_cur):
        u, v = int(end_nodes[e, 0]), int(end_nodes[e, 1])
        edge_deg[u] += 1
        edge_deg[v] += 1

    connected_set = set(int(k) for k in connected_wells)
    pruned_set: List[int] = []
    for e in cand_sorted:
        if len(pruned_set) >= max_drop:
            break
        u, v = int(end_nodes[e, 0]), int(end_nodes[e, 1])
        if cfg.preserve_well_connectivity:
            if (u in connected_set and edge_deg[u] <= 1) or (
                v in connected_set and edge_deg[v] <= 1
            ):
                continue
        pruned_set.append(e)
        edge_deg[u] -= 1
        edge_deg[v] -= 1

    pruned_local = np.array(sorted(pruned_set), dtype=np.intp)
    keep_mask = np.ones(E_cur, dtype=bool)
    if pruned_local.size > 0:
        keep_mask[pruned_local] = False
    kept_local = np.flatnonzero(keep_mask).astype(np.intp)
    return kept_local, pruned_local


def prune_and_refit_network(
    gpsnet: DeadEndFreeGPSNet,
    setup: SimulationSetup,
    objective: Any,
    *,
    config: Optional[PruningConfig] = None,
    relperm_spec: Optional[RelPermSpec] = None,
    base_fluid: Optional[ADIFluid] = None,
    init_relperm_vals: Optional[Any] = None,
    aquifer_config: Optional[AquiferCalibrationConfig] = None,
    prior_weights: Union[float, Sequence[float], Dict[str, float]] = 0.0,
    pv_relative_limits: Tuple[float, float] = (0.01, 5.0),
    wi_relative_limits: Tuple[float, float] = (0.001, 20.0),
    t_relative_limits: Tuple[float, float] = (0.001, 100.0),
    pv_scaling: str = "linear",
    wi_scaling: str = "log",
    t_scaling: str = "log",
    obj_scale: float = 1.0,
    verbose: bool = False,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> SparsePruningResult:
    """Run multi-round sparse calibration, iterative threshold pruning, and unbiased refit.

    Captures Round-0 master box bounds, physical sparse reference scales, and
    prior parameter anchors once and slices them by surviving original edge
    indices across every pruning round and the final unbiased refit.
    """
    if not isinstance(gpsnet, DeadEndFreeGPSNet):
        raise TypeError(
            "prune_and_refit_network requires a DeadEndFreeGPSNet instance."
        )

    cfg = PruningConfig() if config is None else config
    E_orig = int(gpsnet.graph.num_edges)
    nw = len(gpsnet.W)
    orig_indices = np.arange(E_orig, dtype=np.intp)

    root_base_fluid = setup.model.fluid if base_fluid is None else base_fluid
    cur_relperm_vals: Optional[Any] = init_relperm_vals

    # Check initial interwell connectivity for preserve_well_connectivity
    init_edge_deg = np.zeros(nw, dtype=np.intp)
    for e in range(E_orig):
        init_edge_deg[int(gpsnet.graph.end_nodes[e, 0])] += 1
        init_edge_deg[int(gpsnet.graph.end_nodes[e, 1])] += 1
    initially_connected_wells = [int(k) for k in range(nw) if int(init_edge_deg[k]) > 0]
    has_unconnected_init = len(initially_connected_wells) < nw

    # Capture Round-0 master bounds, physical reference scales, and prior anchors
    master_cal = ExtendedGPSNetCalibrator(
        gpsnet,
        setup,
        objective,
        relperm_spec=relperm_spec,
        base_fluid=root_base_fluid,
        init_relperm_vals=init_relperm_vals,
        aquifer_config=aquifer_config,
        pv_relative_limits=pv_relative_limits,
        wi_relative_limits=wi_relative_limits,
        t_relative_limits=t_relative_limits,
        pv_scaling=pv_scaling,
        wi_scaling=wi_scaling,
        t_scaling=t_scaling,
        prior_weights=prior_weights,
        obj_scale=obj_scale,
    )

    p_pv_0 = master_cal._param_by_name.get("porevolume")
    p_t_0 = master_cal._param_by_name.get("transmissibility")
    p_wi_0 = master_cal._param_by_name.get("conntrans")
    p_aq_pv_0 = master_cal._param_by_name.get("aquifer_pv")
    p_aq_t_0 = master_cal._param_by_name.get("aquifer_trans")

    master_pv_lims: Optional[np.ndarray] = (
        np.broadcast_to(p_pv_0.box_lims, (E_orig, 2)).copy()
        if p_pv_0 is not None
        else None
    )
    master_t_lims: Optional[np.ndarray] = (
        np.broadcast_to(p_t_0.box_lims, (E_orig, 2)).copy()
        if p_t_0 is not None
        else None
    )
    master_wi_lims: Optional[np.ndarray] = (
        np.broadcast_to(p_wi_0.box_lims, (nw, 2)).copy()
        if p_wi_0 is not None
        else None
    )
    master_aq_pv_lims: Optional[np.ndarray] = (
        p_aq_pv_0.box_lims.copy() if p_aq_pv_0 is not None else None
    )
    master_aq_t_lims: Optional[np.ndarray] = (
        p_aq_t_0.box_lims.copy() if p_aq_t_0 is not None else None
    )

    master_T_ref: Optional[np.ndarray] = (
        p_t_0.get_parameter(setup) if p_t_0 is not None else None
    )
    master_pv_ref: Optional[np.ndarray] = (
        p_pv_0.get_parameter(setup) if p_pv_0 is not None else None
    )

    master_prior_pvec_by_group: Dict[str, np.ndarray] = {
        gname: master_cal.init_pvec[sl].copy()
        for gname, sl in master_cal.group_slices.items()
    }
    master_prior_weights_by_group: Optional[Dict[str, np.ndarray]] = None
    if master_cal.prior is not None:
        master_prior_weights_by_group = {
            gname: master_cal.prior.weights[sl].copy()
            for gname, sl in master_cal.group_slices.items()
        }

    def _build_sliced_prior(
        group_slices: Dict[str, slice],
        kept_idx: np.ndarray,
        n_total: int,
    ) -> Optional[TikhonovPrior]:
        if master_prior_weights_by_group is None:
            return None
        p_ref_vec = np.zeros(n_total, dtype=np.float64)
        w_vec = np.zeros(n_total, dtype=np.float64)
        for gname, sl in group_slices.items():
            if gname in ("porevolume", "transmissibility"):
                p_ref_vec[sl] = master_prior_pvec_by_group[gname][kept_idx]
                w_vec[sl] = master_prior_weights_by_group[gname][kept_idx]
            else:
                p_ref_vec[sl] = master_prior_pvec_by_group[gname]
                w_vec[sl] = master_prior_weights_by_group[gname]
        if not np.any(w_vec > 0.0):
            return None
        return TikhonovPrior(p_ref_vec, weights=w_vec, group_slices=group_slices)

    cur_net = gpsnet
    cur_setup = setup.copy()
    cur_fluid: Optional[ADIFluid] = None
    round_history: List[Dict[str, Any]] = []
    initial_cal_result: Optional[CalibrationResult] = None
    prev_T_kept: Optional[np.ndarray] = None
    prev_pv_kept: Optional[np.ndarray] = None
    use_irls = bool(cfg.reweighted_l1_rounds or cfg.sparse_mode == "reweighted_l1")

    for r in range(cfg.n_prune_rounds):
        E_cur = int(cur_net.graph.num_edges)
        if use_irls and r >= 1:
            round_mode = "smooth_l1" if cfg.sparse_mode == "smooth_l1" else "reweighted_l1"
            round_prev_T = prev_T_kept
            round_prev_pv = prev_pv_kept
        else:
            round_mode = cfg.sparse_mode
            round_prev_T = None
            round_prev_pv = None

        pv_lims_r = None if master_pv_lims is None else master_pv_lims[orig_indices]
        t_lims_r = None if master_t_lims is None else master_t_lims[orig_indices]
        t_ref_r = None if master_T_ref is None else master_T_ref[orig_indices]
        pv_ref_r = None if master_pv_ref is None else master_pv_ref[orig_indices]

        cal_r = ExtendedGPSNetCalibrator(
            cur_net,
            cur_setup,
            objective,
            relperm_spec=relperm_spec,
            base_fluid=root_base_fluid,
            init_relperm_vals=cur_relperm_vals,
            aquifer_config=aquifer_config,
            pv_relative_limits=pv_relative_limits,
            wi_relative_limits=wi_relative_limits,
            t_relative_limits=t_relative_limits,
            pv_scaling=pv_scaling,
            wi_scaling=wi_scaling,
            t_scaling=t_scaling,
            pv_box_lims=pv_lims_r,
            t_box_lims=t_lims_r,
            wi_box_lims=master_wi_lims,
            aquifer_pv_box_lims=master_aq_pv_lims,
            aquifer_t_box_lims=master_aq_t_lims,
            sparse_weight_T=cfg.sparse_weight_T,
            sparse_weight_pv=cfg.sparse_weight_pv,
            sparse_mode=round_mode,
            sparse_eps=cfg.eps,
            sparse_T_ref=t_ref_r,
            sparse_pv_ref=pv_ref_r,
            sparse_prev_T=round_prev_T,
            sparse_prev_pv=round_prev_pv,
            prior_weights=0.0,
            obj_scale=obj_scale,
        )
        cal_r.prior = _build_sliced_prior(cal_r.group_slices, orig_indices, cal_r.n_params)

        def _round_step_cb(ev: Dict[str, Any]) -> None:
            if progress_callback is not None:
                payload = dict(ev)
                payload["round"] = int(r)
                payload["n_prune_rounds"] = int(cfg.n_prune_rounds)
                payload["phase"] = "sparse_round"
                progress_callback(payload)

        res_r = cal_r.run(
            maxiter=cfg.sparse_maxiter,
            maxfun=cfg.sparse_maxfun,
            ftol=cfg.ftol,
            gtol=cfg.gtol,
            verbose=verbose,
            step_callback=_round_step_cb if progress_callback is not None else None,
        )
        if initial_cal_result is None:
            initial_cal_result = res_r

        if relperm_spec is not None:
            cur_relperm_vals = res_r.opt_relperm_values
            cur_fluid = res_r.opt_setup.model.fluid

        p_t_r = cal_r._param_by_name["transmissibility"]
        T_cur = p_t_r.get_parameter(res_r.opt_setup)
        p_pv_r = cal_r._param_by_name["porevolume"]
        pv_cur = p_pv_r.get_parameter(res_r.opt_setup)

        Q_all = _compute_edge_cumulative_throughput(
            res_r.opt_states, res_r.opt_setup.model, cur_net, res_r.opt_setup.schedule
        )

        kept_local, pruned_local = _select_edges_to_keep(
            T_cur,
            Q_all,
            cur_net.graph.end_nodes,
            nw,
            initially_connected_wells,
            cfg,
        )

        pruned_this_round_orig = orig_indices[pruned_local].copy()
        orig_indices_after = orig_indices[kept_local].copy()

        round_history.append(
            {
                "round": int(r),
                "stage": f"sparse_round_{r}",
                "n_edges_before": int(E_cur),
                "n_edges_after": int(orig_indices_after.size),
                "n_pruned": int(pruned_this_round_orig.size),
                "kept_edge_indices_orig": orig_indices_after.copy(),
                "pruned_this_round_orig": pruned_this_round_orig.copy(),
                "sparse_mode": str(round_mode),
                "sparse_weight_T": float(cfg.sparse_weight_T),
                "sparse_weight_pv": float(cfg.sparse_weight_pv),
                "misfit_init": float(res_r.misfit_init),
                "misfit_opt": float(res_r.misfit_opt),
                "data_misfit_opt": float(res_r.data_misfit_opt),
                "sparse_loss_opt": float(res_r.opt_report.get("sparse_loss_opt", 0.0)),
                "tikhonov_loss_opt": float(res_r.opt_report.get("tikhonov_loss_opt", 0.0)),
                "n_evals": int(res_r.n_evals),
                "elapsed_s": float(res_r.elapsed_s),
                "edge_T_opt": T_cur.copy(),
                "edge_flow_opt": Q_all.copy(),
            }
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "round_complete",
                    "round": int(r),
                    "n_prune_rounds": int(cfg.n_prune_rounds),
                    "n_edges_before": int(E_cur),
                    "n_edges_after": int(orig_indices_after.size),
                    "data_misfit": float(res_r.data_misfit_opt),
                }
            )

        if pruned_local.size > 0:
            orig_indices = orig_indices_after
            prev_T_kept = T_cur[kept_local].copy()
            prev_pv_kept = pv_cur[kept_local].copy()
            allow_disc = (not cfg.preserve_well_connectivity) or has_unconnected_init
            cur_net, next_setup = cur_net.extract_subgraph(
                kept_local,
                fluid=cur_fluid,
                base_setup=res_r.opt_setup,
                allow_disconnected_wells=allow_disc,
            )
            assert next_setup is not None
            cur_setup = next_setup
        else:
            prev_T_kept = T_cur.copy()
            prev_pv_kept = pv_cur.copy()
            cur_setup = res_r.opt_setup.copy()
            # Stop early unless IRLS still needs its first reweighted pass
            if not (use_irls and r == 0 and cfg.n_prune_rounds > 1):
                break

    # Final unbiased refit (sparse_weight_T=0.0, sparse_weight_pv=0.0) on surviving topology
    pv_lims_final = None if master_pv_lims is None else master_pv_lims[orig_indices]
    t_lims_final = None if master_t_lims is None else master_t_lims[orig_indices]

    cal_refit = ExtendedGPSNetCalibrator(
        cur_net,
        cur_setup,
        objective,
        relperm_spec=relperm_spec,
        base_fluid=root_base_fluid,
        init_relperm_vals=cur_relperm_vals,
        aquifer_config=aquifer_config,
        pv_relative_limits=pv_relative_limits,
        wi_relative_limits=wi_relative_limits,
        t_relative_limits=t_relative_limits,
        pv_scaling=pv_scaling,
        wi_scaling=wi_scaling,
        t_scaling=t_scaling,
        pv_box_lims=pv_lims_final,
        t_box_lims=t_lims_final,
        wi_box_lims=master_wi_lims,
        aquifer_pv_box_lims=master_aq_pv_lims,
        aquifer_t_box_lims=master_aq_t_lims,
        sparse_weight_T=0.0,
        sparse_weight_pv=0.0,
        prior_weights=0.0,
        obj_scale=obj_scale,
    )
    cal_refit.prior = _build_sliced_prior(
        cal_refit.group_slices, orig_indices, cal_refit.n_params
    )

    def _refit_cb(ev: Dict[str, Any]) -> None:
        if progress_callback is not None:
            payload = dict(ev)
            payload["phase"] = "refit"
            progress_callback(payload)

    final_cal_result = cal_refit.run(
        maxiter=cfg.refit_maxiter,
        maxfun=cfg.refit_maxfun,
        ftol=cfg.ftol,
        gtol=cfg.gtol,
        verbose=verbose,
        step_callback=_refit_cb if progress_callback is not None else None,
    )
    if initial_cal_result is None:
        initial_cal_result = final_cal_result

    # Sync final calibrated values back into a clean DeadEndFreeGPSNet + final_setup
    final_setup = final_cal_result.opt_setup
    final_net = cur_net
    if relperm_spec is not None:
        cur_fluid = final_setup.model.fluid

    allow_disc_final = (not cfg.preserve_well_connectivity) or has_unconnected_init
    final_net, synced_setup = final_net.extract_subgraph(
        np.arange(final_net.graph.num_edges, dtype=np.intp),
        fluid=cur_fluid,
        base_setup=final_setup,
        allow_disconnected_wells=allow_disc_final,
    )
    assert synced_setup is not None

    kept_orig_sorted = np.sort(orig_indices).astype(np.intp)
    pruned_orig_sorted = np.setdiff1d(
        np.arange(E_orig, dtype=np.intp), kept_orig_sorted
    ).astype(np.intp)

    return SparsePruningResult(
        initial_n_edges=E_orig,
        final_n_edges=int(final_net.graph.num_edges),
        kept_edge_indices_orig=kept_orig_sorted,
        pruned_edge_indices_orig=pruned_orig_sorted,
        round_history=round_history,
        final_network=final_net,
        final_setup=final_setup,
        final_calibration_result=final_cal_result,
        initial_calibration_result=initial_cal_result,
    )


__all__ = [
    "SparseRegularizer",
    "AquiferCalibrationConfig",
    "ExtendedGPSNetCalibrator",
    "PruningConfig",
    "SparsePruningResult",
    "prune_and_refit_network",
]
