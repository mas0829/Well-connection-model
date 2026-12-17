"""Joint GPSNet discrete-adjoint calibration with robust objectives & relperm inversion.

Unifies:
- Structural GPSNet parameters ``(porevolume, conntrans, transmissibility)``
  configured via :class:`pymrst.ad.adjoint.ModelParameter`.
- Optional global relative permeability parameters ``(swcr, sowcr, krw, kro, nw, no)``
  via :class:`pymrst.opt.relperm.RelPermSpec` (``"swof"`` or ``"corey"``).
- Robust history-matching objective (:class:`pymrst.opt.history_matching.RobustHistoryMatchObjective`)
  and optional :class:`pymrst.opt.history_matching.TikhonovPrior`.
- Dense vectorized simulation and exact discrete adjoint gradients via
  :class:`pymrst.opt.fast_oilwater.FastOilWaterAdapter`,
  :func:`pymrst.opt.fast_oilwater.fast_simulate_schedule_ad`, and
  :func:`pymrst.opt.fast_oilwater.fast_adjoint_multi_rhs`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from pymrst.ad.adjoint import (
    ModelParameter,
    SimulationSetup,
    add_parameter,
)
from pymrst.ad.fluid import ADIFluid
from pymrst.core.state import State, WellSol
from pymrst.network.gpsnet import GPSNet
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.history_matching import (
    ObservedWellData,
    RobustHistoryMatchObjective,
    TikhonovPrior,
)
from pymrst.opt.relperm import RelPermSpec

ArrayLike = Any


class _LineSearchAbort(Exception):
    """Internal exception raised when line-search recovery is exhausted."""


@dataclass
class CalibrationResult:
    """Structured outcome of a GPSNet history-matching calibration run."""

    opt_pvec: np.ndarray
    init_pvec: np.ndarray
    opt_setup: SimulationSetup
    opt_states: List[State]
    opt_well_sols: List[List[WellSol]]
    opt_report: Dict[str, Any]
    misfit_init: float
    data_misfit_init: float
    reg_loss_init: float
    misfit_opt: float
    data_misfit_opt: float
    reg_loss_opt: float
    misfit_recomputed: float
    data_misfit_recomputed: float
    misfit_recompute_diff: float
    rel_drop_pct: float
    data_rel_drop_pct: float
    n_params: int
    n_evals: int
    n_iters: int
    elapsed_s: float
    success: bool
    line_search_aborted: bool
    termination_reason: str
    group_slices: Dict[str, slice]
    history_rows: List[Dict[str, Any]] = field(default_factory=list)
    parameter_rows: List[Dict[str, Any]] = field(default_factory=list)
    parameter_summary: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    opt_relperm_values: Optional[Dict[str, float]] = None
    init_relperm_values: Optional[Dict[str, float]] = None


class GPSNetCalibrator:
    """Joint discrete-adjoint L-BFGS-B calibrator for GPSNet + relative permeability.

    Combines structural ``(pv, WI, T)`` parameters with optional global
    ``RelPermSpec`` parameters, robust history-matching objectives (``NaN``
    masking, direct ``fw`` matching, Huber loss), and ``TikhonovPrior``.
    """

    def __init__(
        self,
        gpsnet: GPSNet,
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
        if not (self.include_pv or self.include_wi or self.include_trans or self.relperm_spec is not None):
            raise ValueError("At least one parameter group (pv, WI, T, or relperm_spec) must be active.")

        self.obj_scale = float(obj_scale)
        if not np.isfinite(self.obj_scale) or self.obj_scale <= 0.0:
            raise ValueError(f"obj_scale must be finite and > 0, got {obj_scale}.")

        self.max_iterations = int(max_iterations)
        self.max_timestep_cuts = int(max_timestep_cuts)
        self.abort_on_failure = bool(abort_on_failure)
        self.max_line_search_failures = max(1, int(max_line_search_failures))

        self.cell_edge, self.cell_ix = gpsnet.get_mapping("cells")
        self.face_edge, self.face_ix = gpsnet.get_mapping("faces")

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
            )
        if self.include_wi:
            params = add_parameter(
                params,
                self.base_setup,
                name="conntrans",
                scaling=wi_scaling,
                relative_limits=wi_relative_limits,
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
            )
        self.structural_params: List[ModelParameter] = params

        nw = len(self.base_setup.schedule.control[0].W or [])
        for p in self.structural_params:
            if p.name.lower() == "conntrans" and p.n_param != nw:
                raise ValueError(
                    f"GPSNetCalibrator expects 1 WI parameter per well (n_param={p.n_param}, nw={nw})."
                )

        # Build group slices and initial scaled parameter vector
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

    def get_initial_pvec(self) -> np.ndarray:
        """Return initial scaled ``[0, 1]`` parameter vector."""
        return self.init_pvec.copy()

    def apply_pvec_to_setup(self, pvec: ArrayLike) -> Tuple[SimulationSetup, Optional[np.ndarray]]:
        """Return a fresh ``SimulationSetup`` with ``pvec`` applied and physical relperm values."""
        p_clip = np.clip(np.asarray(pvec, dtype=np.float64).ravel(), 0.0, 1.0)
        if p_clip.size != self.n_params:
            raise ValueError(f"Expected pvec of size {self.n_params}, got {p_clip.size}.")

        setup_work = self.base_setup.copy()
        for p in self.structural_params:
            sl = self.group_slices[p.name.lower()]
            pval = p.unscale(p_clip[sl])
            p.set_parameter(setup_work, pval)

        rp_vals: Optional[np.ndarray] = None
        if self.relperm_spec is not None:
            sl_kr = self.group_slices["relperm"]
            rp_vals = self.relperm_spec.unscale(p_clip[sl_kr])
            setup_work.model.fluid = self.relperm_spec.build_fluid(self.base_fluid, rp_vals)

        return setup_work, rp_vals

    def _evaluate_data_misfit(
        self, states: Sequence[State], setup: SimulationSetup
    ) -> float:
        if hasattr(self.objective, "evaluate"):
            return float(self.objective.evaluate(states, setup.schedule))
        terms = self.objective(
            setup.model, states, setup.schedule, compute_partials=False
        )
        return float(np.sum([float(np.asarray(t).ravel()[0]) for t in terms]))

    def _build_rhs_fn(
        self, setup: SimulationSetup, nc: int
    ) -> Callable[[int, State, float, Sequence[Any]], np.ndarray]:
        if hasattr(self.objective, "step_partials"):
            def _rhs(step: int, state: State, dt: float, wells: Sequence[Any]) -> np.ndarray:
                return self.objective.step_partials(
                    step, state, setup.schedule, nc=nc
                )
            return _rhs

        raise TypeError(
            "objective must implement evaluate(states, schedule) and "
            "step_partials(step, state, schedule, nc=...)."
        )

    def evaluate_objective_and_grad(
        self,
        pvec: ArrayLike,
        *,
        return_details: bool = False,
    ) -> Any:
        """Evaluate ``(total_misfit, grad_total)`` (plus optional details dict)."""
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

        adj = fast_adjoint_multi_rhs(
            setup_work.state0,
            states,
            setup_work.model,
            setup_work.schedule,
            rhs_fn,
            adapter=adapter,
            compute_edge_trans_grad=self.include_trans,
            edge_face_ix=self.gpsnet.graph.face_ix if self.include_trans else None,
            compute_pv_grad=self.include_pv,
            cell_ix_lumps=self.gpsnet.graph.cell_ix if self.include_pv else None,
            compute_wi_grad=self.include_wi,
            compute_kr_grad=(self.relperm_spec is not None),
            relperm_deriv_fn=relperm_deriv_fn,
        )

        grad_data = np.zeros(self.n_params, dtype=np.float64)
        for p in self.structural_params:
            lname = p.name.lower()
            sl = self.group_slices[lname]
            p_phys = p.unscale(p_clip[sl])
            if lname == "porevolume":
                g_phys = adj["dJ_dpv_edge"][:, 0]
            elif lname == "conntrans":
                g_phys = adj["dJ_dwi_well"][:, 0]
            elif lname == "transmissibility":
                dJ_dlnT = adj["dJ_dlnT_edge"][:, 0]
                g_phys = dJ_dlnT / np.maximum(p_phys, 1e-300)
            else:
                raise ValueError(f"Unsupported structural parameter {p.name!r}.")
            grad_data[sl] = p.scale_gradient(g_phys, p_phys)

        if self.relperm_spec is not None:
            assert rp_vals is not None
            sl_kr = self.group_slices["relperm"]
            g_kr_phys = adj["dJ_dtheta_kr"][:, 0]
            grad_data[sl_kr] = self.relperm_spec.scale_gradient(g_kr_phys, rp_vals)

        if self.prior is not None:
            reg_loss, grad_reg = self.prior.value_and_grad(p_clip)
        else:
            reg_loss = 0.0
            grad_reg = np.zeros(self.n_params, dtype=np.float64)

        total_misfit = float(data_misfit / self.obj_scale + reg_loss)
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
                "reg_loss": float(reg_loss),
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
        param_units = {
            "porevolume": "m3",
            "conntrans": "m3/(s*Pa)",
            "transmissibility": "m3/(s*Pa)",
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
            entities = well_names if gkey == "conntrans" else edge_labels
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
        """Run L-BFGS-B calibration in ``[0, 1]^n_params`` and post-calibration verification."""
        p_start = (
            self.init_pvec.copy()
            if init_pvec is None
            else np.clip(np.asarray(init_pvec, dtype=np.float64).ravel().copy(), 0.0, 1.0)
        )
        if p_start.size != self.n_params:
            raise ValueError(f"Expected init_pvec of size {self.n_params}, got {p_start.size}.")

        bounds = [(0.0, 1.0)] * self.n_params
        history_rows: List[Dict[str, Any]] = []
        eval_cache: Dict[bytes, Tuple[float, float, float, float, float, int, float]] = {}

        state_box: Dict[str, Any] = {
            "eval_count": 0,
            "iter_count": 0,
            "best_pvec": p_start.copy(),
            "best_misfit": float("inf"),
            "best_data_misfit": float("inf"),
            "best_reg_loss": 0.0,
            "init_misfit": None,
            "init_data_misfit": None,
            "init_reg_loss": None,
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
            grad_l2 = float(np.linalg.norm(grad_arr))
            grad_linf = float(np.max(np.abs(grad_arr))) if grad_arr.size > 0 else 0.0

            rec = (misfit, data_misfit, reg_loss, grad_l2, grad_linf, ev_idx, cum_s)
            eval_cache[p_raw.tobytes()] = rec
            eval_cache[p_clip.tobytes()] = rec
            state_box["last_eval"] = rec

            if state_box["init_misfit"] is None:
                state_box["init_misfit"] = misfit
                state_box["init_data_misfit"] = data_misfit
                state_box["init_reg_loss"] = reg_loss

            if misfit < state_box["best_misfit"]:
                state_box["best_misfit"] = misfit
                state_box["best_data_misfit"] = data_misfit
                state_box["best_reg_loss"] = reg_loss
                state_box["best_pvec"] = p_clip.copy()

            if ev_idx == 1:
                iter0_row = {
                    "record_type": "iter",
                    "eval_idx": ev_idx,
                    "iter_idx": 0,
                    "misfit": misfit,
                    "data_misfit": data_misfit,
                    "reg_loss": reg_loss,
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
                    "[eval {:3d}] total={:.6e} data={:.6e} reg={:.3e} |g|_2={:.3e} dt={:.2f}s".format(
                        ev_idx, misfit, data_misfit, reg_loss, grad_l2, dt_ev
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
                misfit, data_misfit, reg_loss, grad_l2, grad_linf, ev_idx, _ = cached
            else:
                misfit = float(state_box["best_misfit"])
                data_misfit = float(state_box["best_data_misfit"])
                reg_loss = float(state_box["best_reg_loss"])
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
                    "[iter {:3d}] eval={} total={:.6e} data={:.6e} |g|_2={:.3e} cum={:.2f}s".format(
                        it_idx, ev_idx, misfit, data_misfit, grad_l2, cum_s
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
                print(f"[Calibrator] {termination_reason}", flush=True)

        elapsed_s = time.time() - t0

        opt_pvec = state_box["best_pvec"].copy()
        misfit_opt = float(state_box["best_misfit"])
        data_misfit_opt = float(state_box["best_data_misfit"])
        reg_loss_opt = float(state_box["best_reg_loss"])

        if not np.isfinite(misfit_opt):
            raise RuntimeError(f"Calibration failed to obtain any converged evaluation: {termination_reason}")

        misfit_init = float(state_box["init_misfit"])
        data_misfit_init = float(state_box["init_data_misfit"])
        reg_loss_init = float(state_box["init_reg_loss"])

        # Post-calibration forward verification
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
        if self.prior is not None:
            reg_recomp, _ = self.prior.value_and_grad(opt_pvec)
        else:
            reg_recomp = 0.0
        misfit_recomp = float(data_misfit_recomp / self.obj_scale + reg_recomp)
        recomp_diff = abs(misfit_recomp - misfit_opt)

        rel_drop_pct = 100.0 * (misfit_init - misfit_opt) / max(abs(misfit_init), 1e-30)
        data_rel_drop_pct = 100.0 * (data_misfit_init - data_misfit_opt) / max(abs(data_misfit_init), 1e-30)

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


def calibrate_gpsnet(
    gpsnet: GPSNet,
    setup: SimulationSetup,
    *,
    observed: Optional[Union[ObservedWellData, Sequence[Any]]] = None,
    objective: Optional[Any] = None,
    relperm_spec: Optional[RelPermSpec] = None,
    base_fluid: Optional[ADIFluid] = None,
    init_relperm_vals: Optional[Any] = None,
    init_pvec: Optional[ArrayLike] = None,
    include_pv: bool = True,
    include_wi: bool = True,
    include_trans: bool = True,
    pv_relative_limits: Tuple[float, float] = (0.01, 5.0),
    wi_relative_limits: Tuple[float, float] = (0.001, 20.0),
    t_relative_limits: Tuple[float, float] = (0.001, 100.0),
    pv_scaling: str = "linear",
    wi_scaling: str = "log",
    t_scaling: str = "log",
    prior: Optional[TikhonovPrior] = None,
    prior_weights: Union[float, Sequence[float], Dict[str, float]] = 0.0,
    prior_pvec: Optional[ArrayLike] = None,
    obj_scale: float = 1.0,
    maxiter: int = 50,
    maxfun: int = 90,
    ftol: float = 1e-12,
    gtol: float = 1e-6,
    verbose: bool = False,
    step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    **objective_kwargs: Any,
) -> CalibrationResult:
    """High-level functional entrypoint for joint GPSNet + RelPerm calibration."""
    if objective is None:
        if observed is None:
            raise ValueError("Either objective or observed must be provided to calibrate_gpsnet.")
        objective = RobustHistoryMatchObjective(observed, **objective_kwargs)
    elif objective_kwargs:
        raise ValueError(
            f"Unexpected objective_kwargs {list(objective_kwargs)} when explicit objective is provided."
        )

    calibrator = GPSNetCalibrator(
        gpsnet,
        setup,
        objective,
        relperm_spec=relperm_spec,
        base_fluid=base_fluid,
        init_relperm_vals=init_relperm_vals,
        include_pv=include_pv,
        include_wi=include_wi,
        include_trans=include_trans,
        pv_relative_limits=pv_relative_limits,
        wi_relative_limits=wi_relative_limits,
        t_relative_limits=t_relative_limits,
        pv_scaling=pv_scaling,
        wi_scaling=wi_scaling,
        t_scaling=t_scaling,
        prior=prior,
        prior_weights=prior_weights,
        prior_pvec=prior_pvec,
        obj_scale=obj_scale,
    )
    return calibrator.run(
        init_pvec=init_pvec,
        maxiter=maxiter,
        maxfun=maxfun,
        ftol=ftol,
        gtol=gtol,
        verbose=verbose,
        step_callback=step_callback,
    )


__all__ = [
    "CalibrationResult",
    "GPSNetCalibrator",
    "calibrate_gpsnet",
]
