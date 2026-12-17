"""Discrete reverse-mode adjoint gradients, sensitivities, and history matching.

Ports ``autodiff/ad-core/simulators/{computeGradientAdjointAD,computeSensitivitiesAdjointAD}.m``,
``autodiff/ad-core/solvers/LinearSolverAD.m::solveAdjointProblem``,
``autodiff/optimization/objectives/matchObservedOW.m``, and
``autodiff/optimization/utils/{ModelParameter,evaluateMatch}.m`` from MRST-2026a.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import spsolve

from pymrst.ad.adi import (
    ADI,
    combine_equations,
    double2adi,
    init_variables_adi,
    is_ad,
    mat_mul_ad,
    value,
)
from pymrst.ad.solver import Control, Schedule, StepSpec, simulate_schedule_ad
from pymrst.core.grid import grid_cell_no
from pymrst.core.rock import Rock
from pymrst.core.state import State, WellSol
from pymrst.core.trans import compute_trans
from pymrst.core.well import Well

ArrayLike = Any
_CONTROL_PARAM_TYPES = ("bhp", "rate", "wrat", "orat", "lrat", "vrat")


def _copy_well(w: Well) -> Well:
    """Deep-copy a ``Well`` (including ``WI`` which may be numeric or ``ADI``)."""
    return Well(
        cells=w.cells.copy(),
        type=str(w.type),
        val=float(w.val),
        r=w.r.copy(),
        dir=list(w.dir),
        rR=None if w.rR is None else w.rR.copy(),
        WI=w.WI.copy(),
        dZ=w.dZ.copy(),
        name=str(w.name),
        compi=w.compi.copy(),
        ref_depth=float(w.ref_depth),
        sign=int(w.sign),
        status=bool(w.status),
        cstatus=w.cstatus.copy(),
        lims=None if w.lims is None else dict(w.lims),
        heel=w.heel,
    )


def _copy_schedule(schedule: Schedule) -> Schedule:
    """Deep-copy a ``Schedule`` including all control well lists."""
    ctrls = [
        Control(
            W=None if c.W is None else [_copy_well(w) for w in c.W],
            bc=c.bc,
            src=c.src,
        )
        for c in schedule.control
    ]
    return Schedule(
        control=ctrls,
        step=StepSpec(val=schedule.step.val.copy(), control=schedule.step.control.copy()),
    )


def _copy_rock(rock: Rock) -> Rock:
    """Return a deep copy of ``Rock``."""
    return Rock(
        perm=rock.perm.copy(),
        poro=rock.poro.copy(),
        ntg=None if rock.ntg is None else rock.ntg.copy(),
        cr=None if rock.cr is None else rock.cr.copy(),
        pref=None if rock.pref is None else rock.pref.copy(),
        multipliers=(
            None
            if rock.multipliers is None
            else {k: v.copy() for k, v in rock.multipliers.items()}
        ),
    )


@dataclass
class SimulationSetup:
    """Self-contained simulation tuple ``(state0, model, schedule)``."""

    state0: State
    model: Any
    schedule: Schedule

    def copy(self) -> "SimulationSetup":
        """Return a deep copy safe for parameter perturbation and AD injection."""
        new_model = (
            self.model.copy()
            if hasattr(self.model, "copy")
            else self.model
        )
        return SimulationSetup(
            state0=self.state0.copy(),
            model=new_model,
            schedule=_copy_schedule(self.schedule),
        )


def init_state_ad(model: Any, state: State) -> Dict[str, Any]:
    """Initialize AD state variables matching ``model.get_equations`` ordering."""
    p_val = state.pressure.astype(np.float64, copy=False)
    sW_val = state.s[:, 0].astype(np.float64, copy=False)
    if len(state.well_sol) > 0:
        qWs_val = np.array([ws.qWs for ws in state.well_sol], dtype=np.float64)
        qOs_val = np.array([ws.qOs for ws in state.well_sol], dtype=np.float64)
        bhp_val = np.array([ws.pressure for ws in state.well_sol], dtype=np.float64)
        p, sW, qWs, qOs, bhp = init_variables_adi(
            p_val, sW_val, qWs_val, qOs_val, bhp_val
        )
        return {"pressure": p, "sW": sW, "qWs": qWs, "qOs": qOs, "bhp": bhp}
    p, sW = init_variables_adi(p_val, sW_val)
    return {"pressure": p, "sW": sW}


def _collapse_lumps(v: np.ndarray, lumping: Optional[np.ndarray], n_param: int) -> np.ndarray:
    """Compute per-lump arithmetic mean."""
    if lumping is None:
        return v
    counts = np.bincount(lumping, minlength=n_param).astype(np.float64)
    sums = np.bincount(lumping, weights=v, minlength=n_param)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(counts > 0.0, sums / counts, 0.0)
    return out


def _expand_lumps(v: Any, lumping: Optional[np.ndarray]) -> Any:
    """Broadcast lumped parameter vector back to un-lumped elements."""
    if lumping is None:
        return v
    return v[lumping]


def _set_subset(target: Any, vi: Any, subset: Optional[np.ndarray]) -> Any:
    """Assign ``vi`` into ``target[subset]`` preserving ``ADI`` if either is AD."""
    if subset is None:
        return vi
    if is_ad(target):
        return target.set_subset(subset, vi)
    if is_ad(vi):
        return double2adi(target, vi).set_subset(subset, vi)
    out = np.asarray(target, dtype=np.float64).copy()
    out[subset] = vi
    return out


def _get_well_control_value(w: Well, ctrl: str) -> float:
    """Read active control value or limit matching ``ModelParameter.m::getWellControlValue``."""
    wt = w.type.lower()
    if wt == ctrl:
        return float(w.val)
    if w.lims is not None and ctrl in w.lims:
        return float(w.lims[ctrl])
    raise ValueError(f"Well {w.name!r} has no control or limit {ctrl!r}.")


def _set_well_control_value(w: Well, val: float, ctrl: str) -> None:
    """Write active control value and/or limit matching ``ModelParameter.m::setWellControlValue``."""
    ok = False
    v_f = float(val)
    if w.type.lower() == ctrl:
        w.val = v_f
        ok = True
    if w.lims is not None and ctrl in w.lims:
        w.lims[ctrl] = v_f
        ok = True
    if not ok:
        raise ValueError(f"Well {w.name!r} has no control or limit {ctrl!r}.")


def _perm_to_directional_trans(model: Any, p_col: Any, cdir: int) -> Any:
    """Compute directional half-transmissibility supporting numeric or ``ADI`` perm."""
    G = model.G
    dp = value(p_col)
    nc = int(dp.size)
    nd_full = max(int(model.rock.perm.shape[1]), G.griddim)
    perm_tmp = np.zeros((nc, nd_full), dtype=np.float64)
    perm_tmp[:, cdir] = dp
    ti = compute_trans(G, Rock(perm=perm_tmp, poro=model.rock.poro, ntg=model.rock.ntg))
    if is_ad(p_col):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(dp != 0.0, 1.0 / dp, 0.0)
        p_norm = p_col * ratio
        cellno = grid_cell_no(G)
        ti = p_norm[cellno] * ti
    return ti


def _set_permeability_on_model(model: Any, col: int, v: Any) -> Any:
    """Update ``rock.perm[:, col]`` and recompute AD-exact ``model.operators.T``."""
    perm = model.rock.perm
    if isinstance(perm, list):
        perm_cols = list(perm)
        nd = len(perm_cols)
        nc = int(value(perm_cols[0]).size)
    else:
        nc, nd = perm.shape
        perm_cols = [perm[:, d].copy() for d in range(nd)]
    if col >= nd:
        raise ValueError(f"Cannot set permeability column {col} when perm has {nd} columns.")
    perm_cols[col] = v

    G = model.G
    th: Any = 0.0
    for d in range(nd):
        th = th + _perm_to_directional_trans(model, perm_cols[d], d)

    cf = G.cells.faces[:, 0]
    ie = model.operators.internal_conn
    is_int_hf = ie[cf]
    cf_int = cf[is_int_hf]
    nf_grid = G.faces.num
    M_full = coo_matrix(
        (np.ones(cf_int.size, dtype=np.float64), (cf_int, np.arange(cf_int.size, dtype=np.intp))),
        shape=(nf_grid, cf_int.size),
        dtype=np.float64,
    ).tocsc()
    M_int = M_full[ie, :].tocsc()

    th_int = th[is_int_hf] if is_ad(th) else th[is_int_hf]
    if is_ad(th_int):
        inv_th = 1.0 / th_int
        inv_sum = mat_mul_ad(M_int, inv_th)
        model.operators.T = 1.0 / inv_sum
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_th = np.where(th_int != 0.0, 1.0 / th_int, np.inf)
            inv_sum = np.asarray(M_int @ inv_th).ravel()
            model.operators.T = np.where(np.isfinite(inv_sum) & (inv_sum != 0.0), 1.0 / inv_sum, 0.0)

    if any(is_ad(pc) for pc in perm_cols):
        model.rock.perm = perm_cols
    else:
        model.rock.perm = np.column_stack([value(pc) for pc in perm_cols])
    return model


class ModelParameter:
    """Optimization parameter descriptor supporting box bounds, lumping, and scaling."""

    def __init__(
        self,
        setup: SimulationSetup,
        *,
        name: str,
        param_type: str = "value",
        box_lims: Optional[ArrayLike] = None,
        subset: Optional[ArrayLike] = None,
        scaling: str = "linear",
        lumping: Optional[Union[int, ArrayLike]] = None,
        scaling_base: float = float("nan"),
        control_steps: Optional[Sequence[int]] = None,
        relative_limits: Tuple[float, float] = (0.5, 2.0),
        uniform_limits: bool = True,
    ) -> None:
        self.name = str(name)
        self.type = str(param_type).lower()
        if self.type not in ("value", "multiplier"):
            raise ValueError(f"Unsupported param_type {param_type!r}.")
        self.scaling = str(scaling).lower()
        if self.scaling not in ("linear", "log", "exp"):
            raise ValueError(f"Unsupported scaling {scaling!r}.")
        self.scaling_base = float(scaling_base)

        lname = self.name.lower()
        self.control_type = "none"
        self.perm_col: Optional[int] = None
        if lname == "transmissibility":
            self.belongs_to = "model"
            self.location = ("operators", "T")
        elif lname == "porevolume":
            self.belongs_to = "model"
            self.location = ("operators", "pv")
        elif lname == "conntrans":
            self.belongs_to = "schedule"
            self.location = ("control", "W", "WI")
        elif lname in ("permx", "permy", "permz"):
            self.belongs_to = "model"
            self.perm_col = {"x": 0, "y": 1, "z": 2}[lname[-1]]
            self.location = ("rock", "perm", self.perm_col)
        elif lname == "pressure":
            self.belongs_to = "state0"
            self.location = ("pressure",)
        elif lname == "sw":
            self.belongs_to = "state0"
            self.location = ("s", 0)
        elif lname in _CONTROL_PARAM_TYPES:
            self.belongs_to = "schedule"
            self.location = ("control", "W", "val")
            self.control_type = lname
        else:
            raise ValueError(f"No default setup for parameter name {self.name!r}.")

        if subset is None:
            self.subset: Optional[np.ndarray] = None
        else:
            s_arr = np.asarray(subset)
            if s_arr.dtype == np.bool_:
                self.subset = np.flatnonzero(s_arr.ravel())
            else:
                self.subset = s_arr.astype(np.intp).ravel()

        if self.belongs_to == "schedule":
            if control_steps is None:
                self.control_steps = list(range(len(setup.schedule.control)))
            else:
                self.control_steps = [int(c) for c in control_steps]
                if self.control_type != "none":
                    self.name = f"{self.name}_step{self.control_steps[0]}"
        else:
            self.control_steps = []

        self.lumping: Optional[np.ndarray] = None
        self.n_param: int = 0
        raw_v = self.get_parameter_value(setup, do_collapse=False)

        if lumping is not None:
            if np.ndim(lumping) == 0:
                self.lumping = np.zeros(raw_v.size, dtype=np.intp)
                self.n_param = 1
            else:
                lump_arr = np.asarray(lumping, dtype=np.intp).ravel()
                if lump_arr.size != raw_v.size:
                    raise ValueError(
                        f"Lumping size ({lump_arr.size}) must match raw parameter size ({raw_v.size})."
                    )
                if np.any(lump_arr < 0):
                    raise ValueError("0-based lumping indices must be non-negative.")
                self.lumping = lump_arr
                self.n_param = int(np.max(lump_arr)) + 1
        else:
            self.n_param = int(raw_v.size)

        self.reference_value: Optional[np.ndarray] = None
        if self.type == "multiplier":
            if np.any(raw_v == 0.0):
                raise ValueError(f"Multiplier parameter {self.name!r} cannot have zero reference value.")
            self.reference_value = raw_v.copy()

        if box_lims is None:
            rlo, rhi = float(relative_limits[0]), float(relative_limits[1])
            if lname == "sw":
                lims = np.array([[0.0, 1.0]], dtype=np.float64)
            elif self.type == "value":
                if uniform_limits:
                    vmin = float(np.min(raw_v))
                    vmax = float(np.max(raw_v))
                    lo = vmin * rhi if vmin < 0.0 else vmin * rlo
                    hi = vmax * rlo if vmax < 0.0 else vmax * rhi
                    lims = np.array([[lo, hi]], dtype=np.float64)
                else:
                    v_lump = _collapse_lumps(raw_v, self.lumping, self.n_param)
                    lims = np.column_stack([v_lump * rlo, v_lump * rhi])
                    is_neg = lims[:, 0] < 0.0
                    lims[is_neg] = lims[is_neg][:, ::-1]
            else:
                lims = np.array([[rlo, rhi]], dtype=np.float64)
        else:
            lims = np.asarray(box_lims, dtype=np.float64)
            if lims.ndim == 1:
                lims = lims.reshape(1, 2)
        if lims.shape not in ((1, 2), (self.n_param, 2)):
            raise ValueError(
                f"box_lims shape {lims.shape} incompatible with n_param={self.n_param}."
            )
        self.box_lims = lims.copy()

    def _scaling_base(self) -> np.ndarray:
        if np.isfinite(self.scaling_base):
            return np.asarray(self.scaling_base, dtype=np.float64)
        return self.box_lims[:, 1] / self.box_lims[:, 0]

    def scale(self, pval: ArrayLike) -> np.ndarray:
        """Map physical parameter values to scaled optimization coordinates ``[0, 1]``."""
        p_arr = np.asarray(pval, dtype=np.float64).ravel()
        lo = self.box_lims[:, 0]
        span = self.box_lims[:, 1] - lo
        vs = (p_arr - lo) / span
        if self.scaling == "exp":
            base = self._scaling_base()
            vs = (np.power(base, vs) - 1.0) / (base - 1.0)
        elif self.scaling == "log":
            base = self._scaling_base()
            vs = np.log((base - 1.0) * vs + 1.0) / np.log(base)
        return vs

    def unscale(self, vs: ArrayLike) -> np.ndarray:
        """Map scaled optimization coordinates ``[0, 1]`` back to physical values."""
        v_arr = np.asarray(vs, dtype=np.float64).ravel()
        lo = self.box_lims[:, 0]
        span = self.box_lims[:, 1] - lo
        pval = v_arr
        if self.scaling == "exp":
            base = self._scaling_base()
            pval = np.log((base - 1.0) * pval + 1.0) / np.log(base)
        elif self.scaling == "log":
            base = self._scaling_base()
            pval = (np.power(base, pval) - 1.0) / (base - 1.0)
        return pval * span + lo

    def scale_gradient(self, g: ArrayLike, pval: ArrayLike) -> np.ndarray:
        """Apply chain rule ``d(unscale)/d(v_scaled)`` to physical sensitivity ``g``."""
        g_arr = np.asarray(g, dtype=np.float64).ravel()
        lo = self.box_lims[:, 0]
        span = self.box_lims[:, 1] - lo
        gs = g_arr * span
        if self.scaling == "linear":
            return gs
        p_arr = np.asarray(pval, dtype=np.float64).ravel()
        tmp = (p_arr - lo) / span
        base = self._scaling_base()
        if self.scaling == "exp":
            d_exp = np.power(base, tmp) * (np.log(base) / (base - 1.0))
            gs = gs / d_exp
        elif self.scaling == "log":
            d_log = (base - 1.0) / (((base - 1.0) * tmp + 1.0) * np.log(base))
            gs = gs / d_log
        return gs

    def collapse_gradient(self, g: np.ndarray) -> np.ndarray:
        """Sum element-wise gradients into lumped parameter space for ``state0`` parameters."""
        g_sub = g if self.subset is None else g[self.subset]
        if self.lumping is not None:
            return np.bincount(self.lumping, weights=g_sub, minlength=self.n_param).astype(
                np.float64
            )
        return np.asarray(g_sub, dtype=np.float64).copy()

    def get_parameter_value(
        self, setup: SimulationSetup, *, do_collapse: bool = True
    ) -> np.ndarray:
        """Extract raw or lumped unscaled values from ``setup``."""
        if self.belongs_to == "model":
            if self.perm_col is not None:
                v = np.asarray(setup.model.rock.perm[:, self.perm_col], dtype=np.float64).copy()
            elif self.location == ("operators", "T"):
                v = value(setup.model.operators.T).copy()
            elif self.location == ("operators", "pv"):
                v = value(setup.model.operators.pv).copy()
            else:
                raise ValueError(f"Unsupported model parameter location {self.location}.")
            if self.subset is not None:
                v = v[self.subset]
        elif self.belongs_to == "state0":
            if self.location == ("pressure",):
                v = setup.state0.pressure.astype(np.float64, copy=True)
            elif self.location == ("s", 0):
                v = setup.state0.s[:, 0].astype(np.float64, copy=True)
            else:
                raise ValueError(f"Unsupported state0 parameter location {self.location}.")
            if self.subset is not None:
                v = v[self.subset]
        else:
            ctrl = setup.schedule.control[self.control_steps[0]]
            wells = ctrl.W or []
            w_idx = (
                list(range(len(wells)))
                if self.subset is None
                else [int(i) for i in self.subset]
            )
            if self.control_type != "none":
                v = np.array(
                    [_get_well_control_value(wells[i], self.control_type) for i in w_idx],
                    dtype=np.float64,
                )
            else:
                parts = [value(wells[i].WI) for i in w_idx]
                v = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)

        if do_collapse:
            v = _collapse_lumps(v, self.lumping, self.n_param)
        return v

    def set_parameter_value(
        self,
        setup: SimulationSetup,
        v: Any,
        *,
        do_expand: bool = True,
    ) -> SimulationSetup:
        """Write physical values (numeric or ``ADI``) into ``setup`` in place."""
        val_exp = _expand_lumps(v, self.lumping) if do_expand else v

        if self.belongs_to == "model":
            if self.perm_col is not None:
                cur_col = (
                    setup.model.rock.perm[self.perm_col]
                    if isinstance(setup.model.rock.perm, list)
                    else setup.model.rock.perm[:, self.perm_col]
                )
                new_col = _set_subset(cur_col, val_exp, self.subset)
                _set_permeability_on_model(setup.model, self.perm_col, new_col)
            elif self.location == ("operators", "T"):
                setup.model.operators.T = _set_subset(
                    setup.model.operators.T, val_exp, self.subset
                )
            elif self.location == ("operators", "pv"):
                setup.model.operators.pv = _set_subset(
                    setup.model.operators.pv, val_exp, self.subset
                )
            else:
                raise ValueError(f"Unsupported model parameter location {self.location}.")
        elif self.belongs_to == "state0":
            if is_ad(val_exp):
                raise ValueError("Setting ADI directly on state0 is unsupported; use reverse_mode.")
            if self.location == ("pressure",):
                setup.state0.pressure = _set_subset(
                    setup.state0.pressure, val_exp, self.subset
                )
            elif self.location == ("s", 0):
                old_sw = setup.state0.s[:, 0].copy()
                new_sw = _set_subset(old_sw, val_exp, self.subset)
                ds = new_sw - old_sw
                setup.state0.s[:, 0] = new_sw
                if setup.state0.s.shape[1] > 1:
                    setup.state0.s[:, 1] = setup.state0.s[:, 1] - ds
            else:
                raise ValueError(f"Unsupported state0 parameter location {self.location}.")
        else:
            for cstep in self.control_steps:
                wells = setup.schedule.control[cstep].W or []
                w_idx = (
                    list(range(len(wells)))
                    if self.subset is None
                    else [int(i) for i in self.subset]
                )
                if self.control_type != "none":
                    if is_ad(val_exp):
                        continue
                    for pos, wi in enumerate(w_idx):
                        _set_well_control_value(wells[wi], float(val_exp[pos]), self.control_type)
                else:
                    offset = 0
                    for wi in w_idx:
                        n_perf = int(wells[wi].cells.size)
                        wells[wi].WI = val_exp[offset : offset + n_perf]
                        offset += n_perf
        return setup

    def get_parameter(self, setup: SimulationSetup) -> np.ndarray:
        """Return effective optimization parameter (values or multipliers)."""
        if self.type != "multiplier":
            return self.get_parameter_value(setup, do_collapse=True)
        raw = self.get_parameter_value(setup, do_collapse=False) / self.reference_value
        return _collapse_lumps(raw, self.lumping, self.n_param)

    def set_parameter(self, setup: SimulationSetup, v: Any) -> SimulationSetup:
        """Apply effective parameter (value or multiplier * reference) onto ``setup``."""
        if self.type != "multiplier":
            return self.set_parameter_value(setup, v, do_expand=True)
        val_exp = _expand_lumps(v, self.lumping) * self.reference_value
        return self.set_parameter_value(setup, val_exp, do_expand=False)


def add_parameter(
    params: Optional[List[ModelParameter]],
    setup: SimulationSetup,
    **kwargs: Any,
) -> List[ModelParameter]:
    """Append a configured ``ModelParameter`` to ``params`` list."""
    out = [] if params is None else list(params)
    out.append(ModelParameter(setup, **kwargs))
    return out


def get_scaled_parameter_vector(
    setup: SimulationSetup,
    params: Sequence[ModelParameter],
) -> np.ndarray:
    """Extract concatenated unit-interval ``[0, 1]`` vector for all ``params``."""
    if not params:
        return np.empty(0, dtype=np.float64)
    return np.concatenate([p.scale(p.get_parameter(setup)) for p in params])


def _extract_well_sols(item: Any) -> List[WellSol]:
    """Accept either a ``State`` or a sequence of ``WellSol`` entries."""
    if isinstance(item, State):
        return item.well_sol
    return list(item)


def _vertcat_if_present(sols: Sequence[WellSol], field_name: str, status: np.ndarray) -> np.ndarray:
    """Extract numeric well output vector for active wells."""
    if not sols or not hasattr(sols[0], field_name):
        return np.zeros(int(np.sum(status)), dtype=np.float64)
    vals = np.array([float(getattr(ws, field_name)) for ws in sols], dtype=np.float64)
    return vals[status]


def _expand_to_full(
    v: Any,
    v_obs: np.ndarray,
    status: np.ndarray,
    status_obs: np.ndarray,
    *,
    zero_mismatch_status: bool,
) -> Tuple[Any, np.ndarray]:
    """Expand open-only vectors to full ``nw`` vectors, zeroing unmatched BHP status."""
    nw = status.size
    if is_ad(v):
        tmp = double2adi(np.zeros(nw, dtype=np.float64), v).set_subset(status, v)
    else:
        tmp = np.zeros(nw, dtype=np.float64)
        tmp[status] = v

    tmp_obs = np.zeros(nw, dtype=np.float64)
    tmp_obs[status_obs] = v_obs
    if zero_mismatch_status:
        diff = status != status_obs
        if np.any(diff):
            if is_ad(tmp):
                tmp = tmp.set_subset(diff, np.zeros(int(np.sum(diff)), dtype=np.float64))
            else:
                tmp[diff] = 0.0
            tmp_obs[diff] = 0.0
    return tmp, tmp_obs


def _get_match_weights(
    qWs_obs: np.ndarray,
    qOs_obs: np.ndarray,
    bhp_obs: np.ndarray,
    water_rate_weight: Optional[float],
    oil_rate_weight: Optional[float],
    bhp_weight: Optional[float],
) -> Tuple[float, float, float]:
    """Compute default normalization weights matching ``matchObservedOW.m``."""
    rw = float(np.sum(np.abs(qWs_obs)) + np.sum(np.abs(qOs_obs)))
    if water_rate_weight is None:
        ww = 0.0 if float(np.sum(np.abs(qWs_obs))) == 0.0 else 1.0 / rw
    else:
        ww = float(water_rate_weight)

    if oil_rate_weight is None:
        wo = 0.0 if float(np.sum(np.abs(qOs_obs))) == 0.0 else 1.0 / rw
    else:
        wo = float(oil_rate_weight)

    if bhp_weight is None:
        dp = float(np.max(bhp_obs) - np.min(bhp_obs)) if bhp_obs.size > 0 else 0.0
        wp = 0.0 if dp == 0.0 else 1.0 / dp
    else:
        wp = float(bhp_weight)
    return ww, wo, wp


def match_observed_ow(
    model: Any,
    states: Sequence[State],
    schedule: Schedule,
    observed: Sequence[Any],
    *,
    water_rate_weight: Optional[float] = None,
    oil_rate_weight: Optional[float] = None,
    bhp_weight: Optional[float] = None,
    compute_partials: bool = False,
    t_step: Optional[int] = None,
    state: Optional[State] = None,
    from_states: bool = True,
    match_only_producers: bool = False,
) -> List[Any]:
    """Compute weighted L2 production/BHP mismatch with optional AD partials."""
    dts = schedule.step.val.astype(np.float64, copy=False)
    tot_time = float(np.sum(dts))

    if t_step is None:
        t_steps = list(range(dts.size))
    else:
        t_steps = [int(t_step)]

    obj: List[Any] = []
    for step_idx in t_steps:
        sol_obs = _extract_well_sols(observed[step_idx])
        nw = len(sol_obs)
        if match_only_producers:
            match_cases = np.array([ws.sign < 0 for ws in sol_obs], dtype=np.float64)
        else:
            match_cases = np.ones(nw, dtype=np.float64)

        status_obs = np.array([bool(ws.status) for ws in sol_obs], dtype=bool)
        qWs_obs = _vertcat_if_present(sol_obs, "qWs", status_obs)
        qOs_obs = _vertcat_if_present(sol_obs, "qOs", status_obs)
        bhp_obs = _vertcat_if_present(sol_obs, "pressure", status_obs)

        ww, wo, wp = _get_match_weights(
            qWs_obs, qOs_obs, bhp_obs, water_rate_weight, oil_rate_weight, bhp_weight
        )

        cur_state = states[step_idx] if (from_states or state is None) else state
        status = np.array([bool(ws.status) for ws in cur_state.well_sol], dtype=bool)
        if compute_partials:
            state_ad = init_state_ad(model, cur_state)
            qWs = state_ad["qWs"][status] if not np.all(status) else state_ad["qWs"]
            qOs = state_ad["qOs"][status] if not np.all(status) else state_ad["qOs"]
            bhp = state_ad["bhp"][status] if not np.all(status) else state_ad["bhp"]
        else:
            qWs = _vertcat_if_present(cur_state.well_sol, "qWs", status)
            qOs = _vertcat_if_present(cur_state.well_sol, "qOs", status)
            bhp = _vertcat_if_present(cur_state.well_sol, "pressure", status)

        if not np.all(status) or not np.all(status_obs):
            bhp, bhp_obs = _expand_to_full(
                bhp, bhp_obs, status, status_obs, zero_mismatch_status=True
            )
            qWs, qWs_obs = _expand_to_full(
                qWs, qWs_obs, status, status_obs, zero_mismatch_status=False
            )
            qOs, qOs_obs = _expand_to_full(
                qOs, qOs_obs, status, status_obs, zero_mismatch_status=False
            )

        dt = float(dts[step_idx])
        n_match = max(int(np.count_nonzero(match_cases)), 1)
        fac = dt / (tot_time * n_match)

        term_w = (ww * match_cases * (qWs - qWs_obs)) ** 2
        term_o = (wo * match_cases * (qOs - qOs_obs)) ** 2
        term_p = (wp * match_cases * (bhp - bhp_obs)) ** 2
        total = term_w + term_o + term_p
        val = fac * (total.sum() if is_ad(total) else float(np.sum(total)))
        obj.append(val)

    return obj


def _split_lambda(lambda_vec: np.ndarray, problem: Any) -> List[np.ndarray]:
    """Split monolithic Lagrange multiplier vector by equation blocks."""
    out: List[np.ndarray] = []
    offset = 0
    for eq in problem.equations:
        sz = int(value(eq).size)
        out.append(lambda_vec[offset : offset + sz].copy())
        offset += sz
    return out


def solve_adjoint_step(
    model: Any,
    get_state: Callable[[int], Optional[State]],
    get_objective: Callable[[int, Any, State], Any],
    schedule: Schedule,
    next_lambda_vec: Optional[np.ndarray],
    step_no: int,
    *,
    lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
) -> Tuple[List[np.ndarray], np.ndarray, Any]:
    """Solve one backward linear adjoint system for timestep ``step_no``."""
    solver_fn = spsolve if lin_solve is None else lin_solve
    dts = schedule.step.val
    current = get_state(step_no)
    before = get_state(step_no - 1)
    assert current is not None and before is not None
    dt = float(dts[step_no])
    ctrl_id = int(schedule.step.control[step_no])
    forces = schedule.control[ctrl_id].to_forces()

    prob_curr, _ = model.get_equations(
        before, current, dt, forces, res_only=False, iteration=1, freeze_controls=True
    )
    _, A_curr = prob_curr.assemble()

    obj_raw = get_objective(step_no, model, prob_curr.state)
    if isinstance(obj_raw, (list, tuple)):
        obj_raw = obj_raw[0] if len(obj_raw) > 0 else None

    if obj_raw is None or (is_ad(obj_raw) and obj_raw.val.size == 0):
        b = np.zeros(A_curr.shape[0], dtype=np.float64)
    else:
        if not is_ad(obj_raw):
            raise TypeError("Objective with partials must return an ADI object.")
        _, J_obj = combine_equations([obj_raw])
        b = -J_obj.toarray().ravel()

    if next_lambda_vec is not None:
        after = get_state(step_no + 1)
        assert after is not None
        dt_next = float(dts[step_no + 1])
        ctrl_next = int(schedule.step.control[step_no + 1])
        forces_next = schedule.control[ctrl_next].to_forces()
        prob_prev, _ = model.get_equations(
            current,
            after,
            dt_next,
            forces_next,
            res_only=False,
            iteration=1,
            reverse_mode=True,
            freeze_controls=True,
        )
        _, A_prev = prob_prev.assemble()
        b = b - np.asarray(A_prev.T @ next_lambda_vec, dtype=np.float64).ravel()

    lambda_vec = np.asarray(solver_fn(A_curr.T.tocsc(), b), dtype=np.float64).ravel()
    lambda_blocks = _split_lambda(lambda_vec, prob_curr)
    return lambda_blocks, lambda_vec, prob_curr


def _init_model_parameters_adi(
    setup: SimulationSetup,
    params: Sequence[ModelParameter],
) -> SimulationSetup:
    """Attach coupled ``ADI`` variables for all non-state0 parameters onto a cloned setup."""
    setup_param = setup.copy()
    vals = [p.get_parameter(setup) for p in params]
    ad_vars = init_variables_adi(*vals)
    for p, v_ad in zip(params, ad_vars):
        if p.control_type == "none":
            p.set_parameter(setup_param, v_ad)
    return setup_param


def _partial_wrt_param(
    model_param: Any,
    get_state: Callable[[int], Optional[State]],
    schedule_param: Schedule,
    step_no: int,
    params: Sequence[ModelParameter],
) -> List[Any]:
    """Assemble ``partial F_step / partial theta`` for all ``params``."""
    before = get_state(step_no - 1)
    current = get_state(step_no)
    assert before is not None and current is not None
    dt = float(schedule_param.step.val[step_no])
    ctrl_id = int(schedule_param.step.control[step_no])
    forces = schedule_param.control[ctrl_id].to_forces()

    prob, _ = model_param.get_equations(
        before, current, dt, forces, res_only=True, iteration=1, freeze_controls=True
    )

    is_ctrl = [p.control_type in _CONTROL_PARAM_TYPES for p in params]
    if any(is_ctrl) and "closureWells" in prob.names:
        eq_idx = prob.names.index("closureWells")
        ceq = prob.equations[eq_idx]
        if not is_ad(ceq):
            ceq = ADI(
                value(ceq),
                [csc_matrix((value(ceq).size, p.n_param), dtype=np.float64) for p in params],
            )
        ws_list = current.well_sol
        nw = len(ws_list)
        w_types = [ws.type.lower() for ws in ws_list]
        w_open = [bool(ws.status) for ws in ws_list]

        for p_idx, p in enumerate(params):
            if not is_ctrl[p_idx] or ctrl_id not in p.control_steps:
                continue
            if p.type != "value":
                raise ValueError("Well control parameter of non-value type is not supported.")
            w_sub = list(range(nw)) if p.subset is None else [int(i) for i in p.subset]
            rows: List[int] = []
            cols: List[int] = []
            vals: List[float] = []
            for local_col, wi in enumerate(w_sub):
                if w_open[wi] and w_types[wi] == p.control_type:
                    col = int(p.lumping[local_col]) if p.lumping is not None else local_col
                    rows.append(wi)
                    cols.append(col)
                    vals.append(-1.0)
            ceq.jac[p_idx] = coo_matrix(
                (vals, (rows, cols)), shape=(nw, p.n_param), dtype=np.float64
            ).tocsc()
        prob.equations[eq_idx] = ceq

    return prob.equations


def compute_sensitivities_adjoint_ad(
    setup: SimulationSetup,
    states: Sequence[State],
    parameters: Sequence[ModelParameter],
    get_objective: Callable[[int, Any, State], Any],
    *,
    lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Compute exact parameter sensitivities via discrete reverse-mode adjoints."""
    n_steps = int(setup.schedule.step.val.size)
    if len(states) != n_steps:
        raise ValueError(f"Expected {n_steps} states, got {len(states)}.")

    sens: Dict[str, np.ndarray] = {
        p.name: np.zeros(p.n_param, dtype=np.float64) for p in parameters
    }

    init_params = [p for p in parameters if p.belongs_to == "state0"]
    non_init_params = [p for p in parameters if p.belongs_to != "state0"]

    setup_param = (
        _init_model_parameters_adi(setup, non_init_params) if non_init_params else None
    )

    def get_state(i: int) -> Optional[State]:
        if i < 0:
            return setup.state0
        if i >= n_steps:
            return None
        return states[i]

    lambda_vec: Optional[np.ndarray] = None
    lambda_blocks: List[np.ndarray] = []

    for step in range(n_steps - 1, -1, -1):
        lambda_blocks, lambda_vec, _ = solve_adjoint_step(
            setup.model,
            get_state,
            get_objective,
            setup.schedule,
            lambda_vec,
            step,
            lin_solve=lin_solve,
        )
        if non_init_params and setup_param is not None:
            eq_dth = _partial_wrt_param(
                setup_param.model, get_state, setup_param.schedule, step, non_init_params
            )
            for k, eq_k in enumerate(eq_dth):
                if is_ad(eq_k):
                    lam_k = lambda_blocks[k]
                    for p_idx, p in enumerate(non_init_params):
                        sens[p.name] = sens[p.name] + np.asarray(
                            eq_k.jac[p_idx].T @ lam_k, dtype=np.float64
                        ).ravel()

    if init_params and n_steps > 0:
        dt0 = float(setup.schedule.step.val[0])
        ctrl0 = int(setup.schedule.step.control[0])
        forces0 = setup.schedule.control[ctrl0].to_forces()
        prob0, _ = setup.model.get_equations(
            setup.state0,
            states[0],
            dt0,
            forces0,
            res_only=False,
            iteration=1,
            reverse_mode=True,
            freeze_controls=True,
        )
        var_map = {v.lower(): idx for idx, v in enumerate(prob0.primary_vars)}
        for p in init_params:
            vkey = p.name.lower()
            if vkey not in var_map:
                raise KeyError(f"Initial state parameter {p.name!r} not in primary_vars {prob0.primary_vars}.")
            kn = var_map[vkey]
            g_acc = np.zeros(prob0.equations[0].jac[kn].shape[1], dtype=np.float64)
            for nl, lam_nl in enumerate(lambda_blocks):
                eq_nl = prob0.equations[nl]
                if is_ad(eq_nl):
                    g_acc += np.asarray(eq_nl.jac[kn].T @ lam_nl, dtype=np.float64).ravel()
            if p.type == "multiplier" and p.reference_value is not None:
                sub = slice(None) if p.subset is None else p.subset
                g_sub = g_acc[sub] * p.reference_value
                if p.lumping is not None:
                    sens[p.name] = np.bincount(
                        p.lumping, weights=g_sub, minlength=p.n_param
                    ).astype(np.float64)
                else:
                    sens[p.name] = g_sub
            else:
                sens[p.name] = p.collapse_gradient(g_acc)

    return sens


def compute_gradient_adjoint_ad(
    state0: State,
    states: Sequence[State],
    model: Any,
    schedule: Schedule,
    get_objective: Callable[[int, Any, State], Any],
    *,
    output_per_timestep: bool = False,
    lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
) -> List[np.ndarray]:
    """Compute gradients with respect to well control targets ``W.val``."""
    n_steps = int(schedule.step.val.size)
    if len(states) != n_steps:
        raise ValueError(f"Expected {n_steps} states, got {len(states)}.")

    def get_state(i: int) -> Optional[State]:
        if i < 0:
            return state0
        if i >= n_steps:
            return None
        return states[i]

    grad_steps: List[np.ndarray] = [np.empty(0, dtype=np.float64)] * n_steps
    lambda_vec: Optional[np.ndarray] = None
    for step in range(n_steps - 1, -1, -1):
        lambda_blocks, lambda_vec, prob = solve_adjoint_step(
            model, get_state, get_objective, schedule, lambda_vec, step, lin_solve=lin_solve
        )
        if "well" in prob.types:
            w_idx = prob.types.index("well")
            st = np.array([bool(ws.status) for ws in states[step].well_sol], dtype=bool)
            g = -lambda_blocks[w_idx].copy()
            g[~st] = 0.0
            grad_steps[step] = g
        else:
            grad_steps[step] = np.empty(0, dtype=np.float64)

    if output_per_timestep:
        return grad_steps

    n_ctrl = len(schedule.control)
    ctrl_grads: List[np.ndarray] = []
    for cid in range(n_ctrl):
        idx = np.flatnonzero(schedule.step.control == cid)
        if idx.size == 0:
            nw = len(schedule.control[cid].W or [])
            ctrl_grads.append(np.zeros(nw, dtype=np.float64))
        else:
            acc = np.zeros_like(grad_steps[int(idx[0])])
            for s in idx:
                acc = acc + grad_steps[int(s)]
            ctrl_grads.append(acc)
    return ctrl_grads


def evaluate_match(
    pvec: ArrayLike,
    obj_fn: Callable[..., List[Any]],
    setup: SimulationSetup,
    parameters: Sequence[ModelParameter],
    states_ref: Sequence[Any],
    *,
    gradient: str = "adjoint",
    perturbation_size: float = 1e-7,
    obj_scaling: float = 1.0,
    enforce_bounds: bool = True,
    maximize: bool = False,
    non_linear_solver: Optional[Any] = None,
    lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
) -> Union[float, Tuple[float, np.ndarray, List[List[WellSol]], List[State], SimulationSetup]]:
    """Simulate ``setup`` at scaled parameters ``pvec`` and return misfit + gradient."""
    p_arr = np.asarray(pvec, dtype=np.float64).ravel().copy()
    if enforce_bounds:
        p_arr = np.clip(p_arr, 0.0, 1.0)

    n_params = [p.n_param for p in parameters]
    setup_new = setup.copy()
    pvals: List[np.ndarray] = []
    offset = 0
    for p, n_p in zip(parameters, n_params):
        ps_chunk = p_arr[offset : offset + n_p]
        offset += n_p
        pval = p.unscale(ps_chunk)
        pvals.append(pval)
        p.set_parameter(setup_new, pval)

    well_sols, states, rep = simulate_schedule_ad(
        setup_new.state0, setup_new.model, setup_new.schedule, non_linear_solver=non_linear_solver
    )
    if rep["Failure"]:
        raise RuntimeError("Forward simulation failed inside evaluate_match.")

    misfit_terms = obj_fn(
        setup_new.model, states, setup_new.schedule, states_ref, compute_partials=False
    )
    sign = -1.0 if maximize else 1.0
    misfit_val = sign * float(np.sum([float(np.asarray(t).ravel()[0]) for t in misfit_terms])) / float(obj_scaling)

    g_mode = gradient.lower()
    if g_mode == "none":
        return misfit_val

    if g_mode == "adjoint":
        def _step_obj(tstep: int, model: Any, state: State) -> List[Any]:
            return obj_fn(
                model,
                states,
                setup_new.schedule,
                states_ref,
                compute_partials=True,
                t_step=tstep,
                state=state,
                from_states=False,
            )

        sens = compute_sensitivities_adjoint_ad(
            setup_new, states, parameters, _step_obj, lin_solve=lin_solve
        )
        scaled_parts = [
            sign * p.scale_gradient(sens[p.name], pv_k) / float(obj_scaling)
            for p, pv_k in zip(parameters, pvals)
        ]
        grad_vec = np.concatenate(scaled_parts) if scaled_parts else np.empty(0, dtype=np.float64)
    elif g_mode == "perturbation":
        grad_vec = np.zeros_like(p_arr)
        for i in range(p_arr.size):
            p_pert = p_arr.copy()
            p_pert[i] += perturbation_size
            val_p = evaluate_match(
                p_pert,
                obj_fn,
                setup,
                parameters,
                states_ref,
                gradient="none",
                obj_scaling=obj_scaling,
                enforce_bounds=False,
                maximize=maximize,
                non_linear_solver=non_linear_solver,
            )
            grad_vec[i] = (float(val_p) - misfit_val) / perturbation_size
    else:
        raise ValueError(f"Unknown gradient mode {gradient!r}.")

    return misfit_val, grad_vec, well_sols, states, setup_new


def make_scipy_objective(
    obj_fn: Callable[..., List[Any]],
    setup: SimulationSetup,
    parameters: Sequence[ModelParameter],
    states_ref: Sequence[Any],
    *,
    obj_scaling: float = 1.0,
    non_linear_solver: Optional[Any] = None,
    lin_solve: Optional[Callable[[csc_matrix, np.ndarray], np.ndarray]] = None,
) -> Callable[[ArrayLike], Tuple[float, np.ndarray]]:
    """Wrap ``evaluate_match`` as ``f(p) -> (misfit, grad)`` for ``scipy.optimize.minimize``."""

    def _objective(pvec: ArrayLike) -> Tuple[float, np.ndarray]:
        val, grad, _, _, _ = evaluate_match(
            pvec,
            obj_fn,
            setup,
            parameters,
            states_ref,
            gradient="adjoint",
            obj_scaling=obj_scaling,
            enforce_bounds=True,
            maximize=False,
            non_linear_solver=non_linear_solver,
            lin_solve=lin_solve,
        )
        return float(val), grad

    return _objective


__all__ = [
    "SimulationSetup",
    "init_state_ad",
    "ModelParameter",
    "add_parameter",
    "get_scaled_parameter_vector",
    "match_observed_ow",
    "solve_adjoint_step",
    "compute_sensitivities_adjoint_ad",
    "compute_gradient_adjoint_ad",
    "evaluate_match",
    "make_scipy_objective",
]
