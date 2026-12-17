"""Economic NPV objective, water-cut constraints, KS aggregation, and reactive shut-in.

Ports and fixes MRST ``NPVOW.m`` (correcting the upstream line-96 ``any(~sgnCh)``
crossflow penalty bug), ``controlLogicFunc.m``, Kreisselmeier-Steinhauser (KS)
smooth maximum constraint aggregation, and analytical step partials for
Multi-RHS adjoint optimization.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pymrst.ad.adjoint import _copy_schedule, _copy_well
from pymrst.ad.solver import NonLinearSolver, Schedule
from pymrst.core.state import State, WellSol
from pymrst.units import day, stb

ArrayLike = Any
_DAYS_PER_YEAR = 365.0


def npv_ow(
    states: Sequence[State],
    schedule: Schedule,
    *,
    oil_price: float = 126.0,
    water_prod_cost: float = 19.0,
    water_inj_cost: float = 6.0,
    discount_factor: float = 0.10,
    unit: str = "m3",
    sign_change_penalty: float = 0.0,
    compute_partials: bool = False,
    t_step: Optional[int] = None,
    nc: int = 0,
    return_step_cashflows: bool = False,
) -> Union[float, np.ndarray, Tuple[float, np.ndarray]]:
    """Evaluate discounted Oil-Water Net Present Value or its step state partials.

    Parameters
    ----------
    states:
        Converged states across the full schedule (length ``n_steps``).
    schedule:
        Simulation schedule supplying ``step.val`` [s].
    oil_price, water_prod_cost, water_inj_cost:
        Prices/costs in ``$/m3`` (default, ``unit='m3'``) or ``$/stb`` (``unit='stb'``).
    discount_factor:
        Annual discount fraction (e.g. ``0.10`` for 10%/yr).
    unit:
        ``"m3"`` or ``"stb"``.
    sign_change_penalty:
        Optional crossflow penalty multiplier when any active well reverses flow sign.
        Fixes MRST ``NPVOW.m:96`` (uses ``np.any(sgn_ch)`` rather than ``any(~sgnCh)``).
    compute_partials:
        When ``True``, returns 1D partial derivative vector ``d(NPV)/dx_{t_step}`` of
        length ``2*nc + 3*nw`` matching ``[p, sW, qWs, qOs, bhp]``.
    """
    u_low = str(unit).lower()
    if u_low == "m3":
        scale_vol = 1.0
    elif u_low == "stb":
        scale_vol = 1.0 / stb
    else:
        raise ValueError(f"Unsupported volume unit {unit!r}; expected 'm3' or 'stb'.")

    p_o = float(oil_price) * scale_vol
    c_wp = float(water_prod_cost) * scale_vol
    c_wi = float(water_inj_cost) * scale_vol
    d_fac = float(discount_factor)
    pen = abs(float(sign_change_penalty))

    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    n_steps = int(dts.size)
    if len(states) != n_steps:
        raise ValueError(f"Expected {n_steps} states, got {len(states)}.")

    t_cum = np.cumsum(dts)
    year_s = _DAYS_PER_YEAR * day

    if compute_partials:
        if t_step is None:
            raise ValueError("t_step must be provided when compute_partials=True.")
        step = int(t_step)
        st = states[step]
        nw = len(st.well_sol)
        n_tot = 2 * int(nc) + 3 * nw
        grad_x = np.zeros(n_tot, dtype=np.float64)
        if nw == 0:
            return grad_x

        dt_s = float(dts[step])
        disc_s = (1.0 + d_fac) ** (-float(t_cum[step]) / year_s) if d_fac != 0.0 else 1.0
        fac = dt_s * disc_s

        qws = np.array([ws.qWs for ws in st.well_sol], dtype=np.float64)
        signs = np.array([ws.sign for ws in st.well_sol], dtype=np.float64)
        active = np.array([bool(ws.status) for ws in st.well_sol], dtype=bool)

        off_qw = 2 * int(nc)
        off_qo = 2 * int(nc) + nw

        # d(cf)/dqWs = -c_wi * dt * disc (if qWs >= 0) or +c_wp * dt * disc (if qWs < 0)
        is_inj = qws >= 0.0
        dg_qw = np.where(is_inj, -c_wi, c_wp) * fac
        dg_qo = np.full(nw, -p_o * fac, dtype=np.float64)

        if pen != 0.0:
            sgn_ch = active & (qws * signs < 0.0)
            if np.any(sgn_ch):
                pen_rate = pen * (c_wp + c_wi) * fac
                dg_qw = np.where(
                    sgn_ch,
                    dg_qw - pen_rate * np.sign(qws),
                    dg_qw,
                )

        dg_qw[~active] = 0.0
        dg_qo[~active] = 0.0

        grad_x[off_qw : off_qw + nw] = dg_qw
        grad_x[off_qo : off_qo + nw] = dg_qo
        return grad_x

    step_cfs = np.zeros(n_steps, dtype=np.float64)
    for i in range(n_steps):
        st = states[i]
        dt_i = float(dts[i])
        disc_i = (1.0 + d_fac) ** (-float(t_cum[i]) / year_s) if d_fac != 0.0 else 1.0
        fac = dt_i * disc_i

        active = np.array([bool(ws.status) for ws in st.well_sol], dtype=bool)
        if not np.any(active):
            continue
        qws = np.array([ws.qWs for ws in st.well_sol], dtype=np.float64)
        qos = np.array([ws.qOs for ws in st.well_sol], dtype=np.float64)
        signs = np.array([ws.sign for ws in st.well_sol], dtype=np.float64)

        qw_inj = np.where(active & (qws >= 0.0), qws, 0.0)
        qw_prod = np.where(active & (qws < 0.0), -qws, 0.0)
        qo_prod = np.where(active, -qos, 0.0)

        cf_i = fac * float(
            np.sum(p_o * qo_prod - c_wp * qw_prod - c_wi * qw_inj)
        )

        # Fixed MRST NPVOW.m:96 bug: trigger whenever ANY active well experiences sign change
        if pen != 0.0:
            sgn_ch = active & (qws * signs < 0.0)
            if np.any(sgn_ch):
                cf_i -= fac * pen * (c_wp + c_wi) * float(np.sum(np.abs(qws[sgn_ch])))

        step_cfs[i] = cf_i

    total_npv = float(np.sum(step_cfs))
    if return_step_cashflows:
        return total_npv, step_cfs
    return total_npv


def step_production_metrics(
    states: Sequence[State],
    schedule: Schedule,
    *,
    oil_price: float = 126.0,
    water_prod_cost: float = 19.0,
    water_inj_cost: float = 6.0,
    discount_factor: float = 0.10,
    early_window_days: float = 1800.0,
) -> Dict[str, Any]:
    """Compute comprehensive field & well production, water-cut, and NPV metrics."""
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    dt_days = dts / day
    t_days = np.cumsum(dt_days)
    n_steps = int(dts.size)
    if len(states) != n_steps or n_steps == 0:
        raise ValueError(f"Expected {n_steps} non-empty states, got {len(states)}.")

    nw = len(states[0].well_sol)
    well_names = [str(ws.name) for ws in states[0].well_sol]
    signs = np.array([int(ws.sign) for ws in states[0].well_sol], dtype=np.intp)
    inj_mask = signs > 0
    prod_mask = signs < 0

    qWs = np.zeros((n_steps, nw), dtype=np.float64)
    qOs = np.zeros((n_steps, nw), dtype=np.float64)
    bhp = np.zeros((n_steps, nw), dtype=np.float64)
    status = np.zeros((n_steps, nw), dtype=bool)
    wtype = np.empty((n_steps, nw), dtype="U16")

    for i, st in enumerate(states):
        for j, ws in enumerate(st.well_sol):
            qWs[i, j] = float(ws.qWs)
            qOs[i, j] = float(ws.qOs)
            bhp[i, j] = float(ws.pressure)
            status[i, j] = bool(ws.status)
            wtype[i, j] = str(ws.type)

    # Producer rates in m3/day (positive = production; 0 when shut)
    prod_qo_m3d = np.where(status[:, prod_mask], -qOs[:, prod_mask], 0.0) * day
    prod_qw_m3d = np.where(status[:, prod_mask], -qWs[:, prod_mask], 0.0) * day
    inj_qw_m3d = np.where(status[:, inj_mask], qWs[:, inj_mask], 0.0) * day

    fopr = np.sum(prod_qo_m3d, axis=1)
    fwpr = np.sum(prod_qw_m3d, axis=1)
    fwir = np.sum(inj_qw_m3d, axis=1)

    fopr_pos = np.maximum(fopr, 0.0)
    fwpr_pos = np.maximum(fwpr, 0.0)
    fliq_pos = fopr_pos + fwpr_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        fwct = np.where(fliq_pos > 1e-12, fwpr_pos / fliq_pos, 0.0)

    p_qo_pos = np.maximum(prod_qo_m3d, 0.0)
    p_qw_pos = np.maximum(prod_qw_m3d, 0.0)
    p_liq_pos = p_qo_pos + p_qw_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        per_well_wct_prod = np.where(p_liq_pos > 1e-12, p_qw_pos / p_liq_pos, 0.0)

    cum_oil = float(np.sum(fopr * dt_days))
    cum_wp = float(np.sum(fwpr * dt_days))
    cum_wi = float(np.sum(fwir * dt_days))

    npv_disc, cf_disc = npv_ow(
        states,
        schedule,
        oil_price=oil_price,
        water_prod_cost=water_prod_cost,
        water_inj_cost=water_inj_cost,
        discount_factor=discount_factor,
        unit="m3",
        return_step_cashflows=True,
    )
    npv_undisc, cf_undisc = npv_ow(
        states,
        schedule,
        oil_price=oil_price,
        water_prod_cost=water_prod_cost,
        water_inj_cost=water_inj_cost,
        discount_factor=0.0,
        unit="m3",
        return_step_cashflows=True,
    )

    early_mask = t_days <= float(early_window_days) + 1e-6
    max_fwct_early = float(np.max(fwct[early_mask])) if np.any(early_mask) else 0.0
    fwct_at_early = float(fwct[early_mask][-1]) if np.any(early_mask) else 0.0
    fwct_end = float(fwct[-1])

    # Shut-in summary per well
    shut_events: List[Dict[str, Any]] = []
    for j, wname in enumerate(well_names):
        closed_idx = np.flatnonzero(~status[:, j])
        if closed_idx.size > 0 and bool(status[0, j]):
            k0 = int(closed_idx[0])
            shut_events.append(
                {
                    "well": wname,
                    "first_shut_step": k0,
                    "first_shut_day": float(t_days[k0]),
                }
            )

    return {
        "well_names": well_names,
        "well_signs": signs,
        "t_days": t_days,
        "dt_days": dt_days,
        "qWs": qWs,
        "qOs": qOs,
        "bhp": bhp,
        "status": status,
        "wtype": wtype,
        "FOPR": fopr,
        "FWPR": fwpr,
        "FWCT": fwct,
        "FWIR": fwir,
        "prod_names": [well_names[i] for i in np.flatnonzero(prod_mask)],
        "inj_names": [well_names[i] for i in np.flatnonzero(inj_mask)],
        "prod_qo_m3d": prod_qo_m3d,
        "prod_qw_m3d": prod_qw_m3d,
        "prod_wct": per_well_wct_prod,
        "inj_qw_m3d": inj_qw_m3d,
        "cum_oil_m3": cum_oil,
        "cum_water_prod_m3": cum_wp,
        "cum_water_inj_m3": cum_wi,
        "npv_disc": float(npv_disc),
        "npv_undisc": float(npv_undisc),
        "step_cf_disc": cf_disc,
        "cum_cf_disc": np.cumsum(cf_disc),
        "step_cf_undisc": cf_undisc,
        "cum_cf_undisc": np.cumsum(cf_undisc),
        "early_window_days": float(early_window_days),
        "max_fwct_early": max_fwct_early,
        "fwct_at_early": fwct_at_early,
        "fwct_end": fwct_end,
        "shut_in_events": shut_events,
    }


def watercut_constraint_step(
    state: State,
    *,
    wcut_max: float = 0.85,
    mode: str = "field",
    well_indices: Optional[Sequence[int]] = None,
    eps_flow: float = 1e-12,
    nc: int = 0,
) -> Tuple[Any, np.ndarray]:
    """Evaluate water-cut constraint ``c = WCT - wcut_max <= 0`` and exact state partials.

    Returns ``(c_val, grad_x)`` where for ``mode="field"``, ``c_val`` is float and
    ``grad_x`` has shape ``(2*nc + 3*nw,)``; for ``mode="producers"``, ``c_val`` has
    shape ``(n_sel,)`` and ``grad_x`` has shape ``(2*nc + 3*nw, n_sel)``.
    """
    nw = len(state.well_sol)
    n_tot = 2 * int(nc) + 3 * nw
    m_low = str(mode).lower()

    if well_indices is None:
        sel = [j for j, ws in enumerate(state.well_sol) if ws.sign < 0]
    else:
        sel = [int(j) for j in well_indices]

    if m_low == "field":
        grad_x = np.zeros(n_tot, dtype=np.float64)
        if not sel:
            return -float(wcut_max), grad_x

        sel_arr = np.asarray(sel, dtype=np.intp)
        active = np.array([bool(state.well_sol[j].status) for j in sel_arr], dtype=bool)
        qws = np.array([float(state.well_sol[j].qWs) for j in sel_arr], dtype=np.float64)
        qos = np.array([float(state.well_sol[j].qOs) for j in sel_arr], dtype=np.float64)

        w_mask = active & (qws < 0.0)
        o_mask = active & (qos < 0.0)

        qw_sum = float(np.sum(np.where(w_mask, -qws, 0.0)))
        qo_sum = float(np.sum(np.where(o_mask, -qos, 0.0)))
        ql_tot = qw_sum + qo_sum + float(eps_flow)

        wct = qw_sum / ql_tot
        c_val = wct - float(wcut_max)

        inv_ql2 = 1.0 / (ql_tot * ql_tot)
        off_qw = 2 * int(nc)
        off_qo = 2 * int(nc) + nw

        # d(wct)/dqWs[j] = d(wct)/d(qw_sum) * (-1) = -(qo_sum + eps_flow) / ql_tot^2
        # d(wct)/dqOs[j] = d(wct)/d(qo_sum) * (-1) = +qw_sum / ql_tot^2
        dg_dqw = -(qo_sum + float(eps_flow)) * inv_ql2
        dg_dqo = qw_sum * inv_ql2
        for local_i, j in enumerate(sel_arr):
            if w_mask[local_i]:
                grad_x[off_qw + j] = dg_dqw
            if o_mask[local_i]:
                grad_x[off_qo + j] = dg_dqo
        return float(c_val), grad_x

    if m_low == "producers":
        n_sel = len(sel)
        c_vec = np.full(n_sel, -float(wcut_max), dtype=np.float64)
        grad_mat = np.zeros((n_tot, n_sel), dtype=np.float64)
        off_qw = 2 * int(nc)
        off_qo = 2 * int(nc) + nw

        for col, j in enumerate(sel):
            ws = state.well_sol[j]
            if not ws.status:
                continue
            qw = -float(ws.qWs) if ws.qWs < 0.0 else 0.0
            qo = -float(ws.qOs) if ws.qOs < 0.0 else 0.0
            ql = qw + qo + float(eps_flow)
            c_vec[col] = qw / ql - float(wcut_max)
            inv_ql2 = 1.0 / (ql * ql)
            if ws.qWs < 0.0:
                grad_mat[off_qw + j, col] = -(qo + float(eps_flow)) * inv_ql2
            if ws.qOs < 0.0:
                grad_mat[off_qo + j, col] = qw * inv_ql2
        return c_vec, grad_mat

    raise ValueError(f"Unsupported watercut constraint mode {mode!r}; expected 'field' or 'producers'.")


def ks_aggregate(c_vals: ArrayLike, beta: float = 150.0) -> float:
    """Numerically stable Kreisselmeier-Steinhauser smooth maximum approximation."""
    c = np.asarray(c_vals, dtype=np.float64).ravel()
    if c.size == 0:
        return 0.0
    b = float(beta)
    m = float(np.max(c))
    return float(m + np.log(np.sum(np.exp(b * (c - m)))) / b)


def ks_weights(c_vals: ArrayLike, beta: float = 150.0) -> np.ndarray:
    """Exact softmax derivative weights ``d(KS(c))/dc_i``."""
    c = np.asarray(c_vals, dtype=np.float64).ravel()
    if c.size == 0:
        return np.empty(0, dtype=np.float64)
    b = float(beta)
    m = float(np.max(c))
    ex = np.exp(b * (c - m))
    return ex / float(np.sum(ex))


def temporal_smoothness_penalty(
    u_2d: ArrayLike, weight: float = 0.0
) -> Tuple[float, np.ndarray]:
    """Quadratic temporal rate-variation penalty ``0.5 * w * sum((u[1:] - u[:-1])^2)``."""
    u = np.asarray(u_2d, dtype=np.float64)
    w = float(weight)
    if w == 0.0 or u.shape[0] < 2:
        return 0.0, np.zeros_like(u)
    diff = u[1:] - u[:-1]
    val = 0.5 * w * float(np.sum(diff * diff))
    grad = np.zeros_like(u)
    grad[:-1] -= w * diff
    grad[1:] += w * diff
    return val, grad


def make_reactive_wcut_control_logic(
    *,
    wcut_lim: float = 0.85,
    close_on_sign_change: bool = False,
    min_step: int = 0,
) -> Callable[[State, Schedule, int], Schedule]:
    """Create MRST ``controlLogicFunc.m``-style reactive high-water-cut producer shut-in callback.

    Once a producer exceeds ``wcut_lim`` at step ``step_idx >= min_step``, it is
    permanently shut in (``w.status = False``) for all remaining timesteps
    ``step_idx + 1 .. n_steps - 1``, while leaving all earlier control objects
    untouched.

    The returned callable exposes ``.shut_in_events`` listing triggered shut-ins.
    """
    shut_events: List[Dict[str, Any]] = []
    shut_wells = set()

    def _logic(state: State, schedule: Schedule, step_idx: int) -> Schedule:
        n_steps = int(schedule.step.val.size)
        if step_idx < int(min_step) or step_idx >= n_steps - 1:
            return schedule

        newly_shut: List[Tuple[int, str, float]] = []
        for j, ws in enumerate(state.well_sol):
            if not ws.status or ws.sign >= 0 or j in shut_wells:
                continue
            qw = max(-float(ws.qWs), 0.0)
            qo = max(-float(ws.qOs), 0.0)
            ql = qw + qo
            wct = (qw / ql) if ql > 1e-12 else 0.0
            crossflow = bool(close_on_sign_change and ws.qWs > 1e-12)
            if (ql > 1e-12 and wct >= float(wcut_lim)) or crossflow:
                newly_shut.append((j, str(ws.name), float(wct)))

        if not newly_shut:
            return schedule

        t_day = float(np.sum(schedule.step.val[: step_idx + 1]) / day)

        # Ensure future steps own an independent Control object before mutating W.status
        shared_with_past = set(int(c) for c in schedule.step.control[: step_idx + 1])
        remap: Dict[int, int] = {}

        for future_pos in range(step_idx + 1, n_steps):
            cid = int(schedule.step.control[future_pos])
            if cid in remap:
                schedule.step.control[future_pos] = remap[cid]
                continue
            if cid in shared_with_past:
                old_c = schedule.control[cid]
                new_c = type(old_c)(
                    W=None if old_c.W is None else [_copy_well(w) for w in old_c.W],
                    bc=old_c.bc,
                    src=old_c.src,
                )
                new_cid = len(schedule.control)
                schedule.control.append(new_c)
                remap[cid] = new_cid
                schedule.step.control[future_pos] = new_cid
            else:
                # Safe to mutate in-place since only future steps reference cid
                remap[cid] = cid

        # Close triggered wells on every future control id present in step.control[step_idx+1:]
        unique_future_cids = set(int(c) for c in schedule.step.control[step_idx + 1 :])
        for cid in unique_future_cids:
            W_list = schedule.control[cid].W
            if W_list is None:
                continue
            for j, _, _ in newly_shut:
                W_list[j].status = False

        for j, wname, wct in newly_shut:
            shut_wells.add(j)
            shut_events.append(
                {
                    "step_triggered": int(step_idx),
                    "t_days": t_day,
                    "well_index": int(j),
                    "well": wname,
                    "wct_at_trigger": float(wct),
                }
            )
        return schedule

    _logic.shut_in_events = shut_events  # type: ignore[attr-defined]
    return _logic


def simulate_schedule_with_control_logic(
    init_state: State,
    model: Any,
    schedule: Schedule,
    *,
    non_linear_solver: Optional[NonLinearSolver] = None,
    control_logic: Optional[Callable[[State, Schedule, int], Schedule]] = None,
) -> Tuple[List[List[WellSol]], List[State], Dict[str, Any]]:
    """Run standard AD ``NonLinearSolver`` with optional reactive ``control_logic``.

    Used for 3D fine-scale Egg validation of reactive producer shut-in without
    modifying ``pymrst/ad/solver.py``.
    """
    solver = NonLinearSolver() if non_linear_solver is None else non_linear_solver
    eff_schedule = _copy_schedule(schedule) if control_logic is not None else schedule
    n_steps = int(eff_schedule.step.val.size)

    well_sols: List[List[WellSol]] = []
    states: List[State] = []
    step_reports: List[Dict[str, Any]] = []

    state = init_state.copy()
    failure = False
    total_iters = 0
    total_cuts = 0

    for i in range(n_steps):
        ctrl_id = int(eff_schedule.step.control[i])
        forces = eff_schedule.control[ctrl_id].to_forces()
        dt = float(eff_schedule.step.val[i])

        state, rep = solver.solve_timestep(state, dt, model, forces)
        step_reports.append(rep)
        total_iters += int(rep["Iterations"])
        total_cuts += int(rep["TimestepCuts"])
        if not rep["Converged"]:
            warnings.warn(
                f"Nonlinear solver aborted at step {i}; returning incomplete results.",
                UserWarning,
            )
            failure = True
            break

        states.append(state)
        well_sols.append([ws.copy() for ws in state.well_sol])

        if control_logic is not None:
            eff_schedule = control_logic(state, eff_schedule, i)

    return (
        well_sols,
        states,
        {
            "Failure": failure,
            "ControlstepReports": step_reports,
            "EffectiveSchedule": eff_schedule,
            "TotalIterations": total_iters,
            "TotalCuts": total_cuts,
        },
    )


__all__ = [
    "npv_ow",
    "step_production_metrics",
    "watercut_constraint_step",
    "ks_aggregate",
    "ks_weights",
    "temporal_smoothness_penalty",
    "make_reactive_wcut_control_logic",
    "simulate_schedule_with_control_logic",
]
