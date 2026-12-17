"""Closed-Loop Reservoir Management (CLRM): schedule continuation, MPC & twin orchestrator.

Provides exact schedule and control-spec slicing, time-shifted discounted NPV
economics with analytical state partials, remaining-horizon ensemble & Multi-RHS
adjoint evaluators, receding-horizon MPC optimization (adjoint KS-SLSQP and EnOpt),
and the full closed-loop ES-MDA + MPC orchestration loop.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pymrst.ad.adjoint import SimulationSetup, _copy_well
from pymrst.ad.solver import Control, Schedule, StepSpec, simulate_schedule_ad
from pymrst.core.state import State
from pymrst.opt.assimilation import (
    MemberParameterTransform,
    WellObservationSpec,
    assimilate_ensemble_esmda,
    build_graph_localization,
    compute_data_mismatch,
    extract_well_observations,
    generate_synthetic_observations,
)
from pymrst.opt.controls import InjectorRateControlSpec
from pymrst.opt.enopt import solve_enopt
from pymrst.opt.ensemble import (
    GeologicalEnsemble,
    RealizationMember,
    _DEFAULT_ECON,
    _apply_member_to_setup,
    _apply_member_wi_to_schedule,
    _resolve_opt_indices,
    _single_thread_blas,
)
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.objectives import (
    ks_aggregate,
    ks_weights,
    step_production_metrics,
    temporal_smoothness_penalty,
    watercut_constraint_step,
)
from pymrst.opt.optimizers import solve_ks_slsqp
from pymrst.opt.risk import (
    cvar_upper,
    mean_cvar_value_and_weights,
    project_controls_feasible,
    smooth_cvar_upper,
)
from pymrst.units import barsa, day, stb

ArrayLike = Any
_DAYS_PER_YEAR = 365.0


def slice_schedule(
    schedule: Schedule,
    start_step: int,
    end_step: Optional[int] = None,
) -> Schedule:
    """Slice ``schedule.step[start_step:end_step]`` cloning referenced Controls and remapping control IDs ``0..K-1``."""
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    ctrl_ids = np.asarray(schedule.step.control, dtype=np.intp).ravel()
    n_steps = int(dts.size)
    if ctrl_ids.size != n_steps:
        raise ValueError(
            f"schedule.step.val ({n_steps}) and schedule.step.control ({ctrl_ids.size}) length mismatch."
        )

    s0 = int(start_step)
    s1 = n_steps if end_step is None else int(end_step)
    if s0 < 0 or s1 > n_steps or s0 >= s1:
        raise ValueError(
            f"Invalid schedule slice [{start_step}, {end_step}) for schedule of length {n_steps}."
        )

    old_to_new: Dict[int, int] = {}
    new_ctrls: List[Control] = []
    new_step_ctrl = np.empty(s1 - s0, dtype=np.intp)
    n_ctrl_orig = len(schedule.control)

    for idx, s in enumerate(range(s0, s1)):
        old_cid = int(ctrl_ids[s])
        if old_cid < 0 or old_cid >= n_ctrl_orig:
            raise IndexError(
                f"Step {s} references out-of-range control ID {old_cid} (n_controls={n_ctrl_orig})."
            )
        if old_cid not in old_to_new:
            src_c = schedule.control[old_cid]
            cloned_c = Control(
                W=None if src_c.W is None else [_copy_well(w) for w in src_c.W],
                bc=src_c.bc,
                src=src_c.src,
            )
            old_to_new[old_cid] = len(new_ctrls)
            new_ctrls.append(cloned_c)
        new_step_ctrl[idx] = old_to_new[old_cid]

    return Schedule(
        control=new_ctrls,
        step=StepSpec(val=dts[s0:s1].copy(), control=new_step_ctrl),
    )


def slice_control_spec(
    spec: InjectorRateControlSpec,
    start_period: int,
    end_period: Optional[int] = None,
    *,
    template_schedule: Optional[Schedule] = None,
) -> InjectorRateControlSpec:
    """Build ``InjectorRateControlSpec`` for periods ``[start_period, end_period)``.

    Verifies exact step-to-period alignment with ``spec.dts[start_step:end_step]``.
    """
    p0 = int(start_period)
    p1 = int(spec.n_ctrl) if end_period is None else int(end_period)
    if p0 < 0 or p1 > int(spec.n_ctrl) or p0 >= p1:
        raise ValueError(
            f"Invalid period slice [{start_period}, {end_period}) for n_ctrl={spec.n_ctrl}."
        )

    step_mask = (spec.step_to_ctrl >= p0) & (spec.step_to_ctrl < p1)
    step_idx = np.flatnonzero(step_mask)
    if step_idx.size == 0:
        raise ValueError(
            f"No timesteps map to period slice [{p0}, {p1})."
        )

    start_step = int(step_idx[0])
    end_step = int(step_idx[-1]) + 1
    if step_idx.size != (end_step - start_step):
        raise ValueError(
            f"Timesteps for period slice [{p0}, {p1}) are not contiguous."
        )

    sub_step_to_ctrl = (spec.step_to_ctrl[start_step:end_step] - p0).astype(np.intp)
    if np.any(np.diff(sub_step_to_ctrl) < 0):
        raise ValueError(
            "spec.step_to_ctrl must be non-decreasing across the sliced period range."
        )
    for pid in range(p1 - p0):
        if not np.any(sub_step_to_ctrl == pid):
            raise ValueError(
                f"Period {p0 + pid} has zero assigned timesteps in spec.step_to_ctrl."
            )

    expected_dts = spec.dts[start_step:end_step]
    n_sub_steps = int(expected_dts.size)

    if template_schedule is not None:
        tmpl_dts = np.asarray(template_schedule.step.val, dtype=np.float64).ravel()
        if tmpl_dts.size == n_sub_steps:
            if not np.allclose(tmpl_dts, expected_dts, rtol=1e-12, atol=1e-12):
                raise ValueError(
                    "template_schedule.step.val does not align with spec.dts[start_step:end_step]."
                )
            sliced_tmpl = slice_schedule(template_schedule, 0, n_sub_steps)
        elif tmpl_dts.size == spec.n_steps:
            if not np.allclose(tmpl_dts[start_step:end_step], expected_dts, rtol=1e-12, atol=1e-12):
                raise ValueError(
                    "template_schedule.step.val[start_step:end_step] does not align with spec.dts."
                )
            sliced_tmpl = slice_schedule(template_schedule, start_step, end_step)
        else:
            raise ValueError(
                f"template_schedule length ({tmpl_dts.size}) matches neither sliced steps ({n_sub_steps}) "
                f"nor full spec steps ({spec.n_steps})."
            )
    else:
        sliced_tmpl = slice_schedule(spec.template_schedule, start_step, end_step)

    n_rem_ctrl = p1 - p0
    rem_spec = InjectorRateControlSpec(
        sliced_tmpl,
        n_ctrl_periods=n_rem_ctrl,
        injector_indices=spec.inj_indices.copy(),
        rate_bounds=(spec.q_lo.copy(), spec.q_hi.copy()),
        total_inj_max=spec.total_inj_max,
        total_inj_eq=spec.total_inj_eq,
        ramp_max=spec.ramp_max,
        bhp_limit=spec.bhp_limit,
    )

    # Enforce exact step-to-period alignment with the parent spec even for non-uniform periods
    if not np.array_equal(rem_spec.step_to_ctrl, sub_step_to_ctrl):
        rem_spec.step_to_ctrl = sub_step_to_ctrl.copy()
        period_edges = [0.0]
        for cid in range(n_rem_ctrl):
            cid_steps = np.flatnonzero(sub_step_to_ctrl == cid)
            period_edges.append(float(rem_spec.t_cum[int(cid_steps[-1])]))
        rem_spec.period_edges = np.asarray(period_edges, dtype=np.float64)

        ctrls: List[Control] = []
        for cid in range(n_rem_ctrl):
            s_rep = int(np.flatnonzero(sub_step_to_ctrl == cid)[0])
            src_c = sliced_tmpl.control[int(sliced_tmpl.step.control[s_rep])]
            ctrls.append(
                Control(
                    W=None if src_c.W is None else [_copy_well(w) for w in src_c.W],
                    bc=src_c.bc,
                    src=src_c.src,
                )
            )
        rem_spec.template_schedule = Schedule(
            control=ctrls,
            step=StepSpec(val=rem_spec.dts.copy(), control=sub_step_to_ctrl.copy()),
        )

    return rem_spec


def npv_ow_offset(
    states: Sequence[State],
    schedule: Schedule,
    *,
    time_offset: float = 0.0,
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
    """Discounted Oil-Water NPV & step partials shifted by elapsed ``time_offset`` [s]."""
    t_off = float(time_offset)
    if not np.isfinite(t_off) or t_off < -1e-12:
        raise ValueError(f"time_offset must be finite and >= 0, got {time_offset!r}.")
    t_off = max(0.0, t_off)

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

    t_cum = t_off + np.cumsum(dts)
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

        if pen != 0.0:
            sgn_ch = active & (qws * signs < 0.0)
            if np.any(sgn_ch):
                cf_i -= fac * pen * (c_wp + c_wi) * float(np.sum(np.abs(qws[sgn_ch])))

        step_cfs[i] = cf_i

    total_npv = float(np.sum(step_cfs))
    if return_step_cashflows:
        return total_npv, step_cfs
    return total_npv


def _compute_remaining_early_steps(
    schedule: Schedule,
    time_offset: float,
    early_steps: Optional[Sequence[int]],
    early_days: float,
) -> List[int]:
    if early_steps is not None:
        return [int(s) for s in early_steps]
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    t_abs_days = (float(time_offset) + np.cumsum(dts)) / day
    return [int(i) for i in np.flatnonzero(t_abs_days <= float(early_days) + 1e-6)]


def _failed_remaining_member_dict(
    member: RealizationMember,
    rem_spec: InjectorRateControlSpec,
    n_early: int,
    wct_limit: float,
    compute_grad_npv: bool,
    ks_period_groups: Optional[Sequence[Sequence[int]]],
) -> Dict[str, Any]:
    n_ks = len(ks_period_groups) if ks_period_groups is not None else 0
    return {
        "realization_id": member.realization_id,
        "index": int(member.index),
        "weight": float(member.weight),
        "failed": True,
        "npv_disc": -1e12,
        "npv_undisc": -1e12,
        "cum_oil_m3": 0.0,
        "cum_water_prod_m3": 0.0,
        "cum_water_inj_m3": 0.0,
        "max_fwct_early": 1.0 if n_early > 0 else 0.0,
        "fwct_end": 1.0,
        "max_inj_bhp_bar": 0.0,
        "c_early": np.full(n_early, 1.0 - float(wct_limit), dtype=np.float64),
        "g_ks": np.ones(n_ks, dtype=np.float64) if ks_period_groups is not None else None,
        "grad_npv_u": np.zeros(rem_spec.dim, dtype=np.float64) if compute_grad_npv else None,
        "J_ks_u": np.zeros((n_ks, rem_spec.dim), dtype=np.float64)
        if ks_period_groups is not None
        else None,
    }


def evaluate_remaining_member(
    member: RealizationMember,
    base_setup: SimulationSetup,
    state_curr: State,
    rem_schedule_template: Schedule,
    rem_spec: InjectorRateControlSpec,
    u_rem: ArrayLike,
    *,
    time_offset: float,
    econ: Dict[str, float],
    wct_limit: float = 0.85,
    early_steps: Optional[Sequence[int]] = None,
    early_days: float = 1800.0,
    compute_grad_npv: bool = False,
    ks_beta: float = 150.0,
    ks_period_groups: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Run isolated forward + optional Multi-RHS adjoint from ``state_curr`` over remaining horizon."""
    u_c = np.clip(np.asarray(u_rem, dtype=np.float64).ravel(), 0.0, 1.0)
    member_setup = _apply_member_to_setup(base_setup, member)
    sched_rem = rem_spec.schedule_from_u(u_c, template_schedule=rem_schedule_template)
    # CRITICAL: re-apply member.WI after schedule_from_u so template_schedule never overwrites WI
    _apply_member_wi_to_schedule(sched_rem, member.WI)

    t_offset_s = max(0.0, float(time_offset))
    early_idx = _compute_remaining_early_steps(sched_rem, t_offset_s, early_steps, early_days)

    adp = FastOilWaterAdapter(member_setup.model)
    _, states, rep = fast_simulate_schedule_ad(
        state_curr.copy(),
        member_setup.model,
        sched_rem,
        adapter=adp,
    )
    eff_sched = rep.get("EffectiveSchedule", sched_rem)
    failed = bool(rep.get("Failure", False)) or (len(states) != int(eff_sched.step.val.size))

    if failed:
        return _failed_remaining_member_dict(
            member,
            rem_spec,
            len(early_idx),
            wct_limit,
            compute_grad_npv,
            ks_period_groups,
        )

    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    rem_early_window = max(0.0, float(early_days) - t_offset_s / day)
    metrics = step_production_metrics(
        states,
        eff_sched,
        oil_price=use_econ["oil_price"],
        water_prod_cost=use_econ["water_prod_cost"],
        water_inj_cost=use_econ["water_inj_cost"],
        discount_factor=use_econ["discount_factor"],
        early_window_days=rem_early_window,
    )
    npv_disc_shifted = float(
        npv_ow_offset(
            states,
            eff_sched,
            time_offset=t_offset_s,
            oil_price=use_econ["oil_price"],
            water_prod_cost=use_econ["water_prod_cost"],
            water_inj_cost=use_econ["water_inj_cost"],
            discount_factor=use_econ["discount_factor"],
            unit="m3",
        )
    )

    inj_bhp_bar = metrics["bhp"][:, rem_spec.inj_indices] / barsa
    max_inj_bhp_bar = float(np.max(inj_bhp_bar)) if inj_bhp_bar.size > 0 else 0.0

    nc = adp.nc
    wct_steps_set = set(early_idx)
    if ks_period_groups is not None:
        for grp in ks_period_groups:
            wct_steps_set.update(int(s) for s in grp)

    step_c_map: Dict[int, float] = {}
    step_gx_map: Dict[int, np.ndarray] = {}
    for s in sorted(wct_steps_set):
        cv, gx = watercut_constraint_step(
            states[s], wcut_max=float(wct_limit), mode="field", nc=nc
        )
        step_c_map[s] = float(cv)
        step_gx_map[s] = gx

    c_early = np.array([step_c_map[s] for s in early_idx], dtype=np.float64)
    if early_idx:
        max_fwct_early = float(np.max(metrics["FWCT"][early_idx]))
    else:
        max_fwct_early = 0.0

    n_ks = len(ks_period_groups) if ks_period_groups is not None else 0
    g_ks: Optional[np.ndarray] = None
    ks_group_weights: List[Dict[int, float]] = []
    if ks_period_groups is not None:
        g_ks = np.zeros(n_ks, dtype=np.float64)
        for k_col, grp in enumerate(ks_period_groups):
            grp_list = [int(s) for s in grp]
            if grp_list:
                c_sub = np.array([step_c_map[s] for s in grp_list], dtype=np.float64)
                g_ks[k_col] = ks_aggregate(c_sub, beta=float(ks_beta))
                w_sub = ks_weights(c_sub, beta=float(ks_beta))
                ks_group_weights.append({s: float(w) for s, w in zip(grp_list, w_sub)})
            else:
                g_ks[k_col] = -float(wct_limit)
                ks_group_weights.append({})

    grad_npv_u: Optional[np.ndarray] = None
    J_ks_u: Optional[np.ndarray] = None

    if compute_grad_npv or (ks_period_groups is not None):
        col_npv = 0 if compute_grad_npv else -1
        col_ks_start = 1 if compute_grad_npv else 0
        m_rhs = col_ks_start + n_ks

        if m_rhs > 0:

            def _rhs_multi(step: int, state: State, dt: float, wells: Any) -> np.ndarray:
                nw = len(state.well_sol)
                R_mat = np.zeros((2 * nc + 3 * nw, m_rhs), dtype=np.float64)
                if compute_grad_npv:
                    R_mat[:, col_npv] = npv_ow_offset(
                        states,
                        eff_sched,
                        time_offset=t_offset_s,
                        compute_partials=True,
                        t_step=step,
                        nc=nc,
                        **use_econ,
                    )
                if ks_period_groups is not None:
                    gx_s = step_gx_map.get(int(step))
                    if gx_s is not None:
                        for k_col, w_dict in enumerate(ks_group_weights):
                            wt = w_dict.get(int(step), 0.0)
                            if wt != 0.0:
                                R_mat[:, col_ks_start + k_col] = wt * gx_s
                return R_mat

            adj = fast_adjoint_multi_rhs(
                state_curr.copy(),
                states,
                member_setup.model,
                eff_sched,
                _rhs_multi,
                adapter=adp,
            )
            grad_all = rem_spec.grad_u_from_per_step_rate(adj["per_step_rate"])
            if compute_grad_npv:
                grad_npv_u = grad_all[:, col_npv].copy()
            if ks_period_groups is not None:
                J_ks_u = grad_all[:, col_ks_start : col_ks_start + n_ks].T.copy()
        else:
            if ks_period_groups is not None:
                J_ks_u = np.zeros((0, rem_spec.dim), dtype=np.float64)

    return {
        "realization_id": member.realization_id,
        "index": int(member.index),
        "weight": float(member.weight),
        "failed": False,
        "npv_disc": npv_disc_shifted,
        "npv_undisc": float(metrics["npv_undisc"]),
        "cum_oil_m3": float(metrics["cum_oil_m3"]),
        "cum_water_prod_m3": float(metrics["cum_water_prod_m3"]),
        "cum_water_inj_m3": float(metrics["cum_water_inj_m3"]),
        "max_fwct_early": max_fwct_early,
        "fwct_end": float(metrics["fwct_end"]),
        "max_inj_bhp_bar": max_inj_bhp_bar,
        "c_early": c_early,
        "g_ks": g_ks,
        "grad_npv_u": grad_npv_u,
        "J_ks_u": J_ks_u,
    }


def evaluate_remaining_ensemble(
    ensemble: GeologicalEnsemble,
    states_curr: Dict[int, State],
    rem_schedule_template: Schedule,
    rem_spec: InjectorRateControlSpec,
    u_rem: ArrayLike,
    *,
    time_offset: float,
    indices: Optional[Sequence[int]] = None,
    econ: Optional[Dict[str, float]] = None,
    wct_limit: float = 0.85,
    early_steps: Optional[Sequence[int]] = None,
    early_days: float = 1800.0,
    compute_grad_npv: bool = False,
    ks_beta: float = 150.0,
    ks_period_groups: Optional[Sequence[Sequence[int]]] = None,
    workers: int = 1,
) -> Dict[str, Any]:
    """Evaluate remaining-horizon ensemble in sequential or ``ThreadPoolExecutor`` parallel mode.

    ``states_curr`` is keyed by 0-based list position ``pos`` in ``ensemble.members``.
    Missing or ``None`` states mark the corresponding member as failed cleanly without ``KeyError``.
    """
    use_idx = (
        list(range(len(ensemble.members)))
        if indices is None
        else [int(i) for i in indices]
    )
    if len(use_idx) < 1:
        raise ValueError("indices must select at least one realization.")

    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    early_list = _compute_remaining_early_steps(
        rem_schedule_template, time_offset, early_steps, early_days
    )
    n_early = len(early_list)

    def _run_pos(pos: int) -> Dict[str, Any]:
        m = ensemble.members[int(pos)]
        st_c = states_curr.get(int(pos), None)
        if st_c is None:
            return _failed_remaining_member_dict(
                m,
                rem_spec,
                n_early,
                wct_limit,
                compute_grad_npv,
                ks_period_groups,
            )
        return evaluate_remaining_member(
            m,
            ensemble.base_setup,
            st_c,
            rem_schedule_template,
            rem_spec,
            u_rem,
            time_offset=time_offset,
            econ=use_econ,
            wct_limit=wct_limit,
            early_steps=early_list,
            early_days=early_days,
            compute_grad_npv=compute_grad_npv,
            ks_beta=ks_beta,
            ks_period_groups=ks_period_groups,
        )

    if int(workers) > 1 and len(use_idx) > 1:
        with _single_thread_blas():
            with ThreadPoolExecutor(max_workers=min(int(workers), len(use_idx))) as ex:
                member_results = list(ex.map(_run_pos, use_idx))
    else:
        member_results = [_run_pos(pos) for pos in use_idx]

    sub_members = [ensemble.members[int(pos)] for pos in use_idx]
    w_raw = np.array([float(m.weight) for m in sub_members], dtype=np.float64)
    w_sum = float(np.sum(w_raw))
    weights = (
        w_raw / w_sum
        if w_sum > 0.0
        else np.full(len(sub_members), 1.0 / float(len(sub_members)), dtype=np.float64)
    )

    npv_disc_arr = np.array([float(r["npv_disc"]) for r in member_results], dtype=np.float64)
    npv_undisc_arr = np.array([float(r["npv_undisc"]) for r in member_results], dtype=np.float64)
    cum_oil_arr = np.array([float(r["cum_oil_m3"]) for r in member_results], dtype=np.float64)
    cum_wp_arr = np.array([float(r["cum_water_prod_m3"]) for r in member_results], dtype=np.float64)
    cum_wi_arr = np.array([float(r["cum_water_inj_m3"]) for r in member_results], dtype=np.float64)
    max_fwct_arr = np.array([float(r["max_fwct_early"]) for r in member_results], dtype=np.float64)
    fwct_end_arr = np.array([float(r["fwct_end"]) for r in member_results], dtype=np.float64)
    max_bhp_arr = np.array([float(r["max_inj_bhp_bar"]) for r in member_results], dtype=np.float64)

    any_failed = bool(any(bool(r["failed"]) for r in member_results))
    g_ks_mat = (
        np.vstack([np.asarray(r["g_ks"], dtype=np.float64) for r in member_results])
        if ks_period_groups is not None
        else None
    )
    grad_npv_mat = (
        np.vstack([np.asarray(r["grad_npv_u"], dtype=np.float64) for r in member_results])
        if compute_grad_npv
        else None
    )
    J_ks_tensor = (
        np.stack([np.asarray(r["J_ks_u"], dtype=np.float64) for r in member_results], axis=0)
        if ks_period_groups is not None
        else None
    )

    return {
        "members": member_results,
        "indices": np.asarray(use_idx, dtype=np.intp),
        "weights": weights,
        "npv_disc": npv_disc_arr,
        "npv_undisc": npv_undisc_arr,
        "cum_oil_m3": cum_oil_arr,
        "cum_water_prod_m3": cum_wp_arr,
        "cum_water_inj_m3": cum_wi_arr,
        "max_fwct_early": max_fwct_arr,
        "fwct_end": fwct_end_arr,
        "max_inj_bhp_bar": max_bhp_arr,
        "wct_viol": max_fwct_arr - float(wct_limit),
        "g_ks": g_ks_mat,
        "any_failed": any_failed,
        "grad_npv_u": grad_npv_mat,
        "J_ks_u": J_ks_tensor,
    }


def make_remaining_ensemble_adjoint_ks_eval(
    ensemble: GeologicalEnsemble,
    states_curr: Dict[int, State],
    rem_schedule_template: Schedule,
    rem_spec: InjectorRateControlSpec,
    *,
    time_offset: float,
    indices: Optional[Sequence[int]] = None,
    econ: Optional[Dict[str, float]] = None,
    alpha: float = 0.15,
    risk_aversion: float = 0.5,
    tau_npv: float = 1e5,
    wct_limit: float = 0.85,
    early_steps: Optional[Sequence[int]] = None,
    early_days: float = 1800.0,
    wct_risk_mode: str = "ks_worst",
    wct_alpha: float = 0.15,
    tau_wct: float = 5e-3,
    ks_beta_time: float = 150.0,
    ks_beta_ens: float = 150.0,
    smooth_weight: float = 1e-3,
    obj_scale: float = 1e6,
    workers: int = 1,
) -> Callable[[np.ndarray], Dict[str, Any]]:
    """Build remaining-horizon evaluation callable for ``solve_ks_slsqp`` using Multi-RHS adjoints."""
    mode_raw = str(wct_risk_mode).lower().strip()
    if mode_raw == "worst":
        mode_raw = "ks_worst"
    if mode_raw not in ("ks_worst", "cvar", "mean"):
        raise ValueError(
            f"Unsupported wct_risk_mode {wct_risk_mode!r}; expected 'ks_worst', 'cvar', or 'mean'."
        )
    mode = mode_raw

    use_idx = _resolve_opt_indices(ensemble, indices)
    early_use = _compute_remaining_early_steps(
        rem_schedule_template, time_offset, early_steps, early_days
    )
    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    if mode == "ks_worst":
        early_set = set(early_use)
        early_periods = sorted(set(int(rem_spec.step_to_ctrl[s]) for s in early_use))
        ks_groups: List[List[int]] = [
            [int(s) for s in rem_spec.period_step_indices(p) if int(s) in early_set]
            for p in early_periods
        ]
        ks_groups = [g for g in ks_groups if len(g) > 0]
    else:
        ks_groups = [early_use] if early_use else []

    n_ks = len(ks_groups)
    obj_sc = float(obj_scale)

    def _eval_ks(u: np.ndarray) -> Dict[str, Any]:
        u_c = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
        res = evaluate_remaining_ensemble(
            ensemble,
            states_curr,
            rem_schedule_template,
            rem_spec,
            u_c,
            time_offset=time_offset,
            indices=use_idx,
            econ=use_econ,
            wct_limit=float(wct_limit),
            early_steps=early_use,
            early_days=float(early_days),
            compute_grad_npv=True,
            ks_beta=float(ks_beta_time),
            ks_period_groups=ks_groups if n_ks > 0 else None,
            workers=workers,
        )
        if res["any_failed"]:
            return {
                "obj": -1e12,
                "grad_obj": np.zeros(rem_spec.dim, dtype=np.float64),
                "g_ks": np.ones(n_ks, dtype=np.float64) if n_ks > 0 else np.empty(0, dtype=np.float64),
                "J_ks": np.zeros((n_ks, rem_spec.dim), dtype=np.float64)
                if n_ks > 0
                else np.empty((0, rem_spec.dim), dtype=np.float64),
                "c_true": np.ones(len(early_use), dtype=np.float64)
                if len(early_use) > 0
                else np.empty(0, dtype=np.float64),
                "max_true_viol": 1.0,
                "risk_npv": -1e12,
                "mean_npv": -1e12,
                "cvar_npv": -1e12,
                "failed": True,
            }

        weights = res["weights"]
        npv_disc = res["npv_disc"]
        grad_npv_u = res["grad_npv_u"]

        risk_npv, w_npv, npv_info = mean_cvar_value_and_weights(
            npv_disc,
            alpha=float(alpha),
            risk_aversion=float(risk_aversion),
            tau=float(tau_npv),
            weights=weights,
            tail="lower",
        )
        sm_val, sm_grad = temporal_smoothness_penalty(
            u_c.reshape(rem_spec.n_ctrl, rem_spec.n_inj), weight=float(smooth_weight)
        )
        obj = float(risk_npv - sm_val * obj_sc)
        grad_obj = np.einsum("r,rd->d", w_npv, grad_npv_u) - sm_grad.ravel() * obj_sc

        if n_ks == 0:
            g_ks = np.empty(0, dtype=np.float64)
            J_ks = np.empty((0, rem_spec.dim), dtype=np.float64)
            c_true = np.empty(0, dtype=np.float64)
            max_true_viol = -float(wct_limit)
        elif mode == "ks_worst":
            g_ks_mat = res["g_ks"]
            J_ks_u = res["J_ks_u"]
            g_ks = np.zeros(n_ks, dtype=np.float64)
            J_ks = np.zeros((n_ks, rem_spec.dim), dtype=np.float64)
            for k in range(n_ks):
                g_ks[k] = ks_aggregate(g_ks_mat[:, k], beta=float(ks_beta_ens))
                w_ens_k = ks_weights(g_ks_mat[:, k], beta=float(ks_beta_ens))
                J_ks[k] = np.einsum("r,rd->d", w_ens_k, J_ks_u[:, k, :])
            c_true = np.concatenate(
                [np.asarray(m["c_early"], dtype=np.float64) for m in res["members"]]
            )
            max_true_viol = float(np.max(c_true))
        elif mode == "cvar":
            c_max_smooth = res["g_ks"][:, 0]
            J_ks_u = res["J_ks_u"]
            g_ks_val, w_wct, _ = smooth_cvar_upper(
                c_max_smooth,
                alpha=float(wct_alpha),
                tau=float(tau_wct),
                weights=weights,
            )
            g_ks = np.array([g_ks_val], dtype=np.float64)
            J_ks = np.einsum("r,rd->d", w_wct, J_ks_u[:, 0, :])[None, :]
            c_true_val, _, _ = cvar_upper(
                res["wct_viol"], alpha=float(wct_alpha), weights=weights
            )
            c_true = np.array([c_true_val], dtype=np.float64)
            max_true_viol = float(c_true_val)
        else:
            c_max_smooth = res["g_ks"][:, 0]
            J_ks_u = res["J_ks_u"]
            g_ks = np.array([float(np.sum(weights * c_max_smooth))], dtype=np.float64)
            J_ks = np.einsum("r,rd->d", weights, J_ks_u[:, 0, :])[None, :]
            c_true_val = float(np.sum(weights * res["wct_viol"]))
            c_true = np.array([c_true_val], dtype=np.float64)
            max_true_viol = float(c_true_val)

        return {
            "obj": obj,
            "grad_obj": grad_obj,
            "g_ks": g_ks,
            "J_ks": J_ks,
            "c_true": c_true,
            "max_true_viol": max_true_viol,
            "risk_npv": float(risk_npv),
            "mean_npv": float(npv_info["mean"]),
            "cvar_npv": float(npv_info["cvar"]),
            "failed": False,
        }

    return _eval_ks


def optimize_receding_horizon(
    u_warm_rem: ArrayLike,
    ensemble: GeologicalEnsemble,
    states_curr: Dict[int, State],
    rem_schedule_template: Schedule,
    rem_spec: InjectorRateControlSpec,
    *,
    time_offset: float,
    indices: Optional[Sequence[int]] = None,
    econ: Optional[Dict[str, float]] = None,
    optimizer: str = "adjoint_ks",
    alpha: float = 0.15,
    risk_aversion: float = 0.5,
    wct_limit: float = 0.85,
    early_days: float = 1800.0,
    wct_risk_mode: str = "ks_worst",
    wct_alpha: float = 0.15,
    smooth_weight: float = 1e-3,
    max_it: int = 20,
    ftol: float = 1e-5,
    viol_tol: float = 1e-3,
    seed: int = 123,
    workers: int = 1,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Optimize remaining-horizon controls ``u_rem_opt`` subject to ``rem_spec`` & early WCT redline."""
    opt_mode = str(optimizer).lower().strip()
    if opt_mode not in ("adjoint_ks", "enopt"):
        raise ValueError(
            f"Unsupported optimizer {optimizer!r}; expected 'adjoint_ks' or 'enopt'."
        )

    use_idx = _resolve_opt_indices(ensemble, indices)
    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    u0 = project_controls_feasible(u_warm_rem, rem_spec)
    t_offset_s = max(0.0, float(time_offset))
    early_use = _compute_remaining_early_steps(
        rem_schedule_template, t_offset_s, None, early_days
    )

    # Probe remaining-horizon NPV scale for scale-invariant smoothing, CVaR tau, and optimizer scaling
    probe = evaluate_remaining_ensemble(
        ensemble,
        states_curr,
        rem_schedule_template,
        rem_spec,
        u0,
        time_offset=t_offset_s,
        indices=use_idx,
        econ=use_econ,
        wct_limit=float(wct_limit),
        early_steps=early_use,
        early_days=float(early_days),
        compute_grad_npv=False,
        workers=workers,
    )
    if probe["any_failed"] or not np.all(np.isfinite(probe["npv_disc"])):
        npv_scale = 1e6
        tau_npv = 1e5
    else:
        npv_vals = np.asarray(probe["npv_disc"], dtype=np.float64)
        npv_scale = max(float(np.mean(np.abs(npv_vals))), 1.0)
        npv_spread = float(np.ptp(npv_vals)) if npv_vals.size > 1 else 0.0
        tau_npv = max(0.05 * npv_spread, 1e-3 * npv_scale, 1e-3)

    smooth_obj_scale = max(npv_scale / 35.0, 1.0)

    if opt_mode == "adjoint_ks":
        lin_eq, lin_ineq = rem_spec.linear_constraints()
        eval_ks = make_remaining_ensemble_adjoint_ks_eval(
            ensemble,
            states_curr,
            rem_schedule_template,
            rem_spec,
            time_offset=t_offset_s,
            indices=use_idx,
            econ=use_econ,
            alpha=float(alpha),
            risk_aversion=float(risk_aversion),
            tau_npv=float(tau_npv),
            wct_limit=float(wct_limit),
            early_steps=early_use,
            early_days=float(early_days),
            wct_risk_mode=wct_risk_mode,
            wct_alpha=float(wct_alpha),
            smooth_weight=float(smooth_weight),
            obj_scale=float(smooth_obj_scale),
            workers=workers,
        )
        res = solve_ks_slsqp(
            u0,
            eval_ks,
            lin_eq=lin_eq,
            lin_ineq=lin_ineq,
            max_it=int(max_it),
            ftol=float(ftol),
            obj_scale=float(npv_scale),
            viol_tol=float(viol_tol),
            verbose=verbose,
        )
        u_opt = project_controls_feasible(res["u_opt"], rem_spec)
        ev_final = res.get("ev_final") or {}
        return {
            "u_opt": u_opt,
            "obj_opt": float(res["obj_opt"]),
            "mean_npv": float(ev_final.get("mean_npv", res["obj_opt"])),
            "cvar_npv": float(ev_final.get("cvar_npv", res["obj_opt"])),
            "risk_npv": float(ev_final.get("risk_npv", res["obj_opt"])),
            "max_viol": float(res["max_viol"]),
            "feasible": bool(res["feasible"]),
            "n_evals": int(res["n_evals"]),
            "n_iters": int(res["n_iters"]),
            "wall_time_s": float(res["wall_time_s"]),
            "optimizer": "adjoint_ks",
            "history": res["history"],
            "raw_result": res,
        }

    # EnOpt remaining-horizon optimization
    def _enopt_eval(
        u_vec: np.ndarray, sub_idx: Optional[Sequence[int]]
    ) -> Dict[str, Any]:
        return evaluate_remaining_ensemble(
            ensemble,
            states_curr,
            rem_schedule_template,
            rem_spec,
            u_vec,
            time_offset=t_offset_s,
            indices=use_idx if sub_idx is None else sub_idx,
            econ=use_econ,
            wct_limit=float(wct_limit),
            early_steps=early_use,
            early_days=float(early_days),
            compute_grad_npv=False,
            workers=workers,
        )

    res_en = solve_enopt(
        u0,
        spec=rem_spec,
        ensemble=None,
        eval_ensemble_fn=_enopt_eval,
        indices=use_idx,
        econ=use_econ,
        alpha=float(alpha),
        risk_aversion=float(risk_aversion),
        tau_npv=float(tau_npv),
        wct_limit=float(wct_limit),
        early_steps=early_use,
        wct_risk_mode=wct_risk_mode,
        wct_alpha=float(wct_alpha),
        smooth_weight=float(smooth_weight),
        obj_scale=float(npv_scale),
        pairing="full",
        max_it=int(max_it),
        viol_tol=float(viol_tol),
        seed=int(seed),
        workers=workers,
        verbose=verbose,
    )
    u_opt = project_controls_feasible(res_en["u_opt"], rem_spec)
    max_v = float(
        res_en["cvar_wct_viol"]
        if str(wct_risk_mode).lower() == "cvar"
        else res_en["max_wct_viol"]
    )
    return {
        "u_opt": u_opt,
        "obj_opt": float(res_en["obj_opt"]),
        "mean_npv": float(res_en["mean_npv"]),
        "cvar_npv": float(res_en["cvar_npv"]),
        "risk_npv": float(res_en["obj_opt"]),
        "max_viol": max_v,
        "feasible": bool(res_en["feasible"]),
        "n_evals": int(res_en["n_evals"]),
        "n_iters": int(res_en["n_iters"]),
        "wall_time_s": float(res_en["wall_time_s"]),
        "optimizer": "enopt",
        "history": res_en["history"],
        "raw_result": res_en,
    }


@dataclass
class ClosedLoopConfig:
    """Configuration for online Closed-Loop Reservoir Management (ES-MDA + MPC)."""

    cycle_periods: Tuple[int, ...] = (0, 1, 3, 6, 9)
    n_mda: int = 4
    alphas: Optional[Tuple[float, ...]] = None
    rtps_alpha: float = 0.15
    min_std_floor: float = 0.02
    use_localization: bool = True
    loc_hop_scale: float = 1.5
    loc_floor: float = 0.15
    alpha_cvar: float = 0.15
    risk_aversion: float = 0.25
    wct_limit: float = 0.85
    wct_safety_buffer: float = 0.01
    wct_risk_mode: str = "ks_worst"
    wct_alpha: float = 0.15
    early_days: float = 1800.0
    smooth_weight: float = 1e-3
    mpc_optimizer: str = "adjoint_ks"
    mpc_max_it: int = 18
    obs_seed: int = 123
    assim_seed: int = 456
    workers: int = 1
    verbose: bool = False


def _effective_wct_limit(wct_limit: float, wct_safety_buffer: float) -> float:
    w_lim = float(wct_limit)
    buf = max(0.0, float(wct_safety_buffer))
    if w_lim - buf > 0.0:
        return max(1e-6, w_lim - buf)
    return max(1e-6, w_lim)


def _advance_ensemble_cycle_and_mismatch(
    ensemble: GeologicalEnsemble,
    states_in: Dict[int, State],
    sched_cycle_tmpl: Schedule,
    spec_cycle: InjectorRateControlSpec,
    u_cycle: np.ndarray,
    indices: Sequence[int],
    obs_spec: WellObservationSpec,
    local_step_indices: Sequence[int],
    d_obs_c: np.ndarray,
    sigma_c: np.ndarray,
    valid_c: np.ndarray,
    workers: int = 1,
) -> Tuple[Dict[int, State], float, np.ndarray]:
    """Advance ensemble members across one cycle and compute cycle prediction mismatch."""

    def _run_one(pos: int) -> Tuple[int, Optional[State], float]:
        m = ensemble.members[int(pos)]
        st0 = states_in.get(int(pos), None)
        if st0 is None:
            st0 = states_in.get(int(m.index), None)
        if st0 is None:
            return int(pos), None, float("nan")

        member_setup = _apply_member_to_setup(ensemble.base_setup, m)
        sched_m = spec_cycle.schedule_from_u(u_cycle, template_schedule=sched_cycle_tmpl)
        _apply_member_wi_to_schedule(sched_m, m.WI)

        adp = FastOilWaterAdapter(member_setup.model)
        _, sts, rep = fast_simulate_schedule_ad(
            st0.copy(), member_setup.model, sched_m, adapter=adp
        )
        n_c = int(sched_m.step.val.size)
        if rep.get("Failure", False) or len(sts) != n_c:
            return int(pos), None, float("nan")

        ext = extract_well_observations(sts, obs_spec, step_indices=local_step_indices)
        d_sim = np.asarray(ext["values"], dtype=np.float64)
        mask = np.asarray(valid_c, dtype=bool) & np.asarray(ext["valid_mask"], dtype=bool)
        if d_sim.size != d_obs_c.size or not np.any(mask):
            return int(pos), sts[-1], float("nan")
        misfit = compute_data_mismatch(d_sim, d_obs_c, sigma_c, valid_mask=mask)
        return int(pos), sts[-1], float(misfit)

    if int(workers) > 1 and len(indices) > 1:
        with _single_thread_blas():
            with ThreadPoolExecutor(max_workers=min(int(workers), len(indices))) as ex:
                results = list(ex.map(_run_one, indices))
    else:
        results = [_run_one(pos) for pos in indices]

    states_out: Dict[int, State] = {}
    misfits = np.empty(len(results), dtype=np.float64)
    for k, (pos, st_end, mf) in enumerate(results):
        if st_end is not None:
            states_out[pos] = st_end
        misfits[k] = mf

    finite_mf = misfits[np.isfinite(misfits)]
    mean_mf = float(np.mean(finite_mf)) if finite_mf.size > 0 else float("nan")
    return states_out, mean_mf, misfits


def _normalize_states_end(
    states_end: Dict[int, State],
    ensemble: GeologicalEnsemble,
    indices: Sequence[int],
) -> Dict[int, State]:
    """Ensure ``states_end`` is keyed by 0-based list position ``pos`` in ``ensemble.members``."""
    out: Dict[int, State] = {}
    for pos in indices:
        p_int = int(pos)
        if p_int in states_end:
            out[p_int] = states_end[p_int].copy()
        else:
            m_idx = int(ensemble.members[p_int].index)
            if m_idx in states_end:
                out[p_int] = states_end[m_idx].copy()
    return out


def run_closed_loop_mpc(
    truth_setup: SimulationSetup,
    prior_ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    transform: MemberParameterTransform,
    obs_spec: WellObservationSpec,
    config: ClosedLoopConfig,
    *,
    u_init: Optional[np.ndarray] = None,
    econ: Optional[Dict[str, float]] = None,
    gpsnet_for_loc: Optional[Any] = None,
    truth_sim_fn: Optional[Callable[[State, Schedule], Tuple[List[State], Dict[str, Any]]]] = None,
    cycle_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end Closed-Loop Reservoir Management (ES-MDA assimilation + MPC)."""
    t_start = time.time()

    cycle_p = [int(p) for p in config.cycle_periods]
    if not cycle_p or cycle_p[0] != 0:
        raise ValueError(f"cycle_periods must be non-empty and start at 0, got {config.cycle_periods!r}.")
    for i in range(len(cycle_p)):
        if cycle_p[i] < 0 or cycle_p[i] >= int(spec.n_ctrl):
            raise ValueError(
                f"cycle_periods entry {cycle_p[i]} out of range [0, {spec.n_ctrl - 1}]."
            )
        if i > 0 and cycle_p[i] <= cycle_p[i - 1]:
            raise ValueError(f"cycle_periods must be strictly increasing, got {config.cycle_periods!r}.")
    cycle_bounds = cycle_p + [int(spec.n_ctrl)]

    truth_dts = np.asarray(truth_setup.schedule.step.val, dtype=np.float64).ravel()
    if truth_dts.size != spec.n_steps or not np.allclose(truth_dts, spec.dts, rtol=1e-10, atol=1e-10):
        raise ValueError("truth_setup.schedule timesteps must align with spec.dts.")

    use_econ = dict(_DEFAULT_ECON)
    if econ:
        use_econ.update(econ)

    opt_indices = _resolve_opt_indices(prior_ensemble, None)
    wct_limit_opt = _effective_wct_limit(config.wct_limit, config.wct_safety_buffer)

    # Initial control plan
    if u_init is not None:
        u_plan = project_controls_feasible(u_init, spec)
    else:
        states_0 = {pos: prior_ensemble.base_setup.state0.copy() for pos in opt_indices}
        u_warm_0 = project_controls_feasible(
            spec.u_from_schedule(prior_ensemble.base_setup.schedule), spec
        )
        res_0 = optimize_receding_horizon(
            u_warm_0,
            prior_ensemble,
            states_0,
            prior_ensemble.base_setup.schedule,
            spec,
            time_offset=0.0,
            indices=opt_indices,
            econ=use_econ,
            optimizer=config.mpc_optimizer,
            alpha=float(config.alpha_cvar),
            risk_aversion=float(config.risk_aversion),
            wct_limit=wct_limit_opt,
            early_days=float(config.early_days),
            wct_risk_mode=config.wct_risk_mode,
            wct_alpha=float(config.wct_alpha),
            smooth_weight=float(config.smooth_weight),
            max_it=int(config.mpc_max_it),
            seed=int(config.assim_seed),
            workers=int(config.workers),
            verbose=bool(config.verbose),
        )
        u_plan = res_0["u_opt"]

    if truth_sim_fn is None:
        if int(truth_setup.model.G.cells.num) <= 500:
            _adp_truth = FastOilWaterAdapter(truth_setup.model)

            def _default_truth_sim(
                st_in: State, sch_c: Schedule
            ) -> Tuple[List[State], Dict[str, Any]]:
                _, sts, rep = fast_simulate_schedule_ad(
                    st_in, truth_setup.model, sch_c, adapter=_adp_truth
                )
                return sts, rep

        else:

            def _default_truth_sim(
                st_in: State, sch_c: Schedule
            ) -> Tuple[List[State], Dict[str, Any]]:
                _, sts, rep = simulate_schedule_ad(st_in, truth_setup.model, sch_c)
                return sts, rep

        use_truth_sim = _default_truth_sim
    else:
        use_truth_sim = truth_sim_fn

    state_truth = truth_setup.state0.copy()
    states_truth_all: List[State] = []
    u_applied_2d = u_plan.reshape(spec.n_ctrl, spec.n_inj).copy()

    d_obs_parts: List[np.ndarray] = []
    sigma_parts: List[np.ndarray] = []
    valid_obs_parts: List[np.ndarray] = []
    obs_step_parts: List[np.ndarray] = []
    global_steps_cum: List[int] = []
    well_index_parts: List[np.ndarray] = []
    channel_type_parts: List[str] = []

    cur_ensemble = prior_ensemble
    states_prior_curr: Dict[int, State] = {
        pos: prior_ensemble.base_setup.state0.copy() for pos in opt_indices
    }
    states_prev_post: Dict[int, State] = {
        pos: prior_ensemble.base_setup.state0.copy() for pos in opt_indices
    }

    stride = max(1, int(obs_spec.step_stride))
    all_strided_steps = set(range(0, spec.n_steps, stride))

    cycles_history: List[Dict[str, Any]] = []
    n_cycles = len(cycle_bounds) - 1

    for c in range(n_cycles):
        p_start = cycle_bounds[c]
        p_end = cycle_bounds[c + 1]

        s_start = int(spec.period_step_indices(p_start)[0])
        s_end = int(spec.period_step_indices(p_end - 1)[-1]) + 1
        u_cycle = u_applied_2d[p_start:p_end].ravel()

        # 1. Truth reservoir cycle simulation (preserving truth_setup's 3D WI & cells)
        sched_truth_tmpl_c = slice_schedule(truth_setup.schedule, s_start, s_end)
        spec_truth_c = slice_control_spec(
            spec, p_start, p_end, template_schedule=sched_truth_tmpl_c
        )
        sched_truth_c = spec_truth_c.schedule_from_u(
            u_cycle, template_schedule=sched_truth_tmpl_c
        )

        states_c, rep_c = use_truth_sim(state_truth, sched_truth_c)
        if rep_c.get("Failure", False) or len(states_c) != (s_end - s_start):
            raise RuntimeError(
                f"Truth simulation failed during CLRM cycle {c} (periods [{p_start}, {p_end}))."
            )
        state_truth = states_c[-1].copy()
        states_truth_all.extend(states_c)

        # 2. Synthetic observations on strided steps falling in [s_start, s_end)
        global_steps_c = [s for s in range(s_start, s_end) if s in all_strided_steps]
        local_steps_c = [s - s_start for s in global_steps_c]
        obs_c = generate_synthetic_observations(
            states_c,
            obs_spec,
            seed=int(config.obs_seed) + c,
            step_indices=local_steps_c,
            add_noise=True,
        )
        d_obs_c = np.asarray(obs_c["d_obs"], dtype=np.float64)
        sigma_c = np.asarray(obs_c["sigma"], dtype=np.float64)
        valid_c = np.asarray(obs_c["valid_mask"], dtype=bool)
        steps_c_global = np.asarray(obs_c["step_indices"], dtype=np.intp) + s_start
        well_idx_c = np.asarray(obs_c["well_indices"], dtype=np.intp)
        chan_c = list(obs_c["channel_types"])

        d_obs_parts.append(d_obs_c)
        sigma_parts.append(sigma_c)
        valid_obs_parts.append(valid_c)
        obs_step_parts.append(steps_c_global)
        global_steps_cum.extend(global_steps_c)
        well_index_parts.append(well_idx_c)
        channel_type_parts.extend(chan_c)

        d_obs_cum = np.concatenate(d_obs_parts)
        sigma_cum = np.concatenate(sigma_parts)
        valid_obs_cum = np.concatenate(valid_obs_parts)
        well_indices_cum = np.concatenate(well_index_parts)

        # 3. Advance BOTH prior_ensemble and previous posterior cur_ensemble over Cycle c
        sched_gps_tmpl_c = slice_schedule(prior_ensemble.base_setup.schedule, s_start, s_end)
        spec_gps_c = slice_control_spec(
            spec, p_start, p_end, template_schedule=sched_gps_tmpl_c
        )

        states_prior_curr, pred_err_prior_cycle, _ = _advance_ensemble_cycle_and_mismatch(
            prior_ensemble,
            states_prior_curr,
            sched_gps_tmpl_c,
            spec_gps_c,
            u_cycle,
            opt_indices,
            obs_spec,
            local_steps_c,
            d_obs_c,
            sigma_c,
            valid_c,
            workers=int(config.workers),
        )

        if c == 0:
            states_prev_post = {k: v.copy() for k, v in states_prior_curr.items()}
            pred_err_assimilated_cycle = pred_err_prior_cycle
        else:
            states_prev_post, pred_err_assimilated_cycle, _ = _advance_ensemble_cycle_and_mismatch(
                cur_ensemble,
                states_prev_post,
                sched_gps_tmpl_c,
                spec_gps_c,
                u_cycle,
                opt_indices,
                obs_spec,
                local_steps_c,
                d_obs_c,
                sigma_c,
                valid_c,
                workers=int(config.workers),
            )

        t_start_days = float(np.sum(spec.dts[:s_start]) / day)
        t_end_days = float(np.sum(spec.dts[:s_end]) / day)

        cycle_rec: Dict[str, Any] = {
            "cycle": int(c),
            "p_start": int(p_start),
            "p_end": int(p_end),
            "s_start": int(s_start),
            "s_end": int(s_end),
            "t_start_days": t_start_days,
            "t_end_days": t_end_days,
            "assimilated": False,
            "n_obs_cycle": int(d_obs_c.size),
            "n_obs_cum": int(d_obs_cum.size),
            "pred_err_prior_cycle": float(pred_err_prior_cycle),
            "pred_err_assimilated_cycle": float(pred_err_assimilated_cycle),
            "misfit_prior_mean": None,
            "misfit_post_mean": None,
            "param_spread_prior": None,
            "param_spread_post": None,
            "assim_history": None,
            "mpc_obj_opt": None,
            "mpc_mean_npv": None,
            "mpc_cvar_npv": None,
            "mpc_max_viol": None,
            "mpc_feasible": None,
            "mpc_n_evals": None,
            "mpc_n_iters": None,
            "mpc_wall_time_s": None,
            "u_applied_cycle": u_applied_2d[p_start:p_end].copy(),
            "u_rem_after": np.empty((0, spec.n_inj), dtype=np.float64),
        }

        # 4. Assimilate from FIXED prior_ensemble (no double counting!) + MPC re-optimization
        if p_end < int(spec.n_ctrl):
            sched_hist_tmpl = slice_schedule(prior_ensemble.base_setup.schedule, 0, s_end)
            spec_hist = slice_control_spec(spec, 0, p_end, template_schedule=sched_hist_tmpl)
            sched_hist = spec_hist.schedule_from_u(
                u_applied_2d[:p_end].ravel(), template_schedule=sched_hist_tmpl
            )

            loc_mat: Optional[np.ndarray] = None
            if config.use_localization and gpsnet_for_loc is not None:
                loc_mat = build_graph_localization(
                    transform,
                    gpsnet_for_loc,
                    well_indices_cum,
                    channel_type_parts,
                    hop_scale=float(config.loc_hop_scale),
                    floor_weight=float(config.loc_floor),
                )

            assim_res = assimilate_ensemble_esmda(
                prior_ensemble,
                sched_hist,
                d_obs_cum,
                sigma_cum,
                obs_spec,
                transform,
                indices=opt_indices,
                valid_obs_mask=valid_obs_cum,
                obs_step_indices=global_steps_cum,
                n_mda=int(config.n_mda),
                alphas=config.alphas,
                rtps_alpha=float(config.rtps_alpha),
                min_std_floor=float(config.min_std_floor),
                localization_matrix=loc_mat,
                seed=int(config.assim_seed) + c,
                workers=int(config.workers),
                verbose=bool(config.verbose),
            )

            ens_post = assim_res["ensemble"]
            states_ens_at_tc = _normalize_states_end(
                assim_res["states_end"], ens_post, opt_indices
            )

            rem_sched_tmpl = slice_schedule(
                prior_ensemble.base_setup.schedule, s_end, spec.n_steps
            )
            rem_spec = slice_control_spec(
                spec, p_end, spec.n_ctrl, template_schedule=rem_sched_tmpl
            )
            time_offset = float(np.sum(spec.dts[:s_end]))
            u_warm_rem = u_applied_2d[p_end:].ravel()

            mpc_res = optimize_receding_horizon(
                u_warm_rem,
                ens_post,
                states_ens_at_tc,
                rem_sched_tmpl,
                rem_spec,
                time_offset=time_offset,
                indices=opt_indices,
                econ=use_econ,
                optimizer=config.mpc_optimizer,
                alpha=float(config.alpha_cvar),
                risk_aversion=float(config.risk_aversion),
                wct_limit=wct_limit_opt,
                early_days=float(config.early_days),
                wct_risk_mode=config.wct_risk_mode,
                wct_alpha=float(config.wct_alpha),
                smooth_weight=float(config.smooth_weight),
                max_it=int(config.mpc_max_it),
                seed=int(config.assim_seed) + 100 + c,
                workers=int(config.workers),
                verbose=bool(config.verbose),
            )

            u_applied_2d[p_end:] = mpc_res["u_opt"].reshape(spec.n_ctrl - p_end, spec.n_inj)
            cur_ensemble = ens_post
            states_prev_post = states_ens_at_tc

            cycle_rec["assimilated"] = True
            cycle_rec["misfit_prior_mean"] = float(assim_res["misfit_prior_mean"])
            cycle_rec["misfit_post_mean"] = float(assim_res["misfit_post_mean"])
            cycle_rec["param_spread_prior"] = float(assim_res["param_spread_prior"])
            cycle_rec["param_spread_post"] = float(assim_res["param_spread_post"])
            cycle_rec["assim_history"] = assim_res.get("history")
            cycle_rec["mpc_obj_opt"] = float(mpc_res["obj_opt"])
            cycle_rec["mpc_mean_npv"] = float(mpc_res["mean_npv"])
            cycle_rec["mpc_cvar_npv"] = float(mpc_res["cvar_npv"])
            cycle_rec["mpc_max_viol"] = float(mpc_res["max_viol"])
            cycle_rec["mpc_feasible"] = bool(mpc_res["feasible"])
            cycle_rec["mpc_n_evals"] = int(mpc_res["n_evals"])
            cycle_rec["mpc_n_iters"] = int(mpc_res["n_iters"])
            cycle_rec["mpc_wall_time_s"] = float(mpc_res["wall_time_s"])
            cycle_rec["u_rem_after"] = u_applied_2d[p_end:].copy()

        cycles_history.append(cycle_rec)
        if cycle_callback is not None:
            cycle_callback(cycle_rec)

        if config.verbose:
            print(
                f"[CLRM] Cycle {c} (P{p_start}..{p_end - 1}, t={t_end_days:.0f}d) | "
                f"pred_err_prior={pred_err_prior_cycle:.3f} | "
                f"pred_err_assim={pred_err_assimilated_cycle:.3f}"
                + (
                    f" | post_misfit={cycle_rec['misfit_post_mean']:.3f}"
                    if cycle_rec["assimilated"]
                    else ""
                ),
                flush=True,
            )

    u_clrm = project_controls_feasible(u_applied_2d.ravel(), spec)
    q_clrm_m3d = spec.rates_from_u(u_clrm) * day
    sched_truth_applied_full = spec.schedule_from_u(
        u_clrm, template_schedule=truth_setup.schedule
    )
    metrics_true = step_production_metrics(
        states_truth_all,
        sched_truth_applied_full,
        oil_price=use_econ["oil_price"],
        water_prod_cost=use_econ["water_prod_cost"],
        water_inj_cost=use_econ["water_inj_cost"],
        discount_factor=use_econ["discount_factor"],
        early_window_days=float(config.early_days),
    )

    return {
        "u_clrm": u_clrm,
        "q_clrm_m3d": q_clrm_m3d,
        "u_init": u_plan.copy(),
        "metrics_true": metrics_true,
        "states_true": states_truth_all,
        "d_obs_cum": np.concatenate(d_obs_parts),
        "sigma_cum": np.concatenate(sigma_parts),
        "valid_obs_cum": np.concatenate(valid_obs_parts),
        "obs_steps_cum": np.concatenate(obs_step_parts),
        "final_ensemble": cur_ensemble,
        "cycles": cycles_history,
        "wall_time_s": float(time.time() - t_start),
    }


__all__ = [
    "ClosedLoopConfig",
    "slice_schedule",
    "slice_control_spec",
    "npv_ow_offset",
    "evaluate_remaining_member",
    "evaluate_remaining_ensemble",
    "make_remaining_ensemble_adjoint_ks_eval",
    "optimize_receding_horizon",
    "run_closed_loop_mpc",
]
