"""Time-varying WI(t)/T(t) interventions, producer-to-injector conversion & co-optimization.

Implements Phase 2 item (3) non-destructively inside ``pymrst/opt/``:
- Well conversion (producer -> water injector): explicit scheduled events
  (``WellConversionEvent``, ``apply_well_conversions``) and reactive
  high-water-cut conversion callback (``make_wct_conversion_logic``).
- Time-varying intervention economics (``InterventionEconomics``) with exact
  analytic CAPEX derivatives for gel conformance plugging (``T(t)`` reduction)
  and acidizing/stimulation (``WI(t)`` enhancement) plus discounted conversion
  and shut-in costs.
- Joint unit-box parameterization (``TimeVaryingInterventionSpec``) combining
  injection rates (including post-conversion rates on converted wells),
  staged edge transmissibility multipliers ``T(t)``, and staged well-index
  multipliers ``WI(t)``, with exact Multi-RHS discrete adjoint chaining and
  2D/3D fine-grid transfer helpers.
- Conversion-aware production metrics (``intervention_production_metrics``),
  KS-SLSQP joint co-optimizer (``optimize_interventions_and_controls``), and
  candidate conversion screener (``screen_and_optimize_conversions``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.ad.adjoint import _copy_schedule, _copy_well
from pymrst.ad.solver import Control, Schedule, StepSpec
from pymrst.core.state import State
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.objectives import (
    ks_aggregate,
    ks_weights,
    npv_ow,
    watercut_constraint_step,
)
from pymrst.opt.optimizers import solve_ks_slsqp
from pymrst.units import barsa, day

ArrayLike = Any
_DAYS_PER_YEAR = 365.0


@dataclass
class WellConversionEvent:
    """Explicit mid-horizon producer-to-water-injector conversion event."""

    well_idx: int
    convert_step: int
    rate_m3s: float
    bhp_limit: float = 420.0 * barsa
    well_name: str = ""
    convert_day: Optional[float] = None


@dataclass
class InterventionEconomics:
    """Economic prices, discount rate, and discounted intervention CAPEX parameters."""

    oil_price: float = 126.0
    water_prod_cost: float = 19.0
    water_inj_cost: float = 6.0
    discount_factor: float = 0.10
    gel_cost_per_edge: float = 2.5e5
    acid_cost_per_well: float = 1.5e5
    conversion_cost_per_well: float = 4.0e5
    shutin_cost_per_well: float = 0.0
    smooth_eps: float = 1e-6


def _set_well_as_injector(
    w: Any, rate_m3s: float, bhp_limit: float
) -> None:
    """Mutate well ``w`` in place to a rate-controlled water injector with BHP cap."""
    r = float(rate_m3s)
    w.status = True
    w.sign = 1
    w.compi = np.array([1.0, 0.0], dtype=np.float64)
    w.type = "rate"
    w.val = r
    lims = {} if w.lims is None else dict(w.lims)
    lims["rate"] = r
    lims["bhp"] = float(bhp_limit)
    w.lims = lims


def apply_well_conversions(
    schedule: Schedule, events: Sequence[WellConversionEvent]
) -> Schedule:
    """Return a deep-copied ``Schedule`` with producer-to-injector conversions applied."""
    sched = _copy_schedule(schedule)
    n_steps = int(sched.step.val.size)
    if n_steps == 0 or not events:
        return sched

    first_W = sched.control[int(sched.step.control[0])].W or []
    nw = len(first_W)
    seen_wells = set()
    ev_list: List[WellConversionEvent] = []
    for ev in events:
        wi = int(ev.well_idx)
        cs = int(ev.convert_step)
        if wi < 0 or wi >= nw:
            raise ValueError(f"Conversion well_idx {wi} out of range [0, {nw - 1}].")
        if cs < 0 or cs >= n_steps:
            raise ValueError(f"Conversion convert_step {cs} out of range [0, {n_steps - 1}].")
        if wi in seen_wells:
            raise ValueError(f"Duplicate conversion event for well_idx={wi}.")
        seen_wells.add(wi)
        ev_list.append(ev)

    new_ctrls: List[Control] = []
    sig_map: Dict[Tuple[Any, ...], int] = {}
    new_step_ctrl = np.zeros(n_steps, dtype=np.intp)

    for s in range(n_steps):
        orig_cid = int(sched.step.control[s])
        active_evs = tuple(i for i, ev in enumerate(ev_list) if s >= int(ev.convert_step))
        key = (orig_cid, active_evs)
        if key not in sig_map:
            src_c = sched.control[orig_cid]
            cloned = Control(
                W=None if src_c.W is None else [_copy_well(w) for w in src_c.W],
                bc=src_c.bc,
                src=src_c.src,
            )
            if cloned.W is not None:
                for ev_i in active_evs:
                    ev = ev_list[ev_i]
                    _set_well_as_injector(
                        cloned.W[int(ev.well_idx)], ev.rate_m3s, ev.bhp_limit
                    )
            sig_map[key] = len(new_ctrls)
            new_ctrls.append(cloned)
        new_step_ctrl[s] = sig_map[key]

    return Schedule(
        control=new_ctrls,
        step=StepSpec(
            val=sched.step.val.astype(np.float64).copy(),
            control=new_step_ctrl,
        ),
    )


def make_wct_conversion_logic(
    *,
    wct_threshold: float = 0.85,
    convert_rate_m3s: float = 60.0 / day,
    bhp_limit: float = 420.0 * barsa,
    min_conversion_day: float = 300.0,
    max_conversions: int = 1,
    min_active_producers: int = 1,
    total_inj_max: Optional[float] = None,
    candidate_well_indices: Optional[Sequence[int]] = None,
) -> Callable[[State, Schedule, int], Schedule]:
    """Create reactive control_logic converting high-WCT producers to water injectors.

    Exposes ``.conversion_events`` on the returned callback.
    """
    conv_events: List[Dict[str, Any]] = []
    converted_wells = set()
    cand_set = (
        None if candidate_well_indices is None else set(int(i) for i in candidate_well_indices)
    )

    def _logic(state: State, schedule: Schedule, step_idx: int) -> Schedule:
        n_steps = int(schedule.step.val.size)
        if step_idx >= n_steps - 1:
            return schedule
        if len(converted_wells) >= int(max_conversions):
            return schedule

        t_day = float(np.sum(schedule.step.val[: step_idx + 1]) / day)
        if t_day < float(min_conversion_day) - 1e-6:
            return schedule

        active_prods = [
            j
            for j, ws in enumerate(state.well_sol)
            if bool(ws.status) and int(ws.sign) < 0
        ]
        n_active_prod = len(active_prods)
        max_allow_now = min(
            int(max_conversions) - len(converted_wells),
            max(0, n_active_prod - int(min_active_producers)),
        )
        if max_allow_now <= 0:
            return schedule

        eligible: List[Tuple[float, int, str]] = []
        for j in active_prods:
            if j in converted_wells:
                continue
            if cand_set is not None and j not in cand_set:
                continue
            ws = state.well_sol[j]
            qw = max(-float(ws.qWs), 0.0)
            qo = max(-float(ws.qOs), 0.0)
            ql = qw + qo
            if ql <= 1e-12:
                continue
            wct = qw / ql
            if wct >= float(wct_threshold):
                eligible.append((float(wct), int(j), str(ws.name)))

        if not eligible:
            return schedule

        eligible.sort(key=lambda item: (-item[0], item[1]))
        chosen = eligible[:max_allow_now]

        # Split controls shared with past steps cleanly before mutating future controls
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
                remap[cid] = cid

        unique_future_cids = sorted(
            set(int(c) for c in schedule.step.control[step_idx + 1 :])
        )
        applied_rates: Dict[int, float] = {}
        for cid in unique_future_cids:
            W_list = schedule.control[cid].W
            if W_list is None:
                continue
            cur_inj_sum = sum(
                float(w.val) if str(w.type).lower() == "rate" else float((w.lims or {}).get("rate", 0.0))
                for w in W_list
                if bool(w.status) and int(w.sign) > 0
            )
            rem_cap = (
                float("inf")
                if total_inj_max is None
                else max(0.0, float(total_inj_max) - cur_inj_sum)
            )
            for _, j, _ in chosen:
                r_use = min(float(convert_rate_m3s), rem_cap)
                if np.isfinite(rem_cap):
                    rem_cap = max(0.0, rem_cap - r_use)
                _set_well_as_injector(W_list[j], r_use, float(bhp_limit))
                if j not in applied_rates:
                    applied_rates[j] = r_use

        for wct, j, wname in chosen:
            converted_wells.add(j)
            conv_events.append(
                {
                    "step_triggered": int(step_idx),
                    "convert_step": int(step_idx + 1),
                    "t_days": t_day,
                    "well_index": int(j),
                    "well": wname,
                    "wct_at_trigger": float(wct),
                    "rate_m3s": float(applied_rates.get(j, convert_rate_m3s)),
                }
            )
        return schedule

    _logic.conversion_events = conv_events  # type: ignore[attr-defined]
    return _logic


def _smooth_dev_and_grad(
    m: np.ndarray,
    lo: float,
    hi: float,
    *,
    mode: str,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless cost intensity & derivative wrt multiplier ``m``."""
    arr = np.asarray(m, dtype=np.float64)
    if mode == "gel" and hi <= 1.0 + 1e-12:
        val = 1.0 - arr
        grad = np.full_like(arr, -1.0)
        return val, grad
    if mode == "acid" and lo >= 1.0 - 1e-12:
        val = arr - 1.0
        grad = np.ones_like(arr)
        return val, grad
    d = arr - 1.0
    e2 = float(eps) * float(eps)
    rad = np.sqrt(d * d + e2)
    val = rad - float(eps)
    grad = d / rad
    return val, grad


def evaluate_intervention_costs(
    dts: ArrayLike,
    economics: InterventionEconomics,
    *,
    m_T: Optional[np.ndarray] = None,
    trans_stage_steps: Sequence[Sequence[int]] = (),
    trans_bounds: Tuple[float, float] = (0.05, 1.0),
    trans_stage_cost_active: Optional[Sequence[bool]] = None,
    m_WI: Optional[np.ndarray] = None,
    wi_stage_steps: Sequence[Sequence[int]] = (),
    wi_bounds: Tuple[float, float] = (1.0, 2.5),
    wi_stage_cost_active: Optional[Sequence[bool]] = None,
    conversion_events: Sequence[Any] = (),
    shut_in_events: Sequence[Dict[str, Any]] = (),
) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate discounted gel/acid/conversion/shut-in CAPEX and analytic gradients."""
    dt_arr = np.asarray(dts, dtype=np.float64).ravel()
    t_cum = np.cumsum(dt_arr)
    year_s = _DAYS_PER_YEAR * day
    d_fac = float(economics.discount_factor)

    def _disc_at_step(s: int) -> float:
        if d_fac == 0.0 or int(s) <= 0:
            return 1.0
        return float((1.0 + d_fac) ** (-float(t_cum[int(s) - 1]) / year_s))

    gel_capex = 0.0
    dC_dmT = (
        np.zeros_like(m_T, dtype=np.float64) if m_T is not None else np.empty((0, 0), dtype=np.float64)
    )
    if m_T is not None and m_T.size > 0:
        n_ts = int(m_T.shape[0])
        active_flags = (
            [True] * n_ts
            if trans_stage_cost_active is None
            else [bool(x) for x in trans_stage_cost_active]
        )
        for st_i in range(n_ts):
            if not active_flags[st_i]:
                continue
            steps_st = [int(s) for s in trans_stage_steps[st_i]]
            disc_s = _disc_at_step(min(steps_st) if steps_st else 0)
            unit_cost = disc_s * float(economics.gel_cost_per_edge)
            dev, ddev = _smooth_dev_and_grad(
                m_T[st_i],
                float(trans_bounds[0]),
                float(trans_bounds[1]),
                mode="gel",
                eps=float(economics.smooth_eps),
            )
            gel_capex += unit_cost * float(np.sum(dev))
            dC_dmT[st_i] = unit_cost * ddev

    acid_capex = 0.0
    dC_dmWI = (
        np.zeros_like(m_WI, dtype=np.float64) if m_WI is not None else np.empty((0, 0), dtype=np.float64)
    )
    if m_WI is not None and m_WI.size > 0:
        n_ws = int(m_WI.shape[0])
        active_flags_w = (
            [True] * n_ws
            if wi_stage_cost_active is None
            else [bool(x) for x in wi_stage_cost_active]
        )
        for st_i in range(n_ws):
            if not active_flags_w[st_i]:
                continue
            steps_st = [int(s) for s in wi_stage_steps[st_i]]
            disc_s = _disc_at_step(min(steps_st) if steps_st else 0)
            unit_cost = disc_s * float(economics.acid_cost_per_well)
            dev, ddev = _smooth_dev_and_grad(
                m_WI[st_i],
                float(wi_bounds[0]),
                float(wi_bounds[1]),
                mode="acid",
                eps=float(economics.smooth_eps),
            )
            acid_capex += unit_cost * float(np.sum(dev))
            dC_dmWI[st_i] = unit_cost * ddev

    conv_capex = 0.0
    for ev in conversion_events:
        if isinstance(ev, dict):
            t_d = ev.get("t_days")
            cs = int(ev.get("convert_step", ev.get("step_triggered", 0)))
        else:
            t_d = ev.convert_day
            cs = int(ev.convert_step)
        if t_d is not None:
            disc_c = (1.0 + d_fac) ** (-float(t_d) / _DAYS_PER_YEAR) if d_fac != 0.0 else 1.0
        else:
            disc_c = _disc_at_step(cs)
        conv_capex += float(disc_c) * float(economics.conversion_cost_per_well)

    shutin_capex = 0.0
    if float(economics.shutin_cost_per_well) != 0.0:
        for ev in shut_in_events:
            t_d = float(ev.get("t_days", 0.0))
            disc_sh = (1.0 + d_fac) ** (-t_d / _DAYS_PER_YEAR) if d_fac != 0.0 else 1.0
            shutin_capex += float(disc_sh) * float(economics.shutin_cost_per_well)

    total_capex = float(gel_capex + acid_capex + conv_capex + shutin_capex)
    breakdown = {
        "gel_capex": float(gel_capex),
        "acid_capex": float(acid_capex),
        "conversion_capex": float(conv_capex),
        "shutin_capex": float(shutin_capex),
        "total_capex": float(total_capex),
    }
    grads = {"dC_dmT": dC_dmT, "dC_dmWI": dC_dmWI}
    return total_capex, breakdown, grads


class TimeVaryingInterventionSpec:
    """Unified unit-box parameterization for rates, ``T(t)``, ``WI(t)`` & conversions."""

    def __init__(
        self,
        base_schedule: Schedule,
        *,
        conversion_events: Sequence[WellConversionEvent] = (),
        optimize_rates: bool = True,
        n_rate_periods: int = 12,
        injector_indices: Optional[Sequence[int]] = None,
        rate_bounds: Tuple[float, float] = (0.0, 150.0 / day),
        total_inj_max: Optional[float] = 636.0 / day,
        bhp_limit: float = 420.0 * barsa,
        trans_edge_indices: Optional[Sequence[int]] = None,
        edge_face_ix: Optional[Sequence[np.ndarray]] = None,
        trans_stage_steps: Optional[Sequence[Sequence[int]]] = None,
        trans_bounds: Tuple[float, float] = (0.05, 1.0),
        trans_stage_cost_active: Optional[Sequence[bool]] = None,
        wi_well_indices: Optional[Sequence[int]] = None,
        wi_stage_steps: Optional[Sequence[Sequence[int]]] = None,
        wi_bounds: Tuple[float, float] = (1.0, 2.5),
        wi_stage_cost_active: Optional[Sequence[bool]] = None,
        nf: Optional[int] = None,
    ) -> None:
        self.base_schedule = _copy_schedule(base_schedule)
        self.dts = np.asarray(self.base_schedule.step.val, dtype=np.float64).ravel()
        self.n_steps = int(self.dts.size)
        if self.n_steps == 0:
            raise ValueError("base_schedule must contain at least one timestep.")
        self.t_cum = np.cumsum(self.dts)
        self.t_total = float(self.t_cum[-1])

        first_W = self.base_schedule.control[int(self.base_schedule.step.control[0])].W or []
        self.nw = len(first_W)
        self.well_names = [str(w.name) for w in first_W]

        # Conversion events (deduplicated & enriched with names/days)
        conv_map: Dict[int, WellConversionEvent] = {}
        self.conversion_events: List[WellConversionEvent] = []
        for ev in conversion_events:
            wi = int(ev.well_idx)
            cs = int(ev.convert_step)
            if wi < 0 or wi >= self.nw:
                raise ValueError(f"Conversion well_idx {wi} out of range [0, {self.nw - 1}].")
            if cs < 0 or cs >= self.n_steps:
                raise ValueError(f"Conversion convert_step {cs} out of range [0, {self.n_steps - 1}].")
            if wi in conv_map:
                raise ValueError(f"Duplicate conversion event for well_idx={wi}.")
            c_day = (
                float(ev.convert_day)
                if ev.convert_day is not None
                else (0.0 if cs == 0 else float(self.t_cum[cs - 1] / day))
            )
            ev_clean = WellConversionEvent(
                well_idx=wi,
                convert_step=cs,
                rate_m3s=float(ev.rate_m3s),
                bhp_limit=float(ev.bhp_limit),
                well_name=str(ev.well_name) if ev.well_name else self.well_names[wi],
                convert_day=c_day,
            )
            conv_map[wi] = ev_clean
            self.conversion_events.append(ev_clean)
        self._conv_map = conv_map

        # Base well index vectors across template controls (immutable snapshot)
        self._base_wi_by_ctrl: List[List[np.ndarray]] = []
        for ctrl in self.base_schedule.control:
            if ctrl.W is None:
                self._base_wi_by_ctrl.append([])
            else:
                self._base_wi_by_ctrl.append(
                    [np.asarray(w.WI, dtype=np.float64).copy() for w in ctrl.W]
                )

        # ---- Block 1: Injection rates (initial injectors + converted producers) ----
        self.optimize_rates = bool(optimize_rates)
        self.n_rate_periods = int(n_rate_periods)
        self.bhp_limit = float(bhp_limit)
        self.total_inj_max = None if total_inj_max is None else float(total_inj_max)

        if injector_indices is None:
            self.init_inj_indices = np.array(
                [k for k, w in enumerate(first_W) if int(w.sign) > 0], dtype=np.intp
            )
        else:
            self.init_inj_indices = np.asarray(list(injector_indices), dtype=np.intp)
        init_inj_set = set(int(k) for k in self.init_inj_indices)
        all_inj_wells = list(self.init_inj_indices) + [
            ev.well_idx for ev in self.conversion_events if ev.well_idx not in init_inj_set
        ]
        self.all_inj_indices = np.asarray(all_inj_wells, dtype=np.intp)

        lo_r, hi_r = rate_bounds
        self.q_lo = float(lo_r)
        self.q_hi = float(hi_r)
        self.q_span = self.q_hi - self.q_lo
        if self.q_span <= 0.0:
            raise ValueError("Upper rate_bound must strictly exceed lower rate_bound.")

        self.period_edges = np.linspace(0.0, self.t_total, self.n_rate_periods + 1)
        period_dur = self.t_total / float(max(self.n_rate_periods, 1))
        step_p_idx = np.searchsorted(
            self.period_edges[1:],
            self.t_cum - 1e-6 * max(period_dur, 1.0),
            side="left",
        )
        self.step_to_rate_period = np.clip(
            step_p_idx, 0, max(self.n_rate_periods - 1, 0)
        ).astype(np.intp)

        # Rate slots: (slot_id, period_id, well_idx, active_steps)
        self.rate_slots: List[Dict[str, Any]] = []
        self._step_well_rate_slot: Dict[Tuple[int, int], int] = {}
        if self.optimize_rates:
            if self.n_rate_periods < 1:
                raise ValueError("n_rate_periods must be >= 1 when optimize_rates=True.")
            for p_id in range(self.n_rate_periods):
                p_steps = np.flatnonzero(self.step_to_rate_period == p_id)
                if p_steps.size == 0:
                    continue
                for w_idx in self.all_inj_indices:
                    wi = int(w_idx)
                    if wi in conv_map:
                        cs = int(conv_map[wi].convert_step)
                        act_steps = p_steps[p_steps >= cs]
                    else:
                        act_steps = p_steps
                    if act_steps.size == 0:
                        continue
                    sid = len(self.rate_slots)
                    self.rate_slots.append(
                        {
                            "slot": sid,
                            "period": int(p_id),
                            "well_idx": wi,
                            "well_name": self.well_names[wi],
                            "steps": act_steps.astype(np.intp),
                        }
                    )
                    for s in act_steps:
                        self._step_well_rate_slot[(int(s), wi)] = sid

        self.n_rate_vars = len(self.rate_slots)

        # ---- Block 2: Time-varying edge transmissibility T(t) ----
        self.edge_face_ix = (
            None
            if edge_face_ix is None
            else [np.asarray(f, dtype=np.intp).ravel() for f in edge_face_ix]
        )
        self.trans_edge_indices = (
            np.empty(0, dtype=np.intp)
            if trans_edge_indices is None
            else np.asarray(list(trans_edge_indices), dtype=np.intp)
        )
        self.trans_stage_steps: List[np.ndarray] = (
            []
            if trans_stage_steps is None
            else [np.asarray(list(st), dtype=np.intp) for st in trans_stage_steps]
        )
        self.trans_bounds = (float(trans_bounds[0]), float(trans_bounds[1]))
        self.trans_span = self.trans_bounds[1] - self.trans_bounds[0]
        if self.trans_bounds[0] <= 0.0 or self.trans_span <= 0.0:
            raise ValueError("trans_bounds must satisfy 0 < lo < hi.")
        self.trans_stage_cost_active = (
            [True] * len(self.trans_stage_steps)
            if trans_stage_cost_active is None
            else [bool(v) for v in trans_stage_cost_active]
        )
        if len(self.trans_stage_cost_active) != len(self.trans_stage_steps):
            raise ValueError("trans_stage_cost_active length must match trans_stage_steps.")

        self.n_trans_stages = len(self.trans_stage_steps) if self.trans_edge_indices.size > 0 else 0
        self.n_trans_edges = int(self.trans_edge_indices.size) if self.n_trans_stages > 0 else 0
        self.n_trans_vars = self.n_trans_stages * self.n_trans_edges
        self.step_to_trans_stage = np.full(self.n_steps, -1, dtype=np.intp)
        if self.n_trans_vars > 0:
            if self.edge_face_ix is None:
                raise ValueError("edge_face_ix must be provided when T(t) variables are active.")
            for st_id, st_arr in enumerate(self.trans_stage_steps):
                if np.any(st_arr < 0) or np.any(st_arr >= self.n_steps):
                    raise ValueError(f"trans_stage_steps[{st_id}] contains invalid step index.")
                if np.any(self.step_to_trans_stage[st_arr] >= 0):
                    raise ValueError("trans_stage_steps stages must be mutually disjoint.")
                self.step_to_trans_stage[st_arr] = int(st_id)

        if nf is not None:
            self.nf = int(nf)
        elif self.edge_face_ix is not None and any(f.size > 0 for f in self.edge_face_ix):
            self.nf = 1 + max(int(np.max(f)) for f in self.edge_face_ix if f.size > 0)
        else:
            self.nf = 0

        # ---- Block 3: Time-varying well index WI(t) ----
        self.wi_well_indices = (
            np.empty(0, dtype=np.intp)
            if wi_well_indices is None
            else np.asarray(list(wi_well_indices), dtype=np.intp)
        )
        self.wi_stage_steps: List[np.ndarray] = (
            []
            if wi_stage_steps is None
            else [np.asarray(list(st), dtype=np.intp) for st in wi_stage_steps]
        )
        self.wi_bounds = (float(wi_bounds[0]), float(wi_bounds[1]))
        self.wi_span = self.wi_bounds[1] - self.wi_bounds[0]
        if self.wi_bounds[0] <= 0.0 or self.wi_span <= 0.0:
            raise ValueError("wi_bounds must satisfy 0 < lo < hi.")
        self.wi_stage_cost_active = (
            [True] * len(self.wi_stage_steps)
            if wi_stage_cost_active is None
            else [bool(v) for v in wi_stage_cost_active]
        )
        if len(self.wi_stage_cost_active) != len(self.wi_stage_steps):
            raise ValueError("wi_stage_cost_active length must match wi_stage_steps.")

        self.n_wi_stages = len(self.wi_stage_steps) if self.wi_well_indices.size > 0 else 0
        self.n_wi_wells = int(self.wi_well_indices.size) if self.n_wi_stages > 0 else 0
        self.n_wi_vars = self.n_wi_stages * self.n_wi_wells
        self.step_to_wi_stage = np.full(self.n_steps, -1, dtype=np.intp)
        if self.n_wi_vars > 0:
            for st_id, st_arr in enumerate(self.wi_stage_steps):
                if np.any(st_arr < 0) or np.any(st_arr >= self.n_steps):
                    raise ValueError(f"wi_stage_steps[{st_id}] contains invalid step index.")
                if np.any(self.step_to_wi_stage[st_arr] >= 0):
                    raise ValueError("wi_stage_steps stages must be mutually disjoint.")
                self.step_to_wi_stage[st_arr] = int(st_id)

        self.off_rate = 0
        self.off_trans = self.n_rate_vars
        self.off_wi = self.n_rate_vars + self.n_trans_vars
        self.dim = self.n_rate_vars + self.n_trans_vars + self.n_wi_vars
        if self.dim == 0:
            raise ValueError("TimeVaryingInterventionSpec must define at least 1 decision variable.")

    def default_x(self) -> np.ndarray:
        """Return baseline unit-box vector matching ``base_schedule`` & ``m_T=m_WI=1.0``."""
        x = np.zeros(self.dim, dtype=np.float64)
        if self.n_rate_vars > 0:
            for slot in self.rate_slots:
                wi = int(slot["well_idx"])
                if wi in self._conv_map:
                    q_init = float(self._conv_map[wi].rate_m3s)
                else:
                    s0 = int(slot["steps"][0])
                    ctrl = self.base_schedule.control[int(self.base_schedule.step.control[s0])]
                    assert ctrl.W is not None
                    w = ctrl.W[wi]
                    if str(w.type).lower() == "rate":
                        q_init = float(w.val)
                    elif w.lims is not None and "rate" in w.lims:
                        q_init = float(w.lims["rate"])
                    else:
                        q_init = float(w.val)
                x[slot["slot"]] = np.clip((q_init - self.q_lo) / self.q_span, 0.0, 1.0)
        if self.n_trans_vars > 0:
            u_t = np.clip((1.0 - self.trans_bounds[0]) / self.trans_span, 0.0, 1.0)
            x[self.off_trans : self.off_wi] = u_t
        if self.n_wi_vars > 0:
            u_w = np.clip((1.0 - self.wi_bounds[0]) / self.wi_span, 0.0, 1.0)
            x[self.off_wi :] = u_w
        return x

    def unpack(self, x: ArrayLike) -> Dict[str, np.ndarray]:
        """Unpack flat unit-box ``x`` into physical rates, ``m_T``, and ``m_WI``."""
        x_arr = np.clip(np.asarray(x, dtype=np.float64).ravel(), 0.0, 1.0)
        if x_arr.size != self.dim:
            raise ValueError(f"Expected vector length {self.dim}, got {x_arr.size}.")

        q_slots = (
            self.q_lo + x_arr[self.off_rate : self.off_trans] * self.q_span
            if self.n_rate_vars > 0
            else np.empty(0, dtype=np.float64)
        )
        m_T = (
            self.trans_bounds[0]
            + x_arr[self.off_trans : self.off_wi].reshape(self.n_trans_stages, self.n_trans_edges)
            * self.trans_span
            if self.n_trans_vars > 0
            else np.empty((0, 0), dtype=np.float64)
        )
        m_WI = (
            self.wi_bounds[0]
            + x_arr[self.off_wi :].reshape(self.n_wi_stages, self.n_wi_wells) * self.wi_span
            if self.n_wi_vars > 0
            else np.empty((0, 0), dtype=np.float64)
        )
        return {"q_slots": q_slots, "m_T": m_T, "m_WI": m_WI}

    def pack(
        self,
        *,
        q_slots: Optional[ArrayLike] = None,
        m_T: Optional[ArrayLike] = None,
        m_WI: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        """Inverse of :meth:`unpack`: map physical arrays back to unit-box ``x``."""
        x = self.default_x()
        if q_slots is not None and self.n_rate_vars > 0:
            q_arr = np.asarray(q_slots, dtype=np.float64).ravel()
            x[self.off_rate : self.off_trans] = np.clip((q_arr - self.q_lo) / self.q_span, 0.0, 1.0)
        if m_T is not None and self.n_trans_vars > 0:
            mt_arr = np.asarray(m_T, dtype=np.float64).ravel()
            x[self.off_trans : self.off_wi] = np.clip(
                (mt_arr - self.trans_bounds[0]) / self.trans_span, 0.0, 1.0
            )
        if m_WI is not None and self.n_wi_vars > 0:
            mw_arr = np.asarray(m_WI, dtype=np.float64).ravel()
            x[self.off_wi :] = np.clip(
                (mw_arr - self.wi_bounds[0]) / self.wi_span, 0.0, 1.0
            )
        return x

    def build_schedule_and_trans_mult(
        self,
        x: ArrayLike,
        *,
        template_schedule: Optional[Schedule] = None,
        nf: Optional[int] = None,
    ) -> Tuple[Schedule, Optional[np.ndarray]]:
        """Construct forward ``Schedule`` (with rates, ``WI(t)``, conversions) & ``step_trans_mult``."""
        vals = self.unpack(x)
        q_slots = vals["q_slots"]
        m_T = vals["m_T"]
        m_WI = vals["m_WI"]

        src_sched = self.base_schedule if template_schedule is None else template_schedule
        new_ctrls: List[Control] = []
        sig_map: Dict[Tuple[Any, ...], int] = {}
        new_step_ctrl = np.zeros(self.n_steps, dtype=np.intp)

        for s in range(self.n_steps):
            orig_cid = int(src_sched.step.control[s])
            rate_p = int(self.step_to_rate_period[s]) if self.optimize_rates else -1
            wi_st = int(self.step_to_wi_stage[s])
            active_convs = tuple(
                i for i, ev in enumerate(self.conversion_events) if s >= int(ev.convert_step)
            )
            key = (orig_cid, rate_p, wi_st, active_convs)
            if key not in sig_map:
                src_c = src_sched.control[orig_cid]
                cloned = Control(
                    W=None if src_c.W is None else [_copy_well(w) for w in src_c.W],
                    bc=src_c.bc,
                    src=src_c.src,
                )
                if cloned.W is not None:
                    # Apply explicit conversions active at step s
                    for ev_i in active_convs:
                        ev = self.conversion_events[ev_i]
                        _set_well_as_injector(
                            cloned.W[int(ev.well_idx)], ev.rate_m3s, ev.bhp_limit
                        )
                    # Apply optimized rates for any active rate slot at (step s, well k)
                    if self.n_rate_vars > 0:
                        for w_idx in self.all_inj_indices:
                            wi_k = int(w_idx)
                            sid = self._step_well_rate_slot.get((s, wi_k))
                            if sid is not None:
                                w_obj = cloned.W[wi_k]
                                r_val = float(q_slots[sid])
                                w_obj.type = "rate"
                                w_obj.val = r_val
                                lims = {} if w_obj.lims is None else dict(w_obj.lims)
                                lims["rate"] = r_val
                                lims["bhp"] = self.bhp_limit
                                w_obj.lims = lims
                    # Apply WI(t) multipliers cleanly from base snapshot
                    if self.n_wi_vars > 0 and wi_st >= 0:
                        base_cid = int(self.base_schedule.step.control[s])
                        base_wi_list = self._base_wi_by_ctrl[base_cid]
                        for loc_j, w_idx in enumerate(self.wi_well_indices):
                            wi_k = int(w_idx)
                            if cloned.W[wi_k].WI.size == base_wi_list[wi_k].size:
                                w_ref = base_wi_list[wi_k]
                            else:
                                w_ref = np.asarray(cloned.W[wi_k].WI, dtype=np.float64)
                            cloned.W[wi_k].WI = w_ref * float(m_WI[wi_st, loc_j])

                sig_map[key] = len(new_ctrls)
                new_ctrls.append(cloned)
            new_step_ctrl[s] = sig_map[key]

        out_sched = Schedule(
            control=new_ctrls,
            step=StepSpec(
                val=src_sched.step.val.astype(np.float64).copy(),
                control=new_step_ctrl,
            ),
        )

        use_nf = self.nf if nf is None else int(nf)
        if self.n_trans_vars > 0 and use_nf > 0:
            assert self.edge_face_ix is not None
            step_trans_mult = np.ones((self.n_steps, use_nf), dtype=np.float64)
            for st_id, st_arr in enumerate(self.trans_stage_steps):
                for loc_e, eid in enumerate(self.trans_edge_indices):
                    f_ix = self.edge_face_ix[int(eid)]
                    if f_ix.size > 0:
                        step_trans_mult[np.ix_(st_arr, f_ix)] = float(m_T[st_id, loc_e])
        else:
            step_trans_mult = None

        return out_sched, step_trans_mult

    def chain_adjoint_gradients(
        self, adj_out: Dict[str, Any], x: ArrayLike
    ) -> np.ndarray:
        """Chain exact Multi-RHS adjoint sensitivities into unit-box ``dJ/dx``."""
        vals = self.unpack(x)
        m_T = vals["m_T"]
        m_WI = vals["m_WI"]

        psr = np.asarray(adj_out["per_step_rate"], dtype=np.float64)
        if psr.ndim != 3:
            raise ValueError(f"Expected 3D per_step_rate, got shape {psr.shape}.")
        n_rhs = int(psr.shape[2])
        grad_x = np.zeros((self.dim, n_rhs), dtype=np.float64)

        if self.n_rate_vars > 0:
            for slot in self.rate_slots:
                sid = int(slot["slot"])
                wi = int(slot["well_idx"])
                steps = slot["steps"]
                grad_x[sid, :] = np.sum(psr[steps, wi, :], axis=0) * self.q_span

        if self.n_trans_vars > 0:
            dlnT = np.asarray(adj_out["per_step_dJ_dlnT_edge"], dtype=np.float64)
            for st_id, st_arr in enumerate(self.trans_stage_steps):
                for loc_e, eid in enumerate(self.trans_edge_indices):
                    idx = self.off_trans + st_id * self.n_trans_edges + loc_e
                    mult_v = float(m_T[st_id, loc_e])
                    d_ln = np.sum(dlnT[st_arr, int(eid), :], axis=0)
                    grad_x[idx, :] = (d_ln / mult_v) * self.trans_span

        if self.n_wi_vars > 0:
            dlnW = np.asarray(adj_out["per_step_dJ_dlnwi_well"], dtype=np.float64)
            for st_id, st_arr in enumerate(self.wi_stage_steps):
                for loc_j, w_idx in enumerate(self.wi_well_indices):
                    idx = self.off_wi + st_id * self.n_wi_wells + loc_j
                    mult_v = float(m_WI[st_id, loc_j])
                    d_ln = np.sum(dlnW[st_arr, int(w_idx), :], axis=0)
                    grad_x[idx, :] = (d_ln / mult_v) * self.wi_span

        return grad_x

    def linear_constraints(self) -> Optional[Dict[str, np.ndarray]]:
        """Build dimensionless per-period total-injection inequality constraints."""
        if not self.optimize_rates or self.total_inj_max is None or self.n_rate_vars == 0:
            return None

        rows: List[np.ndarray] = []
        rhs: List[float] = []
        for p_id in range(self.n_rate_periods):
            slots_p = [sl for sl in self.rate_slots if int(sl["period"]) == p_id]
            if not slots_p:
                continue
            n_act = len(slots_p)
            scale = max(float(n_act) * self.q_span, float(self.total_inj_max), 1e-30)
            row = np.zeros(self.dim, dtype=np.float64)
            for sl in slots_p:
                row[int(sl["slot"])] = self.q_span / scale
            b_val = (float(self.total_inj_max) - float(n_act) * self.q_lo) / scale
            rows.append(row)
            rhs.append(b_val)

        if not rows:
            return None
        return {"A": np.vstack(rows), "b": np.asarray(rhs, dtype=np.float64)}

    def apply_to_fine_schedule(
        self,
        x: ArrayLike,
        fine_schedule: Schedule,
        *,
        nf_fine: Optional[int] = None,
        corridor_face_groups: Optional[Sequence[np.ndarray]] = None,
    ) -> Tuple[Schedule, Optional[np.ndarray]]:
        """Transfer optimized rates, conversions, ``WI(t)`` & optional corridor ``T(t)`` to 2D/3D."""
        vals = self.unpack(x)
        q_slots = vals["q_slots"]
        m_T = vals["m_T"]
        m_WI = vals["m_WI"]

        fine_copy = _copy_schedule(fine_schedule)
        if int(fine_copy.step.val.size) != self.n_steps:
            raise ValueError(
                f"fine_schedule has {fine_copy.step.val.size} steps; expected {self.n_steps}."
            )
        base_fine_wi = [
            [] if c.W is None else [np.asarray(w.WI, dtype=np.float64).copy() for w in c.W]
            for c in fine_copy.control
        ]

        new_ctrls: List[Control] = []
        sig_map: Dict[Tuple[Any, ...], int] = {}
        new_step_ctrl = np.zeros(self.n_steps, dtype=np.intp)

        for s in range(self.n_steps):
            orig_cid = int(fine_copy.step.control[s])
            rate_p = int(self.step_to_rate_period[s]) if self.optimize_rates else -1
            wi_st = int(self.step_to_wi_stage[s])
            active_convs = tuple(
                i for i, ev in enumerate(self.conversion_events) if s >= int(ev.convert_step)
            )
            key = (orig_cid, rate_p, wi_st, active_convs)
            if key not in sig_map:
                src_c = fine_copy.control[orig_cid]
                cloned = Control(
                    W=None if src_c.W is None else [_copy_well(w) for w in src_c.W],
                    bc=src_c.bc,
                    src=src_c.src,
                )
                if cloned.W is not None:
                    for ev_i in active_convs:
                        ev = self.conversion_events[ev_i]
                        _set_well_as_injector(
                            cloned.W[int(ev.well_idx)], ev.rate_m3s, ev.bhp_limit
                        )
                    if self.n_rate_vars > 0:
                        for w_idx in self.all_inj_indices:
                            wi_k = int(w_idx)
                            sid = self._step_well_rate_slot.get((s, wi_k))
                            if sid is not None:
                                w_obj = cloned.W[wi_k]
                                r_val = float(q_slots[sid])
                                w_obj.type = "rate"
                                w_obj.val = r_val
                                lims = {} if w_obj.lims is None else dict(w_obj.lims)
                                lims["rate"] = r_val
                                lims["bhp"] = self.bhp_limit
                                w_obj.lims = lims
                    if self.n_wi_vars > 0 and wi_st >= 0:
                        for loc_j, w_idx in enumerate(self.wi_well_indices):
                            wi_k = int(w_idx)
                            cloned.W[wi_k].WI = (
                                base_fine_wi[orig_cid][wi_k] * float(m_WI[wi_st, loc_j])
                            )
                sig_map[key] = len(new_ctrls)
                new_ctrls.append(cloned)
            new_step_ctrl[s] = sig_map[key]

        out_sched = Schedule(
            control=new_ctrls,
            step=StepSpec(
                val=fine_copy.step.val.astype(np.float64).copy(),
                control=new_step_ctrl,
            ),
        )

        fine_trans_mult: Optional[np.ndarray] = None
        if (
            self.n_trans_vars > 0
            and corridor_face_groups is not None
            and nf_fine is not None
            and int(nf_fine) > 0
        ):
            fine_trans_mult = np.ones((self.n_steps, int(nf_fine)), dtype=np.float64)
            for st_id, st_arr in enumerate(self.trans_stage_steps):
                for loc_e, eid in enumerate(self.trans_edge_indices):
                    f_ix = np.asarray(corridor_face_groups[int(eid)], dtype=np.intp).ravel()
                    if f_ix.size > 0:
                        fine_trans_mult[np.ix_(st_arr, f_ix)] = float(m_T[st_id, loc_e])

        return out_sched, fine_trans_mult


def intervention_production_metrics(
    states: Sequence[State],
    schedule: Schedule,
    *,
    economics: Optional[InterventionEconomics] = None,
    capex_breakdown: Optional[Dict[str, float]] = None,
    early_window_days: float = 1800.0,
) -> Dict[str, Any]:
    """Compute field metrics handling mid-horizon well sign flips (conversions) & Net NPV."""
    econ = InterventionEconomics() if economics is None else economics
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    dt_days = dts / day
    t_days = np.cumsum(dt_days)
    n_steps = int(dts.size)
    if len(states) != n_steps or n_steps == 0:
        raise ValueError(f"Expected {n_steps} non-empty states, got {len(states)}.")

    nw = len(states[0].well_sol)
    well_names = [str(ws.name) for ws in states[0].well_sol]
    qWs = np.zeros((n_steps, nw), dtype=np.float64)
    qOs = np.zeros((n_steps, nw), dtype=np.float64)
    bhp = np.zeros((n_steps, nw), dtype=np.float64)
    signs = np.zeros((n_steps, nw), dtype=np.intp)
    status = np.zeros((n_steps, nw), dtype=bool)

    for i, st in enumerate(states):
        for j, ws in enumerate(st.well_sol):
            qWs[i, j] = float(ws.qWs)
            qOs[i, j] = float(ws.qOs)
            bhp[i, j] = float(ws.pressure)
            signs[i, j] = int(ws.sign)
            status[i, j] = bool(ws.status)

    inj_mask = status & (signs > 0)
    prod_mask = status & (signs < 0)

    fopr = np.sum(np.where(prod_mask, -qOs, 0.0), axis=1) * day
    fwpr = np.sum(np.where(prod_mask, -qWs, 0.0), axis=1) * day
    fwir = np.sum(np.where(inj_mask, qWs, 0.0), axis=1) * day
    fliq = np.maximum(fopr, 0.0) + np.maximum(fwpr, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fwct = np.where(fliq > 1e-12, np.maximum(fwpr, 0.0) / fliq, 0.0)

    cum_oil = float(np.sum(fopr * dt_days))
    cum_wp = float(np.sum(fwpr * dt_days))
    cum_wi = float(np.sum(fwir * dt_days))

    gross_npv, step_cf_disc = npv_ow(
        states,
        schedule,
        oil_price=econ.oil_price,
        water_prod_cost=econ.water_prod_cost,
        water_inj_cost=econ.water_inj_cost,
        discount_factor=econ.discount_factor,
        unit="m3",
        return_step_cashflows=True,
    )

    capex_dict = (
        {
            "gel_capex": 0.0,
            "acid_capex": 0.0,
            "conversion_capex": 0.0,
            "shutin_capex": 0.0,
            "total_capex": 0.0,
        }
        if capex_breakdown is None
        else dict(capex_breakdown)
    )
    total_capex = float(capex_dict.get("total_capex", 0.0))
    net_npv = float(gross_npv) - total_capex

    early_mask = t_days <= float(early_window_days) + 1e-6
    max_fwct_early = float(np.max(fwct[early_mask])) if np.any(early_mask) else 0.0
    inj_bhp_vals = bhp[inj_mask] / barsa
    max_inj_bhp_bar = float(np.max(inj_bhp_vals)) if inj_bhp_vals.size > 0 else 0.0

    # Detect dynamic conversion & shut-in events directly from state trajectory
    conv_events: List[Dict[str, Any]] = []
    shut_events: List[Dict[str, Any]] = []
    for j, wname in enumerate(well_names):
        if signs[0, j] < 0 and np.any(signs[:, j] > 0):
            k_conv = int(np.flatnonzero(signs[:, j] > 0)[0])
            conv_events.append(
                {
                    "well": wname,
                    "well_index": int(j),
                    "convert_step": k_conv,
                    "convert_day": float(0.0 if k_conv == 0 else t_days[k_conv - 1]),
                }
            )
        if status[0, j] and np.any(~status[:, j]):
            k_shut = int(np.flatnonzero(~status[:, j])[0])
            shut_events.append(
                {
                    "well": wname,
                    "well_index": int(j),
                    "shut_step": k_shut,
                    "shut_day": float(t_days[k_shut]),
                }
            )

    return {
        "well_names": well_names,
        "t_days": t_days,
        "dt_days": dt_days,
        "qWs": qWs,
        "qOs": qOs,
        "bhp": bhp,
        "signs": signs,
        "status": status,
        "FOPR": fopr,
        "FWPR": fwpr,
        "FWIR": fwir,
        "FWCT": fwct,
        "cum_oil_m3": cum_oil,
        "cum_water_prod_m3": cum_wp,
        "cum_water_inj_m3": cum_wi,
        "gross_npv_disc": float(gross_npv),
        "total_capex": total_capex,
        "capex_breakdown": capex_dict,
        "net_npv_disc": net_npv,
        "step_cf_disc": step_cf_disc,
        "max_fwct_early": max_fwct_early,
        "fwct_end": float(fwct[-1]),
        "max_inj_bhp_bar": max_inj_bhp_bar,
        "conversion_events": conv_events,
        "shut_in_events": shut_events,
    }


def _partition_early_blocks(
    early_idx: List[int], n_blocks: int
) -> List[List[int]]:
    if not early_idx:
        return []
    nb = max(1, min(int(n_blocks), len(early_idx)))
    return [list(int(x) for x in arr) for arr in np.array_split(early_idx, nb) if arr.size > 0]


def make_intervention_adjoint_ks_eval(
    model: Any,
    state0: State,
    spec: TimeVaryingInterventionSpec,
    *,
    economics: Optional[InterventionEconomics] = None,
    wcut_max: float = 0.85,
    early_window_days: float = 1800.0,
    ks_rho: float = 50.0,
    n_wct_blocks: int = 6,
    control_logic_factory: Optional[Callable[[], Callable[[State, Schedule, int], Schedule]]] = None,
    adapter: Optional[FastOilWaterAdapter] = None,
) -> Callable[[np.ndarray], Dict[str, Any]]:
    """Build evaluation callback returning Net NPV, KS FWCT constraints, & adjoint grads."""
    econ = InterventionEconomics() if economics is None else economics
    adp = FastOilWaterAdapter(model) if adapter is None else adapter
    nc = adp.nc

    t_days = spec.t_cum / day
    early_idx = [int(i) for i in np.flatnonzero(t_days <= float(early_window_days) + 1e-6)]
    ks_blocks = _partition_early_blocks(early_idx, int(n_wct_blocks))
    n_ks = len(ks_blocks)

    def _eval(x_vec: np.ndarray) -> Dict[str, Any]:
        x_c = np.clip(np.asarray(x_vec, dtype=np.float64).ravel(), 0.0, 1.0)
        sched, step_t_mult = spec.build_schedule_and_trans_mult(x_c, nf=adp.nf)
        vals = spec.unpack(x_c)
        c_logic = None if control_logic_factory is None else control_logic_factory()

        _, states, rep = fast_simulate_schedule_ad(
            state0,
            model,
            sched,
            adapter=adp,
            control_logic=c_logic,
            step_trans_mult=step_t_mult,
        )
        eff_sched = rep["EffectiveSchedule"]
        shut_evs = getattr(c_logic, "shut_in_events", []) if c_logic is not None else []
        dyn_conv_evs = getattr(c_logic, "conversion_events", []) if c_logic is not None else []
        all_conv_evs = list(spec.conversion_events) + list(dyn_conv_evs)

        total_capex, capex_bd, capex_grads = evaluate_intervention_costs(
            spec.dts,
            econ,
            m_T=vals["m_T"] if spec.n_trans_vars > 0 else None,
            trans_stage_steps=spec.trans_stage_steps,
            trans_bounds=spec.trans_bounds,
            trans_stage_cost_active=spec.trans_stage_cost_active,
            m_WI=vals["m_WI"] if spec.n_wi_vars > 0 else None,
            wi_stage_steps=spec.wi_stage_steps,
            wi_bounds=spec.wi_bounds,
            wi_stage_cost_active=spec.wi_stage_cost_active,
            conversion_events=all_conv_evs,
            shut_in_events=shut_evs,
        )

        if bool(rep["Failure"]) or len(states) != spec.n_steps:
            return {
                "obj": -1e12,
                "grad_obj": np.zeros(spec.dim, dtype=np.float64),
                "g_ks": np.full(max(n_ks, 0), 1.0, dtype=np.float64),
                "J_ks": np.zeros((n_ks, spec.dim), dtype=np.float64),
                "c_true": np.full(len(early_idx), 1.0, dtype=np.float64),
                "max_true_viol": 1.0,
                "failed": True,
            }

        metrics = intervention_production_metrics(
            states,
            eff_sched,
            economics=econ,
            capex_breakdown=capex_bd,
            early_window_days=early_window_days,
        )

        # True & KS-aggregated early-window FWCT constraints
        step_c_map: Dict[int, float] = {}
        step_gx_map: Dict[int, np.ndarray] = {}
        for s in early_idx:
            cv, gx = watercut_constraint_step(
                states[s], wcut_max=float(wcut_max), mode="field", nc=nc
            )
            step_c_map[s] = float(cv)
            step_gx_map[s] = gx

        c_true = np.array([step_c_map[s] for s in early_idx], dtype=np.float64)
        max_true_viol = float(np.max(c_true)) if c_true.size > 0 else -float(wcut_max)

        g_ks = np.zeros(n_ks, dtype=np.float64)
        ks_block_w: List[Dict[int, float]] = []
        for b_i, grp in enumerate(ks_blocks):
            c_sub = np.array([step_c_map[s] for s in grp], dtype=np.float64)
            g_ks[b_i] = ks_aggregate(c_sub, beta=float(ks_rho))
            w_sub = ks_weights(c_sub, beta=float(ks_rho))
            ks_block_w.append({int(s): float(w) for s, w in zip(grp, w_sub)})

        m_rhs = 1 + n_ks

        def _rhs_builder(step: int, state: State, dt: float, wells: Any) -> np.ndarray:
            nw_cur = len(state.well_sol)
            R_mat = np.zeros((2 * nc + 3 * nw_cur, m_rhs), dtype=np.float64)
            R_mat[:, 0] = npv_ow(
                states,
                eff_sched,
                oil_price=econ.oil_price,
                water_prod_cost=econ.water_prod_cost,
                water_inj_cost=econ.water_inj_cost,
                discount_factor=econ.discount_factor,
                unit="m3",
                compute_partials=True,
                t_step=step,
                nc=nc,
            )
            gx_s = step_gx_map.get(int(step))
            if gx_s is not None:
                for b_i, w_dict in enumerate(ks_block_w):
                    wt = w_dict.get(int(step), 0.0)
                    if wt != 0.0:
                        R_mat[:, 1 + b_i] = wt * gx_s
            return R_mat

        adj_out = fast_adjoint_multi_rhs(
            state0,
            states,
            model,
            eff_sched,
            _rhs_builder,
            adapter=adp,
            edge_face_ix=spec.edge_face_ix,
            step_trans_mult=step_t_mult,
            return_per_step_trans_grad=(spec.n_trans_vars > 0),
            return_per_step_wi_grad=(spec.n_wi_vars > 0),
        )

        grad_mat = spec.chain_adjoint_gradients(adj_out, x_c)
        grad_gross_npv = grad_mat[:, 0].copy()

        # Subtract exact CAPEX derivatives from gross NPV gradient
        grad_capex = np.zeros(spec.dim, dtype=np.float64)
        if spec.n_trans_vars > 0:
            dC_dmT = capex_grads["dC_dmT"]
            for st_id in range(spec.n_trans_stages):
                for loc_e in range(spec.n_trans_edges):
                    idx = spec.off_trans + st_id * spec.n_trans_edges + loc_e
                    grad_capex[idx] = float(dC_dmT[st_id, loc_e]) * spec.trans_span
        if spec.n_wi_vars > 0:
            dC_dmWI = capex_grads["dC_dmWI"]
            for st_id in range(spec.n_wi_stages):
                for loc_j in range(spec.n_wi_wells):
                    idx = spec.off_wi + st_id * spec.n_wi_wells + loc_j
                    grad_capex[idx] = float(dC_dmWI[st_id, loc_j]) * spec.wi_span

        grad_net_npv = grad_gross_npv - grad_capex
        J_ks = grad_mat[:, 1 : 1 + n_ks].T.copy()

        return {
            "obj": float(metrics["net_npv_disc"]),
            "grad_obj": grad_net_npv,
            "grad_gross_npv": grad_gross_npv,
            "grad_capex": grad_capex,
            "g_ks": g_ks,
            "J_ks": J_ks,
            "c_true": c_true,
            "max_true_viol": max_true_viol,
            "failed": False,
            "metrics": metrics,
            "states": states,
            "schedule": eff_sched,
            "step_trans_mult": step_t_mult,
            "unpacked": vals,
        }

    return _eval


def optimize_interventions_and_controls(
    model: Any,
    state0: State,
    spec: TimeVaryingInterventionSpec,
    *,
    economics: Optional[InterventionEconomics] = None,
    wcut_max: float = 0.85,
    early_window_days: float = 1800.0,
    ks_rho: float = 50.0,
    n_wct_blocks: int = 6,
    max_iter: int = 35,
    ftol: float = 1e-5,
    obj_scale: float = 1e7,
    viol_tol: float = 1e-3,
    x0: Optional[ArrayLike] = None,
    control_logic_factory: Optional[Callable[[], Callable[[State, Schedule, int], Schedule]]] = None,
    adapter: Optional[FastOilWaterAdapter] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Co-optimize injector rates, ``T(t)``, and ``WI(t)`` via Multi-RHS KS-SLSQP."""
    x_init = (
        spec.default_x()
        if x0 is None
        else np.clip(np.asarray(x0, dtype=np.float64).ravel(), 0.0, 1.0)
    )
    lin_ineq = spec.linear_constraints()
    eval_fn = make_intervention_adjoint_ks_eval(
        model,
        state0,
        spec,
        economics=economics,
        wcut_max=wcut_max,
        early_window_days=early_window_days,
        ks_rho=ks_rho,
        n_wct_blocks=n_wct_blocks,
        control_logic_factory=control_logic_factory,
        adapter=adapter,
    )

    slsqp_res = solve_ks_slsqp(
        x_init,
        eval_fn,
        lin_ineq=lin_ineq,
        max_it=int(max_iter),
        ftol=float(ftol),
        obj_scale=float(obj_scale),
        viol_tol=float(viol_tol),
        verbose=verbose,
    )
    x_opt = np.asarray(slsqp_res["u_opt"], dtype=np.float64).ravel()
    ev_opt = eval_fn(x_opt)
    return {
        "x_opt": x_opt,
        "unpacked": spec.unpack(x_opt),
        "net_npv_disc": float(ev_opt["metrics"]["net_npv_disc"]),
        "gross_npv_disc": float(ev_opt["metrics"]["gross_npv_disc"]),
        "total_capex": float(ev_opt["metrics"]["total_capex"]),
        "capex_breakdown": ev_opt["metrics"]["capex_breakdown"],
        "max_fwct_early": float(ev_opt["metrics"]["max_fwct_early"]),
        "feasible": bool(slsqp_res["feasible"]),
        "n_evals": int(slsqp_res["n_evals"]),
        "n_iters": int(slsqp_res["n_iters"]),
        "wall_time_s": float(slsqp_res["wall_time_s"]),
        "metrics": ev_opt["metrics"],
        "states": ev_opt["states"],
        "schedule": ev_opt["schedule"],
        "step_trans_mult": ev_opt["step_trans_mult"],
        "slsqp_result": slsqp_res,
    }


def screen_and_optimize_conversions(
    model: Any,
    state0: State,
    base_schedule: Schedule,
    candidate_conversions: Sequence[Sequence[WellConversionEvent]],
    *,
    spec_kwargs: Optional[Dict[str, Any]] = None,
    economics: Optional[InterventionEconomics] = None,
    wcut_max: float = 0.85,
    early_window_days: float = 1800.0,
    ks_rho: float = 50.0,
    n_wct_blocks: int = 6,
    max_iter: int = 30,
    obj_scale: float = 1e7,
    control_logic_factory: Optional[Callable[[], Callable[[State, Schedule, int], Schedule]]] = None,
    adapter: Optional[FastOilWaterAdapter] = None,
) -> Dict[str, Any]:
    """Screen discrete conversion schedules via inner adjoint co-optimization."""
    adp = FastOilWaterAdapter(model) if adapter is None else adapter
    kw = {} if spec_kwargs is None else dict(spec_kwargs)
    candidates_out: List[Dict[str, Any]] = []

    best_feas: Optional[Dict[str, Any]] = None
    best_any: Optional[Dict[str, Any]] = None

    for idx, conv_seq in enumerate(candidate_conversions):
        spec = TimeVaryingInterventionSpec(
            base_schedule,
            conversion_events=list(conv_seq),
            **kw,
        )
        res = optimize_interventions_and_controls(
            model,
            state0,
            spec,
            economics=economics,
            wcut_max=wcut_max,
            early_window_days=early_window_days,
            ks_rho=ks_rho,
            n_wct_blocks=n_wct_blocks,
            max_iter=max_iter,
            obj_scale=obj_scale,
            control_logic_factory=control_logic_factory,
            adapter=adp,
        )
        entry = {
            "candidate_id": int(idx),
            "conversion_events": list(spec.conversion_events),
            "spec": spec,
            "result": res,
            "net_npv_disc": float(res["net_npv_disc"]),
            "max_fwct_early": float(res["max_fwct_early"]),
            "feasible": bool(res["feasible"]),
        }
        candidates_out.append(entry)

        if best_any is None or entry["net_npv_disc"] > best_any["net_npv_disc"]:
            best_any = entry
        if entry["feasible"]:
            if best_feas is None or entry["net_npv_disc"] > best_feas["net_npv_disc"]:
                best_feas = entry

    winner = best_feas if best_feas is not None else best_any
    assert winner is not None
    return {
        "best": winner,
        "candidates": candidates_out,
    }


__all__ = [
    "WellConversionEvent",
    "InterventionEconomics",
    "apply_well_conversions",
    "make_wct_conversion_logic",
    "evaluate_intervention_costs",
    "TimeVaryingInterventionSpec",
    "intervention_production_metrics",
    "make_intervention_adjoint_ks_eval",
    "optimize_interventions_and_controls",
    "screen_and_optimize_conversions",
]
