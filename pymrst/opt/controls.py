"""Control parameterization, schedule mapping, and linear constraint builders.

Maps scaled unit-box injector rate controls ``u in [0, 1]^(n_ctrl * n_inj)``
cleanly onto ``Schedule`` objects while keeping both ``w.val`` and
``w.lims["rate"]`` synchronized (preserving upper BHP safety limits) and
mapping per-step GRG-masked adjoint sensitivities back to control coordinates.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.ad.adjoint import _copy_schedule, _copy_well
from pymrst.ad.solver import Control, Schedule, StepSpec
from pymrst.units import barsa, day

ArrayLike = Any


class InjectorRateControlSpec:
    """Piecewise-constant injector rate parameterization over ``n_ctrl_periods``."""

    def __init__(
        self,
        base_schedule: Schedule,
        *,
        n_ctrl_periods: int = 12,
        injector_indices: Optional[Sequence[int]] = None,
        rate_bounds: Tuple[float, float] = (0.0, 150.0 / day),
        total_inj_max: Optional[float] = 636.0 / day,
        total_inj_eq: bool = False,
        ramp_max: Optional[float] = None,
        bhp_limit: Optional[float] = None,
    ) -> None:
        self.n_ctrl = int(n_ctrl_periods)
        if self.n_ctrl < 1:
            raise ValueError("n_ctrl_periods must be >= 1.")

        dts = np.asarray(base_schedule.step.val, dtype=np.float64).ravel()
        self.n_steps = int(dts.size)
        if self.n_steps == 0:
            raise ValueError("base_schedule must contain at least one timestep.")

        self.dts = dts.copy()
        self.t_cum = np.cumsum(dts)
        self.t_total = float(self.t_cum[-1])
        self.period_edges = np.linspace(0.0, self.t_total, self.n_ctrl + 1)

        # Partition each timestep into its control period based on step end time
        period_dur = self.t_total / float(self.n_ctrl)
        idx = np.searchsorted(
            self.period_edges[1:], self.t_cum - 1e-6 * max(period_dur, 1.0), side="left"
        )
        self.step_to_ctrl = np.clip(idx, 0, self.n_ctrl - 1).astype(np.intp)

        # Build clean template schedule with one independent Control per period
        first_W = base_schedule.control[int(base_schedule.step.control[0])].W or []
        self.nw = len(first_W)
        if injector_indices is None:
            self.inj_indices = np.array(
                [k for k, w in enumerate(first_W) if int(w.sign) > 0], dtype=np.intp
            )
        else:
            self.inj_indices = np.asarray(list(injector_indices), dtype=np.intp)

        self.n_inj = int(self.inj_indices.size)
        if self.n_inj == 0:
            raise ValueError("No injector wells found for control parameterization.")

        self.inj_names = [str(first_W[int(k)].name) for k in self.inj_indices]
        self.dim = self.n_ctrl * self.n_inj

        # Per-injector rate bounds [SI m3/s]
        lo_in, hi_in = rate_bounds
        if np.ndim(lo_in) == 0:
            self.q_lo = np.full(self.n_inj, float(lo_in), dtype=np.float64)
        else:
            self.q_lo = np.asarray(lo_in, dtype=np.float64).ravel()
        if np.ndim(hi_in) == 0:
            self.q_hi = np.full(self.n_inj, float(hi_in), dtype=np.float64)
        else:
            self.q_hi = np.asarray(hi_in, dtype=np.float64).ravel()
        if self.q_lo.size != self.n_inj or self.q_hi.size != self.n_inj:
            raise ValueError("rate_bounds dimensions must match n_inj.")
        self.q_span = self.q_hi - self.q_lo
        if np.any(self.q_span <= 0.0):
            raise ValueError("Upper rate bound must strictly exceed lower rate bound.")

        self.total_inj_max = None if total_inj_max is None else float(total_inj_max)
        self.total_inj_eq = bool(total_inj_eq)
        self.ramp_max = None if ramp_max is None else float(ramp_max)
        self.bhp_limit = None if bhp_limit is None else float(bhp_limit)

        # Build canonical n_ctrl-period template schedule from base_schedule
        rep_step = [
            int(np.flatnonzero(self.step_to_ctrl == cid)[0])
            if np.any(self.step_to_ctrl == cid)
            else min(cid, self.n_steps - 1)
            for cid in range(self.n_ctrl)
        ]
        ctrls: List[Control] = []
        for s_rep in rep_step:
            src_c = base_schedule.control[int(base_schedule.step.control[s_rep])]
            ctrls.append(
                Control(
                    W=None if src_c.W is None else [_copy_well(w) for w in src_c.W],
                    bc=src_c.bc,
                    src=src_c.src,
                )
            )
        self.template_schedule = Schedule(
            control=ctrls,
            step=StepSpec(val=self.dts.copy(), control=self.step_to_ctrl.copy()),
        )

    def period_step_indices(self, period: int) -> np.ndarray:
        """Return 0-based timestep indices belonging to control period ``period``."""
        return np.flatnonzero(self.step_to_ctrl == int(period))

    def rates_from_u(self, u: ArrayLike) -> np.ndarray:
        """Convert flat unit-box vector ``u`` to ``(n_ctrl, n_inj)`` rates [m3/s]."""
        u_arr = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
        if u_arr.size != self.dim:
            raise ValueError(f"Expected control vector of size {self.dim}, got {u_arr.size}.")
        u_2d = u_arr.reshape(self.n_ctrl, self.n_inj)
        return self.q_lo[None, :] + u_2d * self.q_span[None, :]

    def u_from_rates(self, q_2d: ArrayLike) -> np.ndarray:
        """Convert ``(n_ctrl, n_inj)`` rates [m3/s] to flat unit-box vector ``u``."""
        q = np.asarray(q_2d, dtype=np.float64).reshape(self.n_ctrl, self.n_inj)
        u_2d = (q - self.q_lo[None, :]) / self.q_span[None, :]
        return np.clip(u_2d, 0.0, 1.0).ravel()

    def u_from_schedule(self, schedule: Schedule) -> np.ndarray:
        """Extract unit-box control vector from ``schedule`` by period-averaging rates."""
        q_2d = np.zeros((self.n_ctrl, self.n_inj), dtype=np.float64)
        for cid in range(self.n_ctrl):
            s_idx = self.period_step_indices(cid)
            if s_idx.size == 0:
                continue
            acc = np.zeros(self.n_inj, dtype=np.float64)
            for s in s_idx:
                ctrl = schedule.control[int(schedule.step.control[int(s)])]
                assert ctrl.W is not None
                for j, wi in enumerate(self.inj_indices):
                    w = ctrl.W[int(wi)]
                    if w.type.lower() == "rate":
                        acc[j] += float(w.val)
                    elif w.lims is not None and "rate" in w.lims:
                        acc[j] += float(w.lims["rate"])
                    else:
                        acc[j] += float(w.val)
            q_2d[cid] = acc / float(s_idx.size)
        return self.u_from_rates(q_2d)

    def _apply_rates_to_wells(self, wells: Sequence[Any], q_row: np.ndarray) -> None:
        for j, wi in enumerate(self.inj_indices):
            w = wells[int(wi)]
            rate_val = float(q_row[j])
            w.type = "rate"
            w.val = rate_val
            if w.lims is None:
                w.lims = {}
            else:
                w.lims = dict(w.lims)
            # CRITICAL: oilwater._check_well_limit_switch reads BOTH w.val and w.lims["rate"]
            w.lims["rate"] = rate_val
            if self.bhp_limit is not None:
                w.lims["bhp"] = self.bhp_limit

    def schedule_from_u(
        self, u: ArrayLike, *, template_schedule: Optional[Schedule] = None
    ) -> Schedule:
        """Map unit-box vector ``u`` onto a deep-copied ``Schedule``.

        When ``template_schedule`` is supplied (e.g. an ``EffectiveSchedule``
        carrying mid-horizon reactive producer shut-ins), all well statuses and
        grid/well indices from ``template_schedule`` are preserved step-by-step.
        """
        q_2d = self.rates_from_u(u)
        if template_schedule is None:
            sched = _copy_schedule(self.template_schedule)
            for cid in range(self.n_ctrl):
                W_list = sched.control[cid].W
                if W_list is not None:
                    self._apply_rates_to_wells(W_list, q_2d[cid])
            return sched

        # Split controls cleanly by (template_ctrl_id, period_id) so realized shut-ins stay intact
        new_ctrls: List[Control] = []
        pair_map: Dict[Tuple[int, int], int] = {}
        new_step_ctrl = np.zeros(self.n_steps, dtype=np.intp)
        for s in range(self.n_steps):
            src_cid = int(template_schedule.step.control[s])
            per_id = int(self.step_to_ctrl[s])
            key = (src_cid, per_id)
            if key not in pair_map:
                src_c = template_schedule.control[src_cid]
                cloned = Control(
                    W=None if src_c.W is None else [_copy_well(w) for w in src_c.W],
                    bc=src_c.bc,
                    src=src_c.src,
                )
                if cloned.W is not None:
                    self._apply_rates_to_wells(cloned.W, q_2d[per_id])
                pair_map[key] = len(new_ctrls)
                new_ctrls.append(cloned)
            new_step_ctrl[s] = pair_map[key]

        return Schedule(
            control=new_ctrls,
            step=StepSpec(
                val=template_schedule.step.val.astype(np.float64).copy(),
                control=new_step_ctrl,
            ),
        )

    def apply_to_3d_schedule(self, u: ArrayLike, schedule_3d: Schedule) -> Schedule:
        """Transfer unit-box injector rates ``u`` onto the 3D fine-scale ``Schedule``."""
        return self.schedule_from_u(u, template_schedule=schedule_3d)

    def grad_u_from_per_step_rate(self, per_step_rate: np.ndarray) -> np.ndarray:
        """Chain per-step GRG-masked ``dJ/dq_rate`` into unit-box gradient ``dJ/du``.

        Works identically regardless of how many split controls an effective
        schedule accumulated from reactive shut-in events.
        """
        arr = np.asarray(per_step_rate, dtype=np.float64)
        if arr.ndim == 2:
            # (n_steps, nw)
            sub = arr[:, self.inj_indices]
            g_2d = np.zeros((self.n_ctrl, self.n_inj), dtype=np.float64)
            np.add.at(g_2d, self.step_to_ctrl, sub)
            g_2d *= self.q_span[None, :]
            return g_2d.ravel()
        if arr.ndim == 3:
            # (n_steps, nw, n_rhs)
            n_rhs = int(arr.shape[2])
            sub = arr[:, self.inj_indices, :]
            g_3d = np.zeros((self.n_ctrl, self.n_inj, n_rhs), dtype=np.float64)
            np.add.at(g_3d, self.step_to_ctrl, sub)
            g_3d *= self.q_span[None, :, None]
            return g_3d.reshape(self.dim, n_rhs)
        raise ValueError(f"Expected 2D or 3D per_step_rate array, got shape {arr.shape}.")

    def linear_constraints(
        self,
    ) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
        """Build dimensionless linear ``lin_eq`` and ``lin_ineq`` constraints in ``u`` space."""
        eq_rows: List[np.ndarray] = []
        eq_rhs: List[float] = []
        ineq_rows: List[np.ndarray] = []
        ineq_rhs: List[float] = []

        if self.total_inj_max is not None:
            scale = max(float(np.sum(self.q_span)), self.total_inj_max, 1e-30)
            b_val = (self.total_inj_max - float(np.sum(self.q_lo))) / scale
            row_vals = self.q_span / scale
            for k in range(self.n_ctrl):
                row = np.zeros(self.dim, dtype=np.float64)
                row[k * self.n_inj : (k + 1) * self.n_inj] = row_vals
                if self.total_inj_eq:
                    eq_rows.append(row)
                    eq_rhs.append(b_val)
                else:
                    ineq_rows.append(row)
                    ineq_rhs.append(b_val)

        if self.ramp_max is not None and self.n_ctrl > 1:
            rm = float(self.ramp_max)
            for k in range(1, self.n_ctrl):
                for j in range(self.n_inj):
                    c_prev = (k - 1) * self.n_inj + j
                    c_curr = k * self.n_inj + j
                    r_pos = np.zeros(self.dim, dtype=np.float64)
                    r_pos[c_curr] = 1.0
                    r_pos[c_prev] = -1.0
                    ineq_rows.append(r_pos)
                    ineq_rhs.append(rm)

                    r_neg = np.zeros(self.dim, dtype=np.float64)
                    r_neg[c_curr] = -1.0
                    r_neg[c_prev] = 1.0
                    ineq_rows.append(r_neg)
                    ineq_rhs.append(rm)

        lin_eq = (
            {"A": np.vstack(eq_rows), "b": np.asarray(eq_rhs, dtype=np.float64)}
            if eq_rows
            else None
        )
        lin_ineq = (
            {"A": np.vstack(ineq_rows), "b": np.asarray(ineq_rhs, dtype=np.float64)}
            if ineq_rows
            else None
        )
        return lin_eq, lin_ineq


__all__ = [
    "InjectorRateControlSpec",
]
