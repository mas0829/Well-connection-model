"""Interwell channeling, edge phase-flux split, and profile-control adjoint diagnostics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from pymrst.ad.solver import Schedule
from pymrst.core.state import State
from pymrst.core.well import Well
from pymrst.opt.fast_oilwater import FastOilWaterAdapter, fast_adjoint_multi_rhs
from pymrst.opt.objectives import npv_ow
from pymrst.units import day


def compute_edge_phase_fluxes(
    states: Sequence[State],
    model: Any,
    gpsnet: Any,
    schedule: Optional[Schedule] = None,
    *,
    adapter: Optional[FastOilWaterAdapter] = None,
) -> Dict[str, Any]:
    """Recompute per-edge water/oil phase fluxes and breakthrough metrics from ``states``.

    Since ``state.flux`` only stores total volumetric flux ``vW + vO``, this helper
    recomputes surface/reservoir phase fluxes ``(vW, vO, bWvW, bOvO)`` directly from
    converged ``(state.pressure, state.s, model.operators, model.fluid)``.
    """
    adp = FastOilWaterAdapter(model) if adapter is None else adapter
    n_steps = len(states)
    nf = adp.nf
    face_ix = gpsnet.graph.face_ix
    n_edges = len(face_ix)

    vW_all = np.zeros((n_steps, nf), dtype=np.float64)
    vO_all = np.zeros((n_steps, nf), dtype=np.float64)
    bWvW_all = np.zeros((n_steps, nf), dtype=np.float64)
    bOvO_all = np.zeros((n_steps, nf), dtype=np.float64)

    if nf > 0:
        T = np.asarray(model.operators.T, dtype=np.float64).ravel()
        c1, c2 = adp.c1, adp.c2
        gdz = adp.gdz
        for i, st in enumerate(states):
            p = st.pressure.astype(np.float64, copy=False)
            sW = st.s[:, 0].astype(np.float64, copy=False)
            pr = adp._eval_state_props(p, sW)
            pW = pr["pW"]
            rhoW = pr["rhoW"]
            rhoO = pr["rhoO"]
            dpW = (pW[c2] - pW[c1]) - 0.5 * (rhoW[c1] + rhoW[c2]) * gdz
            dpO = (p[c2] - p[c1]) - 0.5 * (rhoO[c1] + rhoO[c2]) * gdz
            ucw = np.where(dpW <= 0.0, c1, c2)
            uco = np.where(dpO <= 0.0, c1, c2)
            vW = -pr["mobW"][ucw] * T * dpW
            vO = -pr["mobO"][uco] * T * dpO
            vW_all[i] = vW
            vO_all[i] = vO
            bWvW_all[i] = pr["bW"][ucw] * vW
            bOvO_all[i] = pr["bO"][uco] * vO

    if schedule is not None:
        dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
        t_days = np.cumsum(dts) / day
    else:
        dts = np.ones(n_steps, dtype=np.float64)
        t_days = np.arange(1, n_steps + 1, dtype=np.float64)

    # Producer-end face of each edge is face_ix[e][-1]
    end_faces = np.array([int(f_arr[-1]) for f_arr in face_ix], dtype=np.intp)
    edge_qw_m3d = np.maximum(bWvW_all[:, end_faces], 0.0) * day
    edge_qo_m3d = np.maximum(bOvO_all[:, end_faces], 0.0) * day
    edge_ql_m3d = edge_qw_m3d + edge_qo_m3d
    with np.errstate(divide="ignore", invalid="ignore"):
        edge_wct_end = np.where(edge_ql_m3d > 1e-12, edge_qw_m3d / edge_ql_m3d, 0.0)

    cum_water_m3 = np.sum(np.maximum(bWvW_all[:, end_faces], 0.0) * dts[:, None], axis=0)
    cum_oil_m3 = np.sum(np.maximum(bOvO_all[:, end_faces], 0.0) * dts[:, None], axis=0)

    bt_day_5pct = np.full(n_edges, np.inf, dtype=np.float64)
    bt_day_50pct = np.full(n_edges, np.inf, dtype=np.float64)
    for e in range(n_edges):
        idx5 = np.flatnonzero(edge_wct_end[:, e] >= 0.05)
        if idx5.size > 0:
            bt_day_5pct[e] = float(t_days[int(idx5[0])])
        idx50 = np.flatnonzero(edge_wct_end[:, e] >= 0.50)
        if idx50.size > 0:
            bt_day_50pct[e] = float(t_days[int(idx50[0])])

    return {
        "vW": vW_all,
        "vO": vO_all,
        "bWvW": bWvW_all,
        "bOvO": bOvO_all,
        "edge_qw_m3d": edge_qw_m3d,
        "edge_qo_m3d": edge_qo_m3d,
        "edge_wct_end": edge_wct_end,
        "cum_water_m3": cum_water_m3,
        "cum_oil_m3": cum_oil_m3,
        "bt_day_5pct": bt_day_5pct,
        "bt_day_50pct": bt_day_50pct,
        "final_wct": edge_wct_end[-1] if n_steps > 0 else np.zeros(n_edges),
        "t_days": t_days,
    }


def diagnose_interwell_channels(
    state0: State,
    states: Sequence[State],
    model: Any,
    schedule: Schedule,
    gpsnet: Any,
    *,
    oil_price: float = 126.0,
    water_prod_cost: float = 19.0,
    water_inj_cost: float = 6.0,
    discount_factor: float = 0.10,
    adapter: Optional[FastOilWaterAdapter] = None,
) -> Dict[str, Any]:
    """Compute Multi-RHS adjoint channeling diagnostics ``d(NPV, FOPT, FWPT)/d(ln T_e)``.

    Negative ``dNPV/d(ln T_e)`` identifies thief/channeling paths where plugging or
    profile-control conformance treatment (reducing edge transmissibility ``T_e``)
    strictly improves Net Present Value.
    """
    adp = FastOilWaterAdapter(model) if adapter is None else adapter
    nc = adp.nc
    n_steps = int(schedule.step.val.size)
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()

    def _rhs_builder(
        step: int, state: State, dt: float, wells: Sequence[Well]
    ) -> np.ndarray:
        nw = len(state.well_sol)
        n_tot = 2 * nc + 3 * nw
        rhs = np.zeros((n_tot, 3), dtype=np.float64)

        # Col 0: NPV [$]
        rhs[:, 0] = npv_ow(
            states,
            schedule,
            oil_price=oil_price,
            water_prod_cost=water_prod_cost,
            water_inj_cost=water_inj_cost,
            discount_factor=discount_factor,
            unit="m3",
            compute_partials=True,
            t_step=step,
            nc=nc,
        )

        # Col 1: Cumulative Oil Production FOPT [m3] = sum_t dt * sum_{prod} (-qOs)
        # Col 2: Cumulative Water Production FWPT [m3] = sum_t dt * sum_{prod} (-qWs)
        off_qw = 2 * nc
        off_qo = 2 * nc + nw
        for k, ws in enumerate(state.well_sol):
            if not ws.status or ws.sign >= 0:
                continue
            rhs[off_qo + k, 1] = -float(dt)
            if ws.qWs < 0.0:
                rhs[off_qw + k, 2] = -float(dt)
        return rhs

    adj = fast_adjoint_multi_rhs(
        state0,
        states,
        model,
        schedule,
        _rhs_builder,
        adapter=adp,
        compute_edge_trans_grad=True,
        edge_face_ix=gpsnet.graph.face_ix,
    )

    d_edge = adj["dJ_dlnT_edge"]
    dnpv_dlnt = d_edge[:, 0].copy()
    dfopt_dlnt = d_edge[:, 1].copy()
    dfwpt_dlnt = d_edge[:, 2].copy()

    # Marginal NPV per m3 of water injected at each well & timestep [$/m3]
    per_step_rate_npv = adj["per_step_rate"][:, :, 0]
    marginal_inj_npv_usd_m3 = per_step_rate_npv / dts[:, None]

    flux_info = compute_edge_phase_fluxes(
        states, model, gpsnet, schedule=schedule, adapter=adp
    )

    first_W = schedule.control[int(schedule.step.control[0])].W or []
    well_names = [str(w.name) for w in first_W]
    en = gpsnet.graph.end_nodes
    n_edges = int(en.shape[0])

    # Extract effective edge pore volume & transmissibility from calibrated model
    edge_pv = np.array(
        [float(np.sum(model.operators.pv[c_arr])) for c_arr in gpsnet.graph.cell_ix],
        dtype=np.float64,
    )
    edge_T = np.array(
        [float(np.mean(model.operators.T[f_arr])) for f_arr in gpsnet.graph.face_ix],
        dtype=np.float64,
    )

    scale_ref = max(float(np.max(np.abs(dnpv_dlnt))), 1.0)
    rows: List[Dict[str, Any]] = []
    for e in range(n_edges):
        u_idx, v_idx = int(en[e, 0]), int(en[e, 1])
        label = f"Edge_{e:02d} ({well_names[u_idx]}->{well_names[v_idx]})"
        dn = float(dnpv_dlnt[e])
        if dn < -0.02 * scale_ref:
            role = "Thief / Profile-Control Target"
        elif dn > 0.02 * scale_ref:
            role = "Beneficial Oil-Sweep Channel"
        else:
            role = "Neutral / Minor Sensitivity"
        rows.append(
            {
                "edge_id": e,
                "label": label,
                "injector": well_names[u_idx],
                "producer": well_names[v_idx],
                "edge_pv_interior_m3": float(edge_pv[e]),
                "edge_T_mean": float(edge_T[e]),
                "cum_water_m3": float(flux_info["cum_water_m3"][e]),
                "cum_oil_m3": float(flux_info["cum_oil_m3"][e]),
                "bt_day_5pct": float(flux_info["bt_day_5pct"][e]),
                "bt_day_50pct": float(flux_info["bt_day_50pct"][e]),
                "final_wct": float(flux_info["final_wct"][e]),
                "dNPV_dlnT": dn,
                "dFOPT_dlnT": float(dfopt_dlnt[e]),
                "dFWPT_dlnT": float(dfwpt_dlnt[e]),
                "role": role,
            }
        )

    rows_ranked = sorted(rows, key=lambda r: r["dNPV_dlnT"])
    return {
        "dNPV_dlnT": dnpv_dlnt,
        "dFOPT_dlnT": dfopt_dlnt,
        "dFWPT_dlnT": dfwpt_dlnt,
        "marginal_inj_npv_usd_m3": marginal_inj_npv_usd_m3,
        "flux_info": flux_info,
        "table_unsorted": rows,
        "table_ranked": rows_ranked,
    }


__all__ = [
    "compute_edge_phase_fluxes",
    "diagnose_interwell_channels",
]
