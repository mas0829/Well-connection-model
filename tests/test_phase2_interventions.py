"""Tests for Phase 2 item (3): time-varying WI(t)/T(t) interventions & well conversion."""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
import pytest

from pymrst.ad import (
    ADIFluid,
    Schedule,
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
    simulate_schedule_ad,
)
from pymrst.ad.adjoint import _copy_schedule, _copy_well
from pymrst.core import (
    cart_grid,
    compute_geometry,
    init_state,
    make_rock,
    vertical_well,
)
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    DeadEndFreeGPSNet,
    FastOilWaterAdapter,
    InterventionEconomics,
    TimeVaryingInterventionSpec,
    WaterfloodEdgeSpec,
    WellConversionEvent,
    apply_well_conversions,
    build_dead_end_free_gpsnet,
    dead_end_free_simulation_setup,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
    intervention_production_metrics,
    make_intervention_adjoint_ks_eval,
    make_wct_conversion_logic,
    optimize_interventions_and_controls,
    screen_and_optimize_conversions,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def _make_fluid(*, with_pcow: bool = False) -> ADIFluid:
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[0.8 * centi * poise, 2.2 * centi * poise],
        rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
        n=[2.0, 2.0],
        s_min=[0.1, 0.15],
        c=[4e-5 / barsa, 2e-5 / barsa],
        p_ref=120.0 * barsa,
        c_r=1e-5 / barsa,
    )
    if with_pcow:
        fluid.pcOW = lambda sW: 0.3 * barsa * ((1.0 - sW) ** 2)
    return fluid


def _make_2x2_gpsnet(
    *,
    dead_end_free: bool = False,
    n_steps: int = 12,
    dt_days: float = 25.0,
) -> Tuple[Any, Any, Schedule]:
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([8, 8, 1], [400.0, 400.0, 15.0]))
        rock = make_rock(G, 250.0 * milli * darcy, 0.22)
        fluid = _make_fluid(with_pcow=False)
        model_true = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-9
        )

        W: List[Any] = []
        W = vertical_well(
            W, G, rock, 0, 0, [0], radius=0.1, well_type="rate", val=45.0 / day,
            comp_i=[1.0, 0.0], name="INJ1", sign=1,
        )
        W = vertical_well(
            W, G, rock, 7, 0, [0], radius=0.1, well_type="rate", val=35.0 / day,
            comp_i=[1.0, 0.0], name="INJ2", sign=1,
        )
        W = vertical_well(
            W, G, rock, 0, 7, [0], radius=0.1, well_type="bhp", val=90.0 * barsa,
            comp_i=[0.0, 1.0], name="PROD1", sign=-1,
        )
        W = vertical_well(
            W, G, rock, 7, 7, [0], radius=0.1, well_type="bhp", val=90.0 * barsa,
            comp_i=[0.0, 1.0], name="PROD2", sign=-1,
        )

        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        sched = simple_schedule(dts, W=W)

        if dead_end_free:
            edges = [[0, 2], [0, 3], [1, 2], [1, 3]]
            gpsnet = build_dead_end_free_gpsnet(
                model_true,
                W,
                edges=edges,
                n_interior=5,
                channel_T_ratios=[4.0, 0.6, 0.8, 1.2],
                p0=120.0 * barsa,
                s0=[0.1, 0.9],
                fluid=fluid,
            )
            setup = dead_end_free_simulation_setup(gpsnet, sched)
        else:
            net = Network(W, G, injectors=[0, 1], producers=[2, 3])
            gpsnet = GPSNet(
                model_true, net, W, nc=6, p0=120.0 * barsa, s0=[0.1, 0.9], fluid=fluid
            )
            setup = gpsnet_simulation_setup(gpsnet, sched)
            # Make edge 0 (INJ1 -> PROD1) a stronger thief path so interventions matter
            f_ix0 = gpsnet.graph.face_ix[0]
            gpsnet.model.operators.T[f_ix0] *= 4.0

        return gpsnet, setup, sched


def _global_mass_balance_err(model: Any, state0: Any, states: Sequence[Any], schedule: Schedule) -> Tuple[float, float]:
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    pv = np.asarray(model.operators.pv, dtype=np.float64).ravel()
    pm0, _ = FastOilWaterAdapter(model).fluid_eval["pvMultR"](state0.pressure) if FastOilWaterAdapter(model).fluid_eval["has_pvmult"] else (np.ones_like(pv), None)
    pm1, _ = FastOilWaterAdapter(model).fluid_eval["pvMultR"](states[-1].pressure) if FastOilWaterAdapter(model).fluid_eval["has_pvmult"] else (np.ones_like(pv), None)

    fe = FastOilWaterAdapter(model).fluid_eval
    bW0, _ = fe["bW"](state0.pressure)
    bO0, _ = fe["bO"](state0.pressure)
    bW1, _ = fe["bW"](states[-1].pressure)
    bO1, _ = fe["bO"](states[-1].pressure)

    mw0 = float(np.sum(pv * pm0 * bW0 * state0.s[:, 0]))
    mo0 = float(np.sum(pv * pm0 * bO0 * (1.0 - state0.s[:, 0])))
    mw1 = float(np.sum(pv * pm1 * bW1 * states[-1].s[:, 0]))
    mo1 = float(np.sum(pv * pm1 * bO1 * (1.0 - states[-1].s[:, 0])))

    inj_w = 0.0
    inj_o = 0.0
    for dt_s, st in zip(dts, states):
        for ws in st.well_sol:
            if ws.status:
                inj_w += dt_s * float(ws.qWs)
                inj_o += dt_s * float(ws.qOs)

    err_w = abs((mw1 - mw0) - inj_w) / max(abs(mw0), abs(inj_w), 1.0)
    err_o = abs((mo1 - mo0) - inj_o) / max(abs(mo0), abs(inj_o), 1.0)
    return float(err_w), float(err_o)


def test_forward_parity_time_varying_T_WI_and_conversion() -> None:
    """FastOilWaterAdapter matches core TwoPhaseOilWaterModel under T(t), WI(t), and conversion."""
    gpsnet, setup, _ = _make_2x2_gpsnet(dead_end_free=True, n_steps=10, dt_days=20.0)
    spec = TimeVaryingInterventionSpec(
        setup.schedule,
        conversion_events=[WellConversionEvent(well_idx=2, convert_step=5, rate_m3s=30.0 / day)],
        n_rate_periods=2,
        rate_bounds=(0.0, 90.0 / day),
        total_inj_max=150.0 / day,
        trans_edge_indices=[0, 1],
        edge_face_ix=gpsnet.graph.face_ix,
        trans_stage_steps=[list(range(5, 10))],
        trans_bounds=(0.1, 1.0),
        wi_well_indices=[2, 3],
        wi_stage_steps=[list(range(5, 10))],
        wi_bounds=(1.0, 2.2),
        nf=gpsnet.model.operators.nf,
    )
    x = spec.pack(
        m_T=np.array([[0.25, 0.80]], dtype=np.float64),
        m_WI=np.array([[1.40, 1.85]], dtype=np.float64),
    )
    sched, step_mult = spec.build_schedule_and_trans_mult(x, nf=gpsnet.model.operators.nf)
    assert step_mult is not None

    _, states_fast, rep_fast = fast_simulate_schedule_ad(
        setup.state0, setup.model, sched, step_trans_mult=step_mult
    )
    assert not rep_fast["Failure"]
    assert len(states_fast) == 10
    assert states_fast[4].well_sol[2].sign == -1
    assert states_fast[5].well_sol[2].sign == 1

    err_w, err_o = _global_mass_balance_err(gpsnet.model, setup.state0, states_fast, sched)
    assert err_w < 1e-9
    assert err_o < 1e-9

    # Step-by-step parity against core TwoPhaseOilWaterModel
    T_orig = gpsnet.model.operators.T.copy()
    try:
        state_ref = setup.state0.copy()
        for s in range(10):
            gpsnet.model.operators.T = T_orig * step_mult[s]
            single_sched = Schedule(
                control=[sched.control[int(sched.step.control[s])]],
                step=sched.step.__class__(
                    val=np.array([sched.step.val[s]], dtype=np.float64),
                    control=np.array([0], dtype=np.intp),
                ),
            )
            _, st_ref_list, rep_ref = simulate_schedule_ad(state_ref, gpsnet.model, single_sched)
            assert not rep_ref["Failure"]
            state_ref = st_ref_list[0]
            for j in range(4):
                assert np.isclose(states_fast[s].well_sol[j].qWs, state_ref.well_sol[j].qWs, rtol=1e-6, atol=1e-10)
                assert np.isclose(states_fast[s].well_sol[j].qOs, state_ref.well_sol[j].qOs, rtol=1e-6, atol=1e-10)
                assert np.isclose(states_fast[s].well_sol[j].pressure, state_ref.well_sol[j].pressure, rtol=1e-6, atol=1e-3)
    finally:
        gpsnet.model.operators.T = T_orig


def test_joint_discrete_adjoint_fd_parity_T_WI_rates_and_capex() -> None:
    """Exact Multi-RHS discrete adjoint gradients match central FD for rates, T(t), WI(t), conversion & CAPEX."""
    gpsnet, setup, _ = _make_2x2_gpsnet(dead_end_free=True, n_steps=10, dt_days=20.0)
    spec = TimeVaryingInterventionSpec(
        setup.schedule,
        conversion_events=[WellConversionEvent(well_idx=2, convert_step=4, rate_m3s=28.0 / day)],
        n_rate_periods=2,
        rate_bounds=(0.0, 90.0 / day),
        total_inj_max=180.0 / day,
        trans_edge_indices=[0, 2],
        edge_face_ix=gpsnet.graph.face_ix,
        trans_stage_steps=[list(range(0, 4)), list(range(4, 10))],
        trans_bounds=(0.05, 1.0),
        trans_stage_cost_active=[False, True],
        wi_well_indices=[2, 3],
        wi_stage_steps=[list(range(0, 4)), list(range(4, 10))],
        wi_bounds=(1.0, 2.5),
        wi_stage_cost_active=[False, True],
        nf=gpsnet.model.operators.nf,
    )
    econ = InterventionEconomics(
        gel_cost_per_edge=1.8e5,
        acid_cost_per_well=1.2e5,
        conversion_cost_per_well=3.0e5,
    )
    eval_fn = make_intervention_adjoint_ks_eval(
        setup.model,
        setup.state0,
        spec,
        economics=econ,
        wcut_max=0.60,
        early_window_days=180.0,
        ks_rho=40.0,
        n_wct_blocks=2,
    )

    rng = np.random.RandomState(42)
    x0 = np.clip(spec.default_x() + 0.15 * (rng.rand(spec.dim) - 0.5), 0.15, 0.85)
    ev0 = eval_fn(x0)
    assert not ev0["failed"]

    g_obj = np.asarray(ev0["grad_obj"], dtype=np.float64)
    J_ks = np.asarray(ev0["J_ks"], dtype=np.float64)
    assert g_obj.size == spec.dim
    assert J_ks.shape == (2, spec.dim)

    eps = 1e-6
    max_rel_obj = 0.0
    max_rel_ks = 0.0
    for idx in range(spec.dim):
        xp = x0.copy()
        xm = x0.copy()
        xp[idx] += eps
        xm[idx] -= eps
        evp = eval_fn(xp)
        evm = eval_fn(xm)
        fd_obj = (float(evp["obj"]) - float(evm["obj"])) / (2.0 * eps)
        fd_ks = (np.asarray(evp["g_ks"]) - np.asarray(evm["g_ks"])) / (2.0 * eps)

        rel_obj = abs(g_obj[idx] - fd_obj) / max(abs(fd_obj), 1e2)
        max_rel_obj = max(max_rel_obj, rel_obj)
        assert rel_obj < 1e-4, f"Adjoint obj mismatch at idx={idx}: adj={g_obj[idx]}, fd={fd_obj}, rel={rel_obj}"

        for b_i in range(2):
            rel_ks = abs(J_ks[b_i, idx] - fd_ks[b_i]) / max(abs(fd_ks[b_i]), 1e-4)
            max_rel_ks = max(max_rel_ks, rel_ks)
            assert rel_ks < 1e-4, f"Adjoint KS[{b_i}] mismatch at idx={idx}: adj={J_ks[b_i, idx]}, fd={fd_ks[b_i]}"

    assert max_rel_obj < 1e-4
    assert max_rel_ks < 1e-4


def test_smooth_general_bounds_capex_fd_parity() -> None:
    """When m_T > 1 or m_WI < 1 is allowed, smooth CAPEX + adjoint gradient matches FD."""
    gpsnet, setup, _ = _make_2x2_gpsnet(dead_end_free=True, n_steps=8, dt_days=20.0)
    spec = TimeVaryingInterventionSpec(
        setup.schedule,
        optimize_rates=False,
        trans_edge_indices=[0],
        edge_face_ix=gpsnet.graph.face_ix,
        trans_stage_steps=[list(range(3, 8))],
        trans_bounds=(0.2, 1.5),
        wi_well_indices=[3],
        wi_stage_steps=[list(range(3, 8))],
        wi_bounds=(0.5, 2.0),
        nf=gpsnet.model.operators.nf,
    )
    econ = InterventionEconomics(gel_cost_per_edge=2.0e5, acid_cost_per_well=1.5e5)
    eval_fn = make_intervention_adjoint_ks_eval(
        setup.model, setup.state0, spec, economics=econ, wcut_max=0.70, n_wct_blocks=1
    )
    x0 = np.array([0.35, 0.72], dtype=np.float64)
    ev0 = eval_fn(x0)
    eps = 1e-6
    for i in range(2):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += eps
        xm[i] -= eps
        fd = (float(eval_fn(xp)["obj"]) - float(eval_fn(xm)["obj"])) / (2.0 * eps)
        rel = abs(float(ev0["grad_obj"][i]) - fd) / max(abs(fd), 1e2)
        assert rel < 1e-4


def test_reactive_wct_conversion_logic_guards() -> None:
    """make_wct_conversion_logic flips high-WCT producer safely and preserves min_active_producers."""
    gpsnet, setup, _ = _make_2x2_gpsnet(dead_end_free=True, n_steps=20, dt_days=60.0)
    # Use high initial mobile water saturation so water cut crosses threshold promptly
    setup.state0.s[:, 0] = 0.48
    setup.state0.s[:, 1] = 0.52
    logic = make_wct_conversion_logic(
        wct_threshold=0.25,
        convert_rate_m3s=40.0 / day,
        min_conversion_day=30.0,
        max_conversions=1,
        min_active_producers=1,
        total_inj_max=110.0 / day,
    )
    _, states, rep = fast_simulate_schedule_ad(
        setup.state0, gpsnet.model, setup.schedule, control_logic=logic
    )
    assert not rep["Failure"]
    assert len(logic.conversion_events) == 1
    ev = logic.conversion_events[0]
    w_idx = int(ev["well_index"])
    cs = int(ev["convert_step"])
    assert states[cs - 1].well_sol[w_idx].sign == -1
    assert states[cs].well_sol[w_idx].sign == 1
    assert np.allclose(rep["EffectiveSchedule"].control[rep["EffectiveSchedule"].step.control[cs]].W[w_idx].compi, [1.0, 0.0])

    # Respect total_inj_max headroom (45 + 35 = 80 m3/d existing -> <= 30 m3/d added)
    assert ev["rate_m3s"] <= 30.0 / day + 1e-12

    # Ensure min_active_producers prevents converting the last producer
    logic_guard = make_wct_conversion_logic(
        wct_threshold=0.10,
        convert_rate_m3s=20.0 / day,
        min_conversion_day=30.0,
        max_conversions=5,
        min_active_producers=2,
    )
    _, _, rep_guard = fast_simulate_schedule_ad(
        setup.state0, gpsnet.model, setup.schedule, control_logic=logic_guard
    )
    assert not rep_guard["Failure"]
    assert len(logic_guard.conversion_events) == 0


def test_apply_well_conversions_and_metrics_consistency() -> None:
    """apply_well_conversions leaves original schedule untouched and splits steps cleanly."""
    gpsnet, setup, _ = _make_2x2_gpsnet(dead_end_free=True, n_steps=8, dt_days=20.0)
    sched_conv = apply_well_conversions(
        setup.schedule,
        [WellConversionEvent(well_idx=2, convert_step=3, rate_m3s=25.0 / day)],
    )
    assert setup.schedule.control[int(setup.schedule.step.control[3])].W[2].sign == -1
    assert sched_conv.control[int(sched_conv.step.control[2])].W[2].sign == -1
    assert sched_conv.control[int(sched_conv.step.control[3])].W[2].sign == 1

    _, states, rep = fast_simulate_schedule_ad(setup.state0, gpsnet.model, sched_conv)
    assert not rep["Failure"]
    m = intervention_production_metrics(
        states,
        sched_conv,
        capex_breakdown={"total_capex": 4.0e5, "conversion_capex": 4.0e5},
    )
    assert len(m["conversion_events"]) == 1
    assert m["conversion_events"][0]["well"] == "PROD1"
    assert m["conversion_events"][0]["convert_step"] == 3
    assert np.isclose(m["net_npv_disc"], m["gross_npv_disc"] - 4.0e5)
    assert np.all(m["FWIR"][3:] > m["FWIR"][2] + 10.0)


def test_dead_end_free_joint_optimization_improves_net_npv() -> None:
    """Joint optimization of rate + T(t) + WI(t) improves Net NPV & obeys early WCT limit."""
    gpsnet, setup, _ = _make_2x2_gpsnet(dead_end_free=True, n_steps=16, dt_days=30.0)
    spec = TimeVaryingInterventionSpec(
        setup.schedule,
        n_rate_periods=4,
        rate_bounds=(0.0, 90.0 / day),
        total_inj_max=90.0 / day,
        trans_edge_indices=[0, 1, 2, 3],
        edge_face_ix=gpsnet.graph.face_ix,
        trans_stage_steps=[list(range(4, 16))],
        trans_bounds=(0.05, 1.0),
        wi_well_indices=[2, 3],
        wi_stage_steps=[list(range(4, 16))],
        wi_bounds=(1.0, 2.2),
        nf=gpsnet.model.operators.nf,
    )
    econ = InterventionEconomics(
        gel_cost_per_edge=1.0e4,
        acid_cost_per_well=1.0e4,
        conversion_cost_per_well=2.0e4,
    )
    eval_fn = make_intervention_adjoint_ks_eval(
        setup.model,
        setup.state0,
        spec,
        economics=econ,
        wcut_max=0.65,
        early_window_days=300.0,
        ks_rho=50.0,
        n_wct_blocks=2,
    )
    ev0 = eval_fn(spec.default_x())

    res = optimize_interventions_and_controls(
        setup.model,
        setup.state0,
        spec,
        economics=econ,
        wcut_max=0.65,
        early_window_days=300.0,
        ks_rho=50.0,
        n_wct_blocks=2,
        max_iter=20,
        obj_scale=1e6,
    )
    assert res["feasible"]
    assert res["max_fwct_early"] <= 0.651
    assert res["net_npv_disc"] > ev0["obj"]


def test_screen_and_optimize_conversions_synthetic_2d_transfer() -> None:
    """Screen conversions + joint T(t)/WI(t) on DeadEndFree GPSNet and transfer cleanly to 2D fine grid."""
    with gravity_context("reset", "off"):
        nx, ny = 12, 6
        G_2d = compute_geometry(cart_grid([nx, ny, 1], [360.0, 180.0, 12.0]))
        perm_arr = np.full(G_2d.cells.num, 40.0 * milli * darcy, dtype=np.float64)
        # High-permeability thief streak along y=0..1 connecting INJ1 (0,0) to PROD1 (11,0)
        for iy in (0, 1):
            for ix in range(nx):
                perm_arr[ix + iy * nx] = 1200.0 * milli * darcy
        rock_2d = make_rock(G_2d, perm_arr, 0.22)
        fluid = _make_fluid(with_pcow=False)
        model_2d = TwoPhaseOilWaterModel(
            G_2d, rock_2d, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-7
        )

        W_2d: List[Any] = []
        W_2d = vertical_well(
            W_2d, G_2d, rock_2d, 0, 0, [0], radius=0.1, well_type="rate", val=50.0 / day,
            comp_i=[1.0, 0.0], name="INJ1", sign=1,
        )
        W_2d = vertical_well(
            W_2d, G_2d, rock_2d, 0, 5, [0], radius=0.1, well_type="rate", val=50.0 / day,
            comp_i=[1.0, 0.0], name="INJ2", sign=1,
        )
        W_2d = vertical_well(
            W_2d, G_2d, rock_2d, 11, 0, [0], radius=0.1, well_type="bhp", val=100.0 * barsa,
            comp_i=[0.0, 1.0], name="PROD1", sign=-1,
        )
        W_2d = vertical_well(
            W_2d, G_2d, rock_2d, 11, 5, [0], radius=0.1, well_type="bhp", val=100.0 * barsa,
            comp_i=[0.0, 1.0], name="PROD2", sign=-1,
        )
        n_steps = 16
        dts = np.full(n_steps, 25.0 * day, dtype=np.float64)
        sched_2d = simple_schedule(dts, W=W_2d)
        state0_2d = init_state(G_2d, W_2d, 120.0 * barsa, [0.1, 0.9])

        # Matched dead-end-free GPSNet reflecting thief streak (I1->P1 high T)
        edges = [[0, 2], [0, 3], [1, 2], [1, 3]]
        gpsnet = build_dead_end_free_gpsnet(
            model_2d,
            W_2d,
            edges=edges,
            n_interior=5,
            channel_T_ratios=[6.0, 0.5, 0.6, 1.0],
            p0=120.0 * barsa,
            s0=[0.1, 0.9],
            fluid=fluid,
        )
        setup_net = dead_end_free_simulation_setup(gpsnet, sched_2d)

        # Corridor face group on 2D grid matching thief edge 0 (y in {0, 1})
        c1 = model_2d.operators.N[:, 0]
        c2 = model_2d.operators.N[:, 1]
        y1 = np.floor((c1 % (nx * ny)) / nx).astype(np.intp)
        y2 = np.floor((c2 % (nx * ny)) / nx).astype(np.intp)
        thief_faces_2d = np.flatnonzero((y1 <= 1) & (y2 <= 1))

        econ = InterventionEconomics(
            gel_cost_per_edge=1.0e4,
            acid_cost_per_well=1.0e4,
            conversion_cost_per_well=2.0e4,
        )
        screen = screen_and_optimize_conversions(
            gpsnet.model,
            setup_net.state0,
            setup_net.schedule,
            [
                (),
                (WellConversionEvent(well_idx=2, convert_step=6, rate_m3s=30.0 / day),),
            ],
            spec_kwargs={
                "n_rate_periods": 4,
                "rate_bounds": (0.0, 90.0 / day),
                "total_inj_max": 100.0 / day,
                "trans_edge_indices": [0],
                "edge_face_ix": gpsnet.graph.face_ix,
                "trans_stage_steps": [list(range(4, n_steps))],
                "trans_bounds": (0.05, 1.0),
                "wi_well_indices": [3],
                "wi_stage_steps": [list(range(4, n_steps))],
                "wi_bounds": (1.0, 2.2),
                "nf": gpsnet.model.operators.nf,
            },
            economics=econ,
            wcut_max=0.95,
            n_wct_blocks=1,
            max_iter=18,
            obj_scale=1e6,
        )
        best = screen["best"]
        best_spec = best["spec"]
        x_opt = best["result"]["x_opt"]
        assert best["result"]["feasible"]

        # Baseline 2D fine-grid simulation
        _, st_2d_base, rep_2d_base = fast_simulate_schedule_ad(state0_2d, model_2d, sched_2d)
        assert not rep_2d_base["Failure"]
        m_base = intervention_production_metrics(st_2d_base, sched_2d, economics=econ)

        # Transfer optimized rates + T(t) + WI(t) + conversion onto 2D fine grid
        sched_2d_opt, mult_2d = best_spec.apply_to_fine_schedule(
            x_opt,
            sched_2d,
            nf_fine=model_2d.operators.nf,
            corridor_face_groups=[thief_faces_2d],
        )
        _, st_2d_opt, rep_2d_opt = fast_simulate_schedule_ad(
            state0_2d, model_2d, sched_2d_opt, step_trans_mult=mult_2d
        )
        assert not rep_2d_opt["Failure"]
        m_opt = intervention_production_metrics(
            st_2d_opt,
            sched_2d_opt,
            economics=econ,
            capex_breakdown=best["result"]["capex_breakdown"],
        )
        assert m_opt["net_npv_disc"] > m_base["net_npv_disc"]

        err_w, err_o = _global_mass_balance_err(model_2d, state0_2d, st_2d_opt, sched_2d_opt)
        assert err_w < 1e-10
        assert err_o < 1e-10
