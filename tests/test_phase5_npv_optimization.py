"""Verification tests for Phase 5 (pymrst.opt): fast dense engine, NPV, GRG, ALM, KS-SLSQP, and diagnostics."""

from __future__ import annotations

import time
import numpy as np
import pytest

from pymrst.ad import (
    TwoPhaseOilWaterModel,
    compute_gradient_adjoint_ad,
    init_simple_adi_fluid,
    simple_schedule,
    simulate_schedule_ad,
)
from pymrst.ad.adjoint import _copy_schedule
from pymrst.ad.fluid import ADIFluid
from pymrst.ad.adi import ad_interp1d
from pymrst.ad.solver import Control, Schedule, StepSpec
from pymrst.core import (
    cart_grid,
    compute_geometry,
    init_state,
    make_rock,
    vertical_well,
)
from pymrst.core.state import State, WellSol
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    FastOilWaterAdapter,
    InjectorRateControlSpec,
    compute_edge_phase_fluxes,
    diagnose_interwell_channels,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
    ks_aggregate,
    ks_weights,
    make_reactive_wcut_control_logic,
    npv_ow,
    simulate_schedule_with_control_logic,
    solve_alm_projected_lbfgs,
    solve_ks_slsqp,
    step_production_metrics,
    temporal_smoothness_penalty,
    unit_box_bfgs,
    watercut_constraint_step,
)
from pymrst.units import barsa, darcy, day, milli


def _make_mini_2d_waterflood(with_pcow: bool = False):
    G = compute_geometry(cart_grid([6, 4, 1], [60.0, 40.0, 10.0]))
    rock = make_rock(G, 150.0 * milli * darcy, 0.22)
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0e-3, 2.5e-3],
        rho=[1000.0, 820.0],
        n=[2.0, 2.0],
        c=[4e-9, 1e-8],
        p_ref=200.0 * barsa,
        c_r=2e-9,
        s_min=[0.1, 0.1],
    )
    if with_pcow:
        sw_tab = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
        pc_tab = np.array([2.0, 2.0, 0.5, 0.0, 0.0]) * barsa
        fluid.pcOW = lambda sw, sx=sw_tab, py=pc_tab: ad_interp1d(sx, py, sw)

    model = TwoPhaseOilWaterModel(G, rock, fluid, tol_cnv=1e-7, tol_mb=1e-9, tol_well=1e-8)
    W = vertical_well(
        [], G, rock, 0, 0, well_type="rate", val=15.0 / day, name="INJ1",
        comp_i=[1.0, 0.0], sign=1, lims={"rate": 15.0 / day, "bhp": 250.0 * barsa},
    )
    W = vertical_well(
        W, G, rock, 5, 3, well_type="bhp", val=180.0 * barsa, name="PROD1",
        comp_i=[0.0, 1.0], sign=-1, lims={"bhp": 180.0 * barsa},
    )
    state0 = init_state(G, W, 200.0 * barsa, [0.15, 0.85])
    dts = np.array([15.0, 20.0, 25.0, 30.0, 30.0, 30.0]) * day
    schedule = simple_schedule(dts, W=W)
    return state0, model, schedule


def _make_mini_gpsnet(n_steps: int = 12, dt_days: float = 20.0, bhp_lim_bar: float = 420.0):
    G = compute_geometry(cart_grid([6, 6, 1], [300.0, 300.0, 15.0]))
    rock = make_rock(G, 180.0 * milli * darcy, 0.25)
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[0.8e-3, 3.0e-3],
        rho=[1000.0, 820.0],
        n=[2.0, 2.0],
        c=[4e-9, 1e-8],
        p_ref=350.0 * barsa,
        c_r=2e-9,
        s_min=[0.1, 0.1],
    )
    model_true = TwoPhaseOilWaterModel(G, rock, fluid, tol_cnv=1e-6)
    W = vertical_well(
        [], G, rock, 0, 0, well_type="rate", val=60.0 / day, name="INJ1",
        comp_i=[1.0, 0.0], sign=1, lims={"rate": 60.0 / day, "bhp": bhp_lim_bar * barsa},
    )
    W = vertical_well(
        W, G, rock, 0, 5, well_type="rate", val=60.0 / day, name="INJ2",
        comp_i=[1.0, 0.0], sign=1, lims={"rate": 60.0 / day, "bhp": bhp_lim_bar * barsa},
    )
    W = vertical_well(
        W, G, rock, 5, 0, well_type="bhp", val=340.0 * barsa, name="PROD1",
        comp_i=[0.0, 1.0], sign=-1, lims={"bhp": 340.0 * barsa},
    )
    W = vertical_well(
        W, G, rock, 5, 5, well_type="bhp", val=340.0 * barsa, name="PROD2",
        comp_i=[0.0, 1.0], sign=-1, lims={"bhp": 340.0 * barsa},
    )
    # Fully connected 2x2 bipartite graph = 4 edges (edge 0 is high-T thief zone!)
    edges = np.array([[0, 2], [0, 3], [1, 2], [1, 3]], dtype=np.intp)
    net = Network(W, G, edges=edges)
    gpsnet = GPSNet(
        model_true, net, W, nc=8, p0=350.0 * barsa, s0=[0.1, 0.9], grav_vec=np.zeros(3)
    )
    # Give asymmetric edge transmissibilities & pore volumes so spatial reallocation matters strongly
    _, face_ix = gpsnet.get_mapping("faces")
    _, cell_ix = gpsnet.get_mapping("cells")
    edge_t_mult = [12.0, 2.5, 1.2, 6.0]
    edge_pv_mult = [0.35, 1.8, 1.6, 0.55]
    for e in range(4):
        gpsnet.model.operators.T[gpsnet.graph.face_ix[e]] *= edge_t_mult[e]
        gpsnet.model.operators.pv[gpsnet.graph.cell_ix[e]] *= edge_pv_mult[e]

    dts = np.full(n_steps, dt_days * day, dtype=np.float64)
    sched = simple_schedule(dts, W=W)
    setup = gpsnet_simulation_setup(gpsnet, sched)
    return gpsnet, setup


def test_fast_oilwater_exact_residual_jacobian_and_forward_parity():
    state0, model, sched = _make_mini_2d_waterflood(with_pcow=True)
    adp = FastOilWaterAdapter(model)

    # Check step 0 Jacobian & residual parity
    dt = float(sched.step.val[0])
    forces = sched.control[0].to_forces()
    prob, _ = model.get_equations(state0, state0, dt, forces, iteration=0)
    r_ref, J_ref_sp = prob.assemble()
    r_fast, J_fast, _, _ = adp.assemble_dense(state0, state0, dt, forces, iteration=0)

    np.testing.assert_allclose(r_fast, r_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(J_fast, J_ref_sp.toarray(), rtol=1e-11, atol=1e-12)

    # Check forward trajectory parity
    _, states_ref, rep_ref = simulate_schedule_ad(state0, model, sched)
    _, states_fast, rep_fast = fast_simulate_schedule_ad(state0, model, sched, adapter=adp)
    assert not rep_ref["Failure"]
    assert not rep_fast["Failure"]
    for sr, sf in zip(states_ref, states_fast):
        np.testing.assert_allclose(sf.pressure, sr.pressure, rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(sf.s, sr.s, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sf.flux, sr.flux, rtol=1e-11, atol=1e-14)
        for wr, wf in zip(sr.well_sol, sf.well_sol):
            np.testing.assert_allclose(wf.qWs, wr.qWs, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(wf.qOs, wr.qOs, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(wf.pressure, wr.pressure, rtol=1e-12, atol=1e-8)

    # Check reverse-mode A_prev.T @ lam parity
    rng = np.random.RandomState(42)
    lam = rng.randn(r_ref.size)
    prob_prev, _ = model.get_equations(
        states_ref[0], states_ref[1], float(sched.step.val[1]), forces,
        res_only=False, iteration=1, reverse_mode=True, freeze_controls=True,
    )
    _, A_prev_sp = prob_prev.assemble()
    rev_ref = A_prev_sp.T @ lam
    rev_fast = adp.apply_reverse_transpose(states_ref[0], float(sched.step.val[1]), lam)
    np.testing.assert_allclose(rev_fast, rev_ref, rtol=1e-12, atol=1e-14)


def test_fast_adapter_gpsnet_speedup_and_multi_rhs_adjoint_parity():
    gpsnet, setup = _make_mini_gpsnet(n_steps=20, dt_days=15.0)
    adp = FastOilWaterAdapter(setup.model)

    t0 = time.time()
    _, st_ref, _ = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    t_ref = time.time() - t0

    t1 = time.time()
    _, st_fast, _ = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp
    )
    t_fast = time.time() - t1
    assert t_fast * 5.0 < t_ref, f"Expected >=5x speedup, got {t_ref/max(t_fast,1e-9):.2f}x"

    # Compare Multi-RHS adjoint (NPV + FOPT) against compute_gradient_adjoint_ad and FD
    from pymrst.ad import init_state_ad

    def _mrst_npv_obj(step, model, state, compute_partials=True):
        s_ad = init_state_ad(model, state)
        dt = float(setup.schedule.step.val[step])
        cf = 0.0
        for j, ws in enumerate(state.well_sol):
            if not ws.status:
                continue
            cf = cf + dt * (126.0 * (-s_ad["qOs"][j]) - 19.0 * max(0.0, 0.0) - (
                6.0 * s_ad["qWs"][j] if ws.qWs >= 0.0 else -19.0 * s_ad["qWs"][j]
            ))
        return cf

    grad_mrst = compute_gradient_adjoint_ad(
        setup.state0, st_ref, setup.model, setup.schedule, _mrst_npv_obj
    )

    nc = setup.model.G.cells.num

    def _rhs_builder(step, state, dt, wells):
        nw = len(state.well_sol)
        rhs = np.zeros((2 * nc + 3 * nw, 2), dtype=np.float64)
        rhs[:, 0] = npv_ow(
            st_fast, setup.schedule,
            oil_price=126.0, water_prod_cost=19.0, water_inj_cost=6.0,
            discount_factor=0.0, compute_partials=True, t_step=step, nc=nc,
        )
        # Col 1: cumulative oil [m3]
        for k, ws in enumerate(state.well_sol):
            if ws.status and ws.sign < 0:
                rhs[2 * nc + nw + k, 1] = -float(dt)
        return rhs

    adj = fast_adjoint_multi_rhs(
        setup.state0, st_fast, setup.model, setup.schedule, _rhs_builder, adapter=adp
    )
    np.testing.assert_allclose(adj["ctrl_rate"][0, :2, 0], grad_mrst[0][:2], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(adj["ctrl_bhp"][0, 2:, 0], grad_mrst[0][2:], rtol=1e-8, atol=1e-8)

    # Verify Col 0 & Col 1 injector gradients against centered finite differences
    spec = InjectorRateControlSpec(
        setup.schedule, n_ctrl_periods=2, rate_bounds=(5.0 / day, 120.0 / day), total_inj_max=None
    )
    u0 = spec.u_from_schedule(setup.schedule)
    sched_u = spec.schedule_from_u(u0)
    _, st_u, _ = fast_simulate_schedule_ad(setup.state0, setup.model, sched_u, adapter=adp)

    def _rhs_u(step, state, dt, wells):
        nw = len(state.well_sol)
        rhs = np.zeros((2 * nc + 3 * nw, 2), dtype=np.float64)
        rhs[:, 0] = npv_ow(st_u, sched_u, discount_factor=0.10, compute_partials=True, t_step=step, nc=nc)
        for k, ws in enumerate(state.well_sol):
            if ws.status and ws.sign < 0:
                rhs[2 * nc + nw + k, 1] = -float(dt)
        return rhs

    adj_u = fast_adjoint_multi_rhs(setup.state0, st_u, setup.model, sched_u, _rhs_u, adapter=adp)
    grad_u = spec.grad_u_from_per_step_rate(adj_u["per_step_rate"])

    eps = 1e-5
    for idx in range(u0.size):
        du = np.zeros_like(u0)
        du[idx] = eps
        _, st_p, _ = fast_simulate_schedule_ad(setup.state0, setup.model, spec.schedule_from_u(u0 + du), adapter=adp)
        _, st_m, _ = fast_simulate_schedule_ad(setup.state0, setup.model, spec.schedule_from_u(u0 - du), adapter=adp)
        npv_fd = (npv_ow(st_p, sched_u, discount_factor=0.10) - npv_ow(st_m, sched_u, discount_factor=0.10)) / (2.0 * eps)
        fopt_fd = (
            step_production_metrics(st_p, sched_u)["cum_oil_m3"]
            - step_production_metrics(st_m, sched_u)["cum_oil_m3"]
        ) / (2.0 * eps)
        np.testing.assert_allclose(grad_u[idx, 0], npv_fd, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(grad_u[idx, 1], fopt_fd, rtol=1e-5, atol=1e-4)


def test_npv_sign_change_bug_fix_and_watercut_ks_derivatives():
    # Prove MRST NPVOW.m:96 bug is fixed: 1 crossflowing well + 1 normal well triggers penalty
    ws1 = [
        WellSol(flux=np.empty(0), pressure=400.0 * barsa, qWs=50.0 / day, qOs=0.0, status=True, name="I1", type="rate", sign=1),
        WellSol(flux=np.empty(0), pressure=395.0 * barsa, qWs=5.0 / day, qOs=-40.0 / day, status=True, name="P1", type="bhp", sign=-1),  # sign change!
        WellSol(flux=np.empty(0), pressure=395.0 * barsa, qWs=-30.0 / day, qOs=-50.0 / day, status=True, name="P2", type="bhp", sign=-1),  # normal!
    ]
    sched = simple_schedule([10.0 * day])
    st = State(
        pressure=np.array([400.0 * barsa]),
        s=np.array([[0.2, 0.8]]),
        flux=np.empty(0),
        well_sol=ws1,
    )

    v_no_pen = npv_ow([st], sched, discount_factor=0.0, sign_change_penalty=0.0)
    v_with_pen = npv_ow([st], sched, discount_factor=0.0, sign_change_penalty=2.0)
    assert v_with_pen < v_no_pen, "Sign-change penalty must trigger even when other wells do not crossflow!"

    # Verify NPV partials vs finite differences (unit="stb" and sign_change_penalty)
    g_x = npv_ow([st], sched, discount_factor=0.10, unit="stb", sign_change_penalty=1.5, compute_partials=True, t_step=0, nc=1)
    eps = 1e-8
    for wi in range(3):
        for comp_attr, base_off in (("qWs", 2), ("qOs", 5)):
            idx = base_off + wi
            st_p, st_m = st.copy(), st.copy()
            setattr(st_p.well_sol[wi], comp_attr, getattr(st_p.well_sol[wi], comp_attr) + eps)
            setattr(st_m.well_sol[wi], comp_attr, getattr(st_m.well_sol[wi], comp_attr) - eps)
            fd = (
                npv_ow([st_p], sched, discount_factor=0.10, unit="stb", sign_change_penalty=1.5)
                - npv_ow([st_m], sched, discount_factor=0.10, unit="stb", sign_change_penalty=1.5)
            ) / (2.0 * eps)
            np.testing.assert_allclose(g_x[idx], fd, rtol=1e-6, atol=1e-6)

    # Verify watercut_constraint_step ("field" & "producers") and ks_aggregate/ks_weights vs FD
    ws2 = [
        WellSol(flux=np.empty(0), pressure=410.0 * barsa, qWs=60.0 / day, qOs=0.0, status=True, name="I1", type="rate", sign=1),
        WellSol(flux=np.empty(0), pressure=395.0 * barsa, qWs=-35.0 / day, qOs=-15.0 / day, status=True, name="P1", type="bhp", sign=-1),
        WellSol(flux=np.empty(0), pressure=395.0 * barsa, qWs=-20.0 / day, qOs=-30.0 / day, status=True, name="P2", type="bhp", sign=-1),
    ]
    st2 = State(
        pressure=np.array([400.0 * barsa]),
        s=np.array([[0.3, 0.7]]),
        flux=np.empty(0),
        well_sol=ws2,
    )
    c_f, g_f = watercut_constraint_step(st2, wcut_max=0.50, mode="field", nc=1)
    c_p, g_p = watercut_constraint_step(st2, wcut_max=0.50, mode="producers", nc=1)
    assert c_f == pytest.approx(55.0 / 100.0 - 0.50, abs=1e-8)
    np.testing.assert_allclose(c_p, [0.70 - 0.50, 0.40 - 0.50], atol=1e-10)

    eps_q = 1e-9
    for wi in (1, 2):
        for attr, idx in (("qWs", 2 + wi), ("qOs", 5 + wi)):
            sp, sm = st2.copy(), st2.copy()
            setattr(sp.well_sol[wi], attr, getattr(sp.well_sol[wi], attr) + eps_q)
            setattr(sm.well_sol[wi], attr, getattr(sm.well_sol[wi], attr) - eps_q)
            cp_f, _ = watercut_constraint_step(sp, wcut_max=0.50, mode="field", nc=1)
            cm_f, _ = watercut_constraint_step(sm, wcut_max=0.50, mode="field", nc=1)
            np.testing.assert_allclose(g_f[idx], (cp_f - cm_f) / (2.0 * eps_q), rtol=1e-6, atol=1e-6)

            cp_p, _ = watercut_constraint_step(sp, wcut_max=0.50, mode="producers", nc=1)
            cm_p, _ = watercut_constraint_step(sm, wcut_max=0.50, mode="producers", nc=1)
            np.testing.assert_allclose(g_p[idx], (cp_p - cm_p) / (2.0 * eps_q), rtol=1e-6, atol=1e-6)

    c_vec = np.array([-0.15, 0.02, 0.08, -0.01])
    w_ks = ks_weights(c_vec, beta=80.0)
    assert np.sum(w_ks) == pytest.approx(1.0)
    for i in range(c_vec.size):
        dc = np.zeros_like(c_vec)
        dc[i] = 1e-6
        fd_ks = (ks_aggregate(c_vec + dc, beta=80.0) - ks_aggregate(c_vec - dc, beta=80.0)) / 2e-6
        np.testing.assert_allclose(w_ks[i], fd_ks, rtol=1e-6, atol=1e-6)


def test_grg_control_mode_masking_at_bhp_limit():
    # Low BHP ceiling (352 bar) forces INJ1/INJ2 to switch to BHP control mid-run!
    _, setup = _make_mini_gpsnet(n_steps=8, dt_days=20.0, bhp_lim_bar=352.0)
    setup.model.tol_cnv = 1e-10
    setup.model.tol_well = 1e-11
    adp = FastOilWaterAdapter(setup.model)
    spec = InjectorRateControlSpec(
        setup.schedule, n_ctrl_periods=2, rate_bounds=(5.0 / day, 120.0 / day),
        total_inj_max=None, bhp_limit=352.0 * barsa,
    )
    u0 = np.array([0.8, 0.8, 0.2, 0.8], dtype=np.float64)
    sched = spec.schedule_from_u(u0)
    _, states, rep = fast_simulate_schedule_ad(setup.state0, setup.model, sched, adapter=adp)
    assert not rep["Failure"]
    types_inj = [[st.well_sol[0].type, st.well_sol[1].type] for st in states]
    assert any("bhp" in t for t in types_inj), "Expected BHP limit switching to occur in test."

    nc = setup.model.G.cells.num

    def _rhs(step, state, dt, wells):
        return npv_ow(states, sched, discount_factor=0.10, compute_partials=True, t_step=step, nc=nc)

    adj = fast_adjoint_multi_rhs(setup.state0, states, setup.model, sched, _rhs, adapter=adp)
    grad_u = spec.grad_u_from_per_step_rate(adj["per_step_rate"][:, :, 0])

    # Confirm centered FD matches GRG-masked gradient cleanly (no 1e11 BHP blowup!)
    eps = 1e-5
    for idx in range(u0.size):
        du = np.zeros_like(u0)
        du[idx] = eps
        _, st_p, _ = fast_simulate_schedule_ad(setup.state0, setup.model, spec.schedule_from_u(u0 + du), adapter=adp)
        _, st_m, _ = fast_simulate_schedule_ad(setup.state0, setup.model, spec.schedule_from_u(u0 - du), adapter=adp)
        fd = (npv_ow(st_p, sched, discount_factor=0.10) - npv_ow(st_m, sched, discount_factor=0.10)) / (2.0 * eps)
        np.testing.assert_allclose(grad_u[idx], fd, rtol=1e-4, atol=1e-3)


def test_reactive_wcut_shutin_parity_and_all_producers_shut():
    _, setup = _make_mini_gpsnet(n_steps=20, dt_days=30.0, bhp_lim_bar=420.0)
    sched_orig = _copy_schedule(setup.schedule)

    logic_fast = make_reactive_wcut_control_logic(wcut_lim=0.55)
    _, st_fast, rep_fast = fast_simulate_schedule_ad(
        setup.state0, setup.model, sched_orig, control_logic=logic_fast
    )
    assert not rep_fast["Failure"]
    assert len(logic_fast.shut_in_events) > 0, "Expected reactive producer shut-in."
    # Verify original schedule was NOT mutated
    for w in sched_orig.control[0].W:
        assert w.status is True

    # Verify parity against standard NonLinearSolver wrapper
    logic_std = make_reactive_wcut_control_logic(wcut_lim=0.55)
    _, st_std, rep_std = simulate_schedule_with_control_logic(
        setup.state0, setup.model, sched_orig, control_logic=logic_std
    )
    assert not rep_std["Failure"]
    assert len(logic_std.shut_in_events) == len(logic_fast.shut_in_events)
    for sf, ss in zip(st_fast, st_std):
        np.testing.assert_allclose(sf.pressure, ss.pressure, rtol=1e-11, atol=1e-7)
        for wf, ws in zip(sf.well_sol, ss.well_sol):
            assert wf.status == ws.status
            np.testing.assert_allclose(wf.qOs, ws.qOs, rtol=1e-11, atol=1e-13)
            np.testing.assert_allclose(wf.qWs, ws.qWs, rtol=1e-11, atol=1e-13)

    # All producers shut in edge case (very aggressive threshold wcut_lim=0.05) -> must NOT fail
    logic_all = make_reactive_wcut_control_logic(wcut_lim=0.05)
    _, st_all, rep_all = fast_simulate_schedule_ad(
        setup.state0, setup.model, sched_orig, control_logic=logic_all
    )
    assert not rep_all["Failure"]
    assert all(not ws.status for ws in st_all[-1].well_sol if ws.sign < 0)


def test_unit_box_bfgs_and_constrained_solvers_analytical():
    # 1. Analytical constrained QP: maximize -(u - [0.8, 0.9, 0.7, 0.2])^2
    #    subject to u0 + u1 <= 1.2 and u2 + u3 == 0.8
    target = np.array([0.8, 0.9, 0.7, 0.2])

    def _qp(u):
        diff = u - target
        return -0.5 * float(np.sum(diff * diff)), -diff

    lin_ineq = {"A": np.array([[1.0, 1.0, 0.0, 0.0]]), "b": np.array([1.2])}
    lin_eq = {"A": np.array([[0.0, 0.0, 1.0, 1.0]]), "b": np.array([0.8])}
    val, u_opt, _ = unit_box_bfgs(
        np.array([0.5, 0.5, 0.4, 0.4]),
        _qp,
        maximize=True,
        lin_eq=lin_eq,
        lin_ineq=lin_ineq,
        max_it=30,
        grad_tol=1e-7,
        obj_change_tol=1e-12,
    )
    # Exact analytic solution:
    # u0 = 0.55, u1 = 0.65 (shift -0.25 each from (0.8, 0.9)), u2 = 0.65, u3 = 0.15 (shift -0.05 each)
    np.testing.assert_allclose(u_opt, [0.55, 0.65, 0.65, 0.15], atol=1e-4)

    # 2. Analytical nonlinearly constrained problem:
    # maximize J(u) = u0 + 2*u1  s.t. u in [0,1]^2, u0^2 + u1^2 <= 0.64 (radius 0.8)
    # Exact optimum: u* = (0.8/sqrt(5), 1.6/sqrt(5)), J* = 0.8 * sqrt(5) = 1.78885438
    exact_u = np.array([0.8 / np.sqrt(5.0), 1.6 / np.sqrt(5.0)])
    exact_j = 0.8 * np.sqrt(5.0)

    def _eval_alm(u, mu, rho):
        j_v = float(u[0] + 2.0 * u[1])
        grad_j = np.array([1.0, 2.0])
        c = np.array([float(u[0] ** 2 + u[1] ** 2 - 0.64)])
        jac_c = np.array([[2.0 * u[0], 2.0 * u[1]]])
        eff = np.maximum(0.0, mu + rho * c)
        L_val = -j_v + (0.5 / rho) * float(np.sum(eff ** 2 - mu ** 2))
        L_grad = -grad_j + jac_c.T @ eff
        return {
            "L_val": L_val, "L_grad": L_grad, "obj": j_v,
            "c_vec": c, "max_viol": float(np.max(c)), "failed": False,
        }

    res_alm = solve_alm_projected_lbfgs(
        np.array([0.2, 0.2]), _eval_alm, rho0=10.0, max_outer=8, inner_max_it=20, viol_tol=1e-4
    )
    assert res_alm["feasible"]
    assert res_alm["obj_opt"] == pytest.approx(exact_j, abs=2e-3)
    np.testing.assert_allclose(res_alm["u_opt"], exact_u, atol=2e-2)

    def _eval_ks(u):
        j_v = float(u[0] + 2.0 * u[1])
        grad_j = np.array([1.0, 2.0])
        c = np.array([float(u[0] ** 2 + u[1] ** 2 - 0.64)])
        J_c = np.array([[2.0 * u[0], 2.0 * u[1]]])
        return {
            "obj": j_v, "grad_obj": grad_j, "g_ks": c, "J_ks": J_c,
            "c_true": c, "max_true_viol": float(np.max(c)), "failed": False,
        }

    res_slsqp = solve_ks_slsqp(np.array([0.2, 0.2]), _eval_ks, max_it=30, ftol=1e-8, viol_tol=1e-4)
    assert res_slsqp["feasible"]
    assert res_slsqp["obj_opt"] == pytest.approx(exact_j, abs=1e-4)
    np.testing.assert_allclose(res_slsqp["u_opt"], exact_u, atol=1e-4)


def test_mini_gpsnet_wct_constrained_alm_and_ks_slsqp_end_to_end():
    _, setup = _make_mini_gpsnet(n_steps=12, dt_days=20.0)
    adp = FastOilWaterAdapter(setup.model)
    nc = setup.model.G.cells.num
    spec = InjectorRateControlSpec(
        setup.schedule,
        n_ctrl_periods=3,
        rate_bounds=(0.0, 110.0 / day),
        total_inj_max=120.0 / day,
        bhp_limit=420.0 * barsa,
    )
    lin_eq, lin_ineq = spec.linear_constraints()
    u0 = spec.u_from_schedule(setup.schedule)

    # Check baseline WCT max on steps 0..7 (<= 160 days)
    wct_steps = list(range(8))
    _, st0, _ = fast_simulate_schedule_ad(setup.state0, setup.model, spec.schedule_from_u(u0), adapter=adp)
    npv0 = npv_ow(st0, setup.schedule, discount_factor=0.10)
    wct0 = max(watercut_constraint_step(st0[s], wcut_max=0.0, mode="field", nc=nc)[0] for s in wct_steps)
    wct_limit = max(0.20, wct0 - 0.08)
    obj_scale = max(abs(npv0), 1e5)

    def _eval_alm(u, mu, rho):
        sched = spec.schedule_from_u(u)
        _, sts, rep = fast_simulate_schedule_ad(setup.state0, setup.model, sched, adapter=adp)
        if rep["Failure"]:
            return {"L_val": 1e6, "L_grad": np.zeros(spec.dim), "obj": -1e9, "c_vec": np.ones(len(wct_steps)), "max_viol": 1.0, "failed": True}
        npv_val = npv_ow(sts, sched, discount_factor=0.10)
        c_vec = np.zeros(len(wct_steps), dtype=np.float64)
        c_grads = {}
        for idx, s in enumerate(wct_steps):
            cv, gx = watercut_constraint_step(sts[s], wcut_max=wct_limit, mode="field", nc=nc)
            c_vec[idx] = cv
            c_grads[s] = gx
        eff = np.maximum(0.0, mu + rho * c_vec)
        eff_map = {s: float(eff[idx]) for idx, s in enumerate(wct_steps)}

        def _rhs(step, state, dt, wells):
            g = -npv_ow(sts, sched, discount_factor=0.10, compute_partials=True, t_step=step, nc=nc) / obj_scale
            if step in eff_map and eff_map[step] > 0.0:
                g = g + eff_map[step] * c_grads[step]
            return g

        adj = fast_adjoint_multi_rhs(setup.state0, sts, setup.model, sched, _rhs, adapter=adp)
        L_grad = spec.grad_u_from_per_step_rate(adj["per_step_rate"][:, :, 0])
        pen_term = (0.5 / rho) * float(np.sum(eff ** 2 - mu ** 2))
        return {
            "L_val": -npv_val / obj_scale + pen_term,
            "L_grad": L_grad,
            "obj": npv_val,
            "c_vec": c_vec,
            "max_viol": float(np.max(c_vec)),
            "failed": False,
        }

    res_alm = solve_alm_projected_lbfgs(
        u0, _eval_alm, lin_eq=lin_eq, lin_ineq=lin_ineq,
        rho0=20.0, rho_scale=3.0, max_outer=5, inner_max_it=12, viol_tol=5e-3,
    )
    assert res_alm["feasible"]
    assert res_alm["obj_opt"] > npv0

    def _eval_ks(u):
        sched = spec.schedule_from_u(u)
        _, sts, rep = fast_simulate_schedule_ad(setup.state0, setup.model, sched, adapter=adp)
        if rep["Failure"]:
            return {"obj": -1e9, "grad_obj": np.zeros(spec.dim), "g_ks": np.ones(1), "J_ks": np.zeros((1, spec.dim)), "c_true": np.ones(len(wct_steps)), "max_true_viol": 1.0, "failed": True}
        npv_val = npv_ow(sts, sched, discount_factor=0.10)
        c_vec = np.zeros(len(wct_steps), dtype=np.float64)
        c_grads = {}
        for idx, s in enumerate(wct_steps):
            cv, gx = watercut_constraint_step(sts[s], wcut_max=wct_limit, mode="field", nc=nc)
            c_vec[idx] = cv
            c_grads[s] = gx
        beta = 250.0
        g_ks = np.array([ks_aggregate(c_vec, beta=beta)], dtype=np.float64)
        w_ks = ks_weights(c_vec, beta=beta)
        w_map = {s: float(w_ks[idx]) for idx, s in enumerate(wct_steps)}

        def _rhs(step, state, dt, wells):
            nw = len(state.well_sol)
            R = np.zeros((2 * nc + 3 * nw, 2), dtype=np.float64)
            R[:, 0] = npv_ow(sts, sched, discount_factor=0.10, compute_partials=True, t_step=step, nc=nc)
            if step in w_map:
                R[:, 1] = w_map[step] * c_grads[step]
            return R

        adj = fast_adjoint_multi_rhs(setup.state0, sts, setup.model, sched, _rhs, adapter=adp)
        grad_u = spec.grad_u_from_per_step_rate(adj["per_step_rate"])
        return {
            "obj": npv_val,
            "grad_obj": grad_u[:, 0],
            "g_ks": g_ks,
            "J_ks": grad_u[:, 1][None, :],
            "c_true": c_vec,
            "max_true_viol": float(np.max(c_vec)),
            "failed": False,
        }

    res_ks = solve_ks_slsqp(
        u0, _eval_ks, lin_eq=lin_eq, lin_ineq=lin_ineq, max_it=25, obj_scale=obj_scale, viol_tol=5e-3
    )
    assert res_ks["feasible"]
    assert res_ks["obj_opt"] > npv0


def test_channeling_diagnostics_and_flux_conservation():
    gpsnet, setup = _make_mini_gpsnet(n_steps=10, dt_days=25.0)
    adp = FastOilWaterAdapter(setup.model)
    _, states, _ = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule, adapter=adp)

    diag = diagnose_interwell_channels(
        setup.state0, states, setup.model, setup.schedule, gpsnet,
        oil_price=126.0, water_prod_cost=19.0, water_inj_cost=6.0, discount_factor=0.10, adapter=adp,
    )
    fi = diag["flux_info"]
    for i, st in enumerate(states):
        tot = fi["vW"][i] + fi["vO"][i]
        np.testing.assert_allclose(tot, st.flux[setup.model.operators.internal_conn], rtol=1e-12, atol=1e-14)

    # Verify d(NPV, FOPT, FWPT)/d(ln T_e) against centered finite differences
    eps = 1e-5
    T_orig = setup.model.operators.T.copy()
    for e in range(4):
        f_idx = gpsnet.graph.face_ix[e]
        m_p = setup.model.copy()
        m_p.operators.T[f_idx] = T_orig[f_idx] * np.exp(eps)
        _, st_p, _ = fast_simulate_schedule_ad(setup.state0, m_p, setup.schedule)
        met_p = step_production_metrics(st_p, setup.schedule, discount_factor=0.10)

        m_m = setup.model.copy()
        m_m.operators.T[f_idx] = T_orig[f_idx] * np.exp(-eps)
        _, st_m, _ = fast_simulate_schedule_ad(setup.state0, m_m, setup.schedule)
        met_m = step_production_metrics(st_m, setup.schedule, discount_factor=0.10)

        fd_npv = (met_p["npv_disc"] - met_m["npv_disc"]) / (2.0 * eps)
        fd_fopt = (met_p["cum_oil_m3"] - met_m["cum_oil_m3"]) / (2.0 * eps)
        fd_fwpt = (met_p["cum_water_prod_m3"] - met_m["cum_water_prod_m3"]) / (2.0 * eps)

        np.testing.assert_allclose(diag["dNPV_dlnT"][e], fd_npv, rtol=1e-4, atol=1e-2)
        np.testing.assert_allclose(diag["dFOPT_dlnT"][e], fd_fopt, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(diag["dFWPT_dlnT"][e], fd_fwpt, rtol=1e-4, atol=1e-3)
