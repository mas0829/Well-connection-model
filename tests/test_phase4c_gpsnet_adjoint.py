"""Tests and MATLAB golden-oracle comparisons for Phase 4C (GPSNet + Adjoints)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from scipy.io import loadmat
from scipy.optimize import minimize

from pymrst.ad import (
    Control,
    ModelParameter,
    Schedule,
    SimulationSetup,
    StepSpec,
    TwoPhaseOilWaterModel,
    add_parameter,
    ad_clip,
    compute_gradient_adjoint_ad,
    compute_sensitivities_adjoint_ad,
    evaluate_match,
    get_scaled_parameter_vector,
    init_simple_adi_fluid,
    make_scipy_objective,
    match_observed_ow,
    simulate_schedule_ad,
)
from pymrst.ad.adjoint import _copy_well
from pymrst.core import (
    State,
    WellSol,
    cart_grid,
    compute_geometry,
    init_res_sol,
    make_rock,
    vertical_well,
)
from pymrst.io import init_eclipse_problem_ad
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise

ORACLE_PATH = Path(__file__).resolve().parent / "oracle" / "phase4c_gpsnet_adjoint_oracle.mat"
EGG_DECK_PATH = Path(r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA")

EGG_15_EDGES = np.array(
    [
        [0, 8], [1, 8], [1, 9], [2, 8], [2, 10],
        [3, 8], [3, 9], [3, 10], [3, 11],
        [4, 9], [4, 11], [5, 10], [6, 10], [6, 11], [7, 11],
    ],
    dtype=np.intp,
)


def _load_oracle() -> Dict[str, Any]:
    if not ORACLE_PATH.is_file():
        pytest.skip("phase4c_gpsnet_adjoint_oracle.mat not generated yet")
    return loadmat(str(ORACLE_PATH), squeeze_me=True, struct_as_record=False)


def _well_sol_states_from_oracle(
    qWs: np.ndarray, qOs: np.ndarray, bhp: np.ndarray, signs: np.ndarray
) -> List[State]:
    nw, n_steps = qWs.shape
    out: List[State] = []
    for k in range(n_steps):
        wsols = [
            WellSol(
                flux=np.zeros(1, dtype=np.float64),
                pressure=float(bhp[iw, k]),
                qWs=float(qWs[iw, k]),
                qOs=float(qOs[iw, k]),
                status=True,
                sign=int(signs[iw]),
            )
            for iw in range(nw)
        ]
        out.append(
            State(
                pressure=np.zeros(1, dtype=np.float64),
                flux=np.zeros(0, dtype=np.float64),
                s=np.zeros((1, 2), dtype=np.float64),
                well_sol=wsols,
            )
        )
    return out


def _build_egg_gpsnet_setup():
    if not EGG_DECK_PATH.is_file():
        pytest.skip("Egg dataset not available locally")
    with gravity_context("reset", "on"):
        _, model_egg, sched_egg = init_eclipse_problem_ad(EGG_DECK_PATH, step_limit=10)
    W_egg = sched_egg.control[0].W or []
    Wnw = []
    for w in W_egg:
        wc = _copy_well(w)
        wc.cells = w.cells[-1:].copy()
        Wnw.append(wc)
    nt_ude = Network(Wnw, model_egg.G, edges=EGG_15_EDGES)
    gpsnet = GPSNet(
        model_egg,
        nt_ude,
        W_egg,
        10,
        p0=400.0 * barsa,
        s0=[0.1, 0.9],
        grav_vec=np.zeros(3, dtype=np.float64),
    )
    setup = gpsnet_simulation_setup(gpsnet, sched_egg)
    return model_egg, W_egg, Wnw, nt_ude, gpsnet, setup


def _build_3d_setup():
    with gravity_context("reset", "on"):
        G = compute_geometry(cart_grid([4, 3, 2], [40.0, 30.0, 20.0]))
        kx = (80.0 + 5.0 * np.arange(1, G.cells.num + 1, dtype=np.float64)) * milli * darcy
        ky = 0.8 * kx
        kz = 0.2 * kx
        rock = make_rock(G, np.column_stack([kx, ky, kz]), 0.25)

        fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[1.0 * centi * poise, 3.0 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 800.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            c=[1e-5 / barsa, 2e-5 / barsa],
            p_ref=100.0 * barsa,
            c_r=1e-5 / barsa,
        )
        fluid.pcOW = lambda sW: 0.5 * barsa * ((1.0 - sW) ** 2)

        W1 = vertical_well(
            None, G, rock, 0, 0, [0, 1], well_type="rate", val=2.0 / day, comp_i=[1.0, 0.0], name="I1", sign=1
        )
        W1 = vertical_well(
            W1, G, rock, 3, 2, [0, 1], well_type="bhp", val=90.0 * barsa, comp_i=[1.0, 0.0], name="P1", sign=-1
        )

        W2 = vertical_well(
            None, G, rock, 0, 0, [0, 1], well_type="rate", val=3.0 / day, comp_i=[1.0, 0.0], name="I1", sign=1
        )
        W2 = vertical_well(
            W2, G, rock, 3, 2, [0, 1], well_type="bhp", val=85.0 * barsa, comp_i=[1.0, 0.0], name="P1", sign=-1
        )

        sched = Schedule(
            control=[Control(W=W1), Control(W=W2)],
            step=StepSpec(
                val=np.full(4, 10.0 * day, dtype=np.float64),
                control=np.array([0, 0, 1, 1], dtype=np.intp),
            ),
        )
        state0 = init_res_sol(G, 100.0 * barsa, [0.2, 0.8])
        model = TwoPhaseOilWaterModel(G, rock, fluid)
    return SimulationSetup(state0=state0, model=model, schedule=sched)


def test_network_modes_match_mrst() -> None:
    ora = _load_oracle()
    model_egg, _, Wnw, nt_ude, _, _ = _build_egg_gpsnet_setup()

    nt_a2a = Network(Wnw[:4], model_egg.G, network_type="all_to_all")
    nt_i2p = Network(Wnw, model_egg.G, injectors=list(range(8)), producers=list(range(8, 12)))

    assert np.array_equal(nt_a2a.network.end_nodes, np.asarray(ora["net_a2a_edges"], dtype=np.intp))
    assert np.array_equal(nt_i2p.network.end_nodes, np.asarray(ora["net_i2p_edges"], dtype=np.intp))
    assert np.array_equal(nt_ude.network.end_nodes, np.asarray(ora["net_ude_edges"], dtype=np.intp))


def test_gpsnet_egg_topology_and_forward_vs_mrst() -> None:
    ora = _load_oracle()
    _, _, _, _, gpsnet, setup = _build_egg_gpsnet_setup()

    cell_edge, cell_ix = gpsnet.get_mapping("cells")
    face_edge, face_ix = gpsnet.get_mapping("faces")

    assert np.array_equal(gpsnet.model.operators.N, np.asarray(ora["gps_N"], dtype=np.intp))
    assert np.allclose(gpsnet.model.operators.T, ora["gps_T"], rtol=1e-12, atol=0.0)
    assert np.allclose(gpsnet.model.operators.pv, ora["gps_pv"], rtol=1e-12, atol=0.0)
    assert np.array_equal(cell_edge, np.asarray(ora["gps_cell_edge"], dtype=np.intp))
    assert np.array_equal(cell_ix, np.asarray(ora["gps_cell_ix"], dtype=np.intp))
    assert np.array_equal(face_edge, np.asarray(ora["gps_face_edge"], dtype=np.intp))
    assert np.array_equal(face_ix, np.asarray(ora["gps_face_ix"], dtype=np.intp))
    w_cells = np.concatenate([w.cells for w in gpsnet.W])
    w_wi = np.concatenate([w.WI for w in (setup.schedule.control[0].W or [])])
    assert np.array_equal(w_cells, np.asarray(ora["gps_W_cells"], dtype=np.intp))
    assert np.allclose(w_wi, ora["gps_W_WI"], rtol=1e-12, atol=0.0)

    ws_list, states, rep = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep["Failure"]

    p_py = np.column_stack([s.pressure for s in states])
    sw_py = np.column_stack([s.s[:, 0] for s in states])
    qws_py = np.column_stack([[ws.qWs for ws in step_ws] for step_ws in ws_list])
    qos_py = np.column_stack([[ws.qOs for ws in step_ws] for step_ws in ws_list])
    bhp_py = np.column_stack([[ws.pressure for ws in step_ws] for step_ws in ws_list])

    assert np.allclose(p_py, ora["fwd_p"], rtol=1e-4, atol=0.0)
    assert np.allclose(sw_py, ora["fwd_sw"], rtol=0.0, atol=1e-4)
    assert np.allclose(bhp_py, ora["fwd_bhp"], rtol=1e-4, atol=0.0)
    assert np.allclose(qws_py, ora["fwd_qWs"], rtol=1e-3, atol=1e-8)
    assert np.allclose(qos_py, ora["fwd_qOs"], rtol=1e-3, atol=1e-8)


def test_gpsnet_adjoint_sensitivities_vs_mrst_and_fd() -> None:
    ora = _load_oracle()
    _, _, _, _, gpsnet, setup = _build_egg_gpsnet_setup()

    signs = np.array([w.sign for w in gpsnet.W], dtype=np.intp)
    states_ref = _well_sol_states_from_oracle(
        np.asarray(ora["ref_qWs"], dtype=np.float64),
        np.asarray(ora["ref_qOs"], dtype=np.float64),
        np.asarray(ora["ref_bhp"], dtype=np.float64),
        signs,
    )

    cell_edge, cell_ix = gpsnet.get_mapping("cells")
    face_edge, face_ix = gpsnet.get_mapping("faces")

    params = add_parameter(
        None,
        setup,
        name="porevolume",
        scaling="linear",
        lumping=cell_edge,
        subset=cell_ix,
        relative_limits=(0.01, 5.0),
    )
    params = add_parameter(
        params,
        setup,
        name="conntrans",
        scaling="log",
        relative_limits=(0.001, 20.0),
    )
    params = add_parameter(
        params,
        setup,
        name="transmissibility",
        scaling="log",
        lumping=face_edge,
        subset=face_ix,
        relative_limits=(0.001, 100.0),
    )

    def mismatch_fn(
        model, states, schedule, observed, *, compute_partials=False, t_step=None, state=None, from_states=False
    ):
        return match_observed_ow(
            model,
            states,
            schedule,
            observed,
            water_rate_weight=day / 150.0,
            oil_rate_weight=day / 150.0,
            bhp_weight=1.0 / (40.0 * barsa),
            compute_partials=compute_partials,
            t_step=t_step,
            state=state,
            from_states=from_states,
        )

    pinit = gpsnet.get_scaled_parameter_vector(setup, params, connscale=1.0)
    assert np.allclose(pinit, ora["pinit"], rtol=1e-12, atol=1e-14)

    _, states, rep = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep["Failure"]

    misfit_terms = mismatch_fn(setup.model, states, setup.schedule, states_ref, compute_partials=False)
    misfit = float(sum(misfit_terms))
    assert np.isclose(misfit, float(ora["misfit_val"]), rtol=1e-4)

    def step_obj(tstep: int, model: Any, state: State):
        return mismatch_fn(
            model, states, setup.schedule, states_ref, compute_partials=True, t_step=tstep, state=state, from_states=False
        )

    sens = compute_sensitivities_adjoint_ad(setup, states, params, step_obj)
    assert np.allclose(sens["porevolume"], ora["grad_pv"], rtol=2e-3, atol=1e-12)
    assert np.allclose(sens["conntrans"], ora["grad_WI"], rtol=2e-3, atol=1e-12)
    assert np.allclose(sens["transmissibility"], ora["grad_T"], rtol=2e-3, atol=1e-12)

    val_max, grad_max, _, _, _ = evaluate_match(
        pinit, mismatch_fn, setup, params, states_ref, maximize=True
    )
    assert np.isclose(val_max, float(ora["eval_misfit"]), rtol=1e-4)
    assert np.allclose(grad_max, ora["eval_scaled_grad"], rtol=2e-3, atol=1e-8)

    # Exact self-consistency against centered finite differences across pv / WI / T
    setup_fd = setup.copy()
    setup_fd.model.tol_cnv = 1e-9
    setup_fd.model.tol_mb = 1e-11
    setup_fd.model.tol_well = 1e-11
    val_min, grad_min, _, _, _ = evaluate_match(
        pinit, mismatch_fn, setup_fd, params, states_ref, maximize=False
    )
    assert val_min > 0.0
    eps = 1e-6
    check_indices = [0, 7, 15, 21, 27, 35]
    for idx in check_indices:
        p_plus = pinit.copy()
        p_minus = pinit.copy()
        p_plus[idx] += eps
        p_minus[idx] -= eps
        f_plus = float(evaluate_match(p_plus, mismatch_fn, setup_fd, params, states_ref, gradient="none"))
        f_minus = float(evaluate_match(p_minus, mismatch_fn, setup_fd, params, states_ref, gradient="none"))
        fd = (f_plus - f_minus) / (2.0 * eps)
        assert np.isclose(grad_min[idx], fd, rtol=1e-4, atol=1e-8)


def test_adjoint_general_params_and_controls_vs_mrst_and_fd() -> None:
    ora = _load_oracle()
    setup = _build_3d_setup()

    signs = np.array([1, -1], dtype=np.intp)
    states_ref = _well_sol_states_from_oracle(
        np.asarray(ora["m3_ref_qWs"], dtype=np.float64),
        np.asarray(ora["m3_ref_qOs"], dtype=np.float64),
        np.asarray(ora["m3_ref_bhp"], dtype=np.float64),
        signs,
    )

    ws_list, states, rep = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep["Failure"]

    assert np.allclose(np.column_stack([s.pressure for s in states]), ora["m3_p"], rtol=1e-6)
    assert np.allclose(np.column_stack([s.s[:, 0] for s in states]), ora["m3_sw"], atol=1e-6)

    def mismatch_fn(
        model, sts, schedule, observed, *, compute_partials=False, t_step=None, state=None, from_states=False
    ):
        return match_observed_ow(
            model,
            sts,
            schedule,
            observed,
            water_rate_weight=day / 2.0,
            oil_rate_weight=day / 2.0,
            bhp_weight=1.0 / (10.0 * barsa),
            compute_partials=compute_partials,
            t_step=t_step,
            state=state,
            from_states=from_states,
        )

    misfit = float(sum(mismatch_fn(setup.model, states, setup.schedule, states_ref)))
    assert np.isclose(misfit, float(ora["m3_misfit"]), rtol=1e-5)

    params = add_parameter(None, setup, name="porevolume", scaling="linear", relative_limits=(0.2, 5.0))
    params = add_parameter(params, setup, name="transmissibility", scaling="log", relative_limits=(0.2, 5.0))
    params = add_parameter(params, setup, name="permx", param_type="multiplier", scaling="exp", relative_limits=(0.2, 5.0))
    params = add_parameter(params, setup, name="conntrans", scaling="log", relative_limits=(0.2, 5.0))
    params = add_parameter(params, setup, name="pressure", scaling="linear", relative_limits=(0.5, 1.5))
    params = add_parameter(params, setup, name="sw", scaling="linear")

    def step_obj(tstep: int, model: Any, state: State):
        return mismatch_fn(
            model, states, setup.schedule, states_ref, compute_partials=True, t_step=tstep, state=state, from_states=False
        )

    sens = compute_sensitivities_adjoint_ad(setup, states, params, step_obj)
    assert np.allclose(sens["porevolume"], ora["m3_grad_pv"], rtol=1e-4, atol=1e-12)
    assert np.allclose(sens["transmissibility"], ora["m3_grad_T"], rtol=1e-4, atol=1e-12)
    assert np.allclose(sens["permx"], ora["m3_grad_permx_mult"], rtol=1e-4, atol=1e-12)
    assert np.allclose(sens["conntrans"], ora["m3_grad_WI"], rtol=1e-4, atol=1e-12)
    assert np.allclose(sens["pressure"], ora["m3_grad_p0"], rtol=1e-4, atol=1e-14)
    assert np.allclose(sens["sw"], ora["m3_grad_sw0"], rtol=1e-4, atol=1e-10)

    # Verify control gradients wrt W.val across both control steps
    def ctrl_obj(tstep: int, model: Any, state: State):
        return mismatch_fn(
            model, states, setup.schedule, states_ref, compute_partials=True, t_step=tstep, state=state, from_states=True
        )

    cgrads = compute_gradient_adjoint_ad(setup.state0, states, setup.model, setup.schedule, ctrl_obj)
    assert np.allclose(cgrads[0], ora["m3_ctrl_grad_1"], rtol=1e-4, atol=1e-12)
    assert np.allclose(cgrads[1], ora["m3_ctrl_grad_2"], rtol=1e-4, atol=1e-12)

    # Centered FD cross-check on zero-gravity tight-tolerance clone (exact cdp=0)
    setup_fd = setup.copy()
    setup_fd.model = TwoPhaseOilWaterModel(
        setup.model.G,
        setup.model.rock,
        setup.model.fluid,
        grav_vec=np.zeros(3, dtype=np.float64),
        tol_cnv=1e-9,
        tol_mb=1e-11,
        tol_well=1e-11,
    )
    pvec = get_scaled_parameter_vector(setup_fd, params)
    _, grad_scaled, _, states_fd, _ = evaluate_match(
        pvec, mismatch_fn, setup_fd, params, states_ref, maximize=False
    )
    offsets = np.cumsum([0] + [p.n_param for p in params])
    eps = 1e-6
    for idx in (offsets[0], offsets[1] + 2, offsets[2], offsets[3], offsets[4], offsets[5] + 2):
        pp = pvec.copy()
        pm = pvec.copy()
        pp[idx] += eps
        pm[idx] -= eps
        fp = float(evaluate_match(pp, mismatch_fn, setup_fd, params, states_ref, gradient="none"))
        fm = float(evaluate_match(pm, mismatch_fn, setup_fd, params, states_ref, gradient="none"))
        fd = (fp - fm) / (2.0 * eps)
        assert np.isclose(grad_scaled[idx], fd, rtol=1e-5, atol=1e-10)

    def ctrl_obj_fd(tstep: int, model: Any, state: State):
        return mismatch_fn(
            model, states_fd, setup_fd.schedule, states_ref, compute_partials=True, t_step=tstep, state=state, from_states=True
        )

    cgrads_fd = compute_gradient_adjoint_ad(
        setup_fd.state0, states_fd, setup_fd.model, setup_fd.schedule, ctrl_obj_fd
    )
    for cid, h_val in ((0, 1.0e-5 / day), (1, 1.0e-3 * barsa)):
        for iw, h in ((0, 1.0e-5 / day), (1, 1.0e-3 * barsa)):
            s_p = setup_fd.copy()
            s_m = setup_fd.copy()
            s_p.schedule.control[cid].W[iw].val += h
            s_m.schedule.control[cid].W[iw].val -= h
            _, st_p, _ = simulate_schedule_ad(s_p.state0, s_p.model, s_p.schedule)
            _, st_m, _ = simulate_schedule_ad(s_m.state0, s_m.model, s_m.schedule)
            jp = float(sum(mismatch_fn(s_p.model, st_p, s_p.schedule, states_ref)))
            jm = float(sum(mismatch_fn(s_m.model, st_m, s_m.schedule, states_ref)))
            fd_c = (jp - jm) / (2.0 * h)
            assert np.isclose(cgrads_fd[cid][iw], fd_c, rtol=1e-5, atol=1e-12)


def test_gpsnet_lbfgsb_calibration_reduces_misfit() -> None:
    ora = _load_oracle()
    _, _, _, _, gpsnet, setup = _build_egg_gpsnet_setup()

    signs = np.array([w.sign for w in gpsnet.W], dtype=np.intp)
    states_ref = _well_sol_states_from_oracle(
        np.asarray(ora["ref_qWs"], dtype=np.float64),
        np.asarray(ora["ref_qOs"], dtype=np.float64),
        np.asarray(ora["ref_bhp"], dtype=np.float64),
        signs,
    )

    cell_edge, cell_ix = gpsnet.get_mapping("cells")
    face_edge, face_ix = gpsnet.get_mapping("faces")

    params = add_parameter(
        None,
        setup,
        name="porevolume",
        scaling="linear",
        lumping=cell_edge,
        subset=cell_ix,
        relative_limits=(0.01, 5.0),
    )
    params = add_parameter(
        params,
        setup,
        name="conntrans",
        scaling="log",
        relative_limits=(0.001, 20.0),
    )
    params = add_parameter(
        params,
        setup,
        name="transmissibility",
        scaling="log",
        lumping=face_edge,
        subset=face_ix,
        relative_limits=(0.001, 100.0),
    )

    def mismatch_fn(
        model, states, schedule, observed, *, compute_partials=False, t_step=None, state=None, from_states=False
    ):
        return match_observed_ow(
            model,
            states,
            schedule,
            observed,
            water_rate_weight=day / 150.0,
            oil_rate_weight=day / 150.0,
            bhp_weight=1.0 / (40.0 * barsa),
            compute_partials=compute_partials,
            t_step=t_step,
            state=state,
            from_states=from_states,
        )

    pinit = gpsnet.get_scaled_parameter_vector(setup, params, connscale=1.0)
    obj_fn = make_scipy_objective(mismatch_fn, setup, params, states_ref)
    misfit0, _ = obj_fn(pinit)

    res = minimize(
        obj_fn,
        pinit,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * pinit.size,
        options={"maxiter": 8, "ftol": 1e-12},
    )
    assert res.fun < 0.4 * misfit0
