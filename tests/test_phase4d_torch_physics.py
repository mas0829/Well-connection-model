"""Tests for Phase 4D: differentiable oil-water physics loss, projection, and surrogate dataset."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pymrst.ad import (
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
    simulate_schedule_ad,
)
from pymrst.core import (
    cart_grid,
    compute_geometry,
    init_res_sol,
    make_rock,
    vertical_well,
)
from pymrst.io import init_deck_adi_fluid, init_eclipse_problem_ad, read_eclipse_deck
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.torch_physics import (
    TORCH_AVAILABLE,
    OilWaterPhysicsLoss,
    OilWaterPhysicsResiduals,
    PhysicalFeasibilityLayer,
    active_mask_3d,
    active_to_grid,
    compile_fluid_spec,
    generate_surrogate_sample,
    grid_to_active,
    infer_saturation_bounds,
    load_surrogate_dataset,
    project_physical_bounds,
    save_surrogate_dataset,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise

EGG_DECK_PATH = Path(r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA")
EGG_15_EDGES = np.array(
    [
        [0, 8], [1, 8], [1, 9], [2, 8], [2, 10],
        [3, 8], [3, 9], [3, 10], [3, 11],
        [4, 9], [4, 11], [5, 10], [6, 10], [6, 11], [7, 11],
    ],
    dtype=np.intp,
)


def _build_3d_compressible_case():
    with gravity_context("reset", "on"):
        G = compute_geometry(cart_grid([4, 3, 2], [40.0, 30.0, 20.0]))
        kx = (80.0 + 5.0 * np.arange(1, G.cells.num + 1, dtype=np.float64)) * milli * darcy
        rock = make_rock(G, np.column_stack([kx, 0.8 * kx, 0.2 * kx]), 0.25)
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
        W = vertical_well(
            None, G, rock, 0, 0, [0, 1], well_type="rate", val=2.0 / day, comp_i=[1.0, 0.0], name="I1", sign=1
        )
        W = vertical_well(
            W, G, rock, 3, 2, [0, 1], well_type="bhp", val=90.0 * barsa, comp_i=[1.0, 0.0], name="P1", sign=-1
        )
        sched = simple_schedule(np.full(3, 10.0 * day, dtype=np.float64), W=W)
        state0 = init_res_sol(G, 100.0 * barsa, [0.2, 0.8])
        model = TwoPhaseOilWaterModel(G, rock, fluid, tol_cnv=1e-10, tol_mb=1e-12, tol_well=1e-12)
    return state0, model, sched


def test_compiled_fluid_spec_matches_simple_and_egg_and_pvdo() -> None:
    p = np.linspace(150.0 * barsa, 450.0 * barsa, 17)
    sw = np.linspace(0.05, 0.95, 17)
    so = 1.0 - sw

    # 1. Simple fluid with pcOW
    f_simple = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 3.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.5],
        c=[1e-5 / barsa, 2e-5 / barsa],
        p_ref=100.0 * barsa,
        c_r=1e-5 / barsa,
        s_min=[0.1, 0.15],
    )
    f_simple.pcOW = lambda s: 0.5 * barsa * ((1.0 - s) ** 2)
    spec_s = compile_fluid_spec(f_simple)
    assert np.allclose(spec_s.eval_bw(p), f_simple.bW(p), rtol=1e-13)
    assert np.allclose(spec_s.eval_bo(p), f_simple.bO(p), rtol=1e-13)
    assert np.allclose(spec_s.eval_krw(sw), f_simple.krW(sw), rtol=1e-13)
    kro_fn = f_simple.krO if f_simple.krO is not None else f_simple.krOW
    assert np.allclose(spec_s.eval_kro(so), kro_fn(so), rtol=1e-13)
    assert np.allclose(spec_s.eval_pv_mult(p), f_simple.pvMultR(p), rtol=1e-13)
    assert np.allclose(spec_s.eval_pcow(sw), f_simple.pcOW(sw), rtol=1e-13)
    assert infer_saturation_bounds(f_simple) == pytest.approx((0.1, 0.85))

    # 2. Deck Egg fluid (SWOF + PVTW + PVCDO + ROCK)
    if EGG_DECK_PATH.is_file():
        _, model_egg, _ = init_eclipse_problem_ad(EGG_DECK_PATH, step_limit=1)
        f_egg = model_egg.fluid
        spec_e = compile_fluid_spec(f_egg)
        assert np.allclose(spec_e.eval_bw(p), f_egg.bW(p), rtol=1e-13)
        assert np.allclose(spec_e.eval_bo(p), f_egg.bO(p), rtol=1e-13)
        assert np.allclose(spec_e.eval_muw(p), f_egg.muW(p), rtol=1e-13)
        assert np.allclose(spec_e.eval_muo(p), f_egg.muO(p), rtol=1e-13)
        assert np.allclose(spec_e.eval_krw(sw), f_egg.krW(sw), rtol=1e-13)
        assert np.allclose(spec_e.eval_kro(so), f_egg.krOW(so), rtol=1e-13)
        assert np.allclose(spec_e.eval_pv_mult(p), f_egg.pvMultR(p), rtol=1e-13)
        sw_lo, sw_hi = infer_saturation_bounds(f_egg)
        assert np.isclose(sw_lo, 0.1)
        assert np.isclose(sw_hi, 0.85)


def test_physics_residuals_zero_on_converged_3d_egg_and_gpsnet() -> None:
    # 1. 3D compressible + pcOW + gravity model
    state0, model, sched = _build_3d_compressible_case()
    ws_list, states, rep = simulate_schedule_ad(state0, model, sched)
    assert not rep["Failure"]

    phys = OilWaterPhysicsResiduals.from_model(model, wells=sched.control[0].W, well_sols=ws_list[-1])
    st_prev = states[-2]
    st_curr = states[-1]
    dt = float(sched.step.val[-1])

    prob_ref, _ = model.get_equations(
        st_prev, st_curr, dt, sched.control[0].to_forces(), res_only=True, iteration=1, freeze_controls=True
    )
    res = phys.compute_step_residuals(
        st_curr.pressure,
        st_curr.s[:, 0],
        st_prev.pressure,
        st_prev.s[:, 0],
        dt,
        qws=np.array([ws.qWs for ws in ws_list[-1]]),
        qos=np.array([ws.qOs for ws in ws_list[-1]]),
        bhp=np.array([ws.pressure for ws in ws_list[-1]]),
        wells=sched.control[0].W,
        well_sols=ws_list[-1],
    )
    assert np.allclose(res["res_water"], prob_ref.equations[0], rtol=0.0, atol=1e-14)
    assert np.allclose(res["res_oil"], prob_ref.equations[1], rtol=0.0, atol=1e-14)
    assert np.allclose(res["res_well_w"], prob_ref.equations[2], rtol=0.0, atol=1e-14)
    assert np.allclose(res["res_well_o"], prob_ref.equations[3], rtol=0.0, atol=1e-14)
    assert np.allclose(res["res_well_ctrl"], prob_ref.equations[4], rtol=0.0, atol=1e-14)

    p_seq = np.stack([s.pressure for s in states], axis=0)
    sw_seq = np.stack([s.s[:, 0] for s in states], axis=0)
    qws_seq = np.array([[w.qWs for w in step_w] for step_w in ws_list])
    qos_seq = np.array([[w.qOs for w in step_w] for step_w in ws_list])
    bhp_seq = np.array([[w.pressure for w in step_w] for step_w in ws_list])

    loss_exact = phys.compute_loss(
        p_seq,
        sw_seq,
        p0=state0.pressure,
        sw0=state0.s[:, 0],
        dts=sched.step.val,
        qws_seq=qws_seq,
        qos_seq=qos_seq,
        bhp_seq=bhp_seq,
        well_sols_seq=ws_list,
    )
    assert loss_exact["loss_pde"] < 1e-18
    assert loss_exact["loss_well"] < 1e-20

    # Perturbed predictions should show dramatically higher PDE residual loss
    loss_noisy = phys.compute_loss(
        p_seq + 2.0 * barsa,
        np.clip(sw_seq + 0.08, 0.05, 0.95),
        p0=state0.pressure,
        sw0=state0.s[:, 0],
        dts=sched.step.val,
        qws_seq=qws_seq,
        qos_seq=qos_seq,
        bhp_seq=bhp_seq,
        well_sols_seq=ws_list,
    )
    assert loss_noisy["loss_pde"] > 1e12 * max(loss_exact["loss_pde"], 1e-30)

    # 2. Industrial Egg (18,553 cells, 12 wells, 3 steps) + Egg GPSNet NNC
    if EGG_DECK_PATH.is_file():
        with gravity_context("reset", "on"):
            st0_egg, m_egg, sc_egg = init_eclipse_problem_ad(EGG_DECK_PATH, step_limit=3)
        ws_egg, sts_egg, rep_egg = simulate_schedule_ad(st0_egg, m_egg, sc_egg)
        assert not rep_egg["Failure"]
        phys_egg = OilWaterPhysicsResiduals.from_model(m_egg, wells=sc_egg.control[0].W, well_sols=ws_egg[-1])
        prob_egg, _ = m_egg.get_equations(
            sts_egg[-2], sts_egg[-1], float(sc_egg.step.val[-1]), sc_egg.control[0].to_forces(),
            res_only=True, iteration=1, freeze_controls=True,
        )
        res_egg = phys_egg.compute_step_residuals(
            sts_egg[-1].pressure,
            sts_egg[-1].s[:, 0],
            sts_egg[-2].pressure,
            sts_egg[-2].s[:, 0],
            float(sc_egg.step.val[-1]),
            qws=np.array([w.qWs for w in ws_egg[-1]]),
            qos=np.array([w.qOs for w in ws_egg[-1]]),
            bhp=np.array([w.pressure for w in ws_egg[-1]]),
            wells=sc_egg.control[0].W,
            well_sols=ws_egg[-1],
        )
        assert np.allclose(res_egg["res_water"], prob_egg.equations[0], rtol=0.0, atol=1e-12)
        assert np.allclose(res_egg["res_oil"], prob_egg.equations[1], rtol=0.0, atol=1e-12)

        from pymrst.ad.adjoint import _copy_well

        wnw = []
        for w in sc_egg.control[0].W or []:
            wc = _copy_well(w)
            wc.cells = w.cells[-1:].copy()
            wnw.append(wc)
        nt = Network(wnw, m_egg.G, edges=EGG_15_EDGES)
        gps = GPSNet(m_egg, nt, sc_egg.control[0].W or [], 10, p0=400.0 * barsa, s0=[0.1, 0.9], grav_vec=np.zeros(3))
        setup_gps = gpsnet_simulation_setup(gps, sc_egg)
        ws_g, sts_g, rep_g = simulate_schedule_ad(setup_gps.state0, setup_gps.model, setup_gps.schedule)
        assert not rep_g["Failure"]
        phys_g = OilWaterPhysicsResiduals.from_model(
            setup_gps.model, wells=setup_gps.schedule.control[0].W, well_sols=ws_g[-1]
        )
        prob_g, _ = setup_gps.model.get_equations(
            sts_g[-2], sts_g[-1], float(setup_gps.schedule.step.val[-1]),
            setup_gps.schedule.control[0].to_forces(), res_only=True, iteration=1, freeze_controls=True,
        )
        res_g = phys_g.compute_step_residuals(
            sts_g[-1].pressure,
            sts_g[-1].s[:, 0],
            sts_g[-2].pressure,
            sts_g[-2].s[:, 0],
            float(setup_gps.schedule.step.val[-1]),
            qws=np.array([w.qWs for w in ws_g[-1]]),
            qos=np.array([w.qOs for w in ws_g[-1]]),
            bhp=np.array([w.pressure for w in ws_g[-1]]),
            wells=setup_gps.schedule.control[0].W,
            well_sols=ws_g[-1],
        )
        assert np.allclose(res_g["res_water"], prob_g.equations[0], rtol=0.0, atol=1e-13)
        assert np.allclose(res_g["res_well_ctrl"], prob_g.equations[4], rtol=0.0, atol=1e-12)


def test_physics_loss_batched_and_analytical_gradients_vs_fd() -> None:
    state0, model, sched = _build_3d_compressible_case()
    ws_list, states, rep = simulate_schedule_ad(state0, model, sched)
    assert not rep["Failure"]

    phys = OilWaterPhysicsResiduals.from_model(model, wells=sched.control[0].W)
    p_seq = np.stack([s.pressure for s in states], axis=0)
    sw_seq = np.stack([s.s[:, 0] for s in states], axis=0)
    qws_seq = np.array([[w.qWs for w in step_w] for step_w in ws_list])
    qos_seq = np.array([[w.qOs for w in step_w] for step_w in ws_list])
    bhp_seq = np.array([[w.pressure for w in step_w] for step_w in ws_list])

    # Slightly perturbed non-converged predictions so gradients are non-zero
    rng = np.random.RandomState(42)
    p_pred = p_seq + 0.8 * barsa * rng.randn(*p_seq.shape)
    sw_pred = np.clip(sw_seq + 0.03 * rng.randn(*sw_seq.shape), 0.05, 0.95)
    qws_pred = qws_seq * (1.0 + 0.05 * rng.randn(*qws_seq.shape))
    qos_pred = qos_seq * (1.0 + 0.05 * rng.randn(*qos_seq.shape))
    bhp_pred = bhp_seq + 0.3 * barsa * rng.randn(*bhp_seq.shape)

    # Check batched (B, T, nc) and 3D grid (B, T, Nx, Ny, Nz) auto-unpacking parity
    p_grid = active_to_grid(np.stack([p_seq, p_pred], axis=0), model.G)
    sw_grid = active_to_grid(np.stack([sw_seq, sw_pred], axis=0), model.G)
    loss_batch = phys.compute_loss(
        p_grid,
        sw_grid,
        p0=np.stack([state0.pressure, state0.pressure], axis=0),
        sw0=np.stack([state0.s[:, 0], state0.s[:, 0]], axis=0),
        dts=sched.step.val,
        qws_seq=np.stack([qws_seq, qws_pred], axis=0),
        qos_seq=np.stack([qos_seq, qos_pred], axis=0),
        bhp_seq=np.stack([bhp_seq, bhp_pred], axis=0),
        p_data=active_to_grid(np.stack([p_seq, p_seq], axis=0), model.G),
        sw_data=active_to_grid(np.stack([sw_seq, sw_seq], axis=0), model.G),
        p_ic=state0.pressure,
        sw_ic=state0.s[:, 0],
    )
    assert loss_batch["loss_data"] > 0.0
    assert loss_batch["loss_pde"] > 0.0
    assert loss_batch["loss_well"] > 0.0
    assert loss_batch["loss_ic"] == pytest.approx(0.0, abs=1e-14)

    # Exact analytical gradients via loss_and_grad vs centered finite differences
    metrics, grads = phys.loss_and_grad(
        p_pred,
        sw_pred,
        p0=state0.pressure,
        sw0=state0.s[:, 0],
        dts=sched.step.val,
        qws_seq=qws_pred,
        qos_seq=qos_pred,
        bhp_seq=bhp_pred,
        well_sols_seq=ws_list,
        schedule=sched,
    )
    loss_chk = phys.compute_loss(
        p_pred,
        sw_pred,
        p0=state0.pressure,
        sw0=state0.s[:, 0],
        dts=sched.step.val,
        qws_seq=qws_pred,
        qos_seq=qos_pred,
        bhp_seq=bhp_pred,
        lambda_data=0.0,
        lambda_ic=0.0,
        well_sols_seq=ws_list,
    )
    assert np.isclose(metrics["total"], loss_chk["total"], rtol=1e-12)

    def _eval(p_in, s_in, qw_in, qo_in, b_in):
        return phys.compute_loss(
            p_in, s_in, p0=state0.pressure, sw0=state0.s[:, 0], dts=sched.step.val,
            qws_seq=qw_in, qos_seq=qo_in, bhp_seq=b_in,
            lambda_data=0.0, lambda_ic=0.0, well_sols_seq=ws_list,
        )["total"]

    for t, c, h_p, h_s in ((0, 3, 1.0, 1e-6), (1, 12, 1.0, 1e-6), (2, 23, 1.0, 1e-6)):
        dp = np.zeros_like(p_pred); dp[t, c] = h_p
        fd_p = (_eval(p_pred + dp, sw_pred, qws_pred, qos_pred, bhp_pred) -
                _eval(p_pred - dp, sw_pred, qws_pred, qos_pred, bhp_pred)) / (2.0 * h_p)
        assert np.isclose(grads["p_seq"][t, c], fd_p, rtol=1e-5, atol=1e-14)

        ds = np.zeros_like(sw_pred); ds[t, c] = h_s
        fd_s = (_eval(p_pred, sw_pred + ds, qws_pred, qos_pred, bhp_pred) -
                _eval(p_pred, sw_pred - ds, qws_pred, qos_pred, bhp_pred)) / (2.0 * h_s)
        assert np.isclose(grads["sw_seq"][t, c], fd_s, rtol=1e-5, atol=1e-12)

    for k, h_q, h_b in ((0, 1e-8, 1.0), (1, 1e-8, 1.0)):
        dqw = np.zeros_like(qws_pred); dqw[1, k] = h_q
        fd_qw = (_eval(p_pred, sw_pred, qws_pred + dqw, qos_pred, bhp_pred) -
                 _eval(p_pred, sw_pred, qws_pred - dqw, qos_pred, bhp_pred)) / (2.0 * h_q)
        assert np.isclose(grads["qws_seq"][1, k], fd_qw, rtol=1e-5, atol=1e-10)

        db = np.zeros_like(bhp_pred); db[1, k] = h_b
        fd_b = (_eval(p_pred, sw_pred, qws_pred, qos_pred, bhp_pred + db) -
                _eval(p_pred, sw_pred, qws_pred, qos_pred, bhp_pred - db)) / (2.0 * h_b)
        assert np.isclose(grads["bhp_seq"][1, k], fd_b, rtol=1e-5, atol=1e-14)


def test_feasibility_projection_and_egg_active_grid_roundtrip() -> None:
    p_raw = np.array([-50.0, 0.0, 25.0])
    sw_raw = np.array([-100.0, 0.0, 100.0])
    p_sm, sw_sm = project_physical_bounds(
        p_raw, sw_raw, p_min=100.0 * barsa, p_max=500.0 * barsa, sw_min=0.1, sw_max=0.85, mode="smooth"
    )
    assert np.all(p_sm >= 100.0 * barsa) and np.all(p_sm <= 500.0 * barsa)
    assert np.all(sw_sm >= 0.1) and np.all(sw_sm <= 0.85)

    p_cl, sw_cl = project_physical_bounds(
        np.array([50.0 * barsa, 600.0 * barsa]), np.array([-0.2, 1.3]),
        p_min=100.0 * barsa, p_max=500.0 * barsa, sw_min=0.1, sw_max=0.85, mode="clip",
    )
    assert np.allclose(p_cl, [100.0 * barsa, 500.0 * barsa])
    assert np.allclose(sw_cl, [0.1, 0.85])

    if EGG_DECK_PATH.is_file():
        st0_egg, m_egg, _ = init_eclipse_problem_ad(EGG_DECK_PATH, step_limit=1)
        G_egg = m_egg.G
        mask = active_mask_3d(G_egg)
        assert mask.shape == (60, 60, 7)
        assert int(np.sum(mask)) == 18553

        bt_p = np.stack([st0_egg.pressure, st0_egg.pressure * 1.05], axis=0)[None, :, :]
        grid_p = active_to_grid(bt_p, G_egg)
        assert grid_p.shape == (1, 2, 60, 60, 7)
        recovered = grid_to_active(grid_p, G_egg)
        assert np.allclose(recovered, bt_p, rtol=0.0, atol=0.0)


def test_surrogate_dataset_generation_and_npz_roundtrip(tmpdir) -> None:
    state0, model, sched = _build_3d_compressible_case()
    sample = generate_surrogate_sample(state0, model, sched)
    assert sample["p_grid"].shape == (3, 4, 3, 2)
    assert sample["perm_grid"].shape == (3, 4, 3, 2)

    out_file = Path(str(tmpdir)) / "surrogate_sample.npz"
    save_surrogate_dataset(out_file, [sample])
    loaded = load_surrogate_dataset(out_file)
    assert set(loaded.keys()) == set(sample.keys())

    phys = OilWaterPhysicsResiduals.from_model(model, wells=sched.control[0].W)
    loss = phys.compute_loss(
        loaded["p_grid"],
        loaded["sw_grid"],
        p0=loaded["p0_grid"],
        sw0=loaded["sw0_grid"],
        dts=loaded["dts"],
        qws_seq=loaded["qws_seq"],
        qos_seq=loaded["qos_seq"],
        bhp_seq=loaded["bhp_seq"],
        well_cdp_seq=loaded["well_cdp"],
    )
    assert loss["loss_pde"] < 1e-18


def test_torch_layer_module_availability_and_syntax() -> None:
    torch_src = Path(__file__).resolve().parents[1] / "pymrst" / "torch_physics" / "torch_layer.py"
    ast.parse(torch_src.read_text(encoding="utf-8"))

    _, model, sched = _build_3d_compressible_case()
    if TORCH_AVAILABLE:
        import torch

        layer = OilWaterPhysicsLoss.from_model(model, wells=sched.control[0].W)
        proj = PhysicalFeasibilityLayer(sw_min=0.1, sw_max=0.9)
        p_raw = torch.full((1, 2, model.G.cells.num), 1e7, dtype=torch.float64, requires_grad=True)
        sw_raw = torch.zeros((1, 2, model.G.cells.num), dtype=torch.float64, requires_grad=True)
        p_pr, sw_pr = proj(p_raw, sw_raw)
        p0_t = torch.full((1, model.G.cells.num), 1e7, dtype=torch.float64)
        sw0_t = torch.full((1, model.G.cells.num), 0.2, dtype=torch.float64)
        total, comps = layer(p_pr, sw_pr, p0=p0_t, sw0=sw0_t, dts=[float(sched.step.val[0])] * 2)
        total.backward()
        assert torch.isfinite(p_raw.grad).all()
        assert torch.isfinite(sw_raw.grad).all()
        assert "loss_pde" in comps
    else:
        with pytest.raises(ImportError, match="PyTorch is required"):
            OilWaterPhysicsLoss.from_model(model, wells=sched.control[0].W)
        with pytest.raises(ImportError, match="PyTorch is required"):
            PhysicalFeasibilityLayer()
