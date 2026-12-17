"""Unit, finite-difference, conservation, and MATLAB oracle tests for Phase 3 (pymrst.ad)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pymrst.ad.adi import (
    ADI,
    ad_clip,
    ad_concatenate,
    ad_exp,
    ad_log,
    ad_maximum,
    ad_minimum,
    ad_sqrt,
    combine_equations,
    init_variables_adi,
    value,
)
from pymrst.ad.fluid import init_simple_adi_fluid
from pymrst.ad.oilwater import TwoPhaseOilWaterModel
from pymrst.ad.operators import setup_operators_tpfa
from pymrst.ad.solver import NonLinearSolver, simple_schedule, simulate_schedule_ad
from pymrst.core.bc import pside
from pymrst.core.geometry import compute_geometry
from pymrst.core.grid import cart_grid
from pymrst.core.rock import make_rock
from pymrst.core.state import init_state
from pymrst.core.trans import compute_trans
from pymrst.core.well import vertical_well
from pymrst.incomp.fluid import init_simple_fluid
from pymrst.incomp.tpfa import incomp_tpfa
from pymrst.incomp.transport import implicit_transport
from pymrst.units import barsa, centi, darcy, day, gravity, kilogram, meter, milli, poise


@pytest.fixture(autouse=True)
def _reset_gravity():
    gravity("reset")
    yield
    gravity("reset")


def test_adi_algebra_and_finite_differences() -> None:
    rng = np.random.RandomState(7)
    x0 = np.array([1.2, 2.5, 0.7])
    y0 = np.array([0.8, 1.5, 3.0])

    def eval_fn(xv: np.ndarray, yv: np.ndarray, as_ad: bool = False):
        if as_ad:
            x, y = init_variables_adi(xv, yv)
        else:
            x, y = xv, yv
        f1 = (x ** 2) * ad_exp(0.3 * y) + 2.0 / (x + y) - ad_sqrt(x * y)
        f2 = ad_log(x + 1.0) - ad_clip(y - 1.0, 0.0, 1.5) + ad_maximum(x, 0.9)
        return f1, f2

    f1_ad, f2_ad = eval_fn(x0, y0, as_ad=True)
    r_ad, J_ad = combine_equations([f1_ad, f2_ad])
    J_dense = J_ad.toarray()

    eps = 1e-7
    J_num = np.zeros_like(J_dense)
    for k in range(3):
        xp, xm = x0.copy(), x0.copy()
        xp[k] += eps
        xm[k] -= eps
        rp = np.concatenate(eval_fn(xp, y0, as_ad=False))
        rm = np.concatenate(eval_fn(xm, y0, as_ad=False))
        J_num[:, k] = (rp - rm) / (2.0 * eps)

        yp, ym = y0.copy(), y0.copy()
        yp[k] += eps
        ym[k] -= eps
        rp = np.concatenate(eval_fn(x0, yp, as_ad=False))
        rm = np.concatenate(eval_fn(x0, ym, as_ad=False))
        J_num[:, 3 + k] = (rp - rm) / (2.0 * eps)

    np.testing.assert_allclose(J_dense, J_num, rtol=1e-6, atol=1e-8)

    # Test indexing, set_subset, add_at, sum, concatenate, ndarray * ADI
    x, y = init_variables_adi(x0, y0)
    z = np.array([2.0, 3.0, 4.0]) * x + y[0]
    assert isinstance(z, ADI)
    np.testing.assert_allclose(z.val, np.array([2.0, 3.0, 4.0]) * x0 + y0[0])

    z_sub = z.set_subset([1], x[2] * 5.0)
    assert z_sub.val[1] == pytest.approx(5.0 * x0[2])
    assert z.val[1] == pytest.approx(3.0 * x0[1] + y0[0])  # immutable

    z_add = z.add_at([0, 0, 2], y[[1, 2, 0]])
    assert z_add.val[0] == pytest.approx(z.val[0] + y0[1] + y0[2])

    s_ad = ad_concatenate([x, y.sum()])
    assert s_ad.val.size == 4
    assert s_ad.val[3] == pytest.approx(np.sum(y0))
    _ = ad_minimum(x, y)
    _ = rng


def test_setup_operators_tpfa_and_adi_fluid() -> None:
    G = compute_geometry(cart_grid([4, 3, 2], [40.0, 30.0, 20.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.25)
    op = setup_operators_tpfa(G, rock)

    # Divergence of any internal flux sums to zero globally
    flux = np.arange(1.0, op.nf + 1.0)
    assert abs(float(np.sum(op.Div(flux)))) < 1e-12
    # Constant cell field has zero gradient
    p_const = np.full(G.cells.num, 100.0 * barsa)
    np.testing.assert_allclose(op.Grad(p_const), 0.0, atol=1e-14)
    np.testing.assert_allclose(op.faceAvg(p_const), 100.0 * barsa)

    # AD faceUpstr
    p, sW = init_variables_adi(p_const, np.linspace(0.1, 0.9, G.cells.num))
    flag = np.arange(op.nf) % 2 == 0
    up = op.faceUpstr(flag, sW)
    expected_up = np.where(flag, sW.val[op.N[:, 0]], sW.val[op.N[:, 1]])
    np.testing.assert_allclose(up.val, expected_up)

    # init_simple_adi_fluid with compressibility, cR, smin
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
        c=[1e-5 / barsa, 2e-5 / barsa],
        p_ref=100.0 * barsa,
        c_r=1e-6 / barsa,
        s_min=[0.1, 0.2],
    )
    assert fluid.bW(100.0 * barsa) == pytest.approx(1.0)
    assert value(fluid.bW(p))[0] == pytest.approx(1.0)
    assert fluid.pvMultR(200.0 * barsa) == pytest.approx(1.0 + 1e-4)
    assert fluid.krW(0.05) == pytest.approx(0.0)
    assert fluid.krW(0.85) == pytest.approx(1.0)


def test_ad_1d_compressible_hydrostatic_equilibrium() -> None:
    gravity("reset", "on")
    G = compute_geometry(cart_grid([1, 1, 10], [10.0, 10.0, 100.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
        c=[1e-4 / barsa, 2e-4 / barsa],
        p_ref=100.0 * barsa,
    )
    bc = pside(None, G, "Top", 100.0 * barsa, sat=[1.0, 0.0])
    state0 = init_state(G, None, 100.0 * barsa, [1.0, 0.0])
    model = TwoPhaseOilWaterModel(G, rock, fluid)
    schedule = simple_schedule([100.0 * day], bc=bc)
    _, states, rep = simulate_schedule_ad(state0, model, schedule)

    assert not rep["Failure"]
    p_eq = states[0].pressure
    # Pressure strictly increases with depth and matches analytical compressible hydrostatic ODE
    # dp/dz = rho0 * g * exp(c * (p - p_ref)) => exp(-c*(p - p_ref)) = 1 - c * rho0 * g * z
    g_mag = float(np.linalg.norm(gravity()))
    c_w = 1e-4 / barsa
    z_c = G.cells.centroids[:, 2]
    p_ana = 100.0 * barsa - np.log(1.0 - c_w * 1000.0 * g_mag * z_c) / c_w
    np.testing.assert_allclose(p_eq, p_ana, rtol=1e-4)


def test_ad_jacobian_and_incomp_consistency_and_compressible_mass_balance() -> None:
    G = compute_geometry(cart_grid([8, 8, 1], [80.0, 80.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    T = compute_trans(G, rock)

    # 1. Compare incompressible AD vs Phase 2 sequential incomp on 2D five-spot
    fluid_ad_incomp = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 4.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
    )
    fluid_seq = init_simple_fluid(
        mu=[1.0 * centi * poise, 4.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
    )
    W = vertical_well(
        None, G, rock, 0, 0, well_type="rate", val=15.0 * (meter ** 3) / day, comp_i=[1.0, 0.0], name="I1"
    )
    W = vertical_well(
        W, G, rock, 7, 7, well_type="bhp", val=100.0 * barsa, comp_i=[0.0, 1.0], name="P1"
    )
    st0 = init_state(G, W, 100.0 * barsa, [0.2, 0.8])

    # AD step
    model_inc = TwoPhaseOilWaterModel(G, rock, fluid_ad_incomp)
    sched_inc = simple_schedule([1.0 * day] * 5, W=W)
    ws_ad, states_ad, rep_inc = simulate_schedule_ad(st0, model_inc, sched_inc)
    assert not rep_inc["Failure"]

    # Sequential incomp with matching 1-day substeps
    st_seq = st0.copy()
    for _ in range(5):
        st_seq = incomp_tpfa(st_seq, G, T, fluid_seq, wells=W)
        st_seq = implicit_transport(st_seq, G, 1.0 * day, rock, fluid_seq, wells=W)

    np.testing.assert_allclose(states_ad[-1].s[:, 0], st_seq.s[:, 0], atol=0.02)
    np.testing.assert_allclose(states_ad[-1].pressure, st_seq.pressure, rtol=0.02)

    # 2. Weakly compressible oil-water five-spot: check exact AD Jacobian & global mass balance
    fluid_comp = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
        c=[1e-5 / barsa, 2e-5 / barsa],
        c_r=1e-6 / barsa,
        p_ref=100.0 * barsa,
    )
    model_comp = TwoPhaseOilWaterModel(G, rock, fluid_comp)
    st0_c = init_state(G, W, 150.0 * barsa, [0.2, 0.8])

    # Verify assembled analytical Jacobian against finite differences at midpoint iterate
    dt = 10.0 * day
    prob, st_mid = model_comp.get_equations(st0_c, st0_c, dt, {"W": W})
    r0, J_ana = prob.assemble()
    J_ana_d = J_ana.toarray()

    nc = G.cells.num
    nw = len(W)
    eps_vec = np.concatenate(
        [
            np.full(nc, 1.0),          # 1 Pa pressure perturbation
            np.full(nc, 1e-7),         # saturation perturbation
            np.full(nw, 1e-7),         # qWs
            np.full(nw, 1e-7),         # qOs
            np.full(nw, 1.0),          # bhp
        ]
    )
    x_base = np.concatenate(
        [
            st_mid.pressure,
            st_mid.s[:, 0],
            [ws.qWs for ws in st_mid.well_sol],
            [ws.qOs for ws in st_mid.well_sol],
            [ws.pressure for ws in st_mid.well_sol],
        ]
    )
    J_num = np.zeros_like(J_ana_d)
    for col in range(x_base.size):
        for sgn, sign_mult in ((+1.0, +1.0), (-1.0, -1.0)):
            xp = x_base.copy()
            xp[col] += sgn * eps_vec[col]
            st_p = st_mid.copy()
            st_p.pressure = xp[:nc]
            st_p.s[:, 0] = xp[nc : 2 * nc]
            st_p.s[:, 1] = 1.0 - st_p.s[:, 0]
            for k in range(nw):
                st_p.well_sol[k].qWs = xp[2 * nc + k]
                st_p.well_sol[k].qOs = xp[2 * nc + nw + k]
                st_p.well_sol[k].pressure = xp[2 * nc + 2 * nw + k]
            p_p, _ = model_comp.get_equations(st0_c, st_p, dt, {"W": W}, res_only=True)
            rp, _ = p_p.assemble()
            if sign_mult > 0:
                r_plus = rp
            else:
                r_minus = rp
        J_num[:, col] = (r_plus - r_minus) / (2.0 * eps_vec[col])

    np.testing.assert_allclose(J_ana_d, J_num, rtol=1e-5, atol=1e-9)

    # Run 5-step compressible simulation and check exact water & oil mass balance
    sched_comp = simple_schedule([dt] * 5, W=W)
    ws_c, states_c, rep_c = simulate_schedule_ad(st0_c, model_comp, sched_comp)
    assert not rep_c["Failure"]

    pv0 = model_comp._pore_volume(st0_c.pressure)
    w0 = float(np.sum(pv0 * fluid_comp.bW(st0_c.pressure) * st0_c.s[:, 0]))
    o0 = float(np.sum(pv0 * fluid_comp.bO(st0_c.pressure) * st0_c.s[:, 1]))

    st_end = states_c[-1]
    pv_end = model_comp._pore_volume(st_end.pressure)
    w_end = float(np.sum(pv_end * fluid_comp.bW(st_end.pressure) * st_end.s[:, 0]))
    o_end = float(np.sum(pv_end * fluid_comp.bO(st_end.pressure) * st_end.s[:, 1]))

    net_qW = sum(dt * sum(ws.qWs for ws in step_ws) for step_ws in ws_c)
    net_qO = sum(dt * sum(ws.qOs for ws in step_ws) for step_ws in ws_c)

    assert (w_end - w0) == pytest.approx(net_qW, rel=1e-8)
    assert (o_end - o0) == pytest.approx(net_qO, rel=1e-8)


def test_optional_matlab_oracle_step11_15_ad() -> None:
    oracle_path = Path(__file__).parent / "oracle" / "step11_15_oracle.mat"
    if not oracle_path.exists():
        pytest.skip("step11_15_oracle.mat not generated yet; run export_step11_15_ad.m")

    data = loadmat(oracle_path, squeeze_me=True, struct_as_record=False)

    # 1. 2D compressible oil-water five-spot
    G = compute_geometry(cart_grid([10, 10, 1], [100.0, 100.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
        c=[1e-5 / barsa, 2e-5 / barsa],
        c_r=1e-6 / barsa,
        p_ref=100.0 * barsa,
    )
    W = vertical_well(
        None, G, rock, 0, 0, [0], well_type="rate", val=20.0 * (meter ** 3) / day,
        radius=0.1, comp_i=[1.0, 0.0], name="I1"
    )
    W = vertical_well(
        W, G, rock, 9, 9, [0], well_type="bhp", val=100.0 * barsa,
        radius=0.1, comp_i=[0.0, 1.0], name="P1"
    )
    st0 = init_state(G, W, 150.0 * barsa, [0.2, 0.8])
    model = TwoPhaseOilWaterModel(G, rock, fluid)
    schedule = simple_schedule([10.0 * day] * 5, W=W)
    ws, states, rep = simulate_schedule_ad(st0, model, schedule)
    assert not rep["Failure"]

    np.testing.assert_allclose(model.operators.T, data["T_op"], rtol=1e-13)
    np.testing.assert_allclose(states[0].pressure, data["p_step1"], rtol=1e-6)
    np.testing.assert_allclose(states[0].s, data["s_step1"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(states[4].pressure, data["p_step5"], rtol=1e-6)
    np.testing.assert_allclose(states[4].s, data["s_step5"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose([w.qWs for w in ws[4]], data["qWs_step5"], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose([w.qOs for w in ws[4]], data["qOs_step5"], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose([w.pressure for w in ws[4]], data["bhp_step5"], rtol=1e-6)

    # 2. 1D compressible gravity column
    gravity("reset", "on")
    Gv = compute_geometry(cart_grid([1, 1, 10], [10.0, 10.0, 100.0]))
    rv = make_rock(Gv, 100.0 * milli * darcy, 0.2)
    fv = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
        c=[1e-4 / barsa, 2e-4 / barsa],
        p_ref=100.0 * barsa,
    )
    bcv = pside(None, Gv, "Top", 100.0 * barsa, sat=[1.0, 0.0])
    st0_v = init_state(Gv, None, 100.0 * barsa, [1.0, 0.0])
    mv = TwoPhaseOilWaterModel(Gv, rv, fv)
    sv = simple_schedule([100.0 * day], bc=bcv)
    _, states_v, rep_v = simulate_schedule_ad(st0_v, mv, sv)
    assert not rep_v["Failure"]
    np.testing.assert_allclose(states_v[0].pressure, data["p_grav"], rtol=1e-6)
