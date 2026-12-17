"""Unit and physics tests for Steps 8-10: pymrst.incomp (fluid, TPFA, transport)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pymrst.core.bc import fluxside, pside
from pymrst.core.geometry import compute_geometry
from pymrst.core.grid import cart_grid
from pymrst.core.rock import make_rock, pore_volume
from pymrst.core.state import init_res_sol, init_state
from pymrst.core.trans import compute_trans
from pymrst.core.well import vertical_well
from pymrst.incomp.fluid import (
    get_incomp_props,
    init_corey_fluid,
    init_simple_fluid,
    init_single_fluid,
)
from pymrst.incomp.tpfa import incomp_tpfa
from pymrst.incomp.transport import (
    explicit_transport,
    implicit_transport,
    twophase_jacobian,
)
from pymrst.units import barsa, centi, darcy, day, gravity, kilogram, meter, milli, poise


@pytest.fixture(autouse=True)
def _reset_gravity():
    gravity("reset")
    yield
    gravity("reset")


def test_incomp_fluids_and_relperm_derivatives() -> None:
    f1 = init_single_fluid(mu=1.0 * centi * poise, rho=1000.0)
    mu1, rho1 = f1.properties()
    assert mu1[0] == pytest.approx(1e-3)
    assert rho1[0] == pytest.approx(1000.0)
    kr1, dkr1 = f1.relperm(np.ones((4, 1)), derivs=True)
    np.testing.assert_allclose(kr1, 1.0)
    np.testing.assert_allclose(dkr1, 0.0)

    eps = 1e-7
    sw = np.linspace(0.25, 0.75, 11)
    s_mat = np.column_stack([sw, 1.0 - sw])
    for fluid in (
        init_simple_fluid(mu=[1.0 * centi * poise, 5.0 * centi * poise], rho=[1000.0, 800.0], n=[2.0, 3.0]),
        init_corey_fluid(
            mu=[1.0 * centi * poise, 5.0 * centi * poise],
            rho=[1000.0, 800.0],
            n=[2.0, 2.5],
            sr=[0.15, 0.2],
            kwm=[0.8, 0.9],
        ),
    ):
        kr, dkr = fluid.relperm(s_mat, derivs=True)
        kr_p = fluid.relperm(np.column_stack([sw + eps, 1.0 - sw - eps]))
        kr_m = fluid.relperm(np.column_stack([sw - eps, 1.0 - sw + eps]))
        # Note dkr[:, 3] = d(krO)/d(sO) = -d(krO)/d(sW)
        np.testing.assert_allclose(dkr[:, 0], (kr_p[:, 0] - kr_m[:, 0]) / (2.0 * eps), rtol=1e-6)
        np.testing.assert_allclose(-dkr[:, 3], (kr_p[:, 1] - kr_m[:, 1]) / (2.0 * eps), rtol=1e-6)


def test_incomp_tpfa_1d_analytical_darcy_and_hydrostatic() -> None:
    # 1. Analytical 1D Darcy linear pressure drop
    G = compute_geometry(cart_grid([20, 1, 1], [100.0, 10.0, 10.0]))
    k = 100.0 * milli * darcy
    rock = make_rock(G, k, 0.2)
    T = compute_trans(G, rock)
    mu = 2.0 * centi * poise
    fluid = init_single_fluid(mu=mu, rho=1000.0)

    pL, pR = 200.0 * barsa, 100.0 * barsa
    bc = pside(None, G, "West", pL)
    bc = pside(bc, G, "East", pR)
    state = init_res_sol(G, 150.0 * barsa)
    sol = incomp_tpfa(state, G, T, fluid, bc=bc)

    # Exact linear pressure p(x) = pL - (pL - pR) * x / 100
    x_c = G.cells.centroids[:, 0]
    p_exact = pL - (pL - pR) * x_c / 100.0
    np.testing.assert_allclose(sol.pressure, p_exact, rtol=1e-12)

    # Exact Darcy flux q = A * (k / mu) * (pL - pR) / L
    q_exact = (10.0 * 10.0) * (k / mu) * (pL - pR) / 100.0
    x_faces = sol.flux[:21]  # first 21 faces are X-faces
    np.testing.assert_allclose(x_faces, q_exact, rtol=1e-12)
    # Caller's state must not be mutated
    np.testing.assert_allclose(state.pressure, 150.0 * barsa)

    # 2. 1D vertical hydrostatic gravity equilibrium (no flow)
    gravity("reset", "on")
    G_v = compute_geometry(cart_grid([1, 1, 10], [10.0, 10.0, 100.0]))
    rock_v = make_rock(G_v, 100.0 * milli * darcy, 0.2)
    T_v = compute_trans(G_v, rock_v)
    rho_val = 1000.0 * kilogram / (meter ** 3)
    fluid_v = init_single_fluid(mu=1.0 * centi * poise, rho=rho_val)
    p_top = 100.0 * barsa
    bc_v = pside(None, G_v, "Top", p_top)
    sol_v = incomp_tpfa(init_res_sol(G_v, p_top), G_v, T_v, fluid_v, bc=bc_v)

    g_mag = float(np.linalg.norm(gravity()))
    p_hydro = p_top + rho_val * g_mag * G_v.cells.centroids[:, 2]
    np.testing.assert_allclose(sol_v.pressure, p_hydro, rtol=1e-12)
    np.testing.assert_allclose(sol_v.flux, 0.0, atol=1e-14)


def test_incomp_tpfa_wells_schur_and_pure_neumann() -> None:
    G = compute_geometry(cart_grid([8, 8, 1], [80.0, 80.0, 10.0]))
    rock = make_rock(G, [200.0 * milli * darcy, 50.0 * milli * darcy, 10.0 * milli * darcy], 0.25)
    T = compute_trans(G, rock)
    fluid = init_simple_fluid(mu=[1.0 * centi * poise, 4.0 * centi * poise], rho=[1000.0, 800.0], n=[2.0, 2.0])

    # Case A: rate injector + bhp producer, compare full solve vs Schur reduce=True
    W_mix = vertical_well(None, G, rock, 0, 0, well_type="rate", val=50.0 * (meter ** 3) / day, comp_i=[1.0, 0.0])
    W_mix = vertical_well(W_mix, G, rock, 7, 7, well_type="bhp", val=100.0 * barsa, comp_i=[0.0, 1.0])
    st0 = init_state(G, W_mix, 100.0 * barsa, [0.2, 0.8])

    sol_full = incomp_tpfa(st0, G, T, fluid, wells=W_mix, reduce=False)
    sol_red = incomp_tpfa(st0, G, T, fluid, wells=W_mix, reduce=True)
    np.testing.assert_allclose(sol_full.pressure, sol_red.pressure, rtol=1e-12)
    np.testing.assert_allclose(sol_full.flux, sol_red.flux, rtol=1e-12)
    # Global mass balance across wells
    q_total = sum(float(np.sum(ws.flux)) for ws in sol_full.well_sol)
    assert abs(q_total) < 1e-13

    # Case B: Pure Neumann / rate-only wells (must pin reference pressure without singular matrix)
    W_rate = vertical_well(None, G, rock, 0, 0, well_type="rate", val=20.0 * (meter ** 3) / day, comp_i=[1.0, 0.0])
    W_rate = vertical_well(W_rate, G, rock, 7, 7, well_type="rate", val=-20.0 * (meter ** 3) / day, comp_i=[0.0, 1.0])
    st_rate = init_state(G, W_rate, 100.0 * barsa, [0.2, 0.8])
    sol_rate = incomp_tpfa(st_rate, G, T, fluid, wells=W_rate)
    assert np.all(np.isfinite(sol_rate.pressure))
    assert float(np.sum(sol_rate.well_sol[0].flux)) == pytest.approx(20.0 * (meter ** 3) / day, rel=1e-12)
    assert float(np.sum(sol_rate.well_sol[1].flux)) == pytest.approx(-20.0 * (meter ** 3) / day, rel=1e-12)


def test_twophase_jacobian_finite_difference() -> None:
    rng = np.random.RandomState(123)
    for use_grav in (False, True):
        gravity("reset")
        if use_grav:
            gravity("on", "z", 9.80665)
        G = compute_geometry(cart_grid([4, 1, 5], [40.0, 10.0, 50.0]))
        rock = make_rock(G, 100.0 * milli * darcy, 0.2)
        T = compute_trans(G, rock)
        fluid = init_simple_fluid(
            mu=[1.0 * centi * poise, 3.0 * centi * poise],
            rho=[1000.0, 700.0],
            n=[2.0, 2.0],
        )
        bc = fluxside(None, G, "West", 5.0 * (meter ** 3) / day, sat=[1.0, 0.0])
        bc = pside(bc, G, "East", 100.0 * barsa, sat=[0.0, 1.0])

        s0 = np.clip(0.2 + 0.6 * rng.rand(G.cells.num), 0.1, 0.9)
        state = init_res_sol(G, 100.0 * barsa, np.column_stack([s0, 1.0 - s0]))
        state = incomp_tpfa(state, G, T, fluid, bc=bc)

        F, Jac, _, _ = twophase_jacobian(G, state, rock, fluid, bc=bc)
        dt = 10.0 * day
        state_pert = state.copy()
        state_pert.s[:, 0] = np.clip(s0 + 0.05 * rng.randn(G.cells.num), 0.05, 0.95)
        state_pert.s[:, 1] = 1.0 - state_pert.s[:, 0]

        J_ana = Jac(state_pert, state, dt).toarray()
        eps = 1e-7
        J_num = np.zeros_like(J_ana)
        for j in range(G.cells.num):
            sp = state_pert.copy()
            sm = state_pert.copy()
            sp.s[j, 0] += eps
            sp.s[j, 1] = 1.0 - sp.s[j, 0]
            sm.s[j, 0] -= eps
            sm.s[j, 1] = 1.0 - sm.s[j, 0]
            J_num[:, j] = (F(sp, state, dt) - F(sm, state, dt)) / (2.0 * eps)

        np.testing.assert_allclose(J_ana, J_num, rtol=1e-5, atol=1e-7)


def test_buckley_leverett_1d_and_gravity_segregation() -> None:
    # 1. 1D Buckley-Leverett waterflooding (implicit vs explicit + exact mass conservation)
    G = compute_geometry(cart_grid([50, 1, 1], [100.0, 10.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    T = compute_trans(G, rock)
    fluid = init_simple_fluid(mu=[1.0 * centi * poise, 4.0 * centi * poise], rho=[1000.0, 800.0], n=[2.0, 2.0])

    q_inj = 2.0 * (meter ** 3) / day
    bc = fluxside(None, G, "West", q_inj, sat=[1.0, 0.0])
    bc = pside(bc, G, "East", 100.0 * barsa, sat=[0.0, 1.0])

    state0 = init_res_sol(G, 100.0 * barsa, [0.0, 1.0])
    state_p = incomp_tpfa(state0, G, T, fluid, bc=bc)
    pv = pore_volume(G, rock)

    # Inject 0.25 PV in 25 substeps (before analytical & numerical breakthrough)
    n_sub = 25
    t_total = 0.25 * float(np.sum(pv)) / q_inj
    dt_sub = t_total / n_sub
    st_imp = state_p.copy()
    for _ in range(n_sub):
        st_imp, rep = implicit_transport(
            st_imp, G, dt_sub, rock, fluid, bc=bc, return_report=True
        )
        assert rep.success

    assert np.all((st_imp.s[:, 0] >= 0.0) & (st_imp.s[:, 0] <= 1.0))
    np.testing.assert_allclose(st_imp.s[:, 0] + st_imp.s[:, 1], 1.0, atol=1e-14)
    # Exact water mass balance before breakthrough (taking any tiny outlet flux into account)
    _, kr_imp, mu_imp = get_incomp_props(st_imp, fluid)
    mob_imp = kr_imp / mu_imp
    assert float(mob_imp[-1, 0] / np.sum(mob_imp[-1])) < 1e-6
    water_in_domain = float(np.sum(pv * st_imp.s[:, 0]))
    assert water_in_domain == pytest.approx(q_inj * t_total, rel=1e-6)
    # Monotonically decreasing saturation profile from inlet to outlet
    assert np.all(np.diff(st_imp.s[:, 0]) <= 1e-10)

    # Explicit transport with CFL sub-stepping agrees on front and mass balance
    st_exp = explicit_transport(state_p, G, t_total, rock, fluid, bc=bc)
    assert float(np.sum(pv * st_exp.s[:, 0])) == pytest.approx(q_inj * t_total, rel=1e-9)
    assert np.linalg.norm(st_exp.s[:, 0] - st_imp.s[:, 0]) / np.sqrt(G.cells.num) < 0.05

    # 2. 1D vertical gravity segregation in closed column
    gravity("reset", "on")
    G_col = compute_geometry(cart_grid([1, 1, 20], [10.0, 10.0, 20.0]))
    rock_col = make_rock(G_col, 200.0 * milli * darcy, 0.2)
    fluid_col = init_simple_fluid(
        mu=[1.0 * centi * poise, 2.0 * centi * poise],
        rho=[1000.0, 600.0],
        n=[2.0, 2.0],
    )
    s_init = np.zeros((20, 2), dtype=float)
    s_init[:10, 0] = 1.0  # heavy water on top
    s_init[10:, 0] = 0.0  # light oil on bottom
    s_init[:, 1] = 1.0 - s_init[:, 0]
    st_col = init_res_sol(G_col, 100.0 * barsa, s_init)
    pv_col = pore_volume(G_col, rock_col)
    init_water = float(np.sum(pv_col * st_col.s[:, 0]))

    st_seg = implicit_transport(st_col, G_col, 600.0 * day, rock_col, fluid_col)
    final_water = float(np.sum(pv_col * st_seg.s[:, 0]))
    assert final_water == pytest.approx(init_water, rel=1e-11)
    # Heavy water must migrate from top half to bottom half
    assert float(np.mean(st_seg.s[10:, 0])) > float(np.mean(st_seg.s[:10, 0]))


def test_quarter_fivespot_2d_sequential_simulation() -> None:
    G = compute_geometry(cart_grid([12, 12, 1], [120.0, 120.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    T = compute_trans(G, rock)
    fluid = init_simple_fluid(
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
    )

    pv = pore_volume(G, rock)
    total_pv = float(np.sum(pv))
    inj_rate = 0.5 * total_pv / (100.0 * day)

    W = vertical_well(None, G, rock, 0, 0, well_type="rate", val=inj_rate, comp_i=[1.0, 0.0], name="INJ")
    W = vertical_well(W, G, rock, 11, 11, well_type="bhp", val=100.0 * barsa, comp_i=[0.0, 1.0], name="PROD")

    state = init_state(G, W, 100.0 * barsa, [0.0, 1.0])
    dt = 10.0 * day
    cum_inj_w = 0.0
    cum_prod_w = 0.0
    wcuts = []

    for _ in range(15):
        state = incomp_tpfa(state, G, T, fluid, wells=W)
        state = implicit_transport(state, G, dt, rock, fluid, wells=W)

        _, kr, mu = get_incomp_props(state, fluid)
        mob = kr / mu
        fw = mob[:, 0] / np.sum(mob, axis=1)

        q_inj_w = float(np.sum(state.well_sol[0].flux)) * 1.0
        q_prod_tot = -float(np.sum(state.well_sol[1].flux))
        prod_cell = int(W[1].cells[0])
        fw_prod = float(fw[prod_cell])
        cum_inj_w += q_inj_w * dt
        cum_prod_w += q_prod_tot * fw_prod * dt
        wcuts.append(fw_prod)

    water_in_res = float(np.sum(pv * state.s[:, 0]))
    # Global mass balance: water remaining = injected - produced
    assert water_in_res == pytest.approx(cum_inj_w - cum_prod_w, rel=1e-6)
    assert wcuts[0] < 0.05
    assert wcuts[-1] > wcuts[0]


def test_optional_matlab_oracle_step8_10() -> None:
    oracle_path = Path(__file__).parent / "oracle" / "step8_10_oracle.mat"
    if not oracle_path.exists():
        pytest.skip("step8_10_oracle.mat not generated yet; run export_step8_10_incomp.m")

    data = loadmat(oracle_path, squeeze_me=True, struct_as_record=False)
    G = compute_geometry(cart_grid([10, 10, 1], [100.0, 100.0, 10.0]))
    rock = make_rock(G, 100.0 * milli * darcy, 0.2)
    T = compute_trans(G, rock)
    fluid = init_simple_fluid(
        mu=[1.0 * centi * poise, 5.0 * centi * poise],
        rho=[1000.0, 800.0],
        n=[2.0, 2.0],
    )
    W = vertical_well(None, G, rock, 0, 0, [0], well_type="rate", val=0.01, radius=0.1, comp_i=[1.0, 0.0], name="I1")
    W = vertical_well(W, G, rock, 9, 9, [0], well_type="bhp", val=100.0 * barsa, radius=0.1, comp_i=[0.0, 1.0], name="P1")
    st0 = init_state(G, W, 100.0 * barsa, [0.2, 0.8])

    st_p = incomp_tpfa(st0, G, T, fluid, wells=W)
    st_imp = implicit_transport(st_p, G, 50.0 * day, rock, fluid, wells=W)

    np.testing.assert_allclose(st_p.pressure, data["state_p"].pressure, rtol=1e-10)
    np.testing.assert_allclose(st_p.flux, data["state_p"].flux, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(st_imp.s, data["state_imp"].s, rtol=1e-7, atol=1e-8)
