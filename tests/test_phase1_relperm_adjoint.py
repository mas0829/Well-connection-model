"""Tests for Phase 1 R2: relative permeability parameterization and joint discrete adjoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from pymrst.ad import (
    ADIFluid,
    ModelParameter,
    TwoPhaseOilWaterModel,
    add_parameter,
    ad_interp1d,
    init_simple_adi_fluid,
    init_variables_adi,
    simple_schedule,
    simulate_schedule_ad,
)
from pymrst.core import (
    BC,
    cart_grid,
    compute_geometry,
    init_state,
    make_rock,
    vertical_well,
)
from pymrst.io import init_deck_adi_fluid, read_eclipse_deck, convert_deck_units
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt.fast_oilwater import (
    FastOilWaterAdapter,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
)
from pymrst.opt.relperm import (
    CoreyRelPerm,
    RelPermSpec,
    SWOFEndpointScaler,
    build_parameterized_fluid,
)
from pymrst.units import barsa, darcy, day, milli

EGG_DECK_PATH = Path(r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA")


def _load_egg_fluid() -> ADIFluid:
    if not EGG_DECK_PATH.is_file():
        pytest.skip("Egg dataset not available locally")
    deck_si = convert_deck_units(read_eclipse_deck(EGG_DECK_PATH))
    return init_deck_adi_fluid(deck_si)


def _make_egg_like_swof_fluid(*, cr: float = 5.0e-9, with_pcow: bool = True) -> ADIFluid:
    """Construct a standalone Egg-like SWOF ADIFluid (with optional cR > 0 and pcOW)."""
    swof_raw = np.array(
        [
            [0.10, 0.000000, 0.80000, 1.2 * barsa if with_pcow else 0.0],
            [0.20, 0.000000, 0.80000, 0.9 * barsa if with_pcow else 0.0],
            [0.25, 0.000273, 0.58082, 0.7 * barsa if with_pcow else 0.0],
            [0.35, 0.007374, 0.28010, 0.45 * barsa if with_pcow else 0.0],
            [0.45, 0.034138, 0.11473, 0.25 * barsa if with_pcow else 0.0],
            [0.55, 0.093673, 0.03630, 0.12 * barsa if with_pcow else 0.0],
            [0.65, 0.199090, 0.00717, 0.05 * barsa if with_pcow else 0.0],
            [0.75, 0.363500, 0.00045, 0.01 * barsa if with_pcow else 0.0],
            [0.85, 0.600000, 0.00000, 0.0],
            [0.90, 0.749390, 0.00000, 0.0],
        ],
        dtype=np.float64,
    )
    deck = {
        "RUNSPEC": {"WATER": True, "OIL": True},
        "PROPS": {
            "DENSITY": np.array([[900.0, 1000.0, 1.0]], dtype=np.float64),
            "PVCDO": np.array([[400.0 * barsa, 1.0, 1.0e-5 / barsa, 5.0e-3, 0.0]], dtype=np.float64),
            "PVTW": np.array([[400.0 * barsa, 1.0, 1.0e-5 / barsa, 1.0e-3, 0.0]], dtype=np.float64),
            "ROCK": np.array([[400.0 * barsa, cr]], dtype=np.float64),
            "SWOF": [swof_raw],
        },
    }
    return init_deck_adi_fluid(deck)


def _make_mini_gpsnet(
    fluid: ADIFluid, *, n_steps: int = 8, dt_days: float = 20.0
) -> Tuple[GPSNet, Any]:
    G = compute_geometry(cart_grid([6, 6, 1], [300.0, 300.0, 15.0]))
    rock = make_rock(G, 180.0 * milli * darcy, 0.25)
    model_true = TwoPhaseOilWaterModel(
        G, rock, fluid, tol_cnv=1e-9, tol_mb=1e-11, tol_well=1e-11
    )
    W = vertical_well(
        [],
        G,
        rock,
        0,
        0,
        well_type="rate",
        val=60.0 / day,
        name="INJ1",
        comp_i=[1.0, 0.0],
        sign=1,
        lims={"rate": 60.0 / day, "bhp": 450.0 * barsa},
    )
    W = vertical_well(
        W,
        G,
        rock,
        0,
        5,
        well_type="rate",
        val=45.0 / day,
        name="INJ2",
        comp_i=[1.0, 0.0],
        sign=1,
        lims={"rate": 45.0 / day, "bhp": 450.0 * barsa},
    )
    W = vertical_well(
        W,
        G,
        rock,
        5,
        0,
        well_type="bhp",
        val=340.0 * barsa,
        name="PROD1",
        comp_i=[0.0, 1.0],
        sign=-1,
        lims={"bhp": 340.0 * barsa},
    )
    W = vertical_well(
        W,
        G,
        rock,
        5,
        5,
        well_type="bhp",
        val=330.0 * barsa,
        name="PROD2",
        comp_i=[0.0, 1.0],
        sign=-1,
        lims={"bhp": 330.0 * barsa},
    )
    edges = np.array([[0, 2], [0, 3], [1, 2], [1, 3]], dtype=np.intp)
    net = Network(W, G, edges=edges)
    gpsnet = GPSNet(
        model_true,
        net,
        W,
        nc=8,
        p0=380.0 * barsa,
        s0=[0.22, 0.78],
        grav_vec=np.zeros(3, dtype=np.float64),
    )
    gpsnet.model.tol_cnv = 1e-10
    gpsnet.model.tol_mb = 1e-11
    gpsnet.model.tol_well = 1e-11

    edge_t_mult = [3.5, 1.5, 0.9, 2.2]
    edge_pv_mult = [0.6, 1.3, 1.1, 0.8]
    for e in range(4):
        gpsnet.model.operators.T[gpsnet.graph.face_ix[e]] *= edge_t_mult[e]
        gpsnet.model.operators.pv[gpsnet.graph.cell_ix[e]] *= edge_pv_mult[e]

    dts = np.full(n_steps, dt_days * day, dtype=np.float64)
    sched = simple_schedule(dts, W=W)
    setup = gpsnet_simulation_setup(gpsnet, sched)
    return gpsnet, setup


def test_egg_swof_baseline_exact_parity() -> None:
    base_fluid = _load_egg_fluid()
    scaler = SWOFEndpointScaler(base_fluid)

    assert scaler.swcr0 == pytest.approx(0.20, abs=1e-15)
    assert scaler.swu0 == pytest.approx(0.90, abs=1e-15)
    assert scaler.krw_max0 == pytest.approx(0.74939, abs=1e-15)
    assert scaler.sowcr0 == pytest.approx(0.15, abs=1e-15)
    assert scaler.som0 == pytest.approx(0.80, abs=1e-15)
    assert scaler.kro_max0 == pytest.approx(0.80, abs=1e-15)

    p_fluid = build_parameterized_fluid(base_fluid, scaler.get_defaults(), spec=scaler)
    sw_grid = np.linspace(0.0, 1.0, 1001)
    so_grid = 1.0 - sw_grid

    krw_ref = base_fluid.krW(sw_grid)
    kro_ref = base_fluid.krOW(so_grid)
    krw_par = p_fluid.krW(sw_grid)
    kro_par = p_fluid.krO(so_grid)
    krow_par = p_fluid.krOW(so_grid)

    assert np.max(np.abs(krw_par - krw_ref)) < 1e-14
    assert np.max(np.abs(kro_par - kro_ref)) < 1e-14
    assert np.max(np.abs(krow_par - kro_ref)) < 1e-14

    # Check vectorized evaluator & ADI Jacobian parity too
    krw_vec, dkrw_vec, kro_vec, dkro_vec = scaler.eval_kr_and_state_derivs(
        sw_grid, scaler.get_defaults()
    )
    assert np.max(np.abs(krw_vec - krw_ref)) < 1e-14
    assert np.max(np.abs(kro_vec - kro_ref)) < 1e-14

    sw_interior = np.array([0.05, 0.15, 0.27, 0.42, 0.63, 0.78, 0.87, 0.95])
    (sw_ad,) = init_variables_adi(sw_interior)
    krw_ad_ref = base_fluid.krW(sw_ad)
    krw_ad_par = p_fluid.krW(sw_ad)
    assert np.max(np.abs(krw_ad_par.val - krw_ad_ref.val)) < 1e-14
    assert np.max(np.abs(krw_ad_par.jac[0].diagonal() - krw_ad_ref.jac[0].diagonal())) < 1e-13
    assert np.max(np.abs(dkrw_vec[[50, 150, 270, 420, 630, 780, 870, 950]] - krw_ad_ref.jac[0].diagonal())) < 1e-13

    (so_ad,) = init_variables_adi(1.0 - sw_interior)
    kro_ad_ref = base_fluid.krOW(so_ad)
    kro_ad_par = p_fluid.krO(so_ad)
    assert np.max(np.abs(kro_ad_par.val - kro_ad_ref.val)) < 1e-14
    assert np.max(np.abs(kro_ad_par.jac[0].diagonal() - kro_ad_ref.jac[0].diagonal())) < 1e-13


def test_relperm_non_mutating_validation_scaling_and_adi_singularity_guard() -> None:
    base_fluid = _make_egg_like_swof_fluid(cr=5.0e-9, with_pcow=True)
    orig_spec_copy = dict(base_fluid.spec)
    orig_krpts_w = base_fluid.krPts["w"].copy()
    sw_probe = np.linspace(0.0, 1.0, 51)
    orig_krw_vals = base_fluid.krW(sw_probe).copy()
    orig_krow_vals = base_fluid.krOW(1.0 - sw_probe).copy()

    # Canonical ordering regardless of caller order
    spec = SWOFEndpointScaler(
        base_fluid,
        active_params=("no", "kro", "swcr", "nw", "krw", "sowcr"),
        scaling={"krw": "log", "kro": "log"},
    )
    assert spec.active_params == ("swcr", "sowcr", "krw", "kro", "nw", "no")
    assert spec.n_param == 6

    vals_pert = np.array([0.16, 0.12, 0.65, 0.90, 1.35, 1.60], dtype=np.float64)
    new_fluid = spec.build_fluid(base_fluid, vals_pert)
    assert new_fluid is not base_fluid
    assert new_fluid.krO is new_fluid.krOW
    assert new_fluid.spec["kind"] == "relperm_param"

    # Base fluid must be completely untouched
    assert base_fluid.spec["kind"] == orig_spec_copy["kind"]
    assert np.array_equal(base_fluid.krPts["w"], orig_krpts_w)
    assert np.array_equal(base_fluid.krW(sw_probe), orig_krw_vals)
    assert np.array_equal(base_fluid.krOW(1.0 - sw_probe), orig_krow_vals)

    # Zero-saturation ADI power singularity guard (both SWOF & Corey, including sW <= swcr)
    sw_test = np.array([0.0, 0.05, 0.16, 0.25, 0.50, 0.88, 0.95, 1.0], dtype=np.float64)
    (sw_ad,) = init_variables_adi(sw_test)
    (so_ad,) = init_variables_adi(1.0 - sw_test)
    kw_ad = new_fluid.krW(sw_ad)
    ko_ad = new_fluid.krO(so_ad)
    assert np.all(np.isfinite(kw_ad.val))
    assert np.all(np.isfinite(kw_ad.jac[0].toarray()))
    assert np.all(np.isfinite(ko_ad.val))
    assert np.all(np.isfinite(ko_ad.jac[0].toarray()))

    corey_spec = CoreyRelPerm(
        active_params=("swcr", "sowcr", "krw", "kro", "nw", "no"),
        scaling={"krw": "log", "kro": "log"},
    )
    c_vals = np.array([0.18, 0.16, 0.72, 0.88, 1.0, 2.3], dtype=np.float64)
    c_fluid = corey_spec.build_fluid(base_fluid, c_vals)
    ckw_ad = c_fluid.krW(sw_ad)
    cko_ad = c_fluid.krO(so_ad)
    assert np.all(np.isfinite(ckw_ad.val))
    assert np.all(np.isfinite(ckw_ad.jac[0].toarray()))
    assert np.all(np.isfinite(cko_ad.val))
    assert np.all(np.isfinite(cko_ad.jac[0].toarray()))

    # Scale / unscale / scale_gradient FD consistency
    for sp, v_phys in ((spec, vals_pert), (corey_spec, c_vals)):
        pvec = sp.scale(v_phys)
        assert np.allclose(sp.unscale(pvec), v_phys, rtol=1e-12, atol=1e-14)
        g_phys = np.array([1.2, -0.7, 0.5, -1.1, 0.3, -0.4], dtype=np.float64)
        g_scaled = sp.scale_gradient(g_phys, v_phys)
        eps = 1e-6
        for idx in range(sp.n_param):
            dp = np.zeros(sp.n_param)
            dp[idx] = eps
            d_unscale = (sp.unscale(pvec + dp)[idx] - sp.unscale(pvec - dp)[idx]) / (2.0 * eps)
            assert np.isclose(g_scaled[idx], g_phys[idx] * d_unscale, rtol=1e-6, atol=1e-10)

    # Validation checks
    with pytest.raises(ValueError):
        RelPermSpec(mode="corey", active_params=("swcr", "swcr"))
    with pytest.raises(ValueError):
        RelPermSpec(mode="corey", active_params=("invalid_param",))
    with pytest.raises(ValueError):
        RelPermSpec(mode="corey", box_lims={"swcr": (0.02, 0.50), "sowcr": (0.02, 0.50)})
    # Narrower SWOF table where swu0=0.80, sowcr0=0.10 -> swu0 + sowcr0 = 0.90 -> swcr_max=0.45, sowcr_max=0.42 gives window 0.03 < 0.05
    narrow_deck = {
        "RUNSPEC": {"WATER": True, "OIL": True},
        "PROPS": {
            "DENSITY": np.array([[900.0, 1000.0, 1.0]], dtype=np.float64),
            "PVCDO": np.array([[400.0 * barsa, 1.0, 1.0e-5 / barsa, 5.0e-3, 0.0]], dtype=np.float64),
            "PVTW": np.array([[400.0 * barsa, 1.0, 1.0e-5 / barsa, 1.0e-3, 0.0]], dtype=np.float64),
            "SWOF": [
                np.array(
                    [
                        [0.10, 0.00, 0.80, 0.0],
                        [0.20, 0.00, 0.80, 0.0],
                        [0.50, 0.25, 0.25, 0.0],
                        [0.80, 0.70, 0.03, 0.0],
                        [0.90, 0.70, 0.00, 0.0],
                    ],
                    dtype=np.float64,
                )
            ],
        },
    }
    narrow_fluid = init_deck_adi_fluid(narrow_deck)
    with pytest.raises(ValueError):
        SWOFEndpointScaler(narrow_fluid, box_lims={"swcr": (0.02, 0.45), "sowcr": (0.02, 0.42)})
    with pytest.raises(ValueError):
        CoreyRelPerm(box_lims={"nw": (0.8, 4.0)})
    with pytest.raises(ValueError):
        SWOFEndpointScaler(base_fluid, active_params=("swcr", "nw"), box_lims={"nw": (0.9, 3.0)})


@pytest.mark.parametrize("mode", ["swof", "corey"])
def test_relperm_analytic_state_and_param_derivatives_vs_fd(mode: str) -> None:
    base_fluid = _make_egg_like_swof_fluid(cr=5.0e-9, with_pcow=False)
    if mode == "swof":
        spec = SWOFEndpointScaler(
            base_fluid,
            active_params=("swcr", "sowcr", "krw", "kro", "nw", "no"),
        )
        vals = np.array([0.16, 0.13, 0.68, 0.85, 1.35, 1.45], dtype=np.float64)
    else:
        spec = CoreyRelPerm(
            active_params=("swcr", "sowcr", "krw", "kro", "nw", "no"),
        )
        vals = np.array([0.16, 0.13, 0.68, 0.85, 2.20, 2.50], dtype=np.float64)

    sw = np.array([0.08, 0.22, 0.32, 0.48, 0.62, 0.77, 0.88, 0.95], dtype=np.float64)
    krw, dkrw_ds, kro, dkro_ds = spec.eval_kr_and_state_derivs(sw, vals)
    krw2, kro2, dkrw_dth, dkro_dth = spec.eval_kr_and_param_derivs(sw, vals)
    assert np.allclose(krw, krw2, atol=1e-15)
    assert np.allclose(kro, kro2, atol=1e-15)

    eps = 1e-6
    kw_p, _, ko_p, _ = spec.eval_kr_and_state_derivs(sw + eps, vals)
    kw_m, _, ko_m, _ = spec.eval_kr_and_state_derivs(sw - eps, vals)
    assert np.allclose(dkrw_ds, (kw_p - kw_m) / (2.0 * eps), rtol=1e-5, atol=1e-8)
    assert np.allclose(dkro_ds, -(ko_p - ko_m) / (2.0 * eps), rtol=1e-5, atol=1e-8)

    for j in range(spec.n_param):
        vp = vals.copy()
        vm = vals.copy()
        vp[j] += eps
        vm[j] -= eps
        kw_jp, _, ko_jp, _ = spec.eval_kr_and_state_derivs(sw, vp)
        kw_jm, _, ko_jm, _ = spec.eval_kr_and_state_derivs(sw, vm)
        fd_w = (kw_jp - kw_jm) / (2.0 * eps)
        fd_o = (ko_jp - ko_jm) / (2.0 * eps)
        assert np.allclose(dkrw_dth[:, j], fd_w, rtol=1e-5, atol=1e-8)
        assert np.allclose(dkro_dth[:, j], fd_o, rtol=1e-5, atol=1e-8)


def test_base_spec_none_fallback_and_forward_parity() -> None:
    # Build a custom ADIFluid with spec=None
    custom_fluid = ADIFluid(
        phases="WO",
        rhoWS=1010.0,
        rhoOS=830.0,
        bW=lambda p: 1.0 + 4.0e-9 * (p - 300.0 * barsa),
        bO=lambda p: 1.0 + 1.2e-8 * (p - 300.0 * barsa),
        muW=lambda p: p * 0.0 + 0.9e-3,
        muO=lambda p: p * 0.0 + 2.8e-3,
        krW=lambda s: np.clip(s, 0.0, 1.0) ** 2,
        krO=lambda s: np.clip(s, 0.0, 1.0) ** 2,
        krOW=lambda s: np.clip(s, 0.0, 1.0) ** 2,
        pcOW=lambda s: 0.4 * barsa * ((1.0 - s) ** 2),
        pvMultR=lambda p: 1.0 + 3.0e-9 * (p - 300.0 * barsa),
        pRef=300.0 * barsa,
        spec=None,
    )
    corey_spec = CoreyRelPerm(active_params=("swcr", "sowcr", "krw", "kro", "nw", "no"))
    vals = np.array([0.14, 0.15, 0.78, 0.92, 1.8, 2.3], dtype=np.float64)
    p_fluid = corey_spec.build_fluid(custom_fluid, vals)
    assert p_fluid.spec["base_spec"] is None

    _, setup = _make_mini_gpsnet(p_fluid, n_steps=5, dt_days=15.0)
    adp = FastOilWaterAdapter(setup.model)

    dt = float(setup.schedule.step.val[0])
    forces = setup.schedule.control[0].to_forces()
    prob, _ = setup.model.get_equations(setup.state0, setup.state0, dt, forces, iteration=0)
    r_ref, J_ref = prob.assemble()
    r_fast, J_fast, _, _ = adp.assemble_dense(setup.state0, setup.state0, dt, forces, iteration=0)
    assert np.allclose(r_fast, r_ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(J_fast, J_ref.toarray(), rtol=1e-11, atol=1e-12)

    _, st_ref, rep_ref = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    _, st_fast, rep_fast = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp
    )
    assert not rep_ref["Failure"]
    assert not rep_fast["Failure"]
    for sr, sf in zip(st_ref, st_fast):
        assert np.allclose(sf.pressure, sr.pressure, rtol=1e-11, atol=1e-7)
        assert np.allclose(sf.s, sr.s, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("mode", ["swof", "corey"])
def test_joint_pv_wi_t_relperm_adjoint_vs_central_fd(mode: str) -> None:
    base_fluid = _make_egg_like_swof_fluid(cr=6.0e-9, with_pcow=True)
    if mode == "swof":
        rp_spec = SWOFEndpointScaler(
            base_fluid,
            active_params=("swcr", "sowcr", "krw", "kro", "nw", "no"),
            scaling={"krw": "log", "kro": "log"},
        )
        theta_kr0 = np.array([0.17, 0.13, 0.70, 0.85, 1.35, 1.55], dtype=np.float64)
    else:
        rp_spec = CoreyRelPerm(
            base_fluid,
            active_params=("swcr", "sowcr", "krw", "kro", "nw", "no"),
            scaling={"krw": "log", "kro": "log"},
        )
        theta_kr0 = np.array([0.16, 0.14, 0.72, 0.88, 2.15, 2.45], dtype=np.float64)

    fluid0 = rp_spec.build_fluid(base_fluid, theta_kr0)
    gpsnet, setup = _make_mini_gpsnet(fluid0, n_steps=8, dt_days=20.0)

    # Verify FastOilWaterAdapter forward parity against TwoPhaseOilWaterModel
    adp0 = FastOilWaterAdapter(setup.model)
    _, st_std, rep_std = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    _, st_fast, rep_fast = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp0
    )
    assert not rep_std["Failure"]
    assert not rep_fast["Failure"]
    for ss, sf in zip(st_std, st_fast):
        assert np.allclose(sf.pressure, ss.pressure, rtol=1e-11, atol=1e-7)
        assert np.allclose(sf.s, ss.s, rtol=1e-11, atol=1e-11)

    # Generate synthetic target observations at slightly perturbed parameters
    rng = np.random.RandomState(123)
    target_fluid = rp_spec.build_fluid(
        base_fluid, theta_kr0 * np.array([1.08, 0.90, 0.88, 1.07, 1.12, 0.92])
    )
    setup_obs = setup.copy()
    setup_obs.model.fluid = target_fluid
    setup_obs.model.operators.pv *= 1.15
    setup_obs.model.operators.T *= 0.85
    _, st_obs, rep_obs = fast_simulate_schedule_ad(
        setup_obs.state0, setup_obs.model, setup_obs.schedule
    )
    assert not rep_obs["Failure"]

    n_steps = len(st_obs)
    nw = len(st_obs[0].well_sol)
    nc = setup.model.G.cells.num

    qws_obs = np.array([[ws.qWs for ws in st.well_sol] for st in st_obs], dtype=np.float64)
    qos_obs = np.array([[ws.qOs for ws in st.well_sol] for st in st_obs], dtype=np.float64)
    bhp_obs = np.array([[ws.pressure for ws in st.well_sol] for st in st_obs], dtype=np.float64)

    w_qw = day / 50.0
    w_qo = day / 50.0
    w_bhp = 1.0 / (25.0 * barsa)

    def _eval_two_objectives(states: Any) -> np.ndarray:
        j0 = 0.0
        j1 = 0.0
        for s_idx, st in enumerate(states):
            dt = float(setup.schedule.step.val[s_idx])
            for k, ws in enumerate(st.well_sol):
                if not ws.status:
                    continue
                dqw = w_qw * (ws.qWs - qws_obs[s_idx, k])
                dqo = w_qo * (ws.qOs - qos_obs[s_idx, k])
                dbhp = w_bhp * (ws.pressure - bhp_obs[s_idx, k])
                j0 += dt * (dqw * dqw + dqo * dqo + dbhp * dbhp)
                if ws.sign < 0:
                    j1 += dt * ((-ws.qOs) * 80.0 - (-ws.qWs) * 15.0)
                else:
                    j1 -= dt * (ws.qWs * 5.0)
        return np.array([j0, j1], dtype=np.float64)

    def _rhs_builder(step: int, state: Any, dt: float, wells: Any) -> np.ndarray:
        R = np.zeros((2 * nc + 3 * nw, 2), dtype=np.float64)
        for k, ws in enumerate(state.well_sol):
            if not ws.status:
                continue
            dqw = w_qw * (ws.qWs - qws_obs[step, k])
            dqo = w_qo * (ws.qOs - qos_obs[step, k])
            dbhp = w_bhp * (ws.pressure - bhp_obs[step, k])
            R[2 * nc + k, 0] = dt * 2.0 * dqw * w_qw
            R[2 * nc + nw + k, 0] = dt * 2.0 * dqo * w_qo
            R[2 * nc + 2 * nw + k, 0] = dt * 2.0 * dbhp * w_bhp
            if ws.sign < 0:
                R[2 * nc + nw + k, 1] = -dt * 80.0
                R[2 * nc + k, 1] = dt * 15.0
            else:
                R[2 * nc + k, 1] = -dt * 5.0
        return R

    cell_edge, cell_ix = gpsnet.get_mapping("cells")
    face_edge, face_ix = gpsnet.get_mapping("faces")
    params = add_parameter(
        None,
        setup,
        name="porevolume",
        scaling="linear",
        lumping=cell_edge,
        subset=cell_ix,
        relative_limits=(0.1, 5.0),
    )
    params = add_parameter(
        params,
        setup,
        name="conntrans",
        scaling="log",
        relative_limits=(0.05, 10.0),
    )
    params = add_parameter(
        params,
        setup,
        name="transmissibility",
        scaling="log",
        lumping=face_edge,
        subset=face_ix,
        relative_limits=(0.05, 20.0),
    )

    adj = fast_adjoint_multi_rhs(
        setup.state0,
        st_fast,
        setup.model,
        setup.schedule,
        _rhs_builder,
        adapter=adp0,
        compute_edge_trans_grad=True,
        edge_face_ix=gpsnet.graph.face_ix,
        compute_pv_grad=True,
        cell_ix_lumps=gpsnet.graph.cell_ix,
        compute_wi_grad=True,
        compute_kr_grad=True,
        relperm_deriv_fn=rp_spec.make_deriv_fn(theta_kr0),
    )

    pv_edge0 = params[0].get_parameter(setup)
    wi0 = params[1].get_parameter(setup)
    t_edge0 = params[2].get_parameter(setup)

    # 1. Check pv_edge gradients (with active cR > 0!)
    for e in range(len(gpsnet.graph.cell_ix)):
        h = 1e-5 * pv_edge0[e]
        for sgn_dir, s_out in ((1.0, "p"), (-1.0, "m")):
            sc = setup.copy()
            pv_new = pv_edge0.copy()
            pv_new[e] += sgn_dir * h
            params[0].set_parameter(sc, pv_new)
            _, st_dir, _ = fast_simulate_schedule_ad(sc.state0, sc.model, sc.schedule)
            if s_out == "p":
                jp = _eval_two_objectives(st_dir)
            else:
                jm = _eval_two_objectives(st_dir)
        fd_pv = (jp - jm) / (2.0 * h)
        assert np.allclose(adj["dJ_dpv_edge"][e, :], fd_pv, rtol=1e-4, atol=1e-10)

    # 2. Check WI gradients (all wells, checked in log-WI scale since WI ~ 1e-12 SI)
    for k in range(nw):
        h = 1e-4
        sc_p, sc_m = setup.copy(), setup.copy()
        wi_p, wi_m = wi0.copy(), wi0.copy()
        wi_p[k] *= np.exp(h)
        wi_m[k] *= np.exp(-h)
        params[1].set_parameter(sc_p, wi_p)
        params[1].set_parameter(sc_m, wi_m)
        _, st_p, _ = fast_simulate_schedule_ad(sc_p.state0, sc_p.model, sc_p.schedule)
        _, st_m, _ = fast_simulate_schedule_ad(sc_m.state0, sc_m.model, sc_m.schedule)
        fd_lnwi = (_eval_two_objectives(st_p) - _eval_two_objectives(st_m)) / (2.0 * h)
        adj_lnwi = wi0[k] * adj["dJ_dwi_well"][k, :]
        assert np.allclose(adj_lnwi, fd_lnwi, rtol=1e-4, atol=1e-4)

    # 3. Check T_edge gradients (dJ/d(ln T_e))
    for e in range(len(gpsnet.graph.face_ix)):
        h = 1e-5
        sc_p, sc_m = setup.copy(), setup.copy()
        t_p, t_m = t_edge0.copy(), t_edge0.copy()
        t_p[e] *= np.exp(h)
        t_m[e] *= np.exp(-h)
        params[2].set_parameter(sc_p, t_p)
        params[2].set_parameter(sc_m, t_m)
        _, st_p, _ = fast_simulate_schedule_ad(sc_p.state0, sc_p.model, sc_p.schedule)
        _, st_m, _ = fast_simulate_schedule_ad(sc_m.state0, sc_m.model, sc_m.schedule)
        fd_lnt = (_eval_two_objectives(st_p) - _eval_two_objectives(st_m)) / (2.0 * h)
        assert np.allclose(adj["dJ_dlnT_edge"][e, :], fd_lnt, rtol=1e-4, atol=1e-8)

    # 4. Check ALL 6 relperm gradients (swcr, sowcr, krw, kro, nw, no)
    for j, pname in enumerate(rp_spec.active_params):
        h = 1e-6 * max(abs(theta_kr0[j]), 1.0)
        th_p, th_m = theta_kr0.copy(), theta_kr0.copy()
        th_p[j] += h
        th_m[j] -= h
        sc_p, sc_m = setup.copy(), setup.copy()
        sc_p.model.fluid = rp_spec.build_fluid(base_fluid, th_p)
        sc_m.model.fluid = rp_spec.build_fluid(base_fluid, th_m)
        _, st_p, _ = fast_simulate_schedule_ad(sc_p.state0, sc_p.model, sc_p.schedule)
        _, st_m, _ = fast_simulate_schedule_ad(sc_m.state0, sc_m.model, sc_m.schedule)
        fd_kr = (_eval_two_objectives(st_p) - _eval_two_objectives(st_m)) / (2.0 * h)
        assert np.allclose(
            adj["dJ_dtheta_kr"][j, :], fd_kr, rtol=1e-4, atol=1e-8
        ), f"Relperm gradient mismatch for {pname} in mode={mode}"

    # 5. Check scaled relperm gradient in unit-box space
    pvec_kr = rp_spec.scale(theta_kr0)
    g_kr_scaled = rp_spec.scale_gradient(adj["dJ_dtheta_kr"][:, 0], theta_kr0)
    for j, pname in enumerate(rp_spec.active_params):
        h = 1e-6
        pp, pm = pvec_kr.copy(), pvec_kr.copy()
        pp[j] += h
        pm[j] -= h
        sc_p, sc_m = setup.copy(), setup.copy()
        sc_p.model.fluid = rp_spec.build_fluid(base_fluid, rp_spec.unscale(pp))
        sc_m.model.fluid = rp_spec.build_fluid(base_fluid, rp_spec.unscale(pm))
        _, st_p, _ = fast_simulate_schedule_ad(sc_p.state0, sc_p.model, sc_p.schedule)
        _, st_m, _ = fast_simulate_schedule_ad(sc_m.state0, sc_m.model, sc_m.schedule)
        fd_s = (_eval_two_objectives(st_p)[0] - _eval_two_objectives(st_m)[0]) / (2.0 * h)
        assert np.isclose(
            g_kr_scaled[j], fd_s, rtol=1e-4, atol=1e-8
        ), f"Scaled relperm gradient mismatch for {pname} in mode={mode}"


def test_mixed_perforation_wi_and_kr_adjoint_and_bc_guard() -> None:
    """Verify mixed-perforation crossflow wells in compute_wi_grad & compute_kr_grad."""
    G = compute_geometry(cart_grid([3, 1, 2], [30.0, 10.0, 20.0]))
    kx = np.full(G.cells.num, 200.0 * milli * darcy, dtype=np.float64)
    ky = kx.copy()
    kz = np.full(G.cells.num, 0.05 * milli * darcy, dtype=np.float64)
    rock = make_rock(G, np.column_stack([kx, ky, kz]), 0.25)
    base_fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0e-3, 2.5e-3],
        rho=[1000.0, 820.0],
        n=[2.0, 2.0],
        c=[4e-9, 1e-8],
        p_ref=200.0 * barsa,
        c_r=3e-9,
        s_min=[0.1, 0.1],
    )
    rp_spec = CoreyRelPerm(
        base_fluid, active_params=("swcr", "sowcr", "krw", "kro", "nw", "no")
    )
    theta0 = np.array([0.12, 0.12, 0.85, 0.90, 2.1, 2.2], dtype=np.float64)
    fluid = rp_spec.build_fluid(base_fluid, theta0)

    # Create strong vertical pressure gradient in state0 so well 0 has one injecting and one producing perf!
    W = vertical_well(
        [],
        G,
        rock,
        0,
        0,
        [0, 1],
        well_type="bhp",
        val=200.0 * barsa,
        name="CROSS",
        comp_i=[1.0, 0.0],
        sign=-1,
    )
    W = vertical_well(
        W,
        G,
        rock,
        2,
        0,
        [0, 1],
        well_type="bhp",
        val=190.0 * barsa,
        name="PROD",
        comp_i=[0.0, 1.0],
        sign=-1,
    )
    state0 = init_state(G, W, 200.0 * barsa, [0.25, 0.75])
    # Top layer (k=0 -> cells 0,1,2) high pressure, bottom layer (k=1 -> cells 3,4,5) moderately below 200 bar
    # so well 0 is a net producer with one producing perf (k=0) and one injecting perf (k=1)
    state0.pressure[0:3] = 230.0 * barsa
    state0.pressure[3:6] = 185.0 * barsa

    model = TwoPhaseOilWaterModel(
        G,
        rock,
        fluid,
        grav_vec=np.zeros(3, dtype=np.float64),
        tol_cnv=1e-10,
        tol_mb=1e-11,
        tol_well=1e-11,
    )
    sched = simple_schedule([0.05 * day, 0.05 * day], W=W)

    adp = FastOilWaterAdapter(model)
    _, states, rep = fast_simulate_schedule_ad(state0, model, sched, adapter=adp)
    assert not rep["Failure"]

    # Confirm well 0 actually experienced mixed perforations (one perf >0 drawdown, one <0)
    assert (states[0].well_sol[0].flux[0] * states[0].well_sol[0].flux[1]) < 0.0

    nc = G.cells.num
    nw = len(W)

    def _obj(sts: Any) -> float:
        return sum(
            float(sched.step.val[i]) * ((-st.well_sol[1].qOs) * 100.0 - (-st.well_sol[0].qWs) * 10.0)
            for i, st in enumerate(sts)
        )

    def _rhs(step: int, state: Any, dt: float, wells: Any) -> np.ndarray:
        r = np.zeros(2 * nc + 3 * nw, dtype=np.float64)
        r[2 * nc + nw + 1] = -dt * 100.0
        r[2 * nc + 0] = dt * 10.0
        return r

    adj = fast_adjoint_multi_rhs(
        state0,
        states,
        model,
        sched,
        _rhs,
        adapter=adp,
        compute_wi_grad=True,
        compute_kr_grad=True,
        relperm_deriv_fn=rp_spec.make_deriv_fn(theta0),
    )

    # FD on uniform WI[0] (mixed perf well!) in log-WI scale
    wi_orig = W[0].WI.copy()
    h_wi = 1e-4
    from pymrst.ad.adjoint import _copy_schedule

    sched_p = _copy_schedule(sched)
    sched_m = _copy_schedule(sched)
    sched_p.control[0].W[0].WI = wi_orig * np.exp(h_wi)
    sched_m.control[0].W[0].WI = wi_orig * np.exp(-h_wi)
    _, st_p, _ = fast_simulate_schedule_ad(state0, model, sched_p, adapter=adp)
    _, st_m, _ = fast_simulate_schedule_ad(state0, model, sched_m, adapter=adp)
    fd_lnwi0 = (_obj(st_p) - _obj(st_m)) / (2.0 * h_wi)
    adj_lnwi0 = float(np.mean(wi_orig)) * adj["dJ_dwi_well"][0, 0]
    assert np.isclose(adj_lnwi0, fd_lnwi0, rtol=1e-4, atol=1e-4)

    # FD on relperm params (including mixed perf well!)
    for j, pname in enumerate(rp_spec.active_params):
        h = 1e-6 * max(abs(theta0[j]), 1.0)
        tp, tm = theta0.copy(), theta0.copy()
        tp[j] += h
        tm[j] -= h
        mp, mm = model.copy(), model.copy()
        mp.fluid = rp_spec.build_fluid(base_fluid, tp)
        mm.fluid = rp_spec.build_fluid(base_fluid, tm)
        _, st_p, _ = fast_simulate_schedule_ad(state0, mp, sched)
        _, st_m, _ = fast_simulate_schedule_ad(state0, mm, sched)
        fd_j = (_obj(st_p) - _obj(st_m)) / (2.0 * h)
        assert np.isclose(
            adj["dJ_dtheta_kr"][j, 0], fd_j, rtol=1e-4, atol=1e-8
        ), f"Mixed-perf relperm gradient mismatch for {pname}"

    # Verify NotImplementedError when bc or src is present with compute_kr_grad=True
    bndry_face = int(np.flatnonzero(np.any(G.faces.neighbors == -1, axis=1))[0])
    bc = BC(
        face=np.array([bndry_face], dtype=np.intp),
        type=["pressure"],
        value=np.array([200.0 * barsa], dtype=np.float64),
        sat=np.array([[1.0, 0.0]], dtype=np.float64),
    )
    sched_bc = _copy_schedule(sched)
    sched_bc.control[0].bc = bc
    with pytest.raises(NotImplementedError):
        fast_adjoint_multi_rhs(
            state0,
            states,
            model,
            sched_bc,
            _rhs,
            adapter=adp,
            compute_kr_grad=True,
        )


def test_fast_adapter_bc_and_src_forward_and_pv_wi_adjoint() -> None:
    """Verify fast_simulate_schedule_ad & fast_adjoint_multi_rhs work cleanly with bc/src."""
    from pymrst.ad.solver import Control, Schedule, StepSpec
    from pymrst.core import Source, pside

    G = compute_geometry(cart_grid([3, 1, 1], [30.0, 10.0, 10.0]))
    rock = make_rock(G, 120.0 * milli * darcy, 0.25)
    fluid = init_simple_adi_fluid(
        phases="WO",
        mu=[1.0e-3, 3.0e-3],
        rho=[1000.0, 850.0],
        n=[2.0, 2.0],
        c=[4e-9, 1e-8],
        p_ref=300.0 * barsa,
        c_r=3e-9,
    )
    model = TwoPhaseOilWaterModel(
        G,
        rock,
        fluid,
        grav_vec=np.zeros(3, dtype=np.float64),
        tol_cnv=1e-10,
        tol_mb=1e-11,
        tol_well=1e-11,
    )
    state0 = init_state(G, [], 300.0 * barsa, [0.2, 0.8])

    # 1. Pure bc (no wells)
    bc = pside(None, G, "xmin", 320.0 * barsa, sat=[1.0, 0.0])
    bc = pside(bc, G, "xmax", 280.0 * barsa, sat=[0.0, 1.0])
    sched_bc = Schedule(
        control=[Control(W=None, bc=bc)],
        step=StepSpec(
            val=np.array([2.0 * day, 2.0 * day], dtype=np.float64),
            control=np.array([0, 0], dtype=np.intp),
        ),
    )
    adp = FastOilWaterAdapter(model)
    _, st_bc_fast, rep_bc = fast_simulate_schedule_ad(state0, model, sched_bc, adapter=adp)
    _, st_bc_ref, _ = simulate_schedule_ad(state0, model, sched_bc)
    assert not rep_bc["Failure"]
    for sf, sr in zip(st_bc_fast, st_bc_ref):
        assert np.allclose(sf.pressure, sr.pressure, rtol=1e-10, atol=1e-6)
        assert np.allclose(sf.s, sr.s, rtol=1e-10, atol=1e-10)

    # 2. src + well with compute_pv_grad, compute_wi_grad, compute_edge_trans_grad
    W = vertical_well(
        [], G, rock, 2, 0, well_type="bhp", val=285.0 * barsa, name="P1", comp_i=[0.0, 1.0], sign=-1
    )
    src = Source(
        cell=np.array([0], dtype=np.intp),
        rate=np.array([5.0 / day], dtype=np.float64),
        sat=np.array([[1.0, 0.0]], dtype=np.float64),
    )
    sched_src = Schedule(
        control=[Control(W=W, src=src)],
        step=StepSpec(
            val=np.array([2.0 * day, 2.0 * day], dtype=np.float64),
            control=np.array([0, 0], dtype=np.intp),
        ),
    )
    _, st_src, rep_src = fast_simulate_schedule_ad(state0, model, sched_src, adapter=adp)
    assert not rep_src["Failure"]
    nc = G.cells.num

    def _obj_src(sts: Any) -> float:
        return sum(float(sched_src.step.val[i]) * (-st.well_sol[0].qOs) * 100.0 for i, st in enumerate(sts))

    def _rhs_src(step: int, state: Any, dt: float, wells: Any) -> np.ndarray:
        r = np.zeros(2 * nc + 3 * len(wells), dtype=np.float64)
        r[2 * nc + len(wells) + 0] = -dt * 100.0
        return r

    adj_src = fast_adjoint_multi_rhs(
        state0,
        st_src,
        model,
        sched_src,
        _rhs_src,
        adapter=adp,
        compute_edge_trans_grad=True,
        compute_pv_grad=True,
        compute_wi_grad=True,
    )
    # Check pv[1] and ln(WI[0]) vs central FD
    pv_orig = model.operators.pv.copy()
    h_pv = 1e-5 * pv_orig[1]
    mp, mm = model.copy(), model.copy()
    mp.operators.pv[1] = pv_orig[1] + h_pv
    mm.operators.pv[1] = pv_orig[1] - h_pv
    _, stp, _ = fast_simulate_schedule_ad(state0, mp, sched_src)
    _, stm, _ = fast_simulate_schedule_ad(state0, mm, sched_src)
    fd_pv1 = (_obj_src(stp) - _obj_src(stm)) / (2.0 * h_pv)
    assert np.isclose(adj_src["dJ_dpv_cell"][1, 0], fd_pv1, rtol=1e-4, atol=1e-8)

    from pymrst.ad.adjoint import _copy_schedule

    h_wi = 1e-4
    wi_orig = W[0].WI.copy()
    sp, sm = _copy_schedule(sched_src), _copy_schedule(sched_src)
    sp.control[0].W[0].WI = wi_orig * np.exp(h_wi)
    sm.control[0].W[0].WI = wi_orig * np.exp(-h_wi)
    _, stp, _ = fast_simulate_schedule_ad(state0, model, sp, adapter=adp)
    _, stm, _ = fast_simulate_schedule_ad(state0, model, sm, adapter=adp)
    fd_lnwi = (_obj_src(stp) - _obj_src(stm)) / (2.0 * h_wi)
    assert np.isclose(float(wi_orig[0]) * adj_src["dJ_dwi_well"][0, 0], fd_lnwi, rtol=1e-4, atol=1e-6)

