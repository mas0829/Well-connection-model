"""Integration tests for Phase 1 joint GPSNet calibration (robust HM + relperm adjoints)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

import pymrst.opt as popt
from pymrst.ad import (
    ADIFluid,
    Control,
    Schedule,
    SimulationSetup,
    StepSpec,
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
)
from pymrst.ad.adjoint import _copy_well
from pymrst.core import (
    cart_grid,
    compute_geometry,
    make_rock,
    vertical_well,
)
from pymrst.io import init_deck_adi_fluid
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    CalibrationResult,
    CoreyRelPerm,
    EGG_15_EDGES,
    FastOilWaterAdapter,
    GPSNetCalibrator,
    ObservedWellData,
    RelPermSpec,
    RobustHistoryMatchObjective,
    SWOFEndpointScaler,
    TikhonovPrior,
    calibrate_gpsnet,
    fast_simulate_schedule_ad,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def _make_egg_like_swof_fluid(*, cr: float = 5.0e-9, with_pcow: bool = False) -> ADIFluid:
    """Construct a standalone Egg-like SWOF ADIFluid (with optional cR and pcOW)."""
    swof_raw = np.array(
        [
            [0.10, 0.000000, 0.80000, 1.0 * barsa if with_pcow else 0.0],
            [0.20, 0.000000, 0.80000, 0.8 * barsa if with_pcow else 0.0],
            [0.25, 0.000273, 0.58082, 0.6 * barsa if with_pcow else 0.0],
            [0.35, 0.007374, 0.28010, 0.4 * barsa if with_pcow else 0.0],
            [0.45, 0.034138, 0.11473, 0.22 * barsa if with_pcow else 0.0],
            [0.55, 0.093673, 0.03630, 0.10 * barsa if with_pcow else 0.0],
            [0.65, 0.199090, 0.00717, 0.04 * barsa if with_pcow else 0.0],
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


def _make_egg15_synthetic_gpsnet(
    fluid: ADIFluid,
    *,
    nc: int = 5,
    n_steps: int = 24,
    dt_days: float = 40.0,
) -> Tuple[GPSNet, SimulationSetup]:
    """Build a lightweight 12-well EGG_15_EDGES GPSNet setup matching Egg topology."""
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([8, 8, 1], [600.0, 600.0, 24.0]))
        rock = make_rock(G, 180.0 * milli * darcy, 0.22)
        model_ref = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64)
        )

        # 8 injectors (0..7) and 4 producers (8..11) matching EGG_15_EDGES
        inj_coords = [(0, 1), (0, 5), (2, 0), (3, 3), (3, 7), (5, 0), (7, 2), (7, 6)]
        prod_coords = [(2, 2), (2, 5), (5, 2), (5, 5)]

        W: List[Any] = []
        for idx, (ix, iy) in enumerate(inj_coords):
            rate = (75.0 + 5.0 * (idx % 3)) / day
            W = vertical_well(
                W,
                G,
                rock,
                ix,
                iy,
                well_type="rate",
                val=rate,
                name=f"INJECT{idx + 1}",
                comp_i=[1.0, 0.0],
                sign=1,
                lims={"rate": rate, "bhp": 450.0 * barsa},
            )
        for idx, (ix, iy) in enumerate(prod_coords):
            bhp_v = (385.0 + 2.0 * idx) * barsa
            W = vertical_well(
                W,
                G,
                rock,
                ix,
                iy,
                well_type="bhp",
                val=bhp_v,
                name=f"PROD{idx + 1}",
                comp_i=[0.0, 1.0],
                sign=-1,
                lims={"bhp": bhp_v},
            )

        Wnw = [_copy_well(w) for w in W]
        for wc, w in zip(Wnw, W):
            wc.cells = w.cells[-1:].copy()

        ntwrk = Network(Wnw, G, edges=EGG_15_EDGES)
        gpsnet = GPSNet(
            model_ref,
            ntwrk,
            W,
            nc=int(nc),
            p0=400.0 * barsa,
            s0=[0.18, 0.82],
            grav_vec=np.zeros(3, dtype=np.float64),
        )
        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        sched = simple_schedule(dts, W=W)
        setup = gpsnet_simulation_setup(gpsnet, sched)
        setup.model.tol_cnv = 1e-9
        setup.model.tol_mb = 1e-11
        setup.model.tol_well = 1e-11

    return gpsnet, setup


def test_opt_init_exports_all_phase1_symbols() -> None:
    expected = (
        "ObservedWellData",
        "RobustHistoryMatchObjective",
        "TikhonovPrior",
        "CANONICAL_RELPERM_PARAMS",
        "DEFAULT_RELPERM_BOX_LIMS",
        "DEFAULT_RELPERM_VALUES",
        "RelPermSpec",
        "SWOFEndpointScaler",
        "CoreyRelPerm",
        "build_parameterized_fluid",
        "CalibrationResult",
        "GPSNetCalibrator",
        "calibrate_gpsnet",
    )
    for name in expected:
        assert hasattr(popt, name), f"Missing export {name!r} in pymrst.opt"
        assert name in popt.__all__, f"{name!r} missing from pymrst.opt.__all__"


@pytest.mark.parametrize("mode", ["swof", "corey"])
def test_joint_calibrator_fd_gradient_swof_and_corey(mode: str) -> None:
    if mode == "swof":
        base_fluid = _make_egg_like_swof_fluid(cr=5.0e-9, with_pcow=True)
        rp_spec: RelPermSpec = SWOFEndpointScaler(
            base_fluid,
            active_params=("swcr", "sowcr", "krw", "kro"),
            scaling={"krw": "log", "kro": "log"},
        )
    else:
        base_fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[1.0 * centi * poise, 2.5 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 850.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            s_min=[0.12, 0.14],
            c=[1e-5 / barsa, 2e-5 / barsa],
            p_ref=400.0 * barsa,
            c_r=1e-5 / barsa,
        )
        rp_spec = CoreyRelPerm(
            base_fluid,
            active_params=("swcr", "sowcr", "krw", "kro", "nw", "no"),
        )

    gpsnet, setup = _make_egg15_synthetic_gpsnet(
        base_fluid, nc=4, n_steps=6, dt_days=30.0
    )

    # Generate synthetic observations using perturbed parameters
    adp_obs = FastOilWaterAdapter(setup.model)
    _, obs_states, rep_obs = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp_obs
    )
    assert not rep_obs["Failure"]

    obs_data = ObservedWellData.from_states(obs_states, derive_fw=True)
    # Inject a few NaNs to verify NaN-masked joint gradient parity too
    obs_data.qWs[1, 8] = np.nan
    obs_data.qOs[2, 9] = np.nan
    obs_data.bhp[3, 0] = np.nan
    obs_data.fw[4, 10] = np.nan

    obj = RobustHistoryMatchObjective(
        obs_data,
        fw_weight=15.0,
        loss_type="huber",
        huber_delta=0.8,
        normalization="valid_time_weighted",
    )

    calibrator = GPSNetCalibrator(
        gpsnet,
        setup,
        obj,
        relperm_spec=rp_spec,
        base_fluid=base_fluid,
        prior_weights={
            "porevolume": 0.05,
            "conntrans": 0.02,
            "transmissibility": 0.03,
            "relperm": 0.04,
        },
        obj_scale=0.5,
    )

    rng = np.random.RandomState(101 if mode == "swof" else 202)
    p_test = np.clip(
        calibrator.get_initial_pvec() + 0.06 * rng.randn(calibrator.n_params),
        0.08,
        0.92,
    )
    # Also test a shifted relperm point inside box bounds
    sl_kr = calibrator.group_slices["relperm"]
    p_test[sl_kr] = np.linspace(0.25, 0.72, sl_kr.stop - sl_kr.start)

    val0, grad_adj = calibrator.evaluate_objective_and_grad(p_test)
    assert np.isfinite(val0) and np.all(np.isfinite(grad_adj))

    # Central finite difference across representative indices from each group
    # (and all relperm parameters)
    check_indices: List[int] = []
    for gname in ("porevolume", "conntrans", "transmissibility"):
        sl = calibrator.group_slices[gname]
        check_indices.extend([sl.start, (sl.start + sl.stop) // 2, sl.stop - 1])
    check_indices.extend(range(sl_kr.start, sl_kr.stop))

    eps = 1e-6
    for idx in check_indices:
        pp = p_test.copy()
        pm = p_test.copy()
        pp[idx] += eps
        pm[idx] -= eps
        fp, _ = calibrator.evaluate_objective_and_grad(pp)
        fm, _ = calibrator.evaluate_objective_and_grad(pm)
        fd = (fp - fm) / (2.0 * eps)
        g_a = float(grad_adj[idx])
        denom = max(abs(fd), abs(g_a), 1.0)
        abs_err = abs(g_a - fd)
        rel_err = abs_err / max(abs(fd), 1e-12)
        assert abs_err <= 1e-8 or rel_err <= 1e-4, (
            f"Mode={mode}, idx={idx}: adj={g_a:.8e}, fd={fd:.8e}, "
            f"rel_err={rel_err:.3e}, abs_err={abs_err:.3e}"
        )


def test_dirty_data_synthetic_egg15_twin_huber_fw_tikhonov_beats_l2() -> None:
    base_fluid = _make_egg_like_swof_fluid(cr=5.0e-9, with_pcow=False)
    gpsnet, setup_init = _make_egg15_synthetic_gpsnet(
        base_fluid, nc=5, n_steps=20, dt_days=45.0
    )

    # Create perturbed ground-truth (pv, WI, T) inside box bounds
    rng = np.random.RandomState(2026)
    dummy_obj = RobustHistoryMatchObjective(
        ObservedWellData.from_arrays(
            qWs=np.zeros((20, 12)),
            qOs=np.zeros((20, 12)),
            bhp=np.full((20, 12), 400.0 * barsa),
            well_signs=[int(w.sign) for w in setup_init.schedule.control[0].W],
        )
    )
    helper_cal = GPSNetCalibrator(gpsnet, setup_init, dummy_obj)
    p_init = helper_cal.get_initial_pvec()
    # Perturb p_true smoothly within [0.15, 0.85]
    delta_true = np.clip(0.14 * rng.randn(p_init.size), -0.25, 0.25)
    p_true = np.clip(p_init + delta_true, 0.12, 0.88)

    setup_true, _ = helper_cal.apply_pvec_to_setup(p_true)
    adp_true = FastOilWaterAdapter(setup_true.model)
    _, states_true, rep_true = fast_simulate_schedule_ad(
        setup_true.state0, setup_true.model, setup_true.schedule, adapter=adp_true
    )
    assert not rep_true["Failure"]

    obs_clean = ObservedWellData.from_states(states_true, derive_fw=True)

    # Inject dirty observations:
    # 1) Gaussian noise
    # 2) ~8% large outlier spikes (5x-10x scale)
    # 3) ~20% random NaNs across well/step/quantity
    qws_d = obs_clean.qWs.copy()
    qos_d = obs_clean.qOs.copy()
    bhp_d = obs_clean.bhp.copy()
    fw_d = obs_clean.fw.copy()

    n_steps, nw = qws_d.shape
    prod_mask = obs_clean.signs < 0

    # Gaussian noise
    qw_scale = max(float(np.std(qws_d)), 1e-6)
    qo_scale = max(float(np.std(qos_d[:, prod_mask])), 1e-6)
    qws_d += 0.02 * qw_scale * rng.randn(n_steps, nw)
    qos_d[:, prod_mask] += 0.02 * qo_scale * rng.randn(n_steps, int(np.sum(prod_mask)))
    bhp_d += 0.4 * barsa * rng.randn(n_steps, nw)
    fw_valid = np.isfinite(fw_d)
    fw_d[fw_valid] = np.clip(
        fw_d[fw_valid] + 0.01 * rng.randn(int(np.sum(fw_valid))), 0.0, 1.0
    )

    # Outlier spikes (~8% of entries, 5x-10x scale)
    for arr, scale_ref in (
        (qws_d, np.maximum(np.abs(obs_clean.qWs), 1e-5)),
        (qos_d, np.maximum(np.abs(obs_clean.qOs), 1e-5)),
        (bhp_d, np.full((n_steps, nw), 15.0 * barsa)),
    ):
        spike_mask = rng.rand(n_steps, nw) < 0.08
        if arr is qos_d:
            spike_mask[:, ~prod_mask] = False
        mult_s = rng.uniform(5.0, 10.0, size=(n_steps, nw)) * rng.choice(
            [-1.0, 1.0], size=(n_steps, nw)
        )
        arr[spike_mask] += mult_s[spike_mask] * scale_ref[spike_mask]

    spike_fw = fw_valid & (rng.rand(n_steps, nw) < 0.08)
    fw_d[spike_fw] = np.clip(
        fw_d[spike_fw] + rng.choice([-0.45, 0.45], size=int(np.sum(spike_fw))),
        0.0,
        1.0,
    )

    # 20% random NaN missingness across well/step/quantity
    qws_d[rng.rand(n_steps, nw) < 0.20] = np.nan
    qos_d[rng.rand(n_steps, nw) < 0.20] = np.nan
    bhp_d[rng.rand(n_steps, nw) < 0.20] = np.nan
    fw_d[rng.rand(n_steps, nw) < 0.20] = np.nan

    obs_dirty = ObservedWellData.from_arrays(
        qWs=qws_d,
        qOs=qos_d,
        bhp=bhp_d,
        fw=fw_d,
        well_status=obs_clean.status,
        well_signs=obs_clean.signs,
        well_names=obs_clean.well_names,
    )

    # Compute fixed inner weights from clean scale so both objectives share residual units
    ww = 1.0 / max(float(np.mean(np.abs(obs_clean.qWs))), 1e-12)
    wo = 1.0 / max(float(np.mean(np.abs(obs_clean.qOs[:, prod_mask]))), 1e-12)
    wp = 1.0 / (25.0 * barsa)

    # 1) Plain L2 matching (without Huber, without fw, without Tikhonov)
    obj_l2 = RobustHistoryMatchObjective(
        obs_dirty,
        water_rate_weight=ww,
        oil_rate_weight=wo,
        bhp_weight=wp,
        fw_weight=0.0,
        loss_type="l2",
    )
    res_l2 = calibrate_gpsnet(
        gpsnet,
        setup_init,
        objective=obj_l2,
        prior_weights=0.0,
        maxiter=35,
        maxfun=60,
    )
    assert res_l2.success

    # 2) Robust Huber + fw + Tikhonov matching
    obj_rob = RobustHistoryMatchObjective(
        obs_dirty,
        water_rate_weight=ww,
        oil_rate_weight=wo,
        bhp_weight=wp,
        fw_weight=15.0,
        loss_type="huber",
        huber_delta=0.5,
    )
    res_rob = calibrate_gpsnet(
        gpsnet,
        setup_init,
        objective=obj_rob,
        prior_weights=2e-3,
        maxiter=35,
        maxfun=60,
    )
    assert res_rob.success

    # Evaluate on CLEAN held-out ground-truth trajectories
    clean_eval_obj = RobustHistoryMatchObjective(
        obs_clean,
        water_rate_weight=ww,
        oil_rate_weight=wo,
        bhp_weight=wp,
        fw_weight=0.0,
        loss_type="l2",
    )
    clean_misfit_l2 = clean_eval_obj.evaluate(res_l2.opt_states, setup_init.schedule)
    clean_misfit_rob = clean_eval_obj.evaluate(res_rob.opt_states, setup_init.schedule)

    # Clean producer fw RMSE
    obs_l2_sim = ObservedWellData.from_states(res_l2.opt_states, derive_fw=True)
    obs_rob_sim = ObservedWellData.from_states(res_rob.opt_states, derive_fw=True)
    valid_fw_clean = np.isfinite(obs_clean.fw) & prod_mask[None, :]
    fw_rmse_l2 = float(
        np.sqrt(np.mean((obs_l2_sim.fw[valid_fw_clean] - obs_clean.fw[valid_fw_clean]) ** 2))
    )
    fw_rmse_rob = float(
        np.sqrt(np.mean((obs_rob_sim.fw[valid_fw_clean] - obs_clean.fw[valid_fw_clean]) ** 2))
    )

    # Parameter recovery error in scaled [0, 1] space
    param_err_l2 = float(np.linalg.norm(res_l2.opt_pvec - p_true))
    param_err_rob = float(np.linalg.norm(res_rob.opt_pvec - p_true))

    assert clean_misfit_rob < clean_misfit_l2, (
        f"Expected robust clean mismatch ({clean_misfit_rob:.4e}) < L2 ({clean_misfit_l2:.4e})"
    )
    assert fw_rmse_rob < fw_rmse_l2, (
        f"Expected robust fw RMSE ({fw_rmse_rob:.4e}) < L2 ({fw_rmse_l2:.4e})"
    )
    assert param_err_rob < param_err_l2, (
        f"Expected robust param error ({param_err_rob:.4e}) < L2 ({param_err_l2:.4e})"
    )


@pytest.mark.parametrize("mode", ["swof", "corey_4p", "corey_exp"])
def test_relperm_endpoint_synthetic_egg15_twin_recovery(mode: str) -> None:
    if mode == "swof":
        base_fluid = _make_egg_like_swof_fluid(cr=5.0e-9, with_pcow=False)
        rp_spec: RelPermSpec = SWOFEndpointScaler(
            base_fluid,
            active_params=("swcr", "sowcr", "krw", "kro"),
        )
        rp_true = np.array([0.12, 0.10, 0.55, 0.95], dtype=np.float64)
        rp_init = np.array([0.26, 0.22, 0.95, 0.60], dtype=np.float64)
        n_steps, dt_days = 35, 80.0
    elif mode == "corey_4p":
        base_fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[1.0 * centi * poise, 2.5 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 850.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            s_min=[0.15, 0.15],
            c=[1e-5 / barsa, 2e-5 / barsa],
            p_ref=400.0 * barsa,
            c_r=1e-5 / barsa,
        )
        rp_spec = CoreyRelPerm(
            base_fluid,
            active_params=("swcr", "sowcr", "krw", "kro"),
        )
        rp_true = np.array([0.10, 0.10, 0.55, 0.95], dtype=np.float64)
        rp_init = np.array([0.24, 0.22, 0.95, 0.55], dtype=np.float64)
        n_steps, dt_days = 35, 80.0
    else:
        base_fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[1.0 * centi * poise, 2.5 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 850.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            s_min=[0.15, 0.15],
            c=[1e-5 / barsa, 2e-5 / barsa],
            p_ref=400.0 * barsa,
            c_r=1e-5 / barsa,
        )
        rp_spec = CoreyRelPerm(
            base_fluid,
            active_params=("nw", "no"),
            defaults={"swcr": 0.15, "sowcr": 0.15, "krw": 0.80, "kro": 0.85},
        )
        rp_true = np.array([2.8, 1.7], dtype=np.float64)
        rp_init = np.array([1.4, 3.2], dtype=np.float64)
        n_steps, dt_days = 25, 100.0

    gpsnet, setup_init = _make_egg15_synthetic_gpsnet(
        base_fluid, nc=5, n_steps=n_steps, dt_days=dt_days
    )
    # Scale injection rates so waterflood sweeps the full mobile saturation window (~2 PV)
    for ctrl in setup_init.schedule.control:
        if ctrl.W:
            for w in ctrl.W:
                if w.sign > 0:
                    w.val *= 6.0
                    if w.lims and "rate" in w.lims:
                        w.lims["rate"] *= 6.0

    dummy_obj = RobustHistoryMatchObjective(
        ObservedWellData.from_arrays(
            qWs=np.zeros((n_steps, 12)),
            qOs=np.zeros((n_steps, 12)),
            bhp=np.full((n_steps, 12), 400.0 * barsa),
            well_signs=[int(w.sign) for w in setup_init.schedule.control[0].W],
        )
    )
    helper_cal = GPSNetCalibrator(
        gpsnet,
        setup_init,
        dummy_obj,
        relperm_spec=rp_spec,
        base_fluid=base_fluid,
        init_relperm_vals=rp_init,
        pv_relative_limits=(0.4, 2.5),
        wi_relative_limits=(0.4, 2.5),
        t_relative_limits=(0.4, 2.5),
    )

    rng = np.random.RandomState(42)
    p_init = helper_cal.get_initial_pvec()
    p_true = p_init.copy()
    for gname in ("porevolume", "conntrans", "transmissibility"):
        sl = helper_cal.group_slices[gname]
        p_true[sl] = np.clip(p_init[sl] + 0.05 * rng.randn(sl.stop - sl.start), 0.1, 0.9)
    sl_kr = helper_cal.group_slices["relperm"]
    p_true[sl_kr] = rp_spec.scale(rp_true)

    setup_true, _ = helper_cal.apply_pvec_to_setup(p_true)
    adp_true = FastOilWaterAdapter(setup_true.model)
    _, states_true, rep_true = fast_simulate_schedule_ad(
        setup_true.state0, setup_true.model, setup_true.schedule, adapter=adp_true
    )
    assert not rep_true["Failure"]

    obs_true = ObservedWellData.from_states(states_true, derive_fw=True)
    obj = RobustHistoryMatchObjective(
        obs_true,
        fw_weight=10.0,
        loss_type="l2",
    )

    st_i, _ = helper_cal.apply_pvec_to_setup(p_init)
    _, sts_i, _ = fast_simulate_schedule_ad(
        st_i.state0, st_i.model, st_i.schedule
    )
    m0 = obj.evaluate(sts_i, st_i.schedule)

    # Light structural prior breaks the multiplicative (c*kr, T/c, WI/c) Darcy gauge
    res = calibrate_gpsnet(
        gpsnet,
        setup_init,
        objective=obj,
        relperm_spec=rp_spec,
        base_fluid=base_fluid,
        init_relperm_vals=rp_init,
        pv_relative_limits=(0.4, 2.5),
        wi_relative_limits=(0.4, 2.5),
        t_relative_limits=(0.4, 2.5),
        prior_weights={
            "porevolume": 0.15,
            "conntrans": 0.15,
            "transmissibility": 0.15,
            "relperm": 0.0,
        },
        obj_scale=m0,
        maxiter=60 if mode == "corey_exp" else 100,
        maxfun=90 if mode == "corey_exp" else 150,
    )

    assert res.success
    assert res.data_rel_drop_pct > 80.0, (
        f"Mode={mode}: expected > 80% data mismatch drop, got {res.data_rel_drop_pct:.2f}%"
    )

    err_kr_init = float(np.linalg.norm(p_init[sl_kr] - p_true[sl_kr]))
    err_kr_opt = float(np.linalg.norm(res.opt_pvec[sl_kr] - p_true[sl_kr]))
    kr_err_red = 100.0 * (err_kr_init - err_kr_opt) / max(err_kr_init, 1e-12)
    assert kr_err_red > 50.0, (
        f"Mode={mode}: expected > 50% relperm parameter error reduction, got {kr_err_red:.2f}% "
        f"(init_err={err_kr_init:.4f}, opt_err={err_kr_opt:.4f})"
    )


def test_calibrator_line_search_failure_fallback() -> None:
    base_fluid = _make_egg_like_swof_fluid(cr=5.0e-9, with_pcow=False)
    gpsnet, setup_init = _make_egg15_synthetic_gpsnet(
        base_fluid, nc=4, n_steps=5, dt_days=25.0
    )
    # Perturb model so obs differs from init and L-BFGS-B takes >1 evaluations
    setup_obs = setup_init.copy()
    setup_obs.model.operators.T *= 1.5
    adp = FastOilWaterAdapter(setup_obs.model)
    _, obs_states, _ = fast_simulate_schedule_ad(
        setup_obs.state0, setup_obs.model, setup_obs.schedule, adapter=adp
    )
    obs = ObservedWellData.from_states(obs_states, derive_fw=True)
    obj = RobustHistoryMatchObjective(obs, loss_type="l2")

    calibrator = GPSNetCalibrator(
        gpsnet, setup_init, obj, abort_on_failure=True
    )

    orig_eval = calibrator.evaluate_objective_and_grad
    call_counter = [0]

    def _flaky_eval(pvec: Any, *, return_details: bool = False) -> Any:
        call_counter[0] += 1
        if call_counter[0] == 2:
            raise RuntimeError("Simulated line-search nonlinear failure")
        return orig_eval(pvec, return_details=return_details)

    calibrator.evaluate_objective_and_grad = _flaky_eval  # type: ignore
    res = calibrator.run(maxiter=10, maxfun=20)
    assert call_counter[0] >= 2
    assert res.line_search_aborted is True
    assert np.isfinite(res.misfit_opt)
    assert len(res.opt_states) == 5
    assert not res.opt_report["Failure"]
