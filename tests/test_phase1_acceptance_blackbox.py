"""Black-box acceptance tests for Phase 1 robust history matching & relperm inversion."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBUST_SCRIPT_PATH = (
    REPO_ROOT / "benchmarks" / "evaluate_egg_gpsnet_robust_relperm_123.py"
)
ROBUST_REPORT_DIR = REPO_ROOT / "reports" / "egg_gpsnet_robust_relperm_123"

BASELINE_CORE_SHA256 = {
    "pymrst/ad/adi.py": "B35FC5EA4B82B335AD60D37DD1CD3F6081284B01EBFC6FDECB39087B3918CA2C",
    "pymrst/ad/adjoint.py": "E93D5A88948F793D5FE81FAE79CB0159C6AB556D01A92688340250C1728BA127",
    "pymrst/ad/fluid.py": "BC09012BAAC91D411A8CDB99AA3527765043B801FC6CB77A8D6D1694CF1FE73E",
    "pymrst/ad/oilwater.py": "28F0BFDF0ECEAC84F9FF6702BBE5CA897965464BA57B0191C6987626728F37EB",
    "pymrst/ad/operators.py": "AC4ACC2938BDB8A16331B8D8FFCCA42CE5162387587FB03ADF6801B01AC67D34",
    "pymrst/ad/solver.py": "1FD0057FC25FFD200C411DF6160A5E8A73F2ECE92304B5A3534ED004FA95E563",
    "pymrst/ad/__init__.py": "F1F9880C75E85A56372265C9C97AC8725BA18A6BEA0F63AB142B349EFD072FD0",
    "pymrst/network/gpsnet.py": "9AF54E5A212F96970A10D58A228F89784444416400574B410F8DF7764618D76C",
    "pymrst/network/network.py": "30F5EE279375B2EC7687C02E15079754ACD2361C8783C1744E253DEB3FA6DD23",
    "pymrst/network/__init__.py": "17386035DD30FBDE366BCB4BD4F611C65B88298B1182EB5F81DFEF1032EE8EB1",
}

EXPECTED_ROBUST_PLOTS = (
    "field_rates_watercut_bhp.png",
    "producers_watercut.png",
    "producers_qo.png",
    "producers_qw.png",
    "dirty_data_stress_comparison.png",
    "calibration_convergence.png",
    "calibrated_parameters_and_relperm.png",
)


def _require_robust_report_dir() -> Path:
    metrics_path = ROBUST_REPORT_DIR / "metrics.json"
    if not metrics_path.exists():
        if os.environ.get("PYMRST_REQUIRE_EGG_REPORT") == "1":
            pytest.fail(
                "PYMRST_REQUIRE_EGG_REPORT=1 is set, but missing: {}".format(
                    metrics_path
                )
            )
        pytest.skip(
            "Robust + relperm 123-step report not yet generated at {} "
            "(set PYMRST_REQUIRE_EGG_REPORT=1 to enforce).".format(ROBUST_REPORT_DIR)
        )
    return ROBUST_REPORT_DIR


def _sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


# ---------------------------------------------------------------------------
# 1. Public API Imports & CLI Contract
# ---------------------------------------------------------------------------


def test_public_opt_phase1_imports() -> None:
    import pymrst.opt as opt
    from pymrst.opt import (
        CalibrationResult,
        CoreyRelPerm,
        GPSNetCalibrator,
        ObservedWellData,
        RelPermSpec,
        RobustHistoryMatchObjective,
        SWOFEndpointScaler,
        TikhonovPrior,
        build_parameterized_fluid,
        calibrate_gpsnet,
    )

    exported = (
        ("ObservedWellData", ObservedWellData),
        ("RobustHistoryMatchObjective", RobustHistoryMatchObjective),
        ("TikhonovPrior", TikhonovPrior),
        ("RelPermSpec", RelPermSpec),
        ("SWOFEndpointScaler", SWOFEndpointScaler),
        ("CoreyRelPerm", CoreyRelPerm),
        ("build_parameterized_fluid", build_parameterized_fluid),
        ("CalibrationResult", CalibrationResult),
        ("GPSNetCalibrator", GPSNetCalibrator),
        ("calibrate_gpsnet", calibrate_gpsnet),
    )
    for name, obj in exported:
        assert getattr(opt, name) is obj
        assert name in opt.__all__


def test_robust_benchmark_cli_help_exits_zero() -> None:
    assert ROBUST_SCRIPT_PATH.exists(), "Missing benchmark script: {}".format(
        ROBUST_SCRIPT_PATH
    )
    proc = subprocess.run(
        [sys.executable, str(ROBUST_SCRIPT_PATH), "--help"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=30,
    )
    assert proc.returncode == 0, "CLI --help failed: {}".format(proc.stderr)
    for flag in (
        "--deck",
        "--ref-npz",
        "--output-dir",
        "--maxiter",
        "--maxfun",
        "--nc",
        "--seed",
    ):
        assert flag in proc.stdout


def test_ten_core_solver_sha256_hashes_unchanged() -> None:
    for rel_path, expected in BASELINE_CORE_SHA256.items():
        fpath = REPO_ROOT / rel_path
        assert fpath.exists(), "Missing protected core file: {}".format(fpath)
        actual = _sha256_upper(fpath)
        assert actual == expected, "SHA-256 mismatch on {}: {} != {}".format(
            rel_path, actual, expected
        )


# ---------------------------------------------------------------------------
# 2. Deliverable Artifacts & Schema Checks (reports/egg_gpsnet_robust_relperm_123)
# ---------------------------------------------------------------------------


def test_robust_report_deliverables_and_plots_exist() -> None:
    rdir = _require_robust_report_dir()
    required_files = (
        rdir / "REPORT.md",
        rdir / "metrics.json",
        rdir / "calibrated_parameters.csv",
        rdir / "calibration_history.csv",
        rdir / "trajectories.npz",
    )
    for fpath in required_files:
        assert fpath.exists(), "Missing deliverable: {}".format(fpath)
        assert fpath.stat().st_size > 0, "Empty deliverable: {}".format(fpath)

    plots_dir = rdir / "plots"
    assert plots_dir.is_dir(), "Missing plots directory: {}".format(plots_dir)
    for pname in EXPECTED_ROBUST_PLOTS:
        ppath = plots_dir / pname
        assert ppath.exists(), "Missing plot: {}".format(ppath)
        assert ppath.stat().st_size > 0, "Empty plot: {}".format(ppath)
        with open(str(ppath), "rb") as f:
            magic = f.read(8)
        assert magic.startswith(b"\x89PNG"), "Invalid PNG header in {}".format(ppath)


def test_robust_metrics_json_schema_and_consistency() -> None:
    rdir = _require_robust_report_dir()
    with open(str(rdir / "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    meta = metrics["meta"]
    assert meta["n_steps"] == 123
    assert meta["total_days"] == pytest.approx(3600.0)
    assert len(meta["well_names"]) == 12
    assert len(meta["inj_names"]) == 8
    assert len(meta["prod_names"]) == 4

    rt = metrics["runtime"]
    assert np.isfinite(rt["total_benchmark_s"]) and 0.0 < rt["total_benchmark_s"] < 300.0
    for k in (
        "t_uncal_fwd_s",
        "t_cal_baseline_s",
        "t_cal_joint_s",
        "t_cal_dirty_l2_s",
        "t_cal_dirty_robust_s",
    ):
        assert np.isfinite(rt[k]) and rt[k] > 0.0

    scenarios = (
        "uncal",
        "baseline_l2",
        "joint_robust_relperm",
        "dirty_l2",
        "dirty_robust",
    )
    for key in scenarios:
        assert metrics["solver_stats"][key]["failure"] is False
        assert metrics["solver_stats"][key]["n_steps"] == 123
        assert metrics["mass_balance"][key]["water_rel_err"] < 1e-6
        assert metrics["mass_balance"][key]["oil_rel_err"] < 1e-6
        assert key in metrics["accuracy"]
        assert "field" in metrics["accuracy"][key]
        assert "per_well" in metrics["accuracy"][key]

    for cal_key in ("baseline_l2", "joint_robust_relperm", "dirty_l2", "dirty_robust"):
        cal = metrics["calibrations"][cal_key]
        assert cal["success"] is True
        assert cal["misfit_opt"] <= cal["misfit_init"]
        assert cal["misfit_recompute_diff"] <= 1e-8 * max(1.0, abs(cal["misfit_opt"]))

    assert metrics["calibrations"]["baseline_l2"]["n_params"] == 42
    assert metrics["calibrations"]["joint_robust_relperm"]["n_params"] == 46
    assert metrics["calibrations"]["dirty_l2"]["n_params"] == 42
    assert metrics["calibrations"]["dirty_robust"]["n_params"] == 46
    assert set(metrics["calibrations"]["joint_robust_relperm"]["opt_relperm_values"].keys()) == {
        "swcr",
        "sowcr",
        "krw",
        "kro",
    }

    dirty = metrics["dirty_data_stress"]
    assert dirty["total_spikes_injected"] > 0
    assert dirty["nan_counts"]["qWs"] > 0
    assert dirty["nan_counts"]["qOs"] > 0
    assert dirty["nan_counts"]["bhp"] > 0
    assert dirty["nan_counts"]["fw_prod"] > 0
    assert dirty["clean_heldout_misfit_robust"] < dirty["clean_heldout_misfit_l2"]
    assert (
        metrics["accuracy"]["dirty_robust"]["field"]["FOPR"]["rmse"]
        < metrics["accuracy"]["dirty_l2"]["field"]["FOPR"]["rmse"]
    )
    assert (
        metrics["accuracy"]["dirty_robust"]["field"]["FWCT"]["rmse"]
        < metrics["accuracy"]["dirty_l2"]["field"]["FWCT"]["rmse"]
    )

    csv_ver = metrics["core_solver_verification"]
    assert csv_ver["all_match"] is True
    assert set(csv_ver["files"].keys()) == set(BASELINE_CORE_SHA256.keys())
    for rel_path, expected in BASELINE_CORE_SHA256.items():
        entry = csv_ver["files"][rel_path]
        assert entry["match"] is True
        assert entry["actual"] == expected


def test_robust_csv_npz_and_report_md_contracts() -> None:
    rdir = _require_robust_report_dir()
    with open(str(rdir / "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # calibrated_parameters.csv: 46 joint parameters (15 pv + 12 wi + 15 T + 4 relperm)
    with open(str(rdir / "calibrated_parameters.csv"), "r", newline="", encoding="utf-8") as f:
        param_rows = list(csv.DictReader(f))
    assert len(param_rows) == 46
    group_counts = {}
    for row in param_rows:
        grp = row["param_group"]
        group_counts[grp] = group_counts.get(grp, 0) + 1
        init_v = float(row["init_value"])
        cal_v = float(row["cal_value"])
        mult = float(row["multiplier"])
        box_lo = float(row["box_lo"])
        box_hi = float(row["box_hi"])
        assert init_v > 0.0 and cal_v > 0.0 and mult > 0.0
        assert mult == pytest.approx(cal_v / init_v, rel=1e-9, abs=1e-12)
        assert box_lo * (1.0 - 1e-6) <= cal_v <= box_hi * (1.0 + 1e-6)
    assert group_counts == {
        "porevolume": 15,
        "conntrans": 12,
        "transmissibility": 15,
        "relperm": 4,
    }

    # calibration_history.csv: all 4 scenarios present and consistent
    with open(str(rdir / "calibration_history.csv"), "r", newline="", encoding="utf-8") as f:
        hist_rows = list(csv.DictReader(f))
    scenarios_seen = set(r["scenario"] for r in hist_rows)
    assert scenarios_seen == {
        "baseline_l2",
        "joint_robust_relperm",
        "dirty_l2",
        "dirty_robust",
    }
    for r in hist_rows:
        assert np.isfinite(float(r["misfit"]))
        assert np.isfinite(float(r["data_misfit"]))
        assert np.isfinite(float(r["reg_loss"]))
        assert np.isfinite(float(r["cumulative_cal_s"]))
    for scen in scenarios_seen:
        evals = [
            float(r["misfit"])
            for r in hist_rows
            if r["scenario"] == scen and r["record_type"] == "eval"
        ]
        assert len(evals) >= 1
        assert metrics["calibrations"][scen]["misfit_opt"] == pytest.approx(
            min(evals), rel=1e-12, abs=1e-12
        )

    # trajectories.npz: shapes and finiteness
    with np.load(str(rdir / "trajectories.npz"), allow_pickle=False) as data:
        assert int(np.asarray(data["n_steps"]).ravel()[0]) == 123
        dt = np.asarray(data["dt"], dtype=np.float64)
        assert dt.shape == (123,)
        assert float(np.sum(dt)) / 86400.0 == pytest.approx(3600.0)
        assert len(data["well_names"]) == 12
        assert len(data["well_signs"]) == 12
        for suffix in ("_ref", "_uncal", "_base", "_joint", "_dirty_l2", "_dirty_rob"):
            for key in ("qWs", "qOs", "bhp"):
                arr = np.asarray(data[key + suffix], dtype=np.float64)
                assert arr.shape == (123, 12)
                assert np.all(np.isfinite(arr))
        assert np.any(np.isnan(data["qWs_dirty_obs"]))
        assert np.any(np.isnan(data["qOs_dirty_obs"]))
        assert np.any(np.isnan(data["bhp_dirty_obs"]))
        assert np.any(np.isnan(data["fw_dirty_obs"]))

    report_text = (rdir / "REPORT.md").read_text(encoding="utf-8")
    assert "Failure=False" in report_text
    assert "True" in report_text
    for pname in EXPECTED_ROBUST_PLOTS:
        assert pname in report_text


# ---------------------------------------------------------------------------
# 3. Black-Box End-to-End Mini-GPSNet Calibration Smoke Test
# ---------------------------------------------------------------------------


def test_blackbox_mini_gpsnet_calibrate_smoke() -> None:
    from pymrst.ad import TwoPhaseOilWaterModel, init_simple_adi_fluid, simple_schedule
    from pymrst.core import cart_grid, compute_geometry, make_rock, vertical_well
    from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
    from pymrst.opt import (
        CalibrationResult,
        CoreyRelPerm,
        ObservedWellData,
        RobustHistoryMatchObjective,
        TikhonovPrior,
        calibrate_gpsnet,
        fast_simulate_schedule_ad,
    )
    from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, poise

    rng = np.random.RandomState(42)

    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([4, 2, 1], [120.0, 60.0, 10.0]))
        rock = make_rock(G, 0.2 * darcy, 0.2)
        base_fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[1.0 * centi * poise, 2.0 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 850.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            s_min=[0.15, 0.15],
            c=[1e-5 / barsa, 2e-5 / barsa],
            p_ref=300.0 * barsa,
        )
        model_ref = TwoPhaseOilWaterModel(
            G, rock, base_fluid, grav_vec=np.zeros(3, dtype=np.float64)
        )

        W = []
        W = vertical_well(
            W,
            G,
            rock,
            0,
            0,
            well_type="rate",
            val=25.0 / day,
            name="INJ1",
            comp_i=[1.0, 0.0],
            sign=1,
            lims={"rate": 25.0 / day, "bhp": 450.0 * barsa},
        )
        W = vertical_well(
            W,
            G,
            rock,
            3,
            0,
            well_type="bhp",
            val=290.0 * barsa,
            name="PROD1",
            comp_i=[0.0, 1.0],
            sign=-1,
            lims={"bhp": 290.0 * barsa},
        )
        W = vertical_well(
            W,
            G,
            rock,
            3,
            1,
            well_type="bhp",
            val=292.0 * barsa,
            name="PROD2",
            comp_i=[0.0, 1.0],
            sign=-1,
            lims={"bhp": 292.0 * barsa},
        )

        ntwrk = Network(W, G, edges=[(0, 1), (0, 2)])
        gpsnet = GPSNet(
            model_ref,
            ntwrk,
            W,
            nc=3,
            p0=300.0 * barsa,
            s0=[0.18, 0.82],
            grav_vec=np.zeros(3, dtype=np.float64),
        )
        dts = np.full(5, 25.0 * day, dtype=np.float64)
        sched = simple_schedule(dts, W=W)
        setup = gpsnet_simulation_setup(gpsnet, sched)

    # Generate clean twin observations with true Corey relperm, then mask with NaNs
    rp_spec = CoreyRelPerm(
        base_fluid,
        active_params=("swcr", "sowcr", "krw", "kro"),
    )
    true_rp_vals = {"swcr": 0.14, "sowcr": 0.18, "krw": 0.85, "kro": 0.90}
    true_setup = gpsnet_simulation_setup(gpsnet, sched)
    true_setup.model.fluid = rp_spec.build_fluid(base_fluid, true_rp_vals)
    true_ws, true_states, true_rep = fast_simulate_schedule_ad(
        true_setup.state0, true_setup.model, true_setup.schedule
    )
    assert true_rep["Failure"] is False

    obs_clean = ObservedWellData.from_states(true_states)
    qWs = obs_clean.qWs.copy()
    qOs = obs_clean.qOs.copy()
    bhp = obs_clean.bhp.copy()
    fw = obs_clean.fw.copy()
    # Inject deterministic NaN missingness across channels
    qWs[1, 1] = np.nan
    qOs[2, 2] = np.nan
    bhp[3, 0] = np.nan
    fw[2, 1] = np.nan

    obs_dirty = ObservedWellData.from_arrays(
        qWs=qWs,
        qOs=qOs,
        bhp=bhp,
        fw=fw,
        well_status=obs_clean.status,
        well_signs=obs_clean.signs,
        well_names=obs_clean.well_names,
    )
    objective = RobustHistoryMatchObjective(
        obs_dirty,
        fw_weight=20.0,
        loss_type="huber",
        huber_delta=1.0,
    )

    # Perturbed initial guess (2 pv + 3 WI + 2 T + 4 relperm = 11 params)
    n_total = 2 + 3 + 2 + rp_spec.n_param
    p_init = np.clip(0.55 + 0.05 * rng.randn(n_total), 0.15, 0.85)
    prior = TikhonovPrior(np.full(n_total, 0.5, dtype=np.float64), weights=1e-4)

    res = calibrate_gpsnet(
        gpsnet,
        setup,
        objective=objective,
        relperm_spec=rp_spec,
        base_fluid=base_fluid,
        init_relperm_vals={"swcr": 0.20, "sowcr": 0.12, "krw": 0.70, "kro": 0.75},
        init_pvec=p_init,
        prior=prior,
        maxiter=5,
        maxfun=10,
    )

    assert isinstance(res, CalibrationResult)
    assert res.n_params == n_total
    assert res.opt_report["Failure"] is False
    assert np.all(np.isfinite(res.opt_pvec))
    assert np.all((res.opt_pvec >= -1e-12) & (res.opt_pvec <= 1.0 + 1e-12))
    assert res.misfit_opt <= res.misfit_init
    assert res.misfit_recompute_diff <= 1e-8 * max(1.0, abs(res.misfit_opt))
    assert res.reg_loss_opt >= 0.0
    assert res.opt_relperm_values is not None
    assert set(res.opt_relperm_values.keys()) == {"swcr", "sowcr", "krw", "kro"}
