"""Black-box acceptance & contract tests for the 123-step Egg GPSNet benchmark."""

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "benchmarks" / "evaluate_egg_gpsnet_123.py"
REPORT_DIR = REPO_ROOT / "reports" / "egg_gpsnet_123"

EXPECTED_PLOTS = (
    "field_rates_watercut_bhp.png",
    "producers_qo.png",
    "producers_qw.png",
    "producers_watercut.png",
    "producers_bhp.png",
    "injectors_bhp.png",
    "injectors_qw.png",
    "calibration_convergence.png",
    "calibrated_parameters.png",
)

EXPECTED_CORE_FILES = (
    "pymrst/ad/adi.py",
    "pymrst/ad/adjoint.py",
    "pymrst/ad/fluid.py",
    "pymrst/ad/oilwater.py",
    "pymrst/ad/operators.py",
    "pymrst/ad/solver.py",
    "pymrst/ad/__init__.py",
    "pymrst/network/gpsnet.py",
    "pymrst/network/network.py",
    "pymrst/network/__init__.py",
)


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location(
        "evaluate_egg_gpsnet_123", str(SCRIPT_PATH)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _require_report_dir():
    metrics_path = REPORT_DIR / "metrics.json"
    if not metrics_path.exists():
        if os.environ.get("PYMRST_REQUIRE_EGG_REPORT") == "1":
            pytest.fail(
                "PYMRST_REQUIRE_EGG_REPORT=1 is set, but missing: {}".format(
                    metrics_path
                )
            )
        pytest.skip(
            "Full 123-step report not yet generated at {} "
            "(set PYMRST_REQUIRE_EGG_REPORT=1 to enforce).".format(REPORT_DIR)
        )
    return REPORT_DIR


# ---------------------------------------------------------------------------
# 1. Unit & Contract Tests on benchmarks/evaluate_egg_gpsnet_123.py (< 10 s)
# ---------------------------------------------------------------------------


def test_benchmark_cli_help_exits_zero():
    assert SCRIPT_PATH.exists(), "Missing benchmark entrypoint: {}".format(SCRIPT_PATH)
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=30,
    )
    assert proc.returncode == 0, "CLI --help failed: {}".format(proc.stderr)
    for flag in ("--deck", "--steps", "--nc", "--maxiter", "--maxfun", "--output-dir", "--force-ref", "--resume"):
        assert flag in proc.stdout


def test_wct_and_series_metrics_contracts():
    mod = _load_benchmark_module()

    # Water cut edge cases: normal, pure oil, pure water, zero-flow, negative clamping
    qo = np.array([100.0, 100.0, 0.0, 0.0, -5.0, 80.0], dtype=np.float64)
    qw = np.array([100.0, 0.0, 50.0, 0.0, -2.0, -10.0], dtype=np.float64)
    wct = mod._compute_wct_array(qo, qw)
    np.testing.assert_allclose(wct, [0.5, 0.0, 1.0, 0.0, 0.0, 0.0], atol=1e-12)
    assert np.all((wct >= 0.0) & (wct <= 1.0))

    # Series metrics: RMSE, time-weighted RMSE, MAE, cumulative volumes & rel errs
    dt_days = np.array([10.0, 30.0], dtype=np.float64)
    y_ref = np.array([100.0, 200.0], dtype=np.float64)
    y_sim = np.array([110.0, 180.0], dtype=np.float64)
    m = mod._compute_series_metrics(y_sim, y_ref, dt_days, compute_cum=True)
    assert m["rmse"] == pytest.approx(np.sqrt((10.0 ** 2 + 20.0 ** 2) / 2.0))
    assert m["rmse_tw"] == pytest.approx(
        np.sqrt(0.25 * (10.0 ** 2) + 0.75 * (20.0 ** 2))
    )
    assert m["mae"] == pytest.approx(15.0)
    assert m["cum_vol"] == pytest.approx(110.0 * 10.0 + 180.0 * 30.0)
    assert m["cum_vol_ref"] == pytest.approx(100.0 * 10.0 + 200.0 * 30.0)
    assert m["cum_vol_rel_err_signed"] == pytest.approx(
        (m["cum_vol"] - m["cum_vol_ref"]) / m["cum_vol_ref"]
    )
    assert m["cum_vol_rel_err_abs"] == pytest.approx(abs(m["cum_vol_rel_err_signed"]))

    # compute_cum=False omits cumulative fields
    m_nocum = mod._compute_series_metrics(y_sim, y_ref, dt_days, compute_cum=False)
    assert m_nocum["cum_vol"] is None
    assert m_nocum["cum_vol_ref"] is None
    assert m_nocum["cum_vol_rel_err_signed"] is None
    assert m_nocum["cum_vol_rel_err_abs"] is None

    # Zero reference cumulative volume (e.g. injector qO == 0) yields None -> "N/A"
    m_zero = mod._compute_series_metrics(
        np.zeros(2), np.zeros(2), dt_days, compute_cum=True
    )
    assert m_zero["cum_vol_rel_err_signed"] is None
    assert m_zero["cum_vol_rel_err_abs"] is None
    assert mod._fmt_pct(m_zero["cum_vol_rel_err_signed"]) == "N/A"
    assert mod._fmt_num(None) == "N/A"


def test_derived_curves_sign_units_bhp_limit_and_crossflow():
    mod = _load_benchmark_module()
    from pymrst.core.state import WellSol
    from pymrst.units import barsa, day

    well_names = ["INJECT1", "PROD1"]
    well_signs = np.array([1, -1], dtype=np.intp)

    # Step 0: normal injector (rate, 410 bar) and normal producer (-qOs, -qWs)
    # Step 1: injector hits 420 bar BHP limit (type="bhp"); producer has crossflow (qWs > 0)
    ws_step0 = [
        WellSol(
            flux=np.empty(0),
            pressure=410.0 * barsa,
            qWs=79.5 / day,
            qOs=0.0,
            status=True,
            name="INJECT1",
            type="rate",
            sign=1,
        ),
        WellSol(
            flux=np.empty(0),
            pressure=395.0 * barsa,
            qWs=-20.0 / day,
            qOs=-60.0 / day,
            status=True,
            name="PROD1",
            type="bhp",
            sign=-1,
        ),
    ]
    ws_step1 = [
        WellSol(
            flux=np.empty(0),
            pressure=420.0 * barsa,
            qWs=50.0 / day,
            qOs=0.0,
            status=True,
            name="INJECT1",
            type="bhp",
            sign=1,
        ),
        WellSol(
            flux=np.empty(0),
            pressure=395.0 * barsa,
            qWs=5.0 / day,  # crossflow into reservoir
            qOs=-40.0 / day,
            status=True,
            name="PROD1",
            type="bhp",
            sign=-1,
        ),
    ]

    arrs = mod._extract_well_arrays([ws_step0, ws_step1], n_wells=2)
    curves = mod._build_derived_curves(arrs, well_names, well_signs)

    # Producer rates are positive when producing, negative when crossflowing
    prod = curves["per_well"]["PROD1"]
    np.testing.assert_allclose(prod["qO"], [60.0, 40.0], atol=1e-12)
    np.testing.assert_allclose(prod["qW"], [20.0, -5.0], atol=1e-12)
    np.testing.assert_allclose(prod["WCT"], [0.25, 0.0], atol=1e-12)
    np.testing.assert_allclose(prod["BHP"], [395.0, 395.0], atol=1e-12)

    # Injector rates are positive injection, qO == 0, WCT == 1.0
    inj = curves["per_well"]["INJECT1"]
    np.testing.assert_allclose(inj["qW"], [79.5, 50.0], atol=1e-12)
    np.testing.assert_allclose(inj["qO"], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(inj["WCT"], [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(inj["BHP"], [410.0, 420.0], atol=1e-12)

    # Field totals
    np.testing.assert_allclose(curves["field"]["FOPR"], [60.0, 40.0], atol=1e-12)
    np.testing.assert_allclose(curves["field"]["FWPR"], [20.0, -5.0], atol=1e-12)
    np.testing.assert_allclose(curves["field"]["FWCT"], [0.25, 0.0], atol=1e-12)
    np.testing.assert_allclose(curves["field"]["FWIR"], [79.5, 50.0], atol=1e-12)
    np.testing.assert_allclose(curves["field"]["mean_inj_bhp"], [410.0, 420.0], atol=1e-12)
    np.testing.assert_allclose(curves["field"]["mean_prod_bhp"], [395.0, 395.0], atol=1e-12)

    # 420 bar BHP limit hit detection & crossflow detection
    hit = curves["inj_bhp_limit_hits"]["INJECT1"]
    assert hit["hit_count"] == 1
    assert hit["first_step"] == 1
    assert hit["max_bhp_bar"] == pytest.approx(420.0)

    assert curves["crossflow_count"] == 1
    assert curves["crossflow_events_sample"][0]["step"] == 1
    assert curves["crossflow_events_sample"][0]["well"] == "PROD1"


def test_core_solver_sha256_baseline_matches_all_10_files():
    mod = _load_benchmark_module()
    hashes = mod._compute_core_hashes(REPO_ROOT)
    assert set(hashes.keys()) == set(EXPECTED_CORE_FILES)
    mismatches = {k: v for k, v in hashes.items() if not v["match"]}
    assert not mismatches, "Core solver SHA-256 mismatch: {}".format(mismatches)


# ---------------------------------------------------------------------------
# 2. Deliverable Acceptance Tests on reports/egg_gpsnet_123/
# ---------------------------------------------------------------------------


def test_deliverables_files_and_png_headers_exist():
    rdir = _require_report_dir()
    required_files = [
        rdir / "REPORT.md",
        rdir / "metrics.json",
        rdir / "calibration_history.csv",
        rdir / "calibrated_parameters.csv",
        rdir / "trajectories.npz",
        rdir / "calibration_checkpoint.json",
    ]
    for fpath in required_files:
        assert fpath.exists(), "Missing deliverable file: {}".format(fpath)
        assert fpath.stat().st_size > 0, "Empty deliverable file: {}".format(fpath)

    plots_dir = rdir / "plots"
    assert plots_dir.is_dir(), "Missing plots directory: {}".format(plots_dir)
    for pname in EXPECTED_PLOTS:
        ppath = plots_dir / pname
        assert ppath.exists(), "Missing plot file: {}".format(ppath)
        assert ppath.stat().st_size > 0, "Empty plot file: {}".format(ppath)
        with open(str(ppath), "rb") as f:
            magic = f.read(8)
        assert magic.startswith(b"\x89PNG"), "Invalid PNG header in {}".format(ppath)


def test_metrics_json_completion_mass_balance_and_calibration():
    rdir = _require_report_dir()
    with open(str(rdir / "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    meta = metrics["meta"]
    assert meta["n_steps"] == 123
    assert meta["total_days"] == pytest.approx(3600.0)
    assert len(meta["well_names"]) == 12
    assert len(meta["inj_names"]) == 8
    assert len(meta["prod_names"]) == 4

    # All 3 runs completed with Failure == False and 123 steps
    ss = metrics["solver_stats"]
    for run_key in ("egg_3d", "gpsnet_uncal", "gpsnet_cal"):
        assert ss[run_key]["failure"] is False, "{} failed".format(run_key)
        assert ss[run_key]["n_steps"] == 123

    # Global mass balance errors < 1e-6 for all 3 runs
    mb = metrics["mass_balance"]
    for run_key in ("egg_3d", "gpsnet_uncal", "gpsnet_cal"):
        assert mb[run_key]["water_rel_err"] < 1e-6
        assert mb[run_key]["oil_rel_err"] < 1e-6

    # Runtime metrics positive and finite
    rt = metrics["runtime"]
    for k in ("t_3d_fwd_s", "t_gps_uncal_fwd_s", "t_gps_cal_fwd_s", "t_cal_s", "speedup_uncal", "speedup_cal"):
        assert np.isfinite(rt[k]) and rt[k] > 0.0

    # Calibration consistency & improvement
    cal = metrics["calibration"]
    assert cal["n_params"] == 42
    assert cal["misfit_opt"] <= cal["misfit_init"]
    assert cal["misfit_recompute_diff"] <= 1e-8 * max(1.0, abs(cal["misfit_opt"]))

    # Injector oil cumulative volume relative error is N/A (None in JSON)
    for wname in meta["inj_names"]:
        assert metrics["accuracy"]["uncal"]["per_well"][wname]["qO"]["cum_vol_rel_err_signed"] is None
        assert metrics["accuracy"]["cal"]["per_well"][wname]["qO"]["cum_vol_rel_err_signed"] is None

    # Core solver verification recorded in metrics.json
    assert metrics["core_solver_verification"]["all_match"] is True


def test_calibration_history_and_parameters_csv_contracts():
    rdir = _require_report_dir()
    with open(str(rdir / "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Check calibration_history.csv
    with open(str(rdir / "calibration_history.csv"), "r", newline="", encoding="utf-8") as f:
        hist_rows = list(csv.DictReader(f))
    assert len(hist_rows) >= 2
    iter_rows = [r for r in hist_rows if r["record_type"] == "iter"]
    eval_rows = [r for r in hist_rows if r["record_type"] == "eval"]
    assert len(iter_rows) >= 1
    assert len(eval_rows) >= 1
    assert int(iter_rows[0]["iter_idx"]) == 0
    for r in hist_rows:
        assert np.isfinite(float(r["misfit"]))
        assert np.isfinite(float(r["cumulative_cal_s"]))

    min_eval_misfit = min(float(r["misfit"]) for r in eval_rows)
    assert metrics["calibration"]["misfit_opt"] == pytest.approx(min_eval_misfit, rel=1e-12, abs=1e-12)

    # Check calibrated_parameters.csv
    with open(str(rdir / "calibrated_parameters.csv"), "r", newline="", encoding="utf-8") as f:
        param_rows = list(csv.DictReader(f))
    assert len(param_rows) == 42
    group_counts = {}
    for r in param_rows:
        g = r["param_group"]
        group_counts[g] = group_counts.get(g, 0) + 1
        init_v = float(r["init_value"])
        cal_v = float(r["cal_value"])
        mult = float(r["multiplier"])
        box_lo = float(r["box_lo"])
        box_hi = float(r["box_hi"])
        assert init_v > 0.0
        assert cal_v > 0.0
        assert mult > 0.0
        assert mult == pytest.approx(cal_v / init_v, rel=1e-9, abs=1e-12)
        assert box_lo * (1.0 - 1e-6) <= cal_v <= box_hi * (1.0 + 1e-6)

    assert group_counts == {"porevolume": 15, "conntrans": 12, "transmissibility": 15}


def test_trajectories_npz_shapes_and_finiteness():
    rdir = _require_report_dir()
    with np.load(str(rdir / "trajectories.npz"), allow_pickle=False) as data:
        assert int(np.asarray(data["n_steps"]).ravel()[0]) == 123
        dt = np.asarray(data["dt"], dtype=np.float64)
        assert dt.shape == (123,)
        assert np.all(np.isfinite(dt)) and np.all(dt > 0.0)
        assert float(np.sum(dt)) / 86400.0 == pytest.approx(3600.0)

        assert len(data["well_names"]) == 12
        assert len(data["well_signs"]) == 12

        for suffix in ("", "_uncal", "_cal"):
            for key in ("qWs", "qOs", "bhp"):
                arr = np.asarray(data[key + suffix], dtype=np.float64)
                assert arr.shape == (123, 12), "Bad shape for {}{}".format(key, suffix)
                assert np.all(np.isfinite(arr)), "Non-finite values in {}{}".format(key, suffix)
            for key in ("well_status", "well_type"):
                arr = data[key + suffix]
                assert arr.shape == (123, 12), "Bad shape for {}{}".format(key, suffix)


def test_report_markdown_contains_required_sections_and_claims():
    rdir = _require_report_dir()
    text = (rdir / "REPORT.md").read_text(encoding="utf-8")

    required_sections = (
        "## 1. Executive Summary",
        "## 2. Physical & Solver Configuration Notes",
        "## 3. Solver Statistics & Global Mass Balance",
        "## 4. Field-Wide Accuracy Metrics",
        "## 5. Per-Well Producer Accuracy",
        "## 6. Per-Well Injector Accuracy",
        "## 7. Adjoint Calibration Convergence",
        "## 8. Core Solver Verification",
        "## 9. Generated Plots & Artifacts",
    )
    for sec in required_sections:
        assert sec in text, "Missing section in REPORT.md: {}".format(sec)

    assert "Failure=False" in text or "Failure == False" in text
    assert "Zero core solver files" in text and "True" in text
    assert "N/A" in text
    for pname in EXPECTED_PLOTS:
        assert pname in text, "Plot filename missing from REPORT.md: {}".format(pname)
