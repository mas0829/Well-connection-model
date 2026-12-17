"""Acceptance & contract tests for Phase 2 M4 public exports, benchmarks, and SHA-256 locks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EGG_P2_SCRIPT = REPO_ROOT / "benchmarks" / "evaluate_egg_gpsnet_phase2.py"
DUAL_AQ_SCRIPT = REPO_ROOT / "benchmarks" / "evaluate_dual_channel_aquifer.py"
EGG_P2_DIR = REPO_ROOT / "reports" / "egg_gpsnet_phase2"
DUAL_AQ_DIR = REPO_ROOT / "reports" / "dual_channel_aquifer"

BASELINE_LOCKED_SHA256: Dict[str, str] = {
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
    "reports/egg_gpsnet_123/calibrated_parameters.csv": "D28EB253D7107C94BF0931958D03F7671060EB70ECDB0F8F7E91CE13C84216D3",
    "reports/egg_gpsnet_123/calibration_checkpoint.json": "D15A307A53A3E32ADA24994280B2FA09039CEC1175A879224B696242CD664C3F",
    "reports/egg_gpsnet_123/calibration_history.csv": "D6DCB621A4DA993C48ED32B64A6ECB28DE8868A72D6F6BC7E92B6BC0A0CB40BE",
    "reports/egg_gpsnet_123/metrics.json": "E31505C83679739A01A50F4F1E9964E08E3BC1308ED5F7A11865EA7738BA3CDD",
    "reports/egg_gpsnet_123/REPORT.md": "E842A276A6CE8A0843B15B43ED2C710AEDB42B7D292FC691D941A83F785A8473",
    "reports/egg_gpsnet_123/trajectories.npz": "CCAE72276267AD05E40124797984A080F7A02D0BDB2293A720CB99638824CDE0",
    "reports/egg_gpsnet_123/plots/calibrated_parameters.png": "A2BB8B46FF9029D24B030BB26E192F67873D887EC9565B2AE1FFD2D90EC04CBB",
    "reports/egg_gpsnet_123/plots/calibration_convergence.png": "43677D4BA175638EF25F809E72B090A8F57371065389C0725CE4AD1BA51D453B",
    "reports/egg_gpsnet_123/plots/field_rates_watercut_bhp.png": "EB102BEC8F22ABCF491F27797397E66905987784B94AC1AB8E1164C23CBA0A6D",
    "reports/egg_gpsnet_123/plots/injectors_bhp.png": "C2CCD32C9569461AE2B0EC5BDDC6B1DD15A418A636403C5DF990F3A08B1EEDBE",
    "reports/egg_gpsnet_123/plots/injectors_qw.png": "A18057EBBBF1291BA9C845264D425230052C7C4AE1E4F344EFE6E8518C48843E",
    "reports/egg_gpsnet_123/plots/producers_bhp.png": "4B025CF918E0FA1ACCB1D9036ED7B7110C631769E8CEBAA760A3C65CA504C353",
    "reports/egg_gpsnet_123/plots/producers_qo.png": "DFEDF3331419AF32C3DD60107ED50D6DA036845DE79FC1D3E1F803ABAD6C660D",
    "reports/egg_gpsnet_123/plots/producers_qw.png": "CF02736A05A8CBE7ACDA26CA82B14A10A579FF14BC21FF53EFB4CE706D3EDC81",
    "reports/egg_gpsnet_123/plots/producers_watercut.png": "F0D70A879E1173CA964C898AFB4CE732C7BD9D2927B487A4A9486FCAA44ECE99",
}

PHASE2_EXPORTS = (
    "AquiferSpec",
    "WaterfloodEdgeSpec",
    "WaterfloodNetworkGraph",
    "DeadEndFreeGPSNet",
    "build_dead_end_free_gpsnet",
    "dead_end_free_simulation_setup",
    "SparseRegularizer",
    "AquiferCalibrationConfig",
    "ExtendedGPSNetCalibrator",
    "PruningConfig",
    "SparsePruningResult",
    "prune_and_refit_network",
    "StageSpec",
    "SplitFactorResult",
    "make_time_stages",
    "compute_waterflood_split_factors",
    "export_split_factors_csv",
    "plot_network_topology",
    "plot_split_factor_heatmaps",
)


def _require_report_dir(rdir: Path) -> Path:
    metrics_path = rdir / "metrics.json"
    if not metrics_path.exists():
        if os.environ.get("PYMRST_REQUIRE_EGG_REPORT") == "1":
            pytest.fail(
                "PYMRST_REQUIRE_EGG_REPORT=1 is set, but missing: {}".format(metrics_path)
            )
        pytest.skip(
            "Report not yet generated at {} (set PYMRST_REQUIRE_EGG_REPORT=1 to enforce).".format(
                rdir
            )
        )
    return rdir


def test_public_exports_phase1_and_phase2_importable() -> None:
    import pymrst.opt as opt

    assert hasattr(opt, "__all__")
    for sym in PHASE2_EXPORTS:
        assert sym in opt.__all__, "Missing {} from pymrst.opt.__all__".format(sym)
        assert hasattr(opt, sym), "Missing {} on pymrst.opt module".format(sym)

    for sym in opt.__all__:
        assert hasattr(opt, sym), "Symbol {} in __all__ is not importable".format(sym)


def test_locked_core_and_egg123_sha256_exact_match() -> None:
    assert len(BASELINE_LOCKED_SHA256) == 25
    mismatches = {}
    for rel_path, expected in BASELINE_LOCKED_SHA256.items():
        fpath = REPO_ROOT / rel_path
        assert fpath.exists(), "Locked file missing: {}".format(fpath)
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest().upper()
        if actual != expected:
            mismatches[rel_path] = {"expected": expected, "actual": actual}
    assert not mismatches, "Locked file SHA-256 mismatch: {}".format(mismatches)


def test_benchmark_scripts_cli_help() -> None:
    for script in (EGG_P2_SCRIPT, DUAL_AQ_SCRIPT):
        assert script.exists(), "Missing benchmark script: {}".format(script)
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=30,
        )
        assert proc.returncode == 0, "{} --help failed: {}".format(script.name, proc.stderr)


def test_egg_phase2_deliverables_metrics_csvs_and_plots() -> None:
    rdir = _require_report_dir(EGG_P2_DIR)
    for fname in ("REPORT.md", "metrics.json", "trajectories.npz"):
        fpath = rdir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, "Missing {}".format(fpath)

    for pfx in ("manual_15_", "pruned_32_"):
        for cname in (
            "split_factors_long.csv",
            "inj_to_prod_allocation.csv",
            "prod_from_source_share.csv",
            "channel_split_summary.csv",
        ):
            cpath = rdir / (pfx + cname)
            assert cpath.exists() and cpath.stat().st_size > 0, "Missing {}".format(cpath)
            with open(str(cpath), "r", encoding="utf-8") as f:
                df = pd.read_csv(f)
            assert len(df) > 0

    for pname in (
        "egg_topology_comparison.png",
        "egg_split_factors_heatmap.png",
        "egg_pruning_history.png",
        "egg_curves_comparison.png",
    ):
        ppath = rdir / "plots" / pname
        assert ppath.exists() and ppath.stat().st_size > 0, "Missing {}".format(ppath)
        assert ppath.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    metrics = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["locked_files_verification"]["all_match"] is True
    assert metrics["locked_files_verification"]["core_all_match"] is True
    assert metrics["locked_files_verification"]["egg_123_all_match"] is True

    m_nat = metrics["models"]["manual_15_native"]
    m_df = metrics["models"]["manual_15_deadend_free"]
    m_pr = metrics["models"]["full_32_sparse_pruned"]

    assert m_nat["n_cells"] == 150
    assert m_nat["n_dead_end_cells"] == 18
    assert m_df["n_cells"] == 132
    assert m_df["n_dead_end_cells"] == 0
    assert m_pr["initial_n_edges"] == 32
    assert m_pr["n_edges"] < 32
    assert m_pr["n_dead_end_cells"] == 0
    assert m_pr["sparse_loss_opt_refit"] == 0.0

    for m in (m_nat, m_df, m_pr):
        assert m["failure"] is False
        assert m["mass_balance"]["water_rel_err"] < 1e-6
        assert m["mass_balance"]["oil_rel_err"] < 1e-6

    for skey in ("manual_15_deadend_free", "full_32_sparse_pruned"):
        chk = metrics["split_factors"][skey]["conservation_checks"]
        assert chk["max_inj_row_sum_err"] < 1e-9
        assert chk["max_prod_row_sum_err"] < 1e-9
        assert chk["max_well_node_water_residual"] < 1e-6

    with np.load(str(rdir / "trajectories.npz"), allow_pickle=False) as d:
        assert int(np.asarray(d["n_steps"]).ravel()[0]) == 123
        for k in (
            "qWs_ref",
            "qWs_manual_15_native",
            "qWs_manual_15_deadend_free",
            "qWs_full_32_sparse_pruned",
        ):
            arr = np.asarray(d[k], dtype=np.float64)
            assert arr.shape == (123, 12)
            assert np.all(np.isfinite(arr))


def test_dual_channel_aquifer_deliverables_metrics_csvs_and_plots() -> None:
    rdir = _require_report_dir(DUAL_AQ_DIR)
    for fname in (
        "REPORT.md",
        "metrics.json",
        "trajectories.npz",
        "split_factors_long.csv",
        "inj_to_prod_allocation.csv",
        "prod_from_source_share.csv",
        "channel_split_summary.csv",
    ):
        fpath = rdir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, "Missing {}".format(fpath)

    with open(str(rdir / "prod_from_source_share.csv"), "r", encoding="utf-8") as f:
        df_prod = pd.read_csv(f)
    assert "AQUIFER" in df_prod.columns
    with open(str(rdir / "channel_split_summary.csv"), "r", encoding="utf-8") as f:
        df_chan = pd.read_csv(f)
    ch_names = set(str(x) for x in df_chan["channel_name"].values)
    assert "fast" in ch_names and "slow" in ch_names

    for pname in (
        "dual_aquifer_curves_comparison.png",
        "dual_aquifer_topology.png",
        "dual_aquifer_split_heatmap.png",
    ):
        ppath = rdir / "plots" / pname
        assert ppath.exists() and ppath.stat().st_size > 0, "Missing {}".format(ppath)
        assert ppath.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    metrics = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
    tr = metrics["truth"]
    assert tr["failure"] is False
    assert tr["mass_balance"]["water_rel_err"] < 1e-8
    assert tr["mass_balance"]["oil_rel_err"] < 1e-8
    assert tr["aq_mass_balance_err"] < 1e-8
    assert tr["v_aq_true_m3"] > 0.0
    assert 0.10 <= tr["aquifer_share_of_prod_water_true"] <= 0.55

    for mkey in ("single_channel_no_aquifer", "dual_channel_with_aquifer"):
        m = metrics["models"][mkey]
        assert m["failure"] is False
        assert m["n_dead_end_cells"] == 0
        assert m["mass_balance"]["water_rel_err"] < 1e-6
        assert m["mass_balance"]["oil_rel_err"] < 1e-6

    comp = metrics["comparison"]
    assert comp["dual_beats_single_misfit"] is True
    assert comp["dual_beats_single_fopr_rmse"] is True
    assert comp["dual_beats_single_fwpr_rmse"] is True
    assert comp["dual_beats_single_fwct_rmse"] is True
    assert comp["misfit_reduction_vs_single_pct"] >= 40.0

    with np.load(str(rdir / "trajectories.npz"), allow_pickle=False) as d:
        well_signs = np.asarray(d["well_signs"], dtype=np.intp)
        prod_mask = well_signs < 0
        for q_key in ("qOs_true", "qOs_single", "qOs_dual"):
            prod_qo = -np.asarray(d[q_key], dtype=np.float64)[:, prod_mask] * 86400.0
            assert np.all(np.isfinite(prod_qo))
            assert float(np.min(prod_qo)) >= -1e-3, (
                "Producer oil back-injection detected in {}: min qO = {} m3/day".format(
                    q_key, float(np.min(prod_qo))
                )
            )

    aq_rec = metrics["aquifer_recovery"]
    assert aq_rec["v_aq_est_m3"] > 0.0
    assert 0.0 < aq_rec["aquifer_share_of_prod_water_est"] < 1.0

    chk = metrics["split_factors"]["conservation_checks"]
    assert chk["max_inj_row_sum_err"] < 1e-9
    assert chk["max_prod_row_sum_err"] < 1e-9
    assert chk["aquifer_mass_balance_err"] < 1e-6
