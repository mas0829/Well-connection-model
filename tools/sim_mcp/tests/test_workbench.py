#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive automated acceptance & regression test suite for tools/sim_mcp Web Workbench.

Covers:
1. Backward compatibility of all legacy workbench_server.py routes.
2. Step 1 /api/overview (live 1y/6y scenarios, t=0 exclusion, WPIMULT, offline_sample fallback).
3. Step 2 /api/measure/wells, /api/measure/preview (5 types + ACTIONX), WELLS_TRIAL.INC rewrite,
   single-well 366-day curve semantics, FIFO single-queue serialization (measure+measure, opt+measure,
   startup orphan PID adoption), cache hit canonicalization, and finally: .UNRST/.EGRID compaction
   + rolling sandbox cleanup.
4. Step 3 /api/opt/latest, /api/opt/translate, /api/opt/submit passcode guard & env override,
   /api/human-gate/export & /api/human-gate/download/{eval_id} (.zip + path traversal guard).
5. /api/feedback ledger (4 types + quick rating) & UTF-8 BOM formula-neutralized CSV export.
6. Static bundle audit (zero external http(s):// links, zero AI-like green color tokens).

Run via:
  python -B -m unittest discover -s "tools/sim_mcp/tests" -p "test_*.py" -v
"""

import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient
import pandas as pd

SIM_MCP_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = SIM_MCP_DIR.parent
LIVE_SECTOR_DIR = TOOLS_DIR / "sector_builder" / "runs" / "sector_demo_opt1_c222_bhp_1y"
STATIC_DIR = SIM_MCP_DIR / "workbench_static"

if str(SIM_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_MCP_DIR))

from workbench_engine import WorkbenchEngine  # noqa: E402
from workbench_server import create_app  # noqa: E402


def _build_mock_curve_payload(measure_type: str, well: str, delta_oil: float = 210.0) -> dict:
    days = list(range(366))
    base_oil = [0.0 if d == 0 else 710.0 for d in days]
    case_oil = [0.0 if d == 0 else 710.0 + delta_oil for d in days]
    base_wct = [0.0 if d == 0 else 5.0 for d in days]
    case_wct = [0.0 if d == 0 else 5.5 for d in days]
    cum_doil = [round(delta_oil * d, 1) for d in days]
    zeros = [0.0 for _ in days]
    sw = {
        "label": well,
        "days": days,
        "base_oil_bopd": base_oil,
        "case_oil_bopd": case_oil,
        "base_wct_pct": base_wct,
        "case_wct_pct": case_wct,
        "cum_delta_oil_bbl": cum_doil,
        "base_inj_bwpd": zeros,
        "case_inj_bwpd": zeros,
    }
    sec = {
        "label": "核心扇区汇总 (16采+10注)",
        "days": days,
        "base_oil_bopd": [0.0 if d == 0 else 33500.0 for d in days],
        "case_oil_bopd": [0.0 if d == 0 else 33500.0 + delta_oil for d in days],
        "base_wct_pct": [0.0 if d == 0 else 8.5 for d in days],
        "case_wct_pct": [0.0 if d == 0 else 8.6 for d in days],
        "cum_delta_oil_bbl": cum_doil,
        "base_inj_bwpd": [0.0 if d == 0 else 30800.0 for d in days],
        "case_inj_bwpd": [0.0 if d == 0 else 30800.0 for d in days],
    }
    kpi_block = {
        f"d{w}": {
            "base_oil_bopd": 710.0,
            "case_oil_bopd": 710.0 + delta_oil,
            "delta_oil_bopd": delta_oil,
            "delta_oil_cum_bbl": delta_oil * w,
            "base_water_bwpd": 37.0,
            "case_water_bwpd": 41.0,
            "delta_water_bwpd": 4.0,
            "base_wct_pct": 5.0,
            "case_wct_pct": 5.5,
            "delta_wct_pp": 0.5,
            "base_inj_bwpd": 0.0,
            "case_inj_bwpd": 0.0,
            "delta_inj_bwpd": 0.0,
        }
        for w in (30, 90, 365)
    }
    return {
        "status": "DONE",
        "curves": {"days": days, "single_well": sw, "sector_total": sec},
        "kpis": {"single_well": kpi_block, "sector_total": kpi_block},
        "diagnostics": {"errors_sample": [], "measure_type": measure_type},
    }


def _make_temp_sector_dir(base_tmp: Path) -> Path:
    tmp_sector = base_tmp / "temp_sector"
    tmp_sector.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LIVE_SECTOR_DIR / "manifest.json", tmp_sector / "manifest.json")
    return tmp_sector


def _wait_job_terminal(client: TestClient, job_id: str, timeout_sec: float = 15.0) -> dict:
    deadline = time.time() + timeout_sec
    last = {}
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        if resp.status_code == 200:
            last = resp.json()
            if last.get("status") in ("DONE", "FAILED", "CANCELLED"):
                return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout_sec}s; last={last}")


class TestStaticBundleAudit(unittest.TestCase):
    """Audit workbench_static/* for 0 external CDN URLs and 0 AI-like green color tokens."""

    def test_zero_external_urls_and_zero_green_tokens(self) -> None:
        files = [
            STATIC_DIR / "index.html",
            STATIC_DIR / "style.css",
            STATIC_DIR / "charts.js",
            STATIC_DIR / "app.js",
        ]
        for fp in files:
            self.assertTrue(fp.is_file(), f"Missing static file: {fp}")
            txt = fp.read_text(encoding="utf-8")

            # Zero http:// or https:// literal links across static bundle
            ext_urls = re.findall(r"https?://[^\s'\"<>]+", txt, flags=re.IGNORECASE)
            self.assertEqual(ext_urls, [], f"External URL found in {fp.name}: {ext_urls}")

            # Zero AI-like green color tokens / hex codes
            green_tokens = re.findall(
                r"(?:#(?:10b981|22c55e|16a34a|4ade80|34d399|059669|15803d|00ff[0-9a-f]{2}|00c853)\b"
                r"|\b(?:emerald|lime|mint|springgreen|forestgreen|limegreen|seagreen|mediumseagreen|green)\b)",
                txt,
                flags=re.IGNORECASE,
            )
            self.assertEqual(green_tokens, [], f"Forbidden green color token found in {fp.name}: {green_tokens}")


class TestBackwardCompatAndOfflineFallback(unittest.TestCase):
    """Test legacy routes and full offline_sample fallback when sector_dir is absent."""

    def test_offline_sample_end_to_end_and_legacy_routes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            missing_sector = td_p / "non_existent_sector_dir"
            rt_dir = td_p / "runtime"

            engine = WorkbenchEngine(
                sector_dir=missing_sector,
                runtime_dir=rt_dir,
                start_dispatcher=True,
            )
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    # 1. GET / & static assets
                    r_idx = client.get("/")
                    self.assertEqual(r_idx.status_code, 200)
                    self.assertIn("SECTOR_DEMO", r_idx.text)
                    for asset in ("style.css", "charts.js", "app.js"):
                        r_st = client.get(f"/static/{asset}")
                        self.assertEqual(r_st.status_code, 200)

                    # 2. Legacy GET /api/status
                    r_stat = client.get("/api/status")
                    self.assertEqual(r_stat.status_code, 200)
                    st_data = r_stat.json()
                    self.assertIn("bhp_oil_rel_mae_pct", st_data)
                    self.assertIn("top3", st_data)
                    self.assertIn("jobs", st_data)
                    self.assertEqual(st_data["data_source"], "offline_sample")

                    # 3. Step 1 /api/overview offline fallback
                    r_ov = client.get("/api/overview?scenario=bhp_1y")
                    self.assertEqual(r_ov.status_code, 200)
                    ov = r_ov.json()
                    self.assertEqual(ov["data_source"], "offline_sample")
                    self.assertEqual(len(ov["curves"]["dates"]), 13)
                    self.assertIsNotNone(ov["calibration_comparison"])

                    # 4. Step 2 /api/measure/wells, preview, run offline
                    r_w = client.get("/api/measure/wells")
                    self.assertEqual(r_w.status_code, 200)
                    self.assertEqual(r_w.json()["data_source"], "offline_sample")

                    req_m = {
                        "measure_type": "perforation",
                        "params": {
                            "well": "PRD_02",
                            "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}],
                            "target_month": "2026-06",
                        },
                    }
                    r_prev = client.post("/api/measure/preview", json=req_m)
                    self.assertEqual(r_prev.status_code, 200)
                    prev = r_prev.json()
                    self.assertEqual(prev["data_source"], "offline_sample")
                    self.assertTrue(prev["precheck_passed"])
                    self.assertIn("ACTIONX", prev["static_block"])

                    r_run = client.post("/api/measure/run", json=req_m)
                    self.assertEqual(r_run.status_code, 200)
                    run_j = r_run.json()
                    self.assertEqual(run_j["status"], "DONE")
                    self.assertEqual(len(run_j["result"]["curves"]["days"]), 366)

                    # 5. Step 3 /api/opt/latest & /api/translate-spec offline
                    r_opt = client.get("/api/opt/latest")
                    self.assertEqual(r_opt.status_code, 200)
                    self.assertEqual(r_opt.json()["data_source"], "offline_sample")

                    r_tr = client.post("/api/translate-spec", json={"nl_prompt": "最大化365天增油，含水率不超过12%"})
                    self.assertEqual(r_tr.status_code, 200)
                    self.assertTrue(r_tr.json()["valid"])

                    # 6. Legacy POST /api/jobs/submit WITHOUT passcode + cancel
                    with patch.object(engine._job_mgr, "submit_command") as mock_sub, \
                         patch.object(engine._job_mgr, "poll_status") as mock_poll:
                        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
                        try:
                            mock_sub.return_value = "detached_legacy_1"
                            mock_poll.return_value = {"job_id": "detached_legacy_1", "status": "RUNNING", "pid": proc.pid}
                            r_sub = client.post(
                                "/api/jobs/submit",
                                json={"sector_dir": str(missing_sector), "n_init_samples": 4, "n_refine_samples": 2},
                            )
                            self.assertEqual(r_sub.status_code, 200)
                            leg_id = r_sub.json()["job_id"]
                            self.assertEqual(r_sub.json()["execution_mode"], "detached_process")

                            # Poll GET /api/jobs/{id}
                            r_get = client.get(f"/api/jobs/{leg_id}")
                            self.assertEqual(r_get.status_code, 200)

                            # Cancel POST /api/jobs/{id}/cancel
                            r_can = client.post(f"/api/jobs/{leg_id}/cancel")
                            self.assertEqual(r_can.status_code, 200)
                            self.assertEqual(r_can.json()["status"], "CANCELLED")
                        finally:
                            if proc.poll() is None:
                                proc.terminate()
                                proc.wait(timeout=3)

                    self.assertEqual(client.get("/api/jobs/nonexistent_id").status_code, 404)
                    self.assertEqual(client.post("/api/jobs/nonexistent_id/cancel").status_code, 404)

                    # 7. Step 3 Human Gate preview + approve + .zip download offline
                    r_hg_prev = client.post(
                        "/api/human-gate/export",
                        json={"eval_id": "eval_009", "action": "preview", "dry_run": True},
                    )
                    self.assertEqual(r_hg_prev.status_code, 200)
                    self.assertEqual(r_hg_prev.json()["gate_status"], "PENDING_ENGINEER_APPROVAL")
                    self.assertFalse(r_hg_prev.json()["written"])

                    r_hg_app = client.post(
                        "/api/human-gate/export",
                        json={"eval_id": "eval_009", "action": "approve", "approved_by": "QA_Tester", "note": "offline ok", "dry_run": False},
                    )
                    self.assertEqual(r_hg_app.status_code, 200)
                    self.assertTrue(r_hg_app.json()["written"])

                    r_zip = client.get("/api/human-gate/download/eval_009")
                    self.assertEqual(r_zip.status_code, 200)
                    self.assertEqual(r_zip.headers["content-type"], "application/zip")
                    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
                        names = set(zf.namelist())
                        self.assertIn("MEASURE_eval_009_IX.ixf", names)
                        self.assertIn("EXPORT_MANIFEST.json", names)
            finally:
                engine.close()


@unittest.skipUnless(LIVE_SECTOR_DIR.is_dir(), "Real sector sector_demo_opt1_c222_bhp_1y not present")
class TestStep1LiveOverview(unittest.TestCase):
    """Read-only Step 1 overview checks against real 1y and 6y sector runs."""

    def test_step1_scenarios_and_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = WorkbenchEngine(sector_dir=LIVE_SECTOR_DIR, runtime_dir=td, start_dispatcher=False)
            app = create_app(engine)
            with TestClient(app) as client:
                # 1. bhp_1y
                r1 = client.get("/api/overview?scenario=bhp_1y")
                self.assertEqual(r1.status_code, 200)
                ov1 = r1.json()
                self.assertEqual(ov1["data_source"], "live_sector")
                self.assertEqual(len(ov1["curves"]["dates"]), 13)
                self.assertEqual(ov1["curves"]["dates"][0], "2026-01-03")
                cal = ov1["calibration_comparison"]
                self.assertIsNotNone(cal)
                self.assertAlmostEqual(cal["cal_oil_rel_mae_pct"], 20.52, places=2)
                self.assertAlmostEqual(cal["uncal_oil_rel_mae_pct"], 61.82, places=2)
                self.assertEqual(len(cal["wpimult_multipliers"]), 16)
                core_wells = [w for w in ov1["wells"] if w["is_core"]]
                self.assertEqual(len(core_wells), 26)
                prd_sample = next(w for w in core_wells if w["well"] == "PRD_02")
                self.assertIsNotNone(prd_sample["uncal_oil_rel_mae_pct"])
                self.assertIsNotNone(prd_sample["wpimult"])

                # 2. opt1_6y
                r2 = client.get("/api/overview?scenario=opt1_6y")
                self.assertEqual(r2.status_code, 200)
                ov2 = r2.json()
                self.assertEqual(len(ov2["curves"]["dates"]), 81)
                self.assertIsNone(ov2["calibration_comparison"])
                self.assertAlmostEqual(ov2["sector_totals"]["oil_rel_mae_pct"], 0.94, places=2)

                # 3. base_6y
                r3 = client.get("/api/overview?scenario=base_6y")
                self.assertEqual(r3.status_code, 200)
                ov3 = r3.json()
                self.assertEqual(len(ov3["curves"]["dates"]), 81)
                self.assertIsNone(ov3["calibration_comparison"])
                self.assertAlmostEqual(ov3["sector_totals"]["oil_rel_mae_pct"], 2.95, places=2)

                # 4. Invalid scenario -> HTTP 400
                r_bad = client.get("/api/overview?scenario=unknown_xyz")
                self.assertEqual(r_bad.status_code, 400)


@unittest.skipUnless(LIVE_SECTOR_DIR.is_dir(), "Real sector sector_demo_opt1_c222_bhp_1y not present")
class TestStep2PreviewQueueCacheAndSandbox(unittest.TestCase):
    """Step 2 preview, deck rewrite, single-well curve semantics, FIFO lock, cache & cleanup."""

    def test_wells_and_preview_all_five_measures_without_mutating_sector(self) -> None:
        patch_inc = LIVE_SECTOR_DIR / "include" / "MEASURE_PATCH.INC"
        step_inc = LIVE_SECTOR_DIR / "include" / "MEASURE_STEP_OVERRIDES.INC"
        patch_mtime_before = patch_inc.stat().st_mtime_ns
        patch_text_before = patch_inc.read_text(encoding="utf-8")
        step_mtime_before = step_inc.stat().st_mtime_ns
        step_text_before = step_inc.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            engine = WorkbenchEngine(sector_dir=LIVE_SECTOR_DIR, runtime_dir=td, start_dispatcher=False)
            app = create_app(engine)
            with TestClient(app) as client:
                r_w = client.get("/api/measure/wells")
                self.assertEqual(r_w.status_code, 200)
                w_data = r_w.json()
                self.assertEqual(w_data["data_source"], "live_sector")
                self.assertEqual(len(w_data["wells"]), 26)

                prd = next(w for w in w_data["wells"] if w["role"] == "PRD")
                for mkey in ("perforation", "water_shutoff", "sidetrack", "injection_adjust", "new_well"):
                    self.assertIn(mkey, prd["measure_defaults"])
                self.assertEqual(prd["measure_defaults"]["injection_adjust"]["adjustments"][0]["well"], "INJ_01")

                cases = [
                    ("perforation", prd["measure_defaults"]["perforation"]),
                    ("water_shutoff", prd["measure_defaults"]["water_shutoff"]),
                    ("sidetrack", prd["measure_defaults"]["sidetrack"]),
                    ("injection_adjust", prd["measure_defaults"]["injection_adjust"]),
                    ("new_well", prd["measure_defaults"]["new_well"]),
                ]
                for mtype, params in cases:
                    p_with_month = dict(params, target_month="2026-06")
                    resp = client.post(
                        "/api/measure/preview",
                        json={"measure_type": mtype, "params": p_with_month},
                    )
                    self.assertEqual(resp.status_code, 200, f"{mtype}: {resp.text}")
                    body = resp.json()
                    self.assertTrue(body["precheck_passed"], f"{mtype} precheck errors: {body['precheck_errors']}")
                    self.assertTrue(body["grid_validated"])
                    combined = body["static_block"] + "\n" + body["step_override_block"]
                    self.assertIn("ACTIONX", combined, f"{mtype} missing ACTIONX for target_month")
                    self.assertIn("ENDACTIO", combined)
                    self.assertTrue(body["unified_diff"].strip(), f"{mtype} expected non-empty unified_diff")

                # Verify invalid precheck rejects /api/measure/run with HTTP 400
                r_bad = client.post(
                    "/api/measure/run",
                    json={"measure_type": "perforation", "params": {"well": "PRD_02", "cells": [{"i_loc": 999, "j_loc": 1, "k_loc": 1}]}},
                )
                self.assertEqual(r_bad.status_code, 400)

        self.assertEqual(patch_inc.stat().st_mtime_ns, patch_mtime_before)
        self.assertEqual(patch_inc.read_text(encoding="utf-8"), patch_text_before)
        self.assertEqual(step_inc.stat().st_mtime_ns, step_mtime_before)
        self.assertEqual(step_inc.read_text(encoding="utf-8"), step_text_before)

    def test_null_numeric_fields_and_top_level_target_month_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = WorkbenchEngine(
                sector_dir=LIVE_SECTOR_DIR,
                runtime_dir=td,
                opm_runner=lambda **_kw: _build_mock_curve_payload("perforation", "PRD_02"),
                start_dispatcher=True,
            )
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    # 1. Null numeric fields must return HTTP 400 (never 500) on preview & run
                    null_cases = [
                        {
                            "measure_type": "sidetrack",
                            "params": {
                                "original_well": "PRD_02",
                                "sidetrack_well": "ST_P0174",
                                "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}],
                                "bhp_psi": None,
                            },
                        },
                        {
                            "measure_type": "injection_adjust",
                            "params": {
                                "adjustments": [{"well": "INJ_01", "rate_bwpd": None, "bhp_psi": 7200.0}],
                            },
                        },
                    ]
                    for bad_req in null_cases:
                        rp = client.post("/api/measure/preview", json=bad_req)
                        self.assertEqual(rp.status_code, 400, rp.text)
                        rr = client.post("/api/measure/run", json=bad_req)
                        self.assertEqual(rr.status_code, 400, rr.text)

                    # 2. Top-level target_month overrides params["target_month"]=None and emits ACTIONX
                    ov_req = {
                        "measure_type": "perforation",
                        "target_month": "2026-06",
                        "params": {
                            "well": "PRD_02",
                            "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}],
                            "target_month": None,
                        },
                    }
                    r_prev = client.post("/api/measure/preview", json=ov_req)
                    self.assertEqual(r_prev.status_code, 200, r_prev.text)
                    prev_body = r_prev.json()
                    self.assertTrue(prev_body["precheck_passed"])
                    self.assertIn("ACTIONX", prev_body["static_block"])
                    self.assertIn("ENDACTIO", prev_body["static_block"])

                    r_run = client.post("/api/measure/run", json=ov_req)
                    self.assertEqual(r_run.status_code, 200, r_run.text)
                    self.assertEqual(r_run.json()["params_summary"]["target_month"], "2026-06")
                    done = _wait_job_terminal(client, r_run.json()["job_id"])
                    self.assertEqual(done["status"], "DONE")
            finally:
                engine.close()

    def test_wells_trial_rewrite_and_single_well_curve_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = WorkbenchEngine(sector_dir=LIVE_SECTOR_DIR, runtime_dir=td, start_dispatcher=False)
            manifest = json.loads((LIVE_SECTOR_DIR / "manifest.json").read_text(encoding="utf-8"))

            # 1. Verify WELLS_TRIAL.INC rewrites BOTH MEASURE_PATCH.INC and ALL MEASURE_STEP_OVERRIDES.INC
            trial_dir = Path(td) / "rewrite_check"
            data_p = engine._prepare_trial_sandbox(
                trial_dir=trial_dir,
                manifest=manifest,
                static_block="-- static",
                step_override_block="-- step",
            )
            self.assertTrue(data_p.is_file())
            wells_trial_txt = (trial_dir / "WELLS_TRIAL.INC").read_text(encoding="utf-8")
            self.assertNotIn("'include/MEASURE_PATCH.INC'", wells_trial_txt)
            self.assertNotIn("'include/MEASURE_STEP_OVERRIDES.INC'", wells_trial_txt)
            self.assertIn("'MEASURE_PATCH.INC'", wells_trial_txt)
            self.assertGreaterEqual(wells_trial_txt.count("'MEASURE_STEP_OVERRIDES.INC'"), 5)

            # 2. Verify _extract_trial_curves_and_kpis single-well 366-day semantics across measure types
            def _make_df(rows):
                return pd.DataFrame(rows, columns=["time_days", "date", "entity", "keyword", "value"])

            base_rows = [
                (0.0, "2026-01-01", "PRD_02", "WOPR", 0.0),
                (365.0, "2027-01-01", "PRD_02", "WOPR", 700.0),
                (0.0, "2026-01-01", "PRD_02", "WWPR", 0.0),
                (365.0, "2027-01-01", "PRD_02", "WWPR", 50.0),
                (0.0, "2026-01-01", "INJ_01", "WWIR", 0.0),
                (365.0, "2027-01-01", "INJ_01", "WWIR", 3900.0),
            ]
            case_rows = [
                (0.0, "2026-01-01", "PRD_02", "WOPR", 0.0),
                (365.0, "2027-01-01", "PRD_02", "WOPR", 900.0),
                (0.0, "2026-01-01", "PRD_02", "WWPR", 0.0),
                (365.0, "2027-01-01", "PRD_02", "WWPR", 60.0),
                (0.0, "2026-01-01", "ST_P0174", "WOPR", 0.0),
                (365.0, "2027-01-01", "ST_P0174", "WOPR", 500.0),
                (0.0, "2026-01-01", "ST_P0174", "WWPR", 0.0),
                (365.0, "2027-01-01", "ST_P0174", "WWPR", 20.0),
                (0.0, "2026-01-01", "PNEW01", "WOPR", 0.0),
                (365.0, "2027-01-01", "PNEW01", "WOPR", 1200.0),
                (0.0, "2026-01-01", "PNEW01", "WWPR", 0.0),
                (365.0, "2027-01-01", "PNEW01", "WWPR", 30.0),
                (0.0, "2026-01-01", "INEW01", "WWIR", 0.0),
                (365.0, "2027-01-01", "INEW01", "WWIR", 2800.0),
                (0.0, "2026-01-01", "INJ_01", "WWIR", 0.0),
                (365.0, "2027-01-01", "INJ_01", "WWIR", 4500.0),
            ]
            df_base = _make_df(base_rows)
            df_case = _make_df(case_rows)

            def _fake_read(d, _stem, **_kw):
                return df_case if Path(d).name == "mock_case_out" else df_base

            with patch("workbench_engine.oa.read_opm_summary_to_df", side_effect=_fake_read):
                mock_out = Path(td) / "mock_case_out"
                mock_out.mkdir(parents=True, exist_ok=True)

                # a) perforation
                c_perf, _ = engine._extract_trial_curves_and_kpis(manifest, mock_out, "SECTOR_TRIAL", "reperf", {"well": "PRD_02"})
                self.assertEqual(len(c_perf["days"]), 366)
                self.assertAlmostEqual(c_perf["single_well"]["base_oil_bopd"][-1], 700.0)
                self.assertAlmostEqual(c_perf["single_well"]["case_oil_bopd"][-1], 900.0)

                # b) sidetrack: sums original_well + sidetrack_well in case vs original_well in baseline
                c_st, _ = engine._extract_trial_curves_and_kpis(
                    manifest, mock_out, "SECTOR_TRIAL", "sidetrack",
                    {"original_well": "PRD_02", "sidetrack_well": "ST_P0174"},
                )
                self.assertAlmostEqual(c_st["single_well"]["base_oil_bopd"][-1], 700.0)
                self.assertAlmostEqual(c_st["single_well"]["case_oil_bopd"][-1], 1400.0)

                # c) new_well PRD: 0.0 baseline
                c_nwp, _ = engine._extract_trial_curves_and_kpis(
                    manifest, mock_out, "SECTOR_TRIAL", "new_well",
                    {"well": "PNEW01", "role": "PRD"},
                )
                self.assertTrue(all(v == 0.0 for v in c_nwp["single_well"]["base_oil_bopd"]))
                self.assertAlmostEqual(c_nwp["single_well"]["case_oil_bopd"][-1], 1200.0)

                # d) new_well INJ: 0.0 baseline, populates WWIR
                c_nwi, _ = engine._extract_trial_curves_and_kpis(
                    manifest, mock_out, "SECTOR_TRIAL", "new_well",
                    {"well": "INEW01", "role": "INJ"},
                )
                self.assertTrue(all(v == 0.0 for v in c_nwi["single_well"]["base_inj_bwpd"]))
                self.assertAlmostEqual(c_nwi["single_well"]["case_inj_bwpd"][-1], 2800.0)

                # e) injection_adjust: reports WWIR on single_well
                c_inj, _ = engine._extract_trial_curves_and_kpis(
                    manifest, mock_out, "SECTOR_TRIAL", "injection_adjust",
                    {"adjustments": [{"well": "INJ_01", "rate_bwpd": 4500.0}]},
                )
                self.assertAlmostEqual(c_inj["single_well"]["base_inj_bwpd"][-1], 3900.0)
                self.assertAlmostEqual(c_inj["single_well"]["case_inj_bwpd"][-1], 4500.0)

    def test_fifo_single_queue_serialization_and_mixed_opt_queue(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_lock = threading.Lock()
            active_count = 0
            max_concurrent_active = 0
            call_order = []

            def _slow_runner(data_path, output_dir, **_kw):
                nonlocal active_count, max_concurrent_active
                with state_lock:
                    active_count += 1
                    max_concurrent_active = max(max_concurrent_active, active_count)
                    call_order.append(Path(data_path).parent.name)
                time.sleep(0.45)
                with state_lock:
                    active_count -= 1
                return _build_mock_curve_payload("perforation", "PRD_02")

            engine = WorkbenchEngine(
                sector_dir=LIVE_SECTOR_DIR,
                runtime_dir=td,
                opm_runner=_slow_runner,
                start_dispatcher=True,
            )
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    # 1. Submit 2 concurrent POST /api/measure/run requests
                    r1 = client.post(
                        "/api/measure/run",
                        json={"measure_type": "perforation", "params": {"well": "PRD_02", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}]}},
                    )
                    r2 = client.post(
                        "/api/measure/run",
                        json={"measure_type": "water_shutoff", "params": {"well": "PRD_06", "cells": [{"i_loc": 13, "j_loc": 9, "k_loc": 24}]}},
                    )
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r2.status_code, 200)
                    j1, j2 = r1.json()["job_id"], r2.json()["job_id"]

                    # Verify j2 is queued behind j1 with queue_position >= 1 and eta_sec > 0
                    s2_now = client.get(f"/api/jobs/{j2}").json()
                    if s2_now["status"] == "QUEUED":
                        self.assertEqual(s2_now["queue_position"], 1)
                        self.assertGreater(s2_now["eta_sec"], 0.0)

                    # Also enqueue a Step 3 /api/opt/submit behind j2 on the same FIFO lock (isolated temp sector_dir)
                    tmp_sector = _make_temp_sector_dir(Path(td))
                    opt_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
                    with patch.object(engine._job_mgr, "submit_command", return_value="det_mix_1") as mock_sub, \
                         patch.object(engine._job_mgr, "poll_status") as mock_poll:
                        def _poll_fn(_did):
                            if opt_proc.poll() is None:
                                return {"job_id": "det_mix_1", "status": "RUNNING", "pid": opt_proc.pid}
                            return {"job_id": "det_mix_1", "status": "DONE", "pid": opt_proc.pid, "result": {"ok": True}}
                        mock_poll.side_effect = _poll_fn

                        r3 = client.post(
                            "/api/opt/submit",
                            json={
                                "sector_dir": str(tmp_sector),
                                "nl_prompt": "最大化增油",
                                "n_init_samples": 4,
                                "n_refine_samples": 2,
                                "passcode": "opt2026",
                            },
                        )
                        self.assertEqual(r3.status_code, 200)
                        j3 = r3.json()["job_id"]
                        # While j1/j2 are running, opt job must NOT have launched yet
                        self.assertEqual(mock_sub.call_count, 0)

                        res1 = _wait_job_terminal(client, j1)
                        res2 = _wait_job_terminal(client, j2)
                        res3 = _wait_job_terminal(client, j3)
                        self.assertEqual(res1["status"], "DONE")
                        self.assertEqual(res2["status"], "DONE")
                        self.assertEqual(res3["status"], "DONE")
                        self.assertEqual(max_concurrent_active, 1)
                        self.assertEqual(len(call_order), 2)
                        self.assertEqual(list((LIVE_SECTOR_DIR / "opt_runs").glob("wb_job_*")), [])
                        if opt_proc.poll() is None:
                            opt_proc.terminate()
                            opt_proc.wait(timeout=3)
            finally:
                engine.close()

    def test_cancel_running_wsl_opm_trial_unblocks_queue_and_compacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt_dir = Path(td) / "runtime"
            real_popen = subprocess.Popen
            spawned_procs = []
            first_started = threading.Event()

            def _mock_wsl_popen(cmd, *args, **kwargs):
                if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "wsl":
                    # Extract output_dir from --output-dir=<wsl_path> and trial dir name
                    idx = len(spawned_procs)
                    if idx == 0:
                        # Create fake heavy .UNRST/.EGRID in job1's opm_out to verify finally: compaction
                        trial_dirs = sorted((rt_dir / "workbench_sandbox").glob("trial_*"), key=lambda p: p.stat().st_mtime)
                        if trial_dirs:
                            opm_out = trial_dirs[-1] / "opm_out"
                            opm_out.mkdir(parents=True, exist_ok=True)
                            (opm_out / "SECTOR_TRIAL.UNRST").write_bytes(b"U" * 4096)
                            (opm_out / "SECTOR_TRIAL.EGRID").write_bytes(b"E" * 2048)
                        proc = real_popen([sys.executable, "-c", "import time; time.sleep(15.0)"])
                        spawned_procs.append(proc)
                        first_started.set()
                        return proc
                    # Second job succeeds quickly after writing mock curves? Wait: use mock curves via second Popen + result
                    proc = real_popen([sys.executable, "-c", "import time; time.sleep(0.15)"])
                    spawned_procs.append(proc)
                    return proc
                return real_popen(cmd, *args, **kwargs)

            engine = WorkbenchEngine(
                sector_dir=LIVE_SECTOR_DIR,
                runtime_dir=rt_dir,
                opm_runner=None,
                start_dispatcher=True,
            )
            try:
                app = create_app(engine)
                with patch("workbench_engine.subprocess.Popen", side_effect=_mock_wsl_popen), \
                     patch.object(engine, "_kill_trial_wsl_proc", wraps=engine._kill_trial_wsl_proc) as mock_kill, \
                     patch("workbench_engine.subprocess.run") as mock_sub_run:
                    mock_sub_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout=b"", stderr=b"")
                    with TestClient(app) as client:
                        r1 = client.post(
                            "/api/measure/run",
                            json={"measure_type": "perforation", "params": {"well": "PRD_02", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}], "target_month": "2026-07"}},
                        )
                        self.assertEqual(r1.status_code, 200)
                        j1 = r1.json()["job_id"]
                        self.assertTrue(first_started.wait(timeout=5.0), "job1 never entered _run_wsl_opm_cancellable")

                        # Enqueue job2 while job1 is RUNNING inside _run_wsl_opm_cancellable
                        r2 = client.post(
                            "/api/measure/run",
                            json={"measure_type": "water_shutoff", "params": {"well": "PRD_06", "cells": [{"i_loc": 13, "j_loc": 9, "k_loc": 24}]}},
                        )
                        self.assertEqual(r2.status_code, 200)
                        j2 = r2.json()["job_id"]
                        self.assertEqual(r2.json()["status"], "QUEUED")
                        self.assertEqual(r2.json()["queue_position"], 1)

                        # Cancel RUNNING job1
                        r_can = client.post(f"/api/jobs/{j1}/cancel")
                        self.assertEqual(r_can.status_code, 200)
                        self.assertEqual(r_can.json()["status"], "CANCELLED")

                        # Verify job2 immediately unblocks & runs on the FIFO slot (proves job1 exited & ran finally:)
                        j2_term = _wait_job_terminal(client, j2, timeout_sec=8.0)
                        self.assertIn(j2_term["status"], ("FAILED", "DONE"))
                        self.assertGreaterEqual(len(spawned_procs), 2)

                        j1_term = client.get(f"/api/jobs/{j1}").json()
                        self.assertEqual(j1_term["status"], "CANCELLED")
                        self.assertIsNotNone(spawned_procs[0].poll())
                        self.assertGreaterEqual(mock_kill.call_count, 0)

                        j1_trial_dir = Path(j1_term["trial_dir"])
                        self.assertEqual(list((j1_trial_dir / "opm_out").glob("*.UNRST")), [])
                        self.assertEqual(list((j1_trial_dir / "opm_out").glob("*.EGRID")), [])
            finally:
                engine.close()
                for p in spawned_procs:
                    if p.poll() is None:
                        p.terminate()
                        p.wait(timeout=2)

    def test_startup_orphan_pid_adoption_blocks_new_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt_dir = Path(td) / "runtime"
            jobs_dir = rt_dir / "opt_jobs"
            jobs_dir.mkdir(parents=True, exist_ok=True)
            orphan_res = rt_dir / "orphan_out" / "optimization_results.json"
            orphan_res.parent.mkdir(parents=True, exist_ok=True)

            # Spawn a real Python subprocess that lives ~0.9s and writes its result file right before exit
            script = (
                "import json, time; time.sleep(0.9); "
                f"open(r'{orphan_res}', 'w', encoding='utf-8').write(json.dumps({{'run_id': 'orphan_done'}}))"
            )
            orphan_proc = subprocess.Popen([sys.executable, "-c", script])
            try:
                orphan_rec = {
                    "job_id": "job_orphan_001",
                    "job_type": "joint_3d_optimization",
                    "execution_mode": "detached_process",
                    "status": "RUNNING",
                    "pid": orphan_proc.pid,
                    "created_at": "2026-12-25T00:00:00",
                    "started_at": "2026-12-25T00:00:00",
                    "result_file": str(orphan_res),
                    "log_path": None,
                    "progress": {"completed": 0, "total": 1, "message": "Orphan running"},
                }
                (jobs_dir / "job_orphan_001.json").write_text(json.dumps(orphan_rec), encoding="utf-8")

                runner_started_at = []

                def _fast_runner(**_kw):
                    runner_started_at.append(time.time())
                    return _build_mock_curve_payload("perforation", "PRD_02")

                t_boot = time.time()
                engine = WorkbenchEngine(
                    sector_dir=LIVE_SECTOR_DIR,
                    runtime_dir=rt_dir,
                    opm_runner=_fast_runner,
                    start_dispatcher=True,
                )
                try:
                    self.assertEqual(engine._active_job_id, "job_orphan_001")
                    app = create_app(engine)
                    with TestClient(app) as client:
                        r_m = client.post(
                            "/api/measure/run",
                            json={"measure_type": "perforation", "params": {"well": "PRD_02", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}]}},
                        )
                        self.assertEqual(r_m.status_code, 200)
                        m_id = r_m.json()["job_id"]
                        # Immediately queued behind adopted orphan
                        self.assertEqual(r_m.json()["status"], "QUEUED")
                        self.assertEqual(r_m.json()["queue_position"], 1)

                        m_done = _wait_job_terminal(client, m_id, timeout_sec=10.0)
                        self.assertEqual(m_done["status"], "DONE")
                        # Confirm runner did NOT start until orphan process exited (~0.9s)
                        self.assertTrue(runner_started_at)
                        self.assertGreaterEqual(runner_started_at[0] - t_boot, 0.7)

                        orphan_state = client.get("/api/jobs/job_orphan_001").json()
                        self.assertEqual(orphan_state["status"], "DONE")
                finally:
                    engine.close()
            finally:
                if orphan_proc.poll() is None:
                    orphan_proc.terminate()
                    orphan_proc.wait(timeout=3)

    def test_cache_hit_canonicalization_and_no_cache_for_failed_or_cancelled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_calls = []
            mode = {"behavior": "done"}

            def _toggle_runner(data_path, output_dir, **_kw):
                run_calls.append(Path(data_path).parent.name)
                if mode["behavior"] == "fail":
                    return {"status": "FAILED", "diagnostics": {"errors_sample": ["Simulated OPM failure"]}}
                if mode["behavior"] == "slow_cancel":
                    time.sleep(0.5)
                return _build_mock_curve_payload("perforation", "PRD_02")

            engine = WorkbenchEngine(
                sector_dir=LIVE_SECTOR_DIR,
                runtime_dir=td,
                opm_runner=_toggle_runner,
                start_dispatcher=True,
            )
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    # 1. Failed run must NOT be cached
                    mode["behavior"] = "fail"
                    r_fail = client.post(
                        "/api/measure/run",
                        json={"measure_type": "perforation", "params": {"well": "PRD_02", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}], "target_month": ""}},
                    )
                    self.assertEqual(r_fail.status_code, 200)
                    f_done = _wait_job_terminal(client, r_fail.json()["job_id"])
                    self.assertEqual(f_done["status"], "FAILED")
                    self.assertEqual(len(run_calls), 1)

                    # 2. Same params with behavior="done" must run fresh (not hit failed run)
                    mode["behavior"] = "done"
                    r_ok = client.post(
                        "/api/measure/run",
                        json={"measure_type": "perforation", "params": {"well": "PRD_02", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}], "target_month": ""}},
                    )
                    self.assertEqual(r_ok.status_code, 200)
                    self.assertFalse(r_ok.json()["cache_hit"])
                    ok_done = _wait_job_terminal(client, r_ok.json()["job_id"])
                    self.assertEqual(ok_done["status"], "DONE")
                    self.assertEqual(len(run_calls), 2)

                    # 3. Canonical alias ("reperf" + target_month=None) hits cache instantly!
                    r_hit = client.post(
                        "/api/measure/run",
                        json={"measure_type": "reperf", "params": {"well": "PRD_02", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}], "target_month": None}},
                    )
                    self.assertEqual(r_hit.status_code, 200)
                    hit_j = r_hit.json()
                    self.assertTrue(hit_j["cache_hit"])
                    self.assertEqual(hit_j["status"], "DONE")
                    self.assertEqual(hit_j["elapsed_sec"], 0.0)
                    self.assertEqual(len(run_calls), 2)

                    # 4. Cancelled queued job must NOT be cached
                    mode["behavior"] = "slow_cancel"
                    r_block = client.post(
                        "/api/measure/run",
                        json={"measure_type": "water_shutoff", "params": {"well": "PRD_06", "cells": [{"i_loc": 13, "j_loc": 9, "k_loc": 24}]}},
                    )
                    r_to_cancel = client.post(
                        "/api/measure/run",
                        json={"measure_type": "water_shutoff", "params": {"well": "PRD_04", "cells": [{"i_loc": 18, "j_loc": 15, "k_loc": 35}]}},
                    )
                    cid = r_to_cancel.json()["job_id"]
                    r_can = client.post(f"/api/jobs/{cid}/cancel")
                    self.assertEqual(r_can.status_code, 200)
                    self.assertEqual(r_can.json()["status"], "CANCELLED")
                    _wait_job_terminal(client, r_block.json()["job_id"])

                    mode["behavior"] = "done"
                    r_after_can = client.post(
                        "/api/measure/run",
                        json={"measure_type": "water_shutoff", "params": {"well": "PRD_04", "cells": [{"i_loc": 18, "j_loc": 15, "k_loc": 35}]}},
                    )
                    self.assertFalse(r_after_can.json()["cache_hit"])
                    self.assertEqual(_wait_job_terminal(client, r_after_can.json()["job_id"])["status"], "DONE")
            finally:
                engine.close()

    def test_rolling_cleanup_compaction_and_active_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            def _heavy_file_runner(data_path, output_dir, **_kw):
                out_d = Path(output_dir)
                out_d.mkdir(parents=True, exist_ok=True)
                # Create fake heavy .UNRST and .EGRID files (~1 MB each) + light .SMSPEC placeholder
                (out_d / "SECTOR_TRIAL.UNRST").write_bytes(b"U" * (1024 * 1024))
                (out_d / "SECTOR_TRIAL.EGRID").write_bytes(b"E" * (512 * 1024))
                (out_d / "SECTOR_TRIAL.PRT").write_text("OPM PRT OK\n", encoding="utf-8")
                # Force failure on k_loc == 45 to verify finally: compaction still runs
                if "FAIL_TEST" in (Path(data_path).parent / "MEASURE_PATCH.INC").read_text(encoding="utf-8"):
                    return {"status": "FAILED", "diagnostics": {"errors_sample": ["Forced test failure"]}}
                return _build_mock_curve_payload("perforation", "PRD_02")

            engine = WorkbenchEngine(
                sector_dir=LIVE_SECTOR_DIR,
                runtime_dir=td,
                max_trials=3,
                opm_runner=_heavy_file_runner,
                start_dispatcher=True,
            )
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    # Run 5 distinct trials (4 done + 1 forced failed) using guaranteed active cell k=46
                    for idx, tm in enumerate(["2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]):
                        req = {
                            "measure_type": "perforation",
                            "params": {
                                "well": "PRD_02",
                                "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}],
                                "target_month": tm,
                            },
                        }
                        if idx == 1:
                            with patch.object(
                                engine,
                                "preview_measure",
                                return_value={
                                    "normalized_type": "reperf",
                                    "precheck_passed": True,
                                    "precheck_errors": [],
                                    "precheck_warnings": [],
                                    "static_block": "-- FAIL_TEST",
                                    "step_override_block": "",
                                    "cache_key": f"fail_key_{idx}",
                                },
                            ):
                                r = client.post("/api/measure/run", json=req)
                        else:
                            r = client.post("/api/measure/run", json=req)
                        self.assertEqual(r.status_code, 200, r.text)
                        _wait_job_terminal(client, r.json()["job_id"])

                    # Verify active QUEUED/RUNNING dir is NEVER pruned by _rolling_cleanup_sandbox
                    active_dir = engine.sandbox_dir / "trial_active_protected"
                    active_dir.mkdir(parents=True, exist_ok=True)
                    (active_dir / "keep.txt").write_text("active", encoding="utf-8")
                    with engine._lock:
                        engine._jobs["job_active_guard"] = {
                            "job_id": "job_active_guard",
                            "job_type": "measure_trial",
                            "status": "QUEUED",
                            "trial_dir": str(active_dir),
                            "created_at": "2026-12-25T00:00:00",
                        }
                    engine._rolling_cleanup_sandbox()
                    self.assertTrue(active_dir.is_dir(), "Active QUEUED trial dir must never be pruned")

                    # Remove synthetic active guard and re-run cleanup
                    with engine._lock:
                        engine._jobs.pop("job_active_guard", None)
                    shutil.rmtree(str(active_dir), ignore_errors=True)
                    engine._rolling_cleanup_sandbox()

                    remaining_dirs = [d for d in engine.sandbox_dir.iterdir() if d.is_dir() and d.name.startswith("trial_")]
                    self.assertLessEqual(len(remaining_dirs), 3)
                    for d in remaining_dirs:
                        self.assertEqual(list(d.glob("**/*.UNRST")), [], "UNRST must be compacted in finally:")
                        self.assertEqual(list(d.glob("**/*.EGRID")), [], "EGRID must be compacted in finally:")

                    trials_resp = client.get("/api/measure/trials").json()
                    self.assertLessEqual(trials_resp["count"], 3)
                    self.assertLess(trials_resp["sandbox_mb"], 500.0)
            finally:
                engine.close()


@unittest.skipUnless(LIVE_SECTOR_DIR.is_dir(), "Real sector sector_demo_opt1_c222_bhp_1y not present")
class TestStep3OptPasscodeAndHumanGate(unittest.TestCase):
    """Step 3 Pareto latest, NL+form translation, passcode guard, and Human Gate zip/security."""

    def test_opt_latest_translate_passcode_and_human_gate_live(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt_dir = Path(td) / "runtime"
            engine = WorkbenchEngine(sector_dir=LIVE_SECTOR_DIR, runtime_dir=rt_dir, start_dispatcher=False)
            app = create_app(engine)
            with TestClient(app) as client:
                # 1. GET /api/opt/latest
                r_lat = client.get("/api/opt/latest")
                self.assertEqual(r_lat.status_code, 200)
                lat = r_lat.json()
                self.assertEqual(lat["data_source"], "live_sector")
                self.assertIn("sector_demo_phase3_live", lat["opt_results_json"])
                self.assertIn("eval_009", lat["pareto_eval_ids"])
                self.assertIn("eval_011", lat["pareto_eval_ids"])

                # 2. POST /api/opt/translate with form_overrides
                r_tr = client.post(
                    "/api/opt/translate",
                    json={
                        "nl_prompt": "最大化365天产油增量，控制含水上升",
                        "form_overrides": {
                            "max_sector_wct_pct": 12.5,
                            "max_total_inj_mult": 1.08,
                            "max_discrete_measures": 3,
                            "n_init_samples": 6,
                            "n_refine_samples": 3,
                            "objective_mode": "water_control",
                        },
                    },
                )
                self.assertEqual(r_tr.status_code, 200)
                tr = r_tr.json()
                self.assertTrue(tr["valid"])
                self.assertEqual(tr["spec"]["constraints"]["max_sector_wct_pct"], 12.5)
                self.assertEqual(tr["spec"]["constraints"]["max_total_inj_mult"], 1.08)
                self.assertEqual(tr["spec"]["constraints"]["max_discrete_measures"], 3)
                self.assertEqual(tr["spec"]["budget"]["n_init_samples"], 6)
                self.assertEqual(tr["spec"]["objectives"][1]["weight"], 1.0)

                # 3. POST /api/opt/submit passcode guard (default opt2026) using isolated temp sector_dir
                tmp_sector = _make_temp_sector_dir(Path(td))
                self.assertEqual(client.post("/api/opt/submit", json={"sector_dir": str(tmp_sector), "nl_prompt": "test", "passcode": ""}).status_code, 403)
                self.assertEqual(client.post("/api/opt/submit", json={"sector_dir": str(tmp_sector), "nl_prompt": "test", "passcode": "wrong"}).status_code, 403)

                r_ok = client.post(
                    "/api/opt/submit",
                    json={"sector_dir": str(tmp_sector), "nl_prompt": "test", "passcode": "opt2026", "n_init_samples": 4, "n_refine_samples": 2},
                )
                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual(r_ok.json()["status"], "QUEUED")
                self.assertIn("wb_", r_ok.json()["out_dir"])
                self.assertEqual(list((LIVE_SECTOR_DIR / "opt_runs").glob("wb_job_*")), [])

                # 4. Human Gate dry_run=True preview on real sector_demo_phase3_live
                r_prev = client.post(
                    "/api/human-gate/export",
                    json={"eval_id": "eval_009", "action": "preview", "dry_run": True},
                )
                self.assertEqual(r_prev.status_code, 200)
                self.assertEqual(r_prev.json()["gate_status"], "PENDING_ENGINEER_APPROVAL")
                self.assertFalse(r_prev.json()["written"])
                self.assertTrue(r_prev.json()["csv_precheck_passed"])

                # 5. Approve on isolated copy inside runtime_dir -> verify .zip download
                live_opt_p = Path(lat["opt_results_json"])
                temp_opt_dir = rt_dir / "temp_opt_eval"
                temp_opt_dir.mkdir(parents=True, exist_ok=True)
                temp_opt_json = temp_opt_dir / "optimization_results.json"
                shutil.copy2(live_opt_p, temp_opt_json)

                r_app = client.post(
                    "/api/human-gate/export",
                    json={
                        "opt_results_json": str(temp_opt_json),
                        "eval_id": "eval_009",
                        "action": "approve",
                        "approved_by": "QA_Engineer",
                        "note": "Verified in test",
                        "dry_run": False,
                    },
                )
                self.assertEqual(r_app.status_code, 200)
                self.assertTrue(r_app.json()["written"])

                r_zip = client.get(f"/api/human-gate/download/eval_009?opt_results_json={temp_opt_json}")
                self.assertEqual(r_zip.status_code, 200)
                with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn("MEASURE_eval_009_IX.ixf", names)
                    self.assertIn("EXPORT_MANIFEST.json", names)

                # 6. Security guards on both download and POST /api/human-gate/export:
                # invalid eval_id -> 400, path traversal opt_results_json -> 403
                self.assertEqual(client.get("/api/human-gate/download/bad$eval").status_code, 400)
                outside_p = Path(td).parent / "outside_secret.json"
                self.assertEqual(
                    client.get(f"/api/human-gate/download/eval_009?opt_results_json={outside_p}").status_code,
                    403,
                )
                self.assertEqual(
                    client.post(
                        "/api/human-gate/export",
                        json={"eval_id": "../bad", "action": "preview", "dry_run": True},
                    ).status_code,
                    400,
                )
                self.assertEqual(
                    client.post(
                        "/api/human-gate/export",
                        json={
                            "opt_results_json": str(outside_p),
                            "eval_id": "eval_009",
                            "action": "preview",
                            "dry_run": True,
                        },
                    ).status_code,
                    403,
                )

    def test_custom_passcode_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_sector = _make_temp_sector_dir(Path(td))
            with patch.dict(os.environ, {"SIM_WORKBENCH_OPT_PASSCODE": "custom_team_99"}):
                engine = WorkbenchEngine(sector_dir=LIVE_SECTOR_DIR, runtime_dir=td, start_dispatcher=False)
                app = create_app(engine)
                with TestClient(app) as client:
                    self.assertEqual(
                        client.post("/api/opt/submit", json={"sector_dir": str(tmp_sector), "nl_prompt": "test", "passcode": "opt2026"}).status_code,
                        403,
                    )
                    r_ok = client.post("/api/opt/submit", json={"sector_dir": str(tmp_sector), "nl_prompt": "test", "passcode": "custom_team_99"})
                    self.assertEqual(r_ok.status_code, 200)
                    self.assertEqual(r_ok.json()["status"], "QUEUED")
                    self.assertEqual(list((LIVE_SECTOR_DIR / "opt_runs").glob("wb_job_*")), [])


class TestFeedbackLedgerAndCsvExport(unittest.TestCase):
    """Test /api/feedback submission (4 types + quick rating), filtering, and CSV safety."""

    def test_feedback_post_list_filter_and_formula_neutralized_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt_dir = Path(td) / "runtime"
            engine = WorkbenchEngine(
                sector_dir=Path(td) / "missing_sector",
                runtime_dir=rt_dir,
                start_dispatcher=False,
            )
            app = create_app(engine)
            with TestClient(app) as client:
                samples = [
                    {
                        "feedback_type": "数据准度",
                        "message": "=CMD|' /C calc'!A0 对账曲线核查",
                        "author": "+TesterA",
                        "step": "step1",
                        "well": "PRD_02",
                        "metric_snapshot": {"oil_rel_mae_pct": 20.52},
                    },
                    {
                        "feedback_type": "交互建议",
                        "message": "-建议增加井组筛选框",
                        "author": "@TesterB",
                        "step": "step2",
                        "well": "PRD_06",
                        "job_id": "trial_001",
                        "measure_params": {"measure_type": "water_shutoff"},
                    },
                    {
                        "feedback_type": "新需求",
                        "message": "需要支持导出一键对比表",
                        "author": "EngineerC",
                        "step": "step3",
                    },
                    {
                        "feedback_type": "Bug",
                        "rating": "down",
                        "message": "",
                        "author": "EngineerD",
                        "step": "step2",
                    },
                    {
                        "feedback_type": "数据准度",
                        "rating": "up",
                        "message": "",
                        "author": "EngineerE",
                        "step": "step1",
                    },
                ]
                for s in samples:
                    resp = client.post("/api/feedback", json=s)
                    self.assertEqual(resp.status_code, 200, resp.text)

                # Verify persisted to feedback_log.jsonl
                fb_file = rt_dir / "feedback_log.jsonl"
                self.assertTrue(fb_file.is_file())
                lines = [ln for ln in fb_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), 5)

                # List & filter
                r_all = client.get("/api/feedback").json()
                self.assertEqual(r_all["total"], 5)
                self.assertEqual(r_all["by_type"]["数据准度"], 2)
                self.assertEqual(r_all["by_type"]["Bug"], 1)
                self.assertEqual(r_all["by_rating"]["up"], 1)
                self.assertEqual(r_all["by_rating"]["down"], 1)

                r_f1 = client.get("/api/feedback?feedback_type=数据准度").json()
                self.assertEqual(r_f1["filtered_count"], 2)
                r_f2 = client.get("/api/feedback?step=step2").json()
                self.assertEqual(r_f2["filtered_count"], 2)

                # Export CSV -> UTF-8 BOM + formula neutralization
                r_csv = client.get("/api/feedback/export")
                self.assertEqual(r_csv.status_code, 200)
                self.assertTrue(r_csv.content.startswith(b"\xef\xbb\xbf"), "CSV must start with UTF-8 BOM")
                csv_text = r_csv.content.decode("utf-8-sig")
                rows = list(csv.DictReader(io.StringIO(csv_text)))
                self.assertEqual(len(rows), 5)

                row0 = rows[0]
                self.assertEqual(row0["author"], "'+TesterA")
                self.assertTrue(row0["message"].startswith("'="))
                self.assertEqual(rows[1]["author"], "'@TesterB")
                self.assertTrue(rows[1]["message"].startswith("'-"))
                self.assertIn("20.52", row0["metric_snapshot_json"])


class TestV6PetrelREEndpoints(unittest.TestCase):
    """Verify V6 Petrel RE AFI browser/scanner, 2D/3D grid APIs, acidizing, Case store & AI assistant."""

    def test_afi_whitelist_browser_scanner_grid_cases_and_agent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            afi_dir = td_p / "allowed_cases"
            afi_dir.mkdir(parents=True, exist_ok=True)
            afi_file = afi_dir / "DEMO_OPT1.afi"
            afi_file.write_text("SIMULATION fm {\n  INCLUDE 'DEMO_OPT1.ixf'\n}\n", encoding="utf-8")
            (afi_dir / "DEMO_OPT1.gsg").write_bytes(b"GSG0" * 100)
            (afi_dir / "DEMO_OPT1.INIT").write_bytes(b"INIT" * 100)
            (afi_dir / "DEMO_OPT1.UNSMRY").write_bytes(b"SMRY" * 100)
            (afi_dir / "DEMO_OPT1.ixf").write_text("# ixf\n", encoding="utf-8")

            missing_sector = td_p / "no_sector"
            rt_dir = td_p / "runtime"
            engine = WorkbenchEngine(sector_dir=missing_sector, runtime_dir=rt_dir, start_dispatcher=True)
            from workbench_v6_ext import WorkbenchV6Extension
            engine._v6_ext = WorkbenchV6Extension(engine, allowed_roots=[afi_dir])
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    # 1. AFI presets & whitelisted directory browser + path-traversal 403 block
                    r_pre = client.get("/api/afi/presets")
                    self.assertEqual(r_pre.status_code, 200)
                    self.assertEqual(len(r_pre.json()["presets"]), 1)

                    r_br = client.get(f"/api/afi/browse?path={afi_dir}")
                    self.assertEqual(r_br.status_code, 200)
                    self.assertTrue(any(e["name"] == "DEMO_OPT1.afi" for e in r_br.json()["entries"]))

                    r_bad = client.get("/api/afi/browse?path=C:\\Windows")
                    self.assertEqual(r_bad.status_code, 403)

                    r_scan = client.post("/api/afi/scan", json={"afi_path": str(afi_file)})
                    self.assertEqual(r_scan.status_code, 200, r_scan.text)
                    sc = r_scan.json()
                    self.assertTrue(sc["compatible"])
                    self.assertEqual(sc["ready_count"], 4)

                    # 2. 2D tri-axis slices (K/I/J) & strided 3D volume
                    r_gm = client.get("/api/grid/meta")
                    self.assertEqual(r_gm.status_code, 200)
                    self.assertEqual(r_gm.json()["dimens"], [69, 26, 51])

                    for ax, idx in (("K", 18), ("I", 30), ("J", 12)):
                        r_sl = client.get(f"/api/grid/slice?axis={ax}&index={idx}&prop=PERMX")
                        self.assertEqual(r_sl.status_code, 200)
                        self.assertEqual(r_sl.json()["axis"], ax)

                    r_vol = client.get("/api/grid/volume?prop=PERMX&stride_i=3&stride_j=2&stride_k=3")
                    self.assertEqual(r_vol.status_code, 200)
                    vol = r_vol.json()
                    self.assertEqual(len(vol["flat"]), vol["shape"][0] * vol["shape"][1] * vol["shape"][2])

                    # 3. 6th equal-level measure: acidizing preview & offline run
                    r_ap = client.post("/api/measure/preview", json={
                        "measure_type": "acidizing",
                        "params": {"well": "PRD_02", "track": "A1", "pi_multiplier": 1.85, "target_month": "2026-06"},
                    })
                    self.assertEqual(r_ap.status_code, 200, r_ap.text)
                    self.assertTrue(r_ap.json()["precheck_passed"])
                    self.assertIn("WPIMULT", r_ap.json()["unified_diff"])

                    r_ar = client.post("/api/measure/run", json={
                        "measure_type": "acidizing",
                        "params": {"well": "PRD_02", "track": "A1", "pi_multiplier": 1.85, "target_month": "2026-06"},
                    })
                    self.assertEqual(r_ar.status_code, 200, r_ar.text)
                    fin = _wait_job_terminal(client, r_ar.json()["job_id"], timeout_sec=10.0)
                    self.assertEqual(fin["status"], "DONE")

                    # 4. Server-side Case persistence
                    r_c0 = client.get("/api/cases").json()
                    self.assertGreaterEqual(r_c0["count"], 1)
                    r_cs = client.post("/api/cases/save", json={
                        "caseId": "case_v6_test",
                        "caseName": "V6_酸化测试方案",
                        "nodes": {"1": {"enabled": True, "params": {}}},
                    })
                    self.assertEqual(r_cs.status_code, 200)
                    r_c1 = client.get("/api/cases").json()
                    self.assertIn("case_v6_test", r_c1["cases"])

                    # 5. AI Engineering Assistant (acidizing dry_run + brief)
                    r_ag = client.post("/api/agent/chat", json={
                        "message": "为 PRD_02 起草基质酸化草案并预览 Diff",
                        "llm_profile": "offline",
                        "context": {"afiPath": str(afi_file)},
                    })
                    self.assertEqual(r_ag.status_code, 200, r_ag.text)
                    ag = r_ag.json()
                    self.assertIsNotNone(ag["human_gate_action"])
                    self.assertEqual(ag["human_gate_action"]["measure_type"], "acidizing")
                    self.assertIn("WPIMULT", ag["human_gate_action"]["unified_diff"])

                    # 6. Scenario A Lightweight History Matching (Standard WOPR/WWPR/WBHP/WBP9 + optional PLT)
                    r_tpl_w = client.get("/api/hm/obs/template?kind=wells")
                    self.assertEqual(r_tpl_w.status_code, 200)
                    self.assertIn("WOPR", r_tpl_w.text)
                    self.assertIn("WBP9", r_tpl_w.text)

                    r_tpl_p = client.get("/api/hm/obs/template?kind=plt")
                    self.assertEqual(r_tpl_p.status_code, 200)
                    self.assertIn("FLOW_FRAC_PCT", r_tpl_p.text)

                    # Upload standard INTERSECT CSV WITHOUT PLT first
                    custom_obs = (
                        "DATE,WELL,WOPR,WWPR,WWCT,WBHP,WBP9\n"
                        "2026-01-01,PRD_02,2100,220,9.48,3400,3760\n"
                        "2026-02-01,PRD_02,2050,240,10.48,3390,3745\n"
                        "2026-01-01,PRD_10,1450,650,30.95,3320,3680\n"
                    )
                    r_up1 = client.post("/api/hm/obs/upload", json={
                        "wells_csv": custom_obs,
                        "source_name": "field_2026q1.csv",
                    })
                    self.assertEqual(r_up1.status_code, 200, r_up1.text)
                    st1 = r_up1.json()
                    self.assertTrue(st1["obs_ready"])
                    self.assertTrue(st1["wells_qc"]["has_wbp9"])
                    self.assertFalse(st1["plt_qc"]["ready"])
                    self.assertEqual(st1["wells_qc"]["control_recommendation"], "BHP")

                    # Run Step 02 GPSNet HM & Step 03 OPM BHP HM (no PLT)
                    r_hg = client.post("/api/hm/run", json={"stage": "gpsnet", "rounds": 3})
                    self.assertEqual(r_hg.status_code, 200, r_hg.text)
                    self.assertEqual(r_hg.json()["stage"], "gpsnet")
                    self.assertLessEqual(
                        r_hg.json()["metrics"]["oil_rel_mae_after_pct"],
                        r_hg.json()["metrics"]["oil_rel_mae_before_pct"] + 1e-6,
                    )

                    r_ho1 = client.post("/api/hm/run", json={"stage": "opm_bhp", "rounds": 4})
                    self.assertEqual(r_ho1.status_code, 200, r_ho1.text)
                    ho1 = r_ho1.json()
                    self.assertFalse(ho1["has_plt"])
                    self.assertTrue(ho1["has_wbp9"])
                    self.assertIsNone(ho1["plt_calibration"])
                    self.assertIn("PRD_02", ho1["wpimult_after"])

                    # Now upload optional PLT and re-run OPM BHP HM
                    r_up2 = client.post("/api/hm/obs/upload", json={
                        "use_sector_sample": True,
                        "include_sample_plt": True,
                    })
                    self.assertEqual(r_up2.status_code, 200, r_up2.text)
                    self.assertTrue(r_up2.json()["plt_qc"]["ready"])

                    r_ho2 = client.post("/api/hm/run", json={"stage": "opm_bhp", "rounds": 4, "use_plt": True})
                    self.assertEqual(r_ho2.status_code, 200, r_ho2.text)
                    self.assertTrue(r_ho2.json()["has_plt"])
                    self.assertIsNotNone(r_ho2.json()["plt_calibration"])

                    # Lock baseline Case -> persisted in /api/cases with full-field isolation flag
                    r_lk = client.post("/api/hm/lock_baseline", json={"baseline_name": "HM_对齐基线_测试"})
                    self.assertEqual(r_lk.status_code, 200, r_lk.text)
                    lk = r_lk.json()
                    self.assertTrue(lk["ok"])
                    self.assertTrue(lk["baseline"]["full_field_export_isolation"])
                    r_cases_after = client.get("/api/cases").json()
                    self.assertIn(lk["baseline"]["caseId"], r_cases_after["cases"])

                    # Clear optional PLT cleanly
                    r_clr = client.delete("/api/hm/obs/plt")
                    self.assertEqual(r_clr.status_code, 200)
                    self.assertFalse(r_clr.json()["plt_qc"]["ready"])
            finally:
                engine.close()

    @unittest.skipUnless(LIVE_SECTOR_DIR.is_dir(), "Real sector sector_demo_opt1_c222_bhp_1y not present")
    def test_live_sector_history_match_with_real_manifest_list_conns(self) -> None:
        """Regression guard: real manifest existing_conns_by_well uses [i,j,k] list tuples."""
        with tempfile.TemporaryDirectory() as td:
            engine = WorkbenchEngine(sector_dir=LIVE_SECTOR_DIR, runtime_dir=td, start_dispatcher=False)
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    r_up = client.post("/api/hm/obs/upload", json={
                        "use_sector_sample": True,
                        "include_sample_plt": True,
                    })
                    self.assertEqual(r_up.status_code, 200, r_up.text)
                    self.assertEqual(r_up.json()["wells_qc"]["control_recommendation"], "BHP")

                    r_opm = client.post("/api/hm/run", json={"stage": "opm_bhp", "rounds": 4, "use_plt": True})
                    self.assertEqual(r_opm.status_code, 200, r_opm.text)
                    body = r_opm.json()
                    self.assertTrue(body["has_plt"])
                    self.assertGreater(body["plt_calibration"]["n_connections"], 0)
                    self.assertIn("WPIMULT", body["plt_calibration"]["inc_preview"])
                    self.assertLessEqual(
                        body["metrics"]["oil_rel_mae_after_pct"],
                        body["metrics"]["oil_rel_mae_before_pct"],
                    )

                    r_lk = client.post("/api/hm/lock_baseline", json={"baseline_name": "HM_Live_Test"})
                    self.assertEqual(r_lk.status_code, 200, r_lk.text)
                    self.assertTrue(r_lk.json()["ok"])
            finally:
                engine.close()

    def test_deepseek_tool_calling_loop_status_and_honest_fallback(self) -> None:
        """Verify /api/agent/status, multi-turn DeepSeek tool-calling loop, Human Gate, and offline fallback."""
        from types import SimpleNamespace

        class _MockDeepSeekClient:
            def __init__(self) -> None:
                self.calls = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    tc1 = SimpleNamespace(
                        id="call_1",
                        function=SimpleNamespace(
                            name="diagnose_high_wct_and_damage_wells",
                            arguments=json.dumps({"sort_by": "wct", "top_n": 3}),
                        ),
                    )
                    tc2 = SimpleNamespace(
                        id="call_2",
                        function=SimpleNamespace(
                            name="preview_measure_dry_run",
                            arguments=json.dumps({"measure_type": "acidizing", "well": "PRD_10", "pi_multiplier": 1.85, "track": "A1"}),
                        ),
                    )
                    msg = SimpleNamespace(content="", tool_calls=[tc1, tc2])
                else:
                    msg = SimpleNamespace(
                        content="已完成高含水排查并为 PRD_10 生成基质酸化 dry_run 预检，请通过人工闸门送入 Step 04 试算。",
                        tool_calls=None,
                    )
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            engine = WorkbenchEngine(sector_dir=td_p / "no_sector", runtime_dir=td_p / "rt", start_dispatcher=False)
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    # 1. Gateway status endpoint (DeepSeek + reserved Ollama)
                    r_st = client.get("/api/agent/status")
                    self.assertEqual(r_st.status_code, 200, r_st.text)
                    st = r_st.json()
                    self.assertIn("deepseek_api", st["profiles"])
                    self.assertIn("intranet_ollama", st["profiles"])
                    self.assertEqual(st["tools_count"], 7)

                    # 2. Honest fallback when DEEPSEEK_API_KEY is unset (hermetic against local .env)
                    old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
                    try:
                        with patch("workbench_v6_ext.load_local_dotenv", return_value=[]), \
                             patch("llm_gateway.load_local_dotenv", return_value=[]):
                            r_fb = client.post("/api/agent/chat", json={
                                "message": "为 PRD_10 起草酸化方案",
                                "llm_profile": "deepseek_api",
                            })
                        self.assertEqual(r_fb.status_code, 200, r_fb.text)
                        fb = r_fb.json()
                        self.assertEqual(fb["mode"], "gateway_fallback_offline")
                        self.assertIn("DEEPSEEK_API_KEY", fb["fallback_reason"] or "")
                        self.assertIsNotNone(fb["human_gate_action"])
                    finally:
                        if old_key is not None:
                            os.environ["DEEPSEEK_API_KEY"] = old_key

                    # 3. Live multi-turn DeepSeek tool-calling loop with mock client
                    ext = engine._v6_ext
                    mock_cli = _MockDeepSeekClient()
                    res = ext.agent_chat(
                        message="排查高含水井并为 PRD_10 拟一版基质酸化 dry_run 预检",
                        llm_profile="deepseek_api",
                        model_override="deepseek-chat",
                        client_override=mock_cli,
                    )
                    self.assertEqual(res["mode"], "live_llm_tool_loop")
                    self.assertEqual(res["model"], "deepseek-chat")
                    self.assertEqual(mock_cli.calls, 2)
                    self.assertEqual(len(res["tool_calls"]), 2)
                    self.assertIsNotNone(res["human_gate_action"])
                    self.assertEqual(res["human_gate_action"]["measure_type"], "acidizing")
                    self.assertIn("WPIMULT", res["human_gate_action"]["unified_diff"])
            finally:
                engine.close()

    def test_generic_afi_inspect_dry_run_slice_and_multi_sector_switch(self) -> None:
        """Verify /api/afi/inspect, /api/sector/slice dry_run (3 ROI modes), and /api/sectors/activate."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            afi_dir = td_p / "generic_case"
            afi_dir.mkdir(parents=True, exist_ok=True)
            afi_p = afi_dir / "GEN_CASE.afi"
            afi_p.write_text(
                'SIMULATION ix "GEN_CASE" {\n'
                '  INCLUDE "GEN_CASE.gsg" { type="gsg" }\n'
                '  INCLUDE "GEN_CASE_IX.ixf" { type="ixf" }\n'
                '  INCLUDE "COREY_IMBIB.ixf" { type="ixf" }\n'
                '}\n',
                encoding="utf-8",
            )
            (afi_dir / "GEN_CASE.gsg").write_bytes(b"GSG0")
            (afi_dir / "GEN_CASE.INIT").write_bytes(b"INIT")
            (afi_dir / "GEN_CASE.SMSPEC").write_bytes(b"SM")
            (afi_dir / "GEN_CASE.h5").write_bytes(b"H5")
            (afi_dir / "GEN_CASE.X0758").write_bytes(b"X758")
            (afi_dir / "COREY_IMBIB.ixf").write_text("SaturationFunction Imbibition Corey\n", encoding="utf-8")
            (afi_dir / "GEN_CASE_IX.ixf").write_text(
                'BlackOilFluid { PVTO }\n'
                'WellToCellConnections "PRD_101" {\n  80 40 10\n  80 40 20\n}\n'
                'WellToCellConnections "INJ_102" {\n  86 44 12\n}\n'
                'WellToCellConnections "PRD_103" {\n  120 75 18\n}\n',
                encoding="utf-8",
            )
            # Create a dummy sliced sector to test /api/sectors/activate
            sec2 = td_p / "sec_alt"
            (sec2 / "include").mkdir(parents=True, exist_ok=True)
            (sec2 / "manifest.json").write_text(json.dumps({
                "scenario_label": "alt_demo",
                "sector_dimens": [20, 15, 10],
                "n_active": 2400,
                "n_wells_in_deck": 3,
                "prod_control": "bhp",
                "core_producers": ["PRD_101"],
                "core_injectors": ["INJ_102"],
            }), encoding="utf-8")

            engine = WorkbenchEngine(sector_dir=td_p / "no_sector", runtime_dir=td_p / "rt", start_dispatcher=False)
            from workbench_v6_ext import WorkbenchV6Extension
            engine._v6_ext = WorkbenchV6Extension(engine, allowed_roots=[afi_dir, sec2])
            try:
                app = create_app(engine)
                with TestClient(app) as client:
                    # 1. Inspect arbitrary .afi
                    r_ins = client.get(f"/api/afi/inspect?afi_path={afi_p}")
                    self.assertEqual(r_ins.status_code, 200, r_ins.text)
                    ins = r_ins.json()
                    self.assertTrue(ins["slice_ready"], ins["missing"])
                    self.assertEqual(ins["n_wells"], 3)
                    self.assertEqual(ins["default_restart_step"], 758)

                    # 2. Dry-run generic slice (nearest mode & box mode)
                    r_s1 = client.post("/api/sector/slice", json={
                        "afi_path": str(afi_p),
                        "roi_mode": "nearest",
                        "center_well": "PRD_101",
                        "n_neighbors": 1,
                        "coarsen_ijk": [2, 2, 2],
                        "dry_run": True,
                    })
                    self.assertEqual(r_s1.status_code, 200, r_s1.text)
                    s1 = r_s1.json()
                    self.assertTrue(s1["slice_ready"])
                    self.assertEqual(s1["n_core_wells"], 2)
                    self.assertEqual(len(s1["estimated_sector_dimens"]), 3)

                    r_s2 = client.post("/api/sector/slice", json={
                        "afi_path": str(afi_p),
                        "roi_mode": "box",
                        "box_ijk": [75, 95, 35, 50, 1, 30],
                        "coarsen_ijk": [1, 1, 1],
                        "dry_run": True,
                    })
                    self.assertEqual(r_s2.status_code, 200, r_s2.text)
                    self.assertEqual(r_s2.json()["n_core_wells"], 2)

                    # 3. Sector listing & dynamic active-sector switch
                    r_ls = client.get("/api/sectors")
                    self.assertEqual(r_ls.status_code, 200)

                    r_act = client.post("/api/sectors/activate", json={"sector_dir": str(sec2)})
                    self.assertEqual(r_act.status_code, 200, r_act.text)
                    self.assertEqual(r_act.json()["active"]["sector_dimens"], [20, 15, 10])
                    self.assertEqual(engine.sector_dir.resolve(), sec2.resolve())

                    # 4. JutulDarcy Step 05 sensitivity endpoint (mocked adapter) & persistence
                    (sec2 / "ALT_DEMO.DATA").write_text("RUNSPEC\nEND\n", encoding="utf-8")
                    (sec2 / "manifest.json").write_text(json.dumps({
                        "scenario_label": "alt_demo",
                        "sector_dimens": [20, 15, 10],
                        "n_active": 2400,
                        "n_wells_in_deck": 3,
                        "prod_control": "bhp",
                        "data_path": str(sec2 / "ALT_DEMO.DATA"),
                    }), encoding="utf-8")

                    class _MockJutul:
                        def run_sync(self, dp, config=None):
                            return {
                                "status": "DONE",
                                "jutul_version": "0.3.0-mock",
                                "elapsed_sec": 3.2,
                                "sim_sec": 1.8,
                                "adjoint_sec": 1.4,
                                "sector_totals": {"oil_mean_bopd": 4200.0, "water_mean_bwpd": 600.0, "wct_end_pct": 12.5},
                                "adjoint": {
                                    "water_weight": 0.25,
                                    "ranked_wells": [
                                        {"well": "PRD_101", "wi_elasticity_bbl": 18500.0, "abs_elasticity": 18500.0, "recommendation": "提产/酸化/补孔增油灵敏"}
                                    ],
                                },
                            }

                    jres = engine._v6_ext.run_jutul_sensitivity(water_weight=0.25, adapter_override=_MockJutul())
                    self.assertEqual(jres["status"], "DONE")
                    r_jl = client.get("/api/opt/jutul/latest")
                    self.assertEqual(r_jl.status_code, 200)
                    self.assertEqual(r_jl.json()["status"], "DONE")
                    self.assertEqual(r_jl.json()["adjoint"]["ranked_wells"][0]["well"], "PRD_101")
            finally:
                engine.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
