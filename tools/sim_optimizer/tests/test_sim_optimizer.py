#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated unit & integration tests for Phase 3 sim_optimizer."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest

TESTS_DIR = Path(__file__).resolve().parent
OPT_DIR = TESTS_DIR.parent
TOOLS_DIR = OPT_DIR.parent
SECTOR_DIR = TOOLS_DIR / "sector_builder"
PARSER_DIR = TOOLS_DIR / "intersect_parser"

for _p in (str(PARSER_DIR), str(SECTOR_DIR), str(OPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ecl_common  # noqa: E402
import numpy as np  # noqa: E402

import auto_heal as ah  # noqa: E402
import joint_optimizer as jo  # noqa: E402
import spec_and_solver as ss  # noqa: E402


class TestSpecSolverAndJobs(unittest.TestCase):
    def test_solver_adapter_registry_and_jutul_stub(self):
        opm = ss.get_solver_adapter("opm_flow")
        self.assertEqual(opm.name, "opm_flow")
        gps = ss.get_solver_adapter("pymrst_gpsnet")
        self.assertTrue(gps.supports_adjoint)
        jutul = ss.get_solver_adapter("jutul_darcy")
        self.assertTrue(jutul.supports_adjoint)
        res = jutul.run_sync("dummy.DATA")
        self.assertIn(res["status"], ("NOT_INSTALLED", "READY"))

    def test_background_job_manager_lifecycle(self):
        td = Path(tempfile.mkdtemp(prefix="test_simopt_jobs_"))
        try:
            mgr = ss.BackgroundJobManager(td)

            def _dummy_job(x: int = 5, progress_cb=None):
                if progress_cb:
                    progress_cb(1, 2, "halfway")
                time.sleep(0.05)
                if progress_cb:
                    progress_cb(2, 2, "done")
                return {"doubled": x * 2}

            jid = mgr.submit("dummy_opt", _dummy_job, kwargs={"x": 21})
            final = mgr.wait_for(jid, timeout_sec=10.0)
            self.assertEqual(final["status"], "DONE")
            self.assertEqual(final["result"]["doubled"], 42)
            self.assertEqual(final["progress"]["completed"], 2)
            self.assertGreaterEqual(len(mgr.list_jobs()), 1)
        finally:
            shutil.rmtree(str(td), ignore_errors=True)


class TestAutoHeal(unittest.TestCase):
    def test_diagnose_and_sanitize_two_fault_types(self):
        # Fault 1: ParallelWellInfo 0-based inactive cell (28,25,42) -> 1-based (29,26,43) + valid cell kept
        log1 = "Error: [ParallelWellInfo.cpp:829] Cells with these i,j,k indices were not found in grid (well = PRD_02): 28,25,42"
        d1 = ah.diagnose_opm_failure(raw_text=log1)
        self.assertEqual(d1["primary_category"], "INACTIVE_OR_PINCHED_CELL")
        self.assertEqual(d1["findings"][0]["cell_1based"], [29, 26, 43])

        patch1 = (
            "-- BEGIN_SIM_MCP_PATCH:measure_ops\n"
            "COMPDAT\n"
            "  'PRD_02' 29 26 43 43 'OPEN' 1* 5.0 0.708 /\n"
            "  'PRD_02' 43 23 46 46 'OPEN' 1* 5.595 0.708 /\n"
            "/\n"
            "-- END_SIM_MCP_PATCH:measure_ops\n"
        )
        fixed1, acts1 = ah._sanitize_measure_patch_text(patch1, d1, (69, 26, 51))
        self.assertGreaterEqual(len(acts1), 1)
        self.assertIn("AUTO-HEAL REMOVED INVALID CELL", fixed1)
        self.assertIn("'PRD_02' 43 23 46 46", fixed1)

        # Fault 2: Unknown keyword + negative BHP in WCONPROD
        log2 = "Error: Unrecognized keyword BOGUS_KW in file: include/MEASURE_PATCH.INC line 2"
        d2 = ah.diagnose_opm_failure(raw_text=log2)
        self.assertEqual(d2["primary_category"], "DECK_SYNTAX_OR_KEYWORD")

        patch2 = (
            "-- BEGIN_SIM_MCP_PATCH:measure_ops\n"
            "BOGUS_KW\n"
            "  1 2 /\n"
            "/\n"
            "WCONPROD\n"
            "  'PRD_02' 'OPEN' 'BHP' 5* -500.0 /\n"
            "/\n"
            "-- END_SIM_MCP_PATCH:measure_ops\n"
        )
        fixed2, acts2 = ah._sanitize_measure_patch_text(patch2, d2, (69, 26, 51))
        self.assertGreaterEqual(len(acts2), 2)
        self.assertIn("AUTO-HEAL REMOVED UNKNOWN KEYWORD", fixed2)
        self.assertIn("2200.00", fixed2)
        # Verify high legitimate liquid rate (15000.0) in WCONPROD is NOT mangled by P1-2 regex!
        patch_hi = (
            "-- BEGIN_SIM_MCP_PATCH:measure_ops\n"
            "WCONPROD\n"
            "  'PRD_02' 'OPEN' 'LRAT' 3* 15000.0 1* 2500.0 /\n"
            "/\n"
            "-- END_SIM_MCP_PATCH:measure_ops\n"
        )
        fixed_hi, acts_hi = ah._sanitize_measure_patch_text(patch_hi, d2, (69, 26, 51))
        self.assertIn("15000.0", fixed_hi)
        self.assertEqual(len(acts_hi), 0)

    def test_detached_process_job_and_intersect_exporter_preview(self):
        td = Path(tempfile.mkdtemp(prefix="test_simopt_det_"))
        try:
            mgr = ss.BackgroundJobManager(td)
            res_f = td / "done.json"
            cmd = [sys.executable, "-c", "import json; open(r'{}','w').write(json.dumps({{'ok': True}}))".format(str(res_f))]
            jid = mgr.submit_command("detached_test", cmd=cmd, result_file=res_f)
            for _ in range(40):
                st = mgr.poll_status(jid)
                if st["status"] in ("DONE", "FAILED"):
                    break
                time.sleep(0.1)
            self.assertEqual(st["status"], "DONE")
            self.assertTrue(st["result"]["ok"])
        finally:
            shutil.rmtree(str(td), ignore_errors=True)

        # Test P1-3 Human Gate preview on verified Phase 3 optimization results (read-only dry_run=True!)
        opt_p = SECTOR_DIR / "runs" / "sector_demo_opt1_bhp_1y" / "opt_runs" / "sector_demo_phase3" / "optimization_results.json"
        if opt_p.is_file():
            import intersect_exporter as ie
            prev = ie.approve_and_export_intersect_bundle(opt_p, eval_id="eval_009", action="preview", dry_run=True)
            self.assertEqual(prev["gate_status"], "PENDING_ENGINEER_APPROVAL")
            self.assertFalse(prev["written"])
            self.assertTrue(prev["csv_precheck_passed"])
            self.assertIn("MODEL_DEFINITION", prev["ixf_snippet_preview"])
            self.assertGreaterEqual(len(prev["mapped_global_measures"]), 1)


class TestSurrogateParetoAndVerifiedLiveOutputs(unittest.TestCase):
    def test_ridge_surrogate_and_pareto_nondominated(self):
        rng = np.random.RandomState(7)
        X = rng.uniform(0.7, 1.3, size=(12, 4))
        y = 300.0 * X[:, 0] - 120.0 * X[:, 1] + 50.0 * X[:, 2] + 10.0
        m = jo._fit_ridge_surrogate(X, y, alpha=0.05)
        self.assertGreater(m["train_r2"], 0.95)
        pred = jo._predict_ridge(m, X)
        self.assertLess(float(np.max(np.abs(pred - y))), 15.0)

        # Pareto test: maximize oil, minimize water
        pts = [(100.0, 50.0), (200.0, 80.0), (150.0, 90.0), (50.0, -100.0)]
        nd = jo._is_pareto_nondominated(pts)
        # (150, 90) is dominated by (200, 80); the other 3 are non-dominated
        self.assertEqual(nd, [True, True, False, True])

    def test_verified_live_phase3_artifacts(self):
        heal_p = SECTOR_DIR / "runs" / "sector_demo_opt1_bhp_1y" / "opt_runs" / "auto_heal_live" / "auto_heal_report.json"
        opt_p = SECTOR_DIR / "runs" / "sector_demo_opt1_bhp_1y" / "opt_runs" / "sector_demo_phase3" / "optimization_results.json"
        if heal_p.is_file():
            hr = json.loads(heal_p.read_text(encoding="utf-8"))
            self.assertTrue(hr["fault_1_oob_cell"]["healed"], hr)
            self.assertTrue(hr["fault_2_bad_bhp_and_kw"]["healed"], hr)
        if opt_p.is_file():
            orr = json.loads(opt_p.read_text(encoding="utf-8"))
            self.assertGreaterEqual(orr["n_done"], 10)
            self.assertGreaterEqual(len(orr["pareto_eval_ids"]), 1)
            self.assertGreaterEqual(len(orr["top3_finalists"]), 1)
            self.assertTrue(Path(orr["pareto_png"]).is_file())
            self.assertTrue(Path(orr["decision_html"]).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
