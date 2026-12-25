#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated unit & integration tests for Phase 2 sector_builder."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
SECTOR_DIR = TESTS_DIR.parent
TOOLS_DIR = SECTOR_DIR.parent
PARSER_DIR = TOOLS_DIR / "intersect_parser"
for p_str in (str(PARSER_DIR), str(SECTOR_DIR)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

import ecl_common  # noqa: E402
import numpy as np  # noqa: E402

import cards_and_props as cp  # noqa: E402
import measure_templates as mt  # noqa: E402
import opm_adapter as oa  # noqa: E402
import reconcile_sector as rs  # noqa: E402

CASE_DIR = Path(r"./data/demo_case")
HM_IXF = CASE_DIR / "DEMO_CASE_HM_IX.ixf"
COREY_DRAIN_IXF = CASE_DIR / "DEMO_COREY_DRAINAGE.ixf"
COREY_IMB_IXF = CASE_DIR / "DEMO_COREY_IMBIBITION.ixf"


class TestCardsAndProps(unittest.TestCase):
    @unittest.skipUnless(HM_IXF.is_file(), "demo_case not present")
    def test_pvt_parsing_and_rs_interp(self):
        pvt = cp.parse_blackoil_pvt_from_ixf(HM_IXF)
        self.assertAlmostEqual(pvt["density"]["oil"], 50.97, places=1)
        self.assertAlmostEqual(pvt["density"]["water"], 69.89, places=1)
        self.assertGreaterEqual(len(pvt["pvdg"]), 10)
        self.assertGreaterEqual(len(pvt["pvto"]), 10)
        # Verify strictly increasing Rs & P_bub
        rs_vals = [g["rs"] for g in pvt["pvto"]]
        pb_vals = [g["p_bub"] for g in pvt["pvto"]]
        self.assertTrue(all(rs_vals[i] < rs_vals[i + 1] for i in range(len(rs_vals) - 1)))
        self.assertTrue(all(pb_vals[i] < pb_vals[i + 1] for i in range(len(pb_vals) - 1)))
        # Rs interpolation sanity at 3500 psi
        rs_3500 = float(cp.pvto_rs_at_pressure(pvt, np.array([3500.0]))[0])
        self.assertGreater(rs_3500, 0.5)
        self.assertLess(rs_3500, 3.0)

    @unittest.skipUnless(COREY_IMB_IXF.is_file(), "Imbibition Corey IXF not present")
    def test_merged_imbibition_corey_parsing(self):
        """Regression guard: IXF splits SATNUM into two blocks; parser must merge Exponent + Endpoints."""
        imb = cp.parse_corey_drainage_ixf(COREY_IMB_IXF)
        self.assertGreaterEqual(len(imb), 25)
        # SATNUM_37 & SATNUM_47 must preserve real imbibition nw~2.6, no~2.5 (NOT fallback nw=5.4!)
        self.assertAlmostEqual(imb[37]["nw"], 2.6, places=2)
        self.assertAlmostEqual(imb[37]["no"], 2.5, places=2)
        self.assertAlmostEqual(imb[37]["krw_max"], 0.51, places=2)
        self.assertAlmostEqual(imb[47]["nw"], 2.6, places=2)
        self.assertAlmostEqual(imb[47]["krw_max"], 0.49, places=2)
        # SWOF & SGOF monotonicity checks
        swof = cp.build_swof_table(imb[47], swl=0.05, sowcr=0.12)
        self.assertTrue(all(swof[i][0] < swof[i + 1][0] for i in range(len(swof) - 1)))
        self.assertTrue(all(swof[i][1] <= swof[i + 1][1] + 1e-12 for i in range(len(swof) - 1)))
        self.assertTrue(all(swof[i][2] >= swof[i + 1][2] - 1e-12 for i in range(len(swof) - 1)))
        sgof = cp.build_sgof_table(imb[47], swl=0.05, sgcr=0.05, sogcr=0.15)
        self.assertTrue(all(sgof[i][0] < sgof[i + 1][0] for i in range(len(sgof) - 1)))


class TestMeasureTemplates(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_sector_mt_"))
        inc = self.tmpdir / "include"
        inc.mkdir(parents=True, exist_ok=True)
        self.patch_p = inc / "MEASURE_PATCH.INC"
        self.patch_p.write_text(
            "-- Whitelist 3D Measure Patch Slot\n"
            "-- BEGIN_SIM_MCP_PATCH:measure_ops\n"
            "-- (No measure patch applied - baseline run)\n"
            "-- END_SIM_MCP_PATCH:measure_ops\n",
            encoding="utf-8",
        )
        manifest = {
            "global_box": {"i_min": 76, "i_max": 213, "j_min": 78, "j_max": 128, "k_min": 1, "k_max": 102},
            "coarsen_ijk": [2, 2, 2],
            "sector_dimens": [69, 26, 51],
            "measure_patch_inc": str(self.patch_p),
        }
        (self.tmpdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(str(self.tmpdir), ignore_errors=True)

    def test_all_four_templates_and_dry_run_guard(self):
        orig_txt = self.patch_p.read_text(encoding="utf-8")

        # 1. reperf (global coords -> local mapping + dry_run=True non-mutating)
        r1 = mt.apply_sector_measure_patch(
            self.tmpdir,
            "reperf",
            {"well": "PRD_02", "cells": [{"i": 160, "j": 122, "k": 91, "permx_md": 400.0, "dz_ft": 10.0}]},
            dry_run=True,
        )
        self.assertTrue(r1["precheck_passed"])
        self.assertFalse(r1["written"])
        self.assertEqual(self.patch_p.read_text(encoding="utf-8"), orig_txt)
        self.assertIn("COMPDAT", r1["unified_diff"])

        # 2. water_shutoff (dry_run=False writes + creates backup)
        r2 = mt.apply_sector_measure_patch(
            self.tmpdir,
            "water_shutoff",
            {"well": "PRD_10", "cells": [{"i_loc": 31, "j_loc": 7, "k_loc": 20}]},
            dry_run=False,
        )
        self.assertTrue(r2["written"])
        self.assertTrue(Path(r2["backup_path"]).is_file())
        self.assertIn("WELOPEN", self.patch_p.read_text(encoding="utf-8"))

        # 3. sidetrack
        r3 = mt.apply_sector_measure_patch(
            self.tmpdir,
            "sidetrack",
            {
                "original_well": "PRD_10",
                "sidetrack_well": "PRD_10ST",
                "bhp_psi": 2800.0,
                "cells": [{"i_loc": 35, "j_loc": 9, "k_loc": 18, "cf": 45.0}],
            },
            dry_run=True,
        )
        self.assertTrue(r3["precheck_passed"])
        self.assertIn("WELSPECS", r3["unified_diff"])

        # 4. injection_adjust
        r4 = mt.apply_sector_measure_patch(
            self.tmpdir,
            "injection_adjust",
            {"adjustments": [{"well": "INJ_02", "rate_bwpd": 4500.0, "bhp_psi": 7200.0}]},
            dry_run=True,
        )
        self.assertTrue(r4["precheck_passed"])
        self.assertIn("WCONINJE", r4["unified_diff"])

        # 5. Out-of-bounds global I rejected cleanly
        r_bad = mt.apply_sector_measure_patch(
            self.tmpdir,
            "reperf",
            {"well": "PRD_02", "cells": [{"i": 10, "j": 100, "k": 50}]},
            dry_run=True,
        )
        self.assertFalse(r_bad["precheck_passed"])
        self.assertTrue(len(r_bad["precheck_errors"]) > 0)

        # 6. Multi-measure append + target_month ACTIONX + step_overrides routing
        step_ov_p = self.tmpdir / "include" / "MEASURE_STEP_OVERRIDES.INC"
        step_ov_p.write_text(
            "-- BEGIN_SIM_MCP_PATCH:step_overrides\n-- (Empty)\n-- END_SIM_MCP_PATCH:step_overrides\n",
            encoding="utf-8",
        )
        r_a1 = mt.apply_sector_measure_patch(
            self.tmpdir, "reperf",
            {"well": "PRD_02", "target_month": "2026-06", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}]},
            dry_run=False, mode="replace", measure_id="m_rp",
        )
        self.assertIn("ACTIONX", self.patch_p.read_text(encoding="utf-8"))
        r_a2 = mt.apply_sector_measure_patch(
            self.tmpdir, "injection_adjust",
            {"adjustments": [{"well": "INJ_05", "rate_bwpd": 5200.0}]},
            dry_run=False, mode="append", measure_id="m_inj",
        )
        self.assertEqual(r_a2["active_measure_ids"], ["m_rp", "m_inj"])
        self.assertIn("INJ_05", step_ov_p.read_text(encoding="utf-8"))
        self.assertIn("ACTIONX", self.patch_p.read_text(encoding="utf-8"))

        # 6b. P1-2 new_well + rich sidetrack with separate shut_original_month (drilling downtime!)
        r_nw = mt.apply_sector_measure_patch(
            self.tmpdir, "new_well",
            {"well": "PRD_NEW1", "role": "PRD", "control_mode": "BHP", "bhp_psi": 2500.0,
             "target_month": "2026-07", "cells": [{"i_loc": 40, "j_loc": 20, "k_loc": 35, "cf": 15.0}]},
            dry_run=True,
        )
        self.assertTrue(r_nw["precheck_passed"])
        self.assertIn("PRD_NEW1", r_nw["unified_diff"])
        self.assertIn("ACTIONX", r_nw["unified_diff"])

        r_st2 = mt.apply_sector_measure_patch(
            self.tmpdir, "sidetrack",
            {"original_well": "PRD_10", "sidetrack_well": "PRD_10ST", "shut_original_month": "2026-05",
             "target_month": "2026-07", "control_mode": "BHP", "bhp_psi": 2700.0,
             "cells": [{"i_loc": 35, "j_loc": 9, "k_loc": 18, "cf": 30.0}]},
            dry_run=True,
        )
        self.assertTrue(r_st2["precheck_passed"])
        self.assertIn("MNTH >= 5", r_st2["unified_diff"])
        self.assertIn("MNTH >= 7", r_st2["unified_diff"])

        # 7. Reset restores clean marker slot
        mt.reset_sector_measure_patch(self.tmpdir)
        self.assertIn("(No measure patch applied - baseline run)", self.patch_p.read_text(encoding="utf-8"))
        self.assertIn("(No persistent step overrides - baseline run)", step_ov_p.read_text(encoding="utf-8"))


class TestOpmAdapterAndVerifiedRuns(unittest.TestCase):
    def test_win_to_wsl_path_chinese(self):
        wsl_p = oa.win_to_wsl_path(r"C:\sim_workspace\中文项目\tools\sector_builder")
        self.assertEqual(wsl_p, "/mnt/c/sim_workspace/中文项目/tools/sector_builder")

    def test_verified_opt1_base_cross_scenario_outputs(self):
        opt1_rep_p = SECTOR_DIR / "runs" / "sector_demo_opt1_c222" / "reconciliation_report.json"
        base_rep_p = SECTOR_DIR / "runs" / "sector_demo_base_c222" / "reconciliation_report.json"
        if not (opt1_rep_p.is_file() and base_rep_p.is_file()):
            self.skipTest("OPT1/BASE verified run reports not present")
        r_opt1 = json.loads(opt1_rep_p.read_text(encoding="utf-8"))
        r_base = json.loads(base_rep_p.read_text(encoding="utf-8"))
        self.assertLess(r_opt1["sector_totals"]["oil_rel_mae_pct"], 5.0)
        self.assertLess(r_opt1["sector_totals"]["wct_mae_pp"], 3.0)
        self.assertLess(r_base["sector_totals"]["oil_rel_mae_pct"], 8.0)
        cmp = rs.compare_cross_scenario(r_opt1, r_base)
        self.assertTrue(cmp["oil_direction_match"])
        self.assertTrue(cmp["water_direction_match"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
