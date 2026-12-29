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

        # 4b. acidizing (Track A1 with WPIMULT + Track B skin-to-multiplier conversion)
        r4a = mt.apply_sector_measure_patch(
            self.tmpdir,
            "acidizing",
            {"well": "PRD_10", "track": "A1", "pi_multiplier": 1.85, "target_month": "2026-06"},
            dry_run=True,
        )
        self.assertTrue(r4a["precheck_passed"])
        self.assertIn("WPIMULT", r4a["unified_diff"])
        self.assertIn("ACTIONX", r4a["unified_diff"])

        r4b = mt.apply_sector_measure_patch(
            self.tmpdir,
            "acidizing",
            {"well": "PRD_04", "track": "B", "skin_before": 7.0, "skin_after": 0.0},
            dry_run=True,
        )
        self.assertTrue(r4b["precheck_passed"])
        self.assertIn("WELOPEN", r4b["unified_diff"])
        self.assertIn("2.0000", r4b["unified_diff"])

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
            {"well": "NEW_WELL_01", "role": "PRD", "control_mode": "BHP", "bhp_psi": 2500.0,
             "target_month": "2026-07", "cells": [{"i_loc": 40, "j_loc": 20, "k_loc": 35, "cf": 15.0}]},
            dry_run=True,
        )
        self.assertTrue(r_nw["precheck_passed"])
        self.assertIn("NEW_WELL_01", r_nw["unified_diff"])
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
        wsl_p = oa.win_to_wsl_path(r"D:\demo_workspace\中文目录\sector_builder")
        self.assertEqual(wsl_p, "/mnt/d/demo_workspace/中文目录/sector_builder")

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


class TestHistoryMatchParserAndPltCalibration(unittest.TestCase):
    def test_standard_intersect_headers_bar_conversion_and_missing_wbp9(self):
        import history_match as hm

        # 1. Standard INTERSECT CSV with WBP9 in bar
        csv_bar = (
            "DATE,WELL,WOPR,WWPR,WBHP_BAR,WBP9_BAR,WWIR\n"
            "2026-01-01,PRD_02,2400,-5,230.0,255.0,0\n"
            "2026-02-01,PRD_02,2350,150,228.0,252.0,0\n"
        )
        df, qc = hm.parse_history_wells_csv(csv_bar)
        self.assertEqual(qc["n_wells"], 1)
        self.assertEqual(qc["n_rows"], 2)
        self.assertTrue(qc["has_wbhp"])
        self.assertTrue(qc["has_wbp9"])
        self.assertEqual(qc["control_recommendation"], "BHP")
        # Negative WWPR clamped to 0, bar converted to psia (~3335.9)
        self.assertAlmostEqual(float(df["wwpr_stbd"].iloc[0]), 0.0, places=4)
        self.assertAlmostEqual(float(df["wbhp_psia"].iloc[0]), 230.0 * hm.BAR_TO_PSIA, places=1)
        self.assertAlmostEqual(float(df["wbp9_psia"].iloc[0]), 255.0 * hm.BAR_TO_PSIA, places=1)

        # 2. CSV without WBP9 -> cleanly skipped with warning
        csv_no_p9 = (
            "DATE,WELL,WOPR,WWPR,WWCT,WBHP\n"
            "2026-01-01,PRD_10,1800,600,0.25,3350\n"
        )
        df2, qc2 = hm.parse_history_wells_csv(csv_no_p9)
        self.assertFalse(qc2["has_wbp9"])
        self.assertAlmostEqual(float(df2["wwct_pct"].iloc[0]), 25.0, places=2)

    def test_optional_plt_parse_and_orthogonal_layer_cf_calibration(self):
        import history_match as hm

        plt_csv = (
            "DATE,WELL,K_TOP,K_BOT,FLOW_FRAC_PCT\n"
            "2026-01-15,PRD_10,1,20,30\n"
            "2026-01-15,PRD_10,21,40,70\n"
        )
        recs, pqc = hm.parse_history_plt_csv(plt_csv)
        self.assertTrue(pqc["ready"])
        self.assertEqual(pqc["n_wells"], 1)
        self.assertEqual(len(recs), 2)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "include").mkdir(parents=True, exist_ok=True)
            manifest = {
                "existing_conns_by_well": {
                    "PRD_10": [
                        {"i_loc": 31, "j_loc": 7, "k_loc": 10},
                        {"i_loc": 31, "j_loc": 7, "k_loc": 30},
                    ]
                }
            }
            (td_p / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            cal = hm.calibrate_plt_layer_cf(td_p, recs, dry_run=True)
            self.assertEqual(cal["n_wells_calibrated"], 1)
            self.assertEqual(cal["n_connections"], 2)
            self.assertIn("WPIMULT", cal["inc_preview"])
            self.assertIn("31 7 30", cal["inc_preview"])
            # Uniform prior -> K=30 (70% flow) gets >1.0 mult, K=10 (30% flow) gets <1.0 mult
            w_info = cal["wells"][0]
            self.assertLess(w_info["mult_min"], 1.0)
            self.assertGreater(w_info["mult_max"], 1.0)


class TestGenericAfiResolverAndRoi(unittest.TestCase):
    def test_afi_parent_restart_inheritance_and_three_roi_modes(self):
        import afi_resolver as ar

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Parent HM .afi holding PVT + Corey Imbibition
            (d / "BASE_HM.afi").write_text(
                'SIMULATION ix "BASE_HM" {\n'
                '  INCLUDE "FIELD.gsg" { type="gsg" }\n'
                '  INCLUDE "PVT_BASE.ixf" { type="ixf" }\n'
                '  INCLUDE "COREY_IMBIB.ixf" { type="ixf" }\n'
                '}\n',
                encoding="utf-8",
            )
            # Child prediction .afi restarting from BASE_HM
            pred_afi = d / "PRED_OPT.afi"
            pred_afi.write_text(
                'SIMULATION ix "PRED_OPT" {\n'
                '  INCLUDE "FIELD.gsg" { type="gsg" }\n'
                '  INCLUDE "PRED_WELLS.ixf" { type="ixf" }\n'
                '}\n'
                'INCLUDE "BASE_HM_Restart.1234" { time="23072.0" type="restart" }\n',
                encoding="utf-8",
            )
            (d / "FIELD.gsg").write_bytes(b"GSG0")
            (d / "PVT_BASE.ixf").write_text("BlackOilFluid { PVTO }\n", encoding="utf-8")
            (d / "COREY_IMBIB.ixf").write_text("SaturationFunction Imbibition Corey\n", encoding="utf-8")
            (d / "PRED_WELLS.ixf").write_text(
                'WellToCellConnections "P001" {\n  100 50 10\n  100 50 20\n}\n'
                'WellToCellConnections "W001" {\n  105 52 12\n}\n'
                'WellToCellConnections "P002" {\n  140 80 15\n}\n',
                encoding="utf-8",
            )
            (d / "PRED_OPT.INIT").write_bytes(b"INIT")
            (d / "PRED_OPT.SMSPEC").write_bytes(b"SM")
            (d / "PRED_OPT.h5").write_bytes(b"H5")
            (d / "PRED_OPT.X0758").write_bytes(b"X758")
            (d / "PRED_OPT.X0760").write_bytes(b"X760")

            assets = ar.resolve_afi_assets(pred_afi)
            self.assertTrue(assets["slice_ready"], assets["missing"])
            self.assertTrue(assets["pvt_ixf"].endswith("PVT_BASE.ixf"))
            self.assertTrue(assets["corey_imb_ixf"].endswith("COREY_IMBIB.ixf"))
            self.assertEqual([r["step"] for r in assets["restart_steps"]], [758, 760])

            # Test all 3 ROI selection modes
            catalog = {
                "full_dimens": [200, 120, 60],
                "wells": [
                    {"well": "P001", "role": "PRD", "n_conns": 2, "i_mean": 100, "j_mean": 50, "i_min": 100, "i_max": 100, "j_min": 50, "j_max": 50, "k_min": 10, "k_max": 20},
                    {"well": "W001", "role": "INJ", "n_conns": 1, "i_mean": 105, "j_mean": 52, "i_min": 105, "i_max": 105, "j_min": 52, "j_max": 52, "k_min": 12, "k_max": 12},
                    {"well": "P002", "role": "PRD", "n_conns": 1, "i_mean": 140, "j_mean": 80, "i_min": 140, "i_max": 140, "j_min": 80, "j_max": 80, "k_min": 15, "k_max": 15},
                ],
            }
            r_near = ar.resolve_roi_and_wells(catalog, roi_mode="nearest", center_well="P001", n_neighbors=1, pad_ij=4)
            self.assertEqual(r_near["core_wells"], ["P001", "W001"])
            self.assertEqual(r_near["global_box"]["i_min"], 96)
            self.assertEqual(r_near["global_box"]["i_max"], 109)

            r_wells = ar.resolve_roi_and_wells(catalog, roi_mode="wells", core_wells=["P002"], pad_ij=3)
            self.assertEqual(r_wells["core_wells"], ["P002"])
            self.assertEqual(r_wells["global_box"]["i_min"], 137)

            r_box = ar.resolve_roi_and_wells(catalog, roi_mode="box", box_ijk=[95, 110, 45, 58, 1, 30])
            self.assertEqual(set(r_box["core_wells"]), {"P001", "W001"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
