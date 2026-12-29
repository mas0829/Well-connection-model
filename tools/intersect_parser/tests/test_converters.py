#!/usr/bin/env python3
"""Unit and integration tests for IX -> ECLIPSE converters, allocation parser, and well lookup."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecl_common import (  # noqa: E402
    decode_eclipse_array,
    iter_eclipse_records,
    read_egrid,
    setup_conda_env,
)

setup_conda_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from convert_gsg_to_egrid import convert_gsg_to_egrid  # noqa: E402
from convert_restart import pack_restarts_to_unrst, unpack_unrst_to_xfiles  # noqa: E402
from ecl_writer import EclipseStreamRecordWriter, write_eclipse_record  # noqa: E402
from parse_allocation import parse_alloc, parse_unaln  # noqa: E402


SMALL_DIR = Path(r"./data/relperm_demo")
OUT_DIR = ROOT / "outputs"


def _read_csv_utf8(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


class TestEclipseWriterAndConverters(unittest.TestCase):
    def test_eclipse_writer_block_chunking_and_streaming(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.bin"
            inte_arr = np.arange(2505, dtype=np.int32)
            real_arr = np.linspace(0.0, 100.0, 2050, dtype=np.float32)
            char_list = ["W{:05d}".format(i) for i in range(220)]

            with p.open("wb") as f:
                write_eclipse_record(f, "INTEARR", "INTE", inte_arr)
                with EclipseStreamRecordWriter(f, "REALSTRM", "REAL", len(real_arr)) as sw:
                    sw.write_array(real_arr[:777])
                    sw.write_array(real_arr[777:1500])
                    sw.write_array(real_arr[1500:])
                write_eclipse_record(f, "CHARARR", "CHAR", char_list)
                write_eclipse_record(f, "STARTSOL", "MESS", None)

            recs = {kw: decode_eclipse_array(dt, cnt, raw) for kw, dt, cnt, raw in iter_eclipse_records(p)}
            np.testing.assert_array_equal(recs["INTEARR"], inte_arr)
            np.testing.assert_allclose(recs["REALSTRM"], real_arr, rtol=0, atol=1e-6)
            self.assertEqual(recs["CHARARR"], char_list)
            self.assertIn("STARTSOL", recs)

    def test_small_gsg_to_egrid_both_coord_modes_and_init(self) -> None:
        small_gsg = SMALL_DIR / "Relative_Permeability_Hysteresis.gsg"
        small_native = SMALL_DIR / "Relative_Permeability_Hysteresis.EGRID"
        if not (small_gsg.is_file() and small_native.is_file()):
            self.skipTest("Optional Relative_Permeability_Hysteresis sample not present")
        eg_nat = read_egrid(small_native)

        with tempfile.TemporaryDirectory() as td:
            out_world = Path(td) / "world.EGRID"
            out_init = Path(td) / "world.INIT"
            out_local = Path(td) / "local.EGRID"

            res_w = convert_gsg_to_egrid(
                small_gsg, out_world, raw_actnum=True, local_coords=False, write_init_path=out_init
            )
            res_l = convert_gsg_to_egrid(
                small_gsg, out_local, raw_actnum=True, local_coords=True
            )

            self.assertEqual(res_w["dims"], [3, 1, 1])
            self.assertEqual(res_w["nact"], 3)
            self.assertTrue(out_init.is_file())

            eg_w = read_egrid(out_world)
            eg_l = read_egrid(out_local)
            np.testing.assert_allclose(eg_w["coord"], eg_nat["coord"], atol=1e-5)
            np.testing.assert_allclose(eg_w["zcorn"], eg_nat["zcorn"], atol=1e-5)
            np.testing.assert_array_equal(eg_w["actnum"], eg_nat["actnum"])
            np.testing.assert_allclose(eg_l["coord"], eg_nat["coord"], atol=1e-5)
            self.assertEqual(len(eg_l["mapaxes"]), 6)

            init_recs = {kw: decode_eclipse_array(dt, cnt, raw) for kw, dt, cnt, raw in iter_eclipse_records(out_init)}
            for req in ("INTEHEAD", "PORV", "PORO", "DEPTH", "TOPS", "BOTTOMS", "DX", "DY", "DZ"):
                self.assertIn(req, init_recs)
            self.assertEqual(int(init_recs["INTEHEAD"][11]), 3)

    def test_restart_pack_unpack_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            x1 = d / "CASE.X0010"
            x2 = d / "CASE.X0020"
            for xp, pval in ((x1, 3500.0), (x2, 3400.0)):
                with xp.open("wb") as f:
                    ih = np.zeros(100, dtype=np.int32)
                    ih[8:12] = [2, 2, 1, 4]
                    write_eclipse_record(f, "INTEHEAD", "INTE", ih)
                    write_eclipse_record(f, "STARTSOL", "MESS", None)
                    write_eclipse_record(f, "PRESSURE", "REAL", np.full(4, pval, dtype=np.float32))
                    write_eclipse_record(f, "ENDSOL", "MESS", None)

            unrst = d / "CASE.UNRST"
            pack_res = pack_restarts_to_unrst([x2, x1], unrst, sort_by_step=True)
            self.assertEqual([s["step"] for s in pack_res["steps"]], [10, 20])

            unp_dir = d / "unpacked"
            unpack_unrst_to_xfiles(unrst, unp_dir, "OUT")
            for orig, unp in ((x1, unp_dir / "OUT.X0010"), (x2, unp_dir / "OUT.X0020")):
                self.assertEqual(
                    hashlib.sha256(orig.read_bytes()).hexdigest(),
                    hashlib.sha256(unp.read_bytes()).hexdigest(),
                )

    def test_allocation_synthetic_unaln_and_alloc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            unaln = d / "mini.UNALN"
            unaln.write_text(
                "PatternSet\tSTART\tEND\tDate\tOil Production\tWater Production\tWater Injection\tPressure\tEfficiency\tPorevolume\n"
                "\tWell Id\tWell Id\tdd/mm/yyyy\tSTB/D\tSTB/D\tSTB/D\tPSIA\tFRACTION\tRB\n"
                "FS_INJECTOR_BASED\tI1\tP1\t03/01/2026\t100.0\t20.0\t300.0\t4000.0\t0.8\t1.0e6\n"
                "FS_INJECTOR_BASED\tI1\tP2\t03/01/2026\t50.0\t10.0\t700.0\t4050.0\t0.6\t2.0e6\n",
                encoding="utf-8",
            )
            res_u = parse_unaln(unaln, d / "out", tag="mini", matrix_date="2026-01-03")
            self.assertEqual(res_u["pair_rows"], 2)
            df_u = _read_csv_utf8(Path(res_u["pairs_csv"]))
            self.assertAlmostEqual(float(df_u["inj_alloc_frac"].sum()), 1.0, places=6)
            self.assertTrue(Path(res_u["matrix_csv"]).is_file())

            alloc = d / "mini.ALLOC"
            alloc.write_text(
                " ALLOC                  Allocation/bundle report                               23074.0000 Days  report step 760,  3 Jan 2026\n"
                " | I1    P1   | Inflow  | 0.00e+00  | 0.00e+00  | 3.00e+02  | 3.00e-01  | 1.20e+01  | 2.00e-01  | 1.00e+05  | 2.00e+05  | 5.00e+03  | 3.10e+02  | 3.00e-01  | 1.00e+06  | 4.00e+03  |\n",
                encoding="utf-8",
            )
            res_a = parse_alloc(alloc, d / "out", tag="mini", dates_filter=["2026-01-03"])
            self.assertEqual(res_a["pair_rows"], 1)
            df_a = _read_csv_utf8(Path(res_a["pairs_csv"]))
            self.assertAlmostEqual(float(df_a.loc[0, "gas_rate_mscfd"]), 12.0, places=4)
            self.assertAlmostEqual(float(df_a.loc[0, "water_frac"]), 0.3, places=4)

    def test_layered_verification_report_all_passed(self) -> None:
        rep_p = OUT_DIR / "converter_verification_report.json"
        if not rep_p.is_file():
            self.skipTest("Optional local converter_verification_report.json not present")
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        self.assertTrue(rep.get("all_passed"), "Layered converter verification did not pass: {}".format(
            {k: v.get("passed") for k, v in rep.get("checks", {}).items()}
        ))


if __name__ == "__main__":
    unittest.main()
