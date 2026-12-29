#!/usr/bin/env python3
"""Module B: Convert between non-unified .X#### restarts, unified .UNRST, and reservoir.gsg snapshots.

Strictly Python 3.7.0 compatible and memory-safe:
- pack: Streams multiple .X#### files into one commercial-grade unified .UNRST
  (prepending standard SEQNUM INTE[1] before each report step, copying payload
  records bit-for-bit without re-encoding).
- unpack: Splits a unified .UNRST back into individual <stem>.X#### files
  (bit-exact round-trip with pack).
- from-gsg: Converts an INTERSECT Restart.xxxx/reservoir1/reservoir.gsg snapshot
  into a standard ECLIPSE .X#### or .UNRST file (INTEHEAD, LOGIHEAD, DOUBHEAD,
  STARTSOL, PRESSURE, SOIL, SWAT, SGAS, [RS], ENDSOL).
"""

import argparse
import datetime as dt
import json
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ecl_common import UNIT_SYSTEM, resolve_eclipse_elem_size, setup_conda_env
from ecl_writer import (
    copy_eclipse_records_streaming,
    gsg_prop_catalog,
    gsg_read_property,
    write_eclipse_record,
)
from gsg_parser import GsgFile

setup_conda_env()

import numpy as np  # noqa: E402


_X_SUFFIX_RE = re.compile(r"^\.X(\d+)$", re.IGNORECASE)


def _extract_step_num(path: Path) -> int:
    m = _X_SUFFIX_RE.match(path.suffix)
    if not m:
        raise ValueError("Cannot infer report step number from filename: {}".format(path.name))
    return int(m.group(1))


def pack_restarts_to_unrst(
    input_paths: Sequence[Union[str, Path]],
    out_unrst_path: Union[str, Path],
    sort_by_step: bool = True,
) -> Dict[str, Any]:
    """Pack multiple non-unified .X#### restart files into one standard unified .UNRST."""
    items: List[Tuple[int, Path]] = []
    for p in input_paths:
        pp = Path(p)
        if not pp.is_file():
            raise FileNotFoundError("Restart file not found: {}".format(pp))
        items.append((_extract_step_num(pp), pp))
    if not items:
        raise ValueError("No input .X#### restart files provided")
    if sort_by_step:
        items.sort(key=lambda x: x[0])

    out_p = Path(out_unrst_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    step_summaries: List[Dict[str, Any]] = []
    with out_p.open("wb") as uf:
        for step_num, src_p in items:
            write_eclipse_record(uf, "SEQNUM", "INTE", np.array([step_num], dtype=np.int32))
            copied = copy_eclipse_records_streaming(src_p, uf, skip_keywords={"SEQNUM"})
            step_summaries.append(
                {
                    "step": step_num,
                    "source": str(src_p),
                    "records_copied": len(copied),
                    "keywords": [k for (k, _, _) in copied],
                }
            )

    return {
        "mode": "pack",
        "out_unrst": str(out_p),
        "size_bytes": out_p.stat().st_size,
        "steps_count": len(step_summaries),
        "steps": step_summaries,
        "unit_system": UNIT_SYSTEM,
    }


def unpack_unrst_to_xfiles(
    unrst_path: Union[str, Path],
    out_dir: Union[str, Path],
    stem: str,
    io_chunk_bytes: int = 4 * 1024 * 1024,
) -> Dict[str, Any]:
    """Unpack a unified .UNRST into individual <stem>.X#### files bit-for-bit."""
    src_p = Path(unrst_path)
    if not src_p.is_file():
        raise FileNotFoundError("UNRST file not found: {}".format(src_p))
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)

    written_files: List[Dict[str, Any]] = []
    cur_f = None
    cur_step: Optional[int] = None
    cur_path: Optional[Path] = None
    cur_recs = 0

    def _close_cur() -> None:
        nonlocal cur_f, cur_step, cur_path, cur_recs
        if cur_f is not None:
            cur_f.close()
            assert cur_path is not None and cur_step is not None
            written_files.append(
                {
                    "step": cur_step,
                    "path": str(cur_path),
                    "size_bytes": cur_path.stat().st_size,
                    "records": cur_recs,
                }
            )
            cur_f = None
            cur_step = None
            cur_path = None
            cur_recs = 0

    try:
        with src_p.open("rb") as sf:
            while True:
                hdr_full = sf.read(24)
                if not hdr_full:
                    break
                if len(hdr_full) < 24:
                    raise EOFError("Truncated Eclipse header in {}".format(src_p))
                h1 = struct.unpack(">I", hdr_full[0:4])[0]
                h2 = struct.unpack(">I", hdr_full[20:24])[0]
                if h1 != 16 or h2 != 16:
                    raise ValueError("Invalid Eclipse header markers in {}".format(src_p))

                kw = hdr_full[4:12].decode("ascii", errors="replace").strip()
                count = struct.unpack(">i", hdr_full[12:16])[0]
                dtype = hdr_full[16:20].decode("ascii", errors="replace").strip()
                elem_size = resolve_eclipse_elem_size(dtype)
                total_bytes = max(0, count) * elem_size

                if kw == "SEQNUM":
                    _close_cur()
                    # Read SEQNUM integer payload
                    payload = bytearray()
                    rem_b = total_bytes
                    while rem_b > 0:
                        blen = struct.unpack(">I", sf.read(4))[0]
                        payload.extend(sf.read(blen))
                        bend = struct.unpack(">I", sf.read(4))[0]
                        if bend != blen:
                            raise ValueError("SEQNUM trailer mismatch")
                        rem_b -= blen
                    step_num = struct.unpack(">i", payload[:4])[0]
                    cur_step = int(step_num)
                    cur_path = out_d / "{}.X{:04d}".format(stem, cur_step)
                    cur_f = cur_path.open("wb")
                    cur_recs = 0
                    continue

                if cur_f is None:
                    # Fallback if UNRST started without SEQNUM
                    cur_step = 0
                    cur_path = out_d / "{}.X0000".format(stem)
                    cur_f = cur_path.open("wb")
                    cur_recs = 0

                cur_f.write(hdr_full)
                cur_recs += 1
                bytes_done = 0
                while bytes_done < total_bytes:
                    blen_b = sf.read(4)
                    blen = struct.unpack(">I", blen_b)[0]
                    cur_f.write(blen_b)
                    rem = blen
                    while rem > 0:
                        chunk = sf.read(min(rem, io_chunk_bytes))
                        if not chunk:
                            raise EOFError("Truncated payload for {} in {}".format(kw, src_p))
                        cur_f.write(chunk)
                        rem -= len(chunk)
                    bend_b = sf.read(4)
                    if struct.unpack(">I", bend_b)[0] != blen:
                        raise ValueError("Block trailer mismatch for {}".format(kw))
                    cur_f.write(bend_b)
                    bytes_done += blen
    finally:
        _close_cur()

    return {
        "mode": "unpack",
        "unrst_path": str(src_p),
        "out_dir": str(out_d),
        "files_written": len(written_files),
        "files": written_files,
        "unit_system": UNIT_SYSTEM,
    }


def _find_prop_case_insensitive(avail: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {a.upper(): a for a in avail}
    for c in candidates:
        if c.upper() in lower_map:
            return lower_map[c.upper()]
    return None


def convert_restart_gsg_to_eclipse(
    restart_gsg_path: Union[str, Path],
    out_path: Union[str, Path],
    step_num: int = 1,
    date_str: str = "2026-01-01",
    time_days: float = 0.0,
    unified: bool = False,
) -> Dict[str, Any]:
    """Convert an INTERSECT Restart.xxxx/reservoir1/reservoir.gsg snapshot into .X#### or .UNRST."""
    rgsg_p = Path(restart_gsg_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    d_obj = dt.datetime.strptime(date_str[:10], "%Y-%m-%d").date()

    with GsgFile(rgsg_p) as rgsg:
        grid = rgsg.read_grid()
        nx, ny, nz = int(grid["nx"]), int(grid["ny"]), int(grid["nz"])
        avail = sorted(gsg_prop_catalog(rgsg).keys())

        act_name = _find_prop_case_insensitive(avail, ["Activity", "ACTNUM"])
        if act_name is None:
            raise ValueError("Restart GSG {} missing Activity property".format(rgsg_p))
        act_arr = np.asarray(gsg_read_property(rgsg, act_name))
        nact = int(np.sum(act_arr == 1))

        def _read_active_f32(candidates: Sequence[str]) -> Optional[np.ndarray]:
            pname = _find_prop_case_insensitive(avail, candidates)
            if pname is None:
                return None
            raw = np.asarray(gsg_read_property(rgsg, pname), dtype=np.float32)
            if raw.size == nact:
                return raw
            if raw.size == nx * ny * nz:
                return raw[act_arr == 1].astype(np.float32, copy=True)
            raise ValueError(
                "Property {} in {} has unexpected length {} (nact={}, ncell={})".format(
                    pname, rgsg_p, raw.size, nact, nx * ny * nz
                )
            )

        pressure = _read_active_f32(["PRESSURE", "OIL_PRESSURE", "P"])
        swat = _read_active_f32(["SWAT", "WATER_SATURATION"])
        sgas = _read_active_f32(["SGAS", "GAS_SATURATION"])
        soil = _read_active_f32(["SOIL", "OIL_SATURATION"])
        rs = _read_active_f32(["RS", "SOLUTION_GOR"])

        if pressure is None:
            raise ValueError("Restart GSG {} missing PRESSURE property (avail={})".format(rgsg_p, avail[:20]))
        if swat is None:
            swat = np.zeros(nact, dtype=np.float32)
        if sgas is None:
            sgas = np.zeros(nact, dtype=np.float32)
        if soil is None:
            soil = np.clip(1.0 - swat - sgas, 0.0, 1.0).astype(np.float32)

    intehead = np.zeros(411, dtype=np.int32)
    intehead[2] = 1     # ECLIPSE_FIELD
    intehead[8] = nx
    intehead[9] = ny
    intehead[10] = nz
    intehead[11] = nact
    intehead[14] = 7    # 3-phase O/W/G
    intehead[64] = d_obj.day
    intehead[65] = d_obj.month
    intehead[66] = d_obj.year

    logihead = np.zeros(100, dtype=np.int32)
    doubhead = np.zeros(162, dtype=np.float64)
    doubhead[0] = float(time_days)

    written_kws: List[str] = []
    with out_p.open("wb") as f:
        if unified:
            write_eclipse_record(f, "SEQNUM", "INTE", np.array([step_num], dtype=np.int32))
            written_kws.append("SEQNUM")
        write_eclipse_record(f, "INTEHEAD", "INTE", intehead)
        write_eclipse_record(f, "LOGIHEAD", "LOGI", logihead)
        write_eclipse_record(f, "DOUBHEAD", "DOUB", doubhead)
        write_eclipse_record(f, "STARTSOL", "MESS", None)
        write_eclipse_record(f, "PRESSURE", "REAL", pressure)
        write_eclipse_record(f, "SOIL", "REAL", soil)
        write_eclipse_record(f, "SWAT", "REAL", swat)
        write_eclipse_record(f, "SGAS", "REAL", sgas)
        written_kws.extend(["INTEHEAD", "LOGIHEAD", "DOUBHEAD", "STARTSOL", "PRESSURE", "SOIL", "SWAT", "SGAS"])
        if rs is not None:
            write_eclipse_record(f, "RS", "REAL", rs)
            written_kws.append("RS")
        write_eclipse_record(f, "ENDSOL", "MESS", None)
        written_kws.append("ENDSOL")

    return {
        "mode": "from-gsg",
        "restart_gsg": str(rgsg_p),
        "out_path": str(out_p),
        "unified": unified,
        "step_num": step_num,
        "date": d_obj.isoformat(),
        "time_days": float(time_days),
        "dims": [nx, ny, nz],
        "nact": nact,
        "size_bytes": out_p.stat().st_size,
        "keywords_written": written_kws,
        "pressure_min_max_psi": [float(np.min(pressure)), float(np.max(pressure))],
        "max_sat_sum_err": float(np.max(np.abs(swat + soil + sgas - 1.0))),
        "unit_system": UNIT_SYSTEM,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert between .X#### non-unified restarts, .UNRST unified restarts, and reservoir.gsg."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Merge multiple .X#### files into one unified .UNRST")
    p_pack.add_argument("--inputs", nargs="+", default=None, help="Explicit .X#### file paths")
    p_pack.add_argument("--case-dir", default=None, help="Directory with <stem>.X#### files")
    p_pack.add_argument("--stem", default=None, help="Case stem (used with --case-dir and --steps)")
    p_pack.add_argument("--steps", default=None, help="Comma-separated step numbers (e.g. 0758,0841,1109)")
    p_pack.add_argument("--out", required=True, help="Output unified .UNRST path")

    p_unp = sub.add_parser("unpack", help="Split unified .UNRST into individual <stem>.X#### files")
    p_unp.add_argument("--unrst", required=True, help="Input unified .UNRST path")
    p_unp.add_argument("--out-dir", required=True, help="Output directory")
    p_unp.add_argument("--stem", required=True, help="Output file stem")

    p_gsg = sub.add_parser("from-gsg", help="Convert reservoir.gsg snapshot to .X#### or .UNRST")
    p_gsg.add_argument("--restart-gsg", required=True, help="Path to reservoir.gsg")
    p_gsg.add_argument("--out", required=True, help="Output .X#### or .UNRST path")
    p_gsg.add_argument("--step", type=int, default=758, help="Report step number")
    p_gsg.add_argument("--date", default="2026-01-01", help="Snapshot date YYYY-MM-DD")
    p_gsg.add_argument("--time-days", type=float, default=23072.0, help="Elapsed simulation days")
    p_gsg.add_argument("--unified", action="store_true", help="Write SEQNUM header for .UNRST format")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cmd == "pack":
        inputs: List[Path] = []
        if args.inputs:
            inputs = [Path(x) for x in args.inputs]
        elif args.case_dir and args.stem and args.steps:
            cdir = Path(args.case_dir)
            for s in args.steps.split(","):
                st = s.strip()
                if st:
                    inputs.append(cdir / "{}.X{:04d}".format(args.stem, int(st)))
        else:
            raise ValueError("pack requires either --inputs or (--case-dir, --stem, --steps)")
        res = pack_restarts_to_unrst(inputs, args.out)
    elif args.cmd == "unpack":
        res = unpack_unrst_to_xfiles(args.unrst, args.out_dir, args.stem)
    elif args.cmd == "from-gsg":
        res = convert_restart_gsg_to_eclipse(
            restart_gsg_path=args.restart_gsg,
            out_path=args.out,
            step_num=args.step,
            date_str=args.date,
            time_days=args.time_days,
            unified=args.unified,
        )
    else:
        raise ValueError("Unknown subcommand: {}".format(args.cmd))

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
