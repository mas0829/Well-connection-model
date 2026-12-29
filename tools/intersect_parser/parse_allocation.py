#!/usr/bin/env python3
"""Module D: Streaming parser for INTERSECT/FrontSim streamline allocation files (.UNALN & .ALLOC).

Strictly Python 3.7.0 compatible and memory-safe for multi-GB allocation reports:
- Primary mode (.UNALN): streams tab-separated injector->producer allocation tables,
  filters by date / pattern_set / injector / producer / min_flow, computes normalized
  injector & producer allocation fractions, and outputs:
    * <tag>_unaln_pairs.csv
    * <tag>_unaln_well_summary.csv
    * Optional <tag>_alloc_matrix_<date>.csv (Injector x Producer pivot matrix)
- On-demand mode (.ALLOC): streams formatted ASCII bundle reports by date/step/well
  to extract gas rates, connected surface volumes, and phase allocation fractions.
"""

import argparse
import csv
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from ecl_common import UNIT_SYSTEM, setup_conda_env

setup_conda_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


UNALN_PAIR_COLUMNS = [
    "pattern_set",
    "date",
    "injector",
    "producer",
    "oil_prod_stbd",
    "water_prod_stbd",
    "water_inj_stbd",
    "pressure_psia",
    "efficiency_frac",
    "pore_volume_rb",
    "inj_alloc_frac",
    "prod_oil_alloc_frac",
    "unit_system",
]

ALLOC_PAIR_COLUMNS = [
    "report_step",
    "time_days",
    "date",
    "start_well",
    "end_well",
    "flow_direction",
    "oil_rate_stbd",
    "oil_frac",
    "water_rate_stbd",
    "water_frac",
    "gas_rate_mscfd",
    "gas_frac",
    "conn_oil_stb",
    "conn_water_stb",
    "conn_gas_mmscf",
    "res_rate_rbd",
    "res_frac",
    "pore_volume_rb",
    "pv_weighted_pressure_psia",
    "unit_system",
]

_ALLOC_HDR_RE = re.compile(
    r"ALLOC\s+Allocation/bundle report\s+([0-9.eE+-]+)\s+Days\s+report step\s+(\d+),\s+(.+?)\s*$"
)


def _parse_date_any(text: str) -> str:
    s = text.strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d %b %Y", "%d-%b-%Y"):
        try:
            return dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return s


def _parse_float(tok: str) -> float:
    s = tok.strip()
    if not s:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _parse_filter_set(raw: Optional[str]) -> Optional[Set[str]]:
    if not raw:
        return None
    vals = {x.strip() for x in raw.split(",") if x.strip()}
    return vals if vals else None


def parse_unaln(
    unaln_path: Union[str, Path],
    out_dir: Union[str, Path],
    tag: Optional[str] = None,
    dates_filter: Optional[Sequence[str]] = None,
    pattern_sets: Optional[Sequence[str]] = None,
    injectors: Optional[Sequence[str]] = None,
    producers: Optional[Sequence[str]] = None,
    min_flow: float = 0.0,
    matrix_date: Optional[str] = None,
    matrix_metric: str = "inj_alloc_frac",
    max_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream-parse .UNALN TSV and emit well-pair CSV, well summary CSV, and optional matrix CSV."""
    src_p = Path(unaln_path)
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    stem_tag = tag or src_p.stem

    date_set: Optional[Set[str]] = (
        {_parse_date_any(d) for d in dates_filter if d.strip()} if dates_filter else None
    )
    pset_set: Optional[Set[str]] = {p.strip() for p in pattern_sets if p.strip()} if pattern_sets else None
    inj_set: Optional[Set[str]] = {w.strip() for w in injectors if w.strip()} if injectors else None
    prod_set: Optional[Set[str]] = {w.strip() for w in producers if w.strip()} if producers else None

    rows: List[Dict[str, Any]] = []
    dates_seen: Set[str] = set()
    psets_seen: Set[str] = set()
    lines_scanned = 0

    with src_p.open("r", encoding="utf-8", errors="replace") as f:
        # Skip 2 header rows (column names + units)
        hdr1 = f.readline()
        hdr2 = f.readline()
        if not hdr1:
            raise ValueError("Empty UNALN file: {}".format(src_p))

        for line in f:
            lines_scanned += 1
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 10:
                continue
            pset = parts[0].strip()
            inj = parts[1].strip()
            prod = parts[2].strip()
            d_iso = _parse_date_any(parts[3])

            if len(dates_seen) < 2000:
                dates_seen.add(d_iso)
            if len(psets_seen) < 50:
                psets_seen.add(pset)

            if pset_set is not None and pset not in pset_set:
                continue
            if date_set is not None and d_iso not in date_set:
                continue
            if inj_set is not None and inj not in inj_set:
                continue
            if prod_set is not None and prod not in prod_set:
                continue

            oil_r = _parse_float(parts[4])
            wat_r = _parse_float(parts[5])
            winj_r = _parse_float(parts[6])
            pres = _parse_float(parts[7])
            eff = _parse_float(parts[8])
            pv = _parse_float(parts[9])

            if min_flow > 0.0:
                max_f = max(
                    0.0 if np.isnan(oil_r) else abs(oil_r),
                    0.0 if np.isnan(wat_r) else abs(wat_r),
                    0.0 if np.isnan(winj_r) else abs(winj_r),
                )
                if max_f < min_flow:
                    continue

            rows.append(
                {
                    "pattern_set": pset,
                    "date": d_iso,
                    "injector": inj,
                    "producer": prod,
                    "oil_prod_stbd": oil_r,
                    "water_prod_stbd": wat_r,
                    "water_inj_stbd": winj_r,
                    "pressure_psia": pres,
                    "efficiency_frac": eff,
                    "pore_volume_rb": pv,
                    "inj_alloc_frac": np.nan,
                    "prod_oil_alloc_frac": np.nan,
                    "unit_system": UNIT_SYSTEM,
                }
            )
            if max_rows is not None and len(rows) >= max_rows:
                break

    df = pd.DataFrame(rows, columns=UNALN_PAIR_COLUMNS)
    if not df.empty:
        # Compute per-(pattern_set, date, injector) water injection allocation share
        inj_tot = df.groupby(["pattern_set", "date", "injector"])["water_inj_stbd"].transform("sum")
        df["inj_alloc_frac"] = np.where(inj_tot > 0.0, df["water_inj_stbd"] / inj_tot, np.nan)
        prod_oil_tot = df.groupby(["pattern_set", "date", "producer"])["oil_prod_stbd"].transform("sum")
        df["prod_oil_alloc_frac"] = np.where(prod_oil_tot > 0.0, df["oil_prod_stbd"] / prod_oil_tot, np.nan)

    pairs_csv = out_d / "{}_unaln_pairs.csv".format(stem_tag)
    df.to_csv(str(pairs_csv), index=False, na_rep="", encoding="utf-8")

    # Build injector-level rollup summary
    summary_csv = out_d / "{}_unaln_well_summary.csv".format(stem_tag)
    if not df.empty:
        grp = df.groupby(["pattern_set", "date", "injector"], as_index=False).agg(
            {
                "producer": "nunique",
                "water_inj_stbd": "sum",
                "oil_prod_stbd": "sum",
                "water_prod_stbd": "sum",
                "pore_volume_rb": "sum",
                "inj_alloc_frac": "sum",
            }
        )
        grp = grp.rename(
            columns={
                "producer": "connected_producers",
                "inj_alloc_frac": "inj_alloc_frac_sum",
            }
        )
        grp["oil_to_water_inj_ratio"] = np.where(
            grp["water_inj_stbd"] > 0.0, grp["oil_prod_stbd"] / grp["water_inj_stbd"], np.nan
        )
        grp["unit_system"] = UNIT_SYSTEM
        grp.to_csv(str(summary_csv), index=False, na_rep="", encoding="utf-8")
        summary_rows = int(len(grp))
    else:
        pd.DataFrame(
            columns=[
                "pattern_set",
                "date",
                "injector",
                "connected_producers",
                "water_inj_stbd",
                "oil_prod_stbd",
                "water_prod_stbd",
                "pore_volume_rb",
                "inj_alloc_frac_sum",
                "oil_to_water_inj_ratio",
                "unit_system",
            ]
        ).to_csv(str(summary_csv), index=False, encoding="utf-8")
        summary_rows = 0

    matrix_csv_path = None
    if matrix_date is not None and not df.empty:
        m_date = _parse_date_any(matrix_date)
        sub = df[df["date"] == m_date]
        if pset_set is None and sub["pattern_set"].nunique() > 1:
            # Prefer FS_INJECTOR_BASED if multiple pattern sets exist
            if "FS_INJECTOR_BASED" in set(sub["pattern_set"]):
                sub = sub[sub["pattern_set"] == "FS_INJECTOR_BASED"]
        if not sub.empty:
            piv = sub.pivot_table(
                index="injector",
                columns="producer",
                values=matrix_metric,
                aggfunc="sum",
                fill_value=0.0,
            )
            m_path = out_d / "{}_alloc_matrix_{}.csv".format(stem_tag, m_date)
            piv.to_csv(str(m_path), encoding="utf-8")
            matrix_csv_path = str(m_path)

    return {
        "mode": "unaln",
        "source": str(src_p),
        "lines_scanned": lines_scanned,
        "dates_seen_sample": sorted(dates_seen)[:10],
        "dates_seen_count": len(dates_seen),
        "pattern_sets_seen": sorted(psets_seen),
        "pair_rows": int(len(df)),
        "summary_rows": summary_rows,
        "pairs_csv": str(pairs_csv),
        "summary_csv": str(summary_csv),
        "matrix_csv": matrix_csv_path,
        "unit_system": UNIT_SYSTEM,
    }


def parse_alloc(
    alloc_path: Union[str, Path],
    out_dir: Union[str, Path],
    tag: Optional[str] = None,
    steps_filter: Optional[Sequence[int]] = None,
    dates_filter: Optional[Sequence[str]] = None,
    wells_filter: Optional[Sequence[str]] = None,
    include_totals: bool = False,
    max_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream-parse formatted ASCII .ALLOC bundle report for gas rates, volumes, and fractions."""
    src_p = Path(alloc_path)
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    stem_tag = tag or src_p.stem

    step_set: Optional[Set[int]] = {int(s) for s in steps_filter} if steps_filter else None
    date_set: Optional[Set[str]] = (
        {_parse_date_any(d) for d in dates_filter if d.strip()} if dates_filter else None
    )
    well_set: Optional[Set[str]] = {w.strip() for w in wells_filter if w.strip()} if wells_filter else None

    cur_step: Optional[int] = None
    cur_days: float = float("nan")
    cur_date: str = ""
    step_active = True
    steps_seen: List[int] = []
    steps_seen_set: Set[int] = set()
    rows: List[Dict[str, Any]] = []
    lines_scanned = 0

    with src_p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            lines_scanned += 1
            if "Allocation/bundle report" in line:
                m = _ALLOC_HDR_RE.search(line)
                if m:
                    cur_days = float(m.group(1))
                    cur_step = int(m.group(2))
                    cur_date = _parse_date_any(m.group(3))
                    if cur_step not in steps_seen_set:
                        steps_seen_set.add(cur_step)
                        steps_seen.append(cur_step)
                    step_ok = (step_set is None or cur_step in step_set) and (
                        date_set is None or cur_date in date_set
                    )
                    step_active = step_ok
                    # Early exit optimization if we already passed max requested step/date
                    if step_set is not None and cur_step > max(step_set):
                        break
                    if date_set is not None and cur_date > max(date_set):
                        break
                continue

            if not step_active or cur_step is None:
                continue
            if "|" not in line or line.lstrip().startswith("|---"):
                continue

            parts = [p.strip() for p in line.split("|")]
            # Valid data rows have leading & trailing empty split -> 17 parts (indices 1..15 are 15 columns)
            if len(parts) < 17:
                continue
            wells_col = parts[1]
            flow_dir = parts[2]
            if not wells_col or wells_col.startswith("Start") or wells_col.startswith("Streamline") or wells_col.startswith("Bundle"):
                continue

            w_tokens = wells_col.split()
            if len(w_tokens) == 1:
                if not include_totals:
                    continue
                start_w, end_w = w_tokens[0], ""
            elif len(w_tokens) >= 2:
                start_w, end_w = w_tokens[0], w_tokens[1]
            else:
                continue

            if well_set is not None and (start_w not in well_set and end_w not in well_set):
                continue

            # Ensure numeric payload column looks like a number
            oil_r = _parse_float(parts[3])
            wat_r = _parse_float(parts[5])
            if np.isnan(oil_r) and np.isnan(wat_r):
                continue

            rows.append(
                {
                    "report_step": cur_step,
                    "time_days": cur_days,
                    "date": cur_date,
                    "start_well": start_w,
                    "end_well": end_w,
                    "flow_direction": flow_dir or "TOTAL",
                    "oil_rate_stbd": oil_r,
                    "oil_frac": _parse_float(parts[4]),
                    "water_rate_stbd": wat_r,
                    "water_frac": _parse_float(parts[6]),
                    "gas_rate_mscfd": _parse_float(parts[7]),
                    "gas_frac": _parse_float(parts[8]),
                    "conn_oil_stb": _parse_float(parts[9]),
                    "conn_water_stb": _parse_float(parts[10]),
                    "conn_gas_mmscf": _parse_float(parts[11]),
                    "res_rate_rbd": _parse_float(parts[12]),
                    "res_frac": _parse_float(parts[13]),
                    "pore_volume_rb": _parse_float(parts[14]),
                    "pv_weighted_pressure_psia": _parse_float(parts[15]),
                    "unit_system": UNIT_SYSTEM,
                }
            )
            if max_rows is not None and len(rows) >= max_rows:
                break

    df = pd.DataFrame(rows, columns=ALLOC_PAIR_COLUMNS)
    out_csv = out_d / "{}_alloc_pairs.csv".format(stem_tag)
    df.to_csv(str(out_csv), index=False, na_rep="", encoding="utf-8")

    return {
        "mode": "alloc",
        "source": str(src_p),
        "lines_scanned": lines_scanned,
        "steps_seen_sample": steps_seen[:15],
        "pair_rows": int(len(df)),
        "pairs_csv": str(out_csv),
        "unit_system": UNIT_SYSTEM,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream-parse INTERSECT/FrontSim .UNALN and .ALLOC streamline allocation files."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_un = sub.add_parser("unaln", help="Parse .UNALN TSV into clean pair CSV, well rollup, and matrix")
    p_un.add_argument("--unaln", required=True, help="Path to .UNALN file")
    p_un.add_argument("--out-dir", required=True, help="Output directory")
    p_un.add_argument("--tag", default=None, help="Output filename prefix")
    p_un.add_argument("--dates", default=None, help="Comma-separated dates (YYYY-MM-DD or dd/mm/yyyy)")
    p_un.add_argument("--pattern-sets", default=None, help="Comma-separated PatternSet filter (e.g. FS_INJECTOR_BASED)")
    p_un.add_argument("--injectors", default=None, help="Comma-separated START injector well names")
    p_un.add_argument("--producers", default=None, help="Comma-separated END producer well names")
    p_un.add_argument("--min-flow", type=float, default=0.0, help="Minimum rate threshold (STB/D)")
    p_un.add_argument("--matrix-date", default=None, help="Optional date to export Injector x Producer matrix CSV")
    p_un.add_argument("--matrix-metric", default="inj_alloc_frac", help="Metric for matrix pivot (default inj_alloc_frac)")
    p_un.add_argument("--max-rows", type=int, default=None, help="Optional row cap")

    p_al = sub.add_parser("alloc", help="Parse formatted .ALLOC report on-demand for gas rates & fractions")
    p_al.add_argument("--alloc", required=True, help="Path to .ALLOC file")
    p_al.add_argument("--out-dir", required=True, help="Output directory")
    p_al.add_argument("--tag", default=None, help="Output filename prefix")
    p_al.add_argument("--steps", default=None, help="Comma-separated report step integers (e.g. 759,760)")
    p_al.add_argument("--dates", default=None, help="Comma-separated dates (YYYY-MM-DD)")
    p_al.add_argument("--wells", default=None, help="Comma-separated well names (matches Start or End)")
    p_al.add_argument("--include-totals", action="store_true", help="Include well-level total rows")
    p_al.add_argument("--max-rows", type=int, default=None, help="Optional row cap")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cmd == "unaln":
        res = parse_unaln(
            unaln_path=args.unaln,
            out_dir=args.out_dir,
            tag=args.tag,
            dates_filter=[x.strip() for x in args.dates.split(",") if x.strip()] if args.dates else None,
            pattern_sets=[x.strip() for x in args.pattern_sets.split(",") if x.strip()] if args.pattern_sets else None,
            injectors=[x.strip() for x in args.injectors.split(",") if x.strip()] if args.injectors else None,
            producers=[x.strip() for x in args.producers.split(",") if x.strip()] if args.producers else None,
            min_flow=args.min_flow,
            matrix_date=args.matrix_date,
            matrix_metric=args.matrix_metric,
            max_rows=args.max_rows,
        )
    elif args.cmd == "alloc":
        res = parse_alloc(
            alloc_path=args.alloc,
            out_dir=args.out_dir,
            tag=args.tag,
            steps_filter=[int(x.strip()) for x in args.steps.split(",") if x.strip()] if args.steps else None,
            dates_filter=[x.strip() for x in args.dates.split(",") if x.strip()] if args.dates else None,
            wells_filter=[x.strip() for x in args.wells.split(",") if x.strip()] if args.wells else None,
            include_totals=args.include_totals,
            max_rows=args.max_rows,
        )
    else:
        raise ValueError("Unknown subcommand: {}".format(args.cmd))

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
