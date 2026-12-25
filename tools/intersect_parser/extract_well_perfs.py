#!/usr/bin/env python3
"""Module 2b: Extract well/perforation static & dynamic cell properties and WORKOVER evidence.

Strictly Python 3.7.0 compatible and memory-safe:
- Imports ecl_common first so Conda DLLs are on PATH before numpy/pandas/h5py.
- Parses one or more *_ECL2IX_IX.ixf files supporting BOTH split [...]/[...]/{...}
  blocks (e.g. Relative_Permeability_Hysteresis_ECL2IX_IX.ixf) AND 10/12-column
  [...] tables (HM_V2 / GL), with DATE <= step_date filtering and deduplication
  by (well, i, j, k, completion).
- Streams .X#### (INTEHEAD, DOUBHEAD, ZWEL, IWEL, ICON, SCON, PRESSURE, SOIL,
  SWAT, SGAS), dynamically deriving niconz and nsconz because INTEHEAD[25..26]
  are -2345 in INTERSECT, and immediately freeing full 3D/active arrays per step.
- Streams .INIT (PORO, PERMX, PERMY, PERMZ, DEPTH, TOPS, BOTTOMS) once, slicing
  only at unique active_idx values.
- Computes kh-weighted and PORV-weighted pressure and saturations over OPEN
  connections and ALL connections, compares against .h5/.SMSPEC WBHP, WBPC_1
  (fallback WBPC), WOPR, WWCT, and emits WORKOVER-compliant evidence CSV.
"""

import argparse
import csv
import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import ecl_common  # noqa: E402  (also runs setup_conda_env())
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import extract_grid_index as egi  # noqa: E402


CELL_COLUMNS = [
    "stem",
    "step_tag",
    "date",
    "time_days",
    "well",
    "completion",
    "i",
    "j",
    "k",
    "active_idx",
    "cellid",
    "ixf_status",
    "icon_status",
    "transmissibility",
    "kh",
    "skin",
    "porv_rb",
    "poro",
    "permx_md",
    "permy_md",
    "permz_md",
    "depth_ft",
    "tops_ft",
    "bottoms_ft",
    "pressure_psi",
    "soil_frac",
    "swat_frac",
    "sgas_frac",
    "soil_pct",
    "swat_pct",
    "sgas_pct",
    "sat_sum_frac",
    "unit_system",
]

SUMMARY_COLUMNS = [
    "stem",
    "step_tag",
    "date",
    "time_days",
    "well",
    "well_presence",
    "status_note",
    "n_conns_total",
    "n_conns_open",
    "open_p_kh_psi",
    "open_p_porv_psi",
    "all_p_kh_psi",
    "all_p_porv_psi",
    "open_soil_kh_pct",
    "open_swat_kh_pct",
    "open_sgas_kh_pct",
    "open_soil_porv_pct",
    "wbhp_psi",
    "wbpc_psi",
    "p_kh_minus_wbpc_psi",
    "wopr_bopd",
    "wwct_frac",
    "unit_system",
]

WORKOVER_EVIDENCE_COLUMNS = [
    "case_id",
    "target_zone",
    "kind",
    "version",
    "available_at",
    "acquired_at",
    "pressure_psi",
    "saturation_pct",
    "phase",
    "inflow_pct",
    "depth_interval",
    "match_status",
    "match_available_at",
    "plt_version",
    "rst_version",
    "note",
]

_TOKEN_RE = re.compile(r'\(\s*\d+\s+\d+\s+\d+\s*\)|"[^"]*"|\S+')
_CELL_RE = re.compile(r'\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)')
_DATE_RE = re.compile(r'^\s*DATE\s+"?([^"\n]+?)"?\s*$', re.IGNORECASE)
_WELLDEF_RE = re.compile(r'^\s*WellDef\s+"([^"]+)"\s*\{', re.IGNORECASE)
_SET_STATUS_RE = re.compile(r'set_status\s*\(\s*cells\s*=\s*\[(.*?)\]\s+Status\s*=\s*"?([A-Za-z0-9_]+)"?\s*\)', re.IGNORECASE)
_SET_PI_RE = re.compile(r'set_pi_multiplier\s*\(\s*cells\s*=\s*\[(.*?)\]\s+Multiplier\s*=\s*([^\s\)]+)\s*\)', re.IGNORECASE)
_KV_LIST_RE = re.compile(r'^([A-Za-z0-9_]+)\s*=\s*\[(.*)\]\s*$')
_KV_SCALAR_RE = re.compile(r'^([A-Za-z0-9_]+)\s*=\s*"?([^"\s]+)"?\s*$')


def _parse_ixf_date(date_str: str) -> Optional[dt.date]:
    s = date_str.strip().strip('"').strip()
    if not s:
        return None
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    # Fallback: take first token before whitespace
    first = s.split()[0]
    for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(first, fmt).date()
        except ValueError:
            continue
    raise ValueError("Unrecognized IXF DATE format: {!r}".format(date_str))


def _strip_quotes_and_comments_for_braces(line: str) -> str:
    # Remove trailing # or -- comment outside quotes, then count braces outside quotes
    out = []
    in_q = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == '"':
            in_q = not in_q
            i += 1
            continue
        if not in_q:
            if ch == "#":
                break
            if ch == "-" and i + 1 < n and line[i + 1] == "-":
                break
            out.append(ch)
        i += 1
    return "".join(out)


def _tokenize_ixf_row(line: str) -> List[str]:
    return _TOKEN_RE.findall(line)


def _parse_cell_token(tok: str) -> Tuple[int, int, int]:
    m = _CELL_RE.match(tok.strip())
    if not m:
        raise ValueError("Expected (I J K) cell token, got {!r}".format(tok))
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _to_float_or_none(tok: str) -> Optional[float]:
    t = tok.strip().strip('"')
    if not t:
        return None
    try:
        val = float(t)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _map_ixf_col_to_field(col_name: str) -> Optional[str]:
    c = col_name.strip().lower()
    mapping = {
        "cell": "cell",
        "completion": "completion",
        "segmentnode": "segment_node",
        "status": "ixf_status",
        "transmissibility": "transmissibility",
        "pimultiplier": "pi_multiplier",
        "wellboreradius": "wellbore_radius",
        "pressureequivalentradius": "peaceman_re",
        "skin": "skin",
        "permeabilitythickness": "kh",
        "rockregionname": "rock_region",
        "penetrationdirection": "penetration_dir",
    }
    return mapping.get(c)


def _apply_row_fields(rec: Dict[str, Any], fields: Dict[str, Any]) -> None:
    for k, v in fields.items():
        if v is not None:
            rec[k] = v


def parse_ixf_events(
    ixf_paths: Sequence[Union[str, Path]],
    target_wells: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Parse one or more .ixf files into chronological WellToCellConnections events.

    Supports both:
    - Split [...] and {...} blocks (e.g. Relative_Permeability_Hysteresis_ECL2IX_IX.ixf)
    - 10-column and 12-column [...] tables + set_status/set_pi_multiplier/{PiMultiplier=[ADD ...]}
      (e.g. HM_V2_ECL2IX_IX.ixf, GL_ECL2IX_IX.ixf)
    """
    events: List[Dict[str, Any]] = []
    event_order = 0

    for file_idx, raw_path in enumerate(ixf_paths):
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError("IXF file not found: {}".format(p))

        current_date: Optional[dt.date] = None
        brace_depth = 0
        current_well: Optional[str] = None
        well_depth: int = -1
        well_active: bool = False

        # State per WellDef { ... } block for split blocks
        welldef_table_blocks: List[Tuple[List[str], List[Dict[str, Any]]]] = []
        welldef_brace_updates: List[Tuple[str, List[str]]] = []
        welldef_cell_cmds: List[Tuple[str, List[Tuple[int, int, int]], Any]] = []

        in_wtcc_table = False
        table_cols: List[str] = []
        table_rows: List[Dict[str, Any]] = []

        in_wtcc_brace = False
        wtcc_brace_depth = -1

        def flush_welldef_block() -> None:
            nonlocal event_order
            if not current_well or not well_active:
                return
            if not welldef_table_blocks and not welldef_brace_updates and not welldef_cell_cmds:
                return
            events.append(
                {
                    "sort_date": current_date if current_date is not None else dt.date(1800, 1, 1),
                    "ixf_date": current_date,
                    "file_idx": file_idx,
                    "order": event_order,
                    "well": current_well,
                    "source_ixf": p.name,
                    "table_blocks": list(welldef_table_blocks),
                    "brace_updates": list(welldef_brace_updates),
                    "cell_cmds": list(welldef_cell_cmds),
                }
            )
            event_order += 1

        with p.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#") or stripped.startswith("--"):
                    continue

                # DATE marker at top level (or anywhere outside WellToCellConnections)
                if not in_wtcc_table:
                    m_date = _DATE_RE.match(stripped)
                    if m_date:
                        current_date = _parse_ixf_date(m_date.group(1))
                        continue

                # Inside WellToCellConnections [ ... ]
                if in_wtcc_table:
                    if stripped.startswith("]"):
                        in_wtcc_table = False
                        if well_active and table_cols:
                            welldef_table_blocks.append((table_cols, table_rows))
                        table_cols = []
                        table_rows = []
                        continue
                    end_bracket = stripped.endswith("]")
                    row_text = stripped[:-1].strip() if end_bracket else stripped
                    if row_text:
                        tokens = _tokenize_ixf_row(row_text)
                        if not table_cols:
                            table_cols = [t.strip().strip('"') for t in tokens]
                        else:
                            row_dict: Dict[str, Any] = {}
                            for col_idx, col_name in enumerate(table_cols):
                                if col_idx >= len(tokens):
                                    break
                                field = _map_ixf_col_to_field(col_name)
                                if field is None:
                                    continue
                                tok = tokens[col_idx]
                                if field == "cell":
                                    row_dict["cell"] = _parse_cell_token(tok)
                                elif field in ("completion", "ixf_status", "rock_region", "penetration_dir"):
                                    val_str = tok.strip().strip('"')
                                    if field == "ixf_status":
                                        val_str = val_str.upper()
                                    row_dict[field] = val_str
                                elif field == "segment_node":
                                    fv = _to_float_or_none(tok)
                                    row_dict[field] = int(fv) if fv is not None else None
                                else:
                                    row_dict[field] = _to_float_or_none(tok)
                            if row_dict:
                                table_rows.append(row_dict)
                    if end_bracket:
                        in_wtcc_table = False
                        if well_active and table_cols:
                            welldef_table_blocks.append((table_cols, table_rows))
                        table_cols = []
                        table_rows = []
                    continue

                # Check WellDef opening
                m_well = _WELLDEF_RE.match(stripped)
                if m_well and current_well is None:
                    wname = m_well.group(1).strip()
                    current_well = wname
                    well_depth = brace_depth + 1
                    well_active = target_wells is None or wname in target_wells
                    welldef_table_blocks = []
                    welldef_brace_updates = []
                    welldef_cell_cmds = []

                # Track brace depth for this line
                clean_for_braces = _strip_quotes_and_comments_for_braces(stripped)
                open_b = clean_for_braces.count("{")
                close_b = clean_for_braces.count("}")
                prev_depth = brace_depth
                brace_depth += open_b - close_b

                if current_well is not None and well_active:
                    if stripped.startswith("WellToCellConnections ["):
                        in_wtcc_table = True
                        table_cols = []
                        table_rows = []
                    elif stripped.startswith("WellToCellConnections {"):
                        in_wtcc_brace = True
                        wtcc_brace_depth = prev_depth + open_b - close_b
                        if wtcc_brace_depth <= well_depth and close_b > 0:
                            in_wtcc_brace = False
                    elif in_wtcc_brace:
                        # Parse key=[...] or set_status(...) or set_pi_multiplier(...)
                        m_ss = _SET_STATUS_RE.search(stripped)
                        m_sp = _SET_PI_RE.search(stripped)
                        if m_ss:
                            cells = [(int(a), int(b), int(c)) for a, b, c in _CELL_RE.findall(m_ss.group(1))]
                            welldef_cell_cmds.append(("status", cells, m_ss.group(2).upper()))
                        elif m_sp:
                            cells = [(int(a), int(b), int(c)) for a, b, c in _CELL_RE.findall(m_sp.group(1))]
                            welldef_cell_cmds.append(("pi_multiplier", cells, _to_float_or_none(m_sp.group(2))))
                        else:
                            m_kvl = _KV_LIST_RE.match(stripped)
                            if m_kvl:
                                kname = m_kvl.group(1)
                                inner = m_kvl.group(2).strip()
                                if inner:
                                    vals = _tokenize_ixf_row(inner)
                                    if vals and vals[0].upper() == "ADD":
                                        vals = vals[1:]
                                    if vals:
                                        welldef_brace_updates.append((kname, vals))
                            else:
                                m_kvs = _KV_SCALAR_RE.match(stripped)
                                if m_kvs:
                                    welldef_brace_updates.append((m_kvs.group(1), [m_kvs.group(2)]))
                        if brace_depth < wtcc_brace_depth:
                            in_wtcc_brace = False
                    else:
                        # Outside WellToCellConnections {...} but inside WellDef {...}
                        m_ss = _SET_STATUS_RE.search(stripped)
                        m_sp = _SET_PI_RE.search(stripped)
                        if m_ss:
                            cells = [(int(a), int(b), int(c)) for a, b, c in _CELL_RE.findall(m_ss.group(1))]
                            welldef_cell_cmds.append(("status", cells, m_ss.group(2).upper()))
                        elif m_sp:
                            cells = [(int(a), int(b), int(c)) for a, b, c in _CELL_RE.findall(m_sp.group(1))]
                            welldef_cell_cmds.append(("pi_multiplier", cells, _to_float_or_none(m_sp.group(2))))

                # Check if WellDef block closed
                if current_well is not None and brace_depth < well_depth:
                    flush_welldef_block()
                    current_well = None
                    well_depth = -1
                    well_active = False
                    in_wtcc_brace = False

    return events


def resolve_ixf_connections_at_date(
    events: Sequence[Dict[str, Any]],
    step_date: dt.date,
) -> Tuple[Dict[Tuple[str, int, int, int, str], Dict[str, Any]], Dict[Tuple[str, int, int, int], List[Dict[str, Any]]]]:
    """Replay IXF events up to step_date and deduplicate to latest state per (well, i, j, k, completion)."""
    ordered = sorted(events, key=lambda ev: (ev["sort_date"], ev["file_idx"], ev["order"]))
    conn_state: Dict[Tuple[str, int, int, int, str], Dict[str, Any]] = {}

    for ev in ordered:
        ixf_d = ev["ixf_date"]
        if ixf_d is not None and ixf_d > step_date:
            continue
        well = ev["well"]
        block_keys: List[Tuple[str, int, int, int, str]] = []

        # 1. Process table blocks (cell-bearing blocks establish block_keys; split follow-up tables map positionally)
        for cols, rows in ev["table_blocks"]:
            has_cell = any(c.lower() == "cell" for c in cols)
            if has_cell:
                block_keys = []
                for row in rows:
                    if "cell" not in row:
                        continue
                    ii, jj, kk = row["cell"]
                    comp = str(row.get("completion") or "COMPLETION1")
                    key = (well, ii, jj, kk, comp)
                    block_keys.append(key)
                    rec = conn_state.get(key)
                    if rec is None:
                        rec = {
                            "well": well,
                            "i": ii,
                            "j": jj,
                            "k": kk,
                            "completion": comp,
                            "ixf_status": "OPEN",
                            "transmissibility": None,
                            "pi_multiplier": None,
                            "wellbore_radius": None,
                            "peaceman_re": None,
                            "skin": None,
                            "kh": None,
                            "rock_region": "",
                            "penetration_dir": "",
                            "ixf_date": ixf_d.isoformat() if ixf_d is not None else "MODEL_DEFINITION",
                            "source_ixf": ev["source_ixf"],
                        }
                        conn_state[key] = rec
                    fields = {k: v for k, v in row.items() if k != "cell"}
                    _apply_row_fields(rec, fields)
                    rec["ixf_date"] = ixf_d.isoformat() if ixf_d is not None else "MODEL_DEFINITION"
                    rec["source_ixf"] = ev["source_ixf"]
            else:
                # Split-block table without Cell column: align positionally to block_keys
                for r_idx, row in enumerate(rows):
                    if r_idx < len(block_keys):
                        rec = conn_state[block_keys[r_idx]]
                        _apply_row_fields(rec, row)

        # 2. Apply WellToCellConnections {...} array updates (either post-table split or pre-table [ADD ...])
        for kname, vals in ev["brace_updates"]:
            field = _map_ixf_col_to_field(kname)
            if field is None or not block_keys:
                continue
            for idx, key in enumerate(block_keys):
                if idx < len(vals):
                    tok = vals[idx]
                elif len(vals) == 1:
                    tok = vals[0]
                else:
                    continue
                rec = conn_state[key]
                if field == "ixf_status":
                    rec[field] = tok.strip().strip('"').upper()
                elif field in ("completion", "rock_region", "penetration_dir"):
                    rec[field] = tok.strip().strip('"')
                else:
                    fv = _to_float_or_none(tok)
                    if fv is not None:
                        rec[field] = fv

        # 3. Apply explicit cell-targeted commands (set_status / set_pi_multiplier)
        for cmd_type, cells, cmd_val in ev["cell_cmds"]:
            cell_set = set(cells)
            for key, rec in conn_state.items():
                if key[0] == well and (key[1], key[2], key[3]) in cell_set:
                    if cmd_type == "status" and cmd_val:
                        rec["ixf_status"] = str(cmd_val).upper()
                    elif cmd_type == "pi_multiplier" and cmd_val is not None:
                        rec["pi_multiplier"] = float(cmd_val)

    by_well_ijk: Dict[Tuple[str, int, int, int], List[Dict[str, Any]]] = {}
    for key, rec in conn_state.items():
        w_ijk = (key[0], key[1], key[2], key[3])
        by_well_ijk.setdefault(w_ijk, []).append(rec)
    for w_ijk in by_well_ijk:
        by_well_ijk[w_ijk].sort(key=lambda r: r.get("completion", ""))

    return conn_state, by_well_ijk


def _weighted_avg(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    finite_mask = np.isfinite(values) & np.isfinite(weights)
    if not np.any(finite_mask):
        return float("nan")
    vals = values[finite_mask].astype(np.float64)
    wts = np.maximum(weights[finite_mask].astype(np.float64), 0.0)
    w_sum = float(np.sum(wts))
    if w_sum > 0.0:
        return float(np.sum(vals * wts) / w_sum)
    return float(np.mean(vals))


def _resolve_input_path(raw: Optional[str], case_dir: Path, default_name: Optional[str] = None) -> Optional[Path]:
    if raw:
        p = Path(raw)
        if p.is_file():
            return p
        alt = case_dir / raw
        if alt.is_file():
            return alt
        raise FileNotFoundError("Input file not found: {} (also checked {})".format(p, alt))
    if default_name:
        cand = case_dir / default_name
        if cand.is_file():
            return cand
    return None


def _slice_init_properties(
    init_path: Optional[Path],
    unique_active_idx: np.ndarray,
    cellid: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    nact: int,
) -> Dict[str, np.ndarray]:
    wanted = {"PORO", "PERMX", "PERMY", "PERMZ", "DEPTH", "TOPS", "BOTTOMS"}
    out: Dict[str, np.ndarray] = {}
    if init_path is None or not init_path.is_file() or len(unique_active_idx) == 0:
        return out

    ntotal = int(nx) * int(ny) * int(nz)
    lin_idx = cellid[unique_active_idx].astype(np.int64) - 1

    for kw, dtype, count, raw in ecl_common.iter_eclipse_records(init_path, wanted=wanted):
        arr = np.asarray(ecl_common.decode_eclipse_array(dtype, count, raw), dtype=np.float32)
        if len(arr) == nact:
            out[kw] = arr[unique_active_idx].astype(np.float64, copy=True)
        elif len(arr) == ntotal:
            out[kw] = arr[lin_idx].astype(np.float64, copy=True)
        del arr

    return out


def _read_h5_summary_snapshot(
    h5_path: Optional[Path],
    smspec_path: Optional[Path],
    target_times: Sequence[float],
    wells: Sequence[str],
) -> Dict[Tuple[float, str], Dict[str, float]]:
    """Read WBHP, WBPC_1 (fallback WBPC), WOPR, WWCT from .h5+.SMSPEC at nearest time_days."""
    result: Dict[Tuple[float, str], Dict[str, float]] = {}
    if h5_path is None or smspec_path is None or not h5_path.is_file() or not smspec_path.is_file():
        return result

    sm = ecl_common.parse_smspec(smspec_path)
    idx_map = sm["index_map"]

    with h5py.File(str(h5_path), "r") as hf:
        h5_time = np.asarray(hf["/general/time"][()], dtype=np.float64)
        if len(h5_time) == 0:
            return result

        step_to_h5_idx: Dict[float, Optional[int]] = {}
        for t_days in target_times:
            nearest = int(np.argmin(np.abs(h5_time - float(t_days))))
            diff = abs(float(h5_time[nearest]) - float(t_days))
            step_to_h5_idx[float(t_days)] = nearest if diff <= 5.0 else None

        valid_indices = sorted({v for v in step_to_h5_idx.values() if v is not None})
        if not valid_indices:
            return result

        sv_grp = hf["/summary_vectors"]
        for w in wells:
            # Resolve vector IDs for WBHP, WBPC_1 (fallback WBPC), WOPR, WWCT
            kw_ids: Dict[str, Optional[int]] = {}
            kw_ids["WBHP"] = idx_map.get(("WBHP", w, 0))
            if ("WBPC_1", w, 0) in idx_map:
                kw_ids["WBPC"] = idx_map.get(("WBPC_1", w, 0))
                kw_ids["_WBPC_KW"] = None  # handled below
                wbpc_kw_name = "WBPC_1"
            else:
                kw_ids["WBPC"] = idx_map.get(("WBPC", w, 0))
                wbpc_kw_name = "WBPC"
            kw_ids["WOPR"] = idx_map.get(("WOPR", w, 0))
            kw_ids["WWCT"] = idx_map.get(("WWCT", w, 0))

            loaded: Dict[str, Dict[int, float]] = {}
            for out_k, real_kw in (
                ("WBHP", "WBHP"),
                ("WBPC", wbpc_kw_name),
                ("WOPR", "WOPR"),
                ("WWCT", "WWCT"),
            ):
                vid = kw_ids.get(out_k)
                loaded[out_k] = {}
                if vid is None or real_kw not in sv_grp:
                    continue
                vid_str = str(vid)
                if vid_str not in sv_grp[real_kw]:
                    continue
                ds = sv_grp[real_kw][vid_str]["values"]
                for h_idx in valid_indices:
                    loaded[out_k][h_idx] = float(ds[h_idx])

            for t_days, h_idx in step_to_h5_idx.items():
                if h_idx is None:
                    continue
                result[(t_days, w)] = {
                    "wbhp_psi": loaded["WBHP"].get(h_idx, float("nan")),
                    "wbpc_psi": loaded["WBPC"].get(h_idx, float("nan")),
                    "wopr_bopd": loaded["WOPR"].get(h_idx, float("nan")),
                    "wwct_frac": loaded["WWCT"].get(h_idx, float("nan")),
                }

    return result


def _fmt_csv_float(val: Any, decimals: int = 6) -> Any:
    if val is None:
        return ""
    if isinstance(val, float):
        if not math.isfinite(val):
            return ""
        return round(val, decimals)
    return val


def extract_well_perfs(
    case_dir: Union[str, Path],
    stem: str,
    ixf_paths: Sequence[Union[str, Path]],
    grid_index_path: Union[str, Path],
    steps: Sequence[str],
    wells: Optional[Sequence[str]],
    out_dir: Union[str, Path],
    h5_path: Optional[Union[str, Path]] = None,
    smspec_path: Optional[Union[str, Path]] = None,
    init_path: Optional[Union[str, Path]] = None,
    workover_case_map_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run full well/perforation extraction and write 3 CSV deliverables."""
    case_p = Path(case_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    gi = egi.load_grid_index(grid_index_path)
    gi_nx, gi_ny, gi_nz, gi_nact = gi["nx"], gi["ny"], gi["nz"], gi["nact"]
    cellid = gi["cellid"]
    porv = gi["porv"]

    resolved_ixf = [_resolve_input_path(str(p), case_p) for p in ixf_paths]
    resolved_ixf_clean = [p for p in resolved_ixf if p is not None]
    resolved_init = _resolve_input_path(str(init_path) if init_path else None, case_p, stem + ".INIT")
    resolved_h5 = _resolve_input_path(str(h5_path) if h5_path else None, case_p, stem + ".h5")
    resolved_smspec = _resolve_input_path(str(smspec_path) if smspec_path else None, case_p, stem + ".SMSPEC")

    case_map: Dict[str, Dict[str, Any]] = {}
    if workover_case_map_path:
        cm_p = Path(workover_case_map_path)
        if not cm_p.is_file():
            raise FileNotFoundError("workover-case-map not found: {}".format(cm_p))
        with cm_p.open("r", encoding="utf-8") as f:
            case_map = json.load(f)

    target_wells_list: Optional[List[str]] = [w.strip() for w in wells if w.strip()] if wells else None
    target_wells_set: Optional[Set[str]] = set(target_wells_list) if target_wells_list else None

    ixf_events = parse_ixf_events(resolved_ixf_clean, target_wells=target_wells_set)

    # Step 1: Stream each .X#### file once, slice PRESSURE/SOIL/SWAT/SGAS immediately, and free arrays
    raw_cell_rows: List[Dict[str, Any]] = []
    step_meta: List[Dict[str, Any]] = []
    discovered_wells: Set[str] = set()
    active_idx_set: Set[int] = set()

    x_wanted = {
        "INTEHEAD",
        "DOUBHEAD",
        "ZWEL",
        "IWEL",
        "ICON",
        "SCON",
        "PRESSURE",
        "SOIL",
        "SWAT",
        "SGAS",
    }

    for raw_step in steps:
        step_tag = raw_step.strip().lstrip(".").lstrip("X").lstrip("x")
        if step_tag.isdigit() and len(step_tag) < 4:
            step_tag = step_tag.zfill(4)
        xpath = case_p / "{}.X{}".format(stem, step_tag)
        if not xpath.is_file():
            raise FileNotFoundError("Restart file not found: {}".format(xpath))

        xrec = ecl_common.read_eclipse_dict(xpath, wanted=x_wanted)
        ih = np.asarray(xrec["INTEHEAD"], dtype=np.int32)
        dh = np.asarray(xrec["DOUBHEAD"], dtype=np.float64)
        nx, ny, nz, nact = int(ih[8]), int(ih[9]), int(ih[10]), int(ih[11])
        if (nx, ny, nz, nact) != (gi_nx, gi_ny, gi_nz, gi_nact):
            raise ValueError(
                "Restart {} dims/NACT {} != grid_index {}".format(
                    xpath.name, (nx, ny, nz, nact), (gi_nx, gi_ny, gi_nz, gi_nact)
                )
            )

        day, month, year = int(ih[64]), int(ih[65]), int(ih[66])
        step_date = dt.date(year, month, day)
        step_date_iso = step_date.isoformat()
        time_days = float(dh[0])

        nwells = int(ih[16])
        ncwmax = int(ih[17])
        niwelz = int(ih[24])
        nzwelz = int(ih[27])
        zwel = xrec["ZWEL"]
        iwel = np.asarray(xrec["IWEL"], dtype=np.int32)
        icon = np.asarray(xrec["ICON"], dtype=np.int32)
        scon = np.asarray(xrec["SCON"], dtype=np.float32)

        if nwells <= 0 or ncwmax <= 0:
            raise ValueError("Invalid NWELLS={} or NCWMAX={} in {}".format(nwells, ncwmax, xpath))

        # INTEHEAD[25..26] are -2345 in INTERSECT; derive dynamically
        niconz = len(icon) // (nwells * ncwmax)
        nsconz = len(scon) // (nwells * ncwmax)

        pressure = np.asarray(xrec["PRESSURE"], dtype=np.float32)
        soil = np.asarray(xrec["SOIL"], dtype=np.float32)
        swat = np.asarray(xrec["SWAT"], dtype=np.float32)
        sgas = np.asarray(xrec["SGAS"], dtype=np.float32) if "SGAS" in xrec else None

        zwel_map: Dict[str, int] = {}
        for w in range(nwells):
            wn = "".join(zwel[w * nzwelz : (w + 1) * nzwelz]).strip()
            if wn:
                zwel_map[wn] = w

        step_wells = target_wells_list if target_wells_list is not None else sorted(zwel_map.keys())
        discovered_wells.update(step_wells)

        _, by_well_ijk = resolve_ixf_connections_at_date(ixf_events, step_date)

        step_well_info: Dict[str, Dict[str, Any]] = {}
        for wn in step_wells:
            if wn not in zwel_map:
                step_well_info[wn] = {
                    "well_presence": "ABSENT_PRE_SPUD",
                    "n_conns_total": 0,
                    "n_conns_open": 0,
                    "rows": [],
                }
                continue

            w = zwel_map[wn]
            ncon = int(iwel[w * niwelz + 4])
            well_rows: List[Dict[str, Any]] = []
            seen_ijk_counts: Dict[Tuple[str, int, int, int], int] = {}
            open_cnt = 0

            for c in range(ncon):
                ic_off = (w * ncwmax + c) * niconz
                sc_off = (w * ncwmax + c) * nsconz
                ic = icon[ic_off : ic_off + niconz]
                sc = scon[sc_off : sc_off + nsconz]

                ii, jj, kk = int(ic[1]), int(ic[2]), int(ic[3])
                icon_stat_code = int(ic[5])
                icon_status = "OPEN" if icon_stat_code == 1 else "SHUT"
                if icon_stat_code == 1:
                    open_cnt += 1

                trans_val = float(sc[0])
                kh_val = float(sc[3])
                act_idx = int(egi.ijk_to_active(cellid, nx, ny, nz, ii, jj, kk))
                cid_val = int(cellid[act_idx]) if act_idx >= 0 else -1
                porv_val = float(porv[act_idx]) if act_idx >= 0 else float("nan")

                if act_idx >= 0:
                    active_idx_set.add(act_idx)
                    p_val = float(pressure[act_idx])
                    so_val = float(soil[act_idx])
                    sw_val = float(swat[act_idx])
                    sg_val = float(sgas[act_idx]) if sgas is not None else max(0.0, 1.0 - so_val - sw_val)
                    sat_sum = so_val + sw_val + sg_val
                else:
                    p_val = float("nan")
                    so_val = float("nan")
                    sw_val = float("nan")
                    sg_val = float("nan")
                    sat_sum = float("nan")

                w_ijk = (wn, ii, jj, kk)
                occ = seen_ijk_counts.get(w_ijk, 0)
                seen_ijk_counts[w_ijk] = occ + 1
                ixf_matches = by_well_ijk.get(w_ijk, [])
                ixf_rec = ixf_matches[occ] if occ < len(ixf_matches) else (ixf_matches[0] if ixf_matches else None)

                comp_name = ixf_rec["completion"] if ixf_rec is not None else "COMPLETION{}".format(c + 1)
                ixf_status = ixf_rec["ixf_status"] if ixf_rec is not None else "NOT_IN_IXF"
                skin_val = ixf_rec["skin"] if (ixf_rec is not None and ixf_rec.get("skin") is not None) else float("nan")

                row = {
                    "stem": stem,
                    "step_tag": step_tag,
                    "date": step_date_iso,
                    "time_days": time_days,
                    "well": wn,
                    "completion": comp_name,
                    "i": ii,
                    "j": jj,
                    "k": kk,
                    "active_idx": act_idx,
                    "cellid": cid_val,
                    "ixf_status": ixf_status,
                    "icon_status": icon_status,
                    "transmissibility": trans_val,
                    "kh": kh_val,
                    "skin": skin_val,
                    "porv_rb": porv_val,
                    "poro": float("nan"),
                    "permx_md": float("nan"),
                    "permy_md": float("nan"),
                    "permz_md": float("nan"),
                    "depth_ft": float("nan"),
                    "tops_ft": float("nan"),
                    "bottoms_ft": float("nan"),
                    "pressure_psi": p_val,
                    "soil_frac": so_val,
                    "swat_frac": sw_val,
                    "sgas_frac": sg_val,
                    "soil_pct": so_val * 100.0 if math.isfinite(so_val) else float("nan"),
                    "swat_pct": sw_val * 100.0 if math.isfinite(sw_val) else float("nan"),
                    "sgas_pct": sg_val * 100.0 if math.isfinite(sg_val) else float("nan"),
                    "sat_sum_frac": sat_sum,
                    "unit_system": ecl_common.UNIT_SYSTEM,
                }
                well_rows.append(row)
                raw_cell_rows.append(row)

            presence = "ACTIVE_OPEN" if open_cnt > 0 else "SHUT_NO_OPEN_CONNS"
            step_well_info[wn] = {
                "well_presence": presence,
                "n_conns_total": ncon,
                "n_conns_open": open_cnt,
                "rows": well_rows,
            }

        step_meta.append(
            {
                "step_tag": step_tag,
                "date": step_date_iso,
                "time_days": time_days,
                "wells": step_wells,
                "well_info": step_well_info,
            }
        )

        # Explicitly free large arrays before next restart step
        del xrec, pressure, soil, swat, sgas, iwel, icon, scon

    # Step 2: Stream .INIT once and attach static properties at unique active_idx
    sorted_active_idx = np.array(sorted(active_idx_set), dtype=np.int64)
    init_slices = _slice_init_properties(
        resolved_init, sorted_active_idx, cellid, gi_nx, gi_ny, gi_nz, gi_nact
    )
    active_pos_map = {int(aidx): pos for pos, aidx in enumerate(sorted_active_idx.tolist())}

    if init_slices:
        for row in raw_cell_rows:
            aidx = row["active_idx"]
            if aidx < 0:
                continue
            pos = active_pos_map[aidx]
            if "PORO" in init_slices:
                row["poro"] = float(init_slices["PORO"][pos])
            if "PERMX" in init_slices:
                row["permx_md"] = float(init_slices["PERMX"][pos])
            if "PERMY" in init_slices:
                row["permy_md"] = float(init_slices["PERMY"][pos])
            if "PERMZ" in init_slices:
                row["permz_md"] = float(init_slices["PERMZ"][pos])
            if "DEPTH" in init_slices:
                row["depth_ft"] = float(init_slices["DEPTH"][pos])
            if "TOPS" in init_slices:
                row["tops_ft"] = float(init_slices["TOPS"][pos])
            if "BOTTOMS" in init_slices:
                row["bottoms_ft"] = float(init_slices["BOTTOMS"][pos])

    # Step 3: Read .h5 / .SMSPEC summary reference
    target_times = [sm["time_days"] for sm in step_meta]
    h5_snap = _read_h5_summary_snapshot(
        resolved_h5, resolved_smspec, target_times, sorted(discovered_wells)
    )

    # Step 4: Build summary rows and WORKOVER evidence rows
    summary_rows: List[Dict[str, Any]] = []
    evidence_rows: List[Dict[str, Any]] = []

    for sm_step in step_meta:
        step_tag = sm_step["step_tag"]
        date_iso = sm_step["date"]
        time_days = sm_step["time_days"]

        for wn in sm_step["wells"]:
            winfo = sm_step["well_info"][wn]
            presence = winfo["well_presence"]
            n_tot = winfo["n_conns_total"]
            n_open = winfo["n_conns_open"]
            w_rows = winfo["rows"]

            active_rows = [r for r in w_rows if r["active_idx"] >= 0 and math.isfinite(r["pressure_psi"])]
            open_rows = [r for r in active_rows if r["icon_status"] == "OPEN"]

            if open_rows:
                op_p = np.array([r["pressure_psi"] for r in open_rows], dtype=np.float64)
                op_so = np.array([r["soil_pct"] for r in open_rows], dtype=np.float64)
                op_sw = np.array([r["swat_pct"] for r in open_rows], dtype=np.float64)
                op_sg = np.array([r["sgas_pct"] for r in open_rows], dtype=np.float64)
                op_kh = np.array([r["kh"] for r in open_rows], dtype=np.float64)
                op_pv = np.array([r["porv_rb"] for r in open_rows], dtype=np.float64)

                open_p_kh = _weighted_avg(op_p, op_kh)
                open_p_porv = _weighted_avg(op_p, op_pv)
                open_soil_kh = _weighted_avg(op_so, op_kh)
                open_swat_kh = _weighted_avg(op_sw, op_kh)
                open_sgas_kh = _weighted_avg(op_sg, op_kh)
                open_soil_porv = _weighted_avg(op_so, op_pv)
            else:
                open_p_kh = float("nan")
                open_p_porv = float("nan")
                open_soil_kh = float("nan")
                open_swat_kh = float("nan")
                open_sgas_kh = float("nan")
                open_soil_porv = float("nan")

            if active_rows:
                all_p = np.array([r["pressure_psi"] for r in active_rows], dtype=np.float64)
                all_kh = np.array([r["kh"] for r in active_rows], dtype=np.float64)
                all_pv = np.array([r["porv_rb"] for r in active_rows], dtype=np.float64)
                all_p_kh = _weighted_avg(all_p, all_kh)
                all_p_porv = _weighted_avg(all_p, all_pv)
            else:
                all_p_kh = float("nan")
                all_p_porv = float("nan")

            snap = h5_snap.get((time_days, wn), {})
            wbhp = snap.get("wbhp_psi", float("nan"))
            wbpc = snap.get("wbpc_psi", float("nan"))
            wopr = snap.get("wopr_bopd", float("nan"))
            wwct = snap.get("wwct_frac", float("nan"))

            p_delta = (
                open_p_kh - wbpc
                if math.isfinite(open_p_kh) and math.isfinite(wbpc)
                else float("nan")
            )

            if presence == "ABSENT_PRE_SPUD":
                status_note = "ABSENT_PRE_SPUD"
            elif presence == "SHUT_NO_OPEN_CONNS":
                status_note = "SHUT_NO_OPEN_CONNS"
            else:
                status_note = "ACTIVE_OPEN"

            summary_rows.append(
                {
                    "stem": stem,
                    "step_tag": step_tag,
                    "date": date_iso,
                    "time_days": time_days,
                    "well": wn,
                    "well_presence": presence,
                    "status_note": status_note,
                    "n_conns_total": n_tot,
                    "n_conns_open": n_open,
                    "open_p_kh_psi": open_p_kh,
                    "open_p_porv_psi": open_p_porv,
                    "all_p_kh_psi": all_p_kh,
                    "all_p_porv_psi": all_p_porv,
                    "open_soil_kh_pct": open_soil_kh,
                    "open_swat_kh_pct": open_swat_kh,
                    "open_sgas_kh_pct": open_sgas_kh,
                    "open_soil_porv_pct": open_soil_porv,
                    "wbhp_psi": wbhp,
                    "wbpc_psi": wbpc,
                    "p_kh_minus_wbpc_psi": p_delta,
                    "wopr_bopd": wopr,
                    "wwct_frac": wwct,
                    "unit_system": ecl_common.UNIT_SYSTEM,
                }
            )

            # Build WORKOVER evidence row strictly compliant with workover_pilot_import.py
            cm = case_map.get(wn, {})
            if w_rows:
                k_vals = [r["k"] for r in w_rows]
                k_min, k_max = min(k_vals), max(k_vals)
                default_zone = "{}_K{}-{}".format(stem, k_min, k_max)
            else:
                default_zone = "RESERVOIR"

            depth_rows = open_rows if open_rows else active_rows
            tops_vals = [r["tops_ft"] for r in depth_rows if math.isfinite(r["tops_ft"])]
            bots_vals = [r["bottoms_ft"] for r in depth_rows if math.isfinite(r["bottoms_ft"])]
            if tops_vals and bots_vals:
                depth_interval = "{:.1f}-{:.1f} ft".format(min(tops_vals), max(bots_vals))
            else:
                d_vals = [r["depth_ft"] for r in depth_rows if math.isfinite(r["depth_ft"])]
                depth_interval = "{:.1f}-{:.1f} ft".format(min(d_vals), max(d_vals)) if d_vals else ""

            if n_open > 0 and math.isfinite(open_p_kh) and math.isfinite(open_soil_kh):
                ev_pressure = round(max(0.0, open_p_kh), 4)
                ev_sat = round(min(100.0, max(0.0, open_soil_kh)), 4)
                ev_note = cm.get(
                    "note",
                    "ACTIVE_OPEN; n_conns={}/{}; open_p_porv_psi={:.2f}; wbpc_psi={}".format(
                        n_open,
                        n_tot,
                        open_p_porv if math.isfinite(open_p_porv) else 0.0,
                        "{:.2f}".format(wbpc) if math.isfinite(wbpc) else "NA",
                    ),
                )
            else:
                ev_pressure = ""
                ev_sat = ""
                if presence == "SHUT_NO_OPEN_CONNS":
                    ev_note = cm.get(
                        "note",
                        "SHUT_NO_OPEN_CONNS; n_conns=0/{}; all_p_kh_psi={}".format(
                            n_tot,
                            "{:.2f}".format(all_p_kh) if math.isfinite(all_p_kh) else "NA",
                        ),
                    )
                else:
                    ev_note = cm.get("note", "ABSENT_PRE_SPUD")

            evidence_rows.append(
                {
                    "case_id": str(cm.get("case_id", wn)),
                    "target_zone": str(cm.get("target_zone", default_zone)),
                    "kind": "INTERSECT",
                    "version": str(cm.get("version", "{}_X{}".format(stem, step_tag))),
                    "available_at": str(cm.get("available_at", date_iso)),
                    "acquired_at": str(cm.get("acquired_at", date_iso)),
                    "pressure_psi": ev_pressure,
                    "saturation_pct": ev_sat,
                    "phase": str(cm.get("phase", "OIL")),
                    "inflow_pct": cm.get("inflow_pct", ""),
                    "depth_interval": str(cm.get("depth_interval", depth_interval)),
                    "match_status": str(cm.get("match_status", "")),
                    "match_available_at": str(cm.get("match_available_at", "")),
                    "plt_version": str(cm.get("plt_version", "")),
                    "rst_version": str(cm.get("rst_version", "")),
                    "note": str(ev_note),
                }
            )

    # Step 5: Write CSV deliverables (with empty string for NaN, NEVER 'nan')
    cells_csv = out_p / "{}_well_perf_cells.csv".format(stem)
    summary_csv = out_p / "{}_well_perf_summary.csv".format(stem)
    evidence_csv = out_p / "{}_workover_evidence.csv".format(stem)

    df_cells = pd.DataFrame(raw_cell_rows, columns=CELL_COLUMNS)
    df_cells.to_csv(str(cells_csv), index=False, na_rep="", encoding="utf-8")

    df_summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    df_summary.to_csv(str(summary_csv), index=False, na_rep="", encoding="utf-8")

    with evidence_csv.open("w", newline="", encoding="utf-8") as ef:
        writer = csv.DictWriter(ef, fieldnames=WORKOVER_EVIDENCE_COLUMNS)
        writer.writeheader()
        for erow in evidence_rows:
            writer.writerow(erow)

    return {
        "cells_csv": str(cells_csv),
        "summary_csv": str(summary_csv),
        "evidence_csv": str(evidence_csv),
        "cell_rows": len(raw_cell_rows),
        "summary_rows": len(summary_rows),
        "evidence_rows": len(evidence_rows),
        "summary_records": summary_rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract well/perforation properties from IXF + INIT + X#### and compare with .h5."
    )
    parser.add_argument("--case-dir", required=True, help="Directory containing simulation outputs")
    parser.add_argument("--stem", required=True, help="Simulation case stem")
    parser.add_argument("--ixf", required=True, nargs="+", help="One or more *_ECL2IX_IX.ixf paths")
    parser.add_argument("--grid-index", required=True, help="Path to grid_index.npz")
    parser.add_argument("--steps", required=True, help="Comma-separated restart step tags (e.g. 0758,0841,1109)")
    parser.add_argument("--wells", default=None, help="Comma-separated well names (default: all wells)")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--h5", default=None, help="Optional .h5 path (defaults to <case-dir>/<stem>.h5)")
    parser.add_argument("--smspec", default=None, help="Optional .SMSPEC path (defaults to <case-dir>/<stem>.SMSPEC)")
    parser.add_argument("--init", default=None, help="Optional .INIT path (defaults to <case-dir>/<stem>.INIT)")
    parser.add_argument("--workover-case-map", default=None, help="Optional JSON mapping well -> WORKOVER metadata")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    wells = [w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else None
    res = extract_well_perfs(
        case_dir=args.case_dir,
        stem=args.stem,
        ixf_paths=args.ixf,
        grid_index_path=args.grid_index,
        steps=steps,
        wells=wells,
        out_dir=args.out_dir,
        h5_path=args.h5,
        smspec_path=args.smspec,
        init_path=args.init,
        workover_case_map_path=args.workover_case_map,
    )
    print(
        "Wrote well_perf_cells ({} rows) -> {}\n"
        "Wrote well_perf_summary ({} rows) -> {}\n"
        "Wrote workover_evidence ({} rows) -> {}".format(
            res["cell_rows"],
            res["cells_csv"],
            res["summary_rows"],
            res["summary_csv"],
            res["evidence_rows"],
            res["evidence_csv"],
        )
    )


if __name__ == "__main__":
    main()
