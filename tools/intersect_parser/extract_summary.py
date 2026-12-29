#!/usr/bin/env python3
"""Module 1: Extract INTERSECT/Eclipse summary time series (.SMSPEC + .h5),
generate WORKOVER-aligned scenario_oil CSV, and stream-crosscheck against .UNSMRY.

Strictly Python 3.7.0 compatible.
"""

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ecl_common import (
    UNIT_SYSTEM,
    decode_eclipse_array,
    ecl_date_from_days,
    iter_eclipse_records,
    parse_smspec,
    setup_conda_env,
)

setup_conda_env()

import h5py  # noqa: E402
import numpy as np  # noqa: E402


DEFAULT_KEYWORDS: Tuple[str, ...] = (
    "FOPR",
    "FOPRH",
    "FOPT",
    "FWPR",
    "FWPRH",
    "FWPT",
    "FWCT",
    "FWCTH",
    "GOPR",
    "GOPRH",
    "GOPT",
    "WOPR",
    "WOPRH",
    "WWPR",
    "WLPR",
    "WOPT",
    "WWCT",
    "WBHP",
    "WBPC_1",
    "WBPC",
    "WGLIR",
)

TIMESERIES_COLUMNS: Tuple[str, ...] = (
    "stem",
    "entity_type",
    "entity_name",
    "keyword",
    "num",
    "unit",
    "unit_system",
    "date",
    "time_days",
    "value",
    "smspec_index",
)

WORKOVER_SCENARIO_OIL_COLUMNS: Tuple[str, ...] = (
    "case_id",
    "plan_version",
    "target_month",
    "scenario",
    "basis",
    "day",
    "day_offset",
    "evidence_version",
    "unit_id",
    "value",
)


def classify_entity_type(keyword: str) -> str:
    """Classify Eclipse/INTERSECT summary keyword prefix into entity_type."""
    if not keyword:
        return "OTHER"
    ch = keyword[0].upper()
    mapping = {
        "F": "FIELD",
        "G": "GROUP",
        "W": "WELL",
        "C": "COMPLETION",
        "B": "BLOCK",
        "R": "REGION",
        "S": "SEGMENT",
        "A": "AQUIFER",
    }
    return mapping.get(ch, "OTHER")


def _parse_csv_arg(values: Optional[List[str]]) -> Optional[List[str]]:
    if not values:
        return None
    out: List[str] = []
    seen: Set[str] = set()
    for item in values:
        for part in item.split(","):
            tok = part.strip()
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out if out else None


def _parse_iso_date(text: str) -> dt.date:
    return dt.datetime.strptime(text[:10], "%Y-%m-%d").date()


def _load_workover_case_map(spec: Optional[str]) -> Dict[str, Any]:
    if not spec:
        return {}
    stripped = spec.strip()
    if not stripped:
        return {}
    path = Path(stripped)
    if stripped.lower() == "default" and not path.exists():
        return {}
    if not path.is_file():
        raise FileNotFoundError("WORKOVER case map JSON not found: {}".format(path))
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("WORKOVER case map JSON must be an object mapping well -> config")
    return data


def _select_vectors(
    smspec: Dict[str, Any],
    wells_filter: Optional[List[str]],
    groups_filter: Optional[List[str]],
    keywords_filter: Optional[List[str]],
) -> List[Dict[str, Any]]:
    keywords = smspec["keywords"]
    names = smspec["names"]
    nums = smspec["nums"]
    units = smspec["units"]

    use_all_kw = keywords_filter is not None and len(keywords_filter) == 1 and keywords_filter[0].upper() == "ALL"
    kw_set: Optional[Set[str]] = None if use_all_kw else set(keywords_filter or DEFAULT_KEYWORDS)
    well_set: Optional[Set[str]] = set(wells_filter) if wells_filter is not None else None
    group_set: Optional[Set[str]] = set(groups_filter) if groups_filter is not None else None

    selected: List[Dict[str, Any]] = []
    seen_indices: Set[int] = set()

    for idx, kw in enumerate(keywords):
        if not kw:
            continue
        if kw_set is not None and kw not in kw_set:
            continue

        nm = names[idx] if idx < len(names) else ""
        num = int(nums[idx]) if idx < len(nums) else 0
        unit = units[idx] if idx < len(units) else ""
        etype = classify_entity_type(kw)

        # Filter placeholder entries for well / group / completion keywords
        if kw[0] in ("W", "G", "C") and nm in ("", ":+:+:+:+"):
            continue

        if etype == "FIELD" and not nm:
            nm = "FIELD"

        if etype in ("WELL", "COMPLETION"):
            if well_set is not None and nm not in well_set:
                continue
        elif etype == "GROUP":
            if group_set is not None and nm not in group_set:
                continue

        if idx not in seen_indices:
            seen_indices.add(idx)
            selected.append(
                {
                    "smspec_index": idx,
                    "entity_type": etype,
                    "entity_name": nm,
                    "keyword": kw,
                    "num": num,
                    "unit": unit,
                }
            )

    return selected


def _find_time_index(smspec: Dict[str, Any]) -> int:
    idx = smspec["index_map"].get(("TIME", "", 0))
    if idx is not None:
        return int(idx)
    for i, kw in enumerate(smspec["keywords"]):
        if kw == "TIME":
            return i
    raise ValueError("Could not locate 'TIME' vector in .SMSPEC")


def _align_time_steps(
    h5_time: np.ndarray,
    unsmry_time: np.ndarray,
    rtol: float = 1e-6,
    atol: float = 1e-4,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """Align .h5 /general/time with .UNSMRY PARAMS TIME values by timestamp."""
    n_h5 = len(h5_time)
    n_un = len(unsmry_time)
    if n_h5 == 0 or n_un == 0:
        return [], list(range(n_h5)), list(range(n_un))

    is_sorted = bool(np.all(np.diff(unsmry_time) >= 0))
    matched: List[Tuple[int, int, float]] = []
    used_un: Set[int] = set()
    unmatched_h5: List[int] = []

    for i_h5 in range(n_h5):
        th = float(h5_time[i_h5])
        best_j = -1
        best_diff = float("inf")

        if is_sorted:
            pos = int(np.searchsorted(unsmry_time, th, side="left"))
            for cand in (pos - 1, pos, pos + 1):
                if 0 <= cand < n_un and cand not in used_un:
                    diff = abs(float(unsmry_time[cand]) - th)
                    if diff < best_diff:
                        best_diff = diff
                        best_j = cand
        else:
            diffs = np.abs(unsmry_time.astype(np.float64) - th)
            order = np.argsort(diffs)
            for cand in order:
                c_int = int(cand)
                if c_int not in used_un:
                    best_j = c_int
                    best_diff = float(diffs[c_int])
                    break

        if best_j >= 0:
            tu = float(unsmry_time[best_j])
            if np.isclose(tu, th, rtol=rtol, atol=atol):
                used_un.add(best_j)
                matched.append((i_h5, best_j, best_diff))
                continue

        unmatched_h5.append(i_h5)

    unmatched_un = [j for j in range(n_un) if j not in used_un]
    return matched, unmatched_h5, unmatched_un


def _crosscheck_unsmry(
    unsmry_path: Path,
    smspec: Dict[str, Any],
    h5_start_date: Tuple[int, ...],
    h5_time: np.ndarray,
    dates: List[str],
    matched_vectors: List[Dict[str, Any]],
    h5_series: Dict[int, np.ndarray],
    missing_in_h5: List[Dict[str, Any]],
    stem: str,
) -> Dict[str, Any]:
    """Stream .UNSMRY record-by-record, slicing only requested smspec_indices."""
    time_idx = _find_time_index(smspec)
    vec_indices = [v["smspec_index"] for v in matched_vectors]
    slice_indices = np.array([time_idx] + vec_indices, dtype=np.int64)

    unsmry_start_date: Optional[List[int]] = None
    unsmry_slices: List[np.ndarray] = []
    ministeps: List[int] = []
    params_width: Optional[int] = None

    for kw, dtype, count, raw in iter_eclipse_records(
        unsmry_path, wanted={"STARTDAT", "MINISTEP", "PARAMS"}
    ):
        if kw == "STARTDAT":
            arr = decode_eclipse_array(dtype, count, raw)
            unsmry_start_date = [int(x) for x in arr]
        elif kw == "MINISTEP":
            arr = decode_eclipse_array(dtype, count, raw)
            if len(arr) > 0:
                ministeps.append(int(arr[0]))
        elif kw == "PARAMS":
            if dtype != "REAL":
                raise ValueError("Expected REAL PARAMS in .UNSMRY, got {}".format(dtype))
            if params_width is None:
                params_width = int(count)
            # Raw big-endian float32 view -> slice ONLY requested indices immediately
            vec = np.frombuffer(raw[: count * 4], dtype=">f4")
            sliced = vec[slice_indices].astype(np.float32, copy=True)
            unsmry_slices.append(sliced)

    step_count_h5 = int(len(h5_time))
    step_count_unsmry = len(unsmry_slices)
    smspec_start = [int(x) for x in smspec.get("start_date", ())]
    h5_start_list = [int(x) for x in h5_start_date]

    start_date_match = len(h5_start_list) >= 3 and len(smspec_start) >= 3 and (
        h5_start_list[:3] == smspec_start[:3]
    )
    if unsmry_start_date is not None and len(unsmry_start_date) >= 3:
        start_date_match = start_date_match and (unsmry_start_date[:3] == h5_start_list[:3])

    if step_count_unsmry == 0:
        return {
            "stem": stem,
            "unit_system": UNIT_SYSTEM,
            "unsmry_path": str(unsmry_path),
            "start_date_h5": h5_start_list,
            "start_date_smspec": smspec_start,
            "start_date_unsmry": unsmry_start_date,
            "start_date_match": start_date_match,
            "step_count_h5": step_count_h5,
            "step_count_unsmry": 0,
            "matched_steps": 0,
            "unmatched_h5_steps": step_count_h5,
            "unmatched_unsmry_steps": 0,
            "matched_vectors": len(matched_vectors),
            "missing_in_h5_count": len(missing_in_h5),
            "missing_in_h5": missing_in_h5,
            "max_time_diff_days": None,
            "max_abs_diff": None,
            "max_rel_diff": None,
            "passed": False,
            "error": "No PARAMS records found in .UNSMRY",
        }

    unsmry_mat = np.vstack(unsmry_slices)  # shape: (step_count_unsmry, 1 + n_vecs)
    unsmry_time = unsmry_mat[:, 0]

    matched_pairs, unmatched_h5, unmatched_un = _align_time_steps(h5_time, unsmry_time)
    matched_steps = len(matched_pairs)

    if matched_steps == 0 or not matched_vectors:
        return {
            "stem": stem,
            "unit_system": UNIT_SYSTEM,
            "unsmry_path": str(unsmry_path),
            "start_date_h5": h5_start_list,
            "start_date_smspec": smspec_start,
            "start_date_unsmry": unsmry_start_date,
            "start_date_match": start_date_match,
            "step_count_h5": step_count_h5,
            "step_count_unsmry": step_count_unsmry,
            "matched_steps": 0,
            "unmatched_h5_steps": len(unmatched_h5),
            "unmatched_unsmry_steps": len(unmatched_un),
            "matched_vectors": len(matched_vectors),
            "missing_in_h5_count": len(missing_in_h5),
            "missing_in_h5": missing_in_h5,
            "max_time_diff_days": None,
            "max_abs_diff": None,
            "max_rel_diff": None,
            "passed": False,
            "error": "No matching time steps or vectors between .h5 and .UNSMRY",
        }

    h5_idx_arr = np.array([p[0] for p in matched_pairs], dtype=np.int64)
    un_idx_arr = np.array([p[1] for p in matched_pairs], dtype=np.int64)
    max_time_diff = float(max(p[2] for p in matched_pairs))

    max_abs_diff = 0.0
    max_rel_diff = 0.0
    worst_abs_detail: Optional[Dict[str, Any]] = None
    worst_rel_detail: Optional[Dict[str, Any]] = None
    per_kw_stats: Dict[str, Dict[str, Any]] = {}

    for col_offset, vec_meta in enumerate(matched_vectors):
        sidx = vec_meta["smspec_index"]
        kw = vec_meta["keyword"]
        h5_vals = h5_series[sidx][h5_idx_arr].astype(np.float64)
        un_vals = unsmry_mat[un_idx_arr, 1 + col_offset].astype(np.float64)

        abs_diffs = np.abs(h5_vals - un_vals)
        denom = np.maximum(np.maximum(np.abs(h5_vals), np.abs(un_vals)), 1e-12)
        rel_diffs = np.where(abs_diffs == 0.0, 0.0, abs_diffs / denom)

        v_abs_pos = int(np.argmax(abs_diffs))
        v_abs_max = float(abs_diffs[v_abs_pos])
        v_rel_pos = int(np.argmax(rel_diffs))
        v_rel_max = float(rel_diffs[v_rel_pos])

        kw_entry = per_kw_stats.setdefault(
            kw,
            {"vectors": 0, "max_abs_diff": 0.0, "max_rel_diff": 0.0},
        )
        kw_entry["vectors"] += 1
        if v_abs_max > kw_entry["max_abs_diff"]:
            kw_entry["max_abs_diff"] = v_abs_max
        if v_rel_max > kw_entry["max_rel_diff"]:
            kw_entry["max_rel_diff"] = v_rel_max

        if v_abs_max >= max_abs_diff:
            max_abs_diff = v_abs_max
            i_h5 = int(h5_idx_arr[v_abs_pos])
            worst_abs_detail = {
                "keyword": kw,
                "entity_name": vec_meta["entity_name"],
                "smspec_index": sidx,
                "date": dates[i_h5],
                "time_days": float(h5_time[i_h5]),
                "h5_value": float(h5_vals[v_abs_pos]),
                "unsmry_value": float(un_vals[v_abs_pos]),
                "abs_diff": v_abs_max,
                "rel_diff": float(rel_diffs[v_abs_pos]),
            }

        if v_rel_max >= max_rel_diff:
            max_rel_diff = v_rel_max
            i_h5 = int(h5_idx_arr[v_rel_pos])
            worst_rel_detail = {
                "keyword": kw,
                "entity_name": vec_meta["entity_name"],
                "smspec_index": sidx,
                "date": dates[i_h5],
                "time_days": float(h5_time[i_h5]),
                "h5_value": float(h5_vals[v_rel_pos]),
                "unsmry_value": float(un_vals[v_rel_pos]),
                "abs_diff": float(abs_diffs[v_rel_pos]),
                "rel_diff": v_rel_max,
            }

    passed = bool(
        start_date_match
        and matched_steps > 0
        and len(matched_vectors) > 0
        and len(missing_in_h5) == 0
        and (max_abs_diff <= 1e-3 or max_rel_diff <= 1e-5)
    )

    return {
        "stem": stem,
        "unit_system": UNIT_SYSTEM,
        "unsmry_path": str(unsmry_path),
        "params_width": params_width,
        "start_date_h5": h5_start_list,
        "start_date_smspec": smspec_start,
        "start_date_unsmry": unsmry_start_date,
        "start_date_match": start_date_match,
        "step_count_h5": step_count_h5,
        "step_count_unsmry": step_count_unsmry,
        "matched_steps": matched_steps,
        "unmatched_h5_steps": len(unmatched_h5),
        "unmatched_unsmry_steps": len(unmatched_un),
        "unmatched_h5_times_sample": [float(h5_time[i]) for i in unmatched_h5[:10]],
        "unmatched_unsmry_times_sample": [float(unsmry_time[j]) for j in unmatched_un[:10]],
        "matched_vectors": len(matched_vectors),
        "missing_in_h5_count": len(missing_in_h5),
        "missing_in_h5": missing_in_h5,
        "max_time_diff_days": max_time_diff,
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "worst_abs_diff_detail": worst_abs_detail,
        "worst_rel_diff_detail": worst_rel_detail,
        "per_keyword_summary": per_kw_stats,
        "passed": passed,
    }


def run_extract_summary(
    case_dir: Path,
    stem: str,
    out_dir: Path,
    wells_filter: Optional[List[str]] = None,
    groups_filter: Optional[List[str]] = None,
    keywords_filter: Optional[List[str]] = None,
    crosscheck_unsmry: bool = False,
    workover_case_map_spec: Optional[str] = None,
) -> Dict[str, Any]:
    smspec_path = case_dir / "{}.SMSPEC".format(stem)
    h5_path = case_dir / "{}.h5".format(stem)
    unsmry_path = case_dir / "{}.UNSMRY".format(stem)

    if not smspec_path.is_file():
        raise FileNotFoundError("Missing .SMSPEC file: {}".format(smspec_path))
    if not h5_path.is_file():
        raise FileNotFoundError("Missing .h5 file: {}".format(h5_path))
    if crosscheck_unsmry and not unsmry_path.is_file():
        raise FileNotFoundError("Missing .UNSMRY file for crosscheck: {}".format(unsmry_path))

    out_dir.mkdir(parents=True, exist_ok=True)
    case_map = _load_workover_case_map(workover_case_map_spec)
    default_map_cfg = case_map.get("_defaults") or case_map.get("defaults") or {}

    smspec = parse_smspec(smspec_path)
    selected_vectors = _select_vectors(smspec, wells_filter, groups_filter, keywords_filter)

    # Ensure WOPR for selected wells (or wells in well_filter) is also read for WORKOVER scenario_oil
    well_names_for_workover: List[str] = []
    seen_wells_workover: Set[str] = set()
    for v in selected_vectors:
        if v["entity_type"] == "WELL" and v["entity_name"] not in seen_wells_workover:
            seen_wells_workover.add(v["entity_name"])
            well_names_for_workover.append(v["entity_name"])
    if wells_filter:
        for w in wells_filter:
            if w not in seen_wells_workover:
                seen_wells_workover.add(w)
                well_names_for_workover.append(w)

    extra_wopr_indices: Dict[str, int] = {}
    selected_sidx_set: Set[int] = {v["smspec_index"] for v in selected_vectors}
    for w in well_names_for_workover:
        wopr_idx = smspec["index_map"].get(("WOPR", w, 0))
        if wopr_idx is not None:
            extra_wopr_indices[w] = int(wopr_idx)

    h5_series: Dict[int, np.ndarray] = {}
    matched_vectors: List[Dict[str, Any]] = []
    missing_in_h5: List[Dict[str, Any]] = []

    with h5py.File(str(h5_path), "r") as h5f:
        h5_start_arr = h5f["/general/start_date"][:]
        h5_start_date = tuple(int(x) for x in h5_start_arr)
        smspec_start = tuple(int(x) for x in smspec.get("start_date", ()))
        if len(smspec_start) >= 3 and h5_start_date[:3] != smspec_start[:3]:
            raise ValueError(
                "Start date mismatch between .h5 ({}) and .SMSPEC ({})".format(
                    h5_start_date[:3], smspec_start[:3]
                )
            )

        h5_time = h5f["/general/time"][:].astype(np.float32, copy=True)
        dates = [ecl_date_from_days(h5_start_date, float(t)) for t in h5_time]

        for vec_meta in selected_vectors:
            kw = vec_meta["keyword"]
            sidx = vec_meta["smspec_index"]
            ds_path = "/summary_vectors/{}/{}/values".format(kw, sidx)
            if ds_path not in h5f:
                missing_in_h5.append(vec_meta)
                continue
            vals = h5f[ds_path][:].astype(np.float32, copy=True)
            h5_series[sidx] = vals
            matched_vectors.append(vec_meta)

        for w, widx in extra_wopr_indices.items():
            if widx not in h5_series:
                ds_path = "/summary_vectors/WOPR/{}/values".format(widx)
                if ds_path in h5f:
                    h5_series[widx] = h5f[ds_path][:].astype(np.float32, copy=True)

    # 1. Write <stem>_summary_timeseries.csv
    ts_csv_path = out_dir / "{}_summary_timeseries.csv".format(stem)
    ts_row_count = 0
    with ts_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(TIMESERIES_COLUMNS)
        for vec_meta in matched_vectors:
            sidx = vec_meta["smspec_index"]
            vals = h5_series[sidx]
            etype = vec_meta["entity_type"]
            ename = vec_meta["entity_name"]
            kw = vec_meta["keyword"]
            num = vec_meta["num"]
            unit = vec_meta["unit"]
            for i in range(len(h5_time)):
                writer.writerow(
                    [
                        stem,
                        etype,
                        ename,
                        kw,
                        num,
                        unit,
                        UNIT_SYSTEM,
                        dates[i],
                        repr(float(h5_time[i])),
                        repr(float(vals[i])),
                        sidx,
                    ]
                )
                ts_row_count += 1

    # 2. Write <stem>_workover_scenario_oil.csv
    workover_csv_path = out_dir / "{}_workover_scenario_oil.csv".format(stem)
    workover_row_count = 0
    workover_rate_rows = 0
    workover_day_bbl_rows = 0
    first_step_date = _parse_iso_date(dates[0]) if dates else None

    dt_days: List[Optional[float]] = [None] * len(h5_time)
    for i in range(1, len(h5_time)):
        dt_days[i] = float(h5_time[i]) - float(h5_time[i - 1])

    seen_workover_keys: Set[Tuple[Any, ...]] = set()
    with workover_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(WORKOVER_SCENARIO_OIL_COLUMNS)

        for well in well_names_for_workover:
            widx = extra_wopr_indices.get(well)
            if widx is None or widx not in h5_series:
                continue
            vals = h5_series[widx]

            w_cfg = case_map.get(well) or {}
            case_id = str(w_cfg.get("case_id") or well)
            plan_version = str(w_cfg.get("plan_version") or default_map_cfg.get("plan_version") or stem)
            evidence_version = str(w_cfg.get("evidence_version") or default_map_cfg.get("evidence_version") or "v1")
            unit_id = str(w_cfg.get("unit_id") or default_map_cfg.get("unit_id") or "DEMO_UNIT")
            target_month_override = w_cfg.get("target_month") or default_map_cfg.get("target_month")
            start_date_str = w_cfg.get("start_date") or default_map_cfg.get("start_date")
            run_start_date = _parse_iso_date(start_date_str) if start_date_str else first_step_date

            for i in range(len(h5_time)):
                day_str = dates[i]
                cur_date = _parse_iso_date(day_str)
                if run_start_date is None:
                    continue
                day_offset = (cur_date - run_start_date).days
                if day_offset < 0:
                    continue

                raw_val = float(vals[i])
                if not math.isfinite(raw_val):
                    raise ValueError(
                        "Non-finite WOPR value at well={} step={} ({})".format(well, i, day_str)
                    )
                if -1e-9 <= raw_val < 0.0:
                    raw_val = 0.0
                elif raw_val < 0.0:
                    raise ValueError(
                        "Negative WOPR value {} at well={} step={} ({})".format(
                            raw_val, well, i, day_str
                        )
                    )

                target_month = str(target_month_override) if target_month_override else day_str[:7]
                val_str = "0" if raw_val == 0.0 else repr(raw_val)

                # Always emit rate_bopd
                key_rate = (
                    case_id,
                    plan_version,
                    target_month,
                    "intersect",
                    "rate_bopd",
                    day_str,
                    day_offset,
                    evidence_version,
                    unit_id,
                )
                if key_rate not in seen_workover_keys:
                    seen_workover_keys.add(key_rate)
                    writer.writerow(
                        [
                            case_id,
                            plan_version,
                            target_month,
                            "intersect",
                            "rate_bopd",
                            day_str,
                            day_offset,
                            evidence_version,
                            unit_id,
                            val_str,
                        ]
                    )
                    workover_row_count += 1
                    workover_rate_rows += 1

                # Emit day_bbl ONLY when dt_days == 1.0
                step_dt = dt_days[i]
                if step_dt is not None and abs(step_dt - 1.0) <= 1e-6:
                    key_bbl = (
                        case_id,
                        plan_version,
                        target_month,
                        "intersect",
                        "day_bbl",
                        day_str,
                        day_offset,
                        evidence_version,
                        unit_id,
                    )
                    if key_bbl not in seen_workover_keys:
                        seen_workover_keys.add(key_bbl)
                        writer.writerow(
                            [
                                case_id,
                                plan_version,
                                target_month,
                                "intersect",
                                "day_bbl",
                                day_str,
                                day_offset,
                                evidence_version,
                                unit_id,
                                val_str,
                            ]
                        )
                        workover_row_count += 1
                        workover_day_bbl_rows += 1

    # 3. Optional streaming .UNSMRY crosscheck
    crosscheck_report: Optional[Dict[str, Any]] = None
    crosscheck_json_path: Optional[Path] = None
    if crosscheck_unsmry:
        crosscheck_report = _crosscheck_unsmry(
            unsmry_path=unsmry_path,
            smspec=smspec,
            h5_start_date=h5_start_date,
            h5_time=h5_time,
            dates=dates,
            matched_vectors=matched_vectors,
            h5_series=h5_series,
            missing_in_h5=missing_in_h5,
            stem=stem,
        )
        crosscheck_json_path = out_dir / "{}_summary_crosscheck.json".format(stem)
        with crosscheck_json_path.open("w", encoding="utf-8") as f:
            json.dump(crosscheck_report, f, indent=2, ensure_ascii=False)

    return {
        "stem": stem,
        "unit_system": UNIT_SYSTEM,
        "matched_vectors": len(matched_vectors),
        "missing_in_h5": len(missing_in_h5),
        "step_count_h5": int(len(h5_time)),
        "timeseries_csv": str(ts_csv_path),
        "timeseries_rows": ts_row_count,
        "workover_scenario_oil_csv": str(workover_csv_path),
        "workover_rows": workover_row_count,
        "workover_rate_rows": workover_rate_rows,
        "workover_day_bbl_rows": workover_day_bbl_rows,
        "crosscheck_json": str(crosscheck_json_path) if crosscheck_json_path else None,
        "crosscheck": crosscheck_report,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract INTERSECT summary time series (.SMSPEC + .h5), WORKOVER scenario_oil CSV, and .UNSMRY crosscheck."
    )
    p.add_argument("--case-dir", required=True, help="Directory containing .SMSPEC, .h5, and .UNSMRY")
    p.add_argument("--stem", required=True, help="Simulation case file stem")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--wells", action="append", help="Comma-separated well names (optional)")
    p.add_argument("--groups", action="append", help="Comma-separated group names (optional)")
    p.add_argument(
        "--keywords",
        action="append",
        help="Comma-separated summary keywords (default: standard WORKOVER production/pressure set; use ALL for all)",
    )
    p.add_argument(
        "--crosscheck-unsmry",
        action="store_true",
        help="Stream <stem>.UNSMRY and cross-check values against <stem>.h5",
    )
    p.add_argument(
        "--workover-case-map",
        default=None,
        help="Optional JSON file mapping well -> WORKOVER metadata (or 'default')",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    summary = run_extract_summary(
        case_dir=Path(args.case_dir),
        stem=args.stem,
        out_dir=Path(args.out_dir),
        wells_filter=_parse_csv_arg(args.wells),
        groups_filter=_parse_csv_arg(args.groups),
        keywords_filter=_parse_csv_arg(args.keywords),
        crosscheck_unsmry=bool(args.crosscheck_unsmry),
        workover_case_map_spec=args.workover_case_map,
    )
    print(json.dumps({
        "stem": summary["stem"],
        "unit_system": summary["unit_system"],
        "matched_vectors": summary["matched_vectors"],
        "missing_in_h5": summary["missing_in_h5"],
        "step_count_h5": summary["step_count_h5"],
        "timeseries_csv": summary["timeseries_csv"],
        "timeseries_rows": summary["timeseries_rows"],
        "workover_scenario_oil_csv": summary["workover_scenario_oil_csv"],
        "workover_rows": summary["workover_rows"],
        "workover_rate_rows": summary["workover_rate_rows"],
        "workover_day_bbl_rows": summary["workover_day_bbl_rows"],
        "crosscheck_json": summary["crosscheck_json"],
        "crosscheck_passed": summary["crosscheck"]["passed"] if summary["crosscheck"] else None,
        "max_abs_diff": summary["crosscheck"]["max_abs_diff"] if summary["crosscheck"] else None,
        "max_rel_diff": summary["crosscheck"]["max_rel_diff"] if summary["crosscheck"] else None,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
