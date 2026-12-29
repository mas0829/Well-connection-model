#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified Historical Observation Parser & Lightweight History-Matching Helpers.

Supports Scenario A lightweight history matching for already-history-matched full-field
INTERSECT models (.afi) sliced into 3D OPM sectors & 1D GPSNet networks:
1. Auto-parses standard INTERSECT / company-platform observation CSVs
   (`date, well, WOPR, WWPR, WBHP, WBP9`, plus optional `WWCT`, `WWIR`), as well as
   legacy internal `wopr_stbd/wwpr_stbd/wbhp_psia` headers.
2. Auto-parses optional PLT production logging CSVs (`date, well, k_top, k_bot,
   flow_frac_pct`, optional `water_frac_pct`). Cleanly skipped when absent.
3. Computes orthogonal per-connection `WPIMULT` layer weighting (`PLT_CF_CALIBRATION.INC`)
   from PLT flow splits while preserving total well PI (orthogonal to whole-well WPIMULT).
4. Provides ready-to-download standard CSV templates for workbench users.
"""

import datetime as dt
import io
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

BAR_TO_PSIA = 14.5037738

# Column alias map (lowercased, stripped of spaces/punctuation) -> canonical name
_WELLS_COL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "date": ("date", "time", "datetime", "report_date", "prod_date", "日期", "时间"),
    "well": ("well", "wellname", "well_name", "uwi", "entity", "井号", "井名"),
    "wopr_stbd": ("wopr", "wopr_stbd", "woprh", "oil_rate", "oil_bopd", "qoil", "qo", "日产油", "产油"),
    "wwpr_stbd": ("wwpr", "wwpr_stbd", "wwprh", "water_rate", "water_bwpd", "qwat", "qw", "日产水", "产水"),
    "wlpr_stbd": ("wlpr", "wlpr_stbd", "wlprh", "liquid_rate", "liq_blpd", "qliq", "ql", "日产液", "产液"),
    "wwct_pct": ("wwct", "wwct_pct", "wwcth", "wct", "wct_pct", "watercut", "water_cut", "含水", "含水率"),
    "wbhp_psia": ("wbhp", "wbhp_psia", "wbhp_psi", "wbhp_bar", "wbhp_bara", "wbhph", "bhp", "bhp_psia", "bhp_bar", "井底流压", "流压"),
    "wbp9_psia": ("wbp9", "wbp9_psia", "wbp9_psi", "wbp9_bar", "wbp9_bara", "wbp", "static_p", "p_res", "地层压力", "静压"),
    "wwir_stbd": ("wwir", "wwir_stbd", "wwirh", "inj_rate", "water_inj", "qinj", "日注水", "注水量"),
}

_PLT_COL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "date": ("date", "log_date", "plt_date", "test_date", "日期", "测井日期"),
    "well": ("well", "wellname", "well_name", "uwi", "井号"),
    "k_top": ("k_top", "ktop", "k1", "k_from", "k", "layer_top", "layer", "顶层k", "层号"),
    "k_bot": ("k_bot", "kbot", "k2", "k_to", "layer_bot", "底层k"),
    "flow_frac_pct": ("flow_frac_pct", "flow_pct", "liq_pct", "liquid_pct", "split_pct", "flow_frac", "contrib_pct", "产液占比", "流量占比"),
    "water_frac_pct": ("water_frac_pct", "water_pct", "wct_pct", "layer_wct", "产水占比", "分层含水"),
}


def _norm_key(col_name: str) -> str:
    s = str(col_name or "").strip().lower()
    # Strip trailing parenthesized unit like "WOPR (STB/D)" -> "wopr"
    s_no_paren = re.sub(r"\s*\([^)]*\)\s*", "", s).strip()
    s_clean = re.sub(r"[\s\-/]+", "_", s_no_paren).strip("_")
    return s_clean


def _header_indicates_bar(raw_col: str) -> bool:
    s = str(raw_col or "").lower()
    return any(tok in s for tok in ("_bar", "(bar", "bara", "barsa", "bar)"))


def _read_csv_flexible(src: Union[str, Path, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(src, pd.DataFrame):
        return src.copy()
    if isinstance(src, Path):
        with src.open("r", encoding="utf-8-sig", newline="") as f:
            return pd.read_csv(f)
    s = str(src)
    # Distinguish raw CSV text from file path
    if "\n" in s or "\r" in s or ("," in s and not Path(s).is_file()):
        return pd.read_csv(io.StringIO(s.lstrip("\ufeff")))
    p = Path(s)
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return pd.read_csv(f)


def normalize_obs_dataframe(
    df_raw: pd.DataFrame,
    pressure_unit: str = "auto",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalize standard INTERSECT/company-platform well history DataFrame into canonical columns.

    Canonical output columns:
      date (YYYY-MM-DD), well (UPPER), wopr_stbd, wwpr_stbd, wlpr_stbd,
      wwct_pct (0..100), wbhp_psia, wbp9_psia, wwir_stbd
    """
    if df_raw is None or df_raw.empty:
        raise ValueError("历史观测表为空，请提供至少包含 date, well, WOPR/WWPR/WBHP 的 CSV")

    warnings: List[str] = []
    col_map: Dict[str, str] = {}
    bar_cols: Dict[str, bool] = {}

    for raw_c in df_raw.columns:
        nk = _norm_key(raw_c)
        matched: Optional[str] = None
        for canon, aliases in _WELLS_COL_ALIASES.items():
            if nk in aliases or raw_c.strip().lower() in aliases:
                matched = canon
                break
        if matched and matched not in col_map:
            col_map[matched] = raw_c
            bar_cols[matched] = _header_indicates_bar(raw_c)

    if "date" not in col_map or "well" not in col_map:
        raise ValueError(
            "观测表缺少必需列 `date` 或 `well`（当前识别列：{}）".format(list(df_raw.columns))
        )

    out = pd.DataFrame()
    # Normalize date to YYYY-MM-DD
    parsed_dt = pd.to_datetime(df_raw[col_map["date"]], errors="coerce")
    bad_dt = int(parsed_dt.isna().sum())
    if bad_dt > 0:
        warnings.append("忽略 {} 行无法解析的日期记录".format(bad_dt))
    out["date"] = parsed_dt.dt.strftime("%Y-%m-%d")
    out["well"] = df_raw[col_map["well"]].astype(str).str.strip().str.upper()

    num_cols = ("wopr_stbd", "wwpr_stbd", "wlpr_stbd", "wwct_pct", "wbhp_psia", "wbp9_psia", "wwir_stbd")
    present_flags: Dict[str, bool] = {}
    for cc in num_cols:
        if cc in col_map:
            vals = pd.to_numeric(df_raw[col_map[cc]], errors="coerce")
            if cc in ("wbhp_psia", "wbp9_psia"):
                is_bar = (pressure_unit == "bar") or (pressure_unit == "auto" and bar_cols.get(cc, False))
                if is_bar:
                    vals = vals * BAR_TO_PSIA
                    warnings.append("检测到压力列 `{}` 为 bar，已自动换算为 psia（×14.5038）".format(col_map[cc]))
            out[cc] = vals.astype(np.float64)
            present_flags[cc] = bool(vals.notna().any())
        else:
            out[cc] = np.nan
            present_flags[cc] = False

    # Drop invalid date / empty well rows
    out = out[out["date"].notna() & (out["well"] != "") & (out["well"] != "NAN")].copy()
    if out.empty:
        raise ValueError("清洗后无有效观测记录，请检查 date/well 列格式")

    # Clamp negative rates with warning
    for rc in ("wopr_stbd", "wwpr_stbd", "wlpr_stbd", "wwir_stbd"):
        neg_cnt = int((out[rc] < 0).sum())
        if neg_cnt > 0:
            out.loc[out[rc] < 0, rc] = 0.0
            warnings.append("列 `{}` 存在 {} 处负值，已钳位为 0".format(rc, neg_cnt))

    # Derive WLPR if absent
    if not present_flags["wlpr_stbd"] and (present_flags["wopr_stbd"] or present_flags["wwpr_stbd"]):
        out["wlpr_stbd"] = out["wopr_stbd"].fillna(0.0) + out["wwpr_stbd"].fillna(0.0)
        present_flags["wlpr_stbd"] = True

    # Normalize WWCT to percent (0..100) or derive from WOPR/WWPR
    if present_flags["wwct_pct"]:
        max_wct = float(out["wwct_pct"].max(skipna=True))
        if np.isfinite(max_wct) and max_wct <= 1.05:
            out["wwct_pct"] = out["wwct_pct"] * 100.0
    elif present_flags["wopr_stbd"] and present_flags["wwpr_stbd"]:
        ql = out["wopr_stbd"].fillna(0.0) + out["wwpr_stbd"].fillna(0.0)
        out["wwct_pct"] = np.where(ql > 1e-6, 100.0 * out["wwpr_stbd"].fillna(0.0) / np.maximum(ql, 1e-6), 0.0)
        present_flags["wwct_pct"] = True

    # Deduplicate (date, well) keeping last
    out = out.sort_values(["date", "well"]).drop_duplicates(subset=["date", "well"], keep="last").reset_index(drop=True)

    # Coverage stats
    n_rows = int(len(out))
    wbhp_valid = out["wbhp_psia"].notna() & (out["wbhp_psia"] > 50.0)
    wbp9_valid = out["wbp9_psia"].notna() & (out["wbp9_psia"] > 50.0)
    wbhp_cov = round(100.0 * float(wbhp_valid.sum()) / max(1, n_rows), 1)
    wbp9_cov = round(100.0 * float(wbp9_valid.sum()) / max(1, n_rows), 1)

    if not present_flags["wbp9_psia"]:
        warnings.append("未提供 WBP9 静压列，OPM 拟合将自动跳过静压残差项")
    if wbhp_cov < 70.0:
        warnings.append("WBHP 连续覆盖率 {:.1f}% < 70%，建议关注缺压时段（已标定仍优先用连续 BHP 段）".format(wbhp_cov))

    wells_sorted = sorted(out["well"].unique().tolist())
    dates_sorted = sorted(out["date"].unique().tolist())

    qc = {
        "n_rows": n_rows,
        "n_wells": len(wells_sorted),
        "wells": wells_sorted,
        "n_dates": len(dates_sorted),
        "date_min": dates_sorted[0] if dates_sorted else None,
        "date_max": dates_sorted[-1] if dates_sorted else None,
        "recognized_columns": col_map,
        "has_wopr": present_flags["wopr_stbd"],
        "has_wwpr": present_flags["wwpr_stbd"],
        "has_wwct": present_flags["wwct_pct"],
        "has_wbhp": present_flags["wbhp_psia"],
        "has_wbp9": present_flags["wbp9_psia"],
        "has_wwir": present_flags["wwir_stbd"],
        "wbhp_coverage_pct": wbhp_cov,
        "wbp9_coverage_pct": wbp9_cov,
        "control_recommendation": "BHP" if wbhp_cov >= 70.0 else "LRAT",
        "warnings": warnings,
    }
    return out, qc


def parse_history_wells_csv(
    src: Union[str, Path, pd.DataFrame],
    pressure_unit: str = "auto",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    df_raw = _read_csv_flexible(src)
    return normalize_obs_dataframe(df_raw, pressure_unit=pressure_unit)


def parse_history_plt_csv(
    src: Union[str, Path, pd.DataFrame],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Parse optional PLT layer flow-split CSV (`date, well, k_top, k_bot, flow_frac_pct`)."""
    df_raw = _read_csv_flexible(src)
    if df_raw is None or df_raw.empty:
        return [], {"ready": False, "n_rows": 0, "n_wells": 0, "wells": [], "dates": [], "warnings": ["PLT 表为空，已跳过"]}

    col_map: Dict[str, str] = {}
    for raw_c in df_raw.columns:
        nk = _norm_key(raw_c)
        for canon, aliases in _PLT_COL_ALIASES.items():
            if nk in aliases or raw_c.strip().lower() in aliases:
                if canon not in col_map:
                    col_map[canon] = raw_c
                break

    missing_req = [c for c in ("well", "k_top", "flow_frac_pct") if c not in col_map]
    if missing_req:
        raise ValueError("PLT 表缺少必需列 {}（当前识别列：{}）".format(missing_req, list(df_raw.columns)))

    warnings: List[str] = []
    tmp = pd.DataFrame()
    if "date" in col_map:
        dt_s = pd.to_datetime(df_raw[col_map["date"]], errors="coerce").dt.strftime("%Y-%m-%d")
        tmp["date"] = dt_s.fillna("LATEST")
    else:
        tmp["date"] = "LATEST"
        warnings.append("PLT 表未含 date 列，默认按最近快照对齐")

    tmp["well"] = df_raw[col_map["well"]].astype(str).str.strip().str.upper()
    tmp["k_top"] = pd.to_numeric(df_raw[col_map["k_top"]], errors="coerce")
    if "k_bot" in col_map:
        tmp["k_bot"] = pd.to_numeric(df_raw[col_map["k_bot"]], errors="coerce").fillna(tmp["k_top"])
    else:
        tmp["k_bot"] = tmp["k_top"]
    tmp["flow_frac_pct"] = pd.to_numeric(df_raw[col_map["flow_frac_pct"]], errors="coerce")
    if "water_frac_pct" in col_map:
        tmp["water_frac_pct"] = pd.to_numeric(df_raw[col_map["water_frac_pct"]], errors="coerce")
    else:
        tmp["water_frac_pct"] = np.nan

    tmp = tmp.dropna(subset=["k_top", "flow_frac_pct"]).copy()
    tmp = tmp[(tmp["well"] != "") & (tmp["well"] != "NAN") & (tmp["flow_frac_pct"] >= 0)].copy()
    if tmp.empty:
        return [], {"ready": False, "n_rows": 0, "n_wells": 0, "wells": [], "dates": [], "warnings": ["PLT 清洗后无有效行"]}

    # Auto-scale [0, 1] fractions to percent [0, 100] per (date, well)
    records: List[Dict[str, Any]] = []
    for (d_str, w_nm), grp in tmp.groupby(["date", "well"]):
        vals = grp["flow_frac_pct"].values.astype(np.float64)
        s_val = float(np.sum(vals))
        if s_val <= 0.0:
            continue
        if s_val <= 1.05:
            vals = vals * 100.0
            s_val = float(np.sum(vals))
        if abs(s_val - 100.0) > 5.0:
            warnings.append("PLT {} @ {} 原始占比合计 {:.1f}%，已归一化至 100%".format(w_nm, d_str, s_val))
        norm_vals = 100.0 * vals / max(s_val, 1e-9)
        for idx_r, (_, row) in enumerate(grp.iterrows()):
            kt = int(round(float(row["k_top"])))
            kb = int(round(float(row["k_bot"])))
            if kb < kt:
                kt, kb = kb, kt
            wfp = float(row["water_frac_pct"]) if pd.notna(row["water_frac_pct"]) else None
            if wfp is not None and wfp <= 1.05:
                wfp = round(wfp * 100.0, 2)
            records.append({
                "date": str(d_str),
                "well": str(w_nm),
                "k_top": kt,
                "k_bot": kb,
                "flow_frac_pct": round(float(norm_vals[idx_r]), 2),
                "water_frac_pct": round(wfp, 2) if wfp is not None else None,
            })

    wells_s = sorted({r["well"] for r in records})
    dates_s = sorted({r["date"] for r in records})
    qc = {
        "ready": len(records) > 0,
        "n_rows": len(records),
        "n_wells": len(wells_s),
        "wells": wells_s,
        "dates": dates_s,
        "warnings": warnings,
    }
    return records, qc


def _extract_conn_ijk(c: Any) -> Tuple[int, int, int]:
    """Extract (i_loc, j_loc, k_loc) from either a list/tuple [i, j, k] or dict."""
    if isinstance(c, (list, tuple)) and len(c) >= 3:
        return int(c[0]), int(c[1]), int(c[2])
    if isinstance(c, dict):
        return (
            int(c.get("i_loc", c.get("i", 1))),
            int(c.get("j_loc", c.get("j", 1))),
            int(c.get("k_loc", c.get("k", 1))),
        )
    raise ValueError("Unsupported connection coordinate entry: {!r}".format(c))


def calibrate_plt_layer_cf(
    sector_dir: Union[str, Path],
    plt_records: List[Dict[str, Any]],
    min_mult: float = 0.15,
    max_mult: float = 3.50,
    damping: float = 0.80,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Derive orthogonal per-connection WPIMULT layer weights from PLT production logs.

    For each well in `plt_records`, compares PLT observed flow fraction across its perforated
    K-intervals against prior k*h (PERMX * DZ) share from `grid_props_cache.npz` (or uniform
    prior when cache is absent). Outputs per-connection `WPIMULT` lines normalized so the
    weighted average multiplier per well stays ~1.0 (orthogonal to whole-well WPIMULT).
    """
    sdir = Path(sector_dir).resolve()
    manifest_p = sdir / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}
    existing_conns = manifest.get("existing_conns_by_well") or {}

    # Optional PERMX * DZ prior from grid_props_cache.npz
    permx = None
    dz = None
    npz_p = sdir / "include" / "grid_props_cache.npz"
    if npz_p.is_file():
        try:
            data = np.load(str(npz_p))
            if "permx" in data and "dz" in data:
                permx = data["permx"]
                dz = data["dz"]
        except Exception:
            permx = None
            dz = None

    # Group PLT records by well (using latest date per well)
    by_well: Dict[str, List[Dict[str, Any]]] = {}
    latest_date: Dict[str, str] = {}
    for rec in plt_records:
        w = str(rec["well"]).upper()
        d = str(rec.get("date") or "LATEST")
        if w not in latest_date or d >= latest_date[w]:
            latest_date[w] = d
    for rec in plt_records:
        w = str(rec["well"]).upper()
        if str(rec.get("date") or "LATEST") == latest_date[w]:
            by_well.setdefault(w, []).append(rec)

    conn_multipliers: List[Dict[str, Any]] = []
    per_well_summary: List[Dict[str, Any]] = []
    skipped_wells: List[str] = []

    for w, intervals in sorted(by_well.items()):
        conns = existing_conns.get(w) or []
        if not conns:
            skipped_wells.append(w)
            continue

        # Compute prior k*h weight for every existing connection
        conn_ijk: List[Tuple[int, int, int]] = []
        conn_kh: List[float] = []
        for c in conns:
            i1, j1, k1 = _extract_conn_ijk(c)
            conn_ijk.append((i1, j1, k1))
            kh = 1.0
            if permx is not None and dz is not None:
                ni, nj, nk = permx.shape
                if 1 <= i1 <= ni and 1 <= j1 <= nj and 1 <= k1 <= nk:
                    val = float(permx[i1 - 1, j1 - 1, k1 - 1]) * float(dz[i1 - 1, j1 - 1, k1 - 1])
                    if np.isfinite(val) and val > 1e-6:
                        kh = val
            conn_kh.append(kh)
        total_kh = max(sum(conn_kh), 1e-9)

        # Assign target share from PLT intervals
        raw_mults = [1.0] * len(conns)
        matched_conns = 0
        for iv in intervals:
            kt, kb = int(iv["k_top"]), int(iv["k_bot"])
            obs_frac = max(0.005, float(iv["flow_frac_pct"]) / 100.0)
            idxs = [
                idx for idx, (_, _, k1) in enumerate(conn_ijk)
                if kt <= k1 <= kb
            ]
            if not idxs:
                continue
            matched_conns += len(idxs)
            prior_frac = max(0.005, sum(conn_kh[idx] for idx in idxs) / total_kh)
            ratio = (obs_frac / prior_frac) ** float(damping)
            ratio = max(float(min_mult), min(float(max_mult), ratio))
            for idx in idxs:
                raw_mults[idx] = ratio

        if matched_conns == 0:
            skipped_wells.append(w)
            continue

        # Normalize so kh-weighted mean multiplier equals 1.0 (orthogonal to whole-well WPIMULT)
        w_avg = sum(conn_kh[idx] * raw_mults[idx] for idx in range(len(conns))) / total_kh
        norm_mults = [
            round(max(float(min_mult), min(float(max_mult), rm / max(w_avg, 1e-9))), 4)
            for rm in raw_mults
        ]

        for idx, (i1, j1, k1) in enumerate(conn_ijk):
            conn_multipliers.append({
                "well": w,
                "i_loc": i1,
                "j_loc": j1,
                "k_loc": k1,
                "mult": norm_mults[idx],
            })

        per_well_summary.append({
            "well": w,
            "plt_date": latest_date[w],
            "n_intervals": len(intervals),
            "n_conns_calibrated": matched_conns,
            "mult_min": round(min(norm_mults), 4),
            "mult_max": round(max(norm_mults), 4),
        })

    lines = [
        "-- PLT Layer Flow-Split Per-Connection WPIMULT Calibration (Orthogonal to Whole-Well WPIMULT)",
        "-- Generated: {} | damping={} | bounds=[{}, {}]".format(
            dt.datetime.now().isoformat(timespec="seconds"), damping, min_mult, max_mult
        ),
        "WPIMULT",
    ]
    for cm in conn_multipliers:
        lines.append("  '{}' {:.4f} {} {} {} /".format(cm["well"], cm["mult"], cm["i_loc"], cm["j_loc"], cm["k_loc"]))
    lines.append("/\n")
    inc_text = "\n".join(lines)

    out_inc = sdir / "include" / "PLT_CF_CALIBRATION.INC"
    out_json = sdir / "include" / "plt_cf_calibration.json"
    if not dry_run and conn_multipliers:
        out_inc.parent.mkdir(parents=True, exist_ok=True)
        out_inc.write_text(inc_text, encoding="utf-8")
        out_json.write_text(
            json.dumps(
                {
                    "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
                    "calibration_inc": str(out_inc),
                    "wells": per_well_summary,
                    "connections": conn_multipliers,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return {
        "applied": bool(conn_multipliers) and not dry_run,
        "dry_run": dry_run,
        "calibration_inc": str(out_inc),
        "n_wells_calibrated": len(per_well_summary),
        "n_connections": len(conn_multipliers),
        "wells": per_well_summary,
        "skipped_wells": skipped_wells,
        "inc_preview": inc_text if conn_multipliers else "-- No matching PLT connections calibrated\n",
    }


def generate_template_wells_csv(sector_dir: Optional[Union[str, Path]] = None) -> str:
    """Return a standard INTERSECT-header historical well observation CSV template."""
    if sector_dir is not None:
        ref = Path(sector_dir) / "reference_intersect" / "intersect_core_obs.csv"
        if ref.is_file():
            try:
                df = pd.read_csv(ref)
                # Export compact 60-row real sample in standard INTERSECT column names
                cols_map = {
                    "date": "DATE",
                    "well": "WELL",
                    "wopr_stbd": "WOPR",
                    "wwpr_stbd": "WWPR",
                    "wbhp_psia": "WBHP",
                    "wwir_stbd": "WWIR",
                }
                dates_u = sorted(df["date"].dropna().unique().tolist())
                # Skip step 0 (initial date often has 0 rates/BHP) and export 3 full active dates
                active_dates = dates_u[1:4] if len(dates_u) >= 4 else dates_u
                sub = df[df["date"].isin(active_dates)].copy()
                out = pd.DataFrame()
                for src_c, dst_c in cols_map.items():
                    if src_c in sub.columns:
                        out[dst_c] = sub[src_c]
                if "WOPR" in out.columns and "WWPR" in out.columns:
                    ql = out["WOPR"].fillna(0) + out["WWPR"].fillna(0)
                    out["WWCT"] = np.where(ql > 1e-6, (100.0 * out["WWPR"].fillna(0) / np.maximum(ql, 1e-6)).round(2), 0.0)
                if "WBHP" in out.columns:
                    # Provide realistic placeholder WBP9 (static pressure ~ BHP + 320 psi) for template preview
                    out["WBP9"] = np.where(out["WBHP"].notna() & (out["WBHP"] > 100), (out["WBHP"] + 320.0).round(1), np.nan)
                buf = io.StringIO()
                out.to_csv(buf, index=False)
                return buf.getvalue()
            except Exception:
                pass
    return (
        "DATE,WELL,WOPR,WWPR,WWCT,WBHP,WBP9,WWIR\n"
        "2026-01-01,PRD_02,2480.0,195.0,7.29,3420.0,3780.0,0.0\n"
        "2026-02-01,PRD_02,2445.0,210.0,7.91,3410.0,3768.0,0.0\n"
        "2026-01-01,PRD_10,1890.0,625.0,24.85,3350.0,3710.0,0.0\n"
        "2026-02-01,PRD_10,1840.0,655.0,26.25,3340.0,3698.0,0.0\n"
        "2026-01-01,INJ_05,0.0,0.0,0.0,5120.0,4180.0,4500.0\n"
    )


def generate_template_plt_csv() -> str:
    """Return an optional PLT production logging CSV template."""
    return (
        "DATE,WELL,K_TOP,K_BOT,FLOW_FRAC_PCT,WATER_FRAC_PCT\n"
        "2026-01-15,PRD_10,1,18,22.0,12.0\n"
        "2026-01-15,PRD_10,19,33,58.0,38.0\n"
        "2026-01-15,PRD_10,34,51,20.0,15.0\n"
        "2026-01-15,PRD_02,1,25,65.0,5.0\n"
        "2026-01-15,PRD_02,26,51,35.0,11.0\n"
    )
