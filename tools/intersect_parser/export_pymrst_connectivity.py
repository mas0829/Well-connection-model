#!/usr/bin/env python3
"""Export a demo_case INTERSECT sector into a pymrst-compatible GPSNet asset pack.

Produces (under --out-dir):
1. <sector>.DATA                  - Compact ECLIPSE FIELD deck (100% compatible with
                                    pymrst Web Studio Stage 0-4 and init_eclipse_problem_ad)
2. <sector>_obs.csv               - Comma-separated observation CSV (step,day,well,qO,qW,bhp,status)
3. <sector>_streamline_topology.json - Pruned .UNALN streamline graph with physical edge_pv (m3),
                                       edge_T (SI), aquifer prior, and world well coordinates.

Strictly Python 3.7.0 compatible. Does not modify pymrst or workover-import-pilot.
"""

import argparse
import csv
import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from ecl_common import (
    UNIT_SYSTEM,
    ecl_date_from_days,
    parse_smspec,
    setup_conda_env,
)

setup_conda_env()

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from parse_allocation import parse_unaln  # noqa: E402
from query_well_cells import query_well_cells  # noqa: E402


RB_TO_M3 = 0.158987294928
STB_TO_M3 = 0.158987294928
FT_TO_M = 0.3048
PSI_TO_PA = 6894.757293168
DAY_TO_SEC = 86400.0
CP_TO_PAS = 1e-3

_MONTH_NAMES = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def _read_csv_utf8(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


def _format_ecl_date(d: dt.date) -> str:
    return "{} {} {}".format(d.day, _MONTH_NAMES[d.month - 1], d.year)


def _parse_shuaiba_corey_params(ixf_path: Optional[Path]) -> Dict[str, float]:
    """Read Corey water/oil exponents & endpoints from BC_IX_Corey_Drainage*.ixf if present."""
    params = {
        "swc": 0.15,
        "sorw": 0.22,
        "nw": 5.4,
        "no": 1.4,
        "krw_max": 1.0,
        "kro_max": 0.99,
    }
    if ixf_path is None or not ixf_path.is_file():
        return params
    text = ixf_path.read_text(encoding="utf-8", errors="replace")
    m_w = re.search(r'CoreyRelPerm\s+"KRW_V_SW_COREY"\s*\{([^}]+)\}', text)
    if m_w:
        me = re.search(r"Exponent\s*=\s*([0-9.eE+-]+)", m_w.group(1))
        mk = re.search(r"EndPointRelPerm\s*=\s*([0-9.eE+-]+)", m_w.group(1))
        if me:
            params["nw"] = float(me.group(1))
        if mk:
            params["krw_max"] = float(mk.group(1))
    m_o = re.search(r'CoreyRelPerm\s+"KROW_V_SO_COREY"\s*\{([^}]+)\}', text)
    if m_o:
        me = re.search(r"Exponent\s*=\s*([0-9.eE+-]+)", m_o.group(1))
        mk = re.search(r"EndPointRelPerm\s*=\s*([0-9.eE+-]+)", m_o.group(1))
        if me:
            params["no"] = float(me.group(1))
        if mk:
            params["kro_max"] = float(mk.group(1))
    return params


def _build_swof_rows(corey: Dict[str, float], n_pts: int = 17) -> List[Tuple[float, float, float, float]]:
    swc = float(corey["swc"])
    sorw = float(corey["sorw"])
    nw = float(corey["nw"])
    no = float(corey["no"])
    krw_m = float(corey["krw_max"])
    kro_m = float(corey["kro_max"])
    sw_max = 1.0 - sorw

    sws = np.linspace(swc, sw_max, n_pts)
    rows: List[Tuple[float, float, float, float]] = []
    for sw in sws:
        se = max(0.0, min(1.0, (float(sw) - swc) / max(sw_max - swc, 1e-9)))
        krw = krw_m * (se ** nw)
        kro = kro_m * ((1.0 - se) ** no)
        rows.append((float(sw), float(krw), float(kro), 0.0))
    if sw_max < 1.0 - 1e-6:
        rows.append((1.0, krw_m, 0.0, 0.0))
    return rows


def _select_sector_from_unaln(
    df_unaln: pd.DataFrame,
    seed_injectors: Optional[Sequence[str]],
    explicit_wells: Optional[Sequence[str]],
    max_injectors: int,
    max_producers: int,
    min_alloc_frac: float,
    cum_coverage: float,
) -> Tuple[List[str], List[str], pd.DataFrame]:
    """Select a well-closed waterflood sector and prune weak streamline edges."""
    df = df_unaln.copy()
    df = df[df["water_inj_stbd"] > 0.0].copy()
    if df.empty:
        raise ValueError("No positive water injection pairs found in UNALN slice")

    if explicit_wells:
        wset = set(explicit_wells)
        sub = df[df["injector"].isin(wset) & df["producer"].isin(wset)].copy()
        if sub.empty:
            raise ValueError("No streamline pairs connect the requested explicit wells: {}".format(list(wset)))
    else:
        if seed_injectors:
            seeds = [w for w in seed_injectors if w in set(df["injector"])]
            if not seeds:
                raise ValueError("Seed injectors {} not found in UNALN".format(list(seed_injectors)))
        else:
            # Auto-pick core waterflood injector with high injection + active water breakthrough
            inj_stats = df.groupby("injector", as_index=False).agg(
                {
                    "water_inj_stbd": "sum",
                    "oil_prod_stbd": "sum",
                    "water_prod_stbd": "sum",
                    "producer": "nunique",
                }
            )
            # Prefer active breakthrough injectors (water_prod > 500 STB/D) with compact strong neighborhood (<= 30 prods)
            cands = inj_stats[
                (inj_stats["water_inj_stbd"] >= 3000.0)
                & (inj_stats["water_prod_stbd"] >= 500.0)
                & (inj_stats["producer"] <= 40)
            ]
            if cands.empty:
                cands = inj_stats[inj_stats["water_inj_stbd"] >= 1000.0]
            if cands.empty:
                cands = inj_stats
            cands = cands.sort_values(["water_inj_stbd", "water_prod_stbd"], ascending=False)
            seeds = [str(cands.iloc[0]["injector"])]

        # Step 1: Take strong producers fed by seed injector(s)
        seed_df = df[df["injector"].isin(seeds)].sort_values("inj_alloc_frac", ascending=False)
        strong_prods = seed_df[seed_df["inj_alloc_frac"] >= min_alloc_frac]["producer"].tolist()
        if len(strong_prods) < 4:
            strong_prods = seed_df["producer"].head(min(max_producers, 8)).tolist()
        selected_prods = list(dict.fromkeys(strong_prods))[:max_producers]

        # Step 2: Pull top co-injectors that strongly feed selected_prods (maximizing internal closure!)
        co_df = df[df["producer"].isin(selected_prods)]
        co_rank = (
            co_df.groupby("injector", as_index=False)["water_inj_stbd"]
            .sum()
            .sort_values("water_inj_stbd", ascending=False)
        )
        selected_injs: List[str] = list(seeds)
        for inj_w in co_rank["injector"].tolist():
            if inj_w not in selected_injs and len(selected_injs) < max_injectors:
                selected_injs.append(str(inj_w))

        # Step 3: If we still have producer slots, add top strong producers of the selected injectors
        if len(selected_prods) < max_producers:
            extra_df = df[df["injector"].isin(selected_injs) & (~df["producer"].isin(selected_prods))]
            extra_rank = (
                extra_df.groupby("producer", as_index=False)["water_inj_stbd"]
                .sum()
                .sort_values("water_inj_stbd", ascending=False)
            )
            for pr_w in extra_rank["producer"].tolist():
                if len(selected_prods) >= max_producers:
                    break
                selected_prods.append(str(pr_w))

        sub = df[df["injector"].isin(selected_injs) & df["producer"].isin(selected_prods)].copy()

    # Recompute within-sector allocation shares & prune weak edges per injector
    # Keep edge if: global inj_alloc_frac >= min_alloc_frac OR needed to reach cum_coverage within sector
    kept_parts: List[pd.DataFrame] = []
    for inj_w, grp in sub.groupby("injector"):
        g_sorted = grp.sort_values("water_inj_stbd", ascending=False).copy()
        tot_sec = float(g_sorted["water_inj_stbd"].sum())
        if tot_sec <= 0.0:
            continue
        g_sorted["sector_inj_frac"] = g_sorted["water_inj_stbd"] / tot_sec
        g_sorted["sector_cum_frac"] = g_sorted["sector_inj_frac"].cumsum()
        keep_mask = (g_sorted["inj_alloc_frac"] >= min_alloc_frac) | (
            g_sorted["sector_cum_frac"].shift(1).fillna(0.0) < cum_coverage
        )
        # Always keep at least top 1 edge per injector
        if not bool(keep_mask.any()):
            keep_mask.iloc[0] = True
        kept_parts.append(g_sorted[keep_mask])

    if not kept_parts:
        raise ValueError("All edges were pruned; relax --min-alloc-frac")

    edges_df = pd.concat(kept_parts, ignore_index=True)

    # Ensure every producer in edges_df has >=1 incoming edge and every injector has >=1 outgoing edge
    injs_final = sorted(edges_df["injector"].unique().tolist())
    prods_final = sorted(edges_df["producer"].unique().tolist())

    # Renormalize sector_inj_frac after pruning
    sec_tot = edges_df.groupby("injector")["water_inj_stbd"].transform("sum")
    edges_df["pruned_sector_inj_frac"] = edges_df["water_inj_stbd"] / np.maximum(sec_tot, 1e-12)
    return injs_final, prods_final, edges_df


def _load_h5_well_series(
    h5_path: Path,
    smspec_path: Path,
    wells: Sequence[str],
    start_date: dt.date,
    end_date: dt.date,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract time grid and well rates/BHP/WCT from .h5 + .SMSPEC."""
    smspec = parse_smspec(smspec_path)
    idx_map = smspec["index_map"]

    with h5py.File(str(h5_path), "r") as h5f:
        raw_time = np.asarray(h5f["/general/time"][:], dtype=np.float64)
        sd_raw = tuple(int(x) for x in np.asarray(h5f["/general/start_date"][:], dtype=np.int32).tolist())
        dates_all = [dt.datetime.strptime(ecl_date_from_days(sd_raw, float(t)), "%Y-%m-%d").date() for t in raw_time]

        # Select strictly increasing dates in (start_date, end_date]
        sel_idx: List[int] = []
        sel_dates: List[dt.date] = []
        prev_d = start_date
        for i, d_obj in enumerate(dates_all):
            if d_obj <= start_date or d_obj > end_date:
                continue
            if d_obj <= prev_d:
                continue
            sel_idx.append(i)
            sel_dates.append(d_obj)
            prev_d = d_obj
            if max_steps is not None and len(sel_idx) >= max_steps + 2:
                break

        if not sel_idx:
            raise ValueError(
                "No timesteps found in ({}, {}] inside {}".format(start_date, end_date, h5_path)
            )

        sel_idx_arr = np.asarray(sel_idx, dtype=np.int64)
        t_sel = raw_time[sel_idx_arr]

        def _read_vec(kw: str, well: str) -> Optional[np.ndarray]:
            # Check exact (kw, well, 0) or any num for that (kw, well)
            sidx = idx_map.get((kw, well, 0))
            if sidx is None:
                for (k_i, wg_i, _num_i), vi in idx_map.items():
                    if k_i == kw and wg_i == well:
                        sidx = vi
                        break
            if sidx is None:
                return None
            ds_path = "/summary_vectors/{}/{}/values".format(kw, int(sidx))
            if ds_path not in h5f:
                return None
            return np.asarray(h5f[ds_path][:], dtype=np.float64)[sel_idx_arr]

        well_data: Dict[str, Dict[str, np.ndarray]] = {}
        n_t = len(sel_idx)
        for w in wells:
            w_dict: Dict[str, np.ndarray] = {}
            for kw in ("WOPR", "WWPR", "WWIR", "WLPR", "WBHP", "WBPC_1", "WBPC", "WWCT", "WSTAT"):
                arr = _read_vec(kw, w)
                if arr is not None:
                    w_dict[kw] = arr
            # Ensure required defaults exist
            for kw in ("WOPR", "WWPR", "WWIR", "WLPR", "WBHP", "WWCT"):
                if kw not in w_dict:
                    w_dict[kw] = np.zeros(n_t, dtype=np.float64)
            well_data[w] = w_dict

    # Drop leading zero-flow restart initialization step(s) so Step 0 is an active flow step
    first_active = 0
    for s_i in range(len(sel_dates)):
        tot_flow = sum(
            float(well_data[w]["WWIR"][s_i] + well_data[w]["WOPR"][s_i] + well_data[w]["WWPR"][s_i])
            for w in wells
        )
        if tot_flow > 10.0:
            first_active = s_i
            break

    eff_start_date = sel_dates[first_active - 1] if first_active > 0 else start_date
    sel_dates = sel_dates[first_active:]
    t_sel = t_sel[first_active:]
    for w in wells:
        for kw in list(well_data[w].keys()):
            well_data[w][kw] = well_data[w][kw][first_active:]
    if max_steps is not None and len(sel_dates) > max_steps:
        sel_dates = sel_dates[:max_steps]
        t_sel = t_sel[:max_steps]
        for w in wells:
            for kw in list(well_data[w].keys()):
                well_data[w][kw] = well_data[w][kw][:max_steps]

    # Compute step dt_days relative to eff_start_date
    cum_days = np.array([(d - eff_start_date).days for d in sel_dates], dtype=np.float64)
    return {
        "start_date": eff_start_date,
        "dates": sel_dates,
        "time_days_model": t_sel,
        "cum_days": cum_days,
        "well_data": well_data,
    }


def _map_wells_to_coarse_grid(
    wells: Sequence[str],
    xy_world_ft: Dict[str, Tuple[float, float]],
    nx: int = 24,
    ny: int = 24,
) -> Tuple[Dict[str, Tuple[int, int]], float, float, float, float]:
    """Place wells onto distinct (I, J) cells (1-based) of an nx x ny bounding grid."""
    xs = np.array([xy_world_ft[w][0] for w in wells], dtype=np.float64)
    ys = np.array([xy_world_ft[w][1] for w in wells], dtype=np.float64)
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    span_x = max(xmax - xmin, 1000.0)
    span_y = max(ymax - ymin, 1000.0)
    pad_x = 0.12 * span_x
    pad_y = 0.12 * span_y
    x0, x1 = xmin - pad_x, xmax + pad_x
    y0, y1 = ymin - pad_y, ymax + pad_y
    dx_ft = (x1 - x0) / float(nx)
    dy_ft = (y1 - y0) / float(ny)

    occupied: Set[Tuple[int, int]] = set()
    ij_map: Dict[str, Tuple[int, int]] = {}
    for w in wells:
        wx, wy = xy_world_ft[w]
        i0 = int(np.clip(math.floor((wx - x0) / dx_ft) + 1, 2, nx - 1))
        j0 = int(np.clip(math.floor((wy - y0) / dy_ft) + 1, 2, ny - 1))
        if (i0, j0) not in occupied:
            occupied.add((i0, j0))
            ij_map[w] = (i0, j0)
            continue
        # Spiral search for nearest free cell
        placed = False
        for rad in range(1, max(nx, ny)):
            for di in range(-rad, rad + 1):
                for dj in range(-rad, rad + 1):
                    ci, cj = i0 + di, j0 + dj
                    if 1 <= ci <= nx and 1 <= cj <= ny and (ci, cj) not in occupied:
                        occupied.add((ci, cj))
                        ij_map[w] = (ci, cj)
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
        if not placed:
            raise RuntimeError("Grid {}x{} too small to place {} distinct wells".format(nx, ny, len(wells)))

    return ij_map, dx_ft, dy_ft, x0, y0


def export_pymrst_connectivity(
    case_dir: Union[str, Path],
    out_dir: Union[str, Path],
    sector_name: str = "shuaiba_sector1",
    stem: str = "DEMO_CASE_OPT1",
    unaln_csv_cache: Optional[Union[str, Path]] = None,
    topo_date: str = "2026-01-03",
    start_date_str: str = "2026-01-01",
    end_date_str: str = "2031-01-01",
    seed_injectors: Optional[Sequence[str]] = None,
    explicit_wells: Optional[Sequence[str]] = None,
    max_injectors: int = 6,
    max_producers: int = 10,
    min_alloc_frac: float = 0.02,
    cum_coverage: float = 0.95,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Export compact pymrst .DATA + obs.csv + streamline_topology.json for a demo_case sector."""
    cdir = Path(case_dir)
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)

    # 1. Obtain .UNALN slice for topo_date
    if unaln_csv_cache is not None and Path(unaln_csv_cache).is_file():
        df_unaln = _read_csv_utf8(Path(unaln_csv_cache))
    else:
        unaln_path = cdir / "{}.UNALN".format(stem)
        if not unaln_path.is_file():
            raise FileNotFoundError("UNALN file not found: {}".format(unaln_path))
        res_u = parse_unaln(
            unaln_path=unaln_path,
            out_dir=out_d,
            tag="{}_unaln_cache".format(sector_name),
            dates_filter=[topo_date],
            pattern_sets=["FS_INJECTOR_BASED"],
        )
        df_unaln = _read_csv_utf8(Path(res_u["pairs_csv"]))

    # 2. Select well-closed sector & prune weak streamline edges
    injs, prods, edges_df = _select_sector_from_unaln(
        df_unaln=df_unaln,
        seed_injectors=seed_injectors,
        explicit_wells=explicit_wells,
        max_injectors=max_injectors,
        max_producers=max_producers,
        min_alloc_frac=min_alloc_frac,
        cum_coverage=cum_coverage,
    )

    # Ensure injectors & producers are disjoint (a well cannot be both in GPSNet)
    overlap = set(injs) & set(prods)
    if overlap:
        prods = [p for p in prods if p not in overlap]
        edges_df = edges_df[edges_df["producer"].isin(prods)].copy()
        injs = sorted(edges_df["injector"].unique().tolist())

    all_wells = list(injs) + list(prods)

    # 3. Extract time series from .h5 + .SMSPEC
    start_d = dt.datetime.strptime(start_date_str[:10], "%Y-%m-%d").date()
    end_d = dt.datetime.strptime(end_date_str[:10], "%Y-%m-%d").date()
    h5_info = _load_h5_well_series(
        h5_path=cdir / "{}.h5".format(stem),
        smspec_path=cdir / "{}.SMSPEC".format(stem),
        wells=all_wells,
        start_date=start_d,
        end_date=end_d,
        max_steps=max_steps,
    )

    # Filter out any well that has zero injection (for injectors) or zero liquid (for producers) across the window
    active_injs = [w for w in injs if float(np.max(h5_info["well_data"][w]["WWIR"])) > 1.0]
    active_prods = [
        w
        for w in prods
        if float(np.max(h5_info["well_data"][w]["WOPR"] + h5_info["well_data"][w]["WWPR"])) > 1.0
    ]
    edges_df = edges_df[edges_df["injector"].isin(active_injs) & edges_df["producer"].isin(active_prods)].copy()
    injs = sorted(edges_df["injector"].unique().tolist())
    prods = sorted(edges_df["producer"].unique().tolist())
    all_wells = list(injs) + list(prods)
    if not injs or not prods or edges_df.empty:
        raise ValueError("Selected sector has no active injector-producer pairs in the requested time window")

    # Renormalize pruned sector share
    sec_tot = edges_df.groupby("injector")["water_inj_stbd"].transform("sum")
    edges_df["pruned_sector_inj_frac"] = edges_df["water_inj_stbd"] / np.maximum(sec_tot, 1e-12)

    # 4. Extract well world coordinates, rock properties, and initial P/Sw via query_well_cells
    ixf_cands = [
        p
        for p in (
            cdir / "DEMO_CASE_HM_IX.ixf",
            cdir / "DEMO_CASE_PRED_IX.ixf",
        )
        if p.is_file()
    ]
    gsg_path = cdir / "DEMO_CASE_HM.gsg"
    init_path = cdir / "{}.INIT".format(stem)
    q_csv = out_d / "{}_well_cells_raw.csv".format(sector_name)
    reuse_cache = False
    if q_csv.is_file():
        df_tmp = _read_csv_utf8(q_csv)
        if set(all_wells).issubset(set(df_tmp["well"].astype(str).unique())):
            reuse_cache = True
    if not reuse_cache:
        query_well_cells(
            wells=all_wells,
            case_dir=cdir,
            stem=stem,
            ixf_paths=ixf_cands,
            gsg_path=gsg_path if gsg_path.is_file() else None,
            init_path=init_path if init_path.is_file() else None,
            steps=["0758"] if (cdir / "{}.X0758".format(stem)).is_file() else None,
            out_csv=q_csv,
        )
    df_qc = _read_csv_utf8(q_csv)
    df_qc_act = df_qc[df_qc["is_active"] == 1]

    xy_world_ft: Dict[str, Tuple[float, float]] = {}
    depth_by_well: Dict[str, float] = {}
    poro_vals: List[float] = []
    perm_vals: List[float] = []
    p0_vals: List[float] = []
    sw0_vals: List[float] = []

    for w in all_wells:
        sub_w = df_qc_act[df_qc_act["well"] == w]
        if sub_w.empty:
            sub_w = df_qc[df_qc["well"] == w]
        if not sub_w.empty and sub_w["x_world_ft"].notna().any():
            xy_world_ft[w] = (float(sub_w["x_world_ft"].mean()), float(sub_w["y_world_ft"].mean()))
            depth_by_well[w] = float(sub_w["depth_ft"].mean()) if sub_w["depth_ft"].notna().any() else 8000.0
            if sub_w["poro"].notna().any():
                poro_vals.append(float(sub_w["poro"].mean()))
            if sub_w["permx_md"].notna().any():
                perm_vals.append(float(sub_w["permx_md"].mean()))
            if sub_w["pressure_psi"].notna().any():
                p0_vals.append(float(sub_w["pressure_psi"].mean()))
            if sub_w["swat_frac"].notna().any():
                sw0_vals.append(float(sub_w["swat_frac"].mean()))
        else:
            xy_world_ft[w] = (0.0, 0.0)
            depth_by_well[w] = 8000.0

    # Fill any missing coords with sector mean
    valid_xs = [xy[0] for xy in xy_world_ft.values() if xy != (0.0, 0.0)]
    valid_ys = [xy[1] for xy in xy_world_ft.values() if xy != (0.0, 0.0)]
    mx = float(np.mean(valid_xs)) if valid_xs else 0.0
    my = float(np.mean(valid_ys)) if valid_ys else 0.0
    for w in all_wells:
        if xy_world_ft[w] == (0.0, 0.0):
            xy_world_ft[w] = (mx, my)

    poro_mean = float(np.clip(np.mean(poro_vals) if poro_vals else 0.22, 0.05, 0.40))
    # Use high-permeability productive mean (75th percentile of well cells) so coarse-grid WI matches high-rate wells
    perm_mean_md = float(np.clip(np.percentile(perm_vals, 85) if perm_vals else 500.0, 100.0, 5000.0))
    depth_mean_ft = float(np.mean(list(depth_by_well.values()))) if depth_by_well else 8000.0
    p0_psi = float(np.mean(p0_vals)) if p0_vals else float(edges_df["pressure_psia"].mean())
    corey = _parse_shuaiba_corey_params(cdir / "DEMO_COREY_DRAINAGE.ixf")
    sw0_raw = float(np.mean(sw0_vals)) if sw0_vals else 0.25
    sw0_frac = float(np.clip(sw0_raw, corey["swc"] + 0.03, 1.0 - corey["sorw"] - 0.08))

    # 5. Build coarse 24x24x1 ECLIPSE FIELD grid sized to sector X/Y & total streamline pore volume
    nx, ny, nz = 24, 24, 1
    ij_map, dx_ft, dy_ft, x0_ft, y0_ft = _map_wells_to_coarse_grid(all_wells, xy_world_ft, nx=nx, ny=ny)

    tot_pv_rb = float(edges_df["pore_volume_rb"].sum())
    tot_pv_cuft = max(tot_pv_rb * 5.614583333333333, 1.0e7)
    area_sqft = (nx * dx_ft) * (ny * dy_ft)
    dz_ft = float(np.clip(tot_pv_cuft / max(area_sqft * poro_mean, 1.0), 80.0, 600.0))

    # 6. Write <sector>_obs.csv (pymrst exact schema: step,day,well,qO,qW,bhp,status)
    eff_start_d = h5_info["start_date"]
    dates = h5_info["dates"]
    cum_days = h5_info["cum_days"]
    wdata = h5_info["well_data"]
    n_steps = len(dates)

    obs_csv_path = out_d / "{}_obs.csv".format(sector_name)
    with obs_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "day", "well", "qO", "qW", "bhp", "status"])
        for s_idx in range(n_steps):
            day_v = float(cum_days[s_idx])
            for w in injs:
                wd = wdata[w]
                qw = max(0.0, float(wd["WWIR"][s_idx]))
                bhp = float(wd["WBHP"][s_idx])
                is_open = 1 if qw > 1e-2 else 0
                writer.writerow([s_idx, "{:.4f}".format(day_v), w, "0.0", "{:.6f}".format(qw), "{:.4f}".format(bhp) if bhp > 0 else "", is_open])
            for w in prods:
                wd = wdata[w]
                qo = max(0.0, float(wd["WOPR"][s_idx]))
                qw = max(0.0, float(wd["WWPR"][s_idx]))
                bhp = float(wd["WBHP"][s_idx])
                is_open = 1 if (qo + qw) > 1e-2 else 0
                writer.writerow([s_idx, "{:.4f}".format(day_v), w, "{:.6f}".format(qo), "{:.6f}".format(qw), "{:.4f}".format(bhp) if bhp > 0 else "", is_open])

    # 7. Write <sector>.DATA (compact ECLIPSE FIELD deck 100% compliant with pymrst)
    swof_rows = _build_swof_rows(corey)
    # Safe BHP bounds for schedule controls
    inj_bhps_pos = [
        float(v) for w in injs for v in wdata[w]["WBHP"] if v > 100.0
    ]
    prod_bhps_pos = [
        float(v) for w in prods for v in wdata[w]["WBHP"] if v > 100.0
    ]
    inj_bhp_limit = max(6500.0, (max(inj_bhps_pos) + 1000.0) if inj_bhps_pos else 6500.0)
    default_prod_bhp = float(np.median(prod_bhps_pos)) if prod_bhps_pos else max(1500.0, p0_psi - 800.0)

    data_lines: List[str] = [
        "-- Auto-generated pymrst GPSNet sector deck from demo_case",
        "-- Sector: {} | Injectors: {} | Producers: {} | Steps: {}".format(sector_name, len(injs), len(prods), n_steps),
        "RUNSPEC",
        "TITLE",
        "  '{} GPSNet Connectivity Sector' /".format(sector_name),
        "DIMENS",
        "  {} {} {} /".format(nx, ny, nz),
        "OIL",
        "WATER",
        "FIELD",
        "START",
        "  {} /".format(_format_ecl_date(eff_start_d)),
        "WELLDIMS",
        "  {} 5 2 {} /".format(len(all_wells) + 4, len(all_wells) + 4),
        "",
        "GRID",
        "DX",
        "  {}*{:.4f} /".format(nx * ny * nz, dx_ft),
        "DY",
        "  {}*{:.4f} /".format(nx * ny * nz, dy_ft),
        "DZ",
        "  {}*{:.4f} /".format(nx * ny * nz, dz_ft),
        "TOPS",
        "  {}*{:.4f} /".format(nx * ny, depth_mean_ft - 0.5 * dz_ft),
        "PORO",
        "  {}*{:.5f} /".format(nx * ny * nz, poro_mean),
        "PERMX",
        "  {}*{:.4f} /".format(nx * ny * nz, perm_mean_md),
        "PERMY",
        "  {}*{:.4f} /".format(nx * ny * nz, perm_mean_md),
        "PERMZ",
        "  {}*{:.4f} /".format(nx * ny * nz, 0.1 * perm_mean_md),
        "",
        "PROPS",
        "DENSITY",
        "  52.0 64.0 0.05 /",
        "ROCK",
        "  {:.2f} 4.0E-6 /".format(p0_psi),
        "PVTW",
        "  {:.2f} 1.02 3.0E-6 0.45 0.0 /".format(p0_psi),
        "PVCDO",
        "  {:.2f} 1.28 1.2E-5 0.95 0.0 /".format(p0_psi),
        "SWOF",
    ]
    for sw, krw, kro, pc in swof_rows:
        data_lines.append("  {:.5f} {:.6f} {:.6f} {:.4f}".format(sw, krw, kro, pc))
    data_lines.extend([
        "/",
        "",
        "SOLUTION",
        "PRESSURE",
        "  {}*{:.2f} /".format(nx * ny * nz, p0_psi),
        "SWAT",
        "  {}*{:.5f} /".format(nx * ny * nz, sw0_frac),
        "",
        "SCHEDULE",
        "WELSPECS",
    ])
    for w in injs:
        wi, wj = ij_map[w]
        data_lines.append("  '{}' 'INJ' {} {} 1* 'WATER' /".format(w, wi, wj))
    for w in prods:
        wi, wj = ij_map[w]
        data_lines.append("  '{}' 'PROD' {} {} 1* 'OIL' /".format(w, wi, wj))
    data_lines.extend(["/", "", "COMPDAT"])
    for w in all_wells:
        wi, wj = ij_map[w]
        data_lines.append("  '{}' {} {} 1 1 'OPEN' 2* 0.708 /".format(w, wi, wj))
    data_lines.append("/")

    # Step-by-step schedule controls (ensure ALL wells active in control[0] per pymrst Studio spec!)
    for s_idx, d_obj in enumerate(dates):
        data_lines.append("")
        data_lines.append("WCONINJE")
        for w in injs:
            qw = max(0.0, float(wdata[w]["WWIR"][s_idx]))
            # Step 0 must keep all injectors OPEN (tiny floor if shut at step 0)
            if s_idx == 0 and qw < 1.0:
                qw = max(10.0, float(np.mean(wdata[w]["WWIR"])))
            status = "OPEN" if (s_idx == 0 or qw > 1e-2) else "SHUT"
            data_lines.append(
                "  '{}' 'WATER' '{}' 'RATE' {:.3f} 1* {:.2f} /".format(w, status, qw, inj_bhp_limit)
            )
        data_lines.append("/")

        data_lines.append("WCONPROD")
        for w in prods:
            wd = wdata[w]
            ql = max(0.0, float(wd["WOPR"][s_idx] + wd["WWPR"][s_idx]))
            bhp = float(wd["WBHP"][s_idx])
            if bhp < 200.0 or bhp >= p0_psi + 1500.0:
                bhp = default_prod_bhp
            # Use BHP control for producers (standard GPSNet formulation: injectors rate-controlled, producers BHP-controlled)
            status = "OPEN" if (s_idx == 0 or ql > 1e-2) else "SHUT"
            data_lines.append(
                "  '{}' '{}' 'BHP' 5* {:.2f} /".format(w, status, bhp)
            )
        data_lines.append("/")
        data_lines.append("DATES")
        data_lines.append("  {} /".format(_format_ecl_date(d_obj)))
        data_lines.append("/")

    data_lines.append("END")
    data_path = out_d / "{}.DATA".format(sector_name)
    data_path.write_text("\n".join(data_lines) + "\n", encoding="utf-8")

    # 8. Build streamline_topology.json with physical edge_pv (m3) & edge_T (SI)
    well_to_idx = {w: i for i, w in enumerate(all_wells)}
    well_coords_m: List[List[float]] = []
    for w in all_wells:
        wx, wy = xy_world_ft[w]
        well_coords_m.append([(wx - x0_ft) * FT_TO_M, (wy - y0_ft) * FT_TO_M, depth_by_well[w] * FT_TO_M])

    # Compute per-well physical WI prior (SI: m3 / (Pa * s) * Pa*s = m3) from observed Q / dP
    well_wi_prior_si: Dict[str, float] = {}
    mu_eff_pas = 0.75 * CP_TO_PAS
    for w in all_wells:
        wd = wdata[w]
        is_inj = w in set(injs)
        if is_inj:
            q_arr = wd["WWIR"]
            q_pos = q_arr[q_arr > 1.0]
            q_med = float(np.median(q_pos)) if q_pos.size else 2000.0
            bhp_pos = wd["WBHP"][wd["WBHP"] > 100.0]
            bhp_med = float(np.median(bhp_pos)) if bhp_pos.size else (p0_psi + 400.0)
            dp_psi = max(abs(bhp_med - p0_psi), 150.0)
        else:
            q_arr = wd["WOPR"] + wd["WWPR"]
            q_pos = q_arr[q_arr > 1.0]
            q_med = float(np.median(q_pos)) if q_pos.size else 1000.0
            bhp_pos = wd["WBHP"][wd["WBHP"] > 100.0]
            bhp_med = float(np.median(bhp_pos)) if bhp_pos.size else default_prod_bhp
            dp_psi = max(p0_psi - bhp_med, 120.0)
        q_si = q_med * STB_TO_M3 / DAY_TO_SEC
        dp_pa = dp_psi * PSI_TO_PA
        # Effective single-phase WI = (Q_si * mu_eff * B) / (kr_eff * dP_pa), kr_eff ~ 0.35
        wi_si = float(np.clip(q_si * mu_eff_pas * 1.15 / (0.35 * dp_pa), 1.0e-13, 1.0e-8))
        well_wi_prior_si[w] = wi_si

    edges_json: List[Dict[str, Any]] = []
    # Estimate physical transmissibility T_e = (n_int+1) * mu_eff * Q_si / (kr_eff * dP_si)
    for _, erow in edges_df.iterrows():
        inj_w = str(erow["injector"])
        prod_w = str(erow["producer"])
        u = well_to_idx[inj_w]
        v = well_to_idx[prod_w]
        pv_rb = max(float(erow["pore_volume_rb"]), 1.0e4)
        pv_m3 = pv_rb * RB_TO_M3
        q_winj_stbd = max(float(erow["water_inj_stbd"]), 0.1)
        q_si = q_winj_stbd * STB_TO_M3 / DAY_TO_SEC

        inj_bhp_0 = float(np.median([x for x in wdata[inj_w]["WBHP"] if x > 100.0] or [p0_psi + 500.0]))
        prod_bhp_0 = float(np.median([x for x in wdata[prod_w]["WBHP"] if x > 100.0] or [default_prod_bhp]))
        dp_psi = max(inj_bhp_0 - prod_bhp_0, 200.0)
        dp_pa = dp_psi * PSI_TO_PA
        # Chain of 6 faces with effective mobility kr_eff ~ 0.25 -> T_face = 6 * mu_eff * Q / (kr_eff * dP)
        t_eff_si = 6.0 * mu_eff_pas * q_si / (0.25 * dp_pa)
        t_eff_si = float(np.clip(t_eff_si, 1.0e-14, 1.0e-8))

        edges_json.append(
            {
                "u": u,
                "v": v,
                "injector": inj_w,
                "producer": prod_w,
                "label": "{}->{}".format(inj_w, prod_w),
                "unaln_water_inj_stbd": float(erow["water_inj_stbd"]),
                "unaln_oil_prod_stbd": float(erow["oil_prod_stbd"]),
                "unaln_water_prod_stbd": float(erow["water_prod_stbd"]),
                "unaln_pore_volume_rb": float(erow["pore_volume_rb"]),
                "unaln_pressure_psia": float(erow["pressure_psia"]),
                "unaln_efficiency_frac": float(erow["efficiency_frac"]),
                "unaln_global_inj_alloc_frac": float(erow["inj_alloc_frac"]),
                "unaln_sector_inj_alloc_frac": float(erow["pruned_sector_inj_frac"]),
                "pv_init_m3": pv_m3,
                "T_init_si": t_eff_si,
            }
        )

    # Virtual aquifer / outside-sector support prior
    tot_pv_m3 = sum(e["pv_init_m3"] for e in edges_json)
    med_T_si = float(np.median([e["T_init_si"] for e in edges_json]))
    # Estimate net liquid withdrawal minus sector injection -> guides aquifer transmissibility
    avg_sec_inj = float(sum(np.mean(wdata[w]["WWIR"]) for w in injs))
    avg_sec_liq = float(sum(np.mean(wdata[w]["WOPR"] + wdata[w]["WWPR"]) for w in prods))
    aquifer_prior = {
        "enabled": True,
        "pv_aq_m3": max(5.0 * tot_pv_m3, 1.0e8),
        "T_aq_si": max(0.5 * med_T_si, 1.0e-13),
        "p0_aq_psi": p0_psi,
        "sW0_aq": 1.0,
        "avg_sector_inj_stbd": avg_sec_inj,
        "avg_sector_liq_stbd": avg_sec_liq,
        "voidage_gap_stbd": avg_sec_liq - avg_sec_inj,
    }

    # Internal closure stats per injector
    closure_per_inj = {}
    for w in injs:
        closure_per_inj[w] = float(edges_df[edges_df["injector"] == w]["inj_alloc_frac"].sum())

    topo_payload = {
        "sector_name": sector_name,
        "source_case_dir": str(cdir),
        "source_stem": stem,
        "topo_date": topo_date,
        "start_date": eff_start_d.isoformat(),
        "end_date": dates[-1].isoformat(),
        "n_steps": n_steps,
        "unit_system": UNIT_SYSTEM,
        "data_file": data_path.name,
        "obs_csv_file": obs_csv_path.name,
        "injectors": injs,
        "producers": prods,
        "wells_ordered": all_wells,
        "well_wi_prior_si": well_wi_prior_si,
        "well_coords_m": well_coords_m,
        "well_coords_world_ft": {w: [xy_world_ft[w][0], xy_world_ft[w][1], depth_by_well[w]] for w in all_wells},
        "coarse_grid": {"nx": nx, "ny": ny, "nz": nz, "dx_ft": dx_ft, "dy_ft": dy_ft, "dz_ft": dz_ft},
        "rock_fluid_prior": {
            "poro_mean": poro_mean,
            "perm_mean_md": perm_mean_md,
            "depth_mean_ft": depth_mean_ft,
            "p0_psi": p0_psi,
            "sw0_frac": sw0_frac,
            "corey": corey,
        },
        "edges_count": len(edges_json),
        "edges": edges_json,
        "aquifer_prior": aquifer_prior,
        "injector_global_alloc_captured": closure_per_inj,
    }
    topo_path = out_d / "{}_streamline_topology.json".format(sector_name)
    topo_path.write_text(json.dumps(topo_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "sector_name": sector_name,
        "out_dir": str(out_d),
        "data_path": str(data_path),
        "obs_csv_path": str(obs_csv_path),
        "topology_json_path": str(topo_path),
        "n_injectors": len(injs),
        "n_producers": len(prods),
        "n_edges": len(edges_json),
        "n_steps": n_steps,
        "mean_inj_alloc_captured": float(np.mean(list(closure_per_inj.values()))),
        "avg_sector_inj_stbd": avg_sec_inj,
        "avg_sector_liq_stbd": avg_sec_liq,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a demo_case sector into a pymrst-compatible GPSNet asset pack."
    )
    parser.add_argument("--case-dir", default=r"./data/demo_case", help="INTERSECT case directory")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "outputs" / "gpsnet_sector"),
        help="Output asset pack directory",
    )
    parser.add_argument("--sector-name", default="shuaiba_w12171ti_sector", help="Sector identifier")
    parser.add_argument(
        "--stem",
        default="DEMO_CASE_OPT1",
        help="Simulation stem with .UNALN and .h5",
    )
    parser.add_argument(
        "--unaln-csv-cache",
        default=str(Path(__file__).resolve().parent / "outputs" / "allocation" / "Water_csv_opt1_20260103_unaln_pairs.csv"),
        help="Optional pre-parsed UNALN CSV cache for fast sector selection",
    )
    parser.add_argument("--topo-date", default="2026-01-03", help="UNALN date for streamline graph")
    parser.add_argument("--start-date", default="2026-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end-date", default="2031-01-01", help="End date YYYY-MM-DD")
    parser.add_argument("--seed-injectors", default=None, help="Optional comma-separated seed injector names")
    parser.add_argument("--wells", default=None, help="Optional comma-separated explicit well list")
    parser.add_argument("--max-injectors", type=int, default=6, help="Max injectors in auto sector")
    parser.add_argument("--max-producers", type=int, default=10, help="Max producers in auto sector")
    parser.add_argument("--min-alloc-frac", type=float, default=0.02, help="Min UNALN inj_alloc_frac edge threshold")
    parser.add_argument("--cum-coverage", type=float, default=0.95, help="Cumulative injector allocation coverage")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max timesteps cap")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    res = export_pymrst_connectivity(
        case_dir=args.case_dir,
        out_dir=args.out_dir,
        sector_name=args.sector_name,
        stem=args.stem,
        unaln_csv_cache=args.unaln_csv_cache,
        topo_date=args.topo_date,
        start_date_str=args.start_date,
        end_date_str=args.end_date,
        seed_injectors=[w.strip() for w in args.seed_injectors.split(",") if w.strip()] if args.seed_injectors else None,
        explicit_wells=[w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else None,
        max_injectors=args.max_injectors,
        max_producers=args.max_producers,
        min_alloc_frac=args.min_alloc_frac,
        cum_coverage=args.cum_coverage,
        max_steps=args.max_steps,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
