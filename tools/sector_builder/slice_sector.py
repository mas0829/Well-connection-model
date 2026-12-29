#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3D Corner-Point Sector Slicer from INTERSECT (.gsg + .INIT + .X#### + .ixf + .h5) to OPM Flow .DATA.

Strictly Python 3.7.0 compatible. Reuses tools/intersect_parser read-only without modifying it.
Key engineering design:
1. Skips 60-year historical period by slicing 3D PRESSURE, SWAT, SGAS, RS directly from
   INTERSECT restart step X0758 (2026-01-01) and harmonizing RS against PVTO bubble-point curve.
2. Preserves exact inclined-pillar & split-pillar corner-point geometry into binary
   `include/GRID_SECTOR.EGRID` (read via OPM Flow `GDFILE`), plus optional `(ci, cj, ck)`
   coarsening for fast laptop prototyping vs full `1,1,1` fine-scale reconciliation.
3. Automatically discovers ALL active wells perforated inside the 3D sector box (tagging
   core target wells as CORE_INJ/CORE_PRD and neighboring in-box wells as BG_INJ/BG_PRD)
   and preserves exact INTERSECT connection transmissibility factors (CF).
4. Adds paired two-way deadband outer-boundary pressure pseudo-wells (B_INJ / B_PRD) driven
   by time-varying P_bnd(t) extracted directly from INTERSECT .X#### restart snapshots.
5. Reserves `include/MEASURE_PATCH.INC` with `-- BEGIN_SIM_MCP_PATCH:measure_ops` markers
   for whitelist 3D measure templates (reperf, water_shutoff, sidetrack, injection_adjust).
"""

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

SECTOR_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SECTOR_DIR.parent
INTERSECT_PARSER_DIR = TOOLS_DIR / "intersect_parser"
for p_str in (str(INTERSECT_PARSER_DIR), str(SECTOR_DIR)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

import ecl_common  # noqa: E402  (bootstraps Conda DLLs)
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import convert_gsg_to_egrid as cge  # noqa: E402
from ecl_writer import EclipseStreamRecordWriter, write_eclipse_record  # noqa: E402
import extract_grid_index as egi  # noqa: E402
import extract_well_perfs as ewp  # noqa: E402
from gsg_parser import GsgFile  # noqa: E402

from cards_and_props import (  # noqa: E402
    parse_blackoil_pvt_from_ixf,
    parse_corey_drainage_ixf,
    pvto_rs_at_pressure,
    render_props_pvt_relperm_inc,
)
from afi_resolver import (  # noqa: E402
    ensure_grid_index_for_init,
    load_or_build_well_catalog,
    resolve_afi_assets,
    resolve_roi_and_wells,
)


DEFAULT_CASE_DIR = Path(r"./data/demo_case")
DEFAULT_GRID_INDEX = INTERSECT_PARSER_DIR / "outputs" / "grid_index.npz"
DEFAULT_SECTOR_DEMO_METRICS = INTERSECT_PARSER_DIR / "outputs" / "sector_connectivity" / "sector_connectivity_metrics.json"
DEFAULT_BASE_STEM = "DEMO_CASE_BASE"
DEFAULT_OPT1_STEM = "DEMO_CASE_OPT1"

_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def _fmt_ecl_date(d: dt.date) -> str:
    return "{} {} {}".format(d.day, _MONTHS[d.month - 1], d.year)


def _write_ecl_array_inc(
    path: Path,
    arrays: Sequence[Tuple[str, np.ndarray, str]],
    header_comment: str = "",
) -> None:
    """Write Fortran-order (I fastest, then J, then K) ECLIPSE ASCII array include with RLE."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        if header_comment:
            for ln in header_comment.splitlines():
                f.write("-- {}\n".format(ln))
            f.write("\n")
        for kw, arr3d, fmt in arrays:
            f.write("{}\n".format(kw))
            flat = np.asarray(arr3d).ravel(order="F")
            # Compact RLE encoding (e.g. 12*0.0) for fast OPM Flow parsing & tiny disk size
            tokens: List[str] = []
            n = len(flat)
            i = 0
            while i < n:
                val = flat[i]
                j = i + 1
                if fmt == "int":
                    iv = int(val)
                    while j < n and int(flat[j]) == iv:
                        j += 1
                    sval = str(iv)
                else:
                    fv = float(val)
                    if not math.isfinite(fv):
                        fv = 0.0
                    sval = fmt.format(fv)
                    while j < n:
                        nxt = float(flat[j])
                        if not math.isfinite(nxt):
                            nxt = 0.0
                        if fmt.format(nxt) != sval:
                            break
                        j += 1
                run_len = j - i
                if run_len >= 3:
                    tokens.append("{}*{}".format(run_len, sval))
                else:
                    for _ in range(run_len):
                        tokens.append(sval)
                i = j

            # Flush 8 tokens per line
            for k in range(0, len(tokens), 8):
                f.write("  " + " ".join(tokens[k : k + 8]) + "\n")
            f.write("/\n\n")


def _coarsen_3d_array(
    arr: np.ndarray,
    act_fine: np.ndarray,
    ci: int,
    cj: int,
    ck: int,
    mode: str = "mean",
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Coarsen a 3D (ni, nj, nk) array by integer factors (ci, cj, ck) respecting active cells."""
    if (ci, cj, ck) == (1, 1, 1):
        return arr.copy()
    ni, nj, nk = arr.shape
    ni_c = int(math.ceil(ni / float(ci)))
    nj_c = int(math.ceil(nj / float(cj)))
    nk_c = int(math.ceil(nk / float(ck)))
    out = np.zeros((ni_c, nj_c, nk_c), dtype=arr.dtype if mode == "mode_int" else np.float64)

    for ic in range(ni_c):
        i0, i1 = ic * ci, min(ni, (ic + 1) * ci)
        for jc in range(nj_c):
            j0, j1 = jc * cj, min(nj, (jc + 1) * cj)
            for kc in range(nk_c):
                k0, k1 = kc * ck, min(nk, (kc + 1) * ck)
                sub_act = act_fine[i0:i1, j0:j1, k0:k1] > 0
                if not np.any(sub_act):
                    continue
                sub_v = arr[i0:i1, j0:j1, k0:k1][sub_act]
                if mode == "any_act":
                    out[ic, jc, kc] = 1
                elif mode == "mode_int":
                    vals, cnts = np.unique(sub_v.astype(np.int64), return_counts=True)
                    out[ic, jc, kc] = int(vals[int(np.argmax(cnts))])
                elif mode == "sum":
                    out[ic, jc, kc] = float(np.sum(sub_v))
                elif mode == "harmonic":
                    pos = sub_v[sub_v > 1e-12]
                    out[ic, jc, kc] = float(len(pos) / np.sum(1.0 / pos)) if len(pos) > 0 else 0.0
                elif mode == "weighted" and weights is not None:
                    sub_w = weights[i0:i1, j0:j1, k0:k1][sub_act]
                    wsum = float(np.sum(sub_w))
                    out[ic, jc, kc] = float(np.sum(sub_v * sub_w) / wsum) if wsum > 1e-12 else float(np.mean(sub_v))
                else:
                    out[ic, jc, kc] = float(np.mean(sub_v))
    return out


def _write_sliced_egrid(
    gsg_path: Path,
    i_min: int,
    i_max: int,
    j_min: int,
    j_max: int,
    k_min: int,
    k_max: int,
    actnum_3d: np.ndarray,
    out_egrid_path: Path,
    coarsen_ijk: Tuple[int, int, int] = (1, 1, 1),
) -> Dict[str, Any]:
    """Slice exact corner-point geometry from .gsg and write binary ECLIPSE .EGRID for OPM Flow."""
    ci, cj, ck = coarsen_ijk
    ni_f = i_max - i_min + 1
    nj_f = j_max - j_min + 1
    nk_f = k_max - k_min + 1

    ni_c = int(math.ceil(ni_f / float(ci)))
    nj_c = int(math.ceil(nj_f / float(cj)))
    nk_c = int(math.ceil(nk_f / float(ck)))
    assert actnum_3d.shape == (ni_c, nj_c, nk_c)

    # Fine pillar indices along coarse cell edges
    i_edges = [min(i_max, i_min - 1 + ic * ci) for ic in range(ni_c)] + [i_max]
    # Wait: node indices in 0-based full grid (0..nx):
    # Fine cells are 0-based [i_min-1 .. i_max-1]. Node 0 is i_min-1, node ni_f is i_max.
    i_node_idx = [min(i_max, (i_min - 1) + ic * ci) for ic in range(ni_c)] + [i_max]
    j_node_idx = [min(j_max, (j_min - 1) + jc * cj) for jc in range(nj_c)] + [j_max]

    with GsgFile(gsg_path) as gsg:
        grid = gsg.read_grid()
        nx, ny, nz = int(grid["nx"]), int(grid["ny"]), int(grid["nz"])
        axes = gsg.read_axes()
        oz = float(axes["origin_z"])
        areal = gsg.read_areal()
        egrid_to_gsg_pil = cge._build_egrid_pillar_order(areal, nx, ny)

        # Read ONLY the K range [k_min-1 .. k_max] needed for the sector!
        p_blk = gsg.read_pillars(k_slice=(k_min - 1, k_max))
        pil_coords = p_blk["pil_coords"]
        pil_z_block = p_blk["pil_z"]  # (npil, nk_f + 1)
        split_src = p_blk["split_pillars"]
        npil = pil_coords.shape[0]

        # Build split-pillar lookup table for this K block
        s_lookup = None
        s_bmap = None
        s_z = None
        if split_src:
            n_split = len(split_src)
            max_sub = max(z_sub.shape[0] for (_, z_sub) in split_src.values())
            nk_sub = next(iter(split_src.values()))[1].shape[1]
            s_lookup = np.full(npil, -1, dtype=np.int32)
            s_bmap = np.zeros((n_split, 4), dtype=np.int32)
            s_z = np.zeros((n_split, max_sub, nk_sub), dtype=np.float64)
            for s_idx, (pidx, (bmap, z_sub)) in enumerate(split_src.items()):
                s_lookup[pidx] = s_idx
                s_bmap[s_idx, :] = bmap
                s_z[s_idx, : z_sub.shape[0], :] = z_sub

        # Build COORD for ((nj_c+1)*(ni_c+1), 6) in world coordinates
        stride_full = nx + 1
        sub_pil_indices = []
        for jn in j_node_idx:
            for in_ in i_node_idx:
                sub_pil_indices.append(int(egrid_to_gsg_pil[in_ + stride_full * jn]))
        sub_pil_arr = np.array(sub_pil_indices, dtype=np.int64)
        ordered = pil_coords[sub_pil_arr].astype(np.float64, copy=True)
        xt_w, yt_w = gsg.to_world_xy(ordered[:, 0], ordered[:, 1])
        xb_w, yb_w = gsg.to_world_xy(ordered[:, 3], ordered[:, 4])
        coord_world = np.empty_like(ordered, dtype=np.float64)
        coord_world[:, 0] = xt_w
        coord_world[:, 1] = yt_w
        coord_world[:, 2] = ordered[:, 2] + oz
        coord_world[:, 3] = xb_w
        coord_world[:, 4] = yb_w
        coord_world[:, 5] = ordered[:, 5] + oz
        coord_f32 = coord_world.astype(np.float32)

        # Precompute fine cell corner pillar indices for the cropped (ni_f, nj_f) box
        col_i0 = np.tile(np.arange(i_min - 1, i_max, dtype=np.int64), nj_f)
        col_j0 = np.repeat(np.arange(j_min - 1, j_max, dtype=np.int64), ni_f)
        col_flat = col_i0 + nx * col_j0  # (ni_f * nj_f,)

        p01_c = areal[col_flat, 2].astype(np.int64)
        p00_c = areal[col_flat, 3].astype(np.int64)
        p10_c = areal[col_flat, 4].astype(np.int64)
        p11_c = areal[col_flat, 5].astype(np.int64)

        def _corner_z(pil_arr: np.ndarray, q_idx: int, k_rel: int) -> np.ndarray:
            arr = pil_z_block[pil_arr, k_rel].copy()
            if s_lookup is not None and s_bmap is not None and s_z is not None:
                sid = s_lookup[pil_arr]
                mask = sid >= 0
                if np.any(mask):
                    s_hit = sid[mask]
                    br = s_bmap[s_hit, q_idx]
                    arr[mask] = s_z[s_hit, br, k_rel]
            return (arr + oz).reshape((nj_f, ni_f))

        def _layer_corners(k_rel_top: int, k_rel_bot: int) -> Tuple[np.ndarray, np.ndarray]:
            zt00 = _corner_z(p00_c, 3, k_rel_top)
            zt10 = _corner_z(p10_c, 2, k_rel_top)
            zt01 = _corner_z(p01_c, 1, k_rel_top)
            zt11 = _corner_z(p11_c, 0, k_rel_top)

            zb00 = _corner_z(p00_c, 3, k_rel_bot + 1)
            zb10 = _corner_z(p10_c, 2, k_rel_bot + 1)
            zb01 = _corner_z(p01_c, 1, k_rel_bot + 1)
            zb11 = _corner_z(p11_c, 0, k_rel_bot + 1)

            c_zt = np.empty((2 * nj_c, 2 * ni_c), dtype=np.float32)
            c_zb = np.empty((2 * nj_c, 2 * ni_c), dtype=np.float32)
            for jc in range(nj_c):
                jf0 = jc * cj
                jf1 = min(nj_f - 1, (jc + 1) * cj - 1)
                for ic in range(ni_c):
                    if0 = ic * ci
                    if1 = min(ni_f - 1, (ic + 1) * ci - 1)
                    c_zt[2 * jc, 2 * ic] = zt00[jf0, if0]
                    c_zt[2 * jc, 2 * ic + 1] = zt10[jf0, if1]
                    c_zt[2 * jc + 1, 2 * ic] = zt01[jf1, if0]
                    c_zt[2 * jc + 1, 2 * ic + 1] = zt11[jf1, if1]
                    c_zb[2 * jc, 2 * ic] = max(c_zt[2 * jc, 2 * ic], zb00[jf0, if0])
                    c_zb[2 * jc, 2 * ic + 1] = max(c_zt[2 * jc, 2 * ic + 1], zb10[jf0, if1])
                    c_zb[2 * jc + 1, 2 * ic] = max(c_zt[2 * jc + 1, 2 * ic], zb01[jf1, if0])
                    c_zb[2 * jc + 1, 2 * ic + 1] = max(c_zt[2 * jc + 1, 2 * ic + 1], zb11[jf1, if1])
            return c_zt, c_zb

        out_egrid_path.parent.mkdir(parents=True, exist_ok=True)
        geom_ok = np.zeros((ni_c, nj_c, nk_c), dtype=bool)
        dz_3d = np.zeros((ni_c, nj_c, nk_c), dtype=np.float32)
        # Estimate horizontal cell spacing (dx_ft, dy_ft) from world COORD top pillars
        coord_2d = coord_world.reshape((nj_c + 1, ni_c + 1, 6))
        dx_arr = np.hypot(
            coord_2d[:, 1:, 0] - coord_2d[:, :-1, 0],
            coord_2d[:, 1:, 1] - coord_2d[:, :-1, 1],
        )
        dy_arr = np.hypot(
            coord_2d[1:, :, 0] - coord_2d[:-1, :, 0],
            coord_2d[1:, :, 1] - coord_2d[:-1, :, 1],
        )
        dx_med_ft = float(np.median(dx_arr)) if dx_arr.size else 320.0
        dy_med_ft = float(np.median(dy_arr)) if dy_arr.size else 320.0
        with out_egrid_path.open("wb") as f:
            write_eclipse_record(f, "FILEHEAD", "INTE", cge._build_filehead())
            write_eclipse_record(f, "GRIDUNIT", "CHAR", ["FEET", ""])
            write_eclipse_record(f, "GRIDHEAD", "INTE", cge._build_gridhead(ni_c, nj_c, nk_c))
            write_eclipse_record(f, "COORD", "REAL", coord_f32.ravel())

            total_zcorn = 8 * ni_c * nj_c * nk_c
            with EclipseStreamRecordWriter(f, "ZCORN", "REAL", total_zcorn) as zw:
                for kc in range(nk_c):
                    k_rel_top = kc * ck
                    k_rel_bot = min(nk_f - 1, (kc + 1) * ck - 1)
                    c_zt, c_zb = _layer_corners(k_rel_top, k_rel_bot)
                    dz_mat = c_zb - c_zt  # (2*nj_c, 2*ni_c)
                    mean_dz = 0.25 * (
                        dz_mat[0::2, 0::2] + dz_mat[0::2, 1::2] + dz_mat[1::2, 0::2] + dz_mat[1::2, 1::2]
                    )  # (nj_c, ni_c)
                    dz_3d[:, :, kc] = mean_dz.T.astype(np.float32)
                    geom_ok[:, :, kc] = (mean_dz.T > 0.05)
                    zw.write_array(c_zt.ravel())
                    zw.write_array(c_zb.ravel())

            act_final = np.where(geom_ok, actnum_3d, 0).astype(np.int32)
            write_eclipse_record(f, "ACTNUM", "INTE", act_final.ravel(order="F"))
            write_eclipse_record(f, "ENDGRID", "MESS", None)

    return {
        "egrid_path": str(out_egrid_path),
        "sector_dimens": [ni_c, nj_c, nk_c],
        "fine_dimens": [ni_f, nj_f, nk_f],
        "coarsen_ijk": [ci, cj, ck],
        "n_active": int(np.count_nonzero(act_final > 0)),
        "n_pinched_deactivated": int(np.count_nonzero((actnum_3d > 0) & (~geom_ok))),
        "dx_med_ft": round(dx_med_ft, 2),
        "dy_med_ft": round(dy_med_ft, 2),
        "act_final": act_final,
        "dz_3d": dz_3d,
    }


def _extract_xfile_boundary_pressures(
    case_dir: Path,
    stem: str,
    gi: Dict[str, Any],
    i_min: int,
    i_max: int,
    j_min: int,
    j_max: int,
    k_min: int,
    k_max: int,
    coarsen_ijk: Tuple[int, int, int],
    max_date_iso: str,
    n_wall_segments: int = 3,
) -> Dict[str, Any]:
    """Read PRESSURE from scenario .X#### snapshots to build outer-wall pseudo-well schedules."""
    xfiles = sorted(case_dir.glob("{}.X*".format(stem)))
    # Filter to valid 4-digit restart files
    valid_x: List[Tuple[int, Path]] = []
    for p in xfiles:
        suf = p.suffix.lstrip(".")
        if suf.startswith("X") and suf[1:].isdigit():
            valid_x.append((int(suf[1:]), p))
    valid_x.sort(key=lambda x: x[0])

    nx, ny, nz = int(gi["nx"]), int(gi["ny"]), int(gi["nz"])
    cellid = gi["cellid"]
    ci, cj, ck = coarsen_ijk
    ni_f = i_max - i_min + 1
    nj_f = j_max - j_min + 1
    nk_f = k_max - k_min + 1
    ni_c = int(math.ceil(ni_f / float(ci)))
    nj_c = int(math.ceil(nj_f / float(cj)))
    nk_c = int(math.ceil(nk_f / float(ck)))

    # Pre-index active cells in the 3D fine box
    i_a, j_a, k_a = egi.active_to_ijk(cellid, np.arange(gi["nact"], dtype=np.int64), nx, ny)
    box_mask = (i_a >= i_min) & (i_a <= i_max) & (j_a >= j_min) & (j_a <= j_max) & (k_a >= k_min) & (k_a <= k_max)
    box_aidx = np.where(box_mask)[0]
    il_f = (i_a[box_aidx] - i_min).astype(np.int32)
    jl_f = (j_a[box_aidx] - j_min).astype(np.int32)
    kl_f = (k_a[box_aidx] - k_min).astype(np.int32)

    il_c = il_f // ci
    jl_c = jl_f // cj
    kl_c = kl_f // ck

    # Assign outer-perimeter coarse cells into wall segments:
    # W (i_loc==0), E (i_loc==ni_c-1), S (j_loc==0), N (j_loc==nj_c-1)
    seg_cells: Dict[str, List[Tuple[int, int, int]]] = {}
    seg_box_positions: Dict[str, List[int]] = {}
    seen_coarse: Dict[str, Set[Tuple[int, int, int]]] = {}

    for pos_in_box in range(len(box_aidx)):
        ic, jc, kc = int(il_c[pos_in_box]), int(jl_c[pos_in_box]), int(kl_c[pos_in_box])
        wall_tag = None
        if ic == 0:
            s = min(n_wall_segments - 1, int(jc * n_wall_segments // max(1, nj_c)))
            wall_tag = "BW{}".format(s + 1)
        elif ic == ni_c - 1:
            s = min(n_wall_segments - 1, int(jc * n_wall_segments // max(1, nj_c)))
            wall_tag = "BE{}".format(s + 1)
        elif jc == 0:
            s = min(n_wall_segments - 1, int(ic * n_wall_segments // max(1, ni_c)))
            wall_tag = "BS{}".format(s + 1)
        elif jc == nj_c - 1:
            s = min(n_wall_segments - 1, int(ic * n_wall_segments // max(1, ni_c)))
            wall_tag = "BN{}".format(s + 1)
        if wall_tag is None:
            continue
        seg_box_positions.setdefault(wall_tag, []).append(pos_in_box)
        c_ijk = (ic + 1, jc + 1, kc + 1)
        s_set = seen_coarse.setdefault(wall_tag, set())
        if c_ijk not in s_set:
            s_set.add(c_ijk)
            seg_cells.setdefault(wall_tag, []).append(c_ijk)

    # Read PRESSURE from each .X#### snapshot up to max_date_iso
    porv_box = gi["porv"][box_aidx].astype(np.float64)
    timeline: List[Dict[str, Any]] = []
    for step_num, xp in valid_x:
        step_date = ""
        p_arr = None
        for kw, dtype, count, raw in ecl_common.iter_eclipse_records(xp, wanted={"INTEHEAD", "PRESSURE"}):
            arr = ecl_common.decode_eclipse_array(dtype, count, raw)
            if kw == "INTEHEAD":
                ih = np.asarray(arr, dtype=np.int32)
                if len(ih) >= 67 and ih[66] > 0:
                    step_date = "{:04d}-{:02d}-{:02d}".format(int(ih[66]), int(ih[65]), int(ih[64]))
            elif kw == "PRESSURE":
                p_arr = np.asarray(arr, dtype=np.float64)[box_aidx]
        if not step_date or p_arr is None:
            continue
        if step_date > max_date_iso and len(timeline) >= 2:
            break
        seg_p: Dict[str, float] = {}
        for wtag, pos_list in seg_box_positions.items():
            idx_np = np.array(pos_list, dtype=np.int64)
            pv_w = porv_box[idx_np]
            p_sub = p_arr[idx_np]
            fin = np.isfinite(p_sub) & (p_sub > 500.0) & (p_sub < 9000.0)
            if np.any(fin):
                wsum = float(np.sum(pv_w[fin]))
                seg_p[wtag] = float(np.sum(p_sub[fin] * pv_w[fin]) / wsum) if wsum > 0 else float(np.mean(p_sub[fin]))
        timeline.append({"step": step_num, "date": step_date, "seg_pressure_psi": seg_p})

    return {
        "segments": sorted(seg_cells.keys()),
        "seg_cells": seg_cells,
        "timeline": timeline,
    }


def build_sector_demo_3d_sector(
    out_dir: Union[str, Path],
    case_dir: Union[str, Path] = DEFAULT_CASE_DIR,
    stem: str = DEFAULT_OPT1_STEM,
    scenario_label: str = "opt1",
    core_wells: Optional[Sequence[str]] = None,
    pad_ij: int = 4,
    k_range: Optional[Tuple[int, int]] = None,
    coarsen_ijk: Tuple[int, int, int] = (2, 2, 2),
    prod_control: str = "lrat",
    start_date_iso: str = "2026-01-01",
    end_date_iso: str = "2031-12-01",
    include_background_wells: bool = True,
    boundary_mode: str = "pseudo_bhp_wells",
    enable_endscale: bool = True,
    grid_index_path: Union[str, Path] = DEFAULT_GRID_INDEX,
    source_overrides: Optional[Dict[str, Any]] = None,
    box_override: Optional[Dict[str, int]] = None,
    sector_name_prefix: str = "DEMO_SECTOR",
) -> Dict[str, Any]:
    """Build a complete OPM Flow / JutulDarcy 3D black-oil sector package from INTERSECT."""
    t0 = time.time()
    cdir = Path(case_dir)
    out_p = Path(out_dir)
    inc_dir = out_p / "include"
    ref_dir = out_p / "reference_intersect"
    inc_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load SECTOR_DEMO core 26 wells if not supplied
    if core_wells is None:
        m_obj = json.loads(DEFAULT_SECTOR_DEMO_METRICS.read_text(encoding="utf-8"))
        core_injs = list(m_obj["cluster_summary"]["injectors"])
        core_prds = list(m_obj["cluster_summary"]["producers"])
        core_well_list = core_injs + core_prds
    else:
        core_well_list = list(core_wells)
        core_injs = [w for w in core_well_list if w.upper().startswith("W")]
        core_prds = [w for w in core_well_list if w not in core_injs]
    core_set = set(core_well_list)

    # 2. Discover source files (generic AFI overrides or default SECTOR_DEMO discovery)
    ov = source_overrides or {}
    if ov:
        hm_ixf = Path(ov["pvt_ixf"])
        corey_drain_ixf = Path(ov["corey_drain_ixf"]) if ov.get("corey_drain_ixf") else (cdir / "_missing_drain.ixf")
        corey_imb_ixf = Path(ov["corey_imb_ixf"]) if ov.get("corey_imb_ixf") else (cdir / "_missing_imb.ixf")
        corey_ixf = corey_imb_ixf if corey_imb_ixf.is_file() else corey_drain_ixf
        use_imbibition = corey_imb_ixf.is_file()
        gsg_p = Path(ov["gsg_path"])
        init_p = Path(ov["init_path"])
        x0758_p = Path(ov["restart_xfile"])
        smspec_p = Path(ov["smspec_path"])
        h5_p = Path(ov["h5_path"])
        ixf_list = [Path(p) for p in (ov.get("conn_ixf_files") or []) if Path(p).is_file()]
        if not ixf_list:
            ixf_list = [hm_ixf]
        x_stem_for_bnd = str(ov.get("x_stem") or stem)
    else:
        hm_ixf = cdir / "DEMO_CASE_HM_IX.ixf"
        gl_ixf = cdir / "DEMO_CASE_PRED_IX.ixf"
        corey_drain_ixf = cdir / "DEMO_COREY_DRAINAGE.ixf"
        corey_imb_ixf = cdir / "DEMO_COREY_IMBIBITION.ixf"
        corey_ixf = corey_imb_ixf if corey_imb_ixf.is_file() else corey_drain_ixf
        use_imbibition = corey_imb_ixf.is_file()
        gsg_p = cdir / "DEMO_CASE_GRID.gsg"
        init_p = cdir / "{}.INIT".format(stem)
        if not init_p.is_file():
            init_p = cdir / "{}.INIT".format(DEFAULT_BASE_STEM)
        x0758_p = cdir / "{}.X0758".format(stem)
        if not x0758_p.is_file():
            x0758_p = cdir / "{}.X0758".format(DEFAULT_BASE_STEM)
        smspec_p = cdir / "{}.SMSPEC".format(stem)
        h5_p = cdir / "{}.h5".format(stem)
        ixf_list = [p for p in (hm_ixf, gl_ixf) if p.is_file()]
        x_stem_for_bnd = stem

    for req_p in (hm_ixf, corey_ixf, gsg_p, init_p, x0758_p, smspec_p, h5_p):
        if not req_p.is_file():
            raise FileNotFoundError("Required source file missing: {}".format(req_p))

    # 3. Parse PVT & Corey relperm cards directly from IXF (prefer Imbibition for 2026-2031 waterflood)
    pvt = parse_blackoil_pvt_from_ixf(hm_ixf)
    corey_map = parse_corey_drainage_ixf(corey_drain_ixf) if corey_drain_ixf.is_file() else {}
    if use_imbibition:
        corey_map.update(parse_corey_drainage_ixf(corey_imb_ixf))

    # 4. Resolve all well connections in IXF and compute 3D bounding box of core wells
    all_events = ewp.parse_ixf_events(ixf_list, target_wells=None)
    end_d_obj = dt.datetime.strptime(end_date_iso[:10], "%Y-%m-%d").date()
    conn_state, _ = ewp.resolve_ixf_connections_at_date(all_events, step_date=end_d_obj)

    core_conns = [c for c in conn_state.values() if c["well"] in core_set]
    if not core_conns:
        raise ValueError("No IXF WellToCellConnections found for core wells")

    gi = egi.load_grid_index(grid_index_path)
    nx, ny, nz = int(gi["nx"]), int(gi["ny"]), int(gi["nz"])

    if box_override is not None:
        i_min = max(1, int(box_override["i_min"]))
        i_max = min(nx, int(box_override["i_max"]))
        j_min = max(1, int(box_override["j_min"]))
        j_max = min(ny, int(box_override["j_max"]))
        k_min = max(1, int(box_override["k_min"]))
        k_max = min(nz, int(box_override["k_max"]))
    else:
        i_min = max(1, min(int(c["i"]) for c in core_conns) - pad_ij)
        i_max = min(nx, max(int(c["i"]) for c in core_conns) + pad_ij)
        j_min = max(1, min(int(c["j"]) for c in core_conns) - pad_ij)
        j_max = min(ny, max(int(c["j"]) for c in core_conns) + pad_ij)
        if k_range is not None:
            k_min, k_max = max(1, int(k_range[0])), min(nz, int(k_range[1]))
        else:
            k_min = max(1, min(int(c["k"]) for c in core_conns) - 3)
            k_max = min(nz, max(int(c["k"]) for c in core_conns) + 5)

    ci, cj, ck = int(coarsen_ijk[0]), int(coarsen_ijk[1]), int(coarsen_ijk[2])
    ni_f, nj_f, nk_f = i_max - i_min + 1, j_max - j_min + 1, k_max - k_min + 1
    ni_c = int(math.ceil(ni_f / float(ci)))
    nj_c = int(math.ceil(nj_f / float(cj)))
    nk_c = int(math.ceil(nk_f / float(ck)))

    # 5. Slice active cells + static props from .INIT + initial dynamic state from .X0758
    i_a, j_a, k_a = egi.active_to_ijk(gi["cellid"], np.arange(gi["nact"], dtype=np.int64), nx, ny)
    box_mask = (i_a >= i_min) & (i_a <= i_max) & (j_a >= j_min) & (j_a <= j_max) & (k_a >= k_min) & (k_a <= k_max)
    box_aidx = np.where(box_mask)[0]
    il_f = (i_a[box_aidx] - i_min).astype(np.int32)
    jl_f = (j_a[box_aidx] - j_min).astype(np.int32)
    kl_f = (k_a[box_aidx] - k_min).astype(np.int32)

    act_fine = np.zeros((ni_f, nj_f, nk_f), dtype=np.int32)
    act_fine[il_f, jl_f, kl_f] = 1
    porv_fine = np.zeros((ni_f, nj_f, nk_f), dtype=np.float64)
    porv_fine[il_f, jl_f, kl_f] = gi["porv"][box_aidx].astype(np.float64)

    wanted_init = {
        "PORO", "PERMX", "PERMY", "PERMZ", "NTG", "MULTPV",
        "MULTX", "MULTX-", "MULTY", "MULTY-", "MULTZ", "MULTZ-",
        "SATNUM", "IMBNUM", "FIPNUM",
        "SWL", "SWCR", "SWU", "SOWCR", "SGL", "SGCR", "SGU", "SOGCR",
        "ISWL", "ISWCR", "ISWU", "ISOWCR", "IKRW", "IKRO", "KRW", "KRO",
    }
    fine_props: Dict[str, np.ndarray] = {}
    for kw, dtype, count, raw in ecl_common.iter_eclipse_records(init_p, wanted=wanted_init):
        arr = np.asarray(ecl_common.decode_eclipse_array(dtype, count, raw))
        sub = arr[box_aidx]
        grid3d = np.zeros((ni_f, nj_f, nk_f), dtype=np.int32 if kw in ("SATNUM", "FIPNUM") else np.float64)
        grid3d[il_f, jl_f, kl_f] = sub
        fine_props[kw] = grid3d
        del arr

    # Read X0758 initial state
    wanted_rst = {"INTEHEAD", "PRESSURE", "SWAT", "SGAS", "RS"}
    rst_date_iso = start_date_iso
    fine_state: Dict[str, np.ndarray] = {}
    for kw, dtype, count, raw in ecl_common.iter_eclipse_records(x0758_p, wanted=wanted_rst):
        arr = np.asarray(ecl_common.decode_eclipse_array(dtype, count, raw))
        if kw == "INTEHEAD":
            if len(arr) >= 67 and arr[66] > 0:
                rst_date_iso = "{:04d}-{:02d}-{:02d}".format(int(arr[66]), int(arr[65]), int(arr[64]))
        else:
            sub = arr[box_aidx].astype(np.float64)
            grid3d = np.zeros((ni_f, nj_f, nk_f), dtype=np.float64)
            grid3d[il_f, jl_f, kl_f] = sub
            fine_state[kw] = grid3d
            del arr

    # Coarsen static & initial state arrays to (ni_c, nj_c, nk_c)
    act_c = _coarsen_3d_array(act_fine, act_fine, ci, cj, ck, mode="any_act").astype(np.int32)
    act_bool = act_c > 0
    porv_c = _coarsen_3d_array(porv_fine, act_fine, ci, cj, ck, mode="sum")

    poro_c = _coarsen_3d_array(fine_props["PORO"], act_fine, ci, cj, ck, mode="mean")
    poro_c = np.where(act_bool, np.clip(poro_c, 0.005, 0.45), 0.0)
    ntg_c = _coarsen_3d_array(fine_props.get("NTG", np.ones_like(act_fine, dtype=np.float64)), act_fine, ci, cj, ck, mode="mean")
    ntg_c = np.where(act_bool, np.clip(ntg_c, 0.01, 1.0), 0.0)
    permx_c = _coarsen_3d_array(fine_props["PERMX"], act_fine, ci, cj, ck, mode="mean")
    permy_c = _coarsen_3d_array(fine_props["PERMY"], act_fine, ci, cj, ck, mode="mean")
    permz_c = _coarsen_3d_array(fine_props["PERMZ"], act_fine, ci, cj, ck, mode="harmonic")
    permx_c = np.where(act_bool, np.clip(permx_c, 1e-4, 50000.0), 0.0)
    permy_c = np.where(act_bool, np.clip(permy_c, 1e-4, 50000.0), 0.0)
    permz_c = np.where(act_bool, np.clip(permz_c, 1e-5, 50000.0), 0.0)

    sat_src_kw = "IMBNUM" if (use_imbibition and "IMBNUM" in fine_props) else "SATNUM"
    satnum_raw = _coarsen_3d_array(fine_props[sat_src_kw], act_fine, ci, cj, ck, mode="mode_int").astype(np.int32)
    used_satnums = sorted(int(x) for x in np.unique(satnum_raw[act_bool]) if int(x) > 0)
    if not used_satnums:
        used_satnums = [1]
    sat_remap = {orig: idx + 1 for idx, orig in enumerate(used_satnums)}
    satnum_c = np.ones_like(satnum_raw, dtype=np.int32)
    for orig, new_id in sat_remap.items():
        satnum_c[satnum_raw == orig] = new_id

    fipnum_c = _coarsen_3d_array(fine_props["FIPNUM"], act_fine, ci, cj, ck, mode="mode_int").astype(np.int32)
    fipnum_c = np.where(act_bool & (fipnum_c > 0), fipnum_c, 1)

    # Initial dynamic state (pore-volume weighted when coarsened!)
    pres_c = _coarsen_3d_array(fine_state["PRESSURE"], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
    swat_c = _coarsen_3d_array(fine_state["SWAT"], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
    sgas_c = _coarsen_3d_array(fine_state["SGAS"], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
    rs_c = _coarsen_3d_array(fine_state["RS"], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)

    # Harmonize 3-phase initial state cleanly for OPM Flow black-oil initializer
    p_min_pvt = float(pvt["pvdg"][0][0]) + 10.0
    p_max_pvt = float(pvt["pvto"][-1]["rows"][-1][0]) - 10.0
    pres_c = np.where(act_bool, np.clip(pres_c, p_min_pvt, p_max_pvt), 3500.0)
    swat_c = np.where(act_bool, np.clip(swat_c, 0.0, 1.0), 1.0)
    sgas_c = np.where(act_bool, np.clip(sgas_c, 0.0, 1.0), 0.0)
    # Remove tiny numerical gas dust < 1e-4 to keep undersaturated cells clean
    sgas_c = np.where(sgas_c < 1e-4, 0.0, sgas_c)
    sum_wg = swat_c + sgas_c
    over = sum_wg > 1.0
    if np.any(over):
        sgas_c = np.where(over, np.maximum(0.0, 1.0 - swat_c), sgas_c)

    rs_sat_c = pvto_rs_at_pressure(pvt, pres_c)
    rs_min_pvt = float(pvt["pvto"][0]["rs"])
    # Saturated (SGAS > 0) -> RS == Rs_sat(P); Undersaturated (SGAS == 0) -> RS <= Rs_sat(P) - eps
    rs_c = np.where(
        sgas_c > 0.0,
        rs_sat_c,
        np.clip(rs_c, rs_min_pvt, np.maximum(rs_min_pvt, rs_sat_c - 1e-4)),
    )
    rs_c = np.where(act_bool, rs_c, rs_min_pvt)

    # Endpoint scaling arrays (use Imbibition ISWL/ISWCR/ISOWCR/ISWU/IKRW/IKRO when in waterflood mode)
    endscale_arrays: List[Tuple[str, np.ndarray, str]] = []
    if enable_endscale:
        k_swl = "ISWL" if (use_imbibition and "ISWL" in fine_props) else "SWL"
        k_swcr = "ISWCR" if (use_imbibition and "ISWCR" in fine_props) else "SWCR"
        k_sowcr = "ISOWCR" if (use_imbibition and "ISOWCR" in fine_props) else "SOWCR"
        k_krw = "IKRW" if (use_imbibition and "IKRW" in fine_props) else ("KRW" if "KRW" in fine_props else None)
        k_kro = "IKRO" if (use_imbibition and "IKRO" in fine_props) else ("KRO" if "KRO" in fine_props else None)

        swl_c = _coarsen_3d_array(fine_props[k_swl], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
        swcr_c = _coarsen_3d_array(fine_props[k_swcr], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
        sowcr_c = _coarsen_3d_array(fine_props[k_sowcr], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
        sgcr_c = _coarsen_3d_array(fine_props["SGCR"], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
        sogcr_c = _coarsen_3d_array(fine_props["SOGCR"], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)

        swl_c = np.where(act_bool, np.clip(swl_c, 0.01, 0.85), 0.10)
        swl_c = np.where(act_bool, np.minimum(swl_c, np.maximum(0.01, swat_c - 1e-4)), 0.10)
        swcr_c = np.where(act_bool, np.maximum(swl_c, np.minimum(swcr_c, 0.90)), 0.10)
        sowcr_c = np.where(act_bool, np.clip(sowcr_c, 0.02, np.maximum(0.02, 0.95 - swcr_c)), 0.12)
        sgcr_c = np.where(act_bool, np.clip(sgcr_c, 0.0, 0.15), 0.05)
        max_sogcr = np.maximum(0.02, 0.96 - swl_c - sgcr_c)
        sogcr_c = np.where(act_bool, np.clip(sogcr_c, 0.02, max_sogcr), 0.15)
        sgu_c = np.where(act_bool, np.maximum(0.10, 1.0 - swl_c), 0.90)

        endscale_arrays = [
            ("SWL", swl_c, "{:.5f}"),
            ("SWCR", swcr_c, "{:.5f}"),
            ("SOWCR", sowcr_c, "{:.5f}"),
            ("SGCR", sgcr_c, "{:.5f}"),
            ("SOGCR", sogcr_c, "{:.5f}"),
            ("SGU", sgu_c, "{:.5f}"),
        ]
        if k_krw is not None:
            krw_c = _coarsen_3d_array(fine_props[k_krw], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
            krw_c = np.where(act_bool, np.clip(krw_c, 0.05, 1.0), 0.5)
            endscale_arrays.append(("KRW", krw_c, "{:.5f}"))
        if k_kro is not None:
            kro_c = _coarsen_3d_array(fine_props[k_kro], act_fine, ci, cj, ck, mode="weighted", weights=porv_fine)
            kro_c = np.where(act_bool, np.clip(kro_c, 0.10, 1.0), 0.97)
            endscale_arrays.append(("KRO", kro_c, "{:.5f}"))

    # 6. Write binary GRID_SECTOR.EGRID + static props + initial state + PVT/RelPerm includes
    egrid_info = _write_sliced_egrid(
        gsg_path=gsg_p,
        i_min=i_min,
        i_max=i_max,
        j_min=j_min,
        j_max=j_max,
        k_min=k_min,
        k_max=k_max,
        actnum_3d=act_c,
        out_egrid_path=inc_dir / "GRID_SECTOR.EGRID",
        coarsen_ijk=(ci, cj, ck),
    )
    act_c = egrid_info.pop("act_final")
    dz_3d = egrid_info.pop("dz_3d")
    act_bool = act_c > 0

    # Save compact grid cache for instant ACTNUM + Peaceman CF validation in measure_templates.py
    grid_cache_p = inc_dir / "grid_props_cache.npz"
    np.savez_compressed(
        str(grid_cache_p),
        actnum=act_c.astype(np.int8),
        permx=permx_c.astype(np.float32),
        permy=permy_c.astype(np.float32),
        dz=dz_3d.astype(np.float32),
        dx_med_ft=np.float32(egrid_info["dx_med_ft"]),
        dy_med_ft=np.float32(egrid_info["dy_med_ft"]),
    )

    grid_props_list: List[Tuple[str, np.ndarray, str]] = [
        ("PORO", poro_c, "{:.5f}"),
        ("NTG", ntg_c, "{:.5f}"),
        ("PERMX", permx_c, "{:.4f}"),
        ("PERMY", permy_c, "{:.4f}"),
        ("PERMZ", permz_c, "{:.4f}"),
    ]
    if "MULTPV" in fine_props:
        mpv_c = _coarsen_3d_array(fine_props["MULTPV"], act_fine, ci, cj, ck, mode="mean")
        mpv_c = np.where(act_bool, np.clip(mpv_c, 0.01, 100.0), 1.0)
        if np.any(np.abs(mpv_c[act_bool] - 1.0) > 1e-4):
            grid_props_list.append(("MULTPV", mpv_c, "{:.5f}"))
    # Include fault transmissibility multipliers on fine grid (skip on coarsened grid where faces merge)
    if (ci, cj, ck) == (1, 1, 1):
        for mkw in ("MULTX", "MULTX-", "MULTY", "MULTY-", "MULTZ", "MULTZ-"):
            if mkw in fine_props:
                m_arr = np.where(act_bool, np.clip(fine_props[mkw], 0.0, 100.0), 1.0)
                if np.any(np.abs(m_arr[act_bool] - 1.0) > 1e-4):
                    grid_props_list.append((mkw, m_arr, "{:.5f}"))
    _write_ecl_array_inc(
        inc_dir / "GRID_PROPS.INC",
        grid_props_list,
        header_comment="Sliced static grid properties from {}".format(init_p.name),
    )

    props_text = render_props_pvt_relperm_inc(
        pvt=pvt,
        corey_map=corey_map,
        used_satnums=used_satnums,
        ref_swl=0.05,
        ref_sowcr=0.05,
        ref_sgcr=0.05,
        ref_sogcr=0.15,
    )
    (inc_dir / "PROPS_PVT_RELPERM.INC").write_text(props_text, encoding="utf-8")

    if enable_endscale:
        _write_ecl_array_inc(
            inc_dir / "PROPS_ENDSCALE.INC",
            endscale_arrays,
            header_comment="Cell-by-cell saturation endpoint scaling arrays from {}".format(init_p.name),
        )

    _write_ecl_array_inc(
        inc_dir / "REGIONS_SECTOR.INC",
        [("SATNUM", satnum_c, "int"), ("FIPNUM", fipnum_c, "int")],
        header_comment="Remapped SATNUM (1..{}) and FIPNUM".format(len(used_satnums)),
    )

    _write_ecl_array_inc(
        inc_dir / "INIT_X0758_STATE.INC",
        [
            ("PRESSURE", pres_c, "{:.3f}"),
            ("SWAT", swat_c, "{:.5f}"),
            ("SGAS", sgas_c, "{:.5f}"),
            ("RS", rs_c, "{:.5f}"),
        ],
        header_comment="3D restart initial state sliced from {} ({})".format(x0758_p.name, rst_date_iso),
    )

    # 7. Discover all in-box wells + extract scenario .h5 schedule & reference truth
    smspec = ecl_common.parse_smspec(smspec_p)
    sm_map = smspec["index_map"]

    in_box_by_well: Dict[str, List[Dict[str, Any]]] = {}
    for c in conn_state.values():
        i1, j1, k1 = int(c["i"]), int(c["j"]), int(c["k"])
        if i_min <= i1 <= i_max and j_min <= j1 <= j_max and k_min <= k1 <= k_max:
            w = c["well"]
            if (not include_background_wells) and (w not in core_set):
                continue
            if ("WOPR", w, 0) in sm_map or ("WWIR", w, 0) in sm_map or ("WLPR", w, 0) in sm_map:
                in_box_by_well.setdefault(w, []).append(c)

    # Read scenario .h5 summary for all in-box wells
    with h5py.File(str(h5_p), "r") as h5f:
        h5_time = h5f["/general/time"][:].astype(np.float64)
        h5_sd = tuple(int(x) for x in h5f["/general/start_date"][:])
        h5_dates = [ecl_common.ecl_date_from_days(h5_sd, float(t)) for t in h5_time]

        step_indices = [
            idx for idx, d in enumerate(h5_dates) if d >= start_date_iso and d <= end_date_iso
        ]
        # Keep monthly / unique-date steps (skip sub-day duplicates if any)
        filtered_steps: List[int] = []
        seen_d: Set[str] = set()
        for idx in step_indices:
            d = h5_dates[idx]
            if d not in seen_d:
                seen_d.add(d)
                filtered_steps.append(idx)

        well_ts: Dict[str, Dict[str, np.ndarray]] = {}
        sv = h5f["/summary_vectors"]
        avail_kws = set(sv.keys())
        for w in sorted(in_box_by_well.keys()):
            w_dict: Dict[str, np.ndarray] = {}
            for kw in ("WOPR", "WWPR", "WGPR", "WLPR", "WWCT", "WBHP", "WWIR", "WGIR"):
                sidx = sm_map.get((kw, w, 0))
                if sidx is not None and kw in avail_kws and str(sidx) in sv[kw]:
                    w_dict[kw] = sv[kw][str(sidx)]["values"][:][filtered_steps].astype(np.float64)
            well_ts[w] = w_dict

    sim_dates = [h5_dates[i] for i in filtered_steps]
    sim_date_objs = [dt.datetime.strptime(d, "%Y-%m-%d").date() for d in sim_dates]

    # Classify each in-box well as injector vs producer based on actual non-zero rates
    active_wells_meta: Dict[str, Dict[str, Any]] = {}
    for w, conns in sorted(in_box_by_well.items()):
        ts = well_ts.get(w, {})
        max_wwir = float(np.max(ts["WWIR"])) if "WWIR" in ts and len(ts["WWIR"]) > 0 else 0.0
        max_wlpr = float(np.max(ts["WLPR"])) if "WLPR" in ts and len(ts["WLPR"]) > 0 else 0.0
        max_wopr = float(np.max(ts["WOPR"])) if "WOPR" in ts and len(ts["WOPR"]) > 0 else 0.0
        if w not in core_set and max(max_wwir, max_wlpr, max_wopr) < 1.0:
            continue  # Skip inactive/shut background wells
        is_inj = (max_wwir > max(max_wlpr, max_wopr)) or (w in core_injs)
        # Map perforated fine cells -> coarse cells, aggregating CF per unique coarse cell!
        coarse_cf: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        for c in conns:
            ic = (int(c["i"]) - i_min) // ci + 1
            jc = (int(c["j"]) - j_min) // cj + 1
            kc = (int(c["k"]) - k_min) // ck + 1
            if not act_bool[ic - 1, jc - 1, kc - 1]:
                continue
            key = (ic, jc, kc)
            cf_val = float(c.get("transmissibility") or 0.0)
            if not math.isfinite(cf_val) or cf_val <= 0.0:
                cf_val = 1.0
            st_open = str(c.get("ixf_status") or "OPEN").upper() == "OPEN"
            if key not in coarse_cf:
                coarse_cf[key] = {"cf": cf_val, "open": st_open}
            else:
                coarse_cf[key]["cf"] += cf_val
                coarse_cf[key]["open"] = coarse_cf[key]["open"] or st_open
        if not coarse_cf:
            continue
        active_wells_meta[w] = {
            "well": w,
            "is_core": w in core_set,
            "role": "INJ" if is_inj else "PRD",
            "group": ("CORE_INJ" if is_inj else "CORE_PRD") if w in core_set else ("BG_INJ" if is_inj else "BG_PRD"),
            "coarse_conns": coarse_cf,
        }

    # Export INTERSECT reference truth CSV for the 26 core wells
    ref_rows: List[Dict[str, Any]] = []
    for t_idx, d_str in enumerate(sim_dates):
        for w in sorted(core_set):
            if w not in well_ts:
                continue
            ts = well_ts[w]
            ref_rows.append(
                {
                    "date": d_str,
                    "step_idx": t_idx,
                    "well": w,
                    "role": "INJ" if w in core_injs else "PRD",
                    "wopr_stbd": float(ts["WOPR"][t_idx]) if "WOPR" in ts else 0.0,
                    "wwpr_stbd": float(ts["WWPR"][t_idx]) if "WWPR" in ts else 0.0,
                    "wgpr_mscfd": float(ts["WGPR"][t_idx]) if "WGPR" in ts else 0.0,
                    "wlpr_stbd": float(ts["WLPR"][t_idx]) if "WLPR" in ts else 0.0,
                    "wwct_frac": float(ts["WWCT"][t_idx]) if "WWCT" in ts else 0.0,
                    "wbhp_psia": float(ts["WBHP"][t_idx]) if "WBHP" in ts else 0.0,
                    "wwir_stbd": float(ts["WWIR"][t_idx]) if "WWIR" in ts else 0.0,
                }
            )
    ref_csv_p = ref_dir / "intersect_core_obs.csv"
    with ref_csv_p.open("w", encoding="utf-8", newline="") as rf:
        pd.DataFrame(ref_rows).to_csv(rf, index=False)

    # 8. Build time-varying outer-boundary pseudo-wells from .X#### restart snapshots
    bnd_info: Dict[str, Any] = {"segments": [], "seg_cells": {}, "timeline": []}
    if boundary_mode == "pseudo_bhp_wells":
        bnd_info = _extract_xfile_boundary_pressures(
            case_dir=cdir,
            stem=x_stem_for_bnd,
            gi=gi,
            i_min=i_min,
            i_max=i_max,
            j_min=j_min,
            j_max=j_max,
            k_min=k_min,
            k_max=k_max,
            coarsen_ijk=(ci, cj, ck),
            max_date_iso=end_date_iso,
            n_wall_segments=3,
        )

    # 9. Render include/WELLS_BASE.INC & include/BOUNDARY_PSEUDO_WELLS.INC
    # Filter boundary segment cells against final non-pinched active mask act_bool
    if bnd_info["segments"]:
        valid_segs: List[str] = []
        for seg in bnd_info["segments"]:
            filtered_c = [
                (ic, jc, kc)
                for (ic, jc, kc) in bnd_info["seg_cells"].get(seg, [])
                if 1 <= ic <= ni_c and 1 <= jc <= nj_c and 1 <= kc <= nk_c and bool(act_bool[ic - 1, jc - 1, kc - 1])
            ]
            if filtered_c:
                bnd_info["seg_cells"][seg] = filtered_c
                valid_segs.append(seg)
        bnd_info["segments"] = valid_segs

    bnd_lines: List[str] = ["-- Paired two-way deadband outer-boundary pressure pseudo-wells (B_INJ / B_PRD)", ""]
    if bnd_info["segments"]:
        bnd_lines.append("WELSPECS")
        for seg in bnd_info["segments"]:
            cells = bnd_info["seg_cells"][seg]
            # Pick mid cell for wellhead (I, J)
            ic0, jc0, _ = cells[len(cells) // 2]
            bnd_lines.append("  '{}_I' 'BND_INJ' {} {} 1* 'WATER' /".format(seg, ic0, jc0))
            bnd_lines.append("  '{}_P' 'BND_PRD' {} {} 1* 'OIL' /".format(seg, ic0, jc0))
        bnd_lines.append("/\n")

        bnd_lines.append("COMPDAT")
        for seg in bnd_info["segments"]:
            # Subsample perimeter cells to at most ~45 connections per segment for fast linear solve
            cells = sorted(bnd_info["seg_cells"][seg])
            stride_c = max(1, len(cells) // 45)
            picked = cells[::stride_c]
            cf_each = 5.0 * stride_c  # Moderate boundary transmissibility scaled by stride
            for ic, jc, kc in picked:
                bnd_lines.append("  '{}_I' {} {} {} {} 'OPEN' 1* {:.3f} 0.708 /".format(seg, ic, jc, kc, kc, cf_each))
                bnd_lines.append("  '{}_P' {} {} {} {} 'OPEN' 1* {:.3f} 0.708 /".format(seg, ic, jc, kc, kc, cf_each))
        bnd_lines.append("/\n")
    (inc_dir / "BOUNDARY_PSEUDO_WELLS.INC").write_text("\n".join(bnd_lines), encoding="utf-8")

    # Build helper to interpolate boundary segment pressure at any simulation date
    def _interp_bnd_pressure(seg: str, d_iso: str) -> Optional[float]:
        tl = bnd_info["timeline"]
        if not tl:
            return None
        d_ord = dt.datetime.strptime(d_iso, "%Y-%m-%d").toordinal()
        xs: List[float] = []
        ys: List[float] = []
        for item in tl:
            if seg in item["seg_pressure_psi"]:
                xs.append(float(dt.datetime.strptime(item["date"], "%Y-%m-%d").toordinal()))
                ys.append(float(item["seg_pressure_psi"][seg]))
        if not xs:
            return None
        return float(np.interp(float(d_ord), np.array(xs), np.array(ys)))

    # Render WELLS_BASE.INC (WELSPECS + COMPDAT + time-stepped WCONINJE/WCONPROD + DATES)
    w_lines: List[str] = ["-- All active in-box wells (CORE 26 + background in-box wells)", ""]
    w_lines.append("WELSPECS")
    for w, meta in sorted(active_wells_meta.items()):
        c_keys = sorted(meta["coarse_conns"].keys())
        ic0, jc0, _ = c_keys[0]
        phase = "WATER" if meta["role"] == "INJ" else "OIL"
        w_lines.append("  '{}' '{}' {} {} 1* '{}' /".format(w, meta["group"], ic0, jc0, phase))
    w_lines.append("/\n")

    w_lines.append("COMPDAT")
    for w, meta in sorted(active_wells_meta.items()):
        for (ic, jc, kc), cinfo in sorted(meta["coarse_conns"].items()):
            st_str = "OPEN" if cinfo["open"] else "SHUT"
            cf_val = max(1e-4, float(cinfo["cf"]))
            w_lines.append(
                "  '{}' {} {} {} {} '{}' 1* {:.5f} 0.708 /".format(w, ic, jc, kc, kc, st_str, cf_val)
            )
    w_lines.append("/\n")

    # Include boundary wells right after core/bg WELSPECS/COMPDAT
    if bnd_info["segments"]:
        w_lines.append("INCLUDE")
        w_lines.append("  'include/BOUNDARY_PSEUDO_WELLS.INC' /")
        w_lines.append("")

    # Optional per-well PI calibration multipliers (WPIMULT) for BHP-controlled coarse sectors
    w_lines.append("INCLUDE")
    w_lines.append("  'include/WELL_PI_CALIBRATION.INC' /")
    w_lines.append("")

    # Reserve whitelist measure patch slot BEFORE stepping schedule
    w_lines.append("INCLUDE")
    w_lines.append("  'include/MEASURE_PATCH.INC' /")
    w_lines.append("")

    # Step-by-step controls aligned to sim_dates
    start_d_obj = dt.datetime.strptime(rst_date_iso, "%Y-%m-%d").date()
    prod_mode = prod_control.lower()
    if prod_mode not in ("lrat", "bhp", "orat"):
        raise ValueError("prod_control must be 'lrat', 'bhp', or 'orat', got {!r}".format(prod_control))

    for t_idx, d_str in enumerate(sim_dates):
        d_obj = sim_date_objs[t_idx]
        if d_obj <= start_d_obj and t_idx > 0:
            continue

        # Controls for this period
        inj_cmds: List[str] = []
        prd_cmds: List[str] = []

        for w, meta in sorted(active_wells_meta.items()):
            ts = well_ts.get(w, {})
            if meta["role"] == "INJ":
                wwir = float(ts["WWIR"][t_idx]) if "WWIR" in ts else 0.0
                wbhp = float(ts["WBHP"][t_idx]) if "WBHP" in ts else 6500.0
                if not math.isfinite(wwir) or wwir < 0.5:
                    inj_cmds.append("  '{}' 'WATER' 'SHUT' 'RATE' 0.0 1* 7500.0 /".format(w))
                else:
                    bhp_lim = max(5500.0, min(8000.0, wbhp + 500.0)) if (math.isfinite(wbhp) and wbhp > 1000.0) else 7200.0
                    inj_cmds.append("  '{}' 'WATER' 'OPEN' 'RATE' {:.3f} 1* {:.2f} /".format(w, wwir, bhp_lim))
            else:
                wlpr = float(ts["WLPR"][t_idx]) if "WLPR" in ts else 0.0
                wopr = float(ts["WOPR"][t_idx]) if "WOPR" in ts else 0.0
                wbhp = float(ts["WBHP"][t_idx]) if "WBHP" in ts else 2500.0
                if not math.isfinite(wlpr) or (wlpr < 0.5 and wopr < 0.5):
                    prd_cmds.append("  '{}' 'SHUT' 'BHP' 5* 1500.0 /".format(w))
                else:
                    bhp_tgt = max(600.0, min(5500.0, wbhp)) if (math.isfinite(wbhp) and wbhp > 500.0) else 2500.0
                    if prod_mode == "lrat":
                        bhp_floor = max(550.0, bhp_tgt - 400.0)
                        prd_cmds.append("  '{}' 'OPEN' 'LRAT' 3* {:.3f} 1* {:.2f} /".format(w, max(wlpr, wopr), bhp_floor))
                    elif prod_mode == "orat":
                        bhp_floor = max(550.0, bhp_tgt - 400.0)
                        prd_cmds.append("  '{}' 'OPEN' 'ORAT' {:.3f} 4* {:.2f} /".format(w, max(wopr, 0.1), bhp_floor))
                    else:
                        prd_cmds.append("  '{}' 'OPEN' 'BHP' 5* {:.2f} /".format(w, bhp_tgt))

        # Boundary pseudo-wells (deadband +-10 psi around INTERSECT perimeter pressure)
        for seg in bnd_info["segments"]:
            pb = _interp_bnd_pressure(seg, d_str)
            if pb is not None and math.isfinite(pb):
                p_inj = max(600.0, pb - 10.0)
                p_prd = min(7800.0, pb + 10.0)
                inj_cmds.append("  '{}_I' 'WATER' 'OPEN' 'BHP' 2* {:.2f} /".format(seg, p_inj))
                prd_cmds.append("  '{}_P' 'OPEN' 'BHP' 5* {:.2f} /".format(seg, p_prd))

        if inj_cmds:
            w_lines.append("WCONINJE")
            w_lines.extend(inj_cmds)
            w_lines.append("/")
        if prd_cmds:
            w_lines.append("WCONPROD")
            w_lines.extend(prd_cmds)
            w_lines.append("/")

        # Apply persistent per-step control overrides AFTER baseline WCONINJE/WCONPROD
        # so injection_adjust & sidetrack shut-original are NEVER overwritten by WELLS_BASE.INC
        w_lines.append("INCLUDE")
        w_lines.append("  'include/MEASURE_STEP_OVERRIDES.INC' /")

        if d_obj > start_d_obj:
            w_lines.append("DATES")
            w_lines.append("  {} /".format(_fmt_ecl_date(d_obj)))
            w_lines.append("/\n")

    (inc_dir / "WELLS_BASE.INC").write_text("\n".join(w_lines), encoding="utf-8")

    # 10. Create empty whitelist MEASURE_PATCH.INC & MEASURE_STEP_OVERRIDES.INC with tagged markers
    patch_tpl = (
        "-- Whitelist 3D Measure Patch Slot (managed by measure_templates.py / deck_editor.py)\n"
        "-- BEGIN_SIM_MCP_PATCH:measure_ops\n"
        "-- (No measure patch applied - baseline run)\n"
        "-- END_SIM_MCP_PATCH:measure_ops\n"
    )
    (inc_dir / "MEASURE_PATCH.INC").write_text(patch_tpl, encoding="utf-8")

    step_ov_tpl = (
        "-- Whitelist Persistent Per-Step Control Overrides (included AFTER each step's WCONINJE/WCONPROD)\n"
        "-- BEGIN_SIM_MCP_PATCH:step_overrides\n"
        "-- (No persistent step overrides - baseline run)\n"
        "-- END_SIM_MCP_PATCH:step_overrides\n"
    )
    (inc_dir / "MEASURE_STEP_OVERRIDES.INC").write_text(step_ov_tpl, encoding="utf-8")

    pi_cal_tpl = (
        "-- Optional Per-Well WPIMULT Calibration for Coarse-Grid BHP Reconciliation\n"
        "-- (Generated by reconcile_sector.calibrate_bhp_pi_multipliers; empty = 1.0x uncalibrated)\n"
    )
    (inc_dir / "WELL_PI_CALIBRATION.INC").write_text(pi_cal_tpl, encoding="utf-8")

    # 11. Render master DEMO_SECTOR.DATA
    n_total_wells = len(active_wells_meta) + 2 * len(bnd_info["segments"]) + 20
    max_conns_per_well = max(
        [len(m["coarse_conns"]) for m in active_wells_meta.values()] + [60]
    ) + 20
    safe_pfx = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(sector_name_prefix or "SECTOR")).strip("_") or "SECTOR"
    safe_lbl = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(scenario_label or "run")).strip("_") or "run"
    data_name = "{}.DATA".format(safe_pfx.upper()) if safe_pfx.upper() == safe_lbl.upper() else "{}_{}.DATA".format(safe_pfx.upper(), safe_lbl.upper())
    data_path = out_p / data_name

    deck_lines = [
        "-- Auto-generated 3D Black-Oil Sector Deck from INTERSECT",
        "-- Source stem: {}".format(stem),
        "-- Global box: I={}..{} J={}..{} K={}..{} | Coarsen={}".format(
            i_min, i_max, j_min, j_max, k_min, k_max, coarsen_ijk
        ),
        "RUNSPEC",
        "TITLE",
        "  '{} 3D Black-Oil Sector ({})' /".format(safe_pfx.upper(), safe_lbl.upper()),
        "",
        "DIMENS",
        "  {} {} {} /".format(ni_c, nj_c, nk_c),
        "",
        "OIL",
        "WATER",
        "GAS",
        "DISGAS",
        "FIELD",
        "",
        "TABDIMS",
        "  {} 1 30 30 1 30 /".format(len(used_satnums)),
        "",
        "EQLDIMS",
        "  1 50 50 /",
        "",
        "REGDIMS",
        "  20 1 /",
        "",
        "WELLDIMS",
        "  {} {} 10 {} /".format(n_total_wells, max_conns_per_well, n_total_wells),
        "",
    ]
    if enable_endscale:
        deck_lines.extend(["ENDSCALE", "  'NODIR' 'REVERS' /", ""])

    deck_lines.extend(
        [
            "START",
            "  {} /".format(_fmt_ecl_date(start_d_obj)),
            "",
            "UNIFOUT",
            "NOSIM" if False else "-- Ready for OPM Flow",
            "",
            "GRID",
            "GDFILE",
            "  'include/GRID_SECTOR.EGRID' /",
            "",
            "INCLUDE",
            "  'include/GRID_PROPS.INC' /",
            "",
            "PROPS",
            "INCLUDE",
            "  'include/PROPS_PVT_RELPERM.INC' /",
            "",
        ]
    )
    if enable_endscale:
        deck_lines.extend(["INCLUDE", "  'include/PROPS_ENDSCALE.INC' /", ""])

    deck_lines.extend(
        [
            "REGIONS",
            "INCLUDE",
            "  'include/REGIONS_SECTOR.INC' /",
            "",
            "SOLUTION",
            "INCLUDE",
            "  'include/INIT_X0758_STATE.INC' /",
            "",
            "SUMMARY",
            "FOPR",
            "FWPR",
            "FGPR",
            "FLPR",
            "FWCT",
            "FOPT",
            "FWPT",
            "FWIR",
            "FPR",
            "GOPR",
            "  'CORE_PRD' 'BG_PRD' /",
            "GWPR",
            "  'CORE_PRD' 'BG_PRD' /",
            "GWCT",
            "  'CORE_PRD' 'BG_PRD' /",
            "GWIR",
            "  'CORE_INJ' 'BG_INJ' 'BND_INJ' /",
            "WOPR",
            "  /",
            "WWPR",
            "  /",
            "WGPR",
            "  /",
            "WLPR",
            "  /",
            "WWCT",
            "  /",
            "WBHP",
            "  /",
            "WWIR",
            "  /",
            "RUNSUM",
            "",
            "SCHEDULE",
            "RPTRST",
            "  'BASIC=2' /",
            "",
            "TUNING",
            "  0.5 31.0 0.01 0.15 3.0 0.3 /",
            "  /",
            "  18 1 /",
            "",
            "INCLUDE",
            "  'include/WELLS_BASE.INC' /",
            "",
            "END",
            "",
        ]
    )
    data_path.write_text("\n".join(deck_lines), encoding="utf-8")

    # 12. Write manifest.json for measure_templates & reconcile_sector
    manifest = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 2),
        "scenario_label": scenario_label,
        "source_case_dir": str(cdir),
        "source_stem": stem,
        "restart_date_iso": rst_date_iso,
        "sim_window": [sim_dates[0] if sim_dates else rst_date_iso, sim_dates[-1] if sim_dates else end_date_iso],
        "n_sim_steps": len(sim_dates),
        "prod_control": prod_mode,
        "boundary_mode": boundary_mode,
        "enable_endscale": enable_endscale,
        "global_box": {
            "i_min": i_min, "i_max": i_max,
            "j_min": j_min, "j_max": j_max,
            "k_min": k_min, "k_max": k_max,
        },
        "coarsen_ijk": [ci, cj, ck],
        "sector_dimens": [ni_c, nj_c, nk_c],
        "n_active": egrid_info["n_active"],
        "satnum_orig_to_local": sat_remap,
        "core_injectors": core_injs,
        "core_producers": core_prds,
        "n_wells_in_deck": len(active_wells_meta),
        "n_boundary_segments": len(bnd_info["segments"]),
        "data_path": str(data_path),
        "reference_obs_csv": str(ref_csv_p),
        "measure_patch_inc": str(inc_dir / "MEASURE_PATCH.INC"),
        "measure_step_overrides_inc": str(inc_dir / "MEASURE_STEP_OVERRIDES.INC"),
        "well_pi_calibration_inc": str(inc_dir / "WELL_PI_CALIBRATION.INC"),
        "grid_props_cache_npz": str(grid_cache_p),
        "dx_med_ft": egrid_info["dx_med_ft"],
        "dy_med_ft": egrid_info["dy_med_ft"],
        "existing_conns_by_well": {
            w: [list(k) for k in sorted(m["coarse_conns"].keys())]
            for w, m in sorted(active_wells_meta.items())
        },
        "unit_system": ecl_common.UNIT_SYSTEM,
    }
    manifest_p = out_p / "manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def preview_sector_from_afi(
    afi_path: Union[str, Path],
    roi_mode: str = "nearest",
    core_wells: Optional[Sequence[str]] = None,
    center_well: Optional[str] = None,
    n_neighbors: int = 12,
    box_ijk: Optional[Sequence[int]] = None,
    pad_ij: int = 4,
    k_range: Optional[Tuple[int, int]] = None,
    coarsen_ijk: Tuple[int, int, int] = (2, 2, 2),
    restart_step: Optional[int] = None,
    end_date_iso: str = "2027-01-01",
) -> Dict[str, Any]:
    """Fast dry-run preview of a generic .afi 3D sector slice (zero disk writes to runs/)."""
    assets = resolve_afi_assets(afi_path)
    catalog = load_or_build_well_catalog(assets, end_date_iso=end_date_iso)
    roi = resolve_roi_and_wells(
        catalog=catalog,
        roi_mode=roi_mode,
        core_wells=core_wells,
        center_well=center_well,
        n_neighbors=n_neighbors,
        box_ijk=box_ijk,
        pad_ij=pad_ij,
        k_range=k_range,
    )
    box = roi["global_box"]
    ci, cj, ck = [max(1, int(x)) for x in coarsen_ijk]
    ni_f = box["i_max"] - box["i_min"] + 1
    nj_f = box["j_max"] - box["j_min"] + 1
    nk_f = box["k_max"] - box["k_min"] + 1
    ni_c = int(math.ceil(ni_f / float(ci)))
    nj_c = int(math.ceil(nj_f / float(cj)))
    nk_c = int(math.ceil(nk_f / float(ck)))

    r_steps = assets.get("restart_steps") or []
    picked_rst = None
    if restart_step is not None:
        picked_rst = next((r for r in r_steps if int(r["step"]) == int(restart_step)), None)
    if picked_rst is None and r_steps:
        picked_rst = r_steps[0]

    return {
        "dry_run": True,
        "slice_ready": bool(assets["slice_ready"] and picked_rst is not None),
        "afi_name": assets["afi_name"],
        "afi_path": assets["afi_path"],
        "missing": assets["missing"],
        "warnings": assets["warnings"],
        "roi_mode": roi["roi_mode"],
        "global_box": box,
        "fine_dimens": [ni_f, nj_f, nk_f],
        "coarsen_ijk": [ci, cj, ck],
        "estimated_sector_dimens": [ni_c, nj_c, nk_c],
        "estimated_cells": int(ni_c * nj_c * nk_c),
        "n_core_wells": len(roi["core_wells"]),
        "core_wells": roi["core_wells"],
        "core_injectors": roi["core_injectors"],
        "core_producers": roi["core_producers"],
        "restart_step": picked_rst,
        "resolved_assets": {
            "gsg": Path(assets["gsg_path"]).name if assets.get("gsg_path") else None,
            "init": Path(assets["init_path"]).name if assets.get("init_path") else None,
            "h5": Path(assets["h5_path"]).name if assets.get("h5_path") else None,
            "pvt_ixf": Path(assets["pvt_ixf"]).name if assets.get("pvt_ixf") else None,
            "corey_ixf": Path(assets["corey_imb_ixf"] or assets["corey_drain_ixf"]).name if (assets.get("corey_imb_ixf") or assets.get("corey_drain_ixf")) else None,
        },
    }


def build_sector_from_afi(
    afi_path: Union[str, Path],
    out_dir: Union[str, Path],
    sector_name: Optional[str] = None,
    roi_mode: str = "nearest",
    core_wells: Optional[Sequence[str]] = None,
    center_well: Optional[str] = None,
    n_neighbors: int = 12,
    box_ijk: Optional[Sequence[int]] = None,
    pad_ij: int = 4,
    k_range: Optional[Tuple[int, int]] = None,
    coarsen_ijk: Tuple[int, int, int] = (2, 2, 2),
    prod_control: str = "bhp",
    restart_step: Optional[int] = None,
    start_date_iso: str = "2026-01-01",
    end_date_iso: str = "2027-01-01",
    include_background_wells: bool = True,
    boundary_mode: str = "pseudo_bhp_wells",
    enable_endscale: bool = True,
) -> Dict[str, Any]:
    """Generic P2 entry point: slice ANY INTERSECT .afi into a ready-to-run 3D OPM Flow sector."""
    assets = resolve_afi_assets(afi_path)
    if not assets["slice_ready"]:
        raise FileNotFoundError("AFI 缺少必需切片资产: {}".format(", ".join(assets["missing"])))

    catalog = load_or_build_well_catalog(assets, end_date_iso=end_date_iso)
    roi = resolve_roi_and_wells(
        catalog=catalog,
        roi_mode=roi_mode,
        core_wells=core_wells,
        center_well=center_well,
        n_neighbors=n_neighbors,
        box_ijk=box_ijk,
        pad_ij=pad_ij,
        k_range=k_range,
    )

    r_steps = assets.get("restart_steps") or []
    picked_rst = None
    if restart_step is not None:
        picked_rst = next((r for r in r_steps if int(r["step"]) == int(restart_step)), None)
    if picked_rst is None and r_steps:
        picked_rst = r_steps[0]
    if picked_rst is None:
        raise FileNotFoundError("未找到可用的 .X#### 重启初始场文件")

    gi_path = ensure_grid_index_for_init(assets["init_path"], assets.get("gsg_path"))
    pfx = sector_name or Path(out_dir).name
    overrides = {
        "pvt_ixf": assets["pvt_ixf"],
        "corey_drain_ixf": assets["corey_drain_ixf"],
        "corey_imb_ixf": assets["corey_imb_ixf"],
        "gsg_path": assets["gsg_path"],
        "init_path": assets["init_path"],
        "restart_xfile": picked_rst["path"],
        "smspec_path": assets["smspec_path"],
        "h5_path": assets["h5_path"],
        "conn_ixf_files": assets["conn_ixf_files"] or assets["all_ixf_files"],
        "x_stem": assets["x_stem"],
    }
    manifest = build_sector_demo_3d_sector(
        out_dir=out_dir,
        case_dir=assets["case_dir"],
        stem=assets["afi_stem"],
        scenario_label=pfx,
        core_wells=roi["core_wells"],
        pad_ij=pad_ij,
        k_range=k_range,
        coarsen_ijk=coarsen_ijk,
        prod_control=prod_control,
        start_date_iso=start_date_iso,
        end_date_iso=end_date_iso,
        include_background_wells=include_background_wells,
        boundary_mode=boundary_mode,
        enable_endscale=enable_endscale,
        grid_index_path=gi_path,
        source_overrides=overrides,
        box_override=roi["global_box"],
        sector_name_prefix=pfx,
    )
    manifest["source_afi_path"] = assets["afi_path"]
    manifest["roi_mode"] = roi["roi_mode"]
    manifest["restart_step"] = picked_rst["step"]
    (Path(out_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 3D Black-Oil sector deck for OPM Flow from INTERSECT .afi")
    parser.add_argument("--out-dir", required=False, default="", help="Output sector package directory")
    parser.add_argument("--afi", default=None, help="Generic INTERSECT .afi path (enables P2 generic slicer)")
    parser.add_argument("--sector-name", default=None, help="Sector label/prefix for generic .afi slice")
    parser.add_argument("--roi-mode", default="nearest", choices=("wells", "nearest", "box"), help="ROI selection mode")
    parser.add_argument("--wells", default="", help="Comma-separated well list (when --roi-mode=wells)")
    parser.add_argument("--center-well", default="", help="Center well (when --roi-mode=nearest)")
    parser.add_argument("--n-neighbors", type=int, default=12, help="Number of nearest neighbors")
    parser.add_argument("--box-ijk", default="", help="Comma-separated i_min,i_max,j_min,j_max,k_min,k_max")
    parser.add_argument("--restart-step", type=int, default=None, help="Explicit .X#### restart step number")
    parser.add_argument("--dry-run", action="store_true", help="Preview ROI and estimated dimensions only")
    parser.add_argument("--case-dir", default=str(DEFAULT_CASE_DIR), help="Legacy INTERSECT case directory")
    parser.add_argument("--stem", default=DEFAULT_OPT1_STEM, help="Legacy scenario stem (OPT1 or BASE)")
    parser.add_argument("--label", default="opt1", help="Scenario label (e.g. opt1 or base)")
    parser.add_argument("--pad-ij", type=int, default=4, help="Halo padding cells in I and J")
    parser.add_argument("--coarsen", default="2,2,2", help="Coarsening factor ci,cj,ck (1,1,1 for full fine)")
    parser.add_argument("--prod-control", default="lrat", choices=("lrat", "bhp", "orat"), help="Producer control mode")
    parser.add_argument("--end-date", default="2031-12-01", help="Simulation end date YYYY-MM-DD")
    parser.add_argument("--no-bg-wells", action="store_true", help="Exclude neighboring background in-box wells")
    parser.add_argument("--no-boundary", action="store_true", help="Disable outer-boundary pseudo-wells")
    parser.add_argument("--no-endscale", action="store_true", help="Disable cell-by-cell ENDSCALE")
    args = parser.parse_args()

    ci, cj, ck = [int(x.strip()) for x in args.coarsen.split(",")]
    if args.afi:
        w_list = [w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else None
        b_ijk = [int(x.strip()) for x in args.box_ijk.split(",") if x.strip()] if args.box_ijk else None
        if args.dry_run:
            res = preview_sector_from_afi(
                afi_path=args.afi,
                roi_mode=args.roi_mode,
                core_wells=w_list,
                center_well=args.center_well or None,
                n_neighbors=args.n_neighbors,
                box_ijk=b_ijk,
                pad_ij=args.pad_ij,
                coarsen_ijk=(ci, cj, ck),
                restart_step=args.restart_step,
                end_date_iso=args.end_date,
            )
        else:
            if not args.out_dir:
                raise SystemExit("--out-dir is required unless --dry-run is set")
            res = build_sector_from_afi(
                afi_path=args.afi,
                out_dir=args.out_dir,
                sector_name=args.sector_name,
                roi_mode=args.roi_mode,
                core_wells=w_list,
                center_well=args.center_well or None,
                n_neighbors=args.n_neighbors,
                box_ijk=b_ijk,
                pad_ij=args.pad_ij,
                coarsen_ijk=(ci, cj, ck),
                prod_control=args.prod_control,
                restart_step=args.restart_step,
                end_date_iso=args.end_date,
                include_background_wells=not args.no_bg_wells,
                boundary_mode="closed" if args.no_boundary else "pseudo_bhp_wells",
                enable_endscale=not args.no_endscale,
            )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if not args.out_dir:
        raise SystemExit("--out-dir is required")
    res = build_sector_demo_3d_sector(
        out_dir=args.out_dir,
        case_dir=args.case_dir,
        stem=args.stem,
        scenario_label=args.label,
        pad_ij=args.pad_ij,
        coarsen_ijk=(ci, cj, ck),
        prod_control=args.prod_control,
        end_date_iso=args.end_date,
        include_background_wells=not args.no_bg_wells,
        boundary_mode="closed" if args.no_boundary else "pseudo_bhp_wells",
        enable_endscale=not args.no_endscale,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
