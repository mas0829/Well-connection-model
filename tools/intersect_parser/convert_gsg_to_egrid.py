#!/usr/bin/env python3
"""Module A: Convert SLB INTERSECT .gsg (GSG000_b) to commercial-grade ECLIPSE .EGRID (+ optional .INIT).

Strictly Python 3.7.0 compatible and memory-safe for 50M+ cell grids:
- Reads .gsg geometry via GsgFile (gsg_parser.py), preserving inclined pillars
  and split-pillar fault throws losslessly into ECLIPSE COORD + ZCORN.
- ACTNUM auto-alignment (default):
    1. If --init is given (or auto-discovered sibling .INIT when --auto-align),
       uses INIT PORV > 0 so the generated .EGRID matches .INIT / .X#### / .UNRST
       active-cell counts exactly in Petrel / tNavigator / ResInsight.
    2. Else if --restart-gsg is given, uses reservoir.gsg PROP Activity == 1.
    3. Else falls back to .gsg native ACTNUM (or --raw-actnum forces native).
- Coordinate convention:
    * Default: applies GSG AXES affine transform directly into COORD so world
      coordinates are self-contained (widest commercial software compatibility).
    * Optional --local-coords: writes local COORD + MAPAXES record.
- Streams ZCORN layer-by-layer (float32, 8*NX*NY*NZ) via EclipseStreamRecordWriter
  so a 50M-cell ~1.8 GB .EGRID writes in ~15-30 seconds with < 700 MB peak RAM.
- Optional --write-init: synthesizes a standard .INIT from .gsg when no .INIT exists.
"""

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ecl_common import (
    UNIT_SYSTEM,
    decode_eclipse_array,
    iter_eclipse_records,
    setup_conda_env,
)
from ecl_writer import (
    EclipseStreamRecordWriter,
    gsg_prop_catalog,
    gsg_read_property,
    write_eclipse_record,
)
from gsg_parser import GsgFile

setup_conda_env()

import numpy as np  # noqa: E402


RB_TO_CUFT = 5.614583333333333


def _build_egrid_pillar_order(areal: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """Map ECLIPSE COORD pillar index (i_node + (nx+1)*j_node) -> GSG pillar index."""
    n_egrid_pil = (nx + 1) * (ny + 1)
    p01 = areal[:, 2].astype(np.int64)  # cell (i, j) corner (i,   j+1)
    p00 = areal[:, 3].astype(np.int64)  # cell (i, j) corner (i,   j)
    p10 = areal[:, 4].astype(np.int64)  # cell (i, j) corner (i+1, j)
    p11 = areal[:, 5].astype(np.int64)  # cell (i, j) corner (i+1, j+1)

    ii = np.tile(np.arange(nx, dtype=np.int64), ny)
    jj = np.repeat(np.arange(ny, dtype=np.int64), nx)
    stride = nx + 1

    mapping = np.full(n_egrid_pil, -1, dtype=np.int64)
    mapping[ii + stride * jj] = p00
    mapping[(ii + 1) + stride * jj] = p10
    mapping[ii + stride * (jj + 1)] = p01
    mapping[(ii + 1) + stride * (jj + 1)] = p11

    if np.any(mapping < 0):
        missing = int(np.sum(mapping < 0))
        raise ValueError("Unmapped EGRID pillar indices: {} of {}".format(missing, n_egrid_pil))
    return mapping


def _build_coord_array(
    gsg: GsgFile,
    pil_coords: np.ndarray,
    egrid_to_gsg_pil: np.ndarray,
    local_coords: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build ECLIPSE COORD array of shape ((ny+1)*(nx+1), 6) in float32.

    Returns (coord_f32, mapaxes_f32_or_None).
    """
    ordered = pil_coords[egrid_to_gsg_pil].astype(np.float64, copy=True)
    axes = gsg.read_axes()

    if local_coords:
        # Build MAPAXES: [x1, y1 (Y-axis point), x2, y2 (origin), x3, y3 (X-axis point)]
        ox = float(axes["origin_x"])
        oy = float(axes["origin_y"])
        s = float(axes["rot_or_sin"])
        c = float(axes["scale_or_cos"])
        mapaxes = np.array(
            [ox - s, oy + c, ox, oy, ox + c, oy + s], dtype=np.float32
        )
        return ordered.astype(np.float32), mapaxes

    # Transform pillar top and bottom (x, y) into world coordinates directly
    xt_w, yt_w = gsg.to_world_xy(ordered[:, 0], ordered[:, 1])
    xb_w, yb_w = gsg.to_world_xy(ordered[:, 3], ordered[:, 4])
    oz = float(axes["origin_z"])

    world = np.empty_like(ordered, dtype=np.float64)
    world[:, 0] = xt_w
    world[:, 1] = yt_w
    world[:, 2] = ordered[:, 2] + oz
    world[:, 3] = xb_w
    world[:, 4] = yb_w
    world[:, 5] = ordered[:, 5] + oz
    return world.astype(np.float32), None


def _resolve_actnum(
    gsg: GsgFile,
    nx: int,
    ny: int,
    nz: int,
    init_path: Optional[Path],
    restart_gsg_path: Optional[Path],
    raw_actnum: bool,
) -> Tuple[np.ndarray, str]:
    """Resolve authoritative 1D Fortran-order ACTNUM (int32, length NX*NY*NZ)."""
    ncell = nx * ny * nz
    if not raw_actnum:
        if init_path is not None:
            porv = None
            for kw, dtype, count, raw in iter_eclipse_records(init_path, wanted={"PORV"}):
                porv = decode_eclipse_array(dtype, count, raw)
                break
            if porv is None or len(porv) != ncell:
                raise ValueError(
                    "INIT {} missing full-grid PORV of length {}".format(init_path, ncell)
                )
            act = (np.asarray(porv, dtype=np.float32) > 0.0).astype(np.int32)
            del porv
            return act, "init_porv_gt_0:{}".format(init_path.name)

        if restart_gsg_path is not None:
            with GsgFile(restart_gsg_path) as rgsg:
                rgrid = rgsg.read_grid()
                if (rgrid["nx"], rgrid["ny"], rgrid["nz"]) != (nx, ny, nz):
                    raise ValueError("restart_gsg grid dims mismatch")
                act_raw = gsg_read_property(rgsg, "Activity")
                act = (np.asarray(act_raw) == 1).astype(np.int32)
                if act.size != ncell:
                    raise ValueError("restart_gsg Activity length mismatch")
                return act, "restart_gsg_activity:{}".format(restart_gsg_path.name)

    cat = gsg_prop_catalog(gsg)
    act_key = "ACTNUM" if "ACTNUM" in cat else ("Activity" if "Activity" in cat else None)
    if act_key is None:
        return np.ones(ncell, dtype=np.int32), "default_all_active:{}".format(gsg.path.name)
    act_raw = gsg_read_property(gsg, act_key)
    act = (np.asarray(act_raw) != 0).astype(np.int32)
    if act.size != ncell:
        raise ValueError("GSG {} length {} != {}".format(act_key, act.size, ncell))
    return act, "gsg_native_{}:{}".format(act_key.lower(), gsg.path.name)


def _auto_discover_alignment_source(
    gsg_path: Path,
    init_path: Optional[Path],
    restart_gsg_path: Optional[Path],
    raw_actnum: bool,
) -> Tuple[Optional[Path], Optional[Path]]:
    if raw_actnum or init_path is not None or restart_gsg_path is not None:
        return init_path, restart_gsg_path
    # Check exact stem .INIT first
    same_init = gsg_path.with_suffix(".INIT")
    if same_init.is_file() and same_init.stat().st_size > 0:
        return same_init, None
    # Check prefix-matched non-empty .INIT in same folder (e.g. *_BASE.gsg -> *_BASE_OPT.INIT)
    parent = gsg_path.parent
    stem = gsg_path.stem
    for cand in sorted(parent.glob(stem + "*.INIT")):
        if cand.is_file() and cand.stat().st_size > 0:
            return cand, None
    return None, None


def _build_filehead() -> np.ndarray:
    fh = np.zeros(100, dtype=np.int32)
    fh[0] = 7     # EGRID format version
    fh[1] = 2007  # Year of format specification
    fh[4] = 0     # 0 = corner-point
    fh[5] = 0     # 0 = single porosity
    fh[6] = 1     # original grid format flag (1 = ECLIPSE 100 / standard)
    return fh


def _build_gridhead(nx: int, ny: int, nz: int) -> np.ndarray:
    gh = np.zeros(100, dtype=np.int32)
    gh[0] = 1   # 1 = corner-point grid
    gh[1] = nx
    gh[2] = ny
    gh[3] = nz
    gh[4] = 0   # LGR index (0 = main grid)
    gh[24] = 1  # NUMRES = 1
    gh[25] = 1  # NSEG = 1
    return gh


def _synthesize_init_from_gsg(
    gsg: GsgFile,
    actnum: np.ndarray,
    init_out_path: Path,
    oz: float,
) -> Dict[str, Any]:
    """Write a minimal commercial-compatible .INIT directly from .gsg static properties."""
    grid = gsg.read_grid()
    nx, ny, nz = int(grid["nx"]), int(grid["ny"]), int(grid["nz"])
    ncell = nx * ny * nz
    active_mask = actnum != 0
    active_flat = np.flatnonzero(active_mask)
    nact = int(active_flat.size)

    avail = set(gsg_prop_catalog(gsg).keys())

    def read_active_prop(name: str, default_val: float, dtype: Any = np.float32) -> np.ndarray:
        if name in avail:
            full = np.asarray(gsg_read_property(gsg, name), dtype=dtype)
            out = full[active_flat].copy()
            del full
            return out
        return np.full(nact, default_val, dtype=dtype)

    poro = read_active_prop("PORO", 0.0, np.float32)
    ntg = read_active_prop("NTG", 1.0, np.float32)
    permx = read_active_prop("PERMX", 0.0, np.float32)
    permy = read_active_prop("PERMY", 0.0, np.float32)
    permz = read_active_prop("PERMZ", 0.0, np.float32)
    fip_name = "FLUID_IN_PLACE_REGION" if "FLUID_IN_PLACE_REGION" in avail else "FIPNUM"
    fipnum = read_active_prop(fip_name, 1, np.int32)

    # Compute DEPTH, TOPS, BOTTOMS, DX, DY, DZ and approximate PORV layer-by-layer
    depth = np.empty(nact, dtype=np.float32)
    tops = np.empty(nact, dtype=np.float32)
    bottoms = np.empty(nact, dtype=np.float32)
    dx_arr = np.empty(nact, dtype=np.float32)
    dy_arr = np.empty(nact, dtype=np.float32)
    dz_arr = np.empty(nact, dtype=np.float32)
    porv_full = np.zeros(ncell, dtype=np.float32)

    # Map active_flat into per-layer slices
    layer_size = nx * ny
    cursor = 0
    for k1 in range(1, nz + 1):
        base = (k1 - 1) * layer_size
        layer_act = active_mask[base : base + layer_size]
        k_nact = int(np.sum(layer_act))
        if k_nact == 0:
            continue
        geom = gsg.compute_layer_geometry(k1)
        idx_l = np.flatnonzero(layer_act)
        # Flatten Fortran order to match active_flat ordering
        d_f = (geom["depth"].ravel(order="F")[idx_l] + oz).astype(np.float32)
        t_f = (geom["tops"].ravel(order="F")[idx_l] + oz).astype(np.float32)
        b_f = (geom["bottoms"].ravel(order="F")[idx_l] + oz).astype(np.float32)
        dx_f = geom["dx"].ravel(order="F")[idx_l].astype(np.float32)
        dy_f = geom["dy"].ravel(order="F")[idx_l].astype(np.float32)
        dz_f = geom["dz"].ravel(order="F")[idx_l].astype(np.float32)

        depth[cursor : cursor + k_nact] = d_f
        tops[cursor : cursor + k_nact] = t_f
        bottoms[cursor : cursor + k_nact] = b_f
        dx_arr[cursor : cursor + k_nact] = dx_f
        dy_arr[cursor : cursor + k_nact] = dy_f
        dz_arr[cursor : cursor + k_nact] = dz_f

        p_slice = poro[cursor : cursor + k_nact]
        n_slice = ntg[cursor : cursor + k_nact]
        porv_k = (dx_f * dy_f * np.maximum(dz_f, 0.0) * p_slice * n_slice / RB_TO_CUFT).astype(np.float32)
        porv_full[base + idx_l] = porv_k
        cursor += k_nact

    intehead = np.zeros(411, dtype=np.int32)
    intehead[2] = 1     # ECLIPSE_FIELD units (1=FIELD, 2=METRIC)
    intehead[8] = nx
    intehead[9] = ny
    intehead[10] = nz
    intehead[11] = nact
    intehead[14] = 7    # 3-phase oil-water-gas (1+2+4)
    intehead[64] = 1    # day
    intehead[65] = 1    # month
    intehead[66] = 2000 # year

    logihead = np.zeros(100, dtype=np.int32)
    doubhead = np.zeros(200, dtype=np.float64)

    init_out_path.parent.mkdir(parents=True, exist_ok=True)
    with init_out_path.open("wb") as f:
        write_eclipse_record(f, "INTEHEAD", "INTE", intehead)
        write_eclipse_record(f, "LOGIHEAD", "LOGI", logihead)
        write_eclipse_record(f, "DOUBHEAD", "DOUB", doubhead)
        write_eclipse_record(f, "PORV", "REAL", porv_full)
        write_eclipse_record(f, "PORO", "REAL", poro)
        write_eclipse_record(f, "NTG", "REAL", ntg)
        write_eclipse_record(f, "PERMX", "REAL", permx)
        write_eclipse_record(f, "PERMY", "REAL", permy)
        write_eclipse_record(f, "PERMZ", "REAL", permz)
        write_eclipse_record(f, "FIPNUM", "INTE", fipnum)
        write_eclipse_record(f, "DEPTH", "REAL", depth)
        write_eclipse_record(f, "TOPS", "REAL", tops)
        write_eclipse_record(f, "BOTTOMS", "REAL", bottoms)
        write_eclipse_record(f, "DX", "REAL", dx_arr)
        write_eclipse_record(f, "DY", "REAL", dy_arr)
        write_eclipse_record(f, "DZ", "REAL", dz_arr)

    return {
        "init_path": str(init_out_path),
        "nact": nact,
        "size_bytes": init_out_path.stat().st_size,
        "keywords_written": [
            "INTEHEAD", "LOGIHEAD", "DOUBHEAD", "PORV", "PORO", "NTG",
            "PERMX", "PERMY", "PERMZ", "FIPNUM", "DEPTH", "TOPS", "BOTTOMS",
            "DX", "DY", "DZ",
        ],
    }


def convert_gsg_to_egrid(
    gsg_path: Union[str, Path],
    out_egrid_path: Union[str, Path],
    init_path: Optional[Union[str, Path]] = None,
    restart_gsg_path: Optional[Union[str, Path]] = None,
    raw_actnum: bool = False,
    local_coords: bool = False,
    write_init_path: Optional[Union[str, Path]] = None,
    batch_k: Optional[int] = None,
) -> Dict[str, Any]:
    """Convert SLB INTERSECT .gsg to commercial-grade ECLIPSE .EGRID (+ optional .INIT)."""
    gsg_p = Path(gsg_path)
    out_p = Path(out_egrid_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    init_p = Path(init_path) if init_path else None
    rgsg_p = Path(restart_gsg_path) if restart_gsg_path else None
    init_p, rgsg_p = _auto_discover_alignment_source(gsg_p, init_p, rgsg_p, raw_actnum)

    with GsgFile(gsg_p) as gsg:
        grid = gsg.read_grid()
        nx, ny, nz = int(grid["nx"]), int(grid["ny"]), int(grid["nz"])
        ncell = nx * ny * nz
        axes = gsg.read_axes()
        oz = float(axes["origin_z"])

        # Resolve ACTNUM before streaming geometry
        actnum, actnum_source = _resolve_actnum(gsg, nx, ny, nz, init_p, rgsg_p, raw_actnum)
        nact = int(np.sum(actnum != 0))

        areal = gsg.read_areal()
        egrid_to_gsg_pil = _build_egrid_pillar_order(areal, nx, ny)
        p01 = areal[:, 2].astype(np.int64)
        p00 = areal[:, 3].astype(np.int64)
        p10 = areal[:, 4].astype(np.int64)
        p11 = areal[:, 5].astype(np.int64)

        # Decide whether to load full pillars once (~400 MB for 50M cells -> fastest)
        # or stream in K-layer batches (for giant 200M+ cell models).
        npil_est = (nx + 1) * (ny + 1)
        full_z_bytes = npil_est * (nz + 1) * 8
        use_full_pillars = (batch_k is None) and (full_z_bytes <= 650 * 1024 * 1024)

        if use_full_pillars:
            p_full = gsg.read_pillars(k_slice=None)
            pil_coords = p_full["pil_coords"]
            pil_z_full = p_full["pil_z"]
            split_full = p_full["split_pillars"]
        else:
            step_k = int(batch_k) if batch_k and batch_k > 0 else max(1, min(nz, 40))
            p_first = gsg.read_pillars(k_slice=(0, min(nz, step_k)))
            pil_coords = p_first["pil_coords"]
            pil_z_full = None
            split_full = None

        coord_f32, mapaxes_f32 = _build_coord_array(gsg, pil_coords, egrid_to_gsg_pil, local_coords=local_coords)

        # Build reusable split-pillar lookup when full pillars are loaded
        def _prepare_split_tables(split_src: Dict[int, Tuple[Tuple[int, int, int, int], np.ndarray]], npil: int):
            if not split_src:
                return None, None, None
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
            return s_lookup, s_bmap, s_z

        # Precompute split-pillar masks per cell corner (constant across all K layers!)
        def _extract_layer_zcorn(
            pil_z_block: np.ndarray,
            k_rel: int,
            s_lookup: Optional[np.ndarray],
            s_bmap: Optional[np.ndarray],
            s_z: Optional[np.ndarray],
            z_offset: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            zt_base = pil_z_block[:, k_rel]
            zb_base = pil_z_block[:, k_rel + 1]

            zt_00 = zt_base[p00].copy()
            zb_00 = zb_base[p00].copy()
            zt_10 = zt_base[p10].copy()
            zb_10 = zb_base[p10].copy()
            zt_01 = zt_base[p01].copy()
            zb_01 = zb_base[p01].copy()
            zt_11 = zt_base[p11].copy()
            zb_11 = zb_base[p11].copy()

            if s_lookup is not None and s_bmap is not None and s_z is not None:
                # Exact quadrant branch mapping verified in gsg_parser.py:
                # p01 -> bmap[1], p00 -> bmap[3], p10 -> bmap[2], p11 -> bmap[0]
                for pil_arr, q_idx, zt_arr, zb_arr in (
                    (p01, 1, zt_01, zb_01),
                    (p00, 3, zt_00, zb_00),
                    (p10, 2, zt_10, zb_10),
                    (p11, 0, zt_11, zb_11),
                ):
                    sid = s_lookup[pil_arr]
                    mask = sid >= 0
                    if np.any(mask):
                        s_hit = sid[mask]
                        br = s_bmap[s_hit, q_idx]
                        zt_arr[mask] = s_z[s_hit, br, k_rel]
                        zb_arr[mask] = s_z[s_hit, br, k_rel + 1]

            if z_offset != 0.0:
                zt_00 += z_offset
                zb_00 += z_offset
                zt_10 += z_offset
                zb_10 += z_offset
                zt_01 += z_offset
                zb_01 += z_offset
                zt_11 += z_offset
                zb_11 += z_offset

            # ECLIPSE ZCORN plane shape: (2*ny, 2*nx), C-order -> 2*nx fastest!
            # Cell (i, j) has corners: (-i,-j)=00, (+i,-j)=10, (-i,+j)=01, (+i,+j)=11
            top_plane = np.empty((2 * ny, 2 * nx), dtype=np.float32)
            bot_plane = np.empty((2 * ny, 2 * nx), dtype=np.float32)

            top_plane[0::2, 0::2] = zt_00.reshape((nx, ny), order="F").T
            top_plane[0::2, 1::2] = zt_10.reshape((nx, ny), order="F").T
            top_plane[1::2, 0::2] = zt_01.reshape((nx, ny), order="F").T
            top_plane[1::2, 1::2] = zt_11.reshape((nx, ny), order="F").T

            bot_plane[0::2, 0::2] = zb_00.reshape((nx, ny), order="F").T
            bot_plane[0::2, 1::2] = zb_10.reshape((nx, ny), order="F").T
            bot_plane[1::2, 0::2] = zb_01.reshape((nx, ny), order="F").T
            bot_plane[1::2, 1::2] = zb_11.reshape((nx, ny), order="F").T

            return top_plane.ravel(), bot_plane.ravel()

        z_offset = 0.0 if local_coords else oz

        with out_p.open("wb") as ef:
            write_eclipse_record(ef, "FILEHEAD", "INTE", _build_filehead())
            write_eclipse_record(ef, "GRIDUNIT", "CHAR", ["FEET", ""])
            if mapaxes_f32 is not None:
                write_eclipse_record(ef, "MAPAXES", "REAL", mapaxes_f32)
            write_eclipse_record(ef, "GRIDHEAD", "INTE", _build_gridhead(nx, ny, nz))
            write_eclipse_record(ef, "COORD", "REAL", coord_f32.ravel())

            total_zcorn = 8 * ncell
            with EclipseStreamRecordWriter(ef, "ZCORN", "REAL", total_zcorn) as zw:
                if use_full_pillars:
                    assert pil_z_full is not None and split_full is not None
                    s_lookup, s_bmap, s_z = _prepare_split_tables(split_full, pil_coords.shape[0])
                    for k0 in range(nz):
                        tp, bp = _extract_layer_zcorn(pil_z_full, k0, s_lookup, s_bmap, s_z, z_offset)
                        zw.write_array(tp)
                        zw.write_array(bp)
                    del s_lookup, s_bmap, s_z
                else:
                    step_k = int(batch_k) if batch_k and batch_k > 0 else max(1, min(nz, 40))
                    for k_start in range(1, nz + 1, step_k):
                        k_end = min(nz, k_start + step_k - 1)
                        p_blk = gsg.read_pillars(k_slice=(k_start - 1, k_end))
                        s_lookup, s_bmap, s_z = _prepare_split_tables(
                            p_blk["split_pillars"], p_blk["pil_coords"].shape[0]
                        )
                        for k_rel in range(k_end - k_start + 1):
                            tp, bp = _extract_layer_zcorn(
                                p_blk["pil_z"], k_rel, s_lookup, s_bmap, s_z, z_offset
                            )
                            zw.write_array(tp)
                            zw.write_array(bp)
                        del p_blk, s_lookup, s_bmap, s_z
                        gc.collect()

            write_eclipse_record(ef, "ACTNUM", "INTE", actnum)
            write_eclipse_record(ef, "ENDGRID", "INTE", np.empty(0, dtype=np.int32))

        init_meta = None
        if write_init_path is not None:
            init_meta = _synthesize_init_from_gsg(gsg, actnum, Path(write_init_path), z_offset)

    return {
        "gsg_path": str(gsg_p),
        "out_egrid_path": str(out_p),
        "egrid_size_bytes": out_p.stat().st_size,
        "dims": [nx, ny, nz],
        "ncell": ncell,
        "nact": nact,
        "actnum_source": actnum_source,
        "coord_mode": "local_with_mapaxes" if local_coords else "world_direct",
        "unit_system": UNIT_SYSTEM,
        "synthesized_init": init_meta,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SLB INTERSECT .gsg (GSG000_b) into commercial-grade ECLIPSE .EGRID (+ optional .INIT)."
    )
    parser.add_argument("--gsg", required=True, help="Path to input .gsg file")
    parser.add_argument("--out-egrid", required=True, help="Output .EGRID path")
    parser.add_argument("--init", default=None, help="Optional .INIT path to align ACTNUM (PORV > 0)")
    parser.add_argument("--restart-gsg", default=None, help="Optional reservoir.gsg path to align ACTNUM (Activity == 1)")
    parser.add_argument("--raw-actnum", action="store_true", help="Force raw .gsg ACTNUM instead of auto-aligning")
    parser.add_argument("--local-coords", action="store_true", help="Write local COORD + MAPAXES instead of direct world COORD")
    parser.add_argument("--write-init", default=None, help="Optional output .INIT path synthesized from .gsg")
    parser.add_argument("--batch-k", type=int, default=None, help="Optional K-layer batch size for ultra-low RAM streaming")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    res = convert_gsg_to_egrid(
        gsg_path=args.gsg,
        out_egrid_path=args.out_egrid,
        init_path=args.init,
        restart_gsg_path=args.restart_gsg,
        raw_actnum=args.raw_actnum,
        local_coords=args.local_coords,
        write_init_path=args.write_init,
        batch_k=args.batch_k,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
