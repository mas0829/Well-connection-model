#!/usr/bin/env python3
"""Module 3: Extract 2D (NX, NY) layer slices (static + dynamic + X/Y coordinates).

Strictly Python 3.7.0 compatible and memory-safe (< 900 MB peak RAM):
- Mode 1 (Standard Combined Mode): --init or --grid-index + optional --restart <.X####>
  + optional --gsg for real-world X/Y coordinates.
  Streams .INIT and .X#### records via ecl_common.iter_eclipse_records and
  slices target K layers immediately so full 3D arrays are never accumulated.
- Mode 2 (INIT-Free Direct .gsg Mode): --gsg only, or --gsg + --restart-gsg <reservoir.gsg>.
  Reads geometry and static properties directly from geom_and_props.gsg.
  When --restart-gsg is supplied, uses reservoir.gsg PROP Activity == 1 as the
  authoritative active-cell mask for b"ca  " dynamic arrays (never geom_and_props.gsg ACTNUM).
- Fail-fast rule: --restart <.X####> WITHOUT --init and WITHOUT --grid-index raises ValueError.

Outputs per layer K in --out-dir:
- <tag>_layer_K<K>_slice.csv
- <tag>_layer_K<K>_slice.npz
"""

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ecl_common import UNIT_SYSTEM, iter_eclipse_records, decode_eclipse_array, setup_conda_env
from gsg_parser import GsgFile

setup_conda_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


RB_TO_CUFT = 5.614583333333333

CSV_COLUMNS = [
    "i",
    "j",
    "k",
    "cellid",
    "is_active",
    "x_local_ft",
    "y_local_ft",
    "x_world_ft",
    "y_world_ft",
    "tops_ft",
    "bottoms_ft",
    "depth_ft",
    "dx_ft",
    "dy_ft",
    "dz_ft",
    "poro",
    "permx_md",
    "permy_md",
    "permz_md",
    "ntg",
    "porv_rb",
    "fipnum",
    "pressure_psi",
    "soil_frac",
    "swat_frac",
    "sgas_frac",
    "unit_system",
]


def _parse_k_list(raw_k: str) -> List[int]:
    parts = [p.strip() for p in raw_k.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --k specification: {!r}".format(raw_k))
    ks: List[int] = []
    for p in parts:
        val = int(p)
        if val < 1:
            raise ValueError("Layer index K must be >= 1, got {}".format(val))
        if val not in ks:
            ks.append(val)
    return ks


def _derive_default_tag(
    gsg_path: Optional[Path],
    init_path: Optional[Path],
    restart_path: Optional[Path],
    restart_gsg_path: Optional[Path],
    grid_index_path: Optional[Path],
) -> str:
    if restart_path is not None:
        step = restart_path.suffix.lstrip(".")
        return "{}_{}".format(restart_path.stem, step) if step else restart_path.stem
    if restart_gsg_path is not None:
        if gsg_path is not None:
            return "{}_gsg_direct".format(gsg_path.stem)
        return "restart_gsg_direct"
    if init_path is not None:
        return init_path.stem
    if grid_index_path is not None:
        return grid_index_path.stem
    assert gsg_path is not None
    return "{}_gsg_direct".format(gsg_path.stem)


def _format_intehead_date(intehead: np.ndarray) -> Optional[str]:
    if len(intehead) >= 67:
        d, m, y = int(intehead[64]), int(intehead[65]), int(intehead[66])
        if y > 0 and 1 <= m <= 12 and 1 <= d <= 31:
            return "{:04d}-{:02d}-{:02d}".format(y, m, d)
    return None


def _build_empty_layer_dict(nx: int, ny: int, k: int) -> Dict[str, Any]:
    return {
        "nx": nx,
        "ny": ny,
        "k": k,
        "cellid": np.zeros((nx, ny), dtype=np.int32),
        "is_active": np.zeros((nx, ny), dtype=np.int32),
        "x_local_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "y_local_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "x_world_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "y_world_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "tops_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "bottoms_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "depth_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "dx_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "dy_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "dz_ft": np.full((nx, ny), np.nan, dtype=np.float64),
        "poro": np.full((nx, ny), np.nan, dtype=np.float64),
        "permx_md": np.full((nx, ny), np.nan, dtype=np.float64),
        "permy_md": np.full((nx, ny), np.nan, dtype=np.float64),
        "permz_md": np.full((nx, ny), np.nan, dtype=np.float64),
        "ntg": np.full((nx, ny), np.nan, dtype=np.float64),
        "porv_rb": np.full((nx, ny), np.nan, dtype=np.float64),
        "fipnum": np.zeros((nx, ny), dtype=np.int32),
        "pressure_psi": np.full((nx, ny), np.nan, dtype=np.float64),
        "soil_frac": np.full((nx, ny), np.nan, dtype=np.float64),
        "swat_frac": np.full((nx, ny), np.nan, dtype=np.float64),
        "sgas_frac": np.full((nx, ny), np.nan, dtype=np.float64),
    }


def _extract_mode1_standard(
    k_list: Sequence[int],
    init_path: Optional[Path],
    grid_index_path: Optional[Path],
    restart_path: Optional[Path],
    restart_gsg_path: Optional[Path],
    gsg_path: Optional[Path],
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """Standard Mode: .INIT / .npz active index + .X#### (or restart_gsg) + optional .gsg X/Y."""
    init_date: Optional[str] = None
    nx = ny = nz = nact = 0
    cellid: Optional[np.ndarray] = None
    porv_from_npz: Optional[np.ndarray] = None

    if grid_index_path is not None:
        with np.load(str(grid_index_path)) as gz:
            nx = int(gz["nx"])
            ny = int(gz["ny"])
            nz = int(gz["nz"])
            nact = int(gz["nact"])
            cellid = np.asarray(gz["cellid"], dtype=np.int32)
            if "porv" in gz:
                porv_from_npz = np.asarray(gz["porv"], dtype=np.float32)

    if init_path is not None:
        init_head: Dict[str, Any] = {}
        for kw, dtype, count, raw in iter_eclipse_records(init_path, wanted={"INTEHEAD", "CELLID"}):
            init_head[kw] = decode_eclipse_array(dtype, count, raw)
            if "INTEHEAD" in init_head and "CELLID" in init_head:
                break
        if "INTEHEAD" not in init_head or "CELLID" not in init_head:
            raise ValueError("Missing INTEHEAD or CELLID in {}".format(init_path))
        ih = np.asarray(init_head["INTEHEAD"], dtype=np.int32)
        ix, iy, iz, inact = int(ih[8]), int(ih[9]), int(ih[10]), int(ih[11])
        init_cid = np.asarray(init_head["CELLID"], dtype=np.int32)
        init_date = _format_intehead_date(ih)
        if cellid is not None:
            if (ix, iy, iz, inact) != (nx, ny, nz, nact) or not np.array_equal(init_cid, cellid):
                raise ValueError("grid_index.npz does not match {}".format(init_path))
        else:
            nx, ny, nz, nact = ix, iy, iz, inact
            cellid = init_cid
        del init_head

    assert cellid is not None
    for k in k_list:
        if k < 1 or k > nz:
            raise ValueError("Layer K={} out of range [1, {}]".format(k, nz))

    nxy = nx * ny
    layer_slices: Dict[int, Dict[str, Any]] = {}
    layer_spans: Dict[int, Tuple[int, int, np.ndarray, np.ndarray]] = {}

    for k in k_list:
        k0 = k - 1
        lo = k0 * nxy + 1
        hi = (k0 + 1) * nxy
        s_idx = int(np.searchsorted(cellid, lo, side="left"))
        e_idx = int(np.searchsorted(cellid, hi, side="right"))
        rel = cellid[s_idx:e_idx] - lo
        i0 = (rel % nx).astype(np.int32)
        j0 = (rel // nx).astype(np.int32)
        layer_spans[k] = (s_idx, e_idx, i0, j0)

        d = _build_empty_layer_dict(nx, ny, k)
        d["cellid"][i0, j0] = cellid[s_idx:e_idx]
        d["is_active"][i0, j0] = 1
        if porv_from_npz is not None and len(porv_from_npz) == nact:
            d["porv_rb"][i0, j0] = porv_from_npz[s_idx:e_idx].astype(np.float64)
        layer_slices[k] = d

    del porv_from_npz
    gc.collect()

    # Optional GSG geometry (populates X/Y coordinates + fallback geometry for inactive cells)
    gsg_rel: Optional[str] = None
    gsg_axes_origin: Optional[List[float]] = None
    if gsg_path is not None:
        with GsgFile(gsg_path) as gsg:
            ghdr = gsg.read_header()
            ggrid = gsg.read_grid()
            gaxes = gsg.read_axes()
            gsg_rel = ghdr["rel"]
            gsg_axes_origin = [float(gaxes["origin_x"]), float(gaxes["origin_y"])]
            if (ggrid["nx"], ggrid["ny"], ggrid["nz"]) != (nx, ny, nz):
                raise ValueError(
                    "GSG dims {} != INIT dims {}".format(
                        (ggrid["nx"], ggrid["ny"], ggrid["nz"]), (nx, ny, nz)
                    )
                )
            for k in k_list:
                geom = gsg.compute_layer_geometry(k)
                d = layer_slices[k]
                d["x_local_ft"] = geom["x_local"].astype(np.float64)
                d["y_local_ft"] = geom["y_local"].astype(np.float64)
                d["x_world_ft"] = geom["x_world"].astype(np.float64)
                d["y_world_ft"] = geom["y_world"].astype(np.float64)
                d["tops_ft"] = geom["tops"].astype(np.float64)
                d["bottoms_ft"] = geom["bottoms"].astype(np.float64)
                d["depth_ft"] = geom["depth"].astype(np.float64)
                d["dx_ft"] = geom["dx"].astype(np.float64)
                d["dy_ft"] = geom["dy"].astype(np.float64)
                d["dz_ft"] = geom["dz"].astype(np.float64)

    # Stream static arrays from .INIT one record at a time
    init_col_map = {
        "PORO": "poro",
        "PERMX": "permx_md",
        "PERMY": "permy_md",
        "PERMZ": "permz_md",
        "NTG": "ntg",
        "PORV": "porv_rb",
        "DEPTH": "depth_ft",
        "TOPS": "tops_ft",
        "BOTTOMS": "bottoms_ft",
        "DX": "dx_ft",
        "DY": "dy_ft",
        "DZ": "dz_ft",
        "FIPNUM": "fipnum",
    }
    init_props_loaded: List[str] = []
    if init_path is not None:
        total_cells = nx * ny * nz
        for kw, dtype, count, raw in iter_eclipse_records(init_path, wanted=set(init_col_map.keys())):
            arr = decode_eclipse_array(dtype, count, raw)
            del raw
            col = init_col_map[kw]
            if not isinstance(arr, np.ndarray):
                continue
            if kw == "PORV" and len(arr) == total_cells:
                for k in k_list:
                    s_idx, e_idx, i0, j0 = layer_spans[k]
                    cid_slice = cellid[s_idx:e_idx] - 1
                    layer_slices[k][col][i0, j0] = arr[cid_slice].astype(np.float64)
            elif len(arr) == nact:
                for k in k_list:
                    s_idx, e_idx, i0, j0 = layer_spans[k]
                    if col == "fipnum":
                        layer_slices[k][col][i0, j0] = arr[s_idx:e_idx].astype(np.int32)
                    else:
                        layer_slices[k][col][i0, j0] = arr[s_idx:e_idx].astype(np.float64)
            init_props_loaded.append(kw)
            del arr
            gc.collect()

    # Stream dynamic arrays from .X#### (or reservoir.gsg if passed)
    restart_date: Optional[str] = None
    restart_time_days: Optional[float] = None
    dyn_props_loaded: List[str] = []

    if restart_path is not None:
        rst_col_map = {
            "PRESSURE": "pressure_psi",
            "SOIL": "soil_frac",
            "SWAT": "swat_frac",
            "SGAS": "sgas_frac",
        }
        wanted_rst = {"INTEHEAD", "DOUBHEAD"} | set(rst_col_map.keys())
        for kw, dtype, count, raw in iter_eclipse_records(restart_path, wanted=wanted_rst):
            arr = decode_eclipse_array(dtype, count, raw)
            del raw
            if kw == "INTEHEAD":
                ih = np.asarray(arr, dtype=np.int32)
                rdims = (int(ih[8]), int(ih[9]), int(ih[10]), int(ih[11]))
                if rdims != (nx, ny, nz, nact):
                    raise ValueError(
                        "Restart {} dims/nact {} != INIT {}".format(restart_path, rdims, (nx, ny, nz, nact))
                    )
                restart_date = _format_intehead_date(ih)
            elif kw == "DOUBHEAD":
                dh = np.asarray(arr, dtype=np.float64)
                if len(dh) > 0:
                    restart_time_days = float(dh[0])
            elif kw in rst_col_map and isinstance(arr, np.ndarray) and len(arr) == nact:
                col = rst_col_map[kw]
                for k in k_list:
                    s_idx, e_idx, i0, j0 = layer_spans[k]
                    layer_slices[k][col][i0, j0] = arr[s_idx:e_idx].astype(np.float64)
                dyn_props_loaded.append(kw)
            del arr
            gc.collect()
    elif restart_gsg_path is not None:
        with GsgFile(restart_gsg_path) as rst:
            rgrid = rst.read_grid()
            if (rgrid["nx"], rgrid["ny"], rgrid["nz"]) != (nx, ny, nz):
                raise ValueError("Restart GSG dims do not match INIT dims")
            act = rst.read_prop("Activity")
            rst_cid = (np.nonzero(act == 1)[0] + 1).astype(np.int32)
            del act
            if not np.array_equal(rst_cid, cellid):
                raise ValueError("Restart GSG Activity==1 cells do not match INIT CELLID")
            del rst_cid
            gc.collect()
            for gname, col in (
                ("PRESSURE", "pressure_psi"),
                ("OIL_SATURATION", "soil_frac"),
                ("WATER_SATURATION", "swat_frac"),
                ("GAS_SATURATION", "sgas_frac"),
            ):
                arr = rst.read_prop(gname)
                for k in k_list:
                    s_idx, e_idx, i0, j0 = layer_spans[k]
                    layer_slices[k][col][i0, j0] = arr[s_idx:e_idx].astype(np.float64)
                dyn_props_loaded.append(gname)
                del arr
                gc.collect()

    meta: Dict[str, Any] = {
        "mode": "standard_combined",
        "unit_system": UNIT_SYSTEM,
        "dims": [nx, ny, nz],
        "nact_total": nact,
        "init_path": str(init_path) if init_path is not None else None,
        "init_date": init_date,
        "grid_index_path": str(grid_index_path) if grid_index_path is not None else None,
        "restart_path": str(restart_path) if restart_path is not None else None,
        "restart_gsg_path": str(restart_gsg_path) if restart_gsg_path is not None else None,
        "restart_date": restart_date,
        "restart_time_days": restart_time_days,
        "gsg_path": str(gsg_path) if gsg_path is not None else None,
        "gsg_rel": gsg_rel,
        "gsg_axes_origin_xy": gsg_axes_origin,
        "geometry_xy_source": "gsg" if gsg_path is not None else "none",
        "static_props_source": "init" if init_path is not None else "grid_index_only",
        "active_mask_source": "init_cellid" if init_path is not None else "grid_index_cellid",
        "init_props_loaded": sorted(init_props_loaded),
        "dynamic_props_loaded": sorted(dyn_props_loaded),
    }
    return layer_slices, meta


def _find_gsg_section_name(
    secs: List[Dict[str, Any]], sec_kind: str, candidates: Sequence[str]
) -> Optional[str]:
    avail = {s.get("prop_name") for s in secs if s["name"] == sec_kind and s.get("prop_name")}
    for cand in candidates:
        if cand in avail:
            return cand
    return None


def _read_gsg_layer_prop_map(
    gsg: GsgFile,
    sec_kind: str,
    prop_name: str,
    k_list: Sequence[int],
    nx: int,
    ny: int,
    nz: int,
) -> Dict[int, np.ndarray]:
    """Read a GSG PROP/PARTIALPROP once and extract 2D (nx, ny) arrays for k_list."""
    out: Dict[int, np.ndarray] = {}
    if len(k_list) == 1 and sec_kind == "PARTIALPROP":
        arr, box = gsg.read_partialprop_with_box(prop_name, k_1based=k_list[0])
        if box == (1, nx, 1, ny, 1, nz):
            out[k_list[0]] = arr
            return out
        # Sub-box fallback
        i1, i2, j1, j2, _k1, _k2 = box
        full = np.full((nx, ny), np.nan, dtype=np.float64)
        full[i1 - 1 : i2, j1 - 1 : j2] = arr
        out[k_list[0]] = full
        return out

    if sec_kind == "PARTIALPROP":
        full_arr, box = gsg.read_partialprop_with_box(prop_name, k_1based=None)
        i1, i2, j1, j2, k1, k2 = box
        bx, by = i2 - i1 + 1, j2 - j1 + 1
        nxy_b = bx * by
        for k in k_list:
            if k1 <= k <= k2:
                k_rel = k - k1
                slc = full_arr[k_rel * nxy_b : (k_rel + 1) * nxy_b].reshape((bx, by), order="F")
                if box == (1, nx, 1, ny, 1, nz):
                    out[k] = slc.copy()
                else:
                    buf = np.zeros((nx, ny), dtype=full_arr.dtype)
                    buf[i1 - 1 : i2, j1 - 1 : j2] = slc
                    out[k] = buf
        del full_arr
        gc.collect()
        return out

    # PROP (tag=1 or tag=0 b"c   ")
    for k in k_list:
        out[k] = gsg.read_prop(prop_name, k_1based=k)
    return out


def _extract_mode2_gsg_direct(
    k_list: Sequence[int],
    gsg_path: Path,
    restart_gsg_path: Optional[Path],
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """INIT-Free Mode: geometry & static props from .gsg + optional dynamic from reservoir.gsg."""
    with GsgFile(gsg_path) as gsg:
        ghdr = gsg.read_header()
        ggrid = gsg.read_grid()
        gaxes = gsg.read_axes()
        secs = gsg.list_sections()
        nx, ny, nz = int(ggrid["nx"]), int(ggrid["ny"]), int(ggrid["nz"])
        for k in k_list:
            if k < 1 or k > nz:
                raise ValueError("Layer K={} out of range [1, {}]".format(k, nz))

        nxy = nx * ny
        layer_slices: Dict[int, Dict[str, Any]] = {}
        for k in k_list:
            d = _build_empty_layer_dict(nx, ny, k)
            geom = gsg.compute_layer_geometry(k)
            d["x_local_ft"] = geom["x_local"].astype(np.float64)
            d["y_local_ft"] = geom["y_local"].astype(np.float64)
            d["x_world_ft"] = geom["x_world"].astype(np.float64)
            d["y_world_ft"] = geom["y_world"].astype(np.float64)
            d["tops_ft"] = geom["tops"].astype(np.float64)
            d["bottoms_ft"] = geom["bottoms"].astype(np.float64)
            d["depth_ft"] = geom["depth"].astype(np.float64)
            d["dx_ft"] = geom["dx"].astype(np.float64)
            d["dy_ft"] = geom["dy"].astype(np.float64)
            d["dz_ft"] = geom["dz"].astype(np.float64)
            layer_slices[k] = d

        # Static active mask from geom_and_props.gsg
        gsg_act_layers: Optional[Dict[int, np.ndarray]] = None
        act_pp = _find_gsg_section_name(secs, "PARTIALPROP", ("ACTNUM",))
        if act_pp is not None:
            gsg_act_layers = _read_gsg_layer_prop_map(gsg, "PARTIALPROP", act_pp, k_list, nx, ny, nz)
        else:
            act_p = _find_gsg_section_name(secs, "PROP", ("Activity",))
            if act_p is not None:
                gsg_act_layers = _read_gsg_layer_prop_map(gsg, "PROP", act_p, k_list, nx, ny, nz)

        # Static properties
        gsg_props_loaded: List[str] = []
        static_2d: Dict[str, Dict[int, np.ndarray]] = {}
        prop_specs = (
            ("poro", ("PORO", "POROSITY")),
            ("permx_md", ("PERMX", "PERM_I")),
            ("permy_md", ("PERMY", "PERM_J")),
            ("permz_md", ("PERMZ", "PERM_K")),
            ("fipnum", ("FIPNUM", "FLUID_IN_PLACE_REGION")),
            ("multpv", ("MULTPV",)),
            ("ntg", ("NTG",)),
        )
        for col, candidates in prop_specs:
            pname = _find_gsg_section_name(secs, "PARTIALPROP", candidates)
            if pname is not None:
                static_2d[col] = _read_gsg_layer_prop_map(gsg, "PARTIALPROP", pname, k_list, nx, ny, nz)
                gsg_props_loaded.append(pname)

    # Determine authoritative active mask per layer
    rst_spans: Dict[int, Tuple[int, int, np.ndarray]] = {}
    rst_nact: Optional[int] = None
    rst_rel: Optional[str] = None
    dyn_props_loaded: List[str] = []

    if restart_gsg_path is not None:
        with GsgFile(restart_gsg_path) as rst:
            rhdr = rst.read_header()
            rgrid = rst.read_grid()
            rsecs = rst.list_sections()
            rst_rel = rhdr["rel"]
            if (int(rgrid["nx"]), int(rgrid["ny"]), int(rgrid["nz"])) != (nx, ny, nz):
                raise ValueError(
                    "Restart GSG dims {} != geom GSG dims {}".format(
                        (rgrid["nx"], rgrid["ny"], rgrid["nz"]), (nx, ny, nz)
                    )
                )
            # CRITICAL: use reservoir.gsg PROP Activity == 1 as active-cell mask for b"ca  " arrays
            activity = rst.read_prop("Activity")
            rst_nact = int(np.count_nonzero(activity == 1))
            for k in k_list:
                k0 = k - 1
                act_1d = activity[k0 * nxy : (k0 + 1) * nxy] == 1
                start_pos = int(np.count_nonzero(activity[: k0 * nxy] == 1))
                end_pos = start_pos + int(np.count_nonzero(act_1d))
                rst_spans[k] = (start_pos, end_pos, act_1d)
                layer_slices[k]["is_active"] = act_1d.reshape((nx, ny), order="F").astype(np.int32)
            del activity
            gc.collect()

            avail_rst_props = {s.get("prop_name") for s in rsecs if s["name"] == "PROP"}
            for gname, col in (
                ("PRESSURE", "pressure_psi"),
                ("OIL_SATURATION", "soil_frac"),
                ("WATER_SATURATION", "swat_frac"),
                ("GAS_SATURATION", "sgas_frac"),
            ):
                if gname not in avail_rst_props:
                    continue
                arr = rst.read_prop(gname)
                if len(arr) != rst_nact:
                    raise ValueError(
                        "Restart GSG PROP {!r} length {} != Activity==1 count {}".format(
                            gname, len(arr), rst_nact
                        )
                    )
                for k in k_list:
                    start_pos, end_pos, act_1d = rst_spans[k]
                    buf_1d = np.full(nxy, np.nan, dtype=np.float64)
                    buf_1d[act_1d] = arr[start_pos:end_pos].astype(np.float64)
                    layer_slices[k][col] = buf_1d.reshape((nx, ny), order="F")
                dyn_props_loaded.append(gname)
                del arr
                gc.collect()
        active_mask_source = "restart_gsg_Activity"
    else:
        for k in k_list:
            if gsg_act_layers is not None and k in gsg_act_layers:
                layer_slices[k]["is_active"] = (gsg_act_layers[k] == 1).astype(np.int32)
            else:
                layer_slices[k]["is_active"] = np.ones((nx, ny), dtype=np.int32)
        active_mask_source = "gsg_ACTNUM" if gsg_act_layers is not None else "assumed_all_active"

    has_poro = "poro" in static_2d
    has_multpv = "multpv" in static_2d
    has_ntg = "ntg" in static_2d

    ii_grid, jj_grid = np.meshgrid(
        np.arange(1, nx + 1, dtype=np.int32),
        np.arange(1, ny + 1, dtype=np.int32),
        indexing="ij",
    )

    for k in k_list:
        d = layer_slices[k]
        act_mask = d["is_active"] == 1
        lin_1based = ii_grid + nx * (jj_grid - 1) + nx * ny * (k - 1)
        d["cellid"] = np.where(act_mask, lin_1based, 0).astype(np.int32)

        for col in ("poro", "permx_md", "permy_md", "permz_md"):
            if col in static_2d and k in static_2d[col]:
                vals = static_2d[col][k].astype(np.float64)
                d[col] = np.where(act_mask, vals, np.nan)

        if "fipnum" in static_2d and k in static_2d["fipnum"]:
            d["fipnum"] = np.where(act_mask, static_2d["fipnum"][k].astype(np.int32), 0).astype(np.int32)

        if has_ntg and k in static_2d["ntg"]:
            d["ntg"] = np.where(act_mask, static_2d["ntg"][k].astype(np.float64), np.nan)
        else:
            d["ntg"] = np.where(act_mask, 1.0, np.nan)

        if has_poro and k in static_2d["poro"]:
            multpv_arr = (
                static_2d["multpv"][k].astype(np.float64)
                if (has_multpv and k in static_2d["multpv"])
                else 1.0
            )
            porv_calc = (
                d["dx_ft"] * d["dy_ft"] * d["dz_ft"] * d["poro"] * d["ntg"] * multpv_arr / RB_TO_CUFT
            )
            d["porv_rb"] = np.where(act_mask, porv_calc, np.nan)

    ntg_source = "gsg_PARTIALPROP_NTG" if has_ntg else "default_1.0_init_free"
    if has_poro:
        porv_source = (
            "computed_dx_dy_dz_poro_multpv_over_5.614583"
            if has_multpv
            else "computed_dx_dy_dz_poro_over_5.614583_no_multpv"
        )
    else:
        porv_source = "missing_poro_nan"

    meta: Dict[str, Any] = {
        "mode": "gsg_direct_init_free",
        "unit_system": UNIT_SYSTEM,
        "dims": [nx, ny, nz],
        "nact_total": rst_nact,
        "gsg_path": str(gsg_path),
        "gsg_rel": ghdr["rel"],
        "gsg_axes_origin_xy": [float(gaxes["origin_x"]), float(gaxes["origin_y"])],
        "restart_gsg_path": str(restart_gsg_path) if restart_gsg_path is not None else None,
        "restart_gsg_rel": rst_rel,
        "geometry_xy_source": "gsg",
        "static_props_source": "gsg_partialprop",
        "active_mask_source": active_mask_source,
        "ntg_source": ntg_source,
        "porv_source": porv_source,
        "multpv_present": has_multpv,
        "gsg_props_loaded": sorted(gsg_props_loaded),
        "dynamic_props_loaded": sorted(dyn_props_loaded),
    }
    return layer_slices, meta


def _write_layer_outputs(
    out_dir: Path, tag: str, layer_data: Dict[str, Any], base_meta: Dict[str, Any]
) -> Dict[str, Any]:
    nx = int(layer_data["nx"])
    ny = int(layer_data["ny"])
    k = int(layer_data["k"])

    ii_2d, jj_2d = np.meshgrid(
        np.arange(1, nx + 1, dtype=np.int32),
        np.arange(1, ny + 1, dtype=np.int32),
        indexing="ij",
    )
    kk_2d = np.full((nx, ny), k, dtype=np.int32)

    flat_data: Dict[str, Any] = {
        "i": ii_2d.ravel(order="F"),
        "j": jj_2d.ravel(order="F"),
        "k": kk_2d.ravel(order="F"),
        "cellid": layer_data["cellid"].ravel(order="F"),
        "is_active": layer_data["is_active"].ravel(order="F"),
        "x_local_ft": layer_data["x_local_ft"].ravel(order="F"),
        "y_local_ft": layer_data["y_local_ft"].ravel(order="F"),
        "x_world_ft": layer_data["x_world_ft"].ravel(order="F"),
        "y_world_ft": layer_data["y_world_ft"].ravel(order="F"),
        "tops_ft": layer_data["tops_ft"].ravel(order="F"),
        "bottoms_ft": layer_data["bottoms_ft"].ravel(order="F"),
        "depth_ft": layer_data["depth_ft"].ravel(order="F"),
        "dx_ft": layer_data["dx_ft"].ravel(order="F"),
        "dy_ft": layer_data["dy_ft"].ravel(order="F"),
        "dz_ft": layer_data["dz_ft"].ravel(order="F"),
        "poro": layer_data["poro"].ravel(order="F"),
        "permx_md": layer_data["permx_md"].ravel(order="F"),
        "permy_md": layer_data["permy_md"].ravel(order="F"),
        "permz_md": layer_data["permz_md"].ravel(order="F"),
        "ntg": layer_data["ntg"].ravel(order="F"),
        "porv_rb": layer_data["porv_rb"].ravel(order="F"),
        "fipnum": layer_data["fipnum"].ravel(order="F"),
        "pressure_psi": layer_data["pressure_psi"].ravel(order="F"),
        "soil_frac": layer_data["soil_frac"].ravel(order="F"),
        "swat_frac": layer_data["swat_frac"].ravel(order="F"),
        "sgas_frac": layer_data["sgas_frac"].ravel(order="F"),
        "unit_system": UNIT_SYSTEM,
    }
    df = pd.DataFrame(flat_data, columns=CSV_COLUMNS)
    csv_path = out_dir / "{}_layer_K{}_slice.csv".format(tag, k)
    df.to_csv(str(csv_path), index=False, na_rep="")

    act_mask = layer_data["is_active"] == 1
    n_active_layer = int(np.count_nonzero(act_mask))
    p_act = layer_data["pressure_psi"][act_mask]
    p_finite = p_act[np.isfinite(p_act)]
    d_act = layer_data["depth_ft"][act_mask]
    d_finite = d_act[np.isfinite(d_act)]
    poro_act = layer_data["poro"][act_mask]
    poro_finite = poro_act[np.isfinite(poro_act)]

    layer_meta = dict(base_meta)
    layer_meta["tag"] = tag
    layer_meta["k_1based"] = k
    layer_meta["nx"] = nx
    layer_meta["ny"] = ny
    layer_meta["n_cells_layer"] = nx * ny
    layer_meta["n_active_layer"] = n_active_layer
    layer_meta["mean_depth_ft"] = float(np.mean(d_finite)) if len(d_finite) > 0 else None
    layer_meta["mean_pressure_psi"] = float(np.mean(p_finite)) if len(p_finite) > 0 else None
    layer_meta["mean_poro"] = float(np.mean(poro_finite)) if len(poro_finite) > 0 else None

    npz_path = out_dir / "{}_layer_K{}_slice.npz".format(tag, k)
    np.savez_compressed(
        str(npz_path),
        nx=np.int32(nx),
        ny=np.int32(ny),
        k_1based=np.int32(k),
        unit_system=np.array(UNIT_SYSTEM),
        tag=np.array(tag),
        mode=np.array(base_meta["mode"]),
        metadata_json=np.array(json.dumps(layer_meta, ensure_ascii=False)),
        i=ii_2d,
        j=jj_2d,
        k=kk_2d,
        cellid=layer_data["cellid"],
        is_active=layer_data["is_active"],
        x_local_ft=layer_data["x_local_ft"],
        y_local_ft=layer_data["y_local_ft"],
        x_world_ft=layer_data["x_world_ft"],
        y_world_ft=layer_data["y_world_ft"],
        tops_ft=layer_data["tops_ft"],
        bottoms_ft=layer_data["bottoms_ft"],
        depth_ft=layer_data["depth_ft"],
        dx_ft=layer_data["dx_ft"],
        dy_ft=layer_data["dy_ft"],
        dz_ft=layer_data["dz_ft"],
        poro=layer_data["poro"],
        permx_md=layer_data["permx_md"],
        permy_md=layer_data["permy_md"],
        permz_md=layer_data["permz_md"],
        ntg=layer_data["ntg"],
        porv_rb=layer_data["porv_rb"],
        fipnum=layer_data["fipnum"],
        pressure_psi=layer_data["pressure_psi"],
        soil_frac=layer_data["soil_frac"],
        swat_frac=layer_data["swat_frac"],
        sgas_frac=layer_data["sgas_frac"],
    )

    return {
        "k": k,
        "csv_path": str(csv_path),
        "npz_path": str(npz_path),
        "n_cells": nx * ny,
        "n_active": n_active_layer,
        "mean_depth_ft": layer_meta["mean_depth_ft"],
        "mean_pressure_psi": layer_meta["mean_pressure_psi"],
        "mean_poro": layer_meta["mean_poro"],
    }


def extract_layer_slices(
    k_list: Sequence[int],
    out_dir: Path,
    tag: Optional[str] = None,
    gsg_path: Optional[Path] = None,
    init_path: Optional[Path] = None,
    restart_path: Optional[Path] = None,
    restart_gsg_path: Optional[Path] = None,
    grid_index_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if restart_path is not None and restart_gsg_path is not None:
        raise ValueError("Specify at most one of --restart or --restart-gsg, not both.")

    if restart_path is not None and init_path is None and grid_index_path is None:
        raise ValueError(
            "Fail-fast: --restart <.X####> cannot be used without --init or --grid-index "
            "(geom_and_props.gsg ACTNUM != .X#### active-cell count)."
        )

    if init_path is None and grid_index_path is None and gsg_path is None:
        raise ValueError("Must specify at least one of --init, --grid-index, or --gsg.")

    resolved_tag = tag or _derive_default_tag(
        gsg_path, init_path, restart_path, restart_gsg_path, grid_index_path
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if init_path is not None or grid_index_path is not None:
        layer_slices, meta = _extract_mode1_standard(
            k_list=k_list,
            init_path=init_path,
            grid_index_path=grid_index_path,
            restart_path=restart_path,
            restart_gsg_path=restart_gsg_path,
            gsg_path=gsg_path,
        )
    else:
        assert gsg_path is not None
        layer_slices, meta = _extract_mode2_gsg_direct(
            k_list=k_list,
            gsg_path=gsg_path,
            restart_gsg_path=restart_gsg_path,
        )

    summaries: List[Dict[str, Any]] = []
    for k in k_list:
        summaries.append(_write_layer_outputs(out_dir, resolved_tag, layer_slices[k], meta))

    return {
        "tag": resolved_tag,
        "mode": meta["mode"],
        "unit_system": UNIT_SYSTEM,
        "metadata": meta,
        "layers": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract 2D (NX, NY) layer slices from INTERSECT .INIT/.X#### and/or .gsg"
    )
    parser.add_argument("--k", required=True, help="1-based layer K or comma-separated list (e.g. 265,349)")
    parser.add_argument("--out-dir", required=True, help="Output directory for slice CSV/NPZ")
    parser.add_argument("--tag", default=None, help="Output filename prefix tag")
    parser.add_argument("--gsg", default=None, help="Path to geom_and_props .gsg file")
    parser.add_argument("--init", default=None, help="Path to .INIT file")
    parser.add_argument("--restart", default=None, help="Path to .X#### restart file")
    parser.add_argument("--restart-gsg", default=None, help="Path to restart reservoir.gsg file")
    parser.add_argument("--grid-index", default=None, help="Path to cached grid_index.npz")
    args = parser.parse_args()

    k_list = _parse_k_list(args.k)
    res = extract_layer_slices(
        k_list=k_list,
        out_dir=Path(args.out_dir),
        tag=args.tag,
        gsg_path=Path(args.gsg) if args.gsg else None,
        init_path=Path(args.init) if args.init else None,
        restart_path=Path(args.restart) if args.restart else None,
        restart_gsg_path=Path(args.restart_gsg) if args.restart_gsg else None,
        grid_index_path=Path(args.grid_index) if args.grid_index else None,
    )
    for item in res["layers"]:
        print(
            "[extract_layer_slice] mode={} tag={} K={} active={}/{} mean_depth={:.2f} ft mean_P={} psi -> {}".format(
                res["mode"],
                res["tag"],
                item["k"],
                item["n_active"],
                item["n_cells"],
                item["mean_depth_ft"] if item["mean_depth_ft"] is not None else float("nan"),
                "{:.2f}".format(item["mean_pressure_psi"]) if item["mean_pressure_psi"] is not None else "N/A",
                item["csv_path"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
