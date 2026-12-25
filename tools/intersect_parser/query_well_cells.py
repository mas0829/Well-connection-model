#!/usr/bin/env python3
"""Module E: Unified one-command single-well / multi-well cell & property lookup.

Given an INTERSECT case directory (or explicit file paths) and well name(s),
finds every perforated grid cell (I, J, K) and extracts static + dynamic physical
properties AND real-world (X, Y, Z) coordinates in BOTH modes:
- Mode 1 (Standard Combined Mode): .ixf + .INIT (or grid_index.npz) + optional .X####
  + optional .gsg (adds x_world_ft / y_world_ft by streaming ONLY the K layers hit by the well).
- Mode 2 (INIT-Free Direct .gsg Mode): .ixf + .gsg (+ optional reservoir.gsg for
  snapshot PRESSURE/SOIL/SWAT/SGAS), requiring ZERO .INIT or .X#### files.

Strictly Python 3.7.0 compatible.
"""

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from ecl_common import (
    UNIT_SYSTEM,
    decode_eclipse_array,
    iter_eclipse_records,
    setup_conda_env,
)
from ecl_writer import gsg_prop_catalog, gsg_read_property
from gsg_parser import GsgFile

setup_conda_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import extract_well_perfs as ewp  # noqa: E402


QUERY_COLUMNS = [
    "mode",
    "well",
    "completion",
    "step_tag",
    "date",
    "i",
    "j",
    "k",
    "is_active",
    "ixf_status",
    "transmissibility",
    "kh",
    "skin",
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


def _auto_discover_case_files(
    case_dir: Path,
    stem: Optional[str],
    ixf_paths: Optional[Sequence[Path]],
    gsg_path: Optional[Path],
    init_path: Optional[Path],
    restart_gsg_path: Optional[Path],
) -> Dict[str, Any]:
    ixfs: List[Path] = list(ixf_paths) if ixf_paths else []
    if not ixfs:
        # Prefer *_ECL2IX_IX.ixf (contains WellToCellConnections); include HM + Pred if present
        cands = sorted(case_dir.glob("*_ECL2IX_IX.ixf"))
        if not cands:
            cands = sorted(case_dir.glob("*_IX.ixf"))
        if not cands:
            cands = sorted(case_dir.glob("*.ixf"))
        ixfs = [p for p in cands if p.is_file()]

    gsg_p = gsg_path
    if gsg_p is None:
        gsg_cands = sorted(
            [p for p in case_dir.glob("*.gsg") if p.is_file() and p.stat().st_size > 0],
            key=lambda p: (0 if stem and stem.lower() in p.name.lower() else 1, p.name),
        )
        if gsg_cands:
            gsg_p = gsg_cands[0]

    init_p = init_path
    if init_p is None:
        if stem:
            cand = case_dir / "{}.INIT".format(stem)
            if cand.is_file() and cand.stat().st_size > 0:
                init_p = cand
        if init_p is None:
            init_cands = [p for p in sorted(case_dir.glob("*.INIT")) if p.is_file() and p.stat().st_size > 0]
            if init_cands:
                init_p = init_cands[0]

    rgsg_p = restart_gsg_path
    if rgsg_p is None:
        rcands = sorted(case_dir.glob("*Restart*/reservoir1/reservoir.gsg"))
        if rcands:
            rgsg_p = rcands[0]

    resolved_stem = stem
    if not resolved_stem:
        if init_p is not None:
            resolved_stem = init_p.stem
        elif gsg_p is not None:
            resolved_stem = gsg_p.stem
        else:
            resolved_stem = case_dir.name

    return {
        "stem": resolved_stem,
        "ixfs": ixfs,
        "gsg": gsg_p,
        "init": init_p,
        "restart_gsg": rgsg_p,
    }


def _collect_well_connections_from_ixfs(
    ixf_paths: Sequence[Path],
    wells: Sequence[str],
    cutoff_date: Optional[dt.date] = None,
) -> List[Dict[str, Any]]:
    well_set = set(wells)
    events = ewp.parse_ixf_events(ixf_paths, target_wells=well_set)
    eff_date = cutoff_date if cutoff_date is not None else dt.date(9999, 12, 31)
    conn_state, _ = ewp.resolve_ixf_connections_at_date(events, step_date=eff_date)
    out = list(conn_state.values())
    out.sort(key=lambda r: (r["well"], int(r["k"]), int(r["i"]), int(r["j"]), str(r["completion"])))
    return out


def _enrich_xy_from_gsg(
    gsg_path: Path,
    ijk_list: Sequence[Tuple[int, int, int]],
) -> Dict[Tuple[int, int, int], Dict[str, float]]:
    """Stream ONLY the unique K layers hit by the queried well(s) to get exact world X/Y/Z."""
    k_to_ijs: Dict[int, Set[Tuple[int, int]]] = {}
    for i1, j1, k1 in ijk_list:
        k_to_ijs.setdefault(k1, set()).add((i1, j1))

    result: Dict[Tuple[int, int, int], Dict[str, float]] = {}
    with GsgFile(gsg_path) as gsg:
        oz = float(gsg.read_axes()["origin_z"])
        for k1 in sorted(k_to_ijs):
            geom = gsg.compute_layer_geometry(k1)
            for i1, j1 in k_to_ijs[k1]:
                i0, j0 = i1 - 1, j1 - 1
                result[(i1, j1, k1)] = {
                    "x_world_ft": float(geom["x_world"][i0, j0]),
                    "y_world_ft": float(geom["y_world"][i0, j0]),
                    "tops_ft": float(geom["tops"][i0, j0] + oz),
                    "bottoms_ft": float(geom["bottoms"][i0, j0] + oz),
                    "depth_ft": float(geom["depth"][i0, j0] + oz),
                    "dx_ft": float(geom["dx"][i0, j0]),
                    "dy_ft": float(geom["dy"][i0, j0]),
                    "dz_ft": float(geom["dz"][i0, j0]),
                }
    return result


def query_well_cells(
    wells: Sequence[str],
    case_dir: Optional[Union[str, Path]] = None,
    stem: Optional[str] = None,
    ixf_paths: Optional[Sequence[Union[str, Path]]] = None,
    gsg_path: Optional[Union[str, Path]] = None,
    init_path: Optional[Union[str, Path]] = None,
    restart_gsg_path: Optional[Union[str, Path]] = None,
    steps: Optional[Sequence[str]] = None,
    gsg_only: bool = False,
    out_csv: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Query perforated cells and physical properties for one or more wells."""
    if not wells:
        raise ValueError("At least one well name must be specified")

    cdir = Path(case_dir) if case_dir else (Path(gsg_path).parent if gsg_path else Path(ixf_paths[0]).parent)
    disc = _auto_discover_case_files(
        case_dir=cdir,
        stem=stem,
        ixf_paths=[Path(p) for p in ixf_paths] if ixf_paths else None,
        gsg_path=Path(gsg_path) if gsg_path else None,
        init_path=Path(init_path) if init_path else None,
        restart_gsg_path=Path(restart_gsg_path) if restart_gsg_path else None,
    )

    if not disc["ixfs"]:
        raise FileNotFoundError("No .ixf files found in {} to resolve well-to-cell connections".format(cdir))

    use_gsg_direct = gsg_only or (disc["init"] is None)
    if use_gsg_direct and disc["gsg"] is None:
        raise FileNotFoundError("INIT-free mode requires a .gsg file, but none was found in {}".format(cdir))

    conns = _collect_well_connections_from_ixfs(disc["ixfs"], wells=wells, cutoff_date=None)
    if not conns:
        raise ValueError(
            "Wells {} not found in WellToCellConnections of {}".format(
                list(wells), [p.name for p in disc["ixfs"]]
            )
        )

    unique_ijks = sorted({(int(c["i"]), int(c["j"]), int(c["k"])) for c in conns})
    rows: List[Dict[str, Any]] = []

    if use_gsg_direct:
        gsg_p = disc["gsg"]
        assert gsg_p is not None
        geom_map = _enrich_xy_from_gsg(gsg_p, unique_ijks)

        with GsgFile(gsg_p) as gsg:
            grid = gsg.read_grid()
            nx, ny, nz = int(grid["nx"]), int(grid["ny"]), int(grid["nz"])
            avail = set(gsg_prop_catalog(gsg).keys())
            flat_indices = np.array(
                [(i1 - 1) + nx * (j1 - 1) + nx * ny * (k1 - 1) for (i1, j1, k1) in unique_ijks],
                dtype=np.int64,
            )

            def _gsg_vals(name: str, default_v: float = float("nan")) -> np.ndarray:
                if name not in avail:
                    return np.full(len(flat_indices), default_v, dtype=np.float64)
                full = np.asarray(gsg_read_property(gsg, name))
                vals = full[flat_indices].astype(np.float64, copy=True)
                del full
                return vals

            act_vals = _gsg_vals("ACTNUM", 1.0)
            poro_vals = _gsg_vals("PORO")
            permx_vals = _gsg_vals("PERMX")
            permy_vals = _gsg_vals("PERMY")
            permz_vals = _gsg_vals("PERMZ")
            ntg_vals = _gsg_vals("NTG", 1.0)
            fip_key = "FLUID_IN_PLACE_REGION" if "FLUID_IN_PLACE_REGION" in avail else "FIPNUM"
            fip_vals = _gsg_vals(fip_key)

        # Optional dynamic snapshot from reservoir.gsg
        dyn_map: Dict[Tuple[int, int, int], Dict[str, float]] = {}
        rgsg_p = disc["restart_gsg"]
        if rgsg_p is not None and rgsg_p.is_file():
            with GsgFile(rgsg_p) as rgsg:
                r_avail = set(gsg_prop_catalog(rgsg).keys())
                if "Activity" in r_avail:
                    r_act = np.asarray(gsg_read_property(rgsg, "Activity"))
                    active_mask = r_act == 1
                    # Map full flat index -> 0-based active index
                    act_pos = np.full(r_act.size, -1, dtype=np.int32)
                    act_pos[active_mask] = np.arange(int(np.sum(active_mask)), dtype=np.int32)
                    target_aidx = act_pos[flat_indices]

                    def _r_vals(cands: Sequence[str]) -> np.ndarray:
                        lower_m = {a.upper(): a for a in r_avail}
                        chosen = None
                        for c_name in cands:
                            if c_name.upper() in lower_m:
                                chosen = lower_m[c_name.upper()]
                                break
                        out = np.full(len(flat_indices), np.nan, dtype=np.float64)
                        if chosen is None:
                            return out
                        arr = np.asarray(gsg_read_property(rgsg, chosen), dtype=np.float64)
                        valid = target_aidx >= 0
                        if arr.size == int(np.sum(active_mask)):
                            out[valid] = arr[target_aidx[valid]]
                        elif arr.size == r_act.size:
                            out = arr[flat_indices]
                        return out

                    p_arr = _r_vals(["PRESSURE", "OIL_PRESSURE"])
                    sw_arr = _r_vals(["SWAT", "WATER_SATURATION"])
                    sg_arr = _r_vals(["SGAS", "GAS_SATURATION"])
                    so_arr = _r_vals(["SOIL", "OIL_SATURATION"])
                    for idx_u, ijk in enumerate(unique_ijks):
                        sw_v = float(sw_arr[idx_u])
                        sg_v = float(sg_arr[idx_u])
                        so_v = float(so_arr[idx_u])
                        if math.isnan(so_v) and not math.isnan(sw_v):
                            so_v = max(0.0, 1.0 - sw_v - (0.0 if math.isnan(sg_v) else sg_v))
                        dyn_map[ijk] = {
                            "is_active": 1 if target_aidx[idx_u] >= 0 else 0,
                            "pressure_psi": float(p_arr[idx_u]),
                            "soil_frac": so_v,
                            "swat_frac": sw_v,
                            "sgas_frac": sg_v,
                        }

        ijk_to_idx = {ijk: idx for idx, ijk in enumerate(unique_ijks)}
        for c in conns:
            ijk = (int(c["i"]), int(c["j"]), int(c["k"]))
            u = ijk_to_idx[ijk]
            g = geom_map[ijk]
            d = dyn_map.get(ijk, {})
            is_act = int(d.get("is_active", 1 if act_vals[u] != 0 else 0))
            porv_est = (
                g["dx_ft"] * g["dy_ft"] * max(g["dz_ft"], 0.0) * poro_vals[u] * ntg_vals[u] / 5.614583333333333
                if (is_act and not math.isnan(poro_vals[u]) and not math.isnan(ntg_vals[u]))
                else float("nan")
            )
            rows.append(
                {
                    "mode": "gsg_direct",
                    "well": c["well"],
                    "completion": c["completion"],
                    "step_tag": "RESTART_GSG" if dyn_map else "STATIC_ONLY",
                    "date": "",
                    "i": ijk[0],
                    "j": ijk[1],
                    "k": ijk[2],
                    "is_active": is_act,
                    "ixf_status": c.get("ixf_status", ""),
                    "transmissibility": c["transmissibility"],
                    "kh": c["kh"],
                    "skin": c["skin"],
                    "x_world_ft": g["x_world_ft"],
                    "y_world_ft": g["y_world_ft"],
                    "tops_ft": g["tops_ft"],
                    "bottoms_ft": g["bottoms_ft"],
                    "depth_ft": g["depth_ft"],
                    "dx_ft": g["dx_ft"],
                    "dy_ft": g["dy_ft"],
                    "dz_ft": g["dz_ft"],
                    "poro": float(poro_vals[u]),
                    "permx_md": float(permx_vals[u]),
                    "permy_md": float(permy_vals[u]),
                    "permz_md": float(permz_vals[u]),
                    "ntg": float(ntg_vals[u]),
                    "porv_rb": float(porv_est),
                    "fipnum": int(fip_vals[u]) if not math.isnan(fip_vals[u]) else "",
                    "pressure_psi": d.get("pressure_psi", float("nan")),
                    "soil_frac": d.get("soil_frac", float("nan")),
                    "swat_frac": d.get("swat_frac", float("nan")),
                    "sgas_frac": d.get("sgas_frac", float("nan")),
                    "unit_system": UNIT_SYSTEM,
                }
            )
    else:
        # Mode 1: .INIT + optional .X#### + optional .gsg X/Y enrichment
        init_p = disc["init"]
        assert init_p is not None
        xy_map = _enrich_xy_from_gsg(disc["gsg"], unique_ijks) if disc["gsg"] is not None else {}

        wanted_init = {
            "INTEHEAD", "PORV", "PORO", "PERMX", "PERMY", "PERMZ", "NTG", "FIPNUM",
            "DEPTH", "TOPS", "BOTTOMS", "DX", "DY", "DZ",
        }
        init_dims = None
        porv_full = None
        active_lookup: Optional[np.ndarray] = None
        target_aidx: Optional[np.ndarray] = None
        init_sliced: Dict[str, np.ndarray] = {}

        for kw, dtype, count, raw in iter_eclipse_records(init_p, wanted=wanted_init):
            arr = decode_eclipse_array(dtype, count, raw)
            if kw == "INTEHEAD":
                ih = np.asarray(arr, dtype=np.int32)
                init_dims = (int(ih[8]), int(ih[9]), int(ih[10]))
            elif kw == "PORV":
                porv_full = np.asarray(arr, dtype=np.float32)
                assert init_dims is not None
                nx, ny, nz = init_dims
                flat_indices = np.array(
                    [(i1 - 1) + nx * (j1 - 1) + nx * ny * (k1 - 1) for (i1, j1, k1) in unique_ijks],
                    dtype=np.int64,
                )
                act_mask = porv_full > 0.0
                active_lookup = np.full(porv_full.size, -1, dtype=np.int32)
                active_lookup[act_mask] = np.arange(int(np.sum(act_mask)), dtype=np.int32)
                target_aidx = active_lookup[flat_indices]
                init_sliced["PORV"] = porv_full[flat_indices].astype(np.float64)
                del porv_full, active_lookup
            else:
                if target_aidx is not None:
                    a = np.asarray(arr, dtype=np.float64)
                    out = np.full(len(unique_ijks), np.nan, dtype=np.float64)
                    v = target_aidx >= 0
                    out[v] = a[target_aidx[v]]
                    init_sliced[kw] = out
                    del a

        assert target_aidx is not None
        # Discover restart steps if requested or available
        step_files: List[Tuple[str, Optional[Path]]] = []
        if steps:
            for s in steps:
                st = "{:04d}".format(int(s))
                xp = cdir / "{}.X{}".format(disc["stem"], st)
                if not xp.is_file():
                    raise FileNotFoundError("Restart file not found: {}".format(xp))
                step_files.append((st, xp))
        else:
            step_files.append(("STATIC_ONLY", None))

        ijk_to_idx = {ijk: idx for idx, ijk in enumerate(unique_ijks)}

        for st_tag, x_path in step_files:
            step_date_iso = ""
            dyn_sliced: Dict[str, np.ndarray] = {}
            if x_path is not None:
                for kw, dtype, count, raw in iter_eclipse_records(
                    x_path, wanted={"INTEHEAD", "PRESSURE", "SOIL", "SWAT", "SGAS"}
                ):
                    arr = decode_eclipse_array(dtype, count, raw)
                    if kw == "INTEHEAD":
                        ih = np.asarray(arr, dtype=np.int32)
                        if len(ih) >= 67 and ih[66] > 0:
                            step_date_iso = "{:04d}-{:02d}-{:02d}".format(int(ih[66]), int(ih[65]), int(ih[64]))
                    else:
                        a = np.asarray(arr, dtype=np.float64)
                        out = np.full(len(unique_ijks), np.nan, dtype=np.float64)
                        v = target_aidx >= 0
                        out[v] = a[target_aidx[v]]
                        dyn_sliced[kw] = out
                        del a

            for c in conns:
                ijk = (int(c["i"]), int(c["j"]), int(c["k"]))
                u = ijk_to_idx[ijk]
                xy = xy_map.get(ijk, {})
                fip_v = init_sliced.get("FIPNUM", np.full(len(unique_ijks), np.nan))[u]
                rows.append(
                    {
                        "mode": "init_plus_x",
                        "well": c["well"],
                        "completion": c["completion"],
                        "step_tag": st_tag,
                        "date": step_date_iso,
                        "i": ijk[0],
                        "j": ijk[1],
                        "k": ijk[2],
                        "is_active": 1 if target_aidx[u] >= 0 else 0,
                        "ixf_status": c.get("ixf_status", ""),
                        "transmissibility": c["transmissibility"],
                        "kh": c["kh"],
                        "skin": c["skin"],
                        "x_world_ft": xy.get("x_world_ft", float("nan")),
                        "y_world_ft": xy.get("y_world_ft", float("nan")),
                        "tops_ft": float(init_sliced["TOPS"][u]) if "TOPS" in init_sliced else xy.get("tops_ft", float("nan")),
                        "bottoms_ft": float(init_sliced["BOTTOMS"][u]) if "BOTTOMS" in init_sliced else xy.get("bottoms_ft", float("nan")),
                        "depth_ft": float(init_sliced["DEPTH"][u]) if "DEPTH" in init_sliced else xy.get("depth_ft", float("nan")),
                        "dx_ft": float(init_sliced["DX"][u]) if "DX" in init_sliced else xy.get("dx_ft", float("nan")),
                        "dy_ft": float(init_sliced["DY"][u]) if "DY" in init_sliced else xy.get("dy_ft", float("nan")),
                        "dz_ft": float(init_sliced["DZ"][u]) if "DZ" in init_sliced else xy.get("dz_ft", float("nan")),
                        "poro": float(init_sliced["PORO"][u]) if "PORO" in init_sliced else float("nan"),
                        "permx_md": float(init_sliced["PERMX"][u]) if "PERMX" in init_sliced else float("nan"),
                        "permy_md": float(init_sliced["PERMY"][u]) if "PERMY" in init_sliced else float("nan"),
                        "permz_md": float(init_sliced["PERMZ"][u]) if "PERMZ" in init_sliced else float("nan"),
                        "ntg": float(init_sliced["NTG"][u]) if "NTG" in init_sliced else float("nan"),
                        "porv_rb": float(init_sliced["PORV"][u]) if "PORV" in init_sliced else float("nan"),
                        "fipnum": int(fip_v) if not math.isnan(fip_v) else "",
                        "pressure_psi": float(dyn_sliced["PRESSURE"][u]) if "PRESSURE" in dyn_sliced else float("nan"),
                        "soil_frac": float(dyn_sliced["SOIL"][u]) if "SOIL" in dyn_sliced else float("nan"),
                        "swat_frac": float(dyn_sliced["SWAT"][u]) if "SWAT" in dyn_sliced else float("nan"),
                        "sgas_frac": float(dyn_sliced["SGAS"][u]) if "SGAS" in dyn_sliced else float("nan"),
                        "unit_system": UNIT_SYSTEM,
                    }
                )

    df = pd.DataFrame(rows, columns=QUERY_COLUMNS)
    out_csv_str = None
    if out_csv is not None:
        out_p = Path(out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(str(out_p), index=False, na_rep="", encoding="utf-8")
        out_csv_str = str(out_p)

    return {
        "mode": "gsg_direct" if use_gsg_direct else "init_plus_x",
        "stem": disc["stem"],
        "wells_queried": list(wells),
        "unique_cells": len(unique_ijks),
        "rows_returned": int(len(df)),
        "out_csv": out_csv_str,
        "ixfs_used": [str(p) for p in disc["ixfs"]],
        "gsg_used": str(disc["gsg"]) if disc["gsg"] else None,
        "init_used": str(disc["init"]) if (not use_gsg_direct and disc["init"]) else None,
        "restart_gsg_used": str(disc["restart_gsg"]) if (use_gsg_direct and disc["restart_gsg"]) else None,
        "unit_system": UNIT_SYSTEM,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified one-command lookup of well perforated cells (I,J,K), world X/Y/Z, and physical properties."
    )
    parser.add_argument("--case-dir", required=True, help="INTERSECT case directory")
    parser.add_argument("--wells", required=True, help="Comma-separated well names (e.g. PRD_XX,PRD_XX)")
    parser.add_argument("--stem", default=None, help="Optional case stem (auto-discovered if omitted)")
    parser.add_argument("--ixf", nargs="+", default=None, help="Optional explicit *_IX.ixf paths")
    parser.add_argument("--gsg", default=None, help="Optional explicit .gsg path")
    parser.add_argument("--init", default=None, help="Optional explicit .INIT path")
    parser.add_argument("--restart-gsg", default=None, help="Optional explicit reservoir.gsg path")
    parser.add_argument("--steps", default=None, help="Optional comma-separated restart steps (e.g. 0758,0841)")
    parser.add_argument("--gsg-only", action="store_true", help="Force INIT-free direct .gsg mode")
    parser.add_argument("--out-csv", required=True, help="Output CSV path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    wells = [w.strip() for w in args.wells.split(",") if w.strip()]
    steps = [s.strip() for s in args.steps.split(",") if s.strip()] if args.steps else None
    res = query_well_cells(
        wells=wells,
        case_dir=args.case_dir,
        stem=args.stem,
        ixf_paths=args.ixf,
        gsg_path=args.gsg,
        init_path=args.init,
        restart_gsg_path=args.restart_gsg,
        steps=steps,
        gsg_only=args.gsg_only,
        out_csv=args.out_csv,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
