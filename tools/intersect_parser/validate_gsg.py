#!/usr/bin/env python3
"""Full cell-by-cell validation for GSG000_b (.gsg) vs .EGRID / .INIT / restart.

Strictly Python 3.7.0 compatible.
Validates:
1. Small sample: Relative_Permeability_Hysteresis.gsg vs .EGRID & .DATA/.ixf
2. Production HM_V2: DEMO_CASE_HM.gsg vs HM_V2.INIT
   - Dims, ACTNUM vs CELLID + PORV==0 subset check, duplicate ACTNUM equality
   - Full-grid active-cell reconciliation: PORO, PERMX, PERMY, PERMZ, FIPNUM
   - Sampled layers (incl. K=265, K=349 with split & inclined pillars):
     TOPS, BOTTOMS, DEPTH, DX, DY
3. Production compatibility:
   - DEMO_CASE_GRID.gsg
   - DEMO_CASE_HM_Restart.1234\\reservoir1\\reservoir.gsg
Writes outputs/gsg_validation_report.json and outputs/gsg_validation_report.md.
"""

import argparse
import datetime as dt
import gc
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ecl_common import (
    UNIT_SYSTEM,
    compute_egrid_layer_geometry,
    read_eclipse_dict,
    read_egrid,
    setup_conda_env,
)
from gsg_parser import GsgFile

setup_conda_env()

import numpy as np  # noqa: E402


DEFAULT_SMALL_DIR = Path(r"./data/relperm_demo")
DEFAULT_PROD_DIR = Path(r"./data/demo_case")
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs"


def _to_py(val: Any) -> Any:
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def validate_small_sample(small_dir: Path) -> Dict[str, Any]:
    gsg_path = small_dir / "Relative_Permeability_Hysteresis.gsg"
    egrid_path = small_dir / "Relative_Permeability_Hysteresis.EGRID"
    data_path = small_dir / "Relative_Permeability_Hysteresis.DATA"
    ixf_path = small_dir / "Relative_Permeability_Hysteresis_ECL2IX_IX.ixf"

    egrid = read_egrid(egrid_path)
    with GsgFile(gsg_path) as gsg:
        hdr = gsg.read_header()
        secs = gsg.list_sections()
        axes = gsg.read_axes()
        grid = gsg.read_grid()
        pillars = gsg.read_pillars()
        activity = gsg.read_prop("Activity")
        fip = gsg.read_partialprop("FLUID_IN_PLACE_REGION")
        geom = gsg.compute_layer_geometry(1)

    egeom = compute_egrid_layer_geometry(egrid, 1)

    dims_gsg = (grid["nx"], grid["ny"], grid["nz"])
    dims_egrid = (egrid["nx"], egrid["ny"], egrid["nz"])
    dims_match = dims_gsg == dims_egrid == (3, 1, 1)

    act_match = bool(np.array_equal(activity, egrid["actnum"]))
    pil_err = float(np.max(np.abs(pillars["pil_coords"] - egrid["coord"])))

    # Corner Z match (note GSG stack order [01, 00, 10, 11] matches egrid stack order)
    ztop_err = float(np.max(np.abs(geom["z_top_corners"] - egeom["z_top_corners"])))
    zbot_err = float(np.max(np.abs(geom["z_bot_corners"] - egeom["z_bot_corners"])))
    x_err = float(np.max(np.abs(geom["x_local"] - egeom["x_local"])))
    y_err = float(np.max(np.abs(geom["y_local"] - egeom["y_local"])))
    tops_err = float(np.max(np.abs(geom["tops"] - egeom["tops"])))
    bots_err = float(np.max(np.abs(geom["bottoms"] - egeom["bottoms"])))
    depth_err = float(np.max(np.abs(geom["depth"] - egeom["depth"])))
    dx_err = float(np.max(np.abs(geom["dx"] - egeom["dx"])))
    dy_err = float(np.max(np.abs(geom["dy"] - egeom["dy"])))
    dz_err = float(np.max(np.abs(geom["dz"] - egeom["dz"])))

    max_geom_err = max(pil_err, ztop_err, zbot_err, x_err, y_err, tops_err, bots_err, depth_err, dx_err, dy_err, dz_err)

    data_text = data_path.read_text(encoding="utf-8", errors="replace") if data_path.exists() else ""
    ixf_text = ixf_path.read_text(encoding="utf-8", errors="replace") if ixf_path.exists() else ""
    field_units_confirmed = ("FIELD" in data_text) and ("ECLIPSE_FIELD" in ixf_text)
    fip_ok = bool(np.array_equal(fip, np.array([1, 1, 1], dtype=np.int32)))

    passed = dims_match and act_match and fip_ok and field_units_confirmed and (max_geom_err <= 1e-5)

    return {
        "name": "small_sample_Relative_Permeability_Hysteresis",
        "gsg_path": str(gsg_path),
        "egrid_path": str(egrid_path),
        "header": {"sim": hdr["sim"], "rel": hdr["rel"]},
        "sections": [s["name"] for s in secs],
        "axes_units": axes["unit_tags"],
        "dims_gsg": list(dims_gsg),
        "dims_egrid": list(dims_egrid),
        "dims_match": dims_match,
        "activity_values": _to_py(activity),
        "egrid_actnum": _to_py(egrid["actnum"]),
        "actnum_match": act_match,
        "fip_region_values": _to_py(fip),
        "fip_region_match": fip_ok,
        "field_units_confirmed": field_units_confirmed,
        "max_errors_ft": {
            "pillar_coord": pil_err,
            "z_top_corners": ztop_err,
            "z_bot_corners": zbot_err,
            "x_local": x_err,
            "y_local": y_err,
            "tops": tops_err,
            "bottoms": bots_err,
            "depth": depth_err,
            "dx": dx_err,
            "dy": dy_err,
            "dz": dz_err,
            "overall_max": max_geom_err,
        },
        "passed": passed,
    }


def _parse_kvkh_boxes(ixf_path: Path) -> List[Tuple[str, int, int, int, int, int, int, float]]:
    """Parse Boxes + CellPropertyEdit PERM_K = PERM_I * factor from IXF edit file."""
    if not ixf_path.exists():
        return []
    text = ixf_path.read_text(encoding="utf-8", errors="replace")
    boxes: Dict[str, Tuple[int, int, int, int, int, int]] = {}
    box_re = re.compile(
        r'^\s*"([^"]+)"\s+"[^"]+"\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$',
        re.MULTILINE,
    )
    for m in box_re.finditer(text):
        boxes[m.group(1)] = tuple(int(m.group(g)) for g in range(2, 8))  # type: ignore

    edits: List[Tuple[str, int, int, int, int, int, int, float]] = []
    edit_re = re.compile(
        r'^\s*"[^"]+"\s+"([^"]+)"\s+PERM_K\s+"PERM_I\s*\*\s*([0-9.eE+-]+)"\s*$',
        re.MULTILINE,
    )
    for m in edit_re.finditer(text):
        name = m.group(1)
        factor = float(m.group(2))
        if name in boxes:
            i1, i2, j1, j2, k1, k2 = boxes[name]
            edits.append((name, i1, i2, j1, j2, k1, k2, factor))
    return edits


def validate_hm_v2_vs_init(
    prod_dir: Path, sample_layers: Tuple[int, ...] = (1, 150, 265, 349, 370)
) -> Dict[str, Any]:
    gsg_path = prod_dir / "DEMO_CASE_HM.gsg"
    init_path = prod_dir / "DEMO_CASE_HM.INIT"
    kvkh_ixf_path = prod_dir / "DEMO_KvKh_edits_temporal.ixf"
    kvkh_edits = _parse_kvkh_boxes(kvkh_ixf_path)

    init_wanted = {
        "INTEHEAD",
        "CELLID",
        "PORV",
        "PORO",
        "PERMX",
        "PERMY",
        "PERMZ",
        "FIPNUM",
        "TOPS",
        "BOTTOMS",
        "DEPTH",
        "DX",
        "DY",
        "DZ",
    }
    init_data = read_eclipse_dict(init_path, wanted=init_wanted)
    intehead = np.asarray(init_data["INTEHEAD"], dtype=np.int32)
    nx_i, ny_i, nz_i, nact_i = int(intehead[8]), int(intehead[9]), int(intehead[10]), int(intehead[11])
    cellid = np.asarray(init_data["CELLID"], dtype=np.int32)
    active_idx0 = cellid - 1  # 0-based Fortran linear index into NX*NY*NZ

    porv = np.asarray(init_data["PORV"], dtype=np.float32)

    with GsgFile(gsg_path) as gsg:
        hdr = gsg.read_header()
        grid = gsg.read_grid()
        secs = gsg.list_sections()
        dims_gsg = (grid["nx"], grid["ny"], grid["nz"])
        dims_match = dims_gsg == (nx_i, ny_i, nz_i)

        # Check duplicate ACTNUM sections bit-equality + subset relation with CELLID
        act_secs = [s for s in secs if s.get("prop_name") == "ACTNUM"]
        actnum_dup_identical = True
        if len(act_secs) > 1:
            with gsg_path.open("rb") as fh_act:
                s0 = act_secs[0]
                fh_act.seek(s0["payload_offset"])
                raw0 = fh_act.read(s0["span"])
                # Compare compressed RLE payload tail after region_name
                r0_len = int.from_bytes(raw0[:4], "little")
                tail0 = raw0[4 + r0_len :]
                for s_other in act_secs[1:]:
                    fh_act.seek(s_other["payload_offset"])
                    raw_o = fh_act.read(s_other["span"])
                    ro_len = int.from_bytes(raw_o[:4], "little")
                    if raw_o[4 + ro_len :] != tail0:
                        actnum_dup_identical = False
        actnum = gsg.read_partialprop("ACTNUM")
        actnum_ones = int(np.count_nonzero(actnum == 1))
        # Verify CELLID cells are all ACTNUM==1 and excluded ACTNUM==1 cells all have PORV==0
        cellid_all_in_actnum = bool(np.all(actnum[active_idx0] == 1))
        act_mask = actnum == 1
        if len(porv) == grid["nx"] * grid["ny"] * grid["nz"]:
            porv_pos_count = int(np.count_nonzero(porv > 0))
            excl_mask = act_mask.copy()
            excl_mask[active_idx0] = False
            excluded_count = int(np.count_nonzero(excl_mask))
            excluded_max_porv = float(np.max(porv[excl_mask])) if excluded_count > 0 else 0.0
            del excl_mask
        else:
            porv_pos_count = int(np.count_nonzero(porv > 0))
            excluded_count = actnum_ones - len(cellid)
            excluded_max_porv = 0.0
        del act_mask, actnum
        gc.collect()

        # Full active-cell static property reconciliation (one property at a time for RAM safety)
        prop_metrics: Dict[str, Any] = {}
        for pname, tol_type, tol_val in (
            ("PORO", "abs", 1e-5),
            ("PERMX", "rel", 1e-4),
            ("PERMY", "rel", 1e-4),
            ("PERMZ", "rel_permz", 1e-4),
            ("FIPNUM", "exact", 0),
        ):
            gsg_full = gsg.read_partialprop(pname)
            gsg_act = gsg_full[active_idx0]
            del gsg_full
            init_act = np.asarray(init_data[pname])
            if tol_type == "abs":
                diff = np.abs(gsg_act.astype(np.float64) - init_act.astype(np.float64))
                max_abs = float(np.max(diff))
                mean_abs = float(np.mean(diff))
                prop_metrics[pname] = {
                    "max_abs_diff": max_abs,
                    "mean_abs_diff": mean_abs,
                    "tol": tol_val,
                    "passed": max_abs <= tol_val,
                }
            elif tol_type == "rel":
                g_f = gsg_act.astype(np.float64)
                i_f = init_act.astype(np.float64)
                abs_diff = np.abs(g_f - i_f)
                denom = np.maximum(np.abs(i_f), 1e-12)
                rel_diff = np.where(abs_diff > 1e-6, abs_diff / denom, 0.0)
                max_rel = float(np.max(rel_diff))
                max_abs = float(np.max(abs_diff))
                prop_metrics[pname] = {
                    "max_rel_diff": max_rel,
                    "max_abs_diff": max_abs,
                    "tol_rel": tol_val,
                    "passed": max_rel <= tol_val,
                }
            elif tol_type == "rel_permz":
                g_f = gsg_act.astype(np.float64)
                i_f = init_act.astype(np.float64)
                # Apply DEMO_KvKh_edits_temporal.ixf CellPropertyEdit boxes to expected PERMZ
                expected = g_f.copy()
                in_edit_boxes = np.zeros(len(active_idx0), dtype=bool)
                if kvkh_edits:
                    permx_full = gsg.read_partialprop("PERMX")
                    permx_act = permx_full[active_idx0].astype(np.float64)
                    del permx_full
                    nxy_g = nx_i * ny_i
                    kk = active_idx0 // nxy_g + 1
                    jj = (active_idx0 % nxy_g) // nx_i + 1
                    ii = active_idx0 % nx_i + 1
                    for _bname, i1, i2, j1, j2, k1, k2, factor in kvkh_edits:
                        bmask = (ii >= i1) & (ii <= i2) & (jj >= j1) & (jj <= j2) & (kk >= k1) & (kk <= k2)
                        expected[bmask] = permx_act[bmask] * factor
                        in_edit_boxes |= bmask
                    del permx_act, kk, jj, ii
                abs_diff = np.abs(expected - i_f)
                denom = np.maximum(np.abs(i_f), 1e-12)
                rel_diff = np.where(abs_diff > 1e-6, abs_diff / denom, 0.0)
                max_rel = float(np.max(rel_diff))
                max_abs = float(np.max(abs_diff))
                out_mask = ~in_edit_boxes
                out_abs = np.abs(g_f[out_mask] - i_f[out_mask])
                out_rel = np.where(out_abs > 1e-6, out_abs / np.maximum(np.abs(i_f[out_mask]), 1e-12), 0.0)
                prop_metrics[pname] = {
                    "max_rel_diff": max_rel,
                    "max_abs_diff": max_abs,
                    "unedited_cells_count": int(np.count_nonzero(out_mask)),
                    "unedited_max_rel_diff": float(np.max(out_rel)),
                    "ixf_kvkh_edited_cells": int(np.count_nonzero(in_edit_boxes)),
                    "ixf_kvkh_source": kvkh_ixf_path.name if kvkh_edits else None,
                    "tol_rel": tol_val,
                    "passed": max_rel <= tol_val,
                }
            else:
                mismatches = int(np.count_nonzero(gsg_act.astype(np.int64) != init_act.astype(np.int64)))
                prop_metrics[pname] = {
                    "mismatches": mismatches,
                    "passed": mismatches == 0,
                }
            del gsg_act
            gc.collect()

        # Sampled layers geometry reconciliation (including split & inclined pillars)
        nxy = nx_i * ny_i
        layer_metrics: Dict[str, Any] = {}
        init_tops = np.asarray(init_data["TOPS"], dtype=np.float64)
        init_bots = np.asarray(init_data["BOTTOMS"], dtype=np.float64)
        init_depth = np.asarray(init_data["DEPTH"], dtype=np.float64)
        init_dx = np.asarray(init_data["DX"], dtype=np.float64)
        init_dy = np.asarray(init_data["DY"], dtype=np.float64)
        init_dz = np.asarray(init_data["DZ"], dtype=np.float64)

        for k1 in sample_layers:
            k0 = k1 - 1
            lo = k0 * nxy + 1
            hi = (k0 + 1) * nxy
            s_idx = int(np.searchsorted(cellid, lo, side="left"))
            e_idx = int(np.searchsorted(cellid, hi, side="right"))
            n_layer_act = e_idx - s_idx
            if n_layer_act <= 0:
                layer_metrics["K{}".format(k1)] = {"n_active": 0, "skipped": True}
                continue

            geom = gsg.compute_layer_geometry(k1)
            rel_lin = cellid[s_idx:e_idx] - lo  # 0..nxy-1 in Fortran (i, j) order
            i0 = rel_lin % nx_i
            j0 = rel_lin // nx_i

            errs: Dict[str, float] = {}
            for key, init_arr in (
                ("tops", init_tops),
                ("bottoms", init_bots),
                ("depth", init_depth),
                ("dx", init_dx),
                ("dy", init_dy),
                ("dz", init_dz),
            ):
                g_vals = geom[key][i0, j0]
                i_vals = init_arr[s_idx:e_idx]
                errs[key + "_max_abs_ft"] = float(np.max(np.abs(g_vals - i_vals)))
                errs[key + "_mean_abs_ft"] = float(np.mean(np.abs(g_vals - i_vals)))

            layer_passed = (
                errs["tops_max_abs_ft"] <= 1e-2
                and errs["bottoms_max_abs_ft"] <= 1e-2
                and errs["depth_max_abs_ft"] <= 1e-2
                and errs["dx_max_abs_ft"] <= 5e-2
                and errs["dy_max_abs_ft"] <= 5e-2
            )
            layer_metrics["K{}".format(k1)] = {
                "n_active": n_layer_act,
                "errors": errs,
                "passed": layer_passed,
            }

    all_props_passed = all(v["passed"] for v in prop_metrics.values())
    all_layers_passed = all(v.get("passed", True) for v in layer_metrics.values())
    passed = (
        dims_match
        and actnum_dup_identical
        and cellid_all_in_actnum
        and (excluded_max_porv == 0.0)
        and all_props_passed
        and all_layers_passed
    )

    return {
        "name": "production_HM_V2_gsg_vs_INIT",
        "gsg_path": str(gsg_path),
        "init_path": str(init_path),
        "header": {"sim": hdr["sim"], "rel": hdr["rel"]},
        "dims_gsg": list(dims_gsg),
        "dims_init": [nx_i, ny_i, nz_i],
        "dims_match": dims_match,
        "init_nact": nact_i,
        "porv_positive_count": porv_pos_count,
        "gsg_actnum_sections_count": len(act_secs),
        "gsg_actnum_duplicates_identical": actnum_dup_identical,
        "gsg_actnum_ones": actnum_ones,
        "cellid_all_in_gsg_actnum": cellid_all_in_actnum,
        "actnum_ones_minus_nact": excluded_count,
        "excluded_cells_max_porv": excluded_max_porv,
        "property_checks": prop_metrics,
        "layer_geometry_checks": layer_metrics,
        "passed": passed,
    }


def validate_prod_compatibility(prod_dir: Path) -> Dict[str, Any]:
    gl_path = prod_dir / "DEMO_CASE_GRID.gsg"
    rst_gsg_path = prod_dir / "DEMO_CASE_HM_Restart.1234" / "reservoir1" / "reservoir.gsg"

    with GsgFile(gl_path) as gl:
        gl_hdr = gl.read_header()
        gl_grid = gl.read_grid()
        gl_axes = gl.read_axes()
        gl_secs = gl.list_sections()
        gl_act = gl.read_partialprop("ACTNUM")
        gl_act_ones = int(np.count_nonzero(gl_act == 1))
        del gl_act
        gl_k265 = gl.compute_layer_geometry(265)
        gl_k265_ok = bool(
            np.all(np.isfinite(gl_k265["depth"]))
            and np.all(np.isfinite(gl_k265["x_world"]))
            and np.all(gl_k265["tops"] <= gl_k265["bottoms"] + 1e-6)
        )

    with GsgFile(rst_gsg_path) as rst:
        rst_hdr = rst.read_header()
        rst_grid = rst.read_grid()
        rst_secs = rst.list_sections()
        rst_act = rst.read_prop("Activity")
        rst_act_ones = int(np.count_nonzero(rst_act == 1))
        del rst_act
        p = rst.read_prop("PRESSURE")
        soil = rst.read_prop("OIL_SATURATION")
        swat = rst.read_prop("WATER_SATURATION")
        sgas = rst.read_prop("GAS_SATURATION")
        sat_sum_err = float(np.max(np.abs((soil + swat + sgas) - 1.0)))
        rst_stats = {
            "pressure_min_psi": float(np.min(p)),
            "pressure_max_psi": float(np.max(p)),
            "soil_min": float(np.min(soil)),
            "soil_max": float(np.max(soil)),
            "swat_min": float(np.min(swat)),
            "swat_max": float(np.max(swat)),
            "sgas_min": float(np.min(sgas)),
            "sgas_max": float(np.max(sgas)),
            "max_sat_sum_err": sat_sum_err,
            "nact_len": len(p),
        }
        del p, soil, swat, sgas
        gc.collect()

    gl_ok = (gl_grid["nx"], gl_grid["ny"], gl_grid["nz"]) == (339, 399, 370) and gl_act_ones == 10748367 and gl_k265_ok
    rst_ok = (
        (rst_grid["nx"], rst_grid["ny"], rst_grid["nz"]) == (339, 399, 370)
        and rst_act_ones == 10493327
        and rst_stats["nact_len"] == 10493327
        and rst_stats["max_sat_sum_err"] <= 1e-6
    )

    return {
        "name": "production_compatibility_GL_and_Restart_GSG",
        "gl_gsg": {
            "path": str(gl_path),
            "header": {"sim": gl_hdr["sim"], "rel": gl_hdr["rel"]},
            "dims": [gl_grid["nx"], gl_grid["ny"], gl_grid["nz"]],
            "axes_origin_xy": [gl_axes["origin_x"], gl_axes["origin_y"]],
            "section_count": len(gl_secs),
            "actnum_ones": gl_act_ones,
            "k265_finite_and_ordered": gl_k265_ok,
            "passed": gl_ok,
        },
        "restart_gsg": {
            "path": str(rst_gsg_path),
            "header": {"sim": rst_hdr["sim"], "rel": rst_hdr["rel"]},
            "dims": [rst_grid["nx"], rst_grid["ny"], rst_grid["nz"]],
            "section_count": len(rst_secs),
            "activity_ones": rst_act_ones,
            "dynamic_stats": rst_stats,
            "passed": rst_ok,
        },
        "passed": gl_ok and rst_ok,
    }


def write_markdown_report(report: Dict[str, Any], md_path: Path) -> None:
    lines: List[str] = []
    lines.append("# GSG000_b Validation Report")
    lines.append("")
    lines.append("- Timestamp: `{}`".format(report["timestamp"]))
    lines.append("- Unit System: `{}`".format(report["unit_system"]))
    lines.append("- Overall Status: **{}**".format("PASS" if report["all_passed"] else "FAIL"))
    lines.append("")

    sm = report["small_sample"]
    lines.append("## 1. Small Sample (`Relative_Permeability_Hysteresis.gsg` vs `.EGRID`)")
    lines.append("- Status: **{}**".format("PASS" if sm["passed"] else "FAIL"))
    lines.append("- Dimensions: GSG `{}` vs EGRID `{}` (match={})".format(sm["dims_gsg"], sm["dims_egrid"], sm["dims_match"]))
    lines.append("- Activity / ACTNUM: `{}` == `{}` (match={})".format(sm["activity_values"], sm["egrid_actnum"], sm["actnum_match"]))
    lines.append("- `FLUID_IN_PLACE_REGION`: `{}` (match={})".format(sm["fip_region_values"], sm["fip_region_match"]))
    lines.append("- Max Geometry Error (ft): `{:.6e}`".format(sm["max_errors_ft"]["overall_max"]))
    lines.append("")

    hm = report["hm_v2_vs_init"]
    lines.append("## 2. Production `HM_V2.gsg` vs `HM_V2.INIT`")
    lines.append("- Status: **{}**".format("PASS" if hm["passed"] else "FAIL"))
    lines.append("- Dimensions: GSG `{}` vs INIT `{}` (match={})".format(hm["dims_gsg"], hm["dims_init"], hm["dims_match"]))
    lines.append(
        "- Active Cells: INIT `NACT={:,}`, `PORV>0={:,}`, GSG `ACTNUM==1={:,}`, diff=`{:,}` (excluded max PORV={})".format(
            hm["init_nact"],
            hm["porv_positive_count"],
            hm["gsg_actnum_ones"],
            hm["actnum_ones_minus_nact"],
            hm["excluded_cells_max_porv"],
        )
    )
    lines.append("")
    lines.append("### Active-Cell Static Property Checks")
    lines.append("| Property | Metric | Value | Passed |")
    lines.append("| :--- | :--- | ---: | :--- |")
    for pname, pm in hm["property_checks"].items():
        if "max_rel_diff" in pm:
            mname, mval = "max_rel_diff (max_abs)", "{:.3e} ({:.3e})".format(pm["max_rel_diff"], pm["max_abs_diff"])
            if pm.get("ixf_kvkh_edited_cells"):
                mname += " [after {} IXF boxes]".format(pm["ixf_kvkh_source"])
        elif "max_abs_diff" in pm:
            mname, mval = "max_abs_diff", "{:.3e}".format(pm["max_abs_diff"])
        else:
            mname, mval = "mismatches", str(pm["mismatches"])
        lines.append("| `{}` | {} | {} | {} |".format(pname, mname, mval, pm["passed"]))
    lines.append("")

    lines.append("### Sampled Layer Geometry Checks (Inclined + Split Pillars)")
    lines.append("| Layer | Active Cells | Max TOPS Err (ft) | Max BOTTOMS Err (ft) | Max DEPTH Err (ft) | Max DX Err (ft) | Max DY Err (ft) | Passed |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for kname, lm in hm["layer_geometry_checks"].items():
        if lm.get("skipped"):
            lines.append("| `{}` | 0 | - | - | - | - | - | skipped |".format(kname))
            continue
        e = lm["errors"]
        lines.append(
            "| `{}` | {:,} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {} |".format(
                kname,
                lm["n_active"],
                e["tops_max_abs_ft"],
                e["bottoms_max_abs_ft"],
                e["depth_max_abs_ft"],
                e["dx_max_abs_ft"],
                e["dy_max_abs_ft"],
                lm["passed"],
            )
        )
    lines.append("")

    compat = report["production_compatibility"]
    lines.append("## 3. Production Compatibility (`GL.gsg` & `reservoir.gsg`)")
    lines.append("- Status: **{}**".format("PASS" if compat["passed"] else "FAIL"))
    gl = compat["gl_gsg"]
    lines.append("- `GL.gsg`: dims=`{}`, ACTNUM==1=`{:,}`, K=265 finite=`{}`, passed=`{}`".format(gl["dims"], gl["actnum_ones"], gl["k265_finite_and_ordered"], gl["passed"]))
    rst = compat["restart_gsg"]
    rs = rst["dynamic_stats"]
    lines.append(
        "- `reservoir.gsg`: dims=`{}`, `Activity==1`=`{:,}`, `PRESSURE`=[{:.2f}, {:.2f}] psi, `max|Sw+So+Sg-1|`=`{:.3e}`, passed=`{}`".format(
            rst["dims"],
            rst["activity_ones"],
            rs["pressure_min_psi"],
            rs["pressure_max_psi"],
            rs["max_sat_sum_err"],
            rst["passed"],
        )
    )
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate GSG000_b parser against .EGRID and .INIT")
    parser.add_argument("--small-dir", default=str(DEFAULT_SMALL_DIR), help="Small sample directory")
    parser.add_argument("--prod-dir", default=str(DEFAULT_PROD_DIR), help="Optional INTERSECT simulation case directory")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for validation reports")
    args = parser.parse_args()

    small_dir = Path(args.small_dir)
    prod_dir = Path(args.prod_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[validate_gsg] 1/3 Validating small sample: {}".format(small_dir))
    small_res = validate_small_sample(small_dir)
    print("  small_sample passed={} max_geom_err={:.6e}".format(small_res["passed"], small_res["max_errors_ft"]["overall_max"]))

    print("[validate_gsg] 2/3 Validating production HM_V2.gsg vs HM_V2.INIT: {}".format(prod_dir))
    hm_res = validate_hm_v2_vs_init(prod_dir)
    print("  hm_v2_vs_init passed={}".format(hm_res["passed"]))

    print("[validate_gsg] 3/3 Validating GL.gsg and Restart reservoir.gsg compatibility ...")
    compat_res = validate_prod_compatibility(prod_dir)
    print("  production_compatibility passed={}".format(compat_res["passed"]))

    all_passed = bool(small_res["passed"] and hm_res["passed"] and compat_res["passed"])
    report = {
        "timestamp": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "unit_system": UNIT_SYSTEM,
        "all_passed": all_passed,
        "small_sample": small_res,
        "hm_v2_vs_init": hm_res,
        "production_compatibility": compat_res,
    }

    json_path = out_dir / "gsg_validation_report.json"
    md_path = out_dir / "gsg_validation_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report, md_path)
    print("[validate_gsg] Done! all_passed={} -> {}".format(all_passed, json_path))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
