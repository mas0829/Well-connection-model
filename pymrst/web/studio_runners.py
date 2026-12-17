# -*- coding: utf-8 -*-
"""Project-scoped real-model closed-loop workflow runners (Stages 0, 1, 2, 3, 4)."""

from __future__ import absolute_import

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pymrst.ad.adjoint import SimulationSetup
from pymrst.ad.solver import simulate_schedule_ad
from pymrst.io import (
    convert_deck_units,
    init_eclipse_problem_ad,
    read_eclipse_deck,
)
from pymrst.opt.calibration import GPSNetCalibrator
from pymrst.opt.fast_oilwater import fast_simulate_schedule_ad
from pymrst.opt.history_matching import (
    ObservedWellData,
    RobustHistoryMatchObjective,
    load_observed_well_data_from_csv,
)
from pymrst.opt.network_topology import (
    AquiferSpec,
    DeadEndFreeGPSNet,
    build_dead_end_free_gpsnet,
)
from pymrst.opt.relperm import CANONICAL_RELPERM_PARAMS, RelPermSpec
from pymrst.opt.sparse_calibration import (
    AquiferCalibrationConfig,
    PruningConfig,
    prune_and_refit_network,
)
from pymrst.opt.split_factors import (
    compute_waterflood_split_factors,
    export_split_factors_csv,
    make_time_stages,
)
from pymrst.units import barsa, day
from pymrst.web.projects_service import (
    CSV_UPLOAD_MAX_BYTES,
    audit_eclipse_deck,
    create_synthetic_real_format_deck,
    get_project_dir,
    load_artifact_meta,
    load_artifact_payload,
    resolve_workspaces_root,
    save_artifact,
)
from pymrst.web.runners import DEFAULT_EGG_DECK, JobContext, submit_custom_job
from pymrst.web.safety import (
    InputValidationError,
    PathSafetyError,
    parse_bool_param,
    parse_choice_param,
    parse_float_param,
    parse_int_param,
    safe_resolve_under,
    sanitize_json_value,
    scan_eclipse_includes_safe,
)


def _extract_well_coords_xy(setup: SimulationSetup) -> np.ndarray:
    wells = list(setup.schedule.control[0].W or [])
    nw = len(wells)
    coords = np.zeros((nw, 3), dtype=np.float64)
    centroids = getattr(getattr(setup.model.G, "cells", None), "centroids", None)
    if centroids is None:
        return coords
    c_arr = np.asarray(centroids, dtype=np.float64)
    ndim = int(c_arr.shape[1]) if c_arr.ndim == 2 else 1
    for idx, w in enumerate(wells):
        cells = np.asarray(w.cells, dtype=np.intp).ravel()
        if cells.size == 0:
            continue
        mean_pt = np.mean(c_arr[cells], axis=0)
        coords[idx, 0] = float(mean_pt[0]) if ndim >= 1 else 0.0
        coords[idx, 1] = float(mean_pt[1]) if ndim >= 2 else 0.0
        coords[idx, 2] = float(mean_pt[2]) if ndim >= 3 else 0.0
    return coords


def _generate_default_edges(
    wells: Sequence[Any],
    coords: np.ndarray,
    mode: str = "all_to_all",
    k_nearest: int = 3,
) -> np.ndarray:
    inj = [i for i, w in enumerate(wells) if int(w.sign) > 0]
    prod = [i for i, w in enumerate(wells) if int(w.sign) < 0]
    if not inj or not prod:
        raise InputValidationError("Deck must contain at least one injector and one producer.")
    pairs: List[Tuple[int, int]] = []
    m = str(mode or "all_to_all").strip().lower()
    if m == "k_nearest_xy":
        k_use = max(1, min(int(k_nearest), len(prod)))
        for u in inj:
            dists = []
            for v in prod:
                d = float(np.hypot(coords[u, 0] - coords[v, 0], coords[u, 1] - coords[v, 1]))
                dists.append((d, v))
            dists.sort()
            for _, v in dists[:k_use]:
                pairs.append((u, v))
    else:
        for u in inj:
            for v in prod:
                pairs.append((u, v))
    return np.asarray(pairs, dtype=np.intp)


def _graph_view_from_gpsnet(
    gpsnet: DeadEndFreeGPSNet,
    coords: Optional[np.ndarray] = None,
    *,
    pruned_edges: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    wells = list(gpsnet.W)
    nw = len(wells)
    if coords is None:
        coords_arr = np.column_stack([
            np.asarray(gpsnet.graph.x_data, dtype=np.float64),
            np.asarray(gpsnet.graph.y_data, dtype=np.float64),
        ])
    else:
        coords_arr = np.asarray(coords, dtype=np.float64)

    nodes: List[Dict[str, Any]] = []
    for i, w in enumerate(wells):
        role = "injector" if int(w.sign) > 0 else "producer"
        x_v = float(coords_arr[i, 0]) if coords_arr.shape[0] > i else 0.0
        y_v = float(coords_arr[i, 1]) if coords_arr.shape[0] > i else float(i)
        nodes.append({
            "id": str(w.name),
            "well_idx": int(i),
            "label": str(w.name),
            "role": role,
            "x": x_v,
            "y": y_v,
        })

    if gpsnet.has_aquifer and gpsnet.aquifer_spec is not None:
        nodes.append({
            "id": str(gpsnet.aquifer_spec.name),
            "well_idx": int(nw),
            "label": str(gpsnet.aquifer_spec.name),
            "role": "aquifer",
            "x": float(np.mean(coords_arr[:, 0])) if coords_arr.size else 0.0,
            "y": float(np.min(coords_arr[:, 1]) - 20.0) if coords_arr.size else -20.0,
        })

    T_cur = np.asarray(gpsnet.model.operators.T, dtype=np.float64).ravel()
    pv_cur = np.asarray(gpsnet.model.operators.pv, dtype=np.float64).ravel()
    edges_out: List[Dict[str, Any]] = []
    for e_idx, spec in enumerate(gpsnet.graph.edge_specs):
        u_name = str(wells[int(spec.u)].name)
        v_name = str(wells[int(spec.v)].name)
        t_val = float(np.mean(T_cur[gpsnet.graph.face_ix[e_idx]])) if e_idx < len(gpsnet.graph.face_ix) else float(spec.T_init)
        pv_val = float(np.sum(pv_cur[gpsnet.graph.cell_ix[e_idx]])) if e_idx < len(gpsnet.graph.cell_ix) else float(spec.pv_init)
        edges_out.append({
            "edge_idx": int(e_idx),
            "source": u_name,
            "target": v_name,
            "u": int(spec.u),
            "v": int(spec.v),
            "channel": str(spec.channel_name),
            "T": t_val,
            "pv": pv_val,
            "label": "{:.2e}".format(t_val),
            "status": "active",
        })

    if gpsnet.has_aquifer and gpsnet.aquifer_spec is not None:
        aq_name = str(gpsnet.aquifer_spec.name)
        for tgt_idx in gpsnet.graph.aquifer_target_nodes.tolist():
            edges_out.append({
                "edge_idx": -1,
                "source": aq_name,
                "target": str(wells[int(tgt_idx)].name),
                "u": int(nw),
                "v": int(tgt_idx),
                "channel": "aquifer",
                "label": "AQ",
                "status": "active",
            })

    if pruned_edges:
        for pe in pruned_edges:
            edges_out.append({
                "edge_idx": int(pe.get("edge_idx", -1)),
                "source": str(pe.get("source", "")),
                "target": str(pe.get("target", "")),
                "channel": "pruned",
                "label": "pruned",
                "status": "pruned",
            })

    return {"nodes": nodes, "edges": edges_out}


def _evaluate_relperm_curves(
    fluid_base: Any,
    fluid_cal: Any,
) -> Dict[str, Any]:
    sw = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    so = 1.0 - sw
    krw_b = np.asarray(fluid_base.krW(sw), dtype=np.float64).ravel()
    kro_fn_b = fluid_base.krOW if fluid_base.krO is None else fluid_base.krO
    kro_b = np.asarray(kro_fn_b(so), dtype=np.float64).ravel()

    krw_c = np.asarray(fluid_cal.krW(sw), dtype=np.float64).ravel()
    kro_fn_c = fluid_cal.krOW if fluid_cal.krO is None else fluid_cal.krO
    kro_c = np.asarray(kro_fn_c(so), dtype=np.float64).ravel()
    return {
        "sw": sw.tolist(),
        "krw_base": krw_b.tolist(),
        "kro_base": kro_b.tolist(),
        "krw_cal": krw_c.tolist(),
        "kro_cal": kro_c.tolist(),
    }


def _compute_well_trajectory_summary(
    states: Sequence[Any],
    schedule: Any,
) -> Dict[str, Any]:
    dts = np.asarray(schedule.step.val, dtype=np.float64).ravel()
    t_days = np.cumsum(dts) / float(day)
    wells = list(schedule.control[0].W or [])
    wnames = [str(w.name) for w in wells]
    wsigns = np.array([int(w.sign) for w in wells], dtype=np.intp)
    n_steps = len(states)
    nw = len(wells)

    qO = np.zeros((n_steps, nw), dtype=np.float64)
    qW = np.zeros((n_steps, nw), dtype=np.float64)
    bhp = np.zeros((n_steps, nw), dtype=np.float64)
    for t, st in enumerate(states):
        for k, ws in enumerate(st.well_sol):
            qO[t, k] = -float(ws.qOs) * float(day) if wsigns[k] < 0 else 0.0
            qW[t, k] = (-float(ws.qWs) * float(day)) if wsigns[k] < 0 else (float(ws.qWs) * float(day))
            bhp[t, k] = float(ws.pressure) / float(barsa)

    prod_mask = wsigns < 0
    fopr = np.sum(np.maximum(qO[:, prod_mask], 0.0), axis=1) if np.any(prod_mask) else np.zeros(n_steps)
    fwpr = np.sum(np.maximum(qW[:, prod_mask], 0.0), axis=1) if np.any(prod_mask) else np.zeros(n_steps)
    fliq = fopr + fwpr
    fwct = np.where(fliq > 1e-8, fwpr / np.maximum(fliq, 1e-8), 0.0)
    return {
        "t_days": t_days,
        "well_names": wnames,
        "well_signs": wsigns,
        "qO": qO,
        "qW": qW,
        "bhp": bhp,
        "fopr": fopr,
        "fwpr": fwpr,
        "fwct": fwct,
    }


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return 0.0
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2)))


# ---------------------------------------------------------------------------
# Stage 0 / 1A: ECLIPSE Model Importer & Deck Auditor
# ---------------------------------------------------------------------------

def import_deck_for_project(
    project_id: str,
    *,
    uploaded_files: Optional[Sequence[Tuple[str, bytes]]] = None,
    entry_filename: Optional[str] = None,
    perm_inc_filename: Optional[str] = None,
    json_body: Optional[Dict[str, Any]] = None,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Import an ECLIPSE .DATA/.INC/.GRDECL deck safely, audit it, and emit a ``deck_model`` artifact."""
    pdir = get_project_dir(project_id, workspaces_root=workspaces_root)
    upload_dir = pdir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    body = dict(json_body or {})

    allowed_exts = (".data", ".inc", ".grdecl", ".ecl", ".txt")
    step_limit_raw = body.get("step_limit")
    step_limit = None if step_limit_raw in (None, "") else parse_int_param(step_limit_raw, "step_limit", min_val=1, max_val=2000)
    perm_tol = parse_float_param(body.get("perm_tolerance", 0.0), "perm_tolerance", min_val=0.0)

    entry_path: Optional[Path] = None
    perm_path: Optional[Path] = None
    scan_root = upload_dir
    source_kind = "uploaded_deck"

    if uploaded_files:
        for raw_name, raw_bytes in uploaded_files:
            if not raw_name:
                continue
            target = safe_resolve_under(upload_dir, raw_name.replace("\\", "/"), allowed_extensions=allowed_exts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw_bytes)
        if not entry_filename:
            raise InputValidationError(
                "entry_filename is required when uploading deck files.",
                error_fields=[{"field": "entry_filename", "reason": "必须指定主 .DATA 文件名"}],
            )
        entry_path = safe_resolve_under(upload_dir, entry_filename, allowed_extensions=allowed_exts)
        if perm_inc_filename:
            perm_path = safe_resolve_under(upload_dir, perm_inc_filename, allowed_extensions=allowed_exts)
    elif parse_bool_param(body.get("use_synthetic_demo", False), "use_synthetic_demo"):
        source_kind = "synthetic_demo"
        d_p, p_p, _ = create_synthetic_real_format_deck(upload_dir)
        entry_path = d_p
        _ = p_p
    elif parse_bool_param(body.get("use_egg_deck", False), "use_egg_deck"):
        source_kind = "egg_reference"
        if not DEFAULT_EGG_DECK.is_file():
            raise FileNotFoundError("Egg reference deck not found at {}".format(DEFAULT_EGG_DECK))
        entry_path = DEFAULT_EGG_DECK
        scan_root = DEFAULT_EGG_DECK.parent.parent
    else:
        rel_path = str(body.get("deck_rel_path") or "").strip()
        if not rel_path:
            # Try seeded REAL_MINI.DATA inside uploads
            cand = upload_dir / "REAL_MINI.DATA"
            if cand.is_file():
                entry_path = cand
                source_kind = "project_upload"
            else:
                raise InputValidationError(
                    "Provide uploaded deck files, deck_rel_path, or use_synthetic_demo=true.",
                    error_fields=[{"field": "deck_rel_path", "reason": "请选择或上传 .DATA 模型文件"}],
                )
        else:
            entry_path = safe_resolve_under(upload_dir, rel_path, allowed_extensions=allowed_exts)
            if not entry_path.is_file():
                raise PathSafetyError("Deck file not found under project uploads: {}".format(rel_path))
        p_rel = str(body.get("perm_inc_rel_path") or "").strip()
        if p_rel:
            perm_path = safe_resolve_under(upload_dir, p_rel, allowed_extensions=allowed_exts)
            if not perm_path.is_file():
                raise PathSafetyError("PERM include file not found under project uploads: {}".format(p_rel))

    assert entry_path is not None
    # Mandatory recursive INCLUDE containment scan BEFORE calling read_eclipse_deck
    included_paths = scan_eclipse_includes_safe(entry_path, scan_root, allowed_extensions=allowed_exts)
    raw_deck = read_eclipse_deck(entry_path)
    state0, model, schedule = init_eclipse_problem_ad(
        raw_deck,
        perm_inc_path=perm_path,
        step_limit=step_limit,
        perm_tolerance=perm_tol,
    )
    deck_si = convert_deck_units(raw_deck)
    setup = SimulationSetup(model=model, schedule=schedule, state0=state0)
    well_coords = _extract_well_coords_xy(setup)
    audit_warnings = audit_eclipse_deck(included_paths, deck_si, setup)

    n_cells = int(model.G.cells.num)
    run_ref_ad = parse_bool_param(body.get("run_ref_ad", n_cells <= 250), "run_ref_ad")
    ref_summary = None
    states_ref = None
    if run_ref_ad:
        _, states_ref, _ = simulate_schedule_ad(state0, model, schedule)
        ref_summary = _compute_well_trajectory_summary(states_ref, schedule)

    wells_list = list(schedule.control[0].W or [])
    wells_meta = [
        {
            "well_idx": int(i),
            "name": str(w.name),
            "sign": int(w.sign),
            "role": "injector" if int(w.sign) > 0 else "producer",
            "n_cells": int(np.asarray(w.cells).size),
            "x": float(well_coords[i, 0]),
            "y": float(well_coords[i, 1]),
            "z": float(well_coords[i, 2]),
        }
        for i, w in enumerate(wells_list)
    ]

    cart_dims = tuple(int(v) for v in (deck_si.get("RUNSPEC", {}).get("cartDims") or (n_cells, 1, 1)))
    poro = np.asarray(model.rock.poro, dtype=np.float64).ravel()
    perm_md = np.asarray(model.rock.perm, dtype=np.float64) / 9.86923266716013e-16
    swof_raw = (deck_si.get("PROPS", {}).get("SWOF") or [np.zeros((0, 4))])[0]
    swof_arr = np.asarray(swof_raw, dtype=np.float64)

    grid_summary = {
        "cart_dims": list(cart_dims),
        "n_total_cells": int(np.prod(cart_dims)),
        "n_active_cells": n_cells,
        "poro_mean": round(float(np.mean(poro)), 4),
        "permx_min_md": round(float(np.min(perm_md[:, 0])), 2),
        "permx_max_md": round(float(np.max(perm_md[:, 0])), 2),
    }
    fluid_summary = {
        "swof_rows": swof_arr.tolist() if swof_arr.size else [],
        "swof_preview": {
            "sw": swof_arr[:, 0].tolist() if swof_arr.ndim == 2 and swof_arr.shape[0] > 0 else [],
            "krw": swof_arr[:, 1].tolist() if swof_arr.ndim == 2 and swof_arr.shape[0] > 0 else [],
            "kro": swof_arr[:, 2].tolist() if swof_arr.ndim == 2 and swof_arr.shape[0] > 0 else [],
        },
        "has_pvtw": "PVTW" in (deck_si.get("PROPS") or {}),
        "has_pvdo": "PVDO" in (deck_si.get("PROPS") or {}),
        "has_pvcdo": "PVCDO" in (deck_si.get("PROPS") or {}),
    }
    dts_days = np.asarray(schedule.step.val, dtype=np.float64) / float(day)
    schedule_summary = {
        "n_steps": int(dts_days.size),
        "total_days": round(float(np.sum(dts_days)), 2),
        "wells": wells_meta,
    }

    series_arrays: Optional[Dict[str, np.ndarray]] = None
    if ref_summary is not None:
        series_arrays = {
            "t_days": ref_summary["t_days"],
            "well_names": np.asarray(ref_summary["well_names"]),
            "qO": ref_summary["qO"],
            "qW": ref_summary["qW"],
            "bhp": ref_summary["bhp"],
            "fopr": ref_summary["fopr"],
            "fwpr": ref_summary["fwpr"],
            "fwct": ref_summary["fwct"],
        }

    art_meta = save_artifact(
        project_id,
        stage=0,
        kind="deck_model",
        parent_ids=[],
        summary_meta={
            "source_kind": source_kind,
            "entry_filename": entry_path.name,
            "included_files": [p.name for p in included_paths],
            "grid_summary": grid_summary,
            "schedule_summary": schedule_summary,
            "audit_warnings": audit_warnings,
        },
        payload_obj={
            "setup": setup,
            "deck_si": deck_si,
            "well_coords": well_coords,
            "states_ref": states_ref,
            "entry_path": str(entry_path),
        },
        series_arrays=series_arrays,
        workspaces_root=workspaces_root,
    )

    return sanitize_json_value({
        "ok": True,
        "artifact_id": art_meta["artifact_id"],
        "artifact": art_meta,
        "grid_summary": grid_summary,
        "fluid_summary": fluid_summary,
        "schedule_summary": schedule_summary,
        "audit_warnings": audit_warnings,
    })


# ---------------------------------------------------------------------------
# Stage 1B: Dirty-Data Observation Importer & Interactive Masking
# ---------------------------------------------------------------------------

def _build_obs_preview(obs: ObservedWellData, schedule: Any, qc_summary: Dict[str, Any]) -> Dict[str, Any]:
    dts_days = np.cumsum(np.asarray(schedule.step.val, dtype=np.float64).ravel()) / float(day)
    n_steps = int(obs.n_steps)
    nw = int(obs.nw)
    outlier_set = {
        (str(it["well"]), int(it["step"]), str(it["channel"]))
        for it in (qc_summary.get("detected_outliers") or [])
    }
    conflict_set = {
        (str(it["well"]), int(it["step"]))
        for it in (qc_summary.get("shutin_conflicts") or [])
    }

    rows: List[Dict[str, Any]] = []
    for s in range(min(n_steps, 60)):
        for k in range(nw):
            wn = obs.well_names[k]
            sign = int(obs.signs[k])
            qo_val = None if not np.isfinite(obs.qOs[s, k]) else ((-obs.qOs[s, k] * float(day)) if sign < 0 else (obs.qOs[s, k] * float(day)))
            qw_val = None if not np.isfinite(obs.qWs[s, k]) else ((-obs.qWs[s, k] * float(day)) if sign < 0 else (obs.qWs[s, k] * float(day)))
            bhp_val = None if not np.isfinite(obs.bhp[s, k]) else (obs.bhp[s, k] / float(barsa))
            fw_val = None if not np.isfinite(obs.fw[s, k]) else float(obs.fw[s, k])
            rows.append({
                "step": int(s),
                "day": round(float(dts_days[s]), 2),
                "well": wn,
                "sign": sign,
                "open": bool(obs.status[s, k]),
                "shutin_conflict": (wn, int(s)) in conflict_set,
                "qOs": qo_val,
                "qWs": qw_val,
                "bhp": bhp_val,
                "fw": fw_val,
                "masked": {
                    "qOs": bool(obs.mask_qOs[s, k]) if obs.mask_qOs is not None else False,
                    "qWs": bool(obs.mask_qWs[s, k]) if obs.mask_qWs is not None else False,
                    "bhp": bool(obs.mask_bhp[s, k]) if obs.mask_bhp is not None else False,
                    "fw": bool(obs.mask_fw[s, k]) if obs.mask_fw is not None else False,
                },
                "outlier": {
                    "qOs": (wn, int(s), "qOs") in outlier_set,
                    "qWs": (wn, int(s), "qWs") in outlier_set,
                    "bhp": (wn, int(s), "bhp") in outlier_set,
                    "fw": (wn, int(s), "fw") in outlier_set,
                },
            })
    return {
        "n_steps": n_steps,
        "well_names": list(obs.well_names),
        "preview_rows": rows,
        "valid_counts": {
            "qOs": int(np.sum(np.isfinite(obs.qOs) & (~obs.mask_qOs if obs.mask_qOs is not None else True))),
            "qWs": int(np.sum(np.isfinite(obs.qWs) & (~obs.mask_qWs if obs.mask_qWs is not None else True))),
            "bhp": int(np.sum(np.isfinite(obs.bhp) & (~obs.mask_bhp if obs.mask_bhp is not None else True))),
            "fw": int(np.sum(np.isfinite(obs.fw) & (~obs.mask_fw if obs.mask_fw is not None else True))),
        },
    }


def import_observations_for_project(
    project_id: str,
    *,
    csv_bytes: Optional[bytes] = None,
    csv_filename: Optional[str] = None,
    json_body: Optional[Dict[str, Any]] = None,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Import dirty CSV or WCONHIST well observations aligned to a ``deck_model`` artifact."""
    pdir = get_project_dir(project_id, workspaces_root=workspaces_root)
    upload_dir = pdir / "uploads"
    body = dict(json_body or {})

    deck_aid = str(body.get("deck_artifact_id") or "").strip()
    if not deck_aid:
        raise InputValidationError(
            "deck_artifact_id is required.",
            error_fields=[{"field": "deck_artifact_id", "reason": "请先导入油藏模型 (Deck)"}],
        )
    deck_payload = load_artifact_payload(project_id, deck_aid, workspaces_root=workspaces_root)
    setup: SimulationSetup = deck_payload["setup"]
    wells = list(setup.schedule.control[0].W or [])
    wnames = [str(w.name) for w in wells]
    wsigns = [int(w.sign) for w in wells]

    source = str(body.get("source") or ("csv_upload" if csv_bytes is not None else "synthetic_dirty")).strip()
    rate_unit = str(body.get("rate_unit") or "m3/d")
    bhp_unit = str(body.get("bhp_unit") or "bar")
    sign_conv = str(body.get("producer_sign_convention") or "positive_surface")
    outlier_z = parse_float_param(body.get("outlier_z_thresh", 4.0), "outlier_z_thresh", min_val=1.5, max_val=20.0)
    derive_fw = parse_bool_param(body.get("derive_fw", True), "derive_fw")
    column_map = body.get("column_map") if isinstance(body.get("column_map"), dict) else None

    if csv_bytes is not None:
        if len(csv_bytes) > CSV_UPLOAD_MAX_BYTES:
            raise InputValidationError("CSV upload exceeds 50 MB limit.")
        fn = csv_filename or "observations.csv"
        csv_path = safe_resolve_under(upload_dir, fn, allowed_extensions=(".csv", ".txt", ".tsv"))
        csv_path.write_bytes(csv_bytes)
        with np.errstate(invalid="ignore"):
            obs, qc_summary = load_observed_well_data_from_csv(
                csv_path,
                setup.schedule,
                wnames,
                wsigns,
                column_map=column_map,
                rate_unit=rate_unit,
                bhp_unit=bhp_unit,
                producer_sign_convention=sign_conv,
                outlier_z_thresh=outlier_z,
                derive_fw=derive_fw,
            )
    elif source == "csv_artifact":
        rel_csv = str(body.get("csv_rel_path") or "dirty_obs.csv")
        csv_path = safe_resolve_under(upload_dir, rel_csv, allowed_extensions=(".csv", ".txt", ".tsv"))
        with np.errstate(invalid="ignore"):
            obs, qc_summary = load_observed_well_data_from_csv(
                csv_path,
                setup.schedule,
                wnames,
                wsigns,
                column_map=column_map,
                rate_unit=rate_unit,
                bhp_unit=bhp_unit,
                producer_sign_convention=sign_conv,
                outlier_z_thresh=outlier_z,
                derive_fw=derive_fw,
            )
    elif source == "wconhist":
        states_ref = deck_payload.get("states_ref")
        if states_ref is None:
            _, states_ref, _ = simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
        obs = ObservedWellData.from_states(states_ref, derive_fw=derive_fw)
        qc_summary = {
            "matched_rows": int(obs.n_steps * obs.nw),
            "n_steps": int(obs.n_steps),
            "n_wells": int(obs.nw),
            "unknown_wells": [],
            "missing_pct_by_channel": {"qWs": 0.0, "qOs": 0.0, "bhp": 0.0, "fw": 0.0},
            "shutin_count": int(np.sum(~obs.status)),
            "shutin_conflicts": [],
            "detected_outliers": [],
            "n_outliers": 0,
        }
    else:
        cand_csv = upload_dir / "dirty_obs.csv"
        if not cand_csv.is_file():
            _, _, cand_csv = create_synthetic_real_format_deck(upload_dir)
        with np.errstate(invalid="ignore"):
            obs, qc_summary = load_observed_well_data_from_csv(
                cand_csv,
                setup.schedule,
                wnames,
                wsigns,
                column_map=column_map,
                rate_unit=rate_unit,
                bhp_unit=bhp_unit,
                producer_sign_convention=sign_conv,
                outlier_z_thresh=outlier_z,
                derive_fw=derive_fw,
            )

    prev = _build_obs_preview(obs, setup.schedule, qc_summary)
    art_meta = save_artifact(
        project_id,
        stage=1,
        kind="obs_dataset",
        parent_ids=[deck_aid],
        summary_meta={
            "source": source,
            "deck_artifact_id": deck_aid,
            "qc_summary": qc_summary,
            "valid_counts": prev["valid_counts"],
        },
        payload_obj={
            "obs": obs,
            "qc_summary": qc_summary,
            "deck_artifact_id": deck_aid,
        },
        workspaces_root=workspaces_root,
    )
    return sanitize_json_value({
        "ok": True,
        "obs_artifact_id": art_meta["artifact_id"],
        "artifact": art_meta,
        "n_steps": prev["n_steps"],
        "well_names": prev["well_names"],
        "qc_summary": qc_summary,
        "valid_counts": prev["valid_counts"],
        "preview_rows": prev["preview_rows"],
    })


def update_observation_masks_for_project(
    project_id: str,
    obs_artifact_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Update boolean observation masks and return a new masked ``obs_dataset`` artifact."""
    obs_payload = load_artifact_payload(project_id, obs_artifact_id, workspaces_root=workspaces_root)
    obs: ObservedWellData = obs_payload["obs"]
    qc_summary: Dict[str, Any] = dict(obs_payload.get("qc_summary") or {})
    deck_aid = str(obs_payload["deck_artifact_id"])
    deck_payload = load_artifact_payload(project_id, deck_aid, workspaces_root=workspaces_root)
    setup: SimulationSetup = deck_payload["setup"]

    n_steps, nw = obs.n_steps, obs.nw
    masks = {
        "qWs": np.zeros((n_steps, nw), dtype=bool) if obs.mask_qWs is None else obs.mask_qWs.copy(),
        "qOs": np.zeros((n_steps, nw), dtype=bool) if obs.mask_qOs is None else obs.mask_qOs.copy(),
        "bhp": np.zeros((n_steps, nw), dtype=bool) if obs.mask_bhp is None else obs.mask_bhp.copy(),
        "fw": np.zeros((n_steps, nw), dtype=bool) if obs.mask_fw is None else obs.mask_fw.copy(),
    }

    if body.get("mask_outliers"):
        for item in (qc_summary.get("detected_outliers") or []):
            wn = str(item.get("well", ""))
            ch = str(item.get("channel", ""))
            st = int(item.get("step", -1))
            if wn in obs.well_names and ch in masks and 0 <= st < n_steps:
                w_idx = obs.well_names.index(wn)
                masks[ch][st, w_idx] = True

    if body.get("mask_shutin_bhp"):
        shutin = ~obs.status
        masks["bhp"][shutin] = True
        masks["qWs"][shutin] = True
        masks["qOs"][shutin] = True

    for upd in (body.get("updates") or []):
        if not isinstance(upd, dict):
            continue
        wn = str(upd.get("well", ""))
        ch = str(upd.get("channel", ""))
        st = parse_int_param(upd.get("step"), "step", min_val=0, max_val=n_steps - 1)
        if wn not in obs.well_names:
            raise InputValidationError("Unknown well name in mask update: {!r}".format(wn))
        if ch not in masks:
            raise InputValidationError("Unsupported mask channel: {!r}".format(ch))
        w_idx = obs.well_names.index(wn)
        masks[ch][st, w_idx] = bool(upd.get("masked", True))

    new_obs = ObservedWellData(
        qWs=obs.qWs.copy(),
        qOs=obs.qOs.copy(),
        bhp=obs.bhp.copy(),
        fw=obs.fw.copy(),
        status=obs.status.copy(),
        signs=obs.signs.copy(),
        well_names=list(obs.well_names),
        mask_qWs=masks["qWs"],
        mask_qOs=masks["qOs"],
        mask_bhp=masks["bhp"],
        mask_fw=masks["fw"],
    )
    prev = _build_obs_preview(new_obs, setup.schedule, qc_summary)
    art_meta = save_artifact(
        project_id,
        stage=1,
        kind="obs_dataset",
        parent_ids=[obs_artifact_id],
        summary_meta={
            "source": "masked_update",
            "deck_artifact_id": deck_aid,
            "qc_summary": qc_summary,
            "valid_counts": prev["valid_counts"],
        },
        payload_obj={
            "obs": new_obs,
            "qc_summary": qc_summary,
            "deck_artifact_id": deck_aid,
        },
        workspaces_root=workspaces_root,
    )
    return sanitize_json_value({
        "ok": True,
        "obs_artifact_id": art_meta["artifact_id"],
        "artifact": art_meta,
        "valid_counts": prev["valid_counts"],
        "preview_rows": prev["preview_rows"],
    })


# ---------------------------------------------------------------------------
# Stage 1C: Joint History Matching + RelPerm Inversion
# ---------------------------------------------------------------------------

def _execute_stage1_calibrate(
    project_id: str,
    validated: Dict[str, Any],
    *,
    ctx: Optional[JobContext] = None,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    deck_payload = load_artifact_payload(project_id, validated["deck_artifact_id"], workspaces_root=workspaces_root)
    obs_payload = load_artifact_payload(project_id, validated["obs_artifact_id"], workspaces_root=workspaces_root)
    setup_base: SimulationSetup = deck_payload["setup"]
    coords: np.ndarray = deck_payload["well_coords"]
    obs: ObservedWellData = obs_payload["obs"]

    topo_cfg = validated["topology_init"]
    wells = list(setup_base.schedule.control[0].W or [])
    if topo_cfg.get("custom_edges"):
        edges = np.asarray(topo_cfg["custom_edges"], dtype=np.intp)
    else:
        edges = _generate_default_edges(wells, coords, mode=topo_cfg["mode"])

    gpsnet = build_dead_end_free_gpsnet(
        setup_base.model,
        wells,
        edges=edges,
        n_interior=topo_cfg["nc_per_edge"],
        p0=float(np.mean(setup_base.state0.pressure)),
        s0=np.mean(setup_base.state0.s, axis=0),
        fluid=setup_base.model.fluid,
        well_coords=coords,
    )
    from pymrst.opt.network_topology import dead_end_free_simulation_setup
    net_setup = dead_end_free_simulation_setup(gpsnet, setup_base.schedule)

    obj_cfg = validated["objective"]
    obj = RobustHistoryMatchObjective(
        observed=obs,
        loss_type=obj_cfg["loss_type"],
        huber_delta=obj_cfg["huber_delta"],
        normalization=obj_cfg["normalization"],
        fw_weight=obj_cfg["fw_weight"],
        match_only_producers=obj_cfg["match_only_producers"],
    )

    rp_cfg = validated["relperm"]
    rp_spec = None
    if rp_cfg["mode"] != "none":
        rp_spec = RelPermSpec(
            mode=rp_cfg["mode"],
            base_fluid=setup_base.model.fluid,
            active_params=rp_cfg["active_params"],
            box_lims=rp_cfg["box_lims"],
        )

    cal_cfg = validated["calibrator"]
    calibrator = GPSNetCalibrator(
        gpsnet,
        net_setup,
        obj,
        relperm_spec=rp_spec,
        base_fluid=net_setup.model.fluid,
        include_pv=cal_cfg["include_pv"],
        include_wi=cal_cfg["include_wi"],
        include_trans=cal_cfg["include_trans"],
        pv_relative_limits=cal_cfg["pv_relative_limits"],
        wi_relative_limits=cal_cfg["wi_relative_limits"],
        t_relative_limits=cal_cfg["t_relative_limits"],
        pv_scaling=cal_cfg["pv_scaling"],
        wi_scaling=cal_cfg["wi_scaling"],
        t_scaling=cal_cfg["t_scaling"],
        prior_weights=cal_cfg["prior_weights"],
    )

    conv_iters: List[int] = []
    conv_total: List[float] = []
    conv_data: List[float] = []

    def _step_cb(ev: Dict[str, Any]) -> None:
        if ctx is not None:
            ctx.check_cancelled()
        if ev.get("record_type") == "iter":
            it_i = int(ev.get("iter_idx", len(conv_iters)))
            dm = float(ev.get("data_misfit", ev.get("misfit", 0.0)))
            tm = float(ev.get("misfit", dm))
            conv_iters.append(it_i)
            conv_data.append(dm)
            conv_total.append(tm)
            if ctx is not None:
                ctx.update_progress(
                    stage="calibrating",
                    iter_num=it_i,
                    max_iter=int(cal_cfg["maxiter"]),
                    metric_label="data_misfit",
                    metric_val=round(dm, 5),
                    log_line="[iter {:3d}] data_misfit={:.4e} total={:.4e}".format(it_i, dm, tm),
                )

    res = calibrator.run(
        maxiter=int(cal_cfg["maxiter"]),
        maxfun=int(cal_cfg["maxfun"]),
        step_callback=_step_cb,
    )

    _, states_init, _ = fast_simulate_schedule_ad(
        net_setup.state0, net_setup.model, net_setup.schedule
    )
    init_sum = _compute_well_trajectory_summary(states_init, net_setup.schedule)
    opt_sum = _compute_well_trajectory_summary(res.opt_states, res.opt_setup.schedule)

    prod_mask = obs.signs < 0
    qo_obs_f = np.sum(np.where(np.isfinite(obs.qOs[:, prod_mask]), np.maximum(-obs.qOs[:, prod_mask] * float(day), 0.0), np.nan), axis=1)
    qw_obs_f = np.sum(np.where(np.isfinite(obs.qWs[:, prod_mask]), np.maximum(-obs.qWs[:, prod_mask] * float(day), 0.0), np.nan), axis=1)
    fwct_obs_f = np.where((qo_obs_f + qw_obs_f) > 1e-6, qw_obs_f / np.maximum(qo_obs_f + qw_obs_f, 1e-6), np.nan)

    fopr_init_rmse = _rmse(init_sum["fopr"], qo_obs_f)
    fopr_opt_rmse = _rmse(opt_sum["fopr"], qo_obs_f)
    fwct_opt_rmse = _rmse(opt_sum["fwct"], fwct_obs_f)

    # Parameter bound hits & parameter rows
    param_rows: List[Dict[str, Any]] = []
    bound_hits: List[str] = []
    for p_idx, pval in enumerate(np.asarray(res.opt_pvec, dtype=np.float64).tolist()):
        hit = "lower" if pval <= 0.02 else ("upper" if pval >= 0.98 else "ok")
        if hit != "ok":
            bound_hits.append("p[{}]: {}".format(p_idx, hit))
        param_rows.append({
            "idx": int(p_idx),
            "init_scaled": round(float(res.init_pvec[p_idx]), 4),
            "opt_scaled": round(float(pval), 4),
            "bound_status": hit,
        })

    # Per-well drilldown payload
    wells_drilldown: List[Dict[str, Any]] = []
    for k, wn in enumerate(obs.well_names):
        is_prod = int(obs.signs[k]) < 0
        obs_arr = (-obs.qOs[:, k] * float(day)) if is_prod else (obs.bhp[:, k] / float(barsa))
        init_arr = init_sum["qO"][:, k] if is_prod else init_sum["bhp"][:, k]
        cal_arr = opt_sum["qO"][:, k] if is_prod else opt_sum["bhp"][:, k]
        wells_drilldown.append({
            "name": wn,
            "metric": "qO [m3/d]" if is_prod else "BHP [bar]",
            "obs": [None if not np.isfinite(v) else float(v) for v in obs_arr.tolist()],
            "init": init_arr.tolist(),
            "cal": cal_arr.tolist(),
        })

    relperm_curves = _evaluate_relperm_curves(net_setup.model.fluid, res.opt_setup.model.fluid)
    misfit_recompute_diff = float(res.misfit_recompute_diff)

    art_meta = save_artifact(
        project_id,
        stage=1,
        kind="calibrated_net",
        parent_ids=[validated["deck_artifact_id"], validated["obs_artifact_id"]],
        summary_meta={
            "misfit_init": float(res.misfit_init),
            "misfit_opt": float(res.misfit_opt),
            "data_misfit_opt": float(res.data_misfit_opt),
            "fopr_init_rmse": fopr_init_rmse,
            "fopr_opt_rmse": fopr_opt_rmse,
            "fwct_opt_rmse": fwct_opt_rmse,
            "n_evals": int(res.n_evals),
            "n_bound_hits": len(bound_hits),
            "relperm_mode": rp_cfg["mode"],
        },
        payload_obj={
            "gpsnet": gpsnet,
            "setup": res.opt_setup,
            "well_coords": coords,
            "opt_states": res.opt_states,
            "opt_relperm_values": res.opt_relperm_values,
            "relperm_spec": rp_spec,
            "obs": obs,
            "deck_artifact_id": validated["deck_artifact_id"],
            "obs_artifact_id": validated["obs_artifact_id"],
        },
        series_arrays={
            "t_days": opt_sum["t_days"],
            "well_names": np.asarray(obs.well_names),
            "fopr_init": init_sum["fopr"],
            "fopr_opt": opt_sum["fopr"],
            "fopr_obs": qo_obs_f,
            "fwpr_opt": opt_sum["fwpr"],
            "fwct_opt": opt_sum["fwct"],
            "qO_opt": opt_sum["qO"],
            "qW_opt": opt_sum["qW"],
            "bhp_opt": opt_sum["bhp"],
        },
        workspaces_root=workspaces_root,
    )
    if ctx is not None:
        ctx.emit_artifact(art_meta["artifact_id"])

    return sanitize_json_value({
        "ok": True,
        "cal_artifact_id": art_meta["artifact_id"],
        "artifact": art_meta,
        "summary_cards": [
            {"label": "总拟合目标函数", "value": float(res.misfit_opt), "unit": "", "delta": "init {:.4g}".format(float(res.misfit_init))},
            {"label": "FOPR RMSE", "value": fopr_opt_rmse, "unit": "m3/d", "delta": "init {:.2f}".format(fopr_init_rmse)},
            {"label": "FWCT RMSE", "value": fwct_opt_rmse, "unit": "", "delta": rp_cfg["mode"]},
            {"label": "参数贴边数", "value": len(bound_hits), "unit": "项", "delta": "recompute Δ {:.1e}".format(misfit_recompute_diff)},
        ],
        "convergence": {
            "x": conv_iters,
            "traces": [
                {"name": "Data Misfit", "y": conv_data, "color": "#0284c7"},
                {"name": "Total Obj", "y": conv_total, "color": "#0d9488", "dashed": True},
            ],
            "x_label": "L-BFGS-B Iteration",
        },
        "field_series": {
            "x": opt_sum["t_days"].tolist(),
            "p50": opt_sum["fopr"].tolist(),
            "traces": [
                {"name": "Initial GPSNet", "y": init_sum["fopr"].tolist(), "color": "#94a3b8", "dashed": True},
                {"name": "Calibrated GPSNet", "y": opt_sum["fopr"].tolist(), "color": "#0284c7"},
            ],
            "obs": [None if not np.isfinite(v) else float(v) for v in qo_obs_f.tolist()],
            "x_label": "Time [days]",
        },
        "per_well": {"t_days": opt_sum["t_days"].tolist(), "metric": "Rate / BHP", "wells": wells_drilldown},
        "relperm_curves": relperm_curves,
        "parameter_rows": param_rows[:60],
        "graph_view": _graph_view_from_gpsnet(gpsnet, coords),
        "diagnostics": {
            "misfit_recompute_diff": misfit_recompute_diff,
            "bound_hits": bound_hits,
            "success": bool(res.success),
            "n_evals": int(res.n_evals),
            "opt_relperm_values": res.opt_relperm_values,
        },
    })


def validate_stage1_params(body: Dict[str, Any]) -> Dict[str, Any]:
    error_fields: List[Dict[str, str]] = []
    deck_aid = str(body.get("deck_artifact_id") or "").strip()
    obs_aid = str(body.get("obs_artifact_id") or "").strip()
    if not deck_aid:
        error_fields.append({"field": "deck_artifact_id", "reason": "缺少已导入的模型产物"})
    if not obs_aid:
        error_fields.append({"field": "obs_artifact_id", "reason": "缺少观测数据产物"})

    topo_raw = body.get("topology_init") or {}
    topo_mode = parse_choice_param(str(topo_raw.get("mode", "all_to_all")), "topology_init.mode", ("all_to_all", "k_nearest_xy", "custom"))
    nc_edge = parse_int_param(topo_raw.get("nc_per_edge", 6), "topology_init.nc_per_edge", min_val=2, max_val=24)

    cal_raw = body.get("calibrator") or {}
    maxiter = parse_int_param(cal_raw.get("maxiter", 20), "calibrator.maxiter", min_val=1, max_val=300)
    maxfun = parse_int_param(cal_raw.get("maxfun", max(maxiter * 2, 40)), "calibrator.maxfun", min_val=2, max_val=600)

    def _lims(key: str, default: Tuple[float, float]) -> Tuple[float, float]:
        val = cal_raw.get(key, default)
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise InputValidationError("{} must be [lo, hi].".format(key), error_fields=[{"field": key, "reason": "必须为长度 2 的上下限"}])
        lo = parse_float_param(val[0], key + "[0]", min_val=1e-6)
        hi = parse_float_param(val[1], key + "[1]", min_val=1e-6)
        if lo >= hi:
            raise InputValidationError("{} lower bound must be < upper bound.".format(key), error_fields=[{"field": key, "reason": "下限必须小于上限"}])
        return (lo, hi)

    pv_lims = _lims("pv_relative_limits", (0.05, 5.0))
    wi_lims = _lims("wi_relative_limits", (0.05, 10.0))
    t_lims = _lims("t_relative_limits", (0.01, 20.0))

    rp_raw = body.get("relperm") or {}
    rp_mode = parse_choice_param(str(rp_raw.get("mode", "swof")), "relperm.mode", ("none", "swof", "corey"))
    active_params = list(rp_raw.get("active_params") or ["swcr", "sowcr", "krw", "kro"])
    for ap in active_params:
        if ap not in CANONICAL_RELPERM_PARAMS:
            error_fields.append({"field": "relperm.active_params", "reason": "未知相渗参数 {}".format(ap)})

    raw_box = rp_raw.get("box_lims") or {}
    box_lims: Dict[str, Tuple[float, float]] = {}
    for k, v in raw_box.items():
        if k not in CANONICAL_RELPERM_PARAMS or not isinstance(v, (list, tuple)) or len(v) != 2:
            continue
        lo = parse_float_param(v[0], "box_lims." + k + "[0]")
        hi = parse_float_param(v[1], "box_lims." + k + "[1]")
        if lo >= hi:
            error_fields.append({"field": "box_lims_" + k, "reason": "{} 下限须小于上限".format(k)})
        box_lims[k] = (lo, hi)

    swcr_hi = box_lims.get("swcr", (0.05, 0.35))[1] if "swcr" in active_params else 0.15
    sowcr_hi = box_lims.get("sowcr", (0.05, 0.35))[1] if "sowcr" in active_params else 0.15
    if (swcr_hi + sowcr_hi) > 0.95:
        error_fields.append({"field": "box_lims_sowcr", "reason": "swcr_max + sowcr_max 必须 <= 0.95"})
    for exp_k in ("nw", "no"):
        if exp_k in active_params and exp_k in box_lims and box_lims[exp_k][0] < 1.0:
            error_fields.append({"field": "box_lims_" + exp_k, "reason": "{} 下限必须 >= 1.0".format(exp_k)})

    if error_fields:
        raise InputValidationError(
            "Stage 1 calibration parameters failed validation: " + "; ".join(e["reason"] for e in error_fields),
            error_fields=error_fields,
        )

    obj_raw = body.get("objective") or {}
    return {
        "deck_artifact_id": deck_aid,
        "obs_artifact_id": obs_aid,
        "topology_init": {
            "mode": topo_mode,
            "nc_per_edge": nc_edge,
            "custom_edges": topo_raw.get("custom_edges"),
        },
        "calibrator": {
            "include_pv": parse_bool_param(cal_raw.get("include_pv", True), "include_pv"),
            "include_wi": parse_bool_param(cal_raw.get("include_wi", True), "include_wi"),
            "include_trans": parse_bool_param(cal_raw.get("include_trans", True), "include_trans"),
            "pv_relative_limits": pv_lims,
            "wi_relative_limits": wi_lims,
            "t_relative_limits": t_lims,
            "pv_scaling": parse_choice_param(str(cal_raw.get("pv_scaling", "linear")), "pv_scaling", ("linear", "log")),
            "wi_scaling": parse_choice_param(str(cal_raw.get("wi_scaling", "log")), "wi_scaling", ("linear", "log")),
            "t_scaling": parse_choice_param(str(cal_raw.get("t_scaling", "log")), "t_scaling", ("linear", "log")),
            "prior_weights": parse_float_param(cal_raw.get("prior_weights", 1e-4), "prior_weights", min_val=0.0),
            "maxiter": maxiter,
            "maxfun": maxfun,
        },
        "objective": {
            "loss_type": parse_choice_param(str(obj_raw.get("loss_type", "huber")), "loss_type", ("huber", "l2")),
            "huber_delta": parse_float_param(obj_raw.get("huber_delta", 1.5), "huber_delta", min_val=1e-4),
            "normalization": parse_choice_param(
                str(obj_raw.get("normalization", "valid_time_weighted")),
                "normalization",
                ("valid_time_weighted", "match_observed_ow"),
            ),
            "fw_weight": parse_float_param(obj_raw.get("fw_weight", 1.0), "fw_weight", min_val=0.0),
            "match_only_producers": parse_bool_param(obj_raw.get("match_only_producers", True), "match_only_producers"),
        },
        "relperm": {
            "mode": rp_mode,
            "active_params": active_params,
            "box_lims": box_lims if box_lims else None,
        },
        "async": parse_bool_param(body.get("async", False), "async"),
    }


def run_stage1_calibrate_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], int]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    validated = validate_stage1_params(body)
    if validated["async"]:
        def _worker(ctx: JobContext) -> Dict[str, Any]:
            return _execute_stage1_calibrate(project_id, validated, ctx=ctx, workspaces_root=workspaces_root)
        resp = submit_custom_job(
            "studio_stage1_calibrate",
            validated,
            _worker,
            project_id=project_id,
            stage_label="calibrating",
        )
        return resp, 202
    res = _execute_stage1_calibrate(project_id, validated, ctx=None, workspaces_root=workspaces_root)
    return res, 200


# ---------------------------------------------------------------------------
# Stage 2: Custom Dead-End-Free Topology, Pruning & Split Factors
# ---------------------------------------------------------------------------

def build_stage2_topology_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    deck_aid = str(body.get("deck_artifact_id") or "").strip()
    if not deck_aid:
        raise InputValidationError("deck_artifact_id is required.", error_fields=[{"field": "deck_artifact_id", "reason": "缺少模型产物"}])
    deck_payload = load_artifact_payload(project_id, deck_aid, workspaces_root=workspaces_root)
    setup_base: SimulationSetup = deck_payload["setup"]
    coords: np.ndarray = deck_payload["well_coords"]
    wells = list(setup_base.schedule.control[0].W or [])
    nw = len(wells)

    edges_raw = body.get("edges") or []
    if not isinstance(edges_raw, list) or len(edges_raw) == 0:
        raise InputValidationError("edges must be a non-empty list of {u, v, n_channels}.", error_fields=[{"field": "edges", "reason": "至少保留一条井间连通边"}])

    pairs: List[Tuple[int, int]] = []
    n_ch_list: List[int] = []
    for e in edges_raw:
        u = parse_int_param(e.get("u"), "edge.u", min_val=0, max_val=nw - 1)
        v = parse_int_param(e.get("v"), "edge.v", min_val=0, max_val=nw - 1)
        if u == v:
            raise InputValidationError("Self-loop well edge u==v is not allowed.")
        kch = parse_int_param(e.get("n_channels", 1), "edge.n_channels", min_val=1, max_val=4)
        pairs.append((u, v))
        n_ch_list.append(kch)

    n_interior = parse_int_param(body.get("n_interior", 6), "n_interior", min_val=2, max_val=24)
    well_pv_fraction = parse_float_param(body.get("well_pv_fraction", 0.05), "well_pv_fraction", min_val=1e-4, max_val=0.5)

    aq_raw = body.get("aquifer") or {}
    aq_spec = None
    if parse_bool_param(aq_raw.get("enabled", False), "aquifer.enabled"):
        pv_aq = parse_float_param(aq_raw.get("pv_aq", 5.0e4), "aquifer.pv_aq", min_val=1e-3)
        t_aq = parse_float_param(aq_raw.get("T_aq", 1.0e-12), "aquifer.T_aq", min_val=1e-18)
        targets = aq_raw.get("targets", "producers")
        if isinstance(targets, list):
            targets = [parse_int_param(t, "aquifer.targets[]", min_val=0, max_val=nw - 1) for t in targets]
        aq_spec = AquiferSpec(
            pv_aq=pv_aq,
            T_aq=t_aq,
            targets=targets,
            sW0_aq=parse_float_param(aq_raw.get("sW0_aq", 1.0), "aquifer.sW0_aq", min_val=0.0, max_val=1.0),
            lump_T=parse_bool_param(aq_raw.get("lump_T", False), "aquifer.lump_T"),
            allow_incompressible=parse_bool_param(aq_raw.get("allow_incompressible", False), "aquifer.allow_incompressible"),
        )

    try:
        gpsnet = build_dead_end_free_gpsnet(
            setup_base.model,
            wells,
            edges=np.asarray(pairs, dtype=np.intp),
            n_channels=n_ch_list,
            n_interior=n_interior,
            well_pv_fraction=well_pv_fraction,
            p0=float(np.mean(setup_base.state0.pressure)),
            s0=np.mean(setup_base.state0.s, axis=0),
            fluid=setup_base.model.fluid,
            well_coords=coords,
            aquifer=aq_spec,
        )
        val_report = gpsnet.validate_dead_end_free()
    except ValueError as exc:
        raise InputValidationError("Topology validation failed: {}".format(exc))

    art_meta = save_artifact(
        project_id,
        stage=2,
        kind="topology_net",
        parent_ids=[deck_aid],
        summary_meta={
            "n_edges": int(gpsnet.graph.num_edges),
            "has_aquifer": bool(gpsnet.has_aquifer),
            "validation": val_report,
        },
        payload_obj={
            "gpsnet": gpsnet,
            "setup": None,  # built on demand via dead_end_free_simulation_setup
            "deck_artifact_id": deck_aid,
            "well_coords": coords,
        },
        workspaces_root=workspaces_root,
    )
    return sanitize_json_value({
        "ok": True,
        "net_artifact_id": art_meta["artifact_id"],
        "artifact": art_meta,
        "validation": val_report,
        "graph_view": _graph_view_from_gpsnet(gpsnet, coords),
    })


def _resolve_net_from_artifact(
    project_id: str,
    net_artifact_id: str,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Tuple[DeadEndFreeGPSNet, SimulationSetup, np.ndarray, Dict[str, Any]]:
    payload = load_artifact_payload(project_id, net_artifact_id, workspaces_root=workspaces_root)
    gpsnet: DeadEndFreeGPSNet = payload["gpsnet"]
    coords: np.ndarray = (
        payload.get("well_coords")
        if payload.get("well_coords") is not None
        else np.column_stack([
            np.asarray(gpsnet.graph.x_data, dtype=np.float64),
            np.asarray(gpsnet.graph.y_data, dtype=np.float64),
        ])
    )
    setup = payload.get("setup")
    if setup is None:
        deck_payload = load_artifact_payload(project_id, payload["deck_artifact_id"], workspaces_root=workspaces_root)
        base_setup = deck_payload["setup"]
        from pymrst.opt.network_topology import dead_end_free_simulation_setup
        setup = dead_end_free_simulation_setup(gpsnet, base_setup.schedule)
    return gpsnet, setup, coords, payload


def run_stage2_prune_refit_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], int]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    net_aid = str(body.get("net_artifact_id") or "").strip()
    obs_aid = str(body.get("obs_artifact_id") or "").strip()
    if not net_aid or not obs_aid:
        raise InputValidationError("net_artifact_id and obs_artifact_id are required.")

    p_cfg_raw = body.get("pruning_config") or {}
    aq_cfg_raw = body.get("aquifer_config") or {}
    obj_raw = body.get("objective") or {}

    cfg = PruningConfig(
        sparse_mode=parse_choice_param(
            str(p_cfg_raw.get("sparse_mode", "reweighted_l1")),
            "sparse_mode",
            ("l1_phys", "smooth_l1", "scaled_l1", "reweighted_l1"),
        ),
        sparse_weight_T=parse_float_param(p_cfg_raw.get("sparse_weight_T", 0.05), "sparse_weight_T", min_val=0.0),
        sparse_weight_pv=parse_float_param(p_cfg_raw.get("sparse_weight_pv", 0.0), "sparse_weight_pv", min_val=0.0),
        n_prune_rounds=parse_int_param(p_cfg_raw.get("n_prune_rounds", 2), "n_prune_rounds", min_val=1, max_val=8),
        rel_T_thresh=parse_float_param(p_cfg_raw.get("rel_T_thresh", 0.05), "rel_T_thresh", min_val=0.0, max_val=1.0),
        min_T_abs=parse_float_param(p_cfg_raw.get("min_T_abs", 1e-18), "min_T_abs", min_val=0.0),
        rel_flow_thresh=parse_float_param(p_cfg_raw.get("rel_flow_thresh", 0.02), "rel_flow_thresh", min_val=0.0, max_val=1.0),
        require_both_T_and_flow=parse_bool_param(p_cfg_raw.get("require_both_T_and_flow", False), "require_both_T_and_flow"),
        max_prune_fraction_per_round=parse_float_param(p_cfg_raw.get("max_prune_fraction_per_round", 0.35), "max_prune_fraction_per_round", min_val=0.01, max_val=0.95),
        preserve_well_connectivity=parse_bool_param(p_cfg_raw.get("preserve_well_connectivity", True), "preserve_well_connectivity"),
        sparse_maxiter=parse_int_param(p_cfg_raw.get("sparse_maxiter", 15), "sparse_maxiter", min_val=2, max_val=200),
        refit_maxiter=parse_int_param(p_cfg_raw.get("refit_maxiter", 15), "refit_maxiter", min_val=2, max_val=200),
    )
    aq_cfg = AquiferCalibrationConfig(
        include_aquifer_pv=parse_bool_param(aq_cfg_raw.get("include_aquifer_pv", True), "include_aquifer_pv"),
        include_aquifer_trans=parse_bool_param(aq_cfg_raw.get("include_aquifer_trans", True), "include_aquifer_trans"),
    )
    prior_w = parse_float_param(body.get("prior_weights", 1e-4), "prior_weights", min_val=0.0)
    is_async = parse_bool_param(body.get("async", False), "async")

    def _exec(ctx: Optional[JobContext]) -> Dict[str, Any]:
        gpsnet, setup, coords, net_payload = _resolve_net_from_artifact(project_id, net_aid, workspaces_root=workspaces_root)
        obs_payload = load_artifact_payload(project_id, obs_aid, workspaces_root=workspaces_root)
        obs: ObservedWellData = obs_payload["obs"]
        obj = RobustHistoryMatchObjective(
            observed=obs,
            loss_type=parse_choice_param(str(obj_raw.get("loss_type", "huber")), "loss_type", ("huber", "l2")),
            huber_delta=parse_float_param(obj_raw.get("huber_delta", 1.5), "huber_delta", min_val=1e-4),
            fw_weight=parse_float_param(obj_raw.get("fw_weight", 1.0), "fw_weight", min_val=0.0),
        )

        def _pcb(ev: Dict[str, Any]) -> None:
            if ctx is not None:
                ctx.check_cancelled()
                r_num = int(ev.get("round", 0))
                n_r = max(1, int(ev.get("n_prune_rounds", cfg.n_prune_rounds)))
                pct = 100.0 * float(r_num + (0.5 if ev.get("phase") == "sparse_round" else 1.0)) / float(n_r + 1)
                ctx.update_progress(
                    stage=str(ev.get("phase", "prune")),
                    iter_num=r_num + 1,
                    max_iter=n_r + 1,
                    pct=pct,
                    metric_label="data_misfit",
                    metric_val=ev.get("data_misfit"),
                    log_line="Round {}: edges {} -> {} (misfit={})".format(
                        r_num, ev.get("n_edges_before", "?"), ev.get("n_edges_after", "?"), ev.get("data_misfit", "?")
                    ),
                )

        prune_res = prune_and_refit_network(
            gpsnet,
            setup,
            obj,
            config=cfg,
            aquifer_config=aq_cfg if gpsnet.has_aquifer else None,
            prior_weights=prior_w,
            progress_callback=_pcb if ctx is not None else None,
        )

        wells = list(gpsnet.W)
        pruned_overlay: List[Dict[str, Any]] = []
        for orig_e in prune_res.pruned_edge_indices_orig.tolist():
            sp = gpsnet.graph.edge_specs[int(orig_e)]
            pruned_overlay.append({
                "edge_idx": int(orig_e),
                "source": str(wells[int(sp.u)].name),
                "target": str(wells[int(sp.v)].name),
            })

        rounds_table = [
            {
                "round": int(rh["round"]),
                "stage": rh["stage"],
                "n_edges_before": int(rh["n_edges_before"]),
                "n_edges_after": int(rh["n_edges_after"]),
                "n_pruned": int(rh["n_pruned"]),
                "data_misfit_opt": float(rh["data_misfit_opt"]),
                "sparse_loss_opt": float(rh["sparse_loss_opt"]),
            }
            for rh in prune_res.round_history
        ]

        art_meta = save_artifact(
            project_id,
            stage=2,
            kind="pruned_net",
            parent_ids=[net_aid, obs_aid],
            summary_meta={
                "initial_n_edges": int(prune_res.initial_n_edges),
                "final_n_edges": int(prune_res.final_n_edges),
                "n_pruned": int(prune_res.pruned_edge_indices_orig.size),
                "final_data_misfit": float(prune_res.final_calibration_result.data_misfit_opt),
            },
            payload_obj={
                "gpsnet": prune_res.final_network,
                "setup": prune_res.final_setup,
                "well_coords": coords,
                "opt_states": prune_res.final_calibration_result.opt_states,
                "deck_artifact_id": net_payload.get("deck_artifact_id"),
                "obs_artifact_id": obs_aid,
            },
            workspaces_root=workspaces_root,
        )
        if ctx is not None:
            ctx.emit_artifact(art_meta["artifact_id"])

        return sanitize_json_value({
            "ok": True,
            "pruned_net_artifact_id": art_meta["artifact_id"],
            "artifact": art_meta,
            "initial_n_edges": int(prune_res.initial_n_edges),
            "final_n_edges": int(prune_res.final_n_edges),
            "kept_edge_indices_orig": prune_res.kept_edge_indices_orig.tolist(),
            "pruned_edge_indices_orig": prune_res.pruned_edge_indices_orig.tolist(),
            "round_history": rounds_table,
            "graph_view": _graph_view_from_gpsnet(
                prune_res.final_network, coords, pruned_edges=pruned_overlay
            ),
            "calibration_summary": {
                "misfit_init": float(prune_res.initial_calibration_result.misfit_init),
                "final_data_misfit": float(prune_res.final_calibration_result.data_misfit_opt),
                "final_elapsed_s": float(prune_res.final_calibration_result.elapsed_s),
            },
        })

    if is_async:
        resp = submit_custom_job(
            "studio_stage2_prune_refit",
            {"net_artifact_id": net_aid, "obs_artifact_id": obs_aid, "sparse_mode": cfg.sparse_mode},
            _exec,
            project_id=project_id,
            stage_label="sparse_pruning",
        )
        return resp, 202
    return _exec(None), 200


def run_stage2_split_factors_api(
    project_id: str,
    body: Dict[str, Any],
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    get_project_dir(project_id, workspaces_root=workspaces_root)
    net_aid = str(body.get("net_artifact_id") or "").strip()
    if not net_aid:
        raise InputValidationError("net_artifact_id is required.")

    phase = parse_choice_param(str(body.get("phase", "water")), "phase", ("water", "liquid"))
    n_stages = parse_int_param(body.get("n_stages", 3), "n_stages", min_val=1, max_val=10)
    include_aq = parse_bool_param(body.get("include_aquifer", True), "include_aquifer")
    stage_days_raw = body.get("stage_days")

    gpsnet, setup, _coords, payload = _resolve_net_from_artifact(project_id, net_aid, workspaces_root=workspaces_root)
    states = payload.get("opt_states")
    if states is None:
        _, states, _ = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)

    dts = np.asarray(setup.schedule.step.val, dtype=np.float64).ravel()
    total_days = float(np.sum(dts)) / float(day)
    stage_days = None
    if stage_days_raw is not None:
        if not isinstance(stage_days_raw, list) or len(stage_days_raw) == 0:
            raise InputValidationError("stage_days must be a non-empty list of [start_day, end_day] pairs.")
        stage_days = []
        for idx_p, pair in enumerate(stage_days_raw):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise InputValidationError("stage_days[{}] must be [start_day, end_day].".format(idx_p))
            d0 = parse_float_param(pair[0], "stage_days.start", min_val=0.0)
            d1 = parse_float_param(pair[1], "stage_days.end", min_val=0.0)
            if d1 <= d0 or d1 > total_days * 1.05 + 1e-6:
                raise InputValidationError(
                    "stage_days[{}] must satisfy 0 <= start < end <= {:.2f}.".format(idx_p, total_days)
                )
            stage_days.append((d0, d1))

    stages = make_time_stages(setup.schedule, stage_days=stage_days, n_stages=n_stages)
    sf_res = compute_waterflood_split_factors(
        states,
        setup.model,
        gpsnet,
        setup.schedule,
        state0=setup.state0,
        stages=stages,
        phase=phase,
        include_aquifer=include_aq,
    )

    # Check if well control roles changed mid-horizon (conversion awareness)
    role_change_warning = None
    if len(setup.schedule.control) > 1 and setup.schedule.control[0].W:
        signs0 = [int(w.sign) for w in setup.schedule.control[0].W]
        for ctrl in setup.schedule.control[1:]:
            if ctrl.W and [int(w.sign) for w in ctrl.W] != signs0:
                role_change_warning = (
                    "检测到调度中存在井型转换（如采转注）；split_factors 当前基于初始 control[0] 井型统计分配系数。"
                )
                break

    exports: Dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp_csv_dir:
        written = export_split_factors_csv(sf_res, Path(tmp_csv_dir), prefix="split")
        for _k, fpath in written.items():
            fp = Path(fpath)
            exports[fp.name] = fp.read_bytes()

    art_meta = save_artifact(
        project_id,
        stage=2,
        kind="split_factors",
        parent_ids=[net_aid],
        summary_meta={
            "phase": phase,
            "n_stages": len(stages),
            "conservation_checks": sf_res.conservation_checks,
            "role_change_warning": role_change_warning,
        },
        payload_obj={
            "split_result": sf_res,
            "net_artifact_id": net_aid,
        },
        exports=exports,
        workspaces_root=workspaces_root,
    )
    aid = art_meta["artifact_id"]
    dl_urls = {
        fn: "/api/projects/{}/artifacts/{}/download?file={}".format(project_id, aid, fn)
        for fn in art_meta.get("export_files", [])
    }

    return sanitize_json_value({
        "ok": True,
        "split_artifact_id": aid,
        "artifact": art_meta,
        "phase": phase,
        "regime_names": list(sf_res.regimes.keys()),
        "regimes": sf_res.regimes,
        "channel_summary": sf_res.channel_summary,
        "aquifer_summary": sf_res.aquifer_summary,
        "conservation_checks": sf_res.conservation_checks,
        "role_change_warning": role_change_warning,
        "csv_download_urls": dl_urls,
    })


__all__ = [
    "import_deck_for_project",
    "import_observations_for_project",
    "update_observation_masks_for_project",
    "run_stage1_calibrate_api",
    "build_stage2_topology_api",
    "run_stage2_prune_refit_api",
    "run_stage2_split_factors_api",
]
