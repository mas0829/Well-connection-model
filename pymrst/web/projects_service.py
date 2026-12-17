# -*- coding: utf-8 -*-
"""Workspace project management, artifact lineage store, and ECLIPSE deck auditor."""

from __future__ import absolute_import

from datetime import datetime
import copyreg
import json
import os
from pathlib import Path
import pickle
import shutil
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

import numpy as np

from pymrst.ad.adi import ad_exp, ad_interp1d
from pymrst.ad.fluid import ADIFluid, init_simple_adi_fluid
from pymrst.web.runners import has_active_jobs_for_project
from pymrst.web.safety import (
    PROJECT_ROOT,
    WORKSPACES_ROOT,
    ConflictError,
    InputValidationError,
    PathSafetyError,
    QuotaExceededError,
    parse_int_param,
    safe_resolve_under,
    sanitize_json_value,
    sanitize_project_slug,
)

PROJECT_DISK_QUOTA_BYTES = 250 * 1024 * 1024  # 250 MB per project
CSV_UPLOAD_MAX_BYTES = 50 * 1024 * 1024       # 50 MB CSV upload limit

_PROJECT_LOCK = threading.RLock()
_PAYLOAD_CACHE: Dict[Tuple[str, str, str], Any] = {}


def _reconstruct_adifluid(data: Dict[str, Any]) -> ADIFluid:
    """Reconstruct an ``ADIFluid`` instance from serialized descriptor data."""
    kind = str(data.get("kind") or "scalar")
    if kind == "simple":
        s = dict(data["spec"])
        return init_simple_adi_fluid(
            phases=s["phases"],
            mu=s["mu"],
            rho=s["rho"],
            n=s["n"],
            b=s["b"],
            c=s.get("c"),
            p_ref=float(s.get("pRef", 0.0)),
            c_r=s.get("cR"),
            s_min=s.get("s_min"),
            blackoil=bool(s.get("blackoil", True)),
        )

    if kind == "deck":
        s = dict(data["spec"])
        fluid = ADIFluid(
            phases=str(s.get("phases", "WO")),
            rhoWS=s.get("rhoWS"),
            rhoOS=s.get("rhoOS"),
            rhoGS=s.get("rhoGS"),
            krPts=s.get("krPts"),
        )
        if "pvtw" in s:
            pwr, bwr, cw, muwr, vbw = [float(x) for x in s["pvtw"]]
            fluid.cW = cw
            fluid.muWr = muwr
            fluid.bW = lambda pw, c_val=cw, br=bwr, pr=pwr: (
                1.0 + c_val * (pw - pr) + 0.5 * ((c_val * (pw - pr)) ** 2)
            ) / br
            if vbw > 0.0:
                fluid.muW = lambda pw, pr=pwr, mr=muwr, v_val=vbw: mr / (
                    1.0 + (-v_val * (pw - pr)) + 0.5 * ((-v_val * (pw - pr)) ** 2)
                )
            else:
                fluid.muW = lambda pw, mr=muwr: pw * 0.0 + mr
        if "pvcdo" in s:
            por, bor, co, muor, vbo = [float(x) for x in s["pvcdo"]]
            fluid.bO = lambda po, c_val=co, br=bor, pr=por: ad_exp(c_val * (po - pr)) / br
            if vbo != 0.0:
                fluid.muO = lambda po, pr=por, mr=muor, v_val=vbo: mr * ad_exp(v_val * (po - pr))
            else:
                fluid.muO = lambda po, mr=muor: po * 0.0 + mr
        elif "pvdo" in s:
            p_col, inv_bo_col, muo_col = s["pvdo"]
            p_c = np.asarray(p_col, dtype=np.float64).copy()
            b_c = np.asarray(inv_bo_col, dtype=np.float64).copy()
            m_c = np.asarray(muo_col, dtype=np.float64).copy()
            fluid.bO = lambda po, px=p_c, by=b_c: ad_interp1d(px, by, po)
            fluid.muO = lambda po, px=p_c, my=m_c: ad_interp1d(px, my, po)
        if "rock" in s:
            pref, cr = [float(x) for x in s["rock"]]
            fluid.pRef = pref
            fluid.cR = cr
            fluid.pvMultR = lambda p, c_val=cr, pr=pref: (
                1.0 + c_val * (p - pr) + 0.5 * ((c_val * (p - pr)) ** 2)
            )
        if "krW_tab" in s:
            sx_w, ky_w = s["krW_tab"]
            sx_w_a = np.asarray(sx_w, dtype=np.float64).copy()
            ky_w_a = np.asarray(ky_w, dtype=np.float64).copy()
            fluid.krW = lambda sw, sx=sx_w_a, ky=ky_w_a: ad_interp1d(sx, ky, sw)
        if "krO_tab" in s:
            sx_o, ky_o = s["krO_tab"]
            sx_o_a = np.asarray(sx_o, dtype=np.float64).copy()
            ky_o_a = np.asarray(ky_o, dtype=np.float64).copy()
            kr_o_fn = lambda so, sx=sx_o_a, ky=ky_o_a: ad_interp1d(sx, ky, so)
            if data.get("has_krOW", True):
                fluid.krOW = kr_o_fn
            if data.get("has_krO", False):
                fluid.krO = kr_o_fn
        if "pcOW_tab" in s:
            sx_p, py_p = s["pcOW_tab"]
            sx_p_a = np.asarray(sx_p, dtype=np.float64).copy()
            py_p_a = np.asarray(py_p, dtype=np.float64).copy()
            fluid.pcOW = lambda sw, sx=sx_p_a, py=py_p_a: ad_interp1d(sx, py, sw)
        fluid.spec = s
        return fluid

    if kind == "relperm_param":
        rp_spec = data["relperm_spec"]
        rp_vals = data["relperm_vals"]
        base_spec = data.get("base_spec")
        if isinstance(base_spec, dict) and base_spec.get("kind") in ("simple", "deck"):
            base_fluid = _reconstruct_adifluid({
                "kind": base_spec["kind"],
                "spec": base_spec,
                "has_krO": data.get("has_krO", False),
                "has_krOW": data.get("has_krOW", True),
            })
        else:
            base_fluid = init_simple_adi_fluid(phases=str(data.get("phases", "WO")), blackoil=True)
        built = rp_spec.build_fluid(base_fluid, rp_vals)
        if not data.get("has_krO", True) and data.get("has_krOW", True):
            built.krO = None
        return built

    return ADIFluid(
        phases=str(data.get("phases", "WO")),
        rhoWS=data.get("rhoWS"),
        rhoOS=data.get("rhoOS"),
        rhoGS=data.get("rhoGS"),
        krPts=data.get("krPts"),
        cW=data.get("cW"),
        muWr=data.get("muWr"),
        cR=data.get("cR"),
        pRef=float(data.get("pRef", 0.0)),
    )


def _reduce_adifluid(fluid: ADIFluid) -> Tuple[Any, Tuple[Dict[str, Any]]]:
    spec = getattr(fluid, "spec", None)
    if isinstance(spec, dict):
        kind = spec.get("kind")
        if kind in ("simple", "deck"):
            clean_spec = {k: v for k, v in spec.items() if k != "base_fluid_callables"}
            return (
                _reconstruct_adifluid,
                ({
                    "kind": kind,
                    "spec": clean_spec,
                    "has_krO": fluid.krO is not None,
                    "has_krOW": fluid.krOW is not None,
                },),
            )
        if kind == "relperm_param":
            return (
                _reconstruct_adifluid,
                ({
                    "kind": "relperm_param",
                    "relperm_spec": spec["relperm_spec"],
                    "relperm_vals": spec["relperm_vals"],
                    "base_spec": spec.get("base_spec"),
                    "phases": fluid.phases,
                    "has_krO": fluid.krO is not None,
                    "has_krOW": fluid.krOW is not None,
                },),
            )
    return (
        _reconstruct_adifluid,
        ({
            "kind": "scalar",
            "phases": fluid.phases,
            "rhoWS": fluid.rhoWS,
            "rhoOS": fluid.rhoOS,
            "rhoGS": fluid.rhoGS,
            "krPts": fluid.krPts,
            "cW": fluid.cW,
            "muWr": fluid.muWr,
            "cR": fluid.cR,
            "pRef": fluid.pRef,
        },),
    )


class _StudioPickler(pickle.Pickler):
    """Python-3.7-compatible Pickler handling closure-backed ``ADIFluid`` objects."""

    dispatch_table = copyreg.dispatch_table.copy()
    dispatch_table[ADIFluid] = _reduce_adifluid


class ProjectNotFoundError(Exception):
    """Raised when a requested workspace project_id does not exist."""


class ArtifactNotFoundError(Exception):
    """Raised when a requested artifact_id does not exist under a project."""


def _utc_now_iso() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_workspaces_root(workspaces_root: Optional[Union[str, Path]] = None) -> Path:
    root = WORKSPACES_ROOT if workspaces_root is None else Path(workspaces_root)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_write_json(target: Path, payload: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp." + str(os.getpid()))
    clean = sanitize_json_value(payload)
    tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(str(tmp), str(target))


def _compute_dir_bytes(folder: Path) -> int:
    total = 0
    if not folder.is_dir():
        return 0
    for root, _dirs, files in os.walk(str(folder)):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return int(total)


def _check_project_quota(project_dir: Path, incoming_bytes: int = 0) -> int:
    used = _compute_dir_bytes(project_dir)
    if (used + int(incoming_bytes)) > PROJECT_DISK_QUOTA_BYTES:
        raise QuotaExceededError(
            "Project disk quota (250 MB) exceeded: used={} B, incoming={} B.".format(
                used, incoming_bytes
            )
        )
    return used


def _project_dir(ws_root: Path, project_id: str) -> Path:
    pid = sanitize_project_slug(project_id, "project_id")
    pdir = safe_resolve_under(ws_root, pid)
    manifest = pdir / "manifest.json"
    if not pdir.is_dir() or not manifest.is_file():
        raise ProjectNotFoundError("Unknown project_id: {}".format(pid))
    return pdir


def _load_manifest(pdir: Path) -> Dict[str, Any]:
    return json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))


def _save_manifest(pdir: Path, manifest: Dict[str, Any]) -> None:
    manifest["updated_at"] = _utc_now_iso()
    _atomic_write_json(pdir / "manifest.json", manifest)


def create_synthetic_real_format_deck(upload_dir: Path) -> Tuple[Path, Path, Path]:
    """Generate a self-contained METRIC ECLIPSE .DATA + PERM.INC + dirty CSV inside ``upload_dir``."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    perm_path = upload_dir / "PERM.INC"
    perm_vals = np.full(36, 180.0, dtype=np.float64)
    perm_vals[0:6] = 420.0  # fast streak row 1
    perm_vals[12:18] = 65.0
    perm_lines = ["PERMX"]
    for i in range(0, 36, 6):
        perm_lines.append("  " + " ".join("{:.1f}".format(v) for v in perm_vals[i : i + 6]))
    perm_lines.append("/")
    perm_lines.append("COPY")
    perm_lines.append("  PERMX PERMY /")
    perm_lines.append("  PERMX PERMZ /")
    perm_lines.append("/")
    perm_lines.append("MULTIPLY")
    perm_lines.append("  PERMZ 0.2 /")
    perm_lines.append("/")
    perm_path.write_text("\n".join(perm_lines) + "\n", encoding="utf-8")

    data_path = upload_dir / "REAL_MINI.DATA"
    data_text = "\n".join([
        "RUNSPEC",
        "TITLE",
        "  Synthetic Real-Format Waterflood Field Demo /",
        "DIMENS",
        "  6 6 1 /",
        "OIL",
        "WATER",
        "METRIC",
        "START",
        "  1 'JAN' 2024 /",
        "WELLDIMS",
        "  4 1 1 4 /",
        "",
        "GRID",
        "DXV",
        "  6*40.0 /",
        "DYV",
        "  6*40.0 /",
        "DZV",
        "  1*12.0 /",
        "TOPS",
        "  36*2000.0 /",
        "INCLUDE",
        "  'PERM.INC' /",
        "PORO",
        "  36*0.22 /",
        "",
        "PROPS",
        "DENSITY",
        "  820.0 1000.0 1.0 /",
        "PVTW",
        "  250.0 1.01 4.0E-5 0.5 0.0 /",
        "PVDO",
        "  100.0 1.04 1.8",
        "  400.0 1.00 1.4 /",
        "ROCK",
        "  250.0 1.0E-5 /",
        "SWOF",
        "  0.15 0.000 0.900 0.0",
        "  0.25 0.025 0.620 0.0",
        "  0.40 0.120 0.300 0.0",
        "  0.55 0.280 0.110 0.0",
        "  0.70 0.500 0.020 0.0",
        "  0.85 0.720 0.000 0.0 /",
        "",
        "SOLUTION",
        "PRESSURE",
        "  36*260.0 /",
        "SWAT",
        "  36*0.18 /",
        "",
        "SCHEDULE",
        "WELSPECS",
        "  'INJ1' 'G1' 1 1 1* 'WATER' /",
        "  'INJ2' 'G1' 1 6 1* 'WATER' /",
        "  'PROD1' 'G1' 6 1 1* 'OIL' /",
        "  'PROD2' 'G1' 6 6 1* 'OIL' /",
        "/",
        "COMPDAT",
        "  'INJ1' 2* 1 1 'OPEN' 2* 0.15 1* 0 /",
        "  'INJ2' 2* 1 1 'OPEN' 2* 0.15 1* 0 /",
        "  'PROD1' 2* 1 1 'OPEN' 2* 0.15 1* 0 /",
        "  'PROD2' 2* 1 1 'OPEN' 2* 0.15 1* 0 /",
        "/",
        "WCONINJE",
        "  'INJ1' 'WATER' 'OPEN' 'RATE' 110.0 1* 450.0 /",
        "  'INJ2' 'WATER' 'OPEN' 'RATE' 95.0 1* 450.0 /",
        "/",
        "WCONPROD",
        "  'PROD1' 'OPEN' 'BHP' 5* 180.0 /",
        "  'PROD2' 'OPEN' 'BHP' 5* 180.0 /",
        "/",
        "TSTEP",
        "  12*30.0 /",
        "END",
    ]) + "\n"
    data_path.write_text(data_text, encoding="utf-8")

    # Also build paired dirty observation CSV (using quick AD truth or deterministic values)
    from pymrst.ad.solver import simulate_schedule_ad
    from pymrst.io import convert_deck_units, init_eclipse_problem_ad, read_eclipse_deck
    from pymrst.units import barsa, day

    raw = read_eclipse_deck(data_path)
    state0, model, schedule = init_eclipse_problem_ad(raw)
    _ = convert_deck_units  # imported for consistency
    _, states, _ = simulate_schedule_ad(state0, model, schedule)

    csv_path = upload_dir / "dirty_obs.csv"
    rows = ["step,day,well,qO,qW,bhp,status"]
    t_acc = 0.0
    for s_idx, st in enumerate(states):
        t_acc += float(schedule.step.val[s_idx]) / float(day)
        for w_idx, ws in enumerate(st.well_sol):
            qo = max(0.0, -float(ws.qOs) * float(day))
            qw = max(0.0, float(ws.qWs) * float(day)) if int(ws.sign) > 0 else max(0.0, -float(ws.qWs) * float(day))
            bhp_v = float(ws.pressure) / float(barsa)
            st_flag = 1
            qo_str = "{:.4f}".format(qo)
            qw_str = "{:.4f}".format(qw)
            bhp_str = "{:.3f}".format(bhp_v)
            # Inject realistic NaN missingness and spikes for QC demo
            if s_idx == 3 and ws.name == "PROD1":
                qo_str = "NaN"
            if s_idx == 6 and ws.name == "PROD2":
                qw_str = "{:.4f}".format(max(qw, 20.0) * 8.0)  # outlier spike
            if s_idx == 8 and ws.name == "INJ1":
                bhp_str = "{:.3f}".format(bhp_v + 160.0)  # skin/spike outlier
            if s_idx == 9 and ws.name == "PROD2":
                st_flag = 0
                qo_str = "12.5000"  # shut-in rate conflict
            rows.append(
                "{},{:.1f},{},{},{},{},{}".format(
                    s_idx, t_acc, ws.name, qo_str, qw_str, bhp_str, st_flag
                )
            )
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return data_path, perm_path, csv_path


def list_projects(workspaces_root: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    ws_root = resolve_workspaces_root(workspaces_root)
    with _PROJECT_LOCK:
        items: List[Dict[str, Any]] = []
        for entry in sorted(ws_root.iterdir()):
            if not entry.is_dir():
                continue
            m_path = entry / "manifest.json"
            if not m_path.is_file():
                continue
            try:
                man = json.loads(m_path.read_text(encoding="utf-8"))
                art_idx = list(man.get("artifacts") or [])
                counts: Dict[str, int] = {}
                for a in art_idx:
                    k = str(a.get("kind", "other"))
                    counts[k] = counts.get(k, 0) + 1
                items.append({
                    "project_id": man.get("project_id", entry.name),
                    "name": man.get("name", entry.name),
                    "template": man.get("template", "eclipse_upload"),
                    "created_at": man.get("created_at"),
                    "updated_at": man.get("updated_at"),
                    "summary": man.get("summary") or {},
                    "artifact_counts": counts,
                    "n_artifacts": len(art_idx),
                    "disk_bytes": _compute_dir_bytes(entry),
                    "quota_bytes": PROJECT_DISK_QUOTA_BYTES,
                })
            except Exception:
                continue
    return sanitize_json_value({"ok": True, "projects": items})


def create_project(
    name: str,
    template: str = "eclipse_upload",
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    ws_root = resolve_workspaces_root(workspaces_root)
    slug = sanitize_project_slug(name, "name")
    allowed_templates = ("eclipse_upload", "synthetic_demo", "egg_reference", "synthetic_tutorial")
    tpl = str(template or "eclipse_upload").strip()
    if tpl not in allowed_templates:
        raise InputValidationError(
            "template must be one of {}, got {!r}.".format(list(allowed_templates), tpl),
            error_fields=[{"field": "template", "reason": "不支持的初始化模板"}],
        )

    with _PROJECT_LOCK:
        pdir = safe_resolve_under(ws_root, slug)
        if pdir.exists():
            raise ConflictError("Project {!r} already exists.".format(slug))
        (pdir / "uploads").mkdir(parents=True, exist_ok=True)
        (pdir / "artifacts").mkdir(parents=True, exist_ok=True)
        now = _utc_now_iso()
        manifest: Dict[str, Any] = {
            "project_id": slug,
            "name": slug,
            "template": tpl,
            "created_at": now,
            "updated_at": now,
            "summary": {"seeded": False},
            "artifacts": [],
        }
        _save_manifest(pdir, manifest)
        if tpl in ("synthetic_demo", "synthetic_tutorial"):
            dpath, ppath, cpath = create_synthetic_real_format_deck(pdir / "uploads")
            manifest["summary"] = {
                "seeded": True,
                "seed_files": [dpath.name, ppath.name, cpath.name],
            }
            _save_manifest(pdir, manifest)

        out_proj = {
            "project_id": slug,
            "name": slug,
            "template": tpl,
            "created_at": manifest["created_at"],
            "updated_at": manifest["updated_at"],
            "summary": manifest["summary"],
            "artifact_counts": {},
            "n_artifacts": 0,
            "disk_bytes": _compute_dir_bytes(pdir),
            "quota_bytes": PROJECT_DISK_QUOTA_BYTES,
        }
    return sanitize_json_value({"ok": True, "project": out_proj, "artifacts": []})


def get_project_dir(
    project_id: str,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Path:
    ws_root = resolve_workspaces_root(workspaces_root)
    with _PROJECT_LOCK:
        return _project_dir(ws_root, project_id)


def delete_project(
    project_id: str,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    ws_root = resolve_workspaces_root(workspaces_root)
    pid = sanitize_project_slug(project_id, "project_id")
    if has_active_jobs_for_project(pid):
        raise ConflictError(
            "Cannot delete project {!r} while jobs for this project are queued or running.".format(pid)
        )
    with _PROJECT_LOCK:
        pdir = _project_dir(ws_root, pid)
        shutil.rmtree(str(pdir))
        ws_key = str(ws_root.resolve())
        for ck in [k for k in _PAYLOAD_CACHE if k[0] == ws_key and k[1] == pid]:
            _PAYLOAD_CACHE.pop(ck, None)
    return sanitize_json_value({"ok": True, "deleted_project_id": pid})


def save_artifact(
    project_id: str,
    *,
    stage: int,
    kind: str,
    parent_ids: Optional[Sequence[str]] = None,
    summary_meta: Optional[Dict[str, Any]] = None,
    payload_obj: Any = None,
    series_arrays: Optional[Dict[str, np.ndarray]] = None,
    exports: Optional[Dict[str, bytes]] = None,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    ws_root = resolve_workspaces_root(workspaces_root)
    with _PROJECT_LOCK:
        pdir = _project_dir(ws_root, project_id)
        _check_project_quota(pdir, 0)
        aid = "{}_{}".format(sanitize_project_slug(kind, "kind")[:20], uuid.uuid4().hex[:10])
        adir = safe_resolve_under(pdir / "artifacts", aid)
        adir.mkdir(parents=True, exist_ok=True)

        if payload_obj is not None:
            pkl_tmp = adir / "payload.pkl.tmp"
            with open(str(pkl_tmp), "wb") as f:
                _StudioPickler(f, protocol=pickle.HIGHEST_PROTOCOL).dump(payload_obj)
            os.replace(str(pkl_tmp), str(adir / "payload.pkl"))
            _PAYLOAD_CACHE[(str(ws_root.resolve()), str(project_id), str(aid))] = payload_obj

        if series_arrays:
            npz_tmp = adir / "series.tmp.npz"
            clean_arrs = {str(k): np.asarray(v) for k, v in series_arrays.items()}
            np.savez_compressed(str(npz_tmp), **clean_arrs)
            os.replace(str(npz_tmp), str(adir / "series.npz"))

        export_files: List[str] = []
        if exports:
            exp_dir = adir / "exports"
            exp_dir.mkdir(parents=True, exist_ok=True)
            for fname, raw_bytes in exports.items():
                ep = safe_resolve_under(exp_dir, str(fname))
                ep.parent.mkdir(parents=True, exist_ok=True)
                tmp_e = ep.with_name(ep.name + ".tmp")
                tmp_e.write_bytes(raw_bytes)
                os.replace(str(tmp_e), str(ep))
                export_files.append(str(fname))

        meta = {
            "artifact_id": aid,
            "project_id": project_id,
            "stage": int(stage),
            "kind": str(kind),
            "parent_ids": [str(p) for p in (parent_ids or [])],
            "created_at": _utc_now_iso(),
            "schema_version": 1,
            "summary_meta": sanitize_json_value(summary_meta or {}),
            "export_files": sorted(export_files),
            "has_series": bool(series_arrays),
        }
        _atomic_write_json(adir / "meta.json", meta)

        man = _load_manifest(pdir)
        arts = list(man.get("artifacts") or [])
        arts.append(meta)
        man["artifacts"] = arts
        _save_manifest(pdir, man)
        _check_project_quota(pdir, 0)
        return sanitize_json_value(meta)


def list_artifacts(
    project_id: str,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    ws_root = resolve_workspaces_root(workspaces_root)
    with _PROJECT_LOCK:
        pdir = _project_dir(ws_root, project_id)
        man = _load_manifest(pdir)
        arts = list(man.get("artifacts") or [])
    return sanitize_json_value({"ok": True, "project_id": project_id, "artifacts": arts})


def load_artifact_meta(
    project_id: str,
    artifact_id: str,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    ws_root = resolve_workspaces_root(workspaces_root)
    aid = sanitize_project_slug(artifact_id, "artifact_id")
    with _PROJECT_LOCK:
        pdir = _project_dir(ws_root, project_id)
        adir = safe_resolve_under(pdir / "artifacts", aid)
        mpath = adir / "meta.json"
        if not mpath.is_file():
            raise ArtifactNotFoundError("Unknown artifact_id {!r} in project {!r}.".format(aid, project_id))
        return json.loads(mpath.read_text(encoding="utf-8"))


def load_artifact_payload(
    project_id: str,
    artifact_id: str,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Any:
    ws_root = resolve_workspaces_root(workspaces_root)
    aid = sanitize_project_slug(artifact_id, "artifact_id")
    cache_key = (str(ws_root.resolve()), str(project_id), str(aid))
    with _PROJECT_LOCK:
        if cache_key in _PAYLOAD_CACHE:
            return _PAYLOAD_CACHE[cache_key]
        pdir = _project_dir(ws_root, project_id)
        adir = safe_resolve_under(pdir / "artifacts", aid)
        ppath = adir / "payload.pkl"
        if not ppath.is_file():
            raise ArtifactNotFoundError("Artifact payload missing for {!r}.".format(aid))
        with open(str(ppath), "rb") as f:
            obj = pickle.load(f)
        _PAYLOAD_CACHE[cache_key] = obj
        return obj


def delete_artifact(
    project_id: str,
    artifact_id: str,
    *,
    cascade: bool = False,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    ws_root = resolve_workspaces_root(workspaces_root)
    pid = sanitize_project_slug(project_id, "project_id")
    aid = sanitize_project_slug(artifact_id, "artifact_id")
    if has_active_jobs_for_project(pid):
        raise ConflictError("Cannot delete artifact while active jobs exist for project {!r}.".format(pid))

    with _PROJECT_LOCK:
        pdir = _project_dir(ws_root, pid)
        man = _load_manifest(pdir)
        arts = list(man.get("artifacts") or [])
        ids_set = {a["artifact_id"] for a in arts}
        if aid not in ids_set:
            raise ArtifactNotFoundError("Unknown artifact_id: {}".format(aid))

        to_delete = {aid}
        if cascade:
            changed = True
            while changed:
                changed = False
                for a in arts:
                    if a["artifact_id"] not in to_delete and any(p in to_delete for p in (a.get("parent_ids") or [])):
                        to_delete.add(a["artifact_id"])
                        changed = True
        else:
            children = [
                a["artifact_id"]
                for a in arts
                if aid in (a.get("parent_ids") or [])
            ]
            if children:
                raise ConflictError(
                    "Artifact {!r} has downstream dependents {}; pass cascade=true to remove.".format(
                        aid, children
                    )
                )

        remaining = [a for a in arts if a["artifact_id"] not in to_delete]
        ws_key = str(ws_root.resolve())
        for del_id in to_delete:
            _PAYLOAD_CACHE.pop((ws_key, pid, str(del_id)), None)
            adir = safe_resolve_under(pdir / "artifacts", del_id)
            if adir.is_dir():
                shutil.rmtree(str(adir))
        man["artifacts"] = remaining
        _save_manifest(pdir, man)

    return sanitize_json_value({"ok": True, "deleted_artifact_ids": sorted(to_delete)})


def get_artifact_series(
    project_id: str,
    artifact_id: str,
    *,
    wells: Optional[str] = None,
    members: Optional[str] = None,
    stride: Any = 1,
    fields: Optional[str] = None,
    max_points: int = 50000,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    ws_root = resolve_workspaces_root(workspaces_root)
    aid = sanitize_project_slug(artifact_id, "artifact_id")
    st_n = parse_int_param(stride, "stride", min_val=1, max_val=100)
    with _PROJECT_LOCK:
        pdir = _project_dir(ws_root, project_id)
        adir = safe_resolve_under(pdir / "artifacts", aid)
        spath = adir / "series.npz"
        if not spath.is_file():
            raise ArtifactNotFoundError("No time-series array stored for artifact {!r}.".format(aid))
        req_fields = None if not fields else {f.strip() for f in fields.split(",") if f.strip()}
        req_wells = None if not wells else [w.strip() for w in wells.split(",") if w.strip()]
        m_slice = None
        if members and ":" in members:
            parts = members.split(":", 1)
            m0 = parse_int_param(parts[0], "members_start", min_val=0)
            m1 = parse_int_param(parts[1], "members_end", min_val=m0 + 1)
            m_slice = slice(m0, m1)

        out: Dict[str, Any] = {}
        with np.load(str(spath), allow_pickle=False) as d:
            well_names = [str(x) for x in d["well_names"]] if "well_names" in d else []
            well_idx = None
            if req_wells and well_names:
                well_idx = [i for i, wn in enumerate(well_names) if wn in req_wells]
                out["well_names"] = [well_names[i] for i in well_idx]
            elif well_names:
                out["well_names"] = well_names

            total_pts = 0
            for key in d.files:
                if key == "well_names":
                    continue
                if req_fields is not None and key not in req_fields and key != "t_days":
                    continue
                arr = np.asarray(d[key])
                if key == "t_days" and arr.ndim == 1:
                    sub = arr[::st_n]
                elif arr.ndim == 2 and len(well_names) > 0 and arr.shape[1] == len(well_names):
                    sub = arr[::st_n, :] if well_idx is None else arr[::st_n, well_idx]
                elif arr.ndim == 2:
                    sub = arr[::st_n, :] if m_slice is None else arr[::st_n, m_slice]
                elif arr.ndim == 3 and len(well_names) > 0:
                    s0 = arr[::st_n, :, :] if m_slice is None else arr[::st_n, m_slice, :]
                    sub = s0 if well_idx is None else s0[:, :, well_idx]
                else:
                    sub = arr[::st_n] if arr.ndim >= 1 else arr
                total_pts += int(sub.size)
                if total_pts > int(max_points):
                    raise InputValidationError(
                        "Requested series slice exceeds max_points={} limit; increase stride or filter wells/fields.".format(
                            max_points
                        )
                    )
                out[key] = sub
    return sanitize_json_value({"ok": True, "artifact_id": aid, "stride": st_n, "series": out})


def resolve_artifact_download(
    project_id: str,
    artifact_id: str,
    filename: str,
    workspaces_root: Optional[Union[str, Path]] = None,
) -> Path:
    ws_root = resolve_workspaces_root(workspaces_root)
    aid = sanitize_project_slug(artifact_id, "artifact_id")
    allowed = (".csv", ".npz", ".json", ".data", ".inc", ".txt")
    with _PROJECT_LOCK:
        pdir = _project_dir(ws_root, project_id)
        adir = safe_resolve_under(pdir / "artifacts", aid)
        exp_dir = adir / "exports"
        target = safe_resolve_under(exp_dir, str(filename), allowed_extensions=allowed)
        if not target.is_file():
            raise ArtifactNotFoundError("Export file {!r} not found under artifact {!r}.".format(filename, aid))
        return target


def audit_eclipse_deck(
    included_paths: Sequence[Path],
    deck_dict: Dict[str, Any],
    setup: Any,
) -> List[Dict[str, Any]]:
    """Inspect parsed deck and raw tokens for known ``pymrst.io`` limitations."""
    warnings: List[Dict[str, Any]] = []

    # 1. Scan raw tokens for EDIT section (deck.py drops EDIT keywords silently)
    edit_hits: List[str] = []
    for p in included_paths:
        try:
            txt = Path(p).read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for line in txt.splitlines():
            code = line.split("--", 1)[0].strip().upper()
            if code == "EDIT" or code.startswith("EDIT "):
                edit_hits.append(Path(p).name)
                break
    if edit_hits:
        warnings.append({
            "code": "EDIT_SECTION_SKIPPED",
            "severity": "warn",
            "message": "检测到 EDIT 段 ({}); 当前 pymrst.io.deck 解析器会跳过 EDIT 段内容，不会修改传导率/孔隙体积。".format(", ".join(edit_hits)),
            "keywords": ["EDIT"],
        })

    # 2. UnhandledKeywords captured by deck.py
    unhandled = sorted(set(str(k) for k in (deck_dict.get("UnhandledKeywords") or [])))
    if unhandled:
        warnings.append({
            "code": "UNHANDLED_KEYWORDS",
            "severity": "warn",
            "message": "检测到未被 pymrst.io 处理的 ECLIPSE 关键词: {}".format(", ".join(unhandled[:20])),
            "keywords": unhandled[:20],
        })

    # 3. WPIMULT parsed in schedule controls but ignored by process_wells
    wpimult_hits = 0
    for ctrl in (deck_dict.get("SCHEDULE", {}).get("control") or []):
        if ctrl.get("WPIMULT"):
            wpimult_hits += len(ctrl["WPIMULT"])
    if wpimult_hits > 0:
        warnings.append({
            "code": "WPIMULT_IGNORED",
            "severity": "warn",
            "message": "SCHEDULE 中包含 {} 条 WPIMULT 井指数乘子记录；当前 process_wells 会解析但不会生效，请在 Stage 1/3 中核实初始 WI。".format(wpimult_hits),
            "keywords": ["WPIMULT"],
        })

    # 4. PORV absent in _GRID_BOX_ARRAYS
    grid_sec = deck_dict.get("GRID") or {}
    if "PORV" not in grid_sec:
        warnings.append({
            "code": "PORV_DERIVED_FROM_GEOM",
            "severity": "info",
            "message": "网格中未显式提供 PORV，孔隙体积将按角点/笛卡尔几何体积 × PORO 计算。",
            "keywords": ["PORV"],
        })

    # 5. Multi-region SATNUM / PVTNUM / EQLNUM > 1
    regs = deck_dict.get("REGIONS") or {}
    multi_reg = []
    for rk in ("SATNUM", "PVTNUM", "EQLNUM"):
        if rk in regs:
            arr = np.asarray(regs[rk]).ravel()
            if arr.size > 0 and int(np.max(arr)) > 1:
                multi_reg.append("{} (max={})".format(rk, int(np.max(arr))))
    if multi_reg:
        warnings.append({
            "code": "MULTI_REGION_SINGLE_FALLBACK",
            "severity": "warn",
            "message": "检测到多分区关键字 {}；当前 init_deck_adi_fluid / init_state_deck 仅使用第 1 分区 [0]。".format(", ".join(multi_reg)),
            "keywords": multi_reg,
        })

    # 6. Gas keywords ignored in 2-phase oil-water model
    runspec = deck_dict.get("RUNSPEC") or {}
    props = deck_dict.get("PROPS") or {}
    gas_kw = [k for k in ("GAS", "DISGAS", "VAPOIL") if runspec.get(k)] + [
        k for k in ("PVDG", "PVTG", "SGOF", "SGFN") if k in props
    ]
    if gas_kw:
        warnings.append({
            "code": "THREE_PHASE_GAS_IGNORED",
            "severity": "warn",
            "message": "检测到气相关键字 ({})；当前求解器为两相油水 (WO) 模型，气相项将被忽略。".format(", ".join(gas_kw)),
            "keywords": gas_kw,
        })

    if setup is not None and hasattr(setup, "model") and getattr(setup.model.G.cells, "num", 0) > 500:
        warnings.append({
            "code": "LARGE_3D_GRID_AD_HINT",
            "severity": "info",
            "message": "精细网格共 {} 个有效网格（> 500）；全隐式 AD 基准与 Stage 3/4 3D 复核将耗时较长，代理标定后将运行 GPSNet 1 秒级寻优。".format(
                int(setup.model.G.cells.num)
            ),
            "keywords": ["GRID_SIZE"],
        })

    return sanitize_json_value(warnings)


__all__ = [
    "PROJECT_DISK_QUOTA_BYTES",
    "CSV_UPLOAD_MAX_BYTES",
    "ProjectNotFoundError",
    "ArtifactNotFoundError",
    "resolve_workspaces_root",
    "create_synthetic_real_format_deck",
    "list_projects",
    "create_project",
    "get_project_dir",
    "delete_project",
    "save_artifact",
    "list_artifacts",
    "load_artifact_meta",
    "load_artifact_payload",
    "delete_artifact",
    "get_artifact_series",
    "resolve_artifact_download",
    "audit_eclipse_deck",
]
