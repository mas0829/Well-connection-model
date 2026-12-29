#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-3 Human Gate 2 Approval State Machine & OPM-to-INTERSECT Full-Field Patch Exporter.

Bridges validated Phase 3 3D sector optimization finalists back toward full-field INTERSECT review:
1. Enforces explicit Human Gate 2 (`action="preview" | "approve" | "reject"`, requiring `approved_by`
   and `note` on approval), updating `optimization_results.json` and optionally `trace.jsonl`.
2. Reuses `tools/sim_mcp/deck_editor.py` (`injection_csv` whitelist template) to derive a full-field
   scaled `my_injection_rates_<eval_id>.csv` with SHA-256 & `unified_diff` (NEVER mutates the
   original production CSV in place!).
3. Maps local sector `(ic, jc, kc)` discrete measure coordinates back to 1-based global INTERSECT
   `(I, J, K)` boxes via `manifest.json`, emitting a reviewable `MEASURE_<eval_id>_IX.ixf` snippet
   and `EXPORT_MANIFEST.json`.
"""

import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

OPT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = OPT_DIR.parent
SIM_MCP_DIR = TOOLS_DIR / "sim_mcp"
for _p in (str(SIM_MCP_DIR), str(OPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from deck_editor import apply_whitelist_deck_edit  # noqa: E402


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def local_to_global_ijk_span(
    manifest: Dict[str, Any],
    ic: int,
    jc: int,
    kc: int,
) -> Dict[str, Any]:
    """Map 1-based local coarse sector cell (ic, jc, kc) back to 1-based global INTERSECT (I, J, K) span."""
    box = manifest["global_box"]
    ci, cj, ck = [int(x) for x in manifest["coarsen_ijk"]]
    i0 = int(box["i_min"]) + (int(ic) - 1) * ci
    i1 = min(int(box["i_max"]), i0 + ci - 1)
    j0 = int(box["j_min"]) + (int(jc) - 1) * cj
    j1 = min(int(box["j_max"]), j0 + cj - 1)
    k0 = int(box["k_min"]) + (int(kc) - 1) * ck
    k1 = min(int(box["k_max"]), k0 + ck - 1)
    return {
        "local": [int(ic), int(jc), int(kc)],
        "global_i_range": [i0, i1],
        "global_j_range": [j0, j1],
        "global_k_range": [k0, k1],
    }


def _render_intersect_ixf_measure_snippet(
    eval_rec: Dict[str, Any],
    spec: Dict[str, Any],
    manifest: Dict[str, Any],
    approved_by: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Generate a reviewable INTERSECT IXF patch snippet mapping sector measures to global (I, J, K)."""
    measures_by_id = {m["id"]: m for m in (spec.get("discrete_measures") or [])}
    selected = eval_rec.get("selected_measures") or []
    mapped_records: List[Dict[str, Any]] = []

    lines: List[str] = [
        "################################################################",
        "# INTERSECT Full-Field Review Patch (Exported from Phase 3 OPM)",
        "# Eval ID     : {}".format(eval_rec.get("eval_id")),
        "# Approved By : {}".format(approved_by or "PREVIEW_ONLY"),
        "# Exported At : {}".format(dt.datetime.now().isoformat(timespec="seconds")),
        "# Source Box  : I={}..{} J={}..{} K={}..{} Coarsen={}".format(
            manifest["global_box"]["i_min"], manifest["global_box"]["i_max"],
            manifest["global_box"]["j_min"], manifest["global_box"]["j_max"],
            manifest["global_box"]["k_min"], manifest["global_box"]["k_max"],
            manifest["coarsen_ijk"],
        ),
        "# NOTE: Coarse cells map to fine (ci x cj x ck) spans; engineer",
        "#       must verify fine-layer transmissibility before HPC run.",
        "################################################################",
        "MODEL_DEFINITION",
        "",
    ]

    if not selected:
        lines.append("# No discrete workover measures selected (injection reallocation only).")
        return "\n".join(lines) + "\n", mapped_records

    for mid in selected:
        m = measures_by_id.get(mid)
        if not m:
            continue
        mtype = m["type"]
        params = m.get("params") or {}
        well = params.get("well") or params.get("original_well") or m.get("well", "")
        target_date = params.get("target_month") or "2026-01"
        lines.append("# --- Measure: {} ({}) | Well: {} | Target: {} ---".format(mid, mtype, well, target_date))

        cell_spans: List[Dict[str, Any]] = []
        for c in (params.get("cells") or []):
            if "i_loc" in c:
                sp = local_to_global_ijk_span(manifest, c["i_loc"], c["j_loc"], c["k_loc"])
            else:
                sp = {
                    "local": None,
                    "global_i_range": [int(c["i"]), int(c["i"])],
                    "global_j_range": [int(c["j"]), int(c["j"])],
                    "global_k_range": [int(c["k"]), int(c["k"])],
                }
            cell_spans.append(sp)

        mapped_records.append({"measure_id": mid, "type": mtype, "well": well, "global_spans": cell_spans})

        if mtype == "water_shutoff":
            lines.append('Well "{}" {{'.format(well))
            lines.append("  # Shut high-water global fine-grid spans mapped from sector cells:")
            for sp in cell_spans:
                lines.append(
                    "  #   I={}..{} J={}..{} K={}..{} -> Status=CLOSED".format(
                        sp["global_i_range"][0], sp["global_i_range"][1],
                        sp["global_j_range"][0], sp["global_j_range"][1],
                        sp["global_k_range"][0], sp["global_k_range"][1],
                    )
                )
            lines.append("  # [Engineer Action]: Confirm exact fine K layers in Petrel/IX before applying")
            lines.append("}\n")
        elif mtype == "reperf":
            lines.append('Well "{}" {{'.format(well))
            lines.append("  # Add new perforations across mapped global fine-grid spans:")
            for sp in cell_spans:
                lines.append(
                    "  #   I={}..{} J={}..{} K={}..{} -> Status=OPEN (reperf candidate)".format(
                        sp["global_i_range"][0], sp["global_i_range"][1],
                        sp["global_j_range"][0], sp["global_j_range"][1],
                        sp["global_k_range"][0], sp["global_k_range"][1],
                    )
                )
            lines.append("}\n")
        elif mtype == "acidizing":
            pi_mult = float(params.get("pi_multiplier", 1.80))
            track = str(params.get("track") or "A1").upper()
            lines.append('Well "{}" {{'.format(well))
            lines.append("  # Matrix acidizing / near-wellbore stimulation (track={})".format(track))
            lines.append("  PiMultiplier = {:.4f}".format(pi_mult))
            if track == "B":
                lines.append("  Status = OPEN")
            lines.append("}\n")
        else:
            lines.append("# Measure type '{}' recorded for engineer review: {}\n".format(mtype, json.dumps(params, ensure_ascii=False)))

    return "\n".join(lines) + "\n", mapped_records


def approve_and_export_intersect_bundle(
    opt_results_json: Union[str, Path],
    eval_id: str,
    action: str = "preview",
    approved_by: Optional[str] = None,
    note: str = "",
    source_injection_csv: Optional[Union[str, Path]] = None,
    dry_run: bool = True,
    trace_logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute Human Gate 2 (`preview` / `approve` / `reject`) and export full-field INTERSECT patch bundle."""
    act = str(action).strip().lower()
    if act not in ("preview", "approve", "reject"):
        raise ValueError("action must be 'preview', 'approve', or 'reject', got {!r}".format(action))
    if act == "approve" and (not approved_by or not str(approved_by).strip()):
        raise ValueError("action='approve' requires non-empty approved_by engineer identifier")

    res_p = Path(opt_results_json).resolve()
    if not res_p.is_file():
        raise FileNotFoundError("optimization_results.json not found: {}".format(res_p))
    opt_data = json.loads(res_p.read_text(encoding="utf-8"))
    spec = opt_data.get("spec") or {}
    sdir = Path(spec["sector_dir"]).resolve()
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))

    # Locate candidate record
    eval_rec = next((r for r in (opt_data.get("evaluations") or []) if r.get("eval_id") == eval_id), None)
    if eval_rec is None:
        raise ValueError("eval_id {!r} not found in {}".format(eval_id, res_p))

    now_iso = dt.datetime.now().isoformat(timespec="seconds")
    gate_status = (
        "APPROVED" if act == "approve" else ("REJECTED" if act == "reject" else "PENDING_ENGINEER_APPROVAL")
    )

    if act == "reject":
        opt_data.setdefault("spec", {}).setdefault("human_gate", {}).update(
            {"status": "REJECTED", "rejected_by": approved_by or "engineer", "rejected_at": now_iso, "note": note}
        )
        if not dry_run:
            res_p.write_text(json.dumps(opt_data, indent=2, ensure_ascii=False), encoding="utf-8")
        if trace_logger is not None:
            trace_logger.record_human_gate(
                action="intersect_export:{}".format(eval_id),
                status="REJECTED",
                approved_by=approved_by or "engineer",
                note=note,
            )
        return {"eval_id": eval_id, "gate_status": "REJECTED", "written": not dry_run, "note": note}

    # Build per-well injection multipliers from group_mults
    well_mults: Dict[str, float] = {}
    groups_cfg = spec.get("continuous_injection_groups") or {}
    for gname, gcfg in groups_cfg.items():
        mv = float((eval_rec.get("group_mults") or {}).get(gname, 1.0))
        for w in gcfg.get("wells") or []:
            well_mults[w] = mv

    # Resolve source full-field injection CSV (never modified in place!)
    src_csv = Path(source_injection_csv).resolve() if source_injection_csv else (
        Path(manifest.get("source_case_dir") or r"./data/demo_case") / "my_injection_rates_opt1.csv"
    )
    export_dir = res_p.parent / "intersect_export_{}".format(eval_id)
    target_csv = export_dir / "my_injection_rates_{}.csv".format(eval_id)

    # Build exact `updates` rows [{date, well, water_injection_rate, bhp_psi}] from reference_obs_csv
    csv_updates: List[Dict[str, Any]] = []
    ref_obs_p = Path(manifest["reference_obs_csv"]) if manifest.get("reference_obs_csv") else None
    if ref_obs_p is not None and ref_obs_p.is_file() and well_mults:
        import csv as _csv
        with ref_obs_p.open("r", encoding="utf-8-sig", newline="") as rf:
            for row in _csv.DictReader(rf):
                if row.get("role") != "INJ":
                    continue
                w = (row.get("well") or "").strip()
                if w not in well_mults:
                    continue
                base_r = float(row.get("wwir_stbd") or 0.0)
                if base_r < 0.5:
                    continue
                scaled_r = round(max(0.0, min(50000.0, base_r * float(well_mults[w]))), 2)
                bhp_v = float(row.get("wbhp_psia") or 7200.0)
                bhp_lim = round(max(5500.0, min(8000.0, bhp_v + 500.0)) if bhp_v > 1000.0 else 7200.0, 2)
                csv_updates.append(
                    {
                        "date": str(row.get("date") or "")[:10],
                        "well": w,
                        "water_injection_rate": scaled_r,
                        "bhp_psi": bhp_lim,
                    }
                )

    csv_edit_res: Optional[Dict[str, Any]] = None
    if src_csv.is_file() and csv_updates:
        write_files = (act == "approve") and (not dry_run)
        if write_files:
            export_dir.mkdir(parents=True, exist_ok=True)
        csv_edit_res = apply_whitelist_deck_edit(
            template_type="injection_csv",
            source_path=str(src_csv),
            target_path=str(target_csv),
            params={"updates": csv_updates},
            dry_run=(not write_files),
            allow_in_place=False,
        )

    ixf_text, mapped_measures = _render_intersect_ixf_measure_snippet(
        eval_rec=eval_rec, spec=spec, manifest=manifest, approved_by=approved_by if act == "approve" else None
    )
    ixf_out_p = export_dir / "MEASURE_{}_IX.ixf".format(eval_id)
    manifest_out_p = export_dir / "EXPORT_MANIFEST.json"

    written = False
    if act == "approve" and (not dry_run):
        export_dir.mkdir(parents=True, exist_ok=True)
        ixf_out_p.write_text(ixf_text, encoding="utf-8")
        opt_data.setdefault("spec", {}).setdefault("human_gate", {}).update(
            {
                "status": "APPROVED",
                "approved_eval_id": eval_id,
                "approved_by": approved_by,
                "approved_at": now_iso,
                "note": note,
            }
        )
        res_p.write_text(json.dumps(opt_data, indent=2, ensure_ascii=False), encoding="utf-8")
        export_manifest = {
            "exported_at": now_iso,
            "eval_id": eval_id,
            "gate_status": "APPROVED",
            "approved_by": approved_by,
            "note": note,
            "delta_oil_bopd_sector": eval_rec.get("delta_oil_bopd"),
            "delta_water_bwpd_sector": eval_rec.get("delta_water_bwpd"),
            "well_injection_multipliers": well_mults,
            "mapped_global_measures": mapped_measures,
            "exported_injection_csv": str(target_csv) if csv_edit_res else None,
            "exported_ixf_snippet": str(ixf_out_p),
            "ixf_sha256": _sha256(ixf_text),
            "csv_target_sha256": csv_edit_res.get("target_sha256") if csv_edit_res else None,
        }
        manifest_out_p.write_text(json.dumps(export_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        written = True

    if trace_logger is not None:
        trace_logger.record_human_gate(
            action="intersect_export:{}".format(eval_id),
            status=gate_status,
            approved_by=approved_by if act == "approve" else None,
            note=note or ("dry_run preview" if dry_run else ""),
            artifacts=[str(ixf_out_p), str(target_csv), str(manifest_out_p)] if written else [],
        )

    return {
        "eval_id": eval_id,
        "action": act,
        "gate_status": gate_status,
        "dry_run": bool(dry_run),
        "written": written,
        "approved_by": approved_by,
        "export_dir": str(export_dir),
        "exported_injection_csv": str(target_csv) if (written and csv_edit_res) else None,
        "exported_ixf_snippet": str(ixf_out_p) if written else None,
        "export_manifest": str(manifest_out_p) if written else None,
        "csv_precheck_passed": csv_edit_res.get("precheck_passed") if csv_edit_res else None,
        "csv_rows_changed_preview": (csv_edit_res.get("unified_diff") or "")[:1200] if csv_edit_res else "",
        "ixf_snippet_preview": ixf_text[:1500],
        "mapped_global_measures": mapped_measures,
    }
