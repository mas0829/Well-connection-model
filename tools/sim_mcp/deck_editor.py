#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Whitelist-only Safe Deck Editor with Unified Diff, Backup, and Prechecks.

Cross-compatible with Python 3.7+ and 3.11+ (stdlib only).
Never edits arbitrary lines or silently overwrites production decks:
- Supports 5 strict templates:
  1. injection_csv: Update/create INTERSECT CSVControl injection schedule
     (matches my_injection_rates_opt1.csv / opt2.csv schema).
  2. ixf_welopen: Create/update WELOPEN_*.ixf status blocks (OPEN/SHUT/CLOSED/STOP).
  3. ixf_pimult: Create/update PIMULT_*.ixf PiMultiplier blocks (0 < val <= 50).
  4. sector_data_patch: Replace ONLY tagged `-- BEGIN_SIM_MCP_PATCH:<tag>` blocks
     inside .DATA/.INC files using whitelisted Eclipse keywords.
  5. afi_include_variant: Derive a new .afi scenario variant cloning a base .afi
     and adding/replacing an INCLUDE inside `SIMULATION fm { ... }`.
- Supports dry_run=True (default) to preview unified_diff and precheck results
  before writing any file, plus automatic SHA-256 verification and .bak backup.
"""

import csv
import datetime as dt
import difflib
import hashlib
import io
import math
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


ALLOWED_TEMPLATES = (
    "injection_csv",
    "ixf_welopen",
    "ixf_pimult",
    "sector_data_patch",
    "afi_include_variant",
)

INJ_CSV_HEADERS = [
    "Date",
    "$Well_name",
    "Well $Well_name constraints: WATER_INJECTION_RATE",
    "Well $Well_name Constraints: BOTTOM_HOLE_PRESSURE",
]

ALLOWED_WELOPEN_STATUSES = {"OPEN", "SHUT", "CLOSED", "STOP"}
ALLOWED_DATA_PATCH_KEYWORDS = {
    "WCONINJE",
    "WCONPROD",
    "WELOPEN",
    "COMPDAT",
    "WPIMULT",
    "WELSPECS",
}

_DATE_PATTERNS = ("%Y-%m-%d", "%d-%b-%Y", "%d/%m/%Y", "%d-%m-%Y")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_date_flexible(raw: str) -> dt.date:
    s = str(raw).strip().strip('"')
    for fmt in _DATE_PATTERNS:
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError("Unrecognized date {!r}; expected YYYY-MM-DD or DD-Mon-YYYY".format(raw))


def _format_csv_date(d: dt.date) -> str:
    # Matches "2-Jan-2026" style seen in my_injection_rates_opt2.csv
    return "{}-{}".format(d.day, d.strftime("%b-%Y"))


def _format_ixf_date(d: dt.date) -> str:
    # Matches "03-Jan-2027" style seen in WELOPEN_P5_BP27.ixf
    return d.strftime("%d-%b-%Y")


def _safe_float(val: Any, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError("{} must be finite, got {!r}".format(name, val))
    return f


def _build_unified_diff(old_text: str, new_text: str, from_label: str, to_label: str, max_lines: int = 200) -> Tuple[str, str]:
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=from_label,
            tofile=to_label,
            n=3,
        )
    )
    full_diff = "".join(diff_lines)
    if len(diff_lines) > max_lines:
        preview = "".join(diff_lines[:max_lines]) + "\n... [truncated {} diff lines] ...\n".format(len(diff_lines) - max_lines)
    else:
        preview = full_diff
    return full_diff, preview


def _render_injection_csv(
    source_path: Optional[Path],
    params: Dict[str, Any],
    known_wells: Optional[Set[str]] = None,
) -> Tuple[str, str, List[str], List[str]]:
    """Render updated injection CSV text + precheck errors/warnings."""
    errors: List[str] = []
    warnings: List[str] = []

    old_text = ""
    rows: List[Dict[str, str]] = []
    if source_path is not None:
        if not source_path.is_file():
            raise FileNotFoundError("Source injection CSV not found: {}".format(source_path))
        old_text = source_path.read_text(encoding="utf-8-sig")
        reader = csv.DictReader(io.StringIO(old_text))
        if reader.fieldnames != INJ_CSV_HEADERS:
            warnings.append("Source CSV headers {} differ from standard {}".format(reader.fieldnames, INJ_CSV_HEADERS))
        for r in reader:
            if not r.get("Date") or not r.get("$Well_name"):
                continue
            rows.append({h: str(r.get(h, "")).strip() for h in INJ_CSV_HEADERS})

    updates = params.get("updates") or []
    if not isinstance(updates, list) or not updates:
        raise ValueError("injection_csv params.updates must be a non-empty list of {date, well, water_injection_rate, [bhp_psi]}")

    rate_min = float(params.get("min_rate_bwpd", 0.0))
    rate_max = float(params.get("max_rate_bwpd", 100000.0))
    bhp_min = float(params.get("min_bhp_psi", 500.0))
    bhp_max = float(params.get("max_bhp_psi", 12000.0))
    default_bhp = float(params.get("default_bhp_psi", 6200.0))

    # Index existing rows by (iso_date, well)
    idx_map: Dict[Tuple[str, str], int] = {}
    for idx, r in enumerate(rows):
        try:
            d_iso = _parse_date_flexible(r["Date"]).isoformat()
            idx_map[(d_iso, r["$Well_name"].strip())] = idx
        except ValueError:
            pass

    for i, upd in enumerate(updates):
        well = str(upd.get("well", "")).strip()
        if not well:
            errors.append("updates[{}]: empty well name".format(i))
            continue
        if known_wells is not None and well not in known_wells:
            warnings.append("updates[{}]: well {!r} not in cached SMSPEC wells list".format(i, well))
        try:
            d_obj = _parse_date_flexible(upd["date"])
        except Exception as exc:
            errors.append("updates[{}]: invalid date ({})".format(i, exc))
            continue

        try:
            rate = _safe_float(upd["water_injection_rate"], "water_injection_rate")
            if rate < rate_min or rate > rate_max:
                errors.append(
                    "updates[{}]: well={} rate={} outside bounds [{}, {}] BWPD".format(
                        i, well, rate, rate_min, rate_max
                    )
                )
                continue
        except Exception as exc:
            errors.append("updates[{}]: {}".format(i, exc))
            continue

        bhp_raw = upd.get("bhp_psi")
        if bhp_raw is None and (d_obj.isoformat(), well) in idx_map:
            prev_bhp = rows[idx_map[(d_obj.isoformat(), well)]].get(INJ_CSV_HEADERS[3], "")
            bhp_val = float(prev_bhp) if prev_bhp else default_bhp
        else:
            bhp_val = default_bhp if bhp_raw is None else _safe_float(bhp_raw, "bhp_psi")
        if bhp_val < bhp_min or bhp_val > bhp_max:
            errors.append(
                "updates[{}]: well={} bhp_psi={} outside bounds [{}, {}]".format(
                    i, well, bhp_val, bhp_min, bhp_max
                )
            )
            continue

        key = (d_obj.isoformat(), well)
        new_row = {
            INJ_CSV_HEADERS[0]: _format_csv_date(d_obj),
            INJ_CSV_HEADERS[1]: well,
            INJ_CSV_HEADERS[2]: "{:.1f}".format(rate),
            INJ_CSV_HEADERS[3]: "{:g}".format(bhp_val),
        }
        if key in idx_map:
            rows[idx_map[key]] = new_row
        else:
            idx_map[key] = len(rows)
            rows.append(new_row)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=INJ_CSV_HEADERS, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return old_text, buf.getvalue(), errors, warnings


def _render_ixf_welopen(
    source_path: Optional[Path],
    params: Dict[str, Any],
    known_wells: Optional[Set[str]] = None,
) -> Tuple[str, str, List[str], List[str]]:
    """Render WELOPEN .ixf blocks cleanly (preserving base text and appending/replacing date block)."""
    errors: List[str] = []
    warnings: List[str] = []
    old_text = source_path.read_text(encoding="utf-8-sig") if (source_path and source_path.is_file()) else ""

    entries = params.get("entries") or []
    if not isinstance(entries, list) or not entries:
        raise ValueError("ixf_welopen params.entries must be a non-empty list of {date, well, status}")

    grouped: Dict[str, List[Tuple[str, str]]] = {}
    for i, item in enumerate(entries):
        well = str(item.get("well", "")).strip()
        status = str(item.get("status", "")).strip().upper()
        if not well:
            errors.append("entries[{}]: empty well name".format(i))
            continue
        if status not in ALLOWED_WELOPEN_STATUSES:
            errors.append("entries[{}]: invalid status {!r}; allowed={}".format(i, status, sorted(ALLOWED_WELOPEN_STATUSES)))
            continue
        if known_wells is not None and well not in known_wells:
            warnings.append("entries[{}]: well {!r} not in cached SMSPEC wells list".format(i, well))
        try:
            d_str = _format_ixf_date(_parse_date_flexible(item["date"]))
        except Exception as exc:
            errors.append("entries[{}]: invalid date ({})".format(i, exc))
            continue
        grouped.setdefault(d_str, []).append((well, status))

    lines: List[str] = []
    if old_text.strip():
        lines.append(old_text.rstrip())
        lines.append("")
    lines.append("# --- Added by sim_mcp whitelist template: ixf_welopen ---")
    for d_str, items in grouped.items():
        lines.append('DATE "{}"'.format(d_str))
        lines.append("")
        for well, status in items:
            lines.append('Well "{}" {{'.format(well))
            lines.append("Status={}".format(status))
            lines.append("}")
            lines.append("")
    new_text = "\n".join(lines).rstrip() + "\n"
    return old_text, new_text, errors, warnings


def _render_ixf_pimult(
    source_path: Optional[Path],
    params: Dict[str, Any],
    known_wells: Optional[Set[str]] = None,
) -> Tuple[str, str, List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    old_text = source_path.read_text(encoding="utf-8-sig") if (source_path and source_path.is_file()) else ""

    entries = params.get("entries") or []
    if not isinstance(entries, list) or not entries:
        raise ValueError("ixf_pimult params.entries must be a non-empty list of {date, well, pi_multiplier}")

    min_mult = float(params.get("min_multiplier", 1e-4))
    max_mult = float(params.get("max_multiplier", 50.0))

    grouped: Dict[str, List[Tuple[str, float]]] = {}
    for i, item in enumerate(entries):
        well = str(item.get("well", "")).strip()
        if not well:
            errors.append("entries[{}]: empty well name".format(i))
            continue
        if known_wells is not None and well not in known_wells:
            warnings.append("entries[{}]: well {!r} not in cached SMSPEC wells list".format(i, well))
        try:
            d_str = _format_ixf_date(_parse_date_flexible(item["date"]))
            mult = _safe_float(item["pi_multiplier"], "pi_multiplier")
            if mult < min_mult or mult > max_mult:
                errors.append("entries[{}]: well={} pi_multiplier={} outside [{}, {}]".format(i, well, mult, min_mult, max_mult))
                continue
        except Exception as exc:
            errors.append("entries[{}]: {}".format(i, exc))
            continue
        grouped.setdefault(d_str, []).append((well, mult))

    lines: List[str] = []
    if old_text.strip():
        lines.append(old_text.rstrip())
        lines.append("")
    lines.append("# --- Added by sim_mcp whitelist template: ixf_pimult ---")
    for d_str, items in grouped.items():
        lines.append('DATE "{}"'.format(d_str))
        for well, mult in items:
            lines.append('Well "{}" {{'.format(well))
            lines.append("PiMultiplier={:g}".format(mult))
            lines.append("}")
        lines.append("")
    new_text = "\n".join(lines).rstrip() + "\n"
    return old_text, new_text, errors, warnings


def _render_sector_data_patch(
    source_path: Optional[Path],
    params: Dict[str, Any],
) -> Tuple[str, str, List[str], List[str]]:
    """Replace ONLY tagged `-- BEGIN_SIM_MCP_PATCH:<tag>` ... `-- END_SIM_MCP_PATCH:<tag>` blocks."""
    if source_path is None or not source_path.is_file():
        raise FileNotFoundError("sector_data_patch requires an existing source .DATA/.INC file")
    old_text = source_path.read_text(encoding="utf-8", errors="replace")
    tag = str(params.get("patch_tag", "")).strip()
    keyword = str(params.get("keyword", "")).strip().upper()
    records = params.get("records") or []
    errors: List[str] = []
    warnings: List[str] = []

    if not tag or not re.match(r"^[A-Za-z0-9_.-]+$", tag):
        raise ValueError("Invalid patch_tag {!r}".format(tag))
    if keyword not in ALLOWED_DATA_PATCH_KEYWORDS:
        raise ValueError("Keyword {!r} not in whitelist {}".format(keyword, sorted(ALLOWED_DATA_PATCH_KEYWORDS)))
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list of Eclipse keyword record lines")

    begin_marker = "-- BEGIN_SIM_MCP_PATCH:{}".format(tag)
    end_marker = "-- END_SIM_MCP_PATCH:{}".format(tag)
    pattern = re.compile(
        re.escape(begin_marker) + r".*?" + re.escape(end_marker),
        re.DOTALL,
    )
    if not pattern.search(old_text):
        raise ValueError("Tagged block {!r} ... {!r} not found in {}".format(begin_marker, end_marker, source_path))

    # Validate records contain only safe ASCII Eclipse syntax and end with '/'
    clean_lines: List[str] = [begin_marker, keyword]
    for idx, rec in enumerate(records):
        line = str(rec).strip()
        if not line:
            continue
        if any(bad in line.upper() for bad in ("INCLUDE", "GRID", "PORO", "PERM", "SOLUTION", "PROPS")):
            errors.append("records[{}]: disallowed structural keyword in patch line {!r}".format(idx, line))
            continue
        if not line.endswith("/"):
            line = line + " /"
        clean_lines.append("  " + line)
    clean_lines.append("/")
    clean_lines.append(end_marker)
    replacement = "\n".join(clean_lines)

    new_text = pattern.sub(replacement, old_text, count=1)
    return old_text, new_text, errors, warnings


def _render_afi_include_variant(
    source_path: Optional[Path],
    params: Dict[str, Any],
) -> Tuple[str, str, List[str], List[str]]:
    """Derive an .afi scenario file by adding/replacing an INCLUDE inside `SIMULATION fm { ... }`."""
    if source_path is None or not source_path.is_file():
        raise FileNotFoundError("afi_include_variant requires an existing source .afi file")
    old_text = source_path.read_text(encoding="utf-8", errors="replace")
    include_file = str(params.get("include_file", "")).strip()
    replace_file = str(params.get("replace_file", "")).strip() if params.get("replace_file") else None
    preserve = bool(params.get("preserve", True))
    errors: List[str] = []
    warnings: List[str] = []

    if not include_file:
        raise ValueError("include_file must be non-empty")

    inc_stmt = '  INCLUDE "{}" {{ type="ixf"{} }}'.format(
        include_file, ' preserve="True"' if preserve else ""
    )

    lines = old_text.splitlines()
    out_lines: List[str] = []
    in_fm = False
    inserted = False
    replaced = False

    for line in lines:
        s = line.strip()
        if re.match(r"^SIMULATION\s+fm\b", s, re.IGNORECASE):
            in_fm = True
            out_lines.append(line)
            continue
        if in_fm:
            if replace_file and ('"{}"'.format(replace_file) in line):
                out_lines.append(inc_stmt)
                replaced = True
                inserted = True
                continue
            if s.startswith("}"):
                if not inserted:
                    out_lines.append(inc_stmt)
                    inserted = True
                in_fm = False
                out_lines.append(line)
                continue
            if s.upper().startswith("EXTENSION") and not inserted:
                out_lines.append(inc_stmt)
                inserted = True
        out_lines.append(line)

    if not inserted:
        errors.append("Could not locate `SIMULATION fm { ... }` block in {}".format(source_path))
    if replace_file and not replaced:
        warnings.append("replace_file {!r} not found in SIMULATION fm; appended {!r} instead".format(replace_file, include_file))

    inc_path = source_path.parent / include_file
    if not inc_path.exists():
        warnings.append("Included file {} does not exist yet next to {}".format(include_file, source_path.name))

    new_text = "\n".join(out_lines) + "\n"
    return old_text, new_text, errors, warnings


def apply_whitelist_deck_edit(
    template_type: str,
    params: Dict[str, Any],
    source_path: Optional[Union[str, Path]] = None,
    target_path: Optional[Union[str, Path]] = None,
    dry_run: bool = True,
    allow_in_place: bool = False,
    known_wells: Optional[Sequence[str]] = None,
    diff_output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Apply a whitelisted deck edit template, returning diff, SHA-256 hashes, and prechecks."""
    tpl = str(template_type).strip().lower()
    if tpl not in ALLOWED_TEMPLATES:
        raise ValueError("Unsupported template_type {!r}; allowed={}".format(template_type, ALLOWED_TEMPLATES))

    src_p = Path(source_path).resolve() if source_path else None
    well_set = set(known_wells) if known_wells is not None else None

    if tpl == "injection_csv":
        old_text, new_text, errors, warnings = _render_injection_csv(src_p, params, well_set)
        default_ext = ".csv"
    elif tpl == "ixf_welopen":
        old_text, new_text, errors, warnings = _render_ixf_welopen(src_p, params, well_set)
        default_ext = ".ixf"
    elif tpl == "ixf_pimult":
        old_text, new_text, errors, warnings = _render_ixf_pimult(src_p, params, well_set)
        default_ext = ".ixf"
    elif tpl == "sector_data_patch":
        old_text, new_text, errors, warnings = _render_sector_data_patch(src_p, params)
        default_ext = ".DATA"
    else:
        old_text, new_text, errors, warnings = _render_afi_include_variant(src_p, params)
        default_ext = ".afi"

    # Resolve safe target path (never silently overwrite production source unless allow_in_place=True)
    if target_path:
        tgt_p = Path(target_path).resolve()
    elif src_p is not None:
        tgt_p = src_p.with_name("{}_sim_mcp_patched{}".format(src_p.stem, src_p.suffix or default_ext))
    else:
        ts_tag = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        tgt_p = Path.cwd() / "sim_mcp_{}_{}{}".format(tpl, ts_tag, default_ext)

    if src_p is not None and tgt_p == src_p and not allow_in_place:
        raise ValueError(
            "Refusing in-place overwrite of {} unless allow_in_place=True; specify a new target_path".format(src_p)
        )

    full_diff, preview_diff = _build_unified_diff(
        old_text,
        new_text,
        str(src_p) if src_p else "<new>",
        str(tgt_p),
    )

    precheck_passed = len(errors) == 0
    written = False
    backup_path: Optional[str] = None
    diff_path: Optional[str] = None

    if diff_output_dir is not None:
        d_dir = Path(diff_output_dir)
        d_dir.mkdir(parents=True, exist_ok=True)
        d_file = d_dir / "{}_{}.patch".format(tpl, dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        d_file.write_text(full_diff, encoding="utf-8")
        diff_path = str(d_file)

    if not dry_run:
        if not precheck_passed:
            raise ValueError("Precheck failed, refusing to write {}: {}".format(tgt_p, errors))
        tgt_p.parent.mkdir(parents=True, exist_ok=True)
        if tgt_p.exists():
            bak_p = tgt_p.with_name("{}.bak.{}".format(tgt_p.name, dt.datetime.now().strftime("%Y%m%d_%H%M%S")))
            shutil.copy2(str(tgt_p), str(bak_p))
            backup_path = str(bak_p)
        tgt_p.write_text(new_text, encoding="utf-8")
        written = True

    return {
        "template_type": tpl,
        "dry_run": bool(dry_run),
        "written": written,
        "source_path": str(src_p) if src_p else None,
        "target_path": str(tgt_p),
        "backup_path": backup_path,
        "diff_path": diff_path,
        "source_sha256": _sha256_text(old_text) if src_p else None,
        "target_sha256": _sha256_text(new_text),
        "precheck_passed": precheck_passed,
        "precheck_errors": errors,
        "precheck_warnings": warnings,
        "unified_diff": preview_diff,
    }
