#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automatic Fault Diagnosis & Minimal-Diff Self-Healing for OPM Flow 3D Sector Decks.

Reads OPM Flow .PRT / WSL run logs, identifies root causes deterministically (and optionally
enriches with ModelGateway narrative when an LLM key is configured), proposes a minimal
validated patch on MEASURE_PATCH.INC / .DATA with SHA-256 + unified_diff, and optionally
re-runs OPM Flow to verify recovery to 0 errors.

Supported fault categories:
1. INACTIVE_OR_PINCHED_CELL  - Well connection hits an inactive/pinched-out cell (ParallelWellInfo / COMPDAT)
2. INVALID_CONTROL_OR_VALUE  - Negative/zero/out-of-bounds BHP, CF, or rate in MEASURE_PATCH.INC
3. DECK_SYNTAX_OR_KEYWORD    - Malformed keyword, missing slash '/', or invalid item count in patch
4. CONVERGENCE_CUTBACK_STALL - Timestep cutback / Newton failure -> adds conservative solver/tuning hints
5. MISSING_INCLUDE_OR_GRID   - Missing include file or malformed GRIDUNIT
"""

import datetime as dt
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

OPT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = OPT_DIR.parent
SECTOR_DIR = TOOLS_DIR / "sector_builder"
if str(SECTOR_DIR) not in sys.path:
    sys.path.insert(0, str(SECTOR_DIR))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_log_text(prt_path: Optional[Union[str, Path]], log_path: Optional[Union[str, Path]] = None) -> str:
    chunks: List[str] = []
    for p in (prt_path, log_path):
        if not p:
            continue
        pp = Path(p)
        if not pp.is_file():
            continue
        sz = pp.stat().st_size
        with pp.open("rb") as f:
            if sz <= 512 * 1024:
                raw = f.read()
            else:
                head = f.read(128 * 1024)
                f.seek(max(0, sz - 256 * 1024))
                tail = f.read()
                raw = head + b"\n... [truncated] ...\n" + tail
        chunks.append(raw.replace(b"\x00", b"").decode("utf-8", errors="replace"))
    return "\n".join(chunks)


def diagnose_opm_failure(
    prt_path: Optional[Union[str, Path]] = None,
    log_path: Optional[Union[str, Path]] = None,
    raw_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify OPM Flow failure from .PRT / WSL log text into actionable structured findings."""
    text = raw_text if raw_text is not None else _read_log_text(prt_path, log_path)
    findings: List[Dict[str, Any]] = []

    # 1. Inactive / pinched-out cell in ParallelWellInfo (0-based I,J,K!) or COMPDAT warning/error
    m_cell = re.search(
        r"Cells with these i,j,k indices were not found in grid\s*\(well\s*=\s*([^)]+)\)\s*:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)",
        text,
        re.IGNORECASE,
    )
    if m_cell:
        w = m_cell.group(1).strip()
        i1, j1, k1 = int(m_cell.group(2)) + 1, int(m_cell.group(3)) + 1, int(m_cell.group(4)) + 1
        findings.append(
            {
                "category": "INACTIVE_OR_PINCHED_CELL",
                "severity": "FATAL",
                "well": w,
                "cell_1based": [i1, j1, k1],
                "evidence": m_cell.group(0),
                "recommended_fix": "Remove or relocate inactive/pinched-out connection ({},{},{}) for well {}".format(i1, j1, k1, w),
            }
        )

    # Also detect out-of-bounds I/J/K index in COMPDAT / WELOPEN / WELSPECS
    m_oob = re.search(
        r"(?:COMPDAT|WELOPEN|WELSPECS)[^\n]*(?:out of bounds|outside grid|greater than|invalid.*index|dimension)[^\n]*",
        text,
        re.IGNORECASE,
    )
    if not m_oob:
        m_oob = re.search(
            r"(?:i|j|k)\s*(?:index|coordinate)?\s*[:=]?\s*(\d+)[^\n]*(?:outside|exceeds|out of range|not in grid)",
            text,
            re.IGNORECASE,
        )
    if m_oob and not m_cell:
        findings.append(
            {
                "category": "INACTIVE_OR_PINCHED_CELL",
                "severity": "FATAL",
                "evidence": m_oob.group(0).strip()[:220],
                "recommended_fix": "Remove out-of-bounds cell connection from MEASURE_PATCH.INC or clamp to active sector bounds",
            }
        )

    # 2. Invalid control / negative value / BHP violation / parser numeric error in MEASURE_PATCH.INC
    m_patch_err = re.search(
        r"(?:MEASURE_PATCH\.INC[^\n]*line\s+(\d+)|In file:[^\n]*MEASURE_PATCH\.INC[^\n]*line\s+(\d+))",
        text,
        re.IGNORECASE,
    )
    m_neg_or_inv = re.search(
        r"(?:Invalid value|Failed to parse|negative|must be positive|cannot be negative|BHP.*limit|WCONPROD|WCONINJE|COMPDAT|WELOPEN)[^\n]*(?:MEASURE_PATCH\.INC|invalid|negative|error|unrecoverable)[^\n]*",
        text,
        re.IGNORECASE,
    )
    if m_patch_err or re.search(r"MEASURE_PATCH\.INC", text, re.IGNORECASE):
        line_no = int(m_patch_err.group(1) or m_patch_err.group(2)) if m_patch_err else None
        # Grab error snippet around MEASURE_PATCH.INC
        err_lines = [
            ln.strip()
            for ln in text.splitlines()
            if any(k in ln for k in ("Error:", "Problem", "MEASURE_PATCH.INC", "Invalid", "Unrecoverable", "negative"))
        ]
        cat = "INVALID_CONTROL_OR_VALUE"
        if any(k in text.lower() for k in ("unknown keyword", "unrecognized keyword", "unterminated", "parse error", "syntax")):
            cat = "DECK_SYNTAX_OR_KEYWORD"
        elif any(k in text.lower() for k in ("out of bounds", "outside", "greater than", "invalid i", "invalid k")):
            cat = "INACTIVE_OR_PINCHED_CELL"
        findings.append(
            {
                "category": cat,
                "severity": "FATAL",
                "file": "include/MEASURE_PATCH.INC",
                "line": line_no,
                "evidence": " | ".join(err_lines[:4])[:300],
                "recommended_fix": "Sanitize offending keyword/value at MEASURE_PATCH.INC line {}".format(line_no or "patch_slot"),
            }
        )
    elif m_neg_or_inv and not findings:
        findings.append(
            {
                "category": "INVALID_CONTROL_OR_VALUE",
                "severity": "FATAL",
                "evidence": m_neg_or_inv.group(0).strip()[:220],
                "recommended_fix": "Clamp BHP/rate/CF parameters into physical ECLIPSE_FIELD bounds",
            }
        )

    # 3. Convergence cutback / minimum timestep stall
    if re.search(r"(?:Minimum time step|Convergence failure|Solver failed to converge|Too many failed timesteps)", text, re.IGNORECASE):
        findings.append(
            {
                "category": "CONVERGENCE_CUTBACK_STALL",
                "severity": "ERROR",
                "evidence": "OPM Flow hit timestep cutback or nonlinear convergence limit",
                "recommended_fix": "Retry with relaxed solver tuning (--newton-max-iterations=25 --solver-max-restarts=15) and check aggressive BHP limits",
            }
        )

    # 4. Missing GRIDUNIT / include file
    m_inc = re.search(r"(?:GRIDUNIT not found|Could not open|No such file|Cannot find include)[^\n]*", text, re.IGNORECASE)
    if m_inc:
        findings.append(
            {
                "category": "MISSING_INCLUDE_OR_GRID",
                "severity": "FATAL",
                "evidence": m_inc.group(0).strip()[:220],
                "recommended_fix": "Regenerate GRID_SECTOR.EGRID with GRIDUNIT or verify relative INCLUDE paths",
            }
        )

    primary = findings[0]["category"] if findings else "UNKNOWN_OR_CLEAN"
    return {
        "diagnosed_at": dt.datetime.now().isoformat(timespec="seconds"),
        "primary_category": primary,
        "finding_count": len(findings),
        "findings": findings,
    }


def _sanitize_measure_patch_text(
    patch_text: str,
    diagnosis: Dict[str, Any],
    sector_dimens: Tuple[int, int, int],
) -> Tuple[str, List[str]]:
    """Apply minimal targeted physical repair inside MEASURE_PATCH.INC."""
    ni, nj, nk = int(sector_dimens[0]), int(sector_dimens[1]), int(sector_dimens[2])
    actions: List[str] = []
    lines = patch_text.splitlines()
    out_lines: List[str] = []

    bad_cells = set()
    for f in diagnosis.get("findings") or []:
        if f.get("category") == "INACTIVE_OR_PINCHED_CELL" and f.get("cell_1based"):
            c = f["cell_1based"]
            bad_cells.add((f.get("well", "").strip(), int(c[0]), int(c[1]), int(c[2])))

    in_block: Optional[str] = None
    skip_unknown_block = False
    valid_keywords = {"COMPDAT", "WELOPEN", "WELSPECS", "WCONPROD", "WCONINJE", "WPIMULT", "DATES"}

    for idx, ln in enumerate(lines, 1):
        s = ln.strip()
        if not s or s.startswith("--"):
            out_lines.append(ln)
            continue

        # Detect top-level keyword line (alphabetic uppercase token with no leading quote/digit)
        toks = s.replace("'", "").split()
        first_tok = toks[0].upper() if toks else ""
        if in_block is None and re.match(r"^[A-Z][A-Z0-9_]{2,}$", first_tok) and "/" not in s:
            if first_tok in valid_keywords:
                in_block = first_tok
                skip_unknown_block = False
                out_lines.append(ln)
            else:
                # Unknown/corrupted keyword -> comment out until its terminating '/'
                skip_unknown_block = True
                actions.append("Commented out unrecognized keyword '{}' at line {}".format(first_tok, idx))
                out_lines.append("-- [AUTO-HEAL REMOVED UNKNOWN KEYWORD] " + ln)
            continue

        if skip_unknown_block:
            out_lines.append("-- [AUTO-HEAL] " + ln)
            if s.endswith("/"):
                skip_unknown_block = False
            continue

        if s == "/":
            in_block = None
            out_lines.append(ln)
            continue

        # Inside a known keyword block: validate & minimally repair row
        if in_block == "COMPDAT":
            # Format: 'WELL' I J K1 K2 'OPEN' 1* CF DIAM /
            if len(toks) >= 5:
                w = toks[0]
                try:
                    ci, cj, ck1, ck2 = int(toks[1]), int(toks[2]), int(toks[3]), int(toks[4])
                except Exception:
                    actions.append("Commented out malformed COMPDAT line {}".format(idx))
                    out_lines.append("-- [AUTO-HEAL MALFORMED] " + ln)
                    continue
                if (w, ci, cj, ck1) in bad_cells or not (1 <= ci <= ni and 1 <= cj <= nj and 1 <= ck1 <= nk and 1 <= ck2 <= nk):
                    actions.append(
                        "Removed invalid/inactive COMPDAT cell ({},{},{}) for well {} at line {}".format(ci, cj, ck1, w, idx)
                    )
                    out_lines.append("-- [AUTO-HEAL REMOVED INVALID CELL] " + ln)
                    continue
                # Check CF (item 8 -> toks[7]) for negative/zero/huge value
                if len(toks) >= 8 and not toks[7].endswith("*"):
                    try:
                        cf_val = float(toks[7])
                        if cf_val <= 0.0 or cf_val > 50000.0:
                            cf_fixed = max(0.5, min(500.0, abs(cf_val) if cf_val != 0 else 5.0))
                            ln_fixed = re.sub(
                                r"(\b1\*\s+)" + re.escape(toks[7]),
                                r"\g<1>{:.5f}".format(cf_fixed),
                                ln,
                                count=1,
                            )
                            actions.append("Clamped invalid COMPDAT CF={} -> {:.5f} for well {} at line {}".format(cf_val, cf_fixed, w, idx))
                            out_lines.append(ln_fixed)
                            continue
                    except Exception:
                        pass
            if not s.endswith("/"):
                ln = ln.rstrip() + " /"
                actions.append("Appended missing record terminator '/' at COMPDAT line {}".format(idx))
            out_lines.append(ln)

        elif in_block == "WELOPEN":
            if len(toks) >= 5:
                w = toks[0]
                try:
                    ci, cj, ck = int(toks[2]), int(toks[3]), int(toks[4])
                    if (w, ci, cj, ck) in bad_cells or not (1 <= ci <= ni and 1 <= cj <= nj and 1 <= ck <= nk):
                        actions.append(
                            "Removed invalid/inactive WELOPEN cell ({},{},{}) for well {} at line {}".format(ci, cj, ck, w, idx)
                        )
                        out_lines.append("-- [AUTO-HEAL REMOVED INVALID CELL] " + ln)
                        continue
                except Exception:
                    pass
            if not s.endswith("/"):
                ln = ln.rstrip() + " /"
                actions.append("Appended missing record terminator '/' at WELOPEN line {}".format(idx))
            out_lines.append(ln)

        elif in_block == "WCONPROD":
            # Only clamp genuinely negative numerics (< 0) OR extreme final BHP item (> 10000 psi);
            # NEVER alter legitimate high oil/liquid rate targets (e.g. 15000 STB/D)!
            repaired = ln
            # 1. Negative numbers anywhere in WCONPROD are physically invalid
            for ns in re.findall(r"(?<![A-Za-z0-9_*])(-\d+(?:\.\d+)?)(?=\s*(?:/|\s|$))", repaired):
                val = float(ns)
                safe_v = 2200.0
                repaired = repaired.replace(ns, "{:.2f}".format(safe_v), 1)
                actions.append("Clamped negative WCONPROD numeric {} -> {:.2f} at line {}".format(val, safe_v, idx))
            # 2. Check trailing BHP limit token right before '/' (e.g. `5* 25000.0 /` -> clamp to 5000.0)
            m_bhp = re.search(r"(\s)(\d+(?:\.\d+)?)(\s*/\s*)$", repaired)
            if m_bhp and float(m_bhp.group(2)) > 10000.0:
                old_b = float(m_bhp.group(2))
                repaired = repaired[: m_bhp.start(2)] + "5000.00" + repaired[m_bhp.end(2) :]
                actions.append("Clamped extreme WCONPROD BHP limit {} -> 5000.00 at line {}".format(old_b, idx))
            if not repaired.strip().endswith("/"):
                repaired = repaired.rstrip() + " /"
                actions.append("Appended missing '/' at WCONPROD line {}".format(idx))
            out_lines.append(repaired)

        elif in_block == "WCONINJE":
            nums = re.findall(r"(?<![A-Za-z0-9_*])(-?\d+(?:\.\d+)?)(?=\s*(?:/|\s|$))", ln)
            repaired = ln
            for ns in nums:
                val = float(ns)
                if val < 0.0:
                    safe_v = abs(val)
                    repaired = repaired.replace(ns, "{:.2f}".format(safe_v), 1)
                    actions.append("Clamped negative WCONINJE value {} -> {:.2f} at line {}".format(val, safe_v, idx))
            if not repaired.strip().endswith("/"):
                repaired = repaired.rstrip() + " /"
                actions.append("Appended missing '/' at WCONINJE line {}".format(idx))
            out_lines.append(repaired)

        else:
            out_lines.append(ln)

    # Clean up empty keyword blocks (e.g., COMPDAT followed immediately by only comments and '/')
    cleaned_lines: List[str] = []
    i = 0
    while i < len(out_lines):
        s = out_lines[i].strip()
        if s in valid_keywords:
            # Look ahead to matching '/'
            j = i + 1
            has_active_row = False
            while j < len(out_lines) and out_lines[j].strip() != "/":
                st = out_lines[j].strip()
                if st and not st.startswith("--"):
                    has_active_row = True
                j += 1
            if not has_active_row and j < len(out_lines) and out_lines[j].strip() == "/":
                cleaned_lines.append("-- [AUTO-HEAL DROPPED EMPTY BLOCK] " + out_lines[i])
                for k in range(i + 1, j + 1):
                    cleaned_lines.append(out_lines[k] if out_lines[k].strip().startswith("--") else "-- [AUTO-HEAL] " + out_lines[k])
                i = j + 1
                continue
        cleaned_lines.append(out_lines[i])
        i += 1

    return "\n".join(cleaned_lines) + "\n", actions


def auto_heal_sector_run(
    sector_dir: Union[str, Path],
    failed_run_result: Dict[str, Any],
    patch_path: Optional[Union[str, Path]] = None,
    dry_run: bool = False,
    rerun_after_heal: bool = True,
    n_procs: int = 8,
    threads_per_process: int = 2,
    max_retries: int = 2,
    gateway: Optional[Any] = None,
) -> Dict[str, Any]:
    """Diagnose a failed OPM Flow sector run, apply minimal repair (up to max_retries), and optionally rerun."""
    sdir = Path(sector_dir).resolve()
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    dimens = tuple(int(x) for x in manifest["sector_dimens"])
    p_file = Path(patch_path).resolve() if patch_path else Path(manifest["measure_patch_inc"]).resolve()

    diag = failed_run_result.get("diagnostics") or {}
    diagnosis = diagnose_opm_failure(
        prt_path=diag.get("prt_path"),
        log_path=failed_run_result.get("log_path"),
    )

    old_text = p_file.read_text(encoding="utf-8") if p_file.is_file() else ""
    new_text, actions = _sanitize_measure_patch_text(old_text, diagnosis, dimens)

    # P1-2: Also repair broken relative INCLUDE path in MEASURE_PATCH.INC when MISSING_INCLUDE_OR_GRID occurs
    if diagnosis["primary_category"] == "MISSING_INCLUDE_OR_GRID" and "INCLUDE" in new_text:
        fixed_inc = re.sub(r"'include/([^']+)'", lambda m: "'{}'".format((sdir / "include" / m.group(1)).as_posix()), new_text)
        if fixed_inc != new_text:
            new_text = fixed_inc
            actions.append("Resolved broken relative INCLUDE path inside MEASURE_PATCH.INC against sector include dir")

    extra_solver_args: List[str] = []
    if diagnosis["primary_category"] == "CONVERGENCE_CUTBACK_STALL":
        extra_solver_args = ["--newton-max-iterations=25", "--solver-max-restarts=15"]
        actions.append("Added conservative OPM Flow solver flags: {}".format(" ".join(extra_solver_args)))

    # Optional LLM narrative enrichment ONLY when a live API key is configured
    llm_diagnostic_note: Optional[str] = None
    if gateway is not None:
        try:
            st = gateway.status()
            if st.get("api_key_present") and not str(st.get("api_key_env", "")).startswith("OLLAMA"):
                resp = gateway.chat(
                    messages=[
                        {"role": "system", "content": "Provide a 2-sentence reservoir simulation diagnosis of this OPM Flow failure."},
                        {"role": "user", "content": json.dumps(diagnosis, ensure_ascii=False)},
                    ],
                    role="tool_caller",
                    temperature=0.0,
                )
                llm_diagnostic_note = (resp.get("content") or "").strip() or None
        except Exception:
            llm_diagnostic_note = None

    diff_txt = "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=str(p_file),
            tofile=str(p_file),
            n=3,
        )
    )

    written = False
    backup_path: Optional[str] = None
    if (not dry_run) and actions and new_text != old_text and p_file.is_file():
        bak = p_file.with_name("{}.healbak.{}".format(p_file.name, dt.datetime.now().strftime("%Y%m%d_%H%M%S")))
        shutil.copy2(str(p_file), str(bak))
        backup_path = str(bak)
        p_file.write_text(new_text, encoding="utf-8")
        written = True

    rerun_res: Optional[Dict[str, Any]] = None
    healed = False
    attempts_used = 0
    if (not dry_run) and rerun_after_heal and (written or extra_solver_args):
        from spec_and_solver import OpmFlowAdapter
        adapter = OpmFlowAdapter()
        data_p = Path(failed_run_result.get("data_path") or manifest["data_path"])
        out_dir = Path(failed_run_result.get("output_dir") or (sdir / "opm_healed"))
        cur_extra = list(extra_solver_args)
        for attempt in range(1, max(1, int(max_retries)) + 1):
            attempts_used = attempt
            rerun_res = adapter.run_sync(
                data_p,
                config={
                    "output_dir": str(out_dir.parent / (out_dir.name + "_healed_a{}".format(attempt))),
                    "n_procs": n_procs,
                    "threads_per_process": threads_per_process,
                    "extra_args": cur_extra or None,
                },
            )
            if rerun_res.get("status") == "DONE" and int((rerun_res.get("diagnostics") or {}).get("error_count", 1)) == 0:
                healed = True
                break
            # Second attempt: escalate solver relaxation automatically
            if "--newton-max-iterations=25" not in cur_extra:
                cur_extra.extend(["--newton-max-iterations=25", "--solver-max-restarts=15"])

    return {
        "diagnosis": diagnosis,
        "llm_diagnostic_note": llm_diagnostic_note,
        "patch_path": str(p_file),
        "actions_taken": actions,
        "dry_run": bool(dry_run),
        "written": written,
        "backup_path": backup_path,
        "source_sha256": _sha256(old_text),
        "target_sha256": _sha256(new_text),
        "unified_diff": diff_txt,
        "extra_solver_args": extra_solver_args,
        "attempts_used": attempts_used,
        "rerun_result": rerun_res,
        "healed": healed,
    }
