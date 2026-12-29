#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OPM Flow WSL2 SolverAdapter: Windows<->WSL2 path bridge, runner, .PRT parser, and .UNSMRY reader.

Strictly Python 3.7.0+ compatible (works in both Python 3.7 and Python 3.11+).
Reuses tools/intersect_parser/ecl_common.py to read OPM Flow's standard .SMSPEC/.UNSMRY outputs.
"""

import datetime as dt
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

SECTOR_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SECTOR_DIR.parent
INTERSECT_PARSER_DIR = TOOLS_DIR / "intersect_parser"
if str(INTERSECT_PARSER_DIR) not in sys.path:
    sys.path.insert(0, str(INTERSECT_PARSER_DIR))

import ecl_common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def win_to_wsl_path(path: Union[str, Path]) -> str:
    """Convert Windows absolute path (e.g. .\\...) to WSL2 /mnt/d/... path."""
    p = Path(path).resolve()
    s = str(p)
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return "/mnt/{}{}".format(drive, rest)
    return s.replace("\\", "/")


def parse_opm_prt_diagnostics(prt_path: Union[str, Path], stdout_text: str = "") -> Dict[str, Any]:
    """Extract convergence metrics, timings, errors, and warnings from OPM Flow .PRT & stdout."""
    p = Path(prt_path)
    text = ""
    if p.is_file():
        # Read tail + head safely (PRT can be several MB)
        sz = p.stat().st_size
        with p.open("rb") as f:
            if sz <= 512 * 1024:
                text = f.read().decode("utf-8", errors="replace")
            else:
                head = f.read(128 * 1024).decode("utf-8", errors="replace")
                f.seek(max(0, sz - 256 * 1024))
                tail = f.read().decode("utf-8", errors="replace")
                text = head + "\n... [middle truncated] ...\n" + tail
    combined = text + "\n" + (stdout_text or "")

    def _find_num(pat: str, cast=float) -> Optional[Any]:
        matches = re.findall(pat, combined, re.IGNORECASE)
        if not matches:
            return None
        try:
            return cast(matches[-1])
        except Exception:
            return None

    sim_time_sec = _find_num(r"Simulation time:\s*([0-9.eE+-]+)\s*s", float)
    total_time_sec = _find_num(r"Total time\s*\(wall\):\s*([0-9.eE+-]+)\s*s", float)
    if total_time_sec is None:
        total_time_sec = _find_num(r"Total time:\s*([0-9.eE+-]+)\s*s", float)
    n_timesteps = _find_num(r"Number of timesteps:\s*(\d+)", int)
    n_newton = _find_num(r"(?:Overall|Number of) Newton [Ii]terations:\s*(\d+)", int)
    n_linear = _find_num(r"(?:Overall|Number of) [Ll]inear [Ii]terations:\s*(\d+)", int)
    n_failed_ts = _find_num(r"Number of failed timesteps:\s*(\d+)", int)

    errors: List[str] = []
    warnings: List[str] = []
    for ln in combined.splitlines():
        s = ln.strip()
        if s.startswith("Error:") or "ERROR:" in s or "Exception" in s or "Problems:" in s:
            if len(errors) < 25 and s not in errors:
                errors.append(s[:220])
        elif s.startswith("Warning:") and len(warnings) < 20 and s not in warnings:
            warnings.append(s[:220])

    # Extract OPM summary table counts if printed
    m_ec = re.search(r"Errors\s+(\d+)", combined)
    m_wc = re.search(r"Warnings\s+(\d+)", combined)
    error_count = int(m_ec.group(1)) if m_ec else len(errors)
    warning_count = int(m_wc.group(1)) if m_wc else len(warnings)

    return {
        "prt_path": str(p) if p.is_file() else None,
        "simulation_time_sec": sim_time_sec,
        "total_wall_sec": total_time_sec,
        "timesteps": n_timesteps,
        "failed_timesteps": n_failed_ts,
        "newton_iterations": n_newton,
        "linear_iterations": n_linear,
        "error_count": error_count,
        "warning_count": warning_count,
        "errors_sample": errors[:15],
        "warnings_sample": warnings[:10],
    }


def read_opm_summary_to_df(
    output_dir: Union[str, Path],
    case_stem: str,
    wanted_keywords: Optional[Sequence[str]] = None,
    wanted_wells: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Read OPM Flow .SMSPEC + .UNSMRY into a tidy DataFrame using frozen ecl_common."""
    out_d = Path(output_dir)
    sm_p = out_d / "{}.SMSPEC".format(case_stem)
    un_p = out_d / "{}.UNSMRY".format(case_stem)
    if not sm_p.is_file() or not un_p.is_file():
        raise FileNotFoundError("Missing OPM Flow summary outputs: {} / {}".format(sm_p, un_p))

    sm = ecl_common.parse_smspec(sm_p)
    kws = sm["keywords"]
    names = sm["names"]
    units = sm["units"]
    start_date = sm["start_date"]

    time_idx = sm["index_map"].get(("TIME", "", 0))
    if time_idx is None:
        for i, k in enumerate(kws):
            if k == "TIME":
                time_idx = i
                break
    if time_idx is None:
        raise ValueError("Missing TIME vector in OPM SMSPEC: {}".format(sm_p))

    kw_set = set(wanted_keywords) if wanted_keywords else None
    well_set = set(wanted_wells) if wanted_wells else None

    sel_meta: List[Tuple[int, str, str, str]] = []
    for idx, kw in enumerate(kws):
        if kw_set is not None and kw not in kw_set:
            continue
        nm = names[idx] if idx < len(names) else ""
        if kw and kw[0] in ("W", "G", "C") and nm in ("", ":+:+:+:+"):
            continue
        if well_set is not None and kw and kw[0] == "W" and nm not in well_set:
            continue
        sel_meta.append((idx, kw, nm or "FIELD", units[idx] if idx < len(units) else ""))

    slice_indices = np.array([int(time_idx)] + [m[0] for m in sel_meta], dtype=np.int64)
    step_rows: List[np.ndarray] = []
    for kw, dtype, count, raw in ecl_common.iter_eclipse_records(un_p, wanted={"PARAMS"}):
        vec = np.frombuffer(raw[: count * 4], dtype=">f4")
        step_rows.append(vec[slice_indices].astype(np.float64, copy=True))

    if not step_rows:
        return pd.DataFrame(columns=["date", "time_days", "keyword", "entity", "unit", "value"])

    mat = np.vstack(step_rows)
    times = mat[:, 0]
    dates = [ecl_common.ecl_date_from_days(start_date, float(t)) for t in times]

    records: List[Dict[str, Any]] = []
    for col_i, (_sidx, kw, ent, unit) in enumerate(sel_meta):
        vals = mat[:, 1 + col_i]
        for t_i in range(len(times)):
            records.append(
                {
                    "date": dates[t_i],
                    "time_days": float(times[t_i]),
                    "keyword": kw,
                    "entity": ent,
                    "unit": unit,
                    "value": float(vals[t_i]),
                }
            )
    return pd.DataFrame(records)


def run_opm_flow_wsl(
    data_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    n_procs: int = 4,
    threads_per_process: int = 2,
    extra_args: Optional[Sequence[str]] = None,
    timeout_sec: int = 900,
    wsl_distro: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute OPM Flow inside WSL2 on a Windows .DATA deck and return diagnostics."""
    t0 = time.time()
    dp = Path(data_path).resolve()
    if not dp.is_file():
        raise FileNotFoundError("DATA deck not found: {}".format(dp))
    out_d = Path(output_dir).resolve() if output_dir else (dp.parent / "opm_out")
    out_d.mkdir(parents=True, exist_ok=True)

    wsl_workdir = win_to_wsl_path(dp.parent)
    wsl_data_name = dp.name
    wsl_outdir = win_to_wsl_path(out_d)

    flow_opts = [
        "--output-dir={}".format(wsl_outdir),
        "--threads-per-process={}".format(max(1, int(threads_per_process))),
        "--enable-tuning=true",
        "--parsing-strictness=low",
    ]
    if extra_args:
        flow_opts.extend(extra_args)

    if int(n_procs) > 1:
        # --oversubscribe prevents OpenMPI complaints on virtualized WSL2 topology
        flow_cmd = "mpirun --oversubscribe -np {} flow {} {}".format(
            int(n_procs),
            " ".join(shlex.quote(a) for a in flow_opts),
            shlex.quote(wsl_data_name),
        )
    else:
        flow_cmd = "flow {} {}".format(
            " ".join(shlex.quote(a) for a in flow_opts),
            shlex.quote(wsl_data_name),
        )

    bash_cmd = "cd {} && {}".format(shlex.quote(wsl_workdir), flow_cmd)
    cmd = ["wsl"]
    if wsl_distro:
        cmd.extend(["-d", wsl_distro])
    cmd.extend(["-e", "bash", "-lc", bash_cmd])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_sec,
    )
    def _decode_wsl_stream(raw: bytes) -> str:
        # WSL host notices (e.g. NAT localhost proxy warning) are sometimes emitted as UTF-16LE
        # mixed before UTF-8 Linux stderr; strip NUL bytes cleanly so logs stay valid UTF-8 text.
        if b"\x00" in raw:
            parts: List[str] = []
            for chunk in raw.split(b"\r\n"):
                if b"\x00" in chunk:
                    try:
                        # Pad odd byte length for UTF-16LE if needed
                        c2 = chunk if len(chunk) % 2 == 0 else chunk + b"\x00"
                        s = c2.decode("utf-16-le", errors="ignore").replace("\x00", "")
                        if s.strip():
                            parts.append(s)
                            continue
                    except Exception:
                        pass
                parts.append(chunk.replace(b"\x00", b"").decode("utf-8", errors="replace"))
            return "\n".join(parts)
        return raw.decode("utf-8", errors="replace")

    stdout_txt = _decode_wsl_stream(proc.stdout)
    stderr_txt = _decode_wsl_stream(proc.stderr)

    log_p = out_d / "{}_wsl_run.log".format(dp.stem)
    log_p.write_text(
        "CMD: {}\nEXIT: {}\n\n=== STDOUT ===\n{}\n\n=== STDERR ===\n{}\n".format(
            bash_cmd, proc.returncode, stdout_txt, stderr_txt
        ),
        encoding="utf-8",
    )

    prt_p = out_d / "{}.PRT".format(dp.stem)
    diag = parse_opm_prt_diagnostics(prt_p, stdout_txt + "\n" + stderr_txt)
    smspec_ok = (out_d / "{}.SMSPEC".format(dp.stem)).is_file()
    unsmry_ok = (out_d / "{}.UNSMRY".format(dp.stem)).is_file()

    return {
        "status": "DONE" if (proc.returncode == 0 and smspec_ok and unsmry_ok) else "FAILED",
        "returncode": int(proc.returncode),
        "wall_elapsed_sec": round(time.time() - t0, 2),
        "data_path": str(dp),
        "case_stem": dp.stem,
        "output_dir": str(out_d),
        "wsl_command": bash_cmd,
        "log_path": str(log_p),
        "smspec_present": smspec_ok,
        "unsmry_present": unsmry_ok,
        "diagnostics": diag,
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run OPM Flow in WSL2 on a .DATA sector deck")
    parser.add_argument("--data", required=True, help="Path to .DATA file")
    parser.add_argument("--out-dir", default=None, help="Output directory")
    parser.add_argument("--np", type=int, default=4, help="MPI processes")
    parser.add_argument("--threads", type=int, default=2, help="Threads per MPI rank")
    parser.add_argument("--timeout", type=int, default=900, help="Timeout seconds")
    parser.add_argument("--extra-arg", action="append", default=None, help="Repeatable extra OPM Flow flag (e.g. --newton-max-iterations=25)")
    args = parser.parse_args()

    res = run_opm_flow_wsl(
        data_path=args.data,
        output_dir=args.out_dir,
        n_procs=args.np,
        threads_per_process=args.threads,
        extra_args=args.extra_arg,
        timeout_sec=args.timeout,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["status"] == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
