#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified SolverAdapter protocol, OptimizationSpec schema, and async BackgroundJobManager.

Implements the Makker-inspired multi-fidelity solver abstraction:
- OpmFlowAdapter: live WSL2 OPM Flow 3D black-oil solver (verified Phase 2)
- PymrstGpsnetAdapter: optional 1D fast screening bridge (reuses frozen intersect_parser bridge)
- JutulDarcyAdapter: clean pluggable interface stub for future Julia/JutulDarcy 3D adjoints

Strictly Python 3.7+ compatible (also importable in Py3.11 MCP server).
"""

import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import uuid

OPT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = OPT_DIR.parent
SECTOR_DIR = TOOLS_DIR / "sector_builder"
PARSER_DIR = TOOLS_DIR / "intersect_parser"

for _p in (str(SECTOR_DIR), str(PARSER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Optimization Specification Schema (plain dict/class, Py3.7+ compatible)
# ---------------------------------------------------------------------------

def default_sector_demo_joint_spec(
    sector_dir: Union[str, Path],
    n_init_samples: int = 8,
    n_refine_samples: int = 4,
    n_procs: int = 8,
    threads_per_process: int = 2,
) -> Dict[str, Any]:
    """Build a physically grounded SECTOR_DEMO joint (injection + reperf + water_shutoff) OptimizationSpec."""
    sdir = Path(sector_dir).resolve()
    manifest_p = sdir / "manifest.json"
    core_injs = [
        "INJ_01", "INJ_02", "INJ_03", "INJ_04", "INJ_05",
        "INJ_06", "INJ_07", "INJ_08", "INJ_09", "INJ_10",
    ]
    core_prds = [
        "PRD_01", "PRD_02", "PRD_03", "PRD_04", "PRD_05",
        "PRD_06", "PRD_07", "PRD_08", "PRD_09", "PRD_10",
        "PRD_11", "PRD_12", "PRD_13", "PRD_14", "PRD_15", "PRD_16",
    ]
    if manifest_p.is_file():
        mf = json.loads(manifest_p.read_text(encoding="utf-8"))
        core_injs = mf.get("core_injectors") or core_injs
        core_prds = mf.get("core_producers") or core_prds

    return {
        "spec_version": "1.0",
        "name": "Sector_Joint_Inj_Reperf_Shutoff_Opt",
        "sector_dir": str(sdir),
        "solver": "opm_flow",
        "solver_config": {
            "n_procs": int(n_procs),
            "threads_per_process": int(threads_per_process),
            "timeout_sec": 300,
        },
        "eval_windows_days": [30, 90, 365],
        "primary_window_days": 365,
        "core_injectors": core_injs,
        "core_producers": core_prds,
        "continuous_injection_groups": {
            # Group SECTOR_DEMO core injectors into 3 physical control zones + total budget constraint
            "inj_north_mult": {
                "wells": ["INJ_05", "INJ_09", "INJ_10", "INJ_06"],
                "min": 0.65,
                "max": 1.35,
            },
            "inj_central_mult": {
                "wells": ["INJ_01", "INJ_04", "INJ_07", "INJ_08"],
                "min": 0.65,
                "max": 1.35,
            },
            "inj_south_mult": {
                "wells": ["INJ_02", "INJ_03"],
                "min": 0.65,
                "max": 1.35,
            },
        },
        "discrete_measures": [
            {
                "id": "reperf_PRD_02",
                "type": "reperf",
                "well": "PRD_02",
                "label": "PRD_02 上部未动用油层补孔 (k=46)",
                "params": {
                    "well": "PRD_02",
                    "cells": [
                        {
                            "i_loc": 43, "j_loc": 23, "k_loc": 46,
                            "permx_md": 409.9, "permy_md": 409.9,
                            "dx_ft": 320.0, "dy_ft": 320.0, "dz_ft": 10.0, "skin": 0.0,
                        }
                    ],
                },
            },
            {
                "id": "reperf_PRD_09",
                "type": "reperf",
                "well": "PRD_09",
                "label": "PRD_09 上下邻层干油补孔 (k=39,41)",
                "params": {
                    "well": "PRD_09",
                    "cells": [
                        {
                            "i_loc": 26, "j_loc": 22, "k_loc": 39,
                            "permx_md": 333.9, "permy_md": 333.9,
                            "dx_ft": 320.0, "dy_ft": 320.0, "dz_ft": 10.0, "skin": 0.0,
                        },
                        {
                            "i_loc": 26, "j_loc": 22, "k_loc": 41,
                            "permx_md": 92.7, "permy_md": 92.7,
                            "dx_ft": 320.0, "dy_ft": 320.0, "dz_ft": 10.0, "skin": 0.0,
                        },
                    ],
                },
            },
            {
                "id": "reperf_PRD_04",
                "type": "reperf",
                "well": "PRD_04",
                "label": "PRD_04 深部未动用油层补孔 (k=30,31)",
                "params": {
                    "well": "PRD_04",
                    "cells": [
                        {
                            "i_loc": 25, "j_loc": 9, "k_loc": 30,
                            "permx_md": 272.7, "permy_md": 272.7,
                            "dx_ft": 320.0, "dy_ft": 320.0, "dz_ft": 10.0, "skin": 0.0,
                        },
                        {
                            "i_loc": 25, "j_loc": 9, "k_loc": 31,
                            "permx_md": 104.8, "permy_md": 104.8,
                            "dx_ft": 320.0, "dy_ft": 320.0, "dz_ft": 10.0, "skin": 0.0,
                        },
                    ],
                },
            },
            {
                "id": "shutoff_PRD_06_wet",
                "type": "water_shutoff",
                "well": "PRD_06",
                "label": "PRD_06 高含水趾端封堵 (SWAT 0.65-0.73, 保干油段)",
                "params": {
                    "well": "PRD_06",
                    "cells": [
                        {"i_loc": 13, "j_loc": 9, "k_loc": 21},
                        {"i_loc": 13, "j_loc": 9, "k_loc": 22},
                        {"i_loc": 14, "j_loc": 9, "k_loc": 22},
                        {"i_loc": 14, "j_loc": 9, "k_loc": 23},
                        {"i_loc": 14, "j_loc": 9, "k_loc": 24},
                    ],
                },
            },
            {
                "id": "shutoff_PRD_10_bot",
                "type": "water_shutoff",
                "well": "PRD_10",
                "label": "PRD_10 底部高水层封堵 (k=20)",
                "params": {
                    "well": "PRD_10",
                    "cells": [
                        {"i_loc": 31, "j_loc": 7, "k_loc": 20},
                        {"i_loc": 32, "j_loc": 7, "k_loc": 20},
                        {"i_loc": 33, "j_loc": 8, "k_loc": 20},
                    ],
                },
            },
        ],
        "constraints": {
            "max_total_inj_mult": 1.10,   # Total SECTOR_DEMO injection <= 110% of baseline budget
            "min_total_inj_mult": 0.80,   # Total SECTOR_DEMO injection >= 80% of baseline
            "max_sector_wct_pct": 25.0,   # Hard water-cut cap across core 16 producers
            "max_discrete_measures": 3,   # Practical rig/workover slot limit
        },
        "objectives": [
            {"name": "delta_oil_bopd", "direction": "maximize", "weight": 1.0},
            {"name": "delta_water_bwpd", "direction": "minimize", "weight": 0.35},
        ],
        "budget": {
            "n_init_samples": int(n_init_samples),
            "n_refine_samples": int(n_refine_samples),
            "seed": 42,
        },
        "human_gate": {
            "required_before_intersect_export": True,
            "status": "PENDING_ENGINEER_REVIEW",
        },
    }


def validate_optimization_spec(spec: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate an OptimizationSpec dict before submitting any solver jobs."""
    errors: List[str] = []
    if not spec.get("sector_dir"):
        errors.append("Missing sector_dir")
    elif not (Path(spec["sector_dir"]) / "manifest.json").is_file():
        errors.append("manifest.json not found in sector_dir: {}".format(spec["sector_dir"]))
    budget = spec.get("budget") or {}
    if int(budget.get("n_init_samples", 0)) < 1:
        errors.append("budget.n_init_samples must be >= 1")
    if int(budget.get("n_refine_samples", 0)) < 0:
        errors.append("budget.n_refine_samples must be >= 0")
    for gname, gcfg in (spec.get("continuous_injection_groups") or {}).items():
        lo, hi = float(gcfg.get("min", 0.0)), float(gcfg.get("max", 0.0))
        if lo < 0.0 or hi > 3.0 or lo >= hi:
            errors.append("Invalid bounds for group {}: [{}, {}]".format(gname, lo, hi))
    cstr = spec.get("constraints") or {}
    if float(cstr.get("max_sector_wct_pct", 95.0)) <= 0.0:
        errors.append("constraints.max_sector_wct_pct must be > 0")
    return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# Unified SolverAdapter Hierarchy
# ---------------------------------------------------------------------------

class BaseSolverAdapter:
    """Common SolverAdapter interface (Makker L2)."""

    name = "base"
    supports_adjoint = False

    def run_sync(self, case_path: Union[str, Path], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        raise NotImplementedError

    def parse_diagnostics(self, run_result: Dict[str, Any]) -> Dict[str, Any]:
        return run_result.get("diagnostics") or {}

    def compute_adjoint_grad(self, run_result: Dict[str, Any], objective: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return None


class OpmFlowAdapter(BaseSolverAdapter):
    """Production Phase 2/3 3D Black-Oil solver running OPM Flow inside WSL2."""

    name = "opm_flow"
    supports_adjoint = False

    def __init__(self, worker_python: Optional[str] = None):
        self.worker_python = worker_python or r"python"

    def run_sync(self, case_path: Union[str, Path], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cfg = config or {}
        n_procs = int(cfg.get("n_procs", 8))
        threads = int(cfg.get("threads_per_process", 2))
        timeout_sec = int(cfg.get("timeout_sec", 300))
        output_dir = cfg.get("output_dir")
        extra_args = cfg.get("extra_args")

        # Try direct import first (fast in Py3.7); fallback to Py3.7 subprocess when called from Py3.11 MCP
        try:
            import opm_adapter as oa
            return oa.run_opm_flow_wsl(
                data_path=case_path,
                output_dir=output_dir,
                n_procs=n_procs,
                threads_per_process=threads,
                extra_args=extra_args,
                timeout_sec=timeout_sec,
            )
        except Exception:
            script_p = (SECTOR_DIR / "opm_adapter.py").resolve()
            cmd = [
                self.worker_python, "-B", str(script_p),
                "--data", str(Path(case_path).resolve()),
                "--np", str(n_procs),
                "--threads", str(threads),
                "--timeout", str(timeout_sec),
            ]
            if output_dir:
                cmd.extend(["--out-dir", str(Path(output_dir).resolve())])
            if extra_args:
                for ea in extra_args:
                    cmd.extend(["--extra-arg", str(ea)])
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_sec + 30)
            out_txt = proc.stdout.decode("utf-8", errors="replace").strip()
            if not out_txt:
                raise RuntimeError("OpmFlowAdapter failed: {}".format(proc.stderr.decode("utf-8", errors="replace")[-400:]))
            return json.loads(out_txt)


class PymrstGpsnetAdapter(BaseSolverAdapter):
    """Tier-1 fast 1D connectivity proxy adapter (wraps frozen run_pymrst_gpsnet_bridge.py)."""

    name = "pymrst_gpsnet"
    supports_adjoint = True

    def run_sync(self, case_path: Union[str, Path], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        bridge = PARSER_DIR / "run_pymrst_gpsnet_bridge.py"
        if not bridge.is_file():
            return {"status": "UNAVAILABLE", "reason": "Bridge script missing: {}".format(bridge)}
        return {
            "status": "READY",
            "adapter": self.name,
            "bridge_script": str(bridge),
            "note": "Tier-1 1D proxy (1.75s forward); use OpmFlowAdapter for 3D discrete measures and cross-scenario validation.",
        }


class JutulDarcyAdapter(BaseSolverAdapter):
    """Pluggable Tier-2B differentiable 3D adjoint solver interface (Julia/JutulDarcy.jl).

    Runs real 3D black-oil forward simulation and exact adjoint sensitivities via
    `jutul_runner.jl` inside WSL2 (`~/.juliaup/bin/julia --project=~/.julia_sim_env`).
    """

    name = "jutul_darcy"
    supports_adjoint = True

    def is_available(self) -> Tuple[bool, str]:
        probe_sh = (
            'export PATH="$HOME/.local/bin:$HOME/.juliaup/bin:$PATH"\n'
            'J=$(command -v julia 2>/dev/null || true)\n'
            'if [ -n "$J" ] && [ -f "$HOME/.julia_sim_env/Project.toml" ]; then\n'
            '  echo "READY|$J|$($J --version)"\n'
            'elif [ -n "$J" ]; then\n'
            '  echo "JULIA_ONLY|$J|$($J --version)"\n'
            'fi\n'
        ).encode("utf-8")
        try:
            proc = subprocess.run(
                ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-s"],
                input=probe_sh,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
            )
            out = proc.stdout.decode("utf-8", errors="ignore").strip()
            for ln in out.splitlines():
                if ln.startswith("READY|"):
                    parts = ln.split("|")
                    return True, "{} ({})".format(parts[2] if len(parts) > 2 else "julia", parts[1])
                if ln.startswith("JULIA_ONLY|"):
                    return False, "Julia installed ({}) but ~/.julia_sim_env JutulDarcy project missing".format(ln)
        except Exception:
            pass
        return False, "Julia/JutulDarcy.jl not installed (OPM Flow WSL2 active by default)"

    @staticmethod
    def _prepare_jutul_compat_deck(data_path: Path, work_dir: Path) -> Path:
        """Convert binary GDFILE (.EGRID) to ASCII GRDECL (COORD/ZCORN/ACTNUM) for GeoEnergyIO.jl."""
        import os as _os
        import re as _re
        raw_txt = data_path.read_text(encoding="utf-8", errors="ignore")
        if "GDFILE" not in raw_txt.upper():
            return data_path

        work_dir.mkdir(parents=True, exist_ok=True)
        grdecl_p = work_dir / "GRID_ASCII.GRDECL"
        # Place JUTUL_CASE.DATA next to original .DATA so nested 'include/...' inside WELLS_BASE.INC resolve identically
        compat_data_p = data_path.parent / "JUTUL_CASE.DATA"
        rel_grdecl = _os.path.relpath(str(grdecl_p.resolve()), str(data_path.parent.resolve())).replace("\\", "/")

        # Locate referenced .EGRID path relative to data_path.parent
        m_gd = _re.search(r"GDFILE\s+['\"]([^'\"]+)['\"]", raw_txt, flags=_re.IGNORECASE)
        egrid_p = (data_path.parent / m_gd.group(1)).resolve() if m_gd else (data_path.parent / "include" / "GRID_SECTOR.EGRID").resolve()
        if not egrid_p.is_file():
            raise FileNotFoundError("GDFILE target .EGRID not found: {}".format(egrid_p))

        if (not grdecl_p.is_file()) or (grdecl_p.stat().st_mtime < egrid_p.stat().st_mtime):
            import ecl_common
            import numpy as np
            recs = {}
            for kw, dtype, count, raw in ecl_common.iter_eclipse_records(egrid_p, wanted={"COORD", "ZCORN", "ACTNUM"}):
                recs[kw] = np.asarray(ecl_common.decode_eclipse_array(dtype, count, raw))
            with grdecl_p.open("w", encoding="utf-8", newline="\n") as f:
                f.write("-- Auto-converted from {} for JutulDarcy/GeoEnergyIO\n".format(egrid_p.name))
                for kw in ("COORD", "ZCORN"):
                    arr = recs[kw].astype(np.float64)
                    f.write("{}\n".format(kw))
                    for i in range(0, len(arr), 6):
                        f.write("  " + " ".join("{:.3f}".format(v) for v in arr[i : i + 6]) + "\n")
                    f.write("/\n\n")
                act = recs["ACTNUM"].astype(np.int64)
                f.write("ACTNUM\n")
                toks: List[str] = []
                n = len(act)
                idx = 0
                while idx < n:
                    v = int(act[idx])
                    j = idx + 1
                    while j < n and int(act[j]) == v:
                        j += 1
                    rl = j - idx
                    toks.append("{}*{}".format(rl, v) if rl >= 3 else " ".join([str(v)] * rl))
                    idx = j
                for i in range(0, len(toks), 10):
                    f.write("  " + " ".join(toks[i : i + 10]) + "\n")
                f.write("/\n")

        # Rewrite GDFILE -> INCLUDE '<rel_grdecl>' / and disable PROPS_ENDSCALE (KRO/KRW unsupported in GeoEnergyIO)
        lines = raw_txt.splitlines()
        out_lines: List[str] = []
        skip_gd_arg = False
        skip_endscale_arg = False
        for ln in lines:
            st = ln.strip().upper()
            if st == "GDFILE":
                out_lines.append("INCLUDE")
                out_lines.append("  '{}' /".format(rel_grdecl))
                skip_gd_arg = True
                continue
            if skip_gd_arg:
                if ".EGRID" in st or "/" in st:
                    skip_gd_arg = False
                continue
            if st == "ENDSCALE":
                skip_endscale_arg = True
                continue
            if skip_endscale_arg:
                if "/" in st:
                    skip_endscale_arg = False
                continue
            if "PROPS_ENDSCALE.INC" in st:
                if out_lines and out_lines[-1].strip().upper() == "INCLUDE":
                    out_lines.pop()
                continue
            out_lines.append(ln)
        compat_data_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
        return compat_data_p

    def run_sync(self, case_path: Union[str, Path], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ok, info = self.is_available()
        if not ok:
            return {
                "status": "NOT_INSTALLED",
                "adapter": self.name,
                "supports_adjoint": True,
                "detail": info,
                "install_hint": "Install Julia in WSL2 + Pkg.add(\"JutulDarcy\") to enable 3D adjoint gradients on the exact same .DATA deck.",
            }
        cfg = config or {}
        mode = str(cfg.get("mode", "adjoint")).strip().lower()
        water_weight = float(cfg.get("water_weight", 0.25))
        max_steps = int(cfg.get("max_steps", 0))
        timeout_sec = int(cfg.get("timeout_sec", 600))
        out_json = cfg.get("out_json")

        import opm_adapter as oa
        dp = Path(case_path).resolve()
        if not dp.is_file():
            return {
                "status": "READY",
                "adapter": self.name,
                "supports_adjoint": True,
                "julia_info": info,
                "note": "JutulDarcy.jl ready; target .DATA file does not exist: {}".format(case_path),
            }
        runner_jl = (OPT_DIR / "jutul_runner.jl").resolve()
        if not runner_jl.is_file():
            raise FileNotFoundError("Missing jutul_runner.jl at {}".format(runner_jl))
        if out_json is None:
            out_json = dp.parent / "jutul_out" / "jutul_result.json"
        out_p = Path(out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        # Prepare GeoEnergyIO-compatible deck (ASCII GRDECL instead of binary GDFILE)
        compat_dp = self._prepare_jutul_compat_deck(dp, out_p.parent)

        wsl_runner = oa.win_to_wsl_path(runner_jl)
        wsl_data = oa.win_to_wsl_path(compat_dp)
        wsl_out = oa.win_to_wsl_path(out_p)
        run_sh = (
            'set -e\n'
            'export PATH="$HOME/.local/bin:$HOME/.juliaup/bin:$PATH"\n'
            'julia --project="$HOME/.julia_sim_env" "{runner}" '
            '--data "{data}" --out-json "{out}" --mode "{mode}" '
            '--water-weight "{ww}" --max-steps "{ms}"\n'
        ).format(runner=wsl_runner, data=wsl_data, out=wsl_out, mode=mode, ww=water_weight, ms=max_steps).encode("utf-8")

        proc = subprocess.run(
            ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-s"],
            input=run_sh,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_sec,
        )
        if out_p.is_file():
            res = json.loads(out_p.read_text(encoding="utf-8"))
            res["adapter"] = self.name
            res["julia_info"] = info
            res["out_json"] = str(out_p)
            return res
        err_tail = proc.stderr.decode("utf-8", errors="ignore")[-800:]
        out_tail = proc.stdout.decode("utf-8", errors="ignore")[-800:]
        return {
            "status": "FAILED",
            "adapter": self.name,
            "returncode": proc.returncode,
            "error": err_tail or out_tail or "No output JSON produced by jutul_runner.jl",
        }

    def compute_adjoint_grad(self, run_result: Dict[str, Any], objective: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if isinstance(run_result, dict) and run_result.get("adjoint"):
            return run_result["adjoint"]
        ok, info = self.is_available()
        if not ok:
            return {"status": "NOT_INSTALLED", "detail": info}
        if isinstance(run_result, dict) and run_result.get("data_path"):
            ww = float((objective or {}).get("water_weight", 0.25))
            r = self.run_sync(run_result["data_path"], config={"mode": "adjoint", "water_weight": ww})
            return r.get("adjoint") or r
        return {"status": "READY", "objective": objective}


def get_solver_adapter(name: str = "opm_flow") -> BaseSolverAdapter:
    nm = str(name).strip().lower()
    if nm == "opm_flow":
        return OpmFlowAdapter()
    if nm == "pymrst_gpsnet":
        return PymrstGpsnetAdapter()
    if nm == "jutul_darcy":
        return JutulDarcyAdapter()
    raise ValueError("Unknown solver adapter {!r}; choose from opm_flow, pymrst_gpsnet, jutul_darcy".format(name))


# ---------------------------------------------------------------------------
# Asynchronous Background Job Manager (persisted JSON state + thread worker)
# ---------------------------------------------------------------------------

def _is_pid_alive(pid: int) -> bool:
    """Check whether an OS process PID is currently alive (Windows & POSIX safe)."""
    if not pid or pid <= 0:
        return False
    try:
        if sys.platform == "win32":
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return False
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        else:
            import os
            os.kill(int(pid), 0)
            return True
    except Exception:
        return False


class BackgroundJobManager:
    """Crash-safe async job queue supporting both in-process callables and detached OS subprocesses."""

    def __init__(self, jobs_dir: Union[str, Path]):
        self.jobs_dir = Path(jobs_dir).resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._procs: Dict[str, Any] = {}
        self._load_existing()

    def _job_file(self, job_id: str) -> Path:
        return self.jobs_dir / "{}.json".format(job_id)

    def _load_existing(self) -> None:
        for jp in sorted(self.jobs_dir.glob("*.json")):
            try:
                rec = json.loads(jp.read_text(encoding="utf-8"))
                jid = rec.get("job_id")
                if jid:
                    self._jobs[jid] = rec
            except Exception:
                continue

    def _persist(self, job_id: str) -> None:
        rec = self._jobs[job_id]
        self._job_file(job_id).write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    def submit_command(
        self,
        job_type: str,
        cmd: Sequence[str],
        cwd: Optional[Union[str, Path]] = None,
        result_file: Optional[Union[str, Path]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Launch a detached OS subprocess job that survives MCP server disconnects/restarts."""
        job_id = "job_{}_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6])
        now_iso = dt.datetime.now().isoformat(timespec="seconds")
        log_p = self.jobs_dir / "{}.log".format(job_id)

        creation_flags = 0
        if sys.platform == "win32":
            creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)

        log_f = log_p.open("wb")
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        log_f.close()

        rec = {
            "job_id": job_id,
            "job_type": job_type,
            "execution_mode": "detached_process",
            "pid": int(proc.pid),
            "cmd": list(cmd),
            "log_path": str(log_p),
            "result_file": str(Path(result_file).resolve()) if result_file else None,
            "status": "RUNNING",
            "created_at": now_iso,
            "started_at": now_iso,
            "finished_at": None,
            "elapsed_sec": None,
            "progress": {"completed": 0, "total": 0, "message": "Detached PID {} running".format(proc.pid)},
            "metadata": metadata or {},
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = rec
            self._procs[job_id] = proc
            self._persist(job_id)
        return job_id

    def cancel(self, job_id: str) -> Dict[str, Any]:
        """Cancel a running detached OS process job."""
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError("Job not found: {}".format(job_id))
            proc = self._procs.get(job_id)
            pid = rec.get("pid")
            killed = False
            if proc is not None and proc.poll() is None:
                proc.terminate()
                killed = True
            elif pid and _is_pid_alive(int(pid)):
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    killed = True
            if killed:
                rec["status"] = "CANCELLED"
                rec["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                self._persist(job_id)
            return dict(rec)

    def submit(
        self,
        job_type: str,
        target_fn: Callable[..., Dict[str, Any]],
        kwargs: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Submit a background job and return its job_id immediately."""
        job_id = "job_{}_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6])
        now_iso = dt.datetime.now().isoformat(timespec="seconds")
        rec = {
            "job_id": job_id,
            "job_type": job_type,
            "status": "QUEUED",
            "created_at": now_iso,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": None,
            "progress": {"completed": 0, "total": 0, "message": "Queued"},
            "metadata": metadata or {},
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = rec
            self._persist(job_id)

        def _progress_cb(completed: int, total: int, message: str = "") -> None:
            with self._lock:
                self._jobs[job_id]["progress"] = {
                    "completed": int(completed),
                    "total": int(total),
                    "message": str(message),
                }
                self._persist(job_id)

        def _runner() -> None:
            t0 = time.time()
            with self._lock:
                self._jobs[job_id]["status"] = "RUNNING"
                self._jobs[job_id]["started_at"] = dt.datetime.now().isoformat(timespec="seconds")
                self._persist(job_id)
            try:
                call_kw = dict(kwargs or {})
                call_kw["progress_cb"] = _progress_cb
                res = target_fn(**call_kw)
                with self._lock:
                    self._jobs[job_id]["status"] = "DONE"
                    self._jobs[job_id]["result"] = res
                    self._jobs[job_id]["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                    self._jobs[job_id]["elapsed_sec"] = round(time.time() - t0, 2)
                    self._persist(job_id)
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "FAILED"
                    self._jobs[job_id]["error"] = "{}: {}".format(type(exc).__name__, exc)
                    self._jobs[job_id]["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                    self._jobs[job_id]["elapsed_sec"] = round(time.time() - t0, 2)
                    self._persist(job_id)

        th = threading.Thread(target=_runner, name="simopt-{}".format(job_id), daemon=True)
        with self._lock:
            self._threads[job_id] = th
        th.start()
        return job_id

    def poll_status(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                jp = self._job_file(job_id)
                if jp.is_file():
                    self._jobs[job_id] = json.loads(jp.read_text(encoding="utf-8"))
                else:
                    raise KeyError("Job not found: {}".format(job_id))
            rec = self._jobs[job_id]
            # Live refresh for detached OS subprocesses (even across server restarts!)
            if rec.get("execution_mode") == "detached_process" and rec.get("status") == "RUNNING":
                proc = self._procs.get(job_id)
                alive = (proc.poll() is None) if proc is not None else _is_pid_alive(int(rec.get("pid") or 0))
                log_p = Path(rec["log_path"]) if rec.get("log_path") else None
                if log_p is not None and log_p.is_file():
                    tail_lines = log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
                    for ln in reversed(tail_lines):
                        m_pr = __import__("re").match(r"^\[(\d+)/(\d+)\]\s*(.*)$", ln.strip())
                        if m_pr:
                            rec["progress"] = {"completed": int(m_pr.group(1)), "total": int(m_pr.group(2)), "message": m_pr.group(3)}
                            break
                if not alive:
                    rc = proc.returncode if proc is not None else None
                    res_f = Path(rec["result_file"]) if rec.get("result_file") else None
                    if res_f is not None and res_f.is_file():
                        rec["status"] = "DONE"
                        rec["result"] = json.loads(res_f.read_text(encoding="utf-8"))
                    elif rc == 0:
                        rec["status"] = "DONE"
                    else:
                        rec["status"] = "FAILED"
                        rec["error"] = "Detached process exited (rc={}) without result file".format(rc)
                    rec["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                    self._persist(job_id)
            return dict(rec)

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda r: r.get("created_at", ""), reverse=True)
            return [
                {
                    "job_id": r["job_id"],
                    "job_type": r["job_type"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "elapsed_sec": r.get("elapsed_sec"),
                    "progress": r.get("progress"),
                }
                for r in items[:limit]
            ]

    def wait_for(self, job_id: str, timeout_sec: float = 600.0) -> Dict[str, Any]:
        th = self._threads.get(job_id)
        if th is not None:
            th.join(timeout=timeout_sec)
        return self.poll_status(job_id)
