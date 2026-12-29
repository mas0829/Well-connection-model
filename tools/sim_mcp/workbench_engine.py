#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3D Reservoir Simulation & Optimization LAN Workbench Engine.

Pure Python 3.11+ engine cleanly decoupled from FastAPI HTTP routing (`workbench_server.py`).
Provides:
1. Global FIFO single-queue job coordinator (`RLock` + `deque` + 1 background dispatcher)
   ensuring at most one 8-core OPM Flow workload runs at a time, including startup
   orphan adoption for detached `joint_3d_optimization` processes.
2. Step 1: Sector overview & OPM vs INTERSECT reconciliation (`bhp_1y`, `opt1_6y`, `base_6y`)
   with `t=0` excluded alignment (`13` / `81` steps) and `WPIMULT` calibration comparison.
3. Step 2: Single-well 3D measure preview (`unified_diff`, zero writes to `sector_dir`),
   isolated trial sandbox execution (`WELLS_TRIAL.INC` + `SECTOR_TRIAL.DATA`), 366-day daily
   interpolated curves (`single_well` & `sector_total`), canonical cache hit, and
   `finally:` `.UNRST`/`.EGRID` compaction + rolling cleanup (`<= max_trials` & `<= 450 MB`).
4. Step 3: Latest optimization results, NL + form-override spec translation, passcode-guarded
   optimization submission into unique `opt_runs/wb_<job_id>/`, Human Gate preview/approve/reject,
   and path-guarded `.zip` review bundle builder.
5. Feedback ledger (`feedback_log.jsonl`) with context snapshot & formula-neutralized UTF-8-BOM CSV.
6. Complete `offline_sample` fallback whenever `sector_dir/manifest.json` or results are absent.

IMPORTANT: Never import `reconcile_sector.py` at module top level (it imports matplotlib).
"""

from collections import deque
import csv
import datetime as dt
import difflib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union
import uuid
import zipfile

SIM_MCP_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SIM_MCP_DIR.parent
OPT_DIR = TOOLS_DIR / "sim_optimizer"
SECTOR_DIR = TOOLS_DIR / "sector_builder"
PARSER_DIR = TOOLS_DIR / "intersect_parser"

for _p in (str(SIM_MCP_DIR), str(OPT_DIR), str(SECTOR_DIR), str(PARSER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import measure_templates as mt  # noqa: E402
import opm_adapter as oa  # noqa: E402
from intersect_exporter import approve_and_export_intersect_bundle, local_to_global_ijk_span  # noqa: E402
from nl_agent import _deterministic_parse_nl_to_spec, translate_nl_to_optimization_spec  # noqa: E402
from spec_and_solver import (  # noqa: E402
    BackgroundJobManager,
    _is_pid_alive,
    default_sector_demo_joint_spec,
    validate_optimization_spec,
)
from trace_logger import TraceLogger  # noqa: E402

DEFAULT_SECTOR_DIR = SECTOR_DIR / "runs" / "sector_demo_opt1_c222_bhp_1y"
DEFAULT_RUNTIME_DIR = SIM_MCP_DIR / "runtime"
DEFAULT_WORKER_PY = r"python"
DEFAULT_OPT_PASSCODE = "opt2026"
DEFAULT_MAX_TRIALS = 8
DEFAULT_MAX_SANDBOX_BYTES = 450 * 1024 * 1024

MEASURE_ETA_SEC = 22.0
OPT_ETA_SEC = 260.0

FEEDBACK_TYPE_MAP = {
    "数据准度": "数据准度",
    "accuracy": "数据准度",
    "data_accuracy": "数据准度",
    "交互建议": "交互建议",
    "ux": "交互建议",
    "ui": "交互建议",
    "新需求": "新需求",
    "feature": "新需求",
    "feature_request": "新需求",
    "bug": "Bug",
    "Bug": "Bug",
    "缺陷": "Bug",
}

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _normalize_measure_type(measure_type: str) -> str:
    raw = str(measure_type or "").strip().lower()
    if raw in ("perforation", "reperf"):
        return "reperf"
    if raw in ("acidizing", "acid", "stimulation"):
        return "acidizing"
    return raw


def _public_measure_type(measure_type: str) -> str:
    raw = str(measure_type or "").strip().lower()
    if raw in ("reperf", "perforation"):
        return "perforation"
    return raw


def _canonical_target_month(target_month: Optional[str]) -> Optional[str]:
    if target_month is None:
        return None
    s = str(target_month).strip()
    return s if s else None


def _neutralize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection by prefixing leading =,+,-,@,\\t,\\r with '."""
    if value is None:
        return ""
    s = str(value)
    if s and s[0] in _FORMULA_PREFIXES:
        return "'" + s
    return s


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(str(path)):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


def _compact_opm_heavy_files(opm_out_dir: Path) -> int:
    """Delete heavy .UNRST and .EGRID files after summary extraction; returns bytes reclaimed."""
    if not opm_out_dir.is_dir():
        return 0
    freed = 0
    for pattern in ("*.UNRST", "*.EGRID"):
        for fp in opm_out_dir.glob(pattern):
            try:
                sz = fp.stat().st_size
                fp.unlink()
                freed += sz
            except OSError:
                pass
    return freed


def _safe_within_roots(target: Path, roots: Sequence[Path]) -> bool:
    try:
        resolved = target.resolve()
    except Exception:
        return False
    for root in roots:
        try:
            r_res = root.resolve()
            if resolved == r_res or r_res in resolved.parents:
                return True
        except Exception:
            continue
    return False


def _parse_wells_base_meta(wells_inc: Path) -> Dict[str, Dict[str, Any]]:
    """Parse WELSPECS from WELLS_BASE.INC for group, (i_loc, j_loc), and phase."""
    meta: Dict[str, Dict[str, Any]] = {}
    if not wells_inc.is_file():
        return meta
    in_welspecs = False
    for ln in wells_inc.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("--"):
            continue
        if s.upper().startswith("WELSPECS"):
            in_welspecs = True
            continue
        if in_welspecs:
            if s == "/":
                break
            m = re.match(
                r"^\s*'([^']+)'\s+'([^']+)'\s+(\d+)\s+(\d+)\s+\S+\s+'([^']+)'",
                ln,
            )
            if m:
                wname, grp, iloc, jloc, phase = m.groups()
                meta[wname] = {
                    "well": wname,
                    "group": grp,
                    "i_loc": int(iloc),
                    "j_loc": int(jloc),
                    "phase": phase.upper(),
                }
    return meta


def _parse_iso_ts(ts_str: Optional[str]) -> float:
    if not ts_str:
        return time.time()
    try:
        return dt.datetime.fromisoformat(str(ts_str)).timestamp()
    except Exception:
        return time.time()


class WorkbenchEngine:
    """Core state, FIFO queue, sandbox manager, and Step 1/2/3/Feedback operations."""

    def __init__(
        self,
        sector_dir: Optional[Union[str, Path]] = None,
        runtime_dir: Optional[Union[str, Path]] = None,
        worker_py: Optional[str] = None,
        opt_passcode: Optional[str] = None,
        max_trials: Optional[int] = None,
        max_sandbox_bytes: int = DEFAULT_MAX_SANDBOX_BYTES,
        opm_runner: Optional[Callable[..., Dict[str, Any]]] = None,
        trace_logger: Optional[TraceLogger] = None,
        start_dispatcher: bool = True,
    ) -> None:
        env_sector = os.environ.get("SIM_SECTOR_DIR")
        self.sector_dir = Path(sector_dir or env_sector or DEFAULT_SECTOR_DIR).resolve()
        self.runtime_dir = Path(runtime_dir or DEFAULT_RUNTIME_DIR).resolve()
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

        self.sandbox_dir = self.runtime_dir / "workbench_sandbox"
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir = self.runtime_dir / "opt_jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.specs_dir = self.runtime_dir / "opt_specs"
        self.specs_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_path = self.runtime_dir / "feedback_log.jsonl"

        self.worker_py = str(worker_py or os.environ.get("SIM_WORKER_PY") or DEFAULT_WORKER_PY)
        env_pass = os.environ.get("SIM_WORKBENCH_OPT_PASSCODE")
        self.opt_passcode = str(opt_passcode if opt_passcode is not None else (env_pass if env_pass is not None else DEFAULT_OPT_PASSCODE))
        env_trials = os.environ.get("SIM_WORKBENCH_MAX_TRIALS")
        self.max_trials = max(1, int(max_trials if max_trials is not None else (env_trials or DEFAULT_MAX_TRIALS)))
        self.max_sandbox_bytes = int(max_sandbox_bytes)
        self.opm_runner = opm_runner
        self.trace = trace_logger or TraceLogger(traces_dir=self.runtime_dir.parent / "traces", run_id="workbench_live")

        self._lock = threading.RLock()
        self._feedback_lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: Deque[str] = deque()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._hidden_detached_ids: set = set()
        self._active_job_id: Optional[str] = None
        self._active_trial_proc: Optional[subprocess.Popen] = None
        self._cancel_requested: set = set()
        self._stop_event = threading.Event()
        self._adopted_orphan_id: Optional[str] = None

        self._job_mgr = BackgroundJobManager(self.jobs_dir)
        self._load_and_adopt_jobs()

        self._dispatcher: Optional[threading.Thread] = None
        if start_dispatcher:
            self._dispatcher = threading.Thread(
                target=self._dispatcher_loop,
                name="workbench-fifo-dispatcher",
                daemon=True,
            )
            self._dispatcher.start()

    # ------------------------------------------------------------------
    # Lifecycle, Persistence & Startup Orphan Adoption
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_within_roots(target: Path, roots: Sequence[Path]) -> bool:
        return _safe_within_roots(target, roots)

    def close(self, timeout_sec: float = 2.0) -> None:
        self._stop_event.set()
        with self._cv:
            self._cv.notify_all()
        if self._dispatcher is not None and self._dispatcher.is_alive():
            self._dispatcher.join(timeout=timeout_sec)

    def _job_file(self, job_id: str) -> Path:
        return self.jobs_dir / "{}.json".format(job_id)

    def _persist_job(self, job_id: str) -> None:
        rec = self._jobs[job_id]
        self._job_file(job_id).write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    def _load_and_adopt_jobs(self) -> None:
        loaded: Dict[str, Dict[str, Any]] = {}
        for jp in sorted(self.jobs_dir.glob("*.json")):
            try:
                rec = json.loads(jp.read_text(encoding="utf-8"))
                jid = rec.get("job_id")
                if jid:
                    loaded[jid] = rec
            except Exception:
                continue

        # Identify detached child records belonging to a workbench parent job
        parent_map: Dict[str, str] = {}
        for jid, rec in loaded.items():
            meta = rec.get("metadata") or {}
            wb_parent = meta.get("workbench_job_id")
            if wb_parent and wb_parent in loaded:
                self._hidden_detached_ids.add(jid)
                parent_map[wb_parent] = jid

        with self._lock:
            self._jobs = loaded
            running_orphans: List[Tuple[str, Dict[str, Any]]] = []
            for jid, rec in list(self._jobs.items()):
                if jid in self._hidden_detached_ids:
                    continue
                if rec.get("status") == "RUNNING":
                    pid = rec.get("pid")
                    if pid and _is_pid_alive(int(pid)):
                        running_orphans.append((jid, rec))
                    else:
                        # Finalize stale RUNNING record whose process already exited
                        self._finalize_dead_job_locked(jid, rec)
                elif rec.get("status") == "QUEUED":
                    # Re-queue persisted queued jobs in creation order
                    self._queue.append(jid)

            if running_orphans:
                # Adopt oldest live orphan into the active FIFO slot
                running_orphans.sort(key=lambda kv: kv[1].get("created_at", ""))
                adopt_jid, _ = running_orphans[0]
                self._adopted_orphan_id = adopt_jid
                self._active_job_id = adopt_jid

    def _finalize_dead_job_locked(self, job_id: str, rec: Dict[str, Any]) -> None:
        res_f = Path(rec["result_file"]) if rec.get("result_file") else None
        if res_f is not None and res_f.is_file():
            try:
                rec["result"] = json.loads(res_f.read_text(encoding="utf-8"))
                rec["status"] = "DONE"
            except Exception as exc:
                rec["status"] = "FAILED"
                rec["error"] = "Result load failed on startup: {}".format(exc)
        else:
            rec["status"] = "FAILED"
            rec["error"] = rec.get("error") or "Server restarted while in-process job was running"
        rec["finished_at"] = rec.get("finished_at") or dt.datetime.now().isoformat(timespec="seconds")
        self._persist_job(job_id)

    def _sync_detached_child_into_parent(self, parent_id: str, detached_id: str) -> Optional[Dict[str, Any]]:
        try:
            drec = self._job_mgr.poll_status(detached_id)
        except Exception:
            return None
        with self._lock:
            prec = self._jobs.get(parent_id)
            if prec is None:
                return drec
            prec["pid"] = drec.get("pid") or prec.get("pid")
            prec["log_path"] = drec.get("log_path") or prec.get("log_path")
            prec["progress"] = drec.get("progress") or prec.get("progress")
            if drec.get("status") in ("DONE", "FAILED", "CANCELLED"):
                if prec.get("status") != "CANCELLED":
                    prec["status"] = drec["status"]
                    prec["result"] = drec.get("result")
                    prec["error"] = drec.get("error")
                    prec["finished_at"] = drec.get("finished_at") or dt.datetime.now().isoformat(timespec="seconds")
                    if prec.get("started_at"):
                        prec["elapsed_sec"] = round(max(0.0, time.time() - _parse_iso_ts(prec["started_at"])), 2)
                self._persist_job(parent_id)
            return dict(drec)

    def _wait_for_detached_pid_locked_slot(self, job_id: str, detached_id: Optional[str], pid: Optional[int], out_dir: Optional[Path]) -> None:
        """Poll detached optimization process inside the single-slot FIFO lock until exit or cancellation."""
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    if job_id in self._cancel_requested:
                        if detached_id:
                            try:
                                self._job_mgr.cancel(detached_id)
                            except Exception:
                                pass
                        elif pid and _is_pid_alive(int(pid)):
                            self._terminate_pid(int(pid))
                        rec = self._jobs.get(job_id)
                        if rec is not None:
                            rec["status"] = "CANCELLED"
                            rec["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                            if rec.get("started_at"):
                                rec["elapsed_sec"] = round(max(0.0, time.time() - _parse_iso_ts(rec["started_at"])), 2)
                            self._persist_job(job_id)
                        break

                if detached_id:
                    drec = self._sync_detached_child_into_parent(job_id, detached_id)
                    if drec and drec.get("status") in ("DONE", "FAILED", "CANCELLED"):
                        break
                else:
                    # Direct adopted orphan record without child wrapper
                    try:
                        drec = self._job_mgr.poll_status(job_id)
                        with self._lock:
                            if self._jobs[job_id].get("status") != "CANCELLED":
                                self._jobs[job_id].update(drec)
                                self._persist_job(job_id)
                        if drec.get("status") in ("DONE", "FAILED", "CANCELLED"):
                            break
                    except Exception:
                        if not pid or not _is_pid_alive(int(pid)):
                            with self._lock:
                                self._finalize_dead_job_locked(job_id, self._jobs[job_id])
                            break
                time.sleep(0.25)
        finally:
            if out_dir is not None:
                self._compact_opt_run_dir(out_dir)
                self._rolling_cleanup_opt_runs(out_dir.parent)

    def _terminate_pid(self, pid: int) -> None:
        if pid <= 0 or not _is_pid_alive(pid):
            return
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=10,
                )
            else:
                os.kill(int(pid), 15)
        except Exception:
            pass

    def _dispatcher_loop(self) -> None:
        # 1. Wait for any orphan RUNNING job adopted on startup before starting new queued jobs
        orphan_id: Optional[str] = None
        with self._lock:
            orphan_id = self._adopted_orphan_id
        if orphan_id:
            with self._lock:
                orec = self._jobs.get(orphan_id) or {}
                d_id = orec.get("detached_job_id")
                pid = orec.get("pid")
                res_f = Path(orec["result_file"]) if orec.get("result_file") else None
                out_d = res_f.parent if res_f else None
            self._wait_for_detached_pid_locked_slot(orphan_id, d_id, pid, out_d)
            with self._lock:
                if self._active_job_id == orphan_id:
                    self._active_job_id = None
                self._adopted_orphan_id = None
                self._cv.notify_all()

        # 2. Main FIFO single-slot loop
        while not self._stop_event.is_set():
            next_id: Optional[str] = None
            with self._cv:
                while not self._queue and not self._stop_event.is_set():
                    self._cv.wait(timeout=0.5)
                if self._stop_event.is_set():
                    break
                while self._queue:
                    cand = self._queue.popleft()
                    rec = self._jobs.get(cand)
                    if rec and rec.get("status") == "QUEUED" and cand not in self._cancel_requested:
                        next_id = cand
                        self._active_job_id = cand
                        rec["status"] = "RUNNING"
                        rec["started_at"] = dt.datetime.now().isoformat(timespec="seconds")
                        rec["progress"] = {"completed": 0, "total": 1, "message": "Running in single-slot FIFO queue"}
                        self._persist_job(cand)
                        break

            if not next_id:
                continue

            try:
                with self._lock:
                    job_rec = dict(self._jobs[next_id])
                jtype = job_rec.get("job_type")
                if jtype == "measure_trial":
                    self._run_measure_trial_job(next_id, job_rec)
                elif jtype == "joint_3d_optimization":
                    self._run_opt_job(next_id, job_rec)
                elif jtype == "sector_slice":
                    self._run_sector_slice_job(next_id, job_rec)
                else:
                    raise ValueError("Unknown job_type {!r}".format(jtype))
            except Exception as exc:
                with self._lock:
                    rec = self._jobs.get(next_id)
                    if rec is not None and rec.get("status") not in ("CANCELLED", "DONE"):
                        rec["status"] = "FAILED"
                        rec["error"] = "{}: {}".format(type(exc).__name__, exc)
                        rec["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                        if rec.get("started_at"):
                            rec["elapsed_sec"] = round(max(0.0, time.time() - _parse_iso_ts(rec["started_at"])), 2)
                        self._persist_job(next_id)
            finally:
                with self._lock:
                    if self._active_job_id == next_id:
                        self._active_job_id = None
                    self._active_trial_proc = None
                    self._cv.notify_all()

    # ------------------------------------------------------------------
    # Queue Introspection & Cancellation
    # ------------------------------------------------------------------

    def _compute_queue_view(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        """Return a shallow-copied job dict with live queue_position and eta_sec."""
        out = dict(rec)
        status = out.get("status")
        jtype = out.get("job_type")
        est_self = MEASURE_ETA_SEC if jtype == "measure_trial" else OPT_ETA_SEC

        if status == "RUNNING":
            out["queue_position"] = 0
            elapsed = 0.0
            if out.get("started_at"):
                elapsed = max(0.0, time.time() - _parse_iso_ts(out["started_at"]))
            out["eta_sec"] = round(max(1.0, est_self - elapsed), 1)
        elif status == "QUEUED":
            q_list = list(self._queue)
            try:
                pos = q_list.index(out["job_id"]) + 1
            except ValueError:
                pos = 1
            out["queue_position"] = pos
            eta = 0.0
            if self._active_job_id and self._active_job_id in self._jobs:
                act = self._jobs[self._active_job_id]
                act_est = MEASURE_ETA_SEC if act.get("job_type") == "measure_trial" else OPT_ETA_SEC
                act_el = max(0.0, time.time() - _parse_iso_ts(act.get("started_at"))) if act.get("started_at") else 0.0
                eta += max(2.0, act_est - act_el)
            for qid in q_list[: pos - 1]:
                qrec = self._jobs.get(qid)
                if qrec:
                    eta += MEASURE_ETA_SEC if qrec.get("job_type") == "measure_trial" else OPT_ETA_SEC
            eta += est_self
            out["eta_sec"] = round(eta, 1)
        else:
            out["queue_position"] = 0
            out["eta_sec"] = 0.0
        out.setdefault("cache_hit", False)
        return out

    def set_active_sector(self, sector_dir: Union[str, Path]) -> Dict[str, Any]:
        """Switch the active 3D sector directory dynamically without restarting the server."""
        target = Path(sector_dir).resolve()
        mp = target / "manifest.json"
        if not mp.is_file():
            raise FileNotFoundError("目标扇区缺少 manifest.json: {}".format(target))
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        with self._lock:
            self.sector_dir = target
            self.offline_mode = False
            v6 = getattr(self, "_v6_ext", None)
            if v6 is not None:
                v6._grid_cache_mtime = None
                v6._grid_arrays = None
        self.trace.log_event(
            actor="workbench:sector_switch",
            params={"sector_dir": str(target)},
            status="OK",
            duration_ms=1.0,
            cache_hit=False,
            summary="Switched active sector to {}".format(target.name),
        )
        return {
            "sector_id": target.name,
            "sector_dir": str(target),
            "scenario_label": manifest.get("scenario_label"),
            "sector_dimens": manifest.get("sector_dimens"),
            "n_active": manifest.get("n_active"),
            "n_wells_in_deck": manifest.get("n_wells_in_deck"),
            "prod_control": manifest.get("prod_control"),
        }

    def submit_sector_slice_job(self, slice_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Enqueue a generic .afi 3D sector slicing job in the single-slot FIFO queue."""
        job_id = "slice_{}".format(uuid.uuid4().hex[:10])
        now_iso = dt.datetime.now().isoformat(timespec="seconds")
        rec: Dict[str, Any] = {
            "job_id": job_id,
            "job_type": "sector_slice",
            "status": "QUEUED",
            "created_at": now_iso,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": None,
            "pid": None,
            "cache_hit": False,
            "payload": dict(slice_payload),
            "progress": {"completed": 0, "total": 1, "message": "排队等待切出 3D 扇区"},
            "result": None,
            "error": None,
        }
        with self._cv:
            self._jobs[job_id] = rec
            self._queue.append(job_id)
            self._persist_job(job_id)
            self._cv.notify_all()
            return self._compute_queue_view(rec)

    def _run_sector_slice_job(self, job_id: str, job_rec: Dict[str, Any]) -> None:
        t0 = time.time()
        p = job_rec["payload"]
        script_p = SECTOR_DIR / "slice_sector.py"
        out_dir = Path(p["out_dir"]).resolve()
        coarsen = p.get("coarsen_ijk") or [2, 2, 2]
        cmd = [
            str(self.worker_py),
            str(script_p),
            "--afi", str(p["afi_path"]),
            "--out-dir", str(out_dir),
            "--sector-name", str(p["sector_name"]),
            "--roi-mode", str(p.get("roi_mode") or "nearest"),
            "--coarsen", "{},{},{}".format(int(coarsen[0]), int(coarsen[1]), int(coarsen[2])),
            "--pad-ij", str(int(p.get("pad_ij", 4))),
            "--prod-control", str(p.get("prod_control") or "bhp").lower(),
            "--end-date", str(p.get("end_date") or "2027-01-01"),
        ]
        if p.get("core_wells"):
            cmd.extend(["--wells", ",".join(str(w) for w in p["core_wells"])])
        if p.get("center_well"):
            cmd.extend(["--center-well", str(p["center_well"])])
        if p.get("n_neighbors") is not None:
            cmd.extend(["--n-neighbors", str(int(p["n_neighbors"]))])
        if p.get("box_ijk"):
            cmd.extend(["--box-ijk", ",".join(str(int(x)) for x in p["box_ijk"])])
        if p.get("restart_step") is not None:
            cmd.extend(["--restart-step", str(int(p["restart_step"]))])

        env = os.environ.copy()
        wpy_dir = Path(self.worker_py).resolve().parent
        conda_bins = [
            str(wpy_dir),
            str(wpy_dir / "Library" / "mingw-w64" / "bin"),
            str(wpy_dir / "Library" / "usr" / "bin"),
            str(wpy_dir / "Library" / "bin"),
            str(wpy_dir / "Scripts"),
        ]
        env["PATH"] = ";".join(conda_bins) + ";" + env.get("PATH", "")

        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        elapsed = round(time.time() - t0, 2)
        if proc.returncode != 0:
            raise RuntimeError("slice_sector failed (rc={}): {}".format(proc.returncode, (proc.stderr or proc.stdout)[-800:]))

        manifest_p = out_dir / "manifest.json"
        if not manifest_p.is_file():
            raise FileNotFoundError("Slice completed without manifest.json in {}".format(out_dir))
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

        activated = None
        if p.get("auto_activate", True):
            activated = self.set_active_sector(out_dir)

        result_obj = {
            "status": "DONE",
            "sector_id": out_dir.name,
            "sector_dir": str(out_dir),
            "elapsed_sec": elapsed,
            "manifest": manifest,
            "activated": activated,
        }
        with self._lock:
            rec = self._jobs[job_id]
            if rec.get("status") != "CANCELLED":
                rec["status"] = "DONE"
                rec["result"] = result_obj
                rec["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                rec["elapsed_sec"] = elapsed
                rec["progress"] = {"completed": 1, "total": 1, "message": "3D 扇区切分完成 ({:.1f}s)".format(elapsed)}
                self._persist_job(job_id)

        self.trace.log_event(
            actor="workbench:sector_slice",
            params={"afi_path": p["afi_path"], "sector_name": p["sector_name"], "roi_mode": p.get("roi_mode")},
            status="OK",
            duration_ms=round(elapsed * 1000.0, 1),
            cache_hit=False,
            summary="Sliced generic sector {} in {:.1f}s".format(out_dir.name, elapsed),
        )

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            visible = [
                r for jid, r in self._jobs.items()
                if jid not in self._hidden_detached_ids
            ]
            visible.sort(key=lambda r: r.get("created_at", ""), reverse=True)
            return [self._compute_queue_view(r) for r in visible[:limit]]

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                jp = self._job_file(job_id)
                if jp.is_file():
                    rec = json.loads(jp.read_text(encoding="utf-8"))
                    self._jobs[job_id] = rec
                else:
                    raise KeyError("Job not found: {}".format(job_id))
            if rec.get("status") == "RUNNING" and rec.get("detached_job_id"):
                self._sync_detached_child_into_parent(job_id, rec["detached_job_id"])
                rec = self._jobs[job_id]
            return self._compute_queue_view(rec)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        proc_to_kill: Optional[subprocess.Popen] = None
        trial_name = ""
        pid_to_kill: Optional[int] = None
        detached_to_cancel: Optional[str] = None
        result_view: Optional[Dict[str, Any]] = None

        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError("Job not found: {}".format(job_id))
            self._cancel_requested.add(job_id)
            st = rec.get("status")
            if st == "QUEUED":
                try:
                    self._queue.remove(job_id)
                except ValueError:
                    pass
                rec["status"] = "CANCELLED"
                rec["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                rec["elapsed_sec"] = 0.0
                rec["progress"] = {"completed": 0, "total": 1, "message": "Cancelled while queued"}
                self._persist_job(job_id)
                return self._compute_queue_view(rec)

            if st == "RUNNING":
                detached_to_cancel = rec.get("detached_job_id")
                pid_to_kill = int(rec["pid"]) if rec.get("pid") else None
                if self._active_job_id == job_id and self._active_trial_proc is not None:
                    proc_to_kill = self._active_trial_proc
                    trial_name = Path(rec["trial_dir"]).name if rec.get("trial_dir") else ""
                rec["status"] = "CANCELLED"
                rec["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                if rec.get("started_at"):
                    rec["elapsed_sec"] = round(max(0.0, time.time() - _parse_iso_ts(rec["started_at"])), 2)
                rec["progress"] = {"completed": 0, "total": 1, "message": "Cancelled by user"}
                self._persist_job(job_id)
                result_view = self._compute_queue_view(rec)
            else:
                return self._compute_queue_view(rec)

        # Terminate OS / WSL processes outside self._lock so dispatcher/worker never block
        if detached_to_cancel:
            try:
                self._job_mgr.cancel(detached_to_cancel)
            except Exception:
                pass
        if proc_to_kill is not None:
            self._kill_trial_wsl_proc(proc_to_kill, trial_name)
        elif pid_to_kill:
            self._terminate_pid(pid_to_kill)
        return result_view

    def queue_summary(self) -> Dict[str, Any]:
        with self._lock:
            q_cnt = sum(1 for qid in self._queue if (self._jobs.get(qid) or {}).get("status") == "QUEUED")
            r_cnt = 1 if self._active_job_id else 0
            sb_bytes = _dir_size_bytes(self.sandbox_dir)
            return {
                "active_job_id": self._active_job_id,
                "queued_count": q_cnt,
                "running_count": r_cnt,
                "max_trials": self.max_trials,
                "sandbox_mb": round(sb_bytes / (1024.0 * 1024.0), 2),
                "max_sandbox_mb": round(self.max_sandbox_bytes / (1024.0 * 1024.0), 1),
            }

    def get_status_summary(self) -> Dict[str, Any]:
        """Backward-compatible payload for GET /api/status plus additive workbench fields."""
        opt = self.get_latest_optimization()
        ov = self.get_overview("bhp_1y")
        bhp_mae = (ov.get("sector_totals") or {}).get("oil_rel_mae_pct")
        return {
            "bhp_oil_rel_mae_pct": bhp_mae,
            "top3": opt.get("top3_finalists") or [],
            "jobs": self.list_jobs(),
            "queue": self.queue_summary(),
            "mode": "lan_workbench",
            "data_source": ov.get("data_source", "offline_sample"),
        }

    # ------------------------------------------------------------------
    # Step 1: Sector Overview & Reconciliation
    # ------------------------------------------------------------------

    def _resolve_scenario_dir(self, scenario: str) -> Path:
        sc = str(scenario or "bhp_1y").strip().lower()
        runs_root = self.sector_dir.parent
        if sc in ("bhp_1y", "opt1_bhp", "bhp"):
            return self.sector_dir
        if sc in ("opt1_6y", "opt1"):
            return (runs_root / "sector_demo_opt1_c222").resolve()
        if sc in ("base_6y", "base"):
            return (runs_root / "sector_demo_base_c222").resolve()
        raise ValueError("Unsupported scenario {!r}; expected bhp_1y, opt1_6y, or base_6y".format(scenario))

    def _find_calibrated_opm_dir(self, sdir: Path, scenario: str) -> Optional[Path]:
        sc = str(scenario or "bhp_1y").strip().lower()
        if sc in ("bhp_1y", "opt1_bhp", "bhp"):
            cands = sorted(sdir.glob("opm_bhp_cal_it*"), reverse=True)
            for c in cands:
                if list(c.glob("*.SMSPEC")):
                    return c
        if (sdir / "opm_out").is_dir() and list((sdir / "opm_out").glob("*.SMSPEC")):
            return sdir / "opm_out"
        if (sdir / "opm_baseline").is_dir() and list((sdir / "opm_baseline").glob("*.SMSPEC")):
            return sdir / "opm_baseline"
        return None

    def _compute_aligned_curves_and_per_well(
        self,
        sdir: Path,
        manifest: Dict[str, Any],
        opm_dir: Path,
        uncal_dir: Optional[Path] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]], Optional[Dict[str, float]]]:
        """Load .SMSPEC/.UNSMRY + intersect_core_obs.csv using date > dates_sorted[0] alignment."""
        data_stem = Path(manifest["data_path"]).stem
        ref_csv = Path(manifest["reference_obs_csv"])
        if not ref_csv.is_file():
            ref_csv = sdir / "reference_intersect" / "intersect_core_obs.csv"
        if not ref_csv.is_file():
            return {"dates": [], "obs_oil_bopd": [], "sim_oil_bopd": [], "uncal_oil_bopd": [], "obs_wct_pct": [], "sim_wct_pct": [], "uncal_wct_pct": []}, {}, None

        with ref_csv.open("r", encoding="utf-8-sig", newline="") as f:
            df_obs = pd.read_csv(f)

        core_prds = list(manifest.get("core_producers") or [])
        df_opm = oa.read_opm_summary_to_df(
            opm_dir,
            case_stem=data_stem,
            wanted_keywords=["WOPR", "WWPR", "WLPR", "WWCT", "WBHP"],
            wanted_wells=core_prds,
        )
        piv = df_opm.pivot_table(index=["date", "entity"], columns="keyword", values="value", aggfunc="last").reset_index().rename(columns={"entity": "well"})
        merged = pd.merge(df_obs, piv, on=["date", "well"], how="inner")
        prd_m = merged[merged["well"].isin(core_prds)].copy()
        dates_sorted = sorted(prd_m["date"].unique())
        if len(dates_sorted) > 2:
            prd_eval = prd_m[prd_m["date"] > dates_sorted[0]].copy()
        else:
            prd_eval = prd_m.copy()

        tot = prd_eval.groupby("date", as_index=False).agg(
            {"wopr_stbd": "sum", "wwpr_stbd": "sum", "WOPR": "sum", "WWPR": "sum"}
        ).sort_values("date")

        obs_qo = tot["wopr_stbd"].values.astype(np.float64)
        sim_qo = tot["WOPR"].values.astype(np.float64)
        obs_qw = tot["wwpr_stbd"].values.astype(np.float64)
        sim_qw = tot["WWPR"].values.astype(np.float64)
        obs_fw = 100.0 * np.where(obs_qo + obs_qw > 1.0, obs_qw / np.maximum(obs_qo + obs_qw, 1e-6), 0.0)
        sim_fw = 100.0 * np.where(sim_qo + sim_qw > 1.0, sim_qw / np.maximum(sim_qo + sim_qw, 1e-6), 0.0)

        curves: Dict[str, Any] = {
            "dates": [str(d) for d in tot["date"].tolist()],
            "obs_oil_bopd": [round(float(x), 2) for x in obs_qo],
            "sim_oil_bopd": [round(float(x), 2) for x in sim_qo],
            "uncal_oil_bopd": [],
            "obs_wct_pct": [round(float(x), 3) for x in obs_fw],
            "sim_wct_pct": [round(float(x), 3) for x in sim_fw],
            "uncal_wct_pct": [],
        }

        uncal_per_well: Dict[str, Dict[str, float]] = {}
        uncal_summary: Optional[Dict[str, float]] = None

        if uncal_dir is not None and uncal_dir.is_dir() and (uncal_dir / "{}.SMSPEC".format(data_stem)).is_file():
            df_u = oa.read_opm_summary_to_df(
                uncal_dir,
                case_stem=data_stem,
                wanted_keywords=["WOPR", "WWPR", "WWCT"],
                wanted_wells=core_prds,
            )
            piv_u = df_u.pivot_table(index=["date", "entity"], columns="keyword", values="value", aggfunc="last").reset_index().rename(columns={"entity": "well"})
            m_u = pd.merge(df_obs, piv_u, on=["date", "well"], how="inner")
            m_u = m_u[m_u["well"].isin(core_prds) & m_u["date"].isin(curves["dates"])].copy()
            if not m_u.empty:
                tot_u = m_u.groupby("date", as_index=False).agg(
                    {"wopr_stbd": "sum", "wwpr_stbd": "sum", "WOPR": "sum", "WWPR": "sum"}
                ).sort_values("date")
                u_qo = tot_u["WOPR"].values.astype(np.float64)
                u_qw = tot_u["WWPR"].values.astype(np.float64)
                u_fw = 100.0 * np.where(u_qo + u_qw > 1.0, u_qw / np.maximum(u_qo + u_qw, 1e-6), 0.0)
                curves["uncal_oil_bopd"] = [round(float(x), 2) for x in u_qo]
                curves["uncal_wct_pct"] = [round(float(x), 3) for x in u_fw]

                o_qo = tot_u["wopr_stbd"].values.astype(np.float64)
                o_qw = tot_u["wwpr_stbd"].values.astype(np.float64)
                o_fw = 100.0 * np.where(o_qo + o_qw > 1.0, o_qw / np.maximum(o_qo + o_qw, 1e-6), 0.0)
                uncal_summary = {
                    "uncal_oil_rel_mae_pct": round(100.0 * float(np.mean(np.abs(u_qo - o_qo))) / max(1.0, float(np.mean(o_qo))), 2),
                    "uncal_wct_mae_pp": round(float(np.mean(np.abs(u_fw - o_fw))), 2),
                }
                for w in sorted(core_prds):
                    sub = m_u[m_u["well"] == w]
                    if sub.empty:
                        continue
                    oq = sub["wopr_stbd"].values.astype(np.float64)
                    sq = sub["WOPR"].values.astype(np.float64)
                    ow = sub["wwpr_stbd"].values.astype(np.float64)
                    sw = sub["WWPR"].values.astype(np.float64)
                    ofw = np.where(oq + ow > 1.0, ow / np.maximum(oq + ow, 1e-6), 0.0)
                    sfw = np.where(sq + sw > 1.0, sw / np.maximum(sq + sw, 1e-6), 0.0)
                    uncal_per_well[w] = {
                        "uncal_oil_rel_mae_pct": round(100.0 * float(np.mean(np.abs(sq - oq))) / max(1.0, float(np.mean(oq))), 2),
                        "uncal_wct_mae_pp": round(100.0 * float(np.mean(np.abs(sfw - ofw))), 2),
                    }

        return curves, uncal_per_well, uncal_summary

    def get_overview(self, scenario: str = "bhp_1y") -> Dict[str, Any]:
        sdir = self._resolve_scenario_dir(scenario)
        manifest_p = sdir / "manifest.json"
        rec_p = sdir / "reconciliation_report.json"
        if not manifest_p.is_file() or not rec_p.is_file():
            return self._offline_sample_overview(scenario)

        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        rec = json.loads(rec_p.read_text(encoding="utf-8"))

        cross_p = sdir.parent / "cross_scenario_base_vs_opt1.json"
        cross_scenario = json.loads(cross_p.read_text(encoding="utf-8")) if cross_p.is_file() else None

        sc_norm = str(scenario or "bhp_1y").strip().lower()
        is_bhp = sc_norm in ("bhp_1y", "opt1_bhp", "bhp")

        opm_dir = self._find_calibrated_opm_dir(sdir, sc_norm)
        uncal_dir = (sdir / "opm_baseline") if (is_bhp and (sdir / "opm_baseline").is_dir()) else None

        curves = {"dates": [], "obs_oil_bopd": [], "sim_oil_bopd": [], "uncal_oil_bopd": [], "obs_wct_pct": [], "sim_wct_pct": [], "uncal_wct_pct": []}
        uncal_per_well: Dict[str, Dict[str, float]] = {}
        uncal_summary: Optional[Dict[str, float]] = None

        if opm_dir is not None:
            try:
                curves, uncal_per_well, uncal_summary = self._compute_aligned_curves_and_per_well(
                    sdir, manifest, opm_dir, uncal_dir=uncal_dir
                )
            except Exception:
                pass

        # Load WPIMULT calibration multipliers for BHP 1y
        wpimult_map: Dict[str, float] = {}
        cal_json_p = sdir / "include" / "well_pi_calibration.json"
        if is_bhp and cal_json_p.is_file():
            try:
                wpimult_map = json.loads(cal_json_p.read_text(encoding="utf-8")).get("multipliers") or {}
            except Exception:
                wpimult_map = {}

        calibration_comparison: Optional[Dict[str, Any]] = None
        if is_bhp:
            st = rec.get("sector_totals") or {}
            calibration_comparison = {
                "uncal_oil_rel_mae_pct": uncal_summary.get("uncal_oil_rel_mae_pct") if uncal_summary else None,
                "cal_oil_rel_mae_pct": st.get("oil_rel_mae_pct"),
                "uncal_wct_mae_pp": uncal_summary.get("uncal_wct_mae_pp") if uncal_summary else None,
                "cal_wct_mae_pp": st.get("wct_mae_pp"),
                "wpimult_multipliers": wpimult_map,
            }

        # Build unified wells list (core producers + core injectors + background wells from WELLS_BASE.INC)
        wells_meta = _parse_wells_base_meta(sdir / "include" / "WELLS_BASE.INC")
        existing_conns = manifest.get("existing_conns_by_well") or {}
        outlier_set = {o["well"] for o in (rec.get("outlier_wells") or [])}
        prd_rec_map = {r["well"]: r for r in (rec.get("per_well") or [])}
        inj_rec_map = {r["well"]: r for r in (rec.get("per_well_injectors") or [])}

        ordered_names: List[str] = []
        for w in (manifest.get("core_producers") or []) + (manifest.get("core_injectors") or []):
            if w not in ordered_names:
                ordered_names.append(w)
        for w in sorted(wells_meta.keys()):
            if w not in ordered_names:
                ordered_names.append(w)

        wells_out: List[Dict[str, Any]] = []
        for w in ordered_names:
            wmeta = wells_meta.get(w, {})
            conns = existing_conns.get(w) or []
            i_loc = wmeta.get("i_loc") or (int(conns[0][0]) if conns else None)
            j_loc = wmeta.get("j_loc") or (int(conns[0][1]) if conns else None)
            k_vals = [int(c[2]) for c in conns] if conns else []
            k_range = [min(k_vals), max(k_vals)] if k_vals else None

            if w in prd_rec_map:
                pr = prd_rec_map[w]
                role = "PRD"
                group = wmeta.get("group") or "CORE_PRD"
                obs_o = pr.get("obs_oil_mean_stbd")
                sim_o = pr.get("sim_oil_mean_stbd")
                obs_w = pr.get("obs_water_mean_stbd")
                sim_w = pr.get("sim_water_mean_stbd")
                oil_mae = pr.get("oil_rel_mae_pct")
                wct_mae = pr.get("wct_mae_pp")
                obs_i, sim_i = None, None
                bhp_mae = pr.get("bhp_mae_psi")
            elif w in inj_rec_map:
                ir = inj_rec_map[w]
                role = "INJ"
                group = wmeta.get("group") or "CORE_INJ"
                obs_o = sim_o = obs_w = sim_w = oil_mae = wct_mae = None
                obs_i = ir.get("obs_inj_mean_bwpd")
                sim_i = ir.get("sim_inj_mean_bwpd")
                bhp_mae = ir.get("bhp_mae_psi")
            else:
                phase = wmeta.get("phase", "OIL")
                role = "INJ" if phase == "WATER" else "PRD"
                group = wmeta.get("group") or ("BG_INJ" if role == "INJ" else "BG_PRD")
                obs_o = sim_o = obs_w = sim_w = oil_mae = wct_mae = obs_i = sim_i = bhp_mae = None

            uw = uncal_per_well.get(w, {})
            wells_out.append({
                "well": w,
                "group": group,
                "role": role,
                "is_core": group.startswith("CORE_"),
                "i_loc": i_loc,
                "j_loc": j_loc,
                "existing_k_range": k_range,
                "obs_oil_bopd": obs_o,
                "sim_oil_bopd": sim_o,
                "oil_rel_mae_pct": oil_mae,
                "obs_water_bwpd": obs_w,
                "sim_water_bwpd": sim_w,
                "wct_mae_pp": wct_mae,
                "obs_inj_bwpd": obs_i,
                "sim_inj_bwpd": sim_i,
                "bhp_mae_psi": bhp_mae,
                "wpimult": wpimult_map.get(w) if is_bhp else None,
                "uncal_oil_rel_mae_pct": uw.get("uncal_oil_rel_mae_pct") if is_bhp else None,
                "uncal_wct_mae_pp": uw.get("uncal_wct_mae_pp") if is_bhp else None,
                "is_outlier": w in outlier_set,
            })

        sector_totals = dict(rec.get("sector_totals") or {})
        if rec.get("injector_totals"):
            sector_totals["injector_totals"] = rec["injector_totals"]

        return {
            "data_source": "live_sector",
            "scenario_key": sc_norm,
            "scenario": {
                "label": rec.get("scenario_label") or manifest.get("scenario_label"),
                "prod_control": rec.get("prod_control") or manifest.get("prod_control"),
                "sector_dimens": rec.get("sector_dimens") or manifest.get("sector_dimens"),
                "coarsen_ijk": rec.get("coarsen_ijk") or manifest.get("coarsen_ijk"),
                "n_active": rec.get("n_active") or manifest.get("n_active"),
                "eval_window": rec.get("eval_window") or manifest.get("sim_window"),
                "n_eval_steps": rec.get("n_eval_steps") or len(curves.get("dates") or []),
            },
            "sector_totals": sector_totals,
            "injector_totals": rec.get("injector_totals"),
            "cross_scenario": cross_scenario,
            "calibration_comparison": calibration_comparison,
            "curves": curves,
            "wells": wells_out,
            "outlier_wells": rec.get("outlier_wells") or [],
        }

    # ------------------------------------------------------------------
    # Step 2: Single-Well Measure Wells, Preview & Sandbox Execution
    # ------------------------------------------------------------------

    def _pick_default_reperf_cell(
        self,
        conns: Sequence[Sequence[int]],
        grid_cache: Optional[Dict[str, Any]],
        dimens: Sequence[int],
    ) -> Dict[str, int]:
        ni, nj, nk = int(dimens[0]), int(dimens[1]), int(dimens[2])
        if not conns:
            return {"i_loc": min(ni, 26), "j_loc": min(nj, 22), "k_loc": min(nk, 39)}
        existing_set = {(int(c[0]), int(c[1]), int(c[2])) for c in conns}
        base_i, base_j, base_k = int(conns[0][0]), int(conns[0][1]), int(conns[0][2])
        candidates: List[Tuple[int, int, int]] = []
        for c in conns:
            ic, jc, kc = int(c[0]), int(c[1]), int(c[2])
            for dk in (-1, 1, -2, 2):
                k2 = kc + dk
                if 1 <= k2 <= nk and (ic, jc, k2) not in existing_set:
                    candidates.append((ic, jc, k2))
        if grid_cache is not None:
            act = grid_cache["actnum"]
            for ic, jc, kc in candidates:
                if int(act[ic - 1, jc - 1, kc - 1]) == 1:
                    return {"i_loc": ic, "j_loc": jc, "k_loc": kc}
        elif candidates:
            ic, jc, kc = candidates[0]
            return {"i_loc": ic, "j_loc": jc, "k_loc": kc}
        return {"i_loc": base_i, "j_loc": base_j, "k_loc": base_k}

    def list_measure_wells(self) -> Dict[str, Any]:
        manifest_p = self.sector_dir / "manifest.json"
        if not manifest_p.is_file():
            return self._offline_sample_measure_wells()

        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        rec_p = self.sector_dir / "reconciliation_report.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.is_file() else {}
        grid_cache = mt._load_sector_grid_cache(self.sector_dir, manifest)
        dimens = manifest.get("sector_dimens") or [69, 26, 51]
        existing_conns = manifest.get("existing_conns_by_well") or {}

        prd_map = {r["well"]: r for r in (rec.get("per_well") or [])}
        inj_map = {r["well"]: r for r in (rec.get("per_well_injectors") or [])}
        core_prds = list(manifest.get("core_producers") or [])
        core_injs = list(manifest.get("core_injectors") or [])

        wells: List[Dict[str, Any]] = []
        default_inj = core_injs[0] if core_injs else "INJ_01"
        for w in core_prds + core_injs:
            is_inj = w in core_injs
            conns = existing_conns.get(w) or []
            c0 = conns[0] if conns else [26, 22, 39]
            c_last = conns[-1] if conns else c0
            reperf_cell = self._pick_default_reperf_cell(conns, grid_cache, dimens)
            shutoff_cell = {"i_loc": int(c_last[0]), "j_loc": int(c_last[1]), "k_loc": int(c_last[2])}
            st_i = min(int(dimens[0]), int(c0[0]) + 1)
            st_cell = {"i_loc": st_i, "j_loc": int(c0[1]), "k_loc": int(c0[2])}
            if grid_cache is not None and int(grid_cache["actnum"][st_cell["i_loc"] - 1, st_cell["j_loc"] - 1, st_cell["k_loc"] - 1]) == 0:
                st_cell = reperf_cell

            if is_inj:
                ir = inj_map.get(w, {})
                inj_rate = float(ir.get("sim_inj_mean_bwpd") or ir.get("obs_inj_mean_bwpd") or 3000.0)
                oil_bopd = 0.0
                water_bwpd = 0.0
                wct_pct = 0.0
            else:
                pr = prd_map.get(w, {})
                oil_bopd = float(pr.get("sim_oil_mean_stbd") or pr.get("obs_oil_mean_stbd") or 0.0)
                water_bwpd = float(pr.get("sim_water_mean_stbd") or pr.get("obs_water_mean_stbd") or 0.0)
                inj_rate = 0.0
                liq = oil_bopd + water_bwpd
                wct_pct = round(100.0 * water_bwpd / liq, 2) if liq > 1e-3 else 0.0

            inj_target = w if is_inj else default_inj
            inj_target_rate = float(inj_map.get(inj_target, {}).get("sim_inj_mean_bwpd") or 3500.0)
            st_name = "ST_{}".format(re.sub(r"[^A-Za-z0-9]", "", w)[:5])

            wells.append({
                "well": w,
                "role": "INJ" if is_inj else "PRD",
                "oil_bopd": round(oil_bopd, 2),
                "water_bwpd": round(water_bwpd, 2),
                "wct_pct": wct_pct,
                "inj_bwpd": round(inj_rate, 2),
                "default_cell": shutoff_cell if is_inj else reperf_cell,
                "existing_cells": [
                    {"i_loc": int(c[0]), "j_loc": int(c[1]), "k_loc": int(c[2])}
                    for c in conns
                ],
                "measure_defaults": {
                    "perforation": {"well": w, "cells": [reperf_cell], "target_month": None},
                    "water_shutoff": {"well": w, "cells": [shutoff_cell], "target_month": None},
                    "sidetrack": {
                        "original_well": w,
                        "sidetrack_well": st_name,
                        "cells": [st_cell],
                        "shut_original": True,
                        "bhp_psi": 2700.0,
                        "control_mode": "BHP",
                        "target_month": None,
                    },
                    "acidizing": {
                        "well": w,
                        "track": "A1",
                        "pi_multiplier": 1.80,
                        "target_month": None,
                    },
                    "injection_adjust": {
                        "adjustments": [{"well": inj_target, "rate_bwpd": round(inj_target_rate * 1.15, 1), "bhp_psi": 7200.0}],
                        "target_month": None,
                    },
                    "new_well": {
                        "well": "PNEW01",
                        "role": "PRD",
                        "cells": [reperf_cell],
                        "bhp_psi": 2600.0,
                        "control_mode": "BHP",
                        "rate_stbd": 2500.0,
                        "target_month": None,
                    },
                },
            })

        return {
            "data_source": "live_sector",
            "sector_dimens": dimens,
            "sim_window": manifest.get("sim_window") or ["2026-01-02", "2027-01-01"],
            "wells": wells,
        }

    def _measure_cache_key(self, norm_type: str, params: Dict[str, Any]) -> str:
        clean_params = json.loads(json.dumps(params or {}, sort_keys=True, ensure_ascii=False))
        tm = _canonical_target_month(clean_params.get("target_month"))
        if tm is None:
            clean_params.pop("target_month", None)
        else:
            clean_params["target_month"] = tm
        payload = {
            "sector_dir": str(self.sector_dir),
            "measure_type": _normalize_measure_type(norm_type),
            "params": clean_params,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _find_cached_measure_result(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Match ONLY completed trials with status == 'DONE' and valid result.json."""
        if not self.sandbox_dir.is_dir():
            return None
        candidates = sorted(
            self.sandbox_dir.glob("trial_*_{}".format(cache_key[:6])),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        # Also scan any trial_* dir whose result.json matches full cache_key
        for d in sorted(self.sandbox_dir.glob("trial_*"), key=lambda p: p.stat().st_mtime, reverse=True):
            if d not in candidates:
                candidates.append(d)
        for d in candidates:
            rp = d / "result.json"
            if not rp.is_file():
                continue
            try:
                data = json.loads(rp.read_text(encoding="utf-8"))
                if data.get("status") == "DONE" and data.get("cache_key") == cache_key and data.get("curves"):
                    return data
            except Exception:
                continue
        return None

    def _build_synthetic_manifest(self) -> Dict[str, Any]:
        return {
            "scenario_label": "offline_sample",
            "restart_date_iso": "2026-01-01",
            "sim_window": ["2026-01-02", "2027-01-01"],
            "sector_dimens": [69, 26, 51],
            "coarsen_ijk": [2, 2, 2],
            "global_box": {"i_min": 76, "i_max": 213, "j_min": 78, "j_max": 128, "k_min": 1, "k_max": 102},
            "existing_conns_by_well": {
                "PRD_02": [[43, 23, 47], [43, 23, 48], [43, 23, 49]],
                "PRD_06": [[13, 9, 21], [13, 9, 22], [14, 9, 23]],
                "PRD_09": [[26, 22, 40], [27, 22, 40]],
                "INJ_01": [[3, 10, 31], [3, 10, 32]],
            },
        }

    def preview_measure(self, req: Dict[str, Any]) -> Dict[str, Any]:
        raw_type = str(req.get("measure_type") or "").strip()
        norm_type = _normalize_measure_type(raw_type)
        params = dict(req.get("params") or {})
        if req.get("target_month") is not None and not params.get("target_month"):
            params["target_month"] = req.get("target_month")
        if params.get("target_month") == "":
            params["target_month"] = None

        manifest_p = self.sector_dir / "manifest.json"
        if manifest_p.is_file():
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            grid_cache = mt._load_sector_grid_cache(self.sector_dir, manifest)
            data_source = "live_sector"
        else:
            manifest = self._build_synthetic_manifest()
            grid_cache = None
            data_source = "offline_sample"

        try:
            s_blk, o_blk, errors, warnings = mt.render_measure_patch_blocks(
                manifest, norm_type, params, grid_cache=grid_cache
            )
        except (TypeError, KeyError, AttributeError) as exc:
            raise ValueError("Invalid measure parameter type: {}".format(exc))

        clean_static = (
            "-- Whitelist 3D Measure Patch Slot (managed by measure_templates.py / deck_editor.py)\n"
            "-- BEGIN_SIM_MCP_PATCH:measure_ops\n"
            "-- (No measure patch applied - baseline run)\n"
            "-- END_SIM_MCP_PATCH:measure_ops\n"
        )
        clean_step = (
            "-- Whitelist Persistent Per-Step Control Overrides (included AFTER each step's WCONINJE/WCONPROD)\n"
            "-- BEGIN_SIM_MCP_PATCH:step_overrides\n"
            "-- (No persistent step overrides - baseline run)\n"
            "-- END_SIM_MCP_PATCH:step_overrides\n"
        )
        base_patch_p = self.sector_dir / "include" / "MEASURE_PATCH.INC"
        base_step_p = self.sector_dir / "include" / "MEASURE_STEP_OVERRIDES.INC"
        old_static = base_patch_p.read_text(encoding="utf-8") if base_patch_p.is_file() else clean_static
        old_step = base_step_p.read_text(encoding="utf-8") if base_step_p.is_file() else clean_step

        new_static = mt._replace_marker_slot(
            old_static,
            "-- BEGIN_SIM_MCP_PATCH:measure_ops",
            "-- END_SIM_MCP_PATCH:measure_ops",
            s_blk if s_blk.strip() else "-- (No static measure patch applied)",
        )
        new_step = mt._replace_marker_slot(
            old_step,
            "-- BEGIN_SIM_MCP_PATCH:step_overrides",
            "-- END_SIM_MCP_PATCH:step_overrides",
            o_blk if o_blk.strip() else "-- (No persistent step overrides - baseline run)",
        )

        diff_static = "".join(
            difflib.unified_diff(
                old_static.splitlines(keepends=True),
                new_static.splitlines(keepends=True),
                fromfile="include/MEASURE_PATCH.INC",
                tofile="MEASURE_PATCH.INC",
                n=3,
            )
        )
        diff_step = "".join(
            difflib.unified_diff(
                old_step.splitlines(keepends=True),
                new_step.splitlines(keepends=True),
                fromfile="include/MEASURE_STEP_OVERRIDES.INC",
                tofile="MEASURE_STEP_OVERRIDES.INC",
                n=3,
            )
        )
        combined_diff = "\n".join(d for d in (diff_static, diff_step) if d.strip())

        cache_key = self._measure_cache_key(norm_type, params)
        cache_hit = self._find_cached_measure_result(cache_key) is not None

        return {
            "data_source": data_source,
            "measure_type": _public_measure_type(raw_type or norm_type),
            "normalized_type": norm_type,
            "precheck_passed": len(errors) == 0,
            "precheck_errors": errors,
            "precheck_warnings": warnings,
            "grid_validated": grid_cache is not None,
            "unified_diff": combined_diff,
            "static_block": s_blk,
            "step_override_block": o_blk,
            "cache_key": cache_key,
            "cache_hit_available": cache_hit,
        }

    def enqueue_measure_run(self, req: Dict[str, Any]) -> Dict[str, Any]:
        prev = self.preview_measure(req)
        if not prev["precheck_passed"]:
            raise ValueError("Measure precheck failed: {}".format(prev["precheck_errors"]))

        raw_type = str(req.get("measure_type") or "").strip()
        norm_type = prev["normalized_type"]
        params = dict(req.get("params") or {})
        if req.get("target_month") is not None and not params.get("target_month"):
            params["target_month"] = req.get("target_month")
        if params.get("target_month") == "":
            params["target_month"] = None

        cache_key = prev["cache_key"]
        cached = self._find_cached_measure_result(cache_key)
        now_iso = dt.datetime.now().isoformat(timespec="seconds")

        if cached is not None:
            job_id = "trial_{}_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6])
            rec = {
                "job_id": job_id,
                "job_type": "measure_trial",
                "status": "DONE",
                "cache_hit": True,
                "created_at": now_iso,
                "started_at": now_iso,
                "finished_at": now_iso,
                "elapsed_sec": 0.0,
                "progress": {"completed": 1, "total": 1, "message": "Cache hit (identical parameters)"},
                "params_summary": {
                    "measure_type": _public_measure_type(raw_type or norm_type),
                    "normalized_type": norm_type,
                    "well": self._primary_well_label(norm_type, params),
                    "target_month": params.get("target_month"),
                },
                "result": cached,
                "error": None,
            }
            with self._lock:
                self._jobs[job_id] = rec
                self._persist_job(job_id)
            return self._compute_queue_view(rec)

        # Offline fallback mode when manifest.json is missing
        if not (self.sector_dir / "manifest.json").is_file():
            res = self._synthesize_offline_measure_result(norm_type, params, cache_key)
            job_id = "trial_{}_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6])
            trial_dir = self.sandbox_dir / "trial_{}_{}_{}".format(
                dt.datetime.now().strftime("%Y%m%d_%H%M%S"),
                uuid.uuid4().hex[:4],
                cache_key[:6],
            )
            trial_dir.mkdir(parents=True, exist_ok=True)
            res["job_id"] = job_id
            res["trial_dir"] = str(trial_dir)
            (trial_dir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            self._rolling_cleanup_sandbox()
            rec = {
                "job_id": job_id,
                "job_type": "measure_trial",
                "status": "DONE",
                "cache_hit": False,
                "created_at": now_iso,
                "started_at": now_iso,
                "finished_at": now_iso,
                "elapsed_sec": 0.05,
                "progress": {"completed": 1, "total": 1, "message": "Offline sample trial ready"},
                "params_summary": {
                    "measure_type": _public_measure_type(raw_type or norm_type),
                    "normalized_type": norm_type,
                    "well": self._primary_well_label(norm_type, params),
                    "target_month": params.get("target_month"),
                },
                "trial_dir": str(trial_dir),
                "cache_key": cache_key,
                "result": res,
                "error": None,
            }
            with self._lock:
                self._jobs[job_id] = rec
                self._persist_job(job_id)
            return self._compute_queue_view(rec)

        job_id = "trial_{}_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6])
        trial_dir = self.sandbox_dir / "trial_{}_{}_{}".format(
            dt.datetime.now().strftime("%Y%m%d_%H%M%S"),
            uuid.uuid4().hex[:4],
            cache_key[:6],
        )
        rec = {
            "job_id": job_id,
            "job_type": "measure_trial",
            "status": "QUEUED",
            "cache_hit": False,
            "created_at": now_iso,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": None,
            "progress": {"completed": 0, "total": 1, "message": "Queued in FIFO single-slot queue"},
            "params_summary": {
                "measure_type": _public_measure_type(raw_type or norm_type),
                "normalized_type": norm_type,
                "well": self._primary_well_label(norm_type, params),
                "target_month": params.get("target_month"),
            },
            "trial_dir": str(trial_dir),
            "cache_key": cache_key,
            "payload": {
                "measure_type": _public_measure_type(raw_type or norm_type),
                "normalized_type": norm_type,
                "params": params,
                "static_block": prev["static_block"],
                "step_override_block": prev["step_override_block"],
            },
            "result": None,
            "error": None,
        }
        with self._cv:
            self._jobs[job_id] = rec
            self._queue.append(job_id)
            self._persist_job(job_id)
            self._cv.notify_all()
            return self._compute_queue_view(rec)

    def _primary_well_label(self, norm_type: str, params: Dict[str, Any]) -> str:
        if norm_type == "sidetrack":
            return "{} -> {}".format(params.get("original_well") or "", params.get("sidetrack_well") or "")
        if norm_type == "injection_adjust":
            adjs = params.get("adjustments") or []
            if adjs:
                return str(adjs[0].get("well") or "")
        return str(params.get("well") or "")

    def _resolve_include_ref(self, trial_dir: Path, sector_inc_dir: Path) -> str:
        """Compute portable include dir reference: relpath on same drive, WSL path across drives."""
        t_res = trial_dir.resolve()
        s_res = sector_inc_dir.resolve()
        t_drv = os.path.splitdrive(str(t_res))[0].upper()
        s_drv = os.path.splitdrive(str(s_res))[0].upper()
        if t_drv == s_drv:
            return os.path.relpath(str(s_res), str(t_res)).replace("\\", "/")
        return oa.win_to_wsl_path(s_res)

    def _prepare_trial_sandbox(
        self,
        trial_dir: Path,
        manifest: Dict[str, Any],
        static_block: str,
        step_override_block: str,
    ) -> Path:
        """Write isolated MEASURE_PATCH.INC, MEASURE_STEP_OVERRIDES.INC, WELLS_TRIAL.INC, SECTOR_TRIAL.DATA."""
        trial_dir.mkdir(parents=True, exist_ok=True)
        sector_inc_dir = self.sector_dir / "include"
        inc_ref = self._resolve_include_ref(trial_dir, sector_inc_dir)

        # 1. MEASURE_PATCH.INC
        patch_text = (
            "-- Whitelist 3D Measure Patch Slot (Sandbox Trial)\n"
            "-- BEGIN_SIM_MCP_PATCH:measure_ops\n"
            "{}\n"
            "-- END_SIM_MCP_PATCH:measure_ops\n"
        ).format(static_block.strip() if static_block.strip() else "-- (No static measure patch applied)")
        (trial_dir / "MEASURE_PATCH.INC").write_text(patch_text, encoding="utf-8")

        # 2. MEASURE_STEP_OVERRIDES.INC
        step_text = (
            "-- Whitelist Persistent Per-Step Control Overrides (Sandbox Trial)\n"
            "-- BEGIN_SIM_MCP_PATCH:step_overrides\n"
            "{}\n"
            "-- END_SIM_MCP_PATCH:step_overrides\n"
        ).format(step_override_block.strip() if step_override_block.strip() else "-- (No persistent step overrides)")
        (trial_dir / "MEASURE_STEP_OVERRIDES.INC").write_text(step_text, encoding="utf-8")

        # 3. WELLS_TRIAL.INC (rewrite MEASURE_PATCH.INC, ALL MEASURE_STEP_OVERRIDES.INC, and static includes)
        wells_base_p = sector_inc_dir / "WELLS_BASE.INC"
        wells_raw = wells_base_p.read_text(encoding="utf-8")
        wells_rewritten = wells_raw.replace("'include/MEASURE_PATCH.INC'", "'MEASURE_PATCH.INC'")
        wells_rewritten = wells_rewritten.replace("'include/MEASURE_STEP_OVERRIDES.INC'", "'MEASURE_STEP_OVERRIDES.INC'")
        wells_rewritten = wells_rewritten.replace("'include/BOUNDARY_PSEUDO_WELLS.INC'", "'{}/BOUNDARY_PSEUDO_WELLS.INC'".format(inc_ref))
        wells_rewritten = wells_rewritten.replace("'include/WELL_PI_CALIBRATION.INC'", "'{}/WELL_PI_CALIBRATION.INC'".format(inc_ref))
        (trial_dir / "WELLS_TRIAL.INC").write_text(wells_rewritten, encoding="utf-8")

        # 4. SECTOR_TRIAL.DATA
        base_data_p = Path(manifest["data_path"])
        if not base_data_p.is_file():
            data_cands = list(self.sector_dir.glob("*.DATA"))
            base_data_p = data_cands[0]
        base_data_txt = base_data_p.read_text(encoding="utf-8")
        out_lines: List[str] = []
        for ln in base_data_txt.splitlines():
            if "'include/WELLS_BASE.INC'" in ln:
                out_lines.append("  'WELLS_TRIAL.INC' /")
            elif "'include/" in ln:
                out_lines.append(ln.replace("'include/", "'{}/".format(inc_ref)))
            else:
                out_lines.append(ln)
        trial_data_p = trial_dir / "SECTOR_TRIAL.DATA"
        trial_data_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        return trial_data_p

    def _find_trial_baseline_dir(self, manifest: Dict[str, Any]) -> Tuple[Path, str]:
        data_stem = Path(manifest["data_path"]).stem
        cands = sorted(self.sector_dir.glob("opm_bhp_cal_it*"), reverse=True)
        for c in cands:
            if (c / "{}.SMSPEC".format(data_stem)).is_file() and (c / "{}.UNSMRY".format(data_stem)).is_file():
                return c, data_stem
        for sub in ("opm_out", "opm_baseline"):
            d = self.sector_dir / sub
            if (d / "{}.SMSPEC".format(data_stem)).is_file() and (d / "{}.UNSMRY".format(data_stem)).is_file():
                return d, data_stem
        raise FileNotFoundError("No baseline .SMSPEC/.UNSMRY found under {}".format(self.sector_dir))

    def _daily_interp_sum(
        self,
        df: pd.DataFrame,
        keyword: str,
        wells: Sequence[str],
        days_grid: np.ndarray,
    ) -> np.ndarray:
        if df.empty or not wells:
            return np.zeros_like(days_grid, dtype=np.float64)
        sub = df[(df["keyword"] == keyword) & (df["entity"].isin(list(wells)))]
        if sub.empty:
            return np.zeros_like(days_grid, dtype=np.float64)
        ser = sub.groupby("time_days")["value"].sum().sort_index()
        if ser.empty:
            return np.zeros_like(days_grid, dtype=np.float64)
        t_vals = ser.index.values.astype(np.float64)
        y_vals = np.maximum(0.0, ser.values.astype(np.float64))
        return np.interp(days_grid, t_vals, y_vals)

    def _compute_window_kpis(
        self,
        base_oil: np.ndarray,
        case_oil: np.ndarray,
        base_wat: np.ndarray,
        case_wat: np.ndarray,
        base_inj: np.ndarray,
        case_inj: np.ndarray,
    ) -> Dict[str, Any]:
        windows: Dict[str, Any] = {}
        for wday in (30, 90, 365):
            sl = slice(1, min(len(case_oil), wday + 1))
            if len(case_oil[sl]) == 0:
                sl = slice(0, len(case_oil))
            bo = float(np.mean(base_oil[sl]))
            co = float(np.mean(case_oil[sl]))
            bw = float(np.mean(base_wat[sl]))
            cw = float(np.mean(case_wat[sl]))
            bi = float(np.mean(base_inj[sl]))
            ci = float(np.mean(case_inj[sl]))
            doil = co - bo
            dwat = cw - bw
            dinj = ci - bi
            base_wct = 100.0 * bw / max(bo + bw, 1e-6)
            case_wct = 100.0 * cw / max(co + cw, 1e-6)
            windows["d{}".format(wday)] = {
                "base_oil_bopd": round(bo, 2),
                "case_oil_bopd": round(co, 2),
                "delta_oil_bopd": round(doil, 2),
                "delta_oil_cum_bbl": round(doil * wday, 1),
                "base_water_bwpd": round(bw, 2),
                "case_water_bwpd": round(cw, 2),
                "delta_water_bwpd": round(dwat, 2),
                "base_wct_pct": round(base_wct, 3),
                "case_wct_pct": round(case_wct, 3),
                "delta_wct_pp": round(case_wct - base_wct, 3),
                "base_inj_bwpd": round(bi, 2),
                "case_inj_bwpd": round(ci, 2),
                "delta_inj_bwpd": round(dinj, 2),
            }
        return windows

    def _cum_trapezoid(self, delta_rate: np.ndarray) -> np.ndarray:
        cum = np.zeros_like(delta_rate, dtype=np.float64)
        for i in range(1, len(delta_rate)):
            cum[i] = cum[i - 1] + 0.5 * (delta_rate[i - 1] + delta_rate[i])
        return cum

    def _extract_trial_curves_and_kpis(
        self,
        manifest: Dict[str, Any],
        opm_out_dir: Path,
        case_stem: str,
        norm_type: str,
        params: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        base_dir, base_stem = self._find_trial_baseline_dir(manifest)
        core_prds = list(manifest.get("core_producers") or [])
        core_injs = list(manifest.get("core_injectors") or [])

        extra_wells: List[str] = []
        if norm_type == "sidetrack":
            for k in ("original_well", "sidetrack_well"):
                if params.get(k):
                    extra_wells.append(str(params[k]))
        elif norm_type == "new_well":
            if params.get("well"):
                extra_wells.append(str(params["well"]))
        elif norm_type == "injection_adjust":
            for adj in (params.get("adjustments") or []):
                if adj.get("well"):
                    extra_wells.append(str(adj["well"]))
        else:
            if params.get("well"):
                extra_wells.append(str(params["well"]))

        wanted_wells = sorted(set(core_prds + core_injs + extra_wells))
        kws = ["WOPR", "WWPR", "WWIR"]

        df_base = oa.read_opm_summary_to_df(base_dir, base_stem, wanted_keywords=kws, wanted_wells=wanted_wells)
        df_case = oa.read_opm_summary_to_df(opm_out_dir, case_stem, wanted_keywords=kws, wanted_wells=wanted_wells)

        days = np.arange(0, 366, dtype=np.float64)

        # Full sector totals (include new producer/injector if added)
        sec_prds = list(core_prds)
        sec_injs = list(core_injs)
        if norm_type == "sidetrack" and params.get("sidetrack_well") and params["sidetrack_well"] not in sec_prds:
            sec_prds.append(str(params["sidetrack_well"]))
        if norm_type == "new_well" and params.get("well"):
            nw = str(params["well"])
            if str(params.get("role") or "PRD").upper() == "INJ":
                if nw not in sec_injs:
                    sec_injs.append(nw)
            else:
                if nw not in sec_prds:
                    sec_prds.append(nw)

        sec_base_oil = self._daily_interp_sum(df_base, "WOPR", core_prds, days)
        sec_case_oil = self._daily_interp_sum(df_case, "WOPR", sec_prds, days)
        sec_base_wat = self._daily_interp_sum(df_base, "WWPR", core_prds, days)
        sec_case_wat = self._daily_interp_sum(df_case, "WWPR", sec_prds, days)
        sec_base_inj = self._daily_interp_sum(df_base, "WWIR", core_injs, days)
        sec_case_inj = self._daily_interp_sum(df_case, "WWIR", sec_injs, days)

        sec_base_wct = 100.0 * np.where(sec_base_oil + sec_base_wat > 1.0, sec_base_wat / np.maximum(sec_base_oil + sec_base_wat, 1e-6), 0.0)
        sec_case_wct = 100.0 * np.where(sec_case_oil + sec_case_wat > 1.0, sec_case_wat / np.maximum(sec_case_oil + sec_case_wat, 1e-6), 0.0)
        sec_cum_doil = self._cum_trapezoid(sec_case_oil - sec_base_oil)

        # Single-well curves per measure-type exact semantics
        sw_base_oil = np.zeros_like(days)
        sw_case_oil = np.zeros_like(days)
        sw_base_wat = np.zeros_like(days)
        sw_case_wat = np.zeros_like(days)
        sw_base_inj = np.zeros_like(days)
        sw_case_inj = np.zeros_like(days)

        if norm_type in ("reperf", "water_shutoff", "acidizing"):
            w = str(params.get("well") or "")
            sw_base_oil = self._daily_interp_sum(df_base, "WOPR", [w], days)
            sw_case_oil = self._daily_interp_sum(df_case, "WOPR", [w], days)
            sw_base_wat = self._daily_interp_sum(df_base, "WWPR", [w], days)
            sw_case_wat = self._daily_interp_sum(df_case, "WWPR", [w], days)
        elif norm_type == "sidetrack":
            ow = str(params.get("original_well") or "")
            sw = str(params.get("sidetrack_well") or "")
            base_wells = [ow] if ow else []
            case_wells = [x for x in (ow, sw) if x]
            sw_base_oil = self._daily_interp_sum(df_base, "WOPR", base_wells, days)
            sw_case_oil = self._daily_interp_sum(df_case, "WOPR", case_wells, days)
            sw_base_wat = self._daily_interp_sum(df_base, "WWPR", base_wells, days)
            sw_case_wat = self._daily_interp_sum(df_case, "WWPR", case_wells, days)
        elif norm_type == "new_well":
            nw = str(params.get("well") or "")
            role = str(params.get("role") or "PRD").upper()
            # Baseline is 0.0 everywhere (no missing-key error)
            if role == "INJ":
                sw_case_inj = self._daily_interp_sum(df_case, "WWIR", [nw], days)
            else:
                sw_case_oil = self._daily_interp_sum(df_case, "WOPR", [nw], days)
                sw_case_wat = self._daily_interp_sum(df_case, "WWPR", [nw], days)
        elif norm_type == "injection_adjust":
            adj_wells = [str(a.get("well")) for a in (params.get("adjustments") or []) if a.get("well")]
            sw_base_inj = self._daily_interp_sum(df_base, "WWIR", adj_wells, days)
            sw_case_inj = self._daily_interp_sum(df_case, "WWIR", adj_wells, days)

        sw_base_wct = 100.0 * np.where(sw_base_oil + sw_base_wat > 1.0, sw_base_wat / np.maximum(sw_base_oil + sw_base_wat, 1e-6), 0.0)
        sw_case_wct = 100.0 * np.where(sw_case_oil + sw_case_wat > 1.0, sw_case_wat / np.maximum(sw_case_oil + sw_case_wat, 1e-6), 0.0)
        sw_cum_doil = self._cum_trapezoid(sw_case_oil - sw_base_oil)

        days_int = [int(d) for d in days]
        curves = {
            "days": days_int,
            "single_well": {
                "label": self._primary_well_label(norm_type, params),
                "days": days_int,
                "base_oil_bopd": [round(float(x), 2) for x in sw_base_oil],
                "case_oil_bopd": [round(float(x), 2) for x in sw_case_oil],
                "base_wct_pct": [round(float(x), 3) for x in sw_base_wct],
                "case_wct_pct": [round(float(x), 3) for x in sw_case_wct],
                "cum_delta_oil_bbl": [round(float(x), 1) for x in sw_cum_doil],
                "base_inj_bwpd": [round(float(x), 2) for x in sw_base_inj],
                "case_inj_bwpd": [round(float(x), 2) for x in sw_case_inj],
            },
            "sector_total": {
                "label": "核心扇区汇总 (16采+10注)",
                "days": days_int,
                "base_oil_bopd": [round(float(x), 2) for x in sec_base_oil],
                "case_oil_bopd": [round(float(x), 2) for x in sec_case_oil],
                "base_wct_pct": [round(float(x), 3) for x in sec_base_wct],
                "case_wct_pct": [round(float(x), 3) for x in sec_case_wct],
                "cum_delta_oil_bbl": [round(float(x), 1) for x in sec_cum_doil],
                "base_inj_bwpd": [round(float(x), 2) for x in sec_base_inj],
                "case_inj_bwpd": [round(float(x), 2) for x in sec_case_inj],
            },
        }
        kpis = {
            "single_well": self._compute_window_kpis(sw_base_oil, sw_case_oil, sw_base_wat, sw_case_wat, sw_base_inj, sw_case_inj),
            "sector_total": self._compute_window_kpis(sec_base_oil, sec_case_oil, sec_base_wat, sec_case_wat, sec_base_inj, sec_case_inj),
        }
        return curves, kpis

    def _active_trial_dirs_locked(self) -> set:
        active = set()
        for jid, rec in self._jobs.items():
            if rec.get("status") in ("QUEUED", "RUNNING") and rec.get("trial_dir"):
                try:
                    active.add(Path(rec["trial_dir"]).resolve())
                except Exception:
                    pass
        return active

    def _rolling_cleanup_sandbox(self) -> None:
        """Keep <= max_trials terminal trial_* dirs and <= max_sandbox_bytes, never pruning QUEUED/RUNNING."""
        if not self.sandbox_dir.is_dir():
            return
        with self._lock:
            protected = self._active_trial_dirs_locked()

        trial_dirs = [
            d for d in self.sandbox_dir.iterdir()
            if d.is_dir() and d.name.startswith("trial_")
        ]
        # Oldest first for pruning
        trial_dirs.sort(key=lambda p: p.stat().st_mtime)
        terminal_dirs = [d for d in trial_dirs if d.resolve() not in protected]

        # 1. Enforce max_trials on terminal dirs
        while len(terminal_dirs) > self.max_trials:
            victim = terminal_dirs.pop(0)
            shutil.rmtree(str(victim), ignore_errors=True)

        # 2. Enforce max_sandbox_bytes across entire sandbox_dir
        total_bytes = _dir_size_bytes(self.sandbox_dir)
        while total_bytes > self.max_sandbox_bytes and terminal_dirs:
            victim = terminal_dirs.pop(0)
            shutil.rmtree(str(victim), ignore_errors=True)
            total_bytes = _dir_size_bytes(self.sandbox_dir)

    def _kill_trial_wsl_proc(self, proc: Optional[subprocess.Popen], trial_dir_name: str = "") -> None:
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
            try:
                self._terminate_pid(int(proc.pid))
            except Exception:
                pass
        if trial_dir_name:
            for wsl_cmd in (
                ["wsl", "-d", "Ubuntu-24.04", "--", "pkill", "-f", trial_dir_name],
                ["wsl", "-e", "pkill", "-f", trial_dir_name],
            ):
                try:
                    subprocess.run(wsl_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3)
                    break
                except Exception:
                    continue

    @staticmethod
    def _decode_wsl_bytes(raw: bytes) -> str:
        if b"\x00" in raw:
            parts: List[str] = []
            for chunk in raw.split(b"\r\n"):
                if b"\x00" in chunk:
                    try:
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

    def _run_wsl_opm_cancellable(
        self,
        job_id: str,
        data_path: Path,
        output_dir: Path,
        n_procs: int = 8,
        threads_per_process: int = 2,
        timeout_sec: int = 300,
    ) -> Dict[str, Any]:
        t0 = time.time()
        dp = Path(data_path).resolve()
        out_d = Path(output_dir).resolve()
        out_d.mkdir(parents=True, exist_ok=True)

        wsl_workdir = oa.win_to_wsl_path(dp.parent)
        wsl_data_name = dp.name
        wsl_outdir = oa.win_to_wsl_path(out_d)
        threads = max(1, int(threads_per_process))

        flow_opts = [
            "--output-dir={}".format(wsl_outdir),
            "--threads-per-process={}".format(threads),
            "--enable-tuning=true",
            "--parsing-strictness=low",
        ]
        if int(n_procs) > 1:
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

        bash_cmd = "cd {} && OMP_NUM_THREADS={} {}".format(
            shlex.quote(wsl_workdir), threads, flow_cmd
        )
        cmd = ["wsl", "-e", "bash", "-lc", bash_cmd]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(threads)

        creation_flags = 0
        if sys.platform == "win32":
            creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        raw_log_p = out_d / "{}_wsl_raw.log".format(dp.stem)
        log_p = out_d / "{}_wsl_run.log".format(dp.stem)
        raw_f = raw_log_p.open("wb")
        proc: Optional[subprocess.Popen] = None
        cancelled = False
        rc = -1
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=raw_f,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=creation_flags,
            )
            with self._lock:
                self._active_trial_proc = proc
                if job_id in self._jobs:
                    self._jobs[job_id]["pid"] = int(proc.pid)
                    self._persist_job(job_id)

            while not self._stop_event.is_set():
                rc_poll = proc.poll()
                if rc_poll is not None:
                    rc = int(rc_poll)
                    break
                with self._lock:
                    cancelled = (
                        (job_id in self._cancel_requested)
                        or (self._jobs.get(job_id, {}).get("status") == "CANCELLED")
                    )
                if cancelled:
                    if proc.poll() is None:
                        self._kill_trial_wsl_proc(proc, dp.parent.name)
                        try:
                            proc.wait(timeout=2)
                        except Exception:
                            pass
                    break
                if (time.time() - t0) > float(timeout_sec):
                    self._kill_trial_wsl_proc(proc, dp.parent.name)
                    raise TimeoutError("OPM Flow trial timed out after {}s".format(timeout_sec))
                time.sleep(0.1)

            if self._stop_event.is_set() and proc.poll() is None:
                self._kill_trial_wsl_proc(proc, dp.parent.name)
                cancelled = True
        finally:
            with self._lock:
                self._active_trial_proc = None
            try:
                raw_f.close()
            except Exception:
                pass

        decoded_txt = ""
        if raw_log_p.is_file():
            try:
                decoded_txt = self._decode_wsl_bytes(raw_log_p.read_bytes())
                raw_log_p.unlink()
            except Exception:
                pass
        log_p.write_text(
            "CMD: {}\nEXIT: {}\n\n=== OUTPUT ===\n{}\n".format(bash_cmd, rc, decoded_txt),
            encoding="utf-8",
        )

        if cancelled:
            return {
                "status": "CANCELLED",
                "returncode": int(rc),
                "wall_elapsed_sec": round(time.time() - t0, 2),
                "data_path": str(dp),
                "case_stem": dp.stem,
                "output_dir": str(out_d),
                "wsl_command": bash_cmd,
                "log_path": str(log_p),
                "smspec_present": False,
                "unsmry_present": False,
                "diagnostics": {},
            }

        prt_p = out_d / "{}.PRT".format(dp.stem)
        diag = oa.parse_opm_prt_diagnostics(prt_p, decoded_txt)
        smspec_ok = (out_d / "{}.SMSPEC".format(dp.stem)).is_file()
        unsmry_ok = (out_d / "{}.UNSMRY".format(dp.stem)).is_file()
        return {
            "status": "DONE" if (rc == 0 and smspec_ok and unsmry_ok) else "FAILED",
            "returncode": int(rc),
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

    def _run_measure_trial_job(self, job_id: str, job_rec: Dict[str, Any]) -> None:
        t0 = time.time()
        manifest = json.loads((self.sector_dir / "manifest.json").read_text(encoding="utf-8"))
        trial_dir = Path(job_rec["trial_dir"])
        opm_out_dir = trial_dir / "opm_out"
        payload = job_rec["payload"]
        norm_type = payload["normalized_type"]
        params = payload["params"]

        try:
            trial_data_p = self._prepare_trial_sandbox(
                trial_dir=trial_dir,
                manifest=manifest,
                static_block=payload["static_block"],
                step_override_block=payload["step_override_block"],
            )

            with self._lock:
                if job_id in self._cancel_requested:
                    return

            if self.opm_runner is not None:
                run_res = self.opm_runner(
                    data_path=trial_data_p,
                    output_dir=opm_out_dir,
                    n_procs=8,
                    threads_per_process=2,
                )
            else:
                run_res = self._run_wsl_opm_cancellable(
                    job_id=job_id,
                    data_path=trial_data_p,
                    output_dir=opm_out_dir,
                    n_procs=8,
                    threads_per_process=2,
                    timeout_sec=300,
                )

            with self._lock:
                if job_id in self._cancel_requested or run_res.get("status") == "CANCELLED":
                    return

            if run_res.get("status") != "DONE":
                raise RuntimeError("OPM Flow trial failed: {}".format((run_res.get("diagnostics") or {}).get("errors_sample") or run_res))

            smspec_exists = (opm_out_dir / "{}.SMSPEC".format(trial_data_p.stem)).is_file()
            if smspec_exists:
                curves, kpis = self._extract_trial_curves_and_kpis(
                    manifest, opm_out_dir, trial_data_p.stem, norm_type, params
                )
            elif run_res.get("curves") and run_res.get("kpis"):
                curves, kpis = run_res["curves"], run_res["kpis"]
            else:
                raise FileNotFoundError("Missing .SMSPEC/.UNSMRY in {}".format(opm_out_dir))

            elapsed = round(time.time() - t0, 2)
            result_obj = {
                "status": "DONE",
                "data_source": "live_sector",
                "job_id": job_id,
                "cache_key": job_rec["cache_key"],
                "measure_type": payload["measure_type"],
                "normalized_type": norm_type,
                "well": self._primary_well_label(norm_type, params),
                "target_month": params.get("target_month"),
                "params": params,
                "created_at": dt.datetime.now().isoformat(timespec="seconds"),
                "elapsed_sec": elapsed,
                "trial_dir": str(trial_dir),
                "diagnostics": run_res.get("diagnostics") or {},
                "kpis": kpis,
                "curves": curves,
            }
            (trial_dir / "result.json").write_text(json.dumps(result_obj, indent=2, ensure_ascii=False), encoding="utf-8")

            with self._lock:
                rec = self._jobs[job_id]
                if rec.get("status") != "CANCELLED":
                    rec["status"] = "DONE"
                    rec["result"] = result_obj
                    rec["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
                    rec["elapsed_sec"] = elapsed
                    rec["progress"] = {"completed": 1, "total": 1, "message": "OPM Flow trial DONE ({:.1f}s)".format(elapsed)}
                    self._persist_job(job_id)

            self.trace.log_event(
                actor="workbench:measure_trial",
                params={"measure_type": payload["measure_type"], "well": result_obj["well"], "target_month": params.get("target_month")},
                status="OK",
                duration_ms=round(elapsed * 1000.0, 1),
                cache_hit=False,
                summary="Trial {} DONE in {:.1f}s".format(job_id, elapsed),
            )
        finally:
            _compact_opm_heavy_files(opm_out_dir)
            self._rolling_cleanup_sandbox()

    def list_measure_trials(self, limit: int = 8) -> Dict[str, Any]:
        trials: List[Dict[str, Any]] = []
        if self.sandbox_dir.is_dir():
            for d in sorted(self.sandbox_dir.glob("trial_*"), key=lambda p: p.stat().st_mtime, reverse=True):
                rp = d / "result.json"
                if not rp.is_file():
                    continue
                try:
                    data = json.loads(rp.read_text(encoding="utf-8"))
                    if data.get("status") == "DONE":
                        trials.append(data)
                except Exception:
                    continue
                if len(trials) >= limit:
                    break
        sb_bytes = _dir_size_bytes(self.sandbox_dir)
        return {
            "trials": trials,
            "count": len(trials),
            "max_trials": self.max_trials,
            "sandbox_bytes": sb_bytes,
            "sandbox_mb": round(sb_bytes / (1024.0 * 1024.0), 2),
            "max_sandbox_mb": round(self.max_sandbox_bytes / (1024.0 * 1024.0), 1),
        }

    # ------------------------------------------------------------------
    # Step 3: Multi-Well Optimization & Human Gate
    # ------------------------------------------------------------------

    def get_latest_optimization(self) -> Dict[str, Any]:
        opt_runs_dir = self.sector_dir / "opt_runs"
        cand_path: Optional[Path] = None
        if opt_runs_dir.is_dir():
            found = sorted(
                opt_runs_dir.glob("*/optimization_results.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in found:
                try:
                    json.loads(p.read_text(encoding="utf-8"))
                    cand_path = p
                    break
                except Exception:
                    continue
        if cand_path is None:
            return self._offline_sample_optimization()

        data = json.loads(cand_path.read_text(encoding="utf-8"))
        data["data_source"] = "live_sector"
        data["opt_results_json"] = str(cand_path.resolve())
        return data

    def _merge_spec_with_overrides(
        self,
        spec: Dict[str, Any],
        form_overrides: Optional[Dict[str, Any]] = None,
        spec_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        merged = json.loads(json.dumps(spec))
        fo = dict(form_overrides or {})
        cstr = merged.setdefault("constraints", {})
        budget = merged.setdefault("budget", {})

        if fo.get("max_sector_wct_pct") is not None:
            cstr["max_sector_wct_pct"] = float(fo["max_sector_wct_pct"])
        if fo.get("max_total_inj_mult") is not None:
            cstr["max_total_inj_mult"] = float(fo["max_total_inj_mult"])
        if fo.get("min_total_inj_mult") is not None:
            cstr["min_total_inj_mult"] = float(fo["min_total_inj_mult"])
        if fo.get("max_discrete_measures") is not None:
            cstr["max_discrete_measures"] = int(fo["max_discrete_measures"])
        if fo.get("n_init_samples") is not None:
            budget["n_init_samples"] = int(fo["n_init_samples"])
        if fo.get("n_refine_samples") is not None:
            budget["n_refine_samples"] = int(fo["n_refine_samples"])

        obj_mode = str(fo.get("objective_mode") or "").strip().lower()
        if obj_mode in ("water_control", "控水优先"):
            merged["objectives"] = [
                {"name": "delta_oil_bopd", "direction": "maximize", "weight": 1.0},
                {"name": "delta_water_bwpd", "direction": "minimize", "weight": 1.0},
            ]
        elif obj_mode in ("max_oil", "产油优先", "最大增油"):
            merged["objectives"] = [
                {"name": "delta_oil_bopd", "direction": "maximize", "weight": 1.0},
                {"name": "delta_water_bwpd", "direction": "minimize", "weight": 0.15},
            ]
        elif obj_mode in ("balanced", "均衡"):
            merged["objectives"] = [
                {"name": "delta_oil_bopd", "direction": "maximize", "weight": 1.0},
                {"name": "delta_water_bwpd", "direction": "minimize", "weight": 0.35},
            ]

        if spec_override:
            for k, v in spec_override.items():
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k].update(v)
                else:
                    merged[k] = v
        return merged

    def _validate_spec_pure(self, spec: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate OptimizationSpec bounds/constraints even in offline mode without manifest.json."""
        if (Path(spec.get("sector_dir") or self.sector_dir) / "manifest.json").is_file():
            return validate_optimization_spec(spec)
        errors: List[str] = []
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
        if float(cstr.get("min_total_inj_mult", 0.8)) > float(cstr.get("max_total_inj_mult", 1.1)):
            errors.append("min_total_inj_mult cannot exceed max_total_inj_mult")
        return (len(errors) == 0), errors

    def translate_opt_spec(
        self,
        nl_prompt: str = "",
        form_overrides: Optional[Dict[str, Any]] = None,
        sector_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        sdir = Path(sector_dir or self.sector_dir).resolve()
        has_manifest = (sdir / "manifest.json").is_file()
        if has_manifest:
            base_res = translate_nl_to_optimization_spec(nl_prompt, sector_dir=sdir)
        else:
            spec_raw = _deterministic_parse_nl_to_spec(nl_prompt, sector_dir=sdir)
            base_res = {
                "spec": spec_raw,
                "valid": True,
                "validation_errors": [],
                "translation_mode": "offline_deterministic_fallback",
                "llm_note": "Offline sample mode (manifest.json absent)",
            }

        merged_spec = self._merge_spec_with_overrides(base_res["spec"], form_overrides=form_overrides)
        ok, errs = self._validate_spec_pure(merged_spec)
        return {
            "data_source": "live_sector" if has_manifest else "offline_sample",
            "spec": merged_spec,
            "valid": ok,
            "validation_errors": errs,
            "translation_mode": base_res.get("translation_mode"),
            "llm_note": base_res.get("llm_note"),
        }

    def submit_opt_job(self, req: Dict[str, Any], require_passcode: bool = True) -> Dict[str, Any]:
        if require_passcode:
            supplied = str(req.get("passcode") or "")
            if not supplied or supplied != self.opt_passcode:
                raise PermissionError("Invalid or missing optimization passcode")

        sdir = Path(req.get("sector_dir") or self.sector_dir).resolve()
        nl_prompt = req.get("nl_prompt") or ""
        form_overrides = dict(req.get("form_overrides") or {})
        if req.get("n_init_samples") is not None and "n_init_samples" not in form_overrides:
            form_overrides["n_init_samples"] = req["n_init_samples"]
        if req.get("n_refine_samples") is not None and "n_refine_samples" not in form_overrides:
            form_overrides["n_refine_samples"] = req["n_refine_samples"]

        if nl_prompt or form_overrides:
            tr = self.translate_opt_spec(nl_prompt=nl_prompt, form_overrides=form_overrides, sector_dir=sdir)
            spec = tr["spec"]
        else:
            spec = default_sector_demo_joint_spec(
                sdir,
                n_init_samples=int(req.get("n_init_samples", 8)),
                n_refine_samples=int(req.get("n_refine_samples", 4)),
                n_procs=int(req.get("n_procs", 8)),
            )

        if req.get("spec_override"):
            spec = self._merge_spec_with_overrides(spec, spec_override=req["spec_override"])
        if req.get("n_procs") is not None:
            spec.setdefault("solver_config", {})["n_procs"] = int(req["n_procs"])

        ok, errs = self._validate_spec_pure(spec)
        if not ok:
            raise ValueError("Invalid OptimizationSpec: {}".format(errs))

        job_id = "job_{}_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6])
        spec_p = self.specs_dir / "wb_spec_{}.json".format(job_id)
        spec_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

        out_dir = sdir / "opt_runs" / "wb_{}".format(job_id)
        now_iso = dt.datetime.now().isoformat(timespec="seconds")

        rec = {
            "job_id": job_id,
            "job_type": "joint_3d_optimization",
            "execution_mode": "detached_process",
            "status": "QUEUED",
            "cache_hit": False,
            "created_at": now_iso,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": None,
            "progress": {"completed": 0, "total": 1 + int(spec["budget"]["n_init_samples"]) + int(spec["budget"]["n_refine_samples"]), "message": "Queued in FIFO single-slot queue"},
            "params_summary": {
                "nl_prompt": nl_prompt[:120],
                "constraints": spec.get("constraints"),
                "budget": spec.get("budget"),
            },
            "sector_dir": str(sdir),
            "spec_path": str(spec_p),
            "out_dir": str(out_dir),
            "result_file": str(out_dir / "optimization_results.json"),
            "detached_job_id": None,
            "pid": None,
            "result": None,
            "error": None,
        }
        with self._cv:
            self._jobs[job_id] = rec
            self._queue.append(job_id)
            self._persist_job(job_id)
            self._cv.notify_all()
            return self._compute_queue_view(rec)

    def _run_opt_job(self, job_id: str, job_rec: Dict[str, Any]) -> None:
        out_dir = Path(job_rec["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.worker_py,
            "-B",
            str(OPT_DIR / "joint_optimizer.py"),
            "--sector-dir",
            str(job_rec["sector_dir"]),
            "--spec-json",
            str(job_rec["spec_path"]),
            "--out-dir",
            str(out_dir),
        ]
        res_file = Path(job_rec["result_file"])
        detached_id = self._job_mgr.submit_command(
            "joint_3d_optimization",
            cmd=cmd,
            result_file=res_file,
            metadata={"workbench_job_id": job_id},
        )
        with self._lock:
            self._hidden_detached_ids.add(detached_id)
            drec = self._job_mgr.poll_status(detached_id)
            rec = self._jobs[job_id]
            rec["detached_job_id"] = detached_id
            rec["pid"] = drec.get("pid")
            rec["log_path"] = drec.get("log_path")
            self._persist_job(job_id)

        self._wait_for_detached_pid_locked_slot(job_id, detached_id, drec.get("pid"), out_dir)

    def _compact_opt_run_dir(self, run_dir: Path) -> int:
        if not run_dir.is_dir():
            return 0
        freed = 0
        for ev_out in run_dir.glob("eval_*/opm_out"):
            freed += _compact_opm_heavy_files(ev_out)
        return freed

    def _rolling_cleanup_opt_runs(self, opt_runs_dir: Path) -> None:
        """Enforce max_sandbox_bytes across wb_* dirs (never touching sector_demo_phase3_live or running jobs)."""
        if not opt_runs_dir.is_dir():
            return
        with self._lock:
            active_out = {
                Path(r["out_dir"]).resolve()
                for r in self._jobs.values()
                if r.get("status") in ("QUEUED", "RUNNING") and r.get("out_dir")
            }
        wb_dirs = sorted(
            [d for d in opt_runs_dir.glob("wb_*") if d.is_dir() and d.resolve() not in active_out],
            key=lambda p: p.stat().st_mtime,
        )
        total = sum(_dir_size_bytes(d) for d in wb_dirs)
        while total > self.max_sandbox_bytes and wb_dirs:
            victim = wb_dirs.pop(0)
            shutil.rmtree(str(victim), ignore_errors=True)
            total = sum(_dir_size_bytes(d) for d in wb_dirs)

    def human_gate_action(self, req: Dict[str, Any]) -> Dict[str, Any]:
        eval_id = str(req.get("eval_id") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", eval_id):
            raise ValueError("Invalid eval_id {!r}".format(eval_id))
        action = str(req.get("action") or "preview").strip().lower()
        approved_by = req.get("approved_by")
        note = str(req.get("note") or "")
        dry_run = bool(req.get("dry_run", True))

        opt_json_arg = req.get("opt_results_json")
        if opt_json_arg and str(opt_json_arg).strip() and str(opt_json_arg) != "offline_sample":
            opt_p = Path(str(opt_json_arg)).resolve()
            if not self._safe_within_roots(opt_p, [self.sector_dir, self.runtime_dir]):
                raise PermissionError("opt_results_json is outside allowed workspace roots")
            if opt_p.is_file():
                return approve_and_export_intersect_bundle(
                    opt_results_json=opt_p,
                    eval_id=eval_id,
                    action=action,
                    approved_by=approved_by,
                    note=note,
                    dry_run=dry_run,
                    trace_logger=self.trace,
                )
            raise FileNotFoundError("optimization_results.json not found: {}".format(opt_p))

        latest = self.get_latest_optimization()
        if latest.get("data_source") == "live_sector" and latest.get("opt_results_json"):
            return approve_and_export_intersect_bundle(
                opt_results_json=latest["opt_results_json"],
                eval_id=eval_id,
                action=action,
                approved_by=approved_by,
                note=note,
                dry_run=dry_run,
                trace_logger=self.trace,
            )

        return self._offline_human_gate_action(latest, eval_id, action, approved_by, note, dry_run)

    def _offline_human_gate_action(
        self,
        opt_data: Dict[str, Any],
        eval_id: str,
        action: str,
        approved_by: Optional[str],
        note: str,
        dry_run: bool,
    ) -> Dict[str, Any]:
        if action not in ("preview", "approve", "reject"):
            raise ValueError("action must be 'preview', 'approve', or 'reject'")
        if action == "approve" and (not approved_by or not str(approved_by).strip()):
            raise ValueError("action='approve' requires non-empty approved_by")

        eval_rec = next((r for r in (opt_data.get("evaluations") or []) if r.get("eval_id") == eval_id), None)
        if eval_rec is None:
            raise ValueError("eval_id {!r} not found".format(eval_id))

        export_dir = self.runtime_dir / "offline_exports" / "intersect_export_{}".format(eval_id)
        ixf_out_p = export_dir / "MEASURE_{}_IX.ixf".format(eval_id)
        manifest_out_p = export_dir / "EXPORT_MANIFEST.json"

        ixf_text = (
            "################################################################\n"
            "# INTERSECT Full-Field Review Patch (Offline Sample)\n"
            "# Eval ID     : {}\n"
            "# Approved By : {}\n"
            "################################################################\n"
            "MODEL_DEFINITION\n"
            "# Selected measures: {}\n"
        ).format(eval_id, approved_by or "PREVIEW_ONLY", ", ".join(eval_rec.get("selected_measures") or ["injection_only"]))

        gate_status = "APPROVED" if action == "approve" else ("REJECTED" if action == "reject" else "PENDING_ENGINEER_APPROVAL")
        written = False
        if action == "approve" and not dry_run:
            export_dir.mkdir(parents=True, exist_ok=True)
            ixf_out_p.write_text(ixf_text, encoding="utf-8")
            export_manifest = {
                "exported_at": dt.datetime.now().isoformat(timespec="seconds"),
                "eval_id": eval_id,
                "gate_status": "APPROVED",
                "approved_by": approved_by,
                "note": note,
                "exported_ixf_snippet": str(ixf_out_p),
            }
            manifest_out_p.write_text(json.dumps(export_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            written = True

        return {
            "data_source": "offline_sample",
            "eval_id": eval_id,
            "action": action,
            "gate_status": gate_status,
            "dry_run": dry_run,
            "written": written,
            "approved_by": approved_by,
            "export_dir": str(export_dir),
            "exported_injection_csv": None,
            "exported_ixf_snippet": str(ixf_out_p) if written else None,
            "export_manifest": str(manifest_out_p) if written else None,
            "csv_precheck_passed": True,
            "csv_rows_changed_preview": "# Offline sample mode: group_mults={}".format(eval_rec.get("group_mults")),
            "ixf_snippet_preview": ixf_text,
            "mapped_global_measures": [],
        }

    def build_human_gate_zip(
        self,
        eval_id: str,
        opt_results_json: Optional[str] = None,
    ) -> Tuple[bytes, str]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(eval_id or "")):
            raise ValueError("Invalid eval_id {!r}".format(eval_id))

        allowed_roots = [self.sector_dir, self.runtime_dir]
        if opt_results_json and opt_results_json != "offline_sample":
            res_p = Path(opt_results_json)
            if not _safe_within_roots(res_p, allowed_roots):
                raise PermissionError("opt_results_json outside allowed sector_dir/runtime_dir")
            export_dir = res_p.resolve().parent / "intersect_export_{}".format(eval_id)
        else:
            latest = self.get_latest_optimization()
            if latest.get("data_source") == "live_sector" and latest.get("opt_results_json"):
                res_p = Path(latest["opt_results_json"])
                if not _safe_within_roots(res_p, allowed_roots):
                    raise PermissionError("opt_results_json outside allowed sector_dir/runtime_dir")
                export_dir = res_p.resolve().parent / "intersect_export_{}".format(eval_id)
            else:
                export_dir = self.runtime_dir / "offline_exports" / "intersect_export_{}".format(eval_id)

        manifest_p = export_dir / "EXPORT_MANIFEST.json"
        if not export_dir.is_dir() or not manifest_p.is_file():
            raise FileNotFoundError("Approved export bundle not found for {} (approve first)".format(eval_id))

        buf = io.BytesIO()
        candidates = [
            export_dir / "MEASURE_{}_IX.ixf".format(eval_id),
            export_dir / "my_injection_rates_{}.csv".format(eval_id),
            manifest_p,
        ]
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in candidates:
                if fp.is_file():
                    zf.write(str(fp), arcname=fp.name)
        return buf.getvalue(), "intersect_review_{}.zip".format(eval_id)

    # ------------------------------------------------------------------
    # Feedback Ledger & CSV Export
    # ------------------------------------------------------------------

    def add_feedback(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raw_type = str(payload.get("feedback_type") or "交互建议").strip()
        fb_type = FEEDBACK_TYPE_MAP.get(raw_type, FEEDBACK_TYPE_MAP.get(raw_type.lower(), ""))
        if not fb_type:
            raise ValueError("Unsupported feedback_type {!r}".format(raw_type))

        rating = payload.get("rating")
        if rating is not None:
            rating = str(rating).strip().lower()
            if rating not in ("up", "down", ""):
                raise ValueError("rating must be 'up', 'down', or empty")
            if rating == "":
                rating = None

        msg = str(payload.get("message") or "").strip()
        if not msg and rating is None:
            raise ValueError("message cannot be empty unless quick rating ('up'/'down') is provided")
        if not msg and rating is not None:
            msg = "快捷评价: {}".format("👍 认可" if rating == "up" else "👎 需改进")

        entry = {
            "id": "fb_{}_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6]),
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "author": str(payload.get("author") or "匿名工程师").strip() or "匿名工程师",
            "feedback_type": fb_type,
            "rating": rating,
            "step": str(payload.get("step") or "step1").strip(),
            "well": str(payload.get("well") or "").strip() or None,
            "job_id": str(payload.get("job_id") or "").strip() or None,
            "message": msg,
            "measure_params": payload.get("measure_params") if isinstance(payload.get("measure_params"), dict) else {},
            "metric_snapshot": payload.get("metric_snapshot") if isinstance(payload.get("metric_snapshot"), dict) else {},
        }

        line = json.dumps(entry, ensure_ascii=False)
        with self._feedback_lock:
            self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with self.feedback_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        return entry

    def list_feedback(
        self,
        feedback_type: Optional[str] = None,
        step: Optional[str] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        with self._feedback_lock:
            if self.feedback_path.is_file():
                for ln in self.feedback_path.read_text(encoding="utf-8").splitlines():
                    s = ln.strip()
                    if not s:
                        continue
                    try:
                        items.append(json.loads(s))
                    except Exception:
                        continue

        by_type: Dict[str, int] = {"数据准度": 0, "交互建议": 0, "新需求": 0, "Bug": 0}
        by_rating: Dict[str, int] = {"up": 0, "down": 0}
        for it in items:
            ft = it.get("feedback_type")
            if ft in by_type:
                by_type[ft] += 1
            rt = it.get("rating")
            if rt in by_rating:
                by_rating[rt] += 1

        filtered = items
        if feedback_type:
            ft_norm = FEEDBACK_TYPE_MAP.get(feedback_type, FEEDBACK_TYPE_MAP.get(feedback_type.lower(), feedback_type))
            filtered = [it for it in filtered if it.get("feedback_type") == ft_norm]
        if step:
            filtered = [it for it in filtered if it.get("step") == step]

        filtered.reverse()  # newest-first
        return {
            "total": len(items),
            "filtered_count": len(filtered),
            "by_type": by_type,
            "by_rating": by_rating,
            "items": filtered[: max(1, int(limit))],
        }

    def export_feedback_csv(self) -> str:
        """Export feedback_log.jsonl as UTF-8-with-BOM CSV with formula-injection neutralization."""
        data = self.list_feedback(limit=10000)
        items = list(reversed(data["items"]))  # chronological in CSV
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([
            "id", "timestamp", "author", "feedback_type", "rating",
            "step", "well", "job_id", "message",
            "measure_params_json", "metric_snapshot_json",
        ])
        for it in items:
            mp_json = json.dumps(it.get("measure_params") or {}, ensure_ascii=False)
            ms_json = json.dumps(it.get("metric_snapshot") or {}, ensure_ascii=False)
            writer.writerow([
                _neutralize_csv_cell(it.get("id")),
                _neutralize_csv_cell(it.get("timestamp")),
                _neutralize_csv_cell(it.get("author")),
                _neutralize_csv_cell(it.get("feedback_type")),
                _neutralize_csv_cell(it.get("rating") or ""),
                _neutralize_csv_cell(it.get("step")),
                _neutralize_csv_cell(it.get("well") or ""),
                _neutralize_csv_cell(it.get("job_id") or ""),
                _neutralize_csv_cell(it.get("message")),
                _neutralize_csv_cell(mp_json),
                _neutralize_csv_cell(ms_json),
            ])
        return "\ufeff" + out.getvalue()

    # ------------------------------------------------------------------
    # Deterministic Offline Sample Fallbacks (when runs/ is absent)
    # ------------------------------------------------------------------

    def _offline_sample_overview(self, scenario: str = "bhp_1y") -> Dict[str, Any]:
        sc = str(scenario or "bhp_1y").strip().lower()
        is_bhp = sc in ("bhp_1y", "opt1_bhp", "bhp")
        dates = [
            "2026-01-03", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01",
            "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01", "2026-12-01", "2027-01-01",
        ]
        obs_oil = [28400, 28250, 28110, 27990, 27920, 27860, 27810, 27760, 27720, 27690, 27650, 27610, 27580]
        sim_oil = [32100, 32600, 33200, 33500, 33700, 33800, 33750, 33680, 33610, 33540, 33490, 33430, 33380] if is_bhp else [28350, 28190, 28060, 27940, 27870, 27810, 27760, 27710, 27670, 27640, 27600, 27560, 27530]
        uncal_oil = [44100, 44800, 45200, 45500, 45600, 45500, 45400, 45200, 45000, 44900, 44700, 44600, 44500] if is_bhp else []
        obs_wct = [7.8, 7.9, 8.0, 8.0, 8.1, 8.2, 8.2, 8.3, 8.4, 8.4, 8.5, 8.5, 8.6]
        sim_wct = [5.6, 6.2, 6.8, 7.3, 7.7, 8.0, 8.3, 8.5, 8.7, 8.9, 9.1, 9.2, 9.4] if is_bhp else [7.9, 8.0, 8.1, 8.1, 8.2, 8.3, 8.3, 8.4, 8.5, 8.5, 8.6, 8.6, 8.7]
        uncal_wct = [10.4, 10.6, 10.8, 10.9, 11.0, 11.1, 11.2, 11.3, 11.3, 11.4, 11.4, 11.5, 11.5] if is_bhp else []

        sample_wells = [
            {"well": "PRD_02", "group": "CORE_PRD", "role": "PRD", "is_core": True, "i_loc": 43, "j_loc": 23, "existing_k_range": [47, 49], "obs_oil_bopd": 715.29, "sim_oil_bopd": 713.31, "oil_rel_mae_pct": 3.71, "obs_water_bwpd": 0.0, "sim_water_bwpd": 0.77, "wct_mae_pp": 0.11, "obs_inj_bwpd": None, "sim_inj_bwpd": None, "bhp_mae_psi": 0.0, "wpimult": 0.2848 if is_bhp else None, "uncal_oil_rel_mae_pct": 54.2 if is_bhp else None, "uncal_wct_mae_pp": 0.2 if is_bhp else None, "is_outlier": False},
            {"well": "PRD_09", "group": "CORE_PRD", "role": "PRD", "is_core": True, "i_loc": 26, "j_loc": 22, "existing_k_range": [40, 40], "obs_oil_bopd": 2000.0, "sim_oil_bopd": 2109.59, "oil_rel_mae_pct": 10.0, "obs_water_bwpd": 0.0, "sim_water_bwpd": 0.67, "wct_mae_pp": 0.03, "obs_inj_bwpd": None, "sim_inj_bwpd": None, "bhp_mae_psi": 0.0, "wpimult": 1.1184 if is_bhp else None, "uncal_oil_rel_mae_pct": 18.5 if is_bhp else None, "uncal_wct_mae_pp": 0.1 if is_bhp else None, "is_outlier": False},
            {"well": "PRD_06", "group": "CORE_PRD", "role": "PRD", "is_core": True, "i_loc": 13, "j_loc": 9, "existing_k_range": [21, 24], "obs_oil_bopd": 1000.0, "sim_oil_bopd": 627.66, "oil_rel_mae_pct": 37.23, "obs_water_bwpd": 343.41, "sim_water_bwpd": 763.81, "wct_mae_pp": 29.33, "obs_inj_bwpd": None, "sim_inj_bwpd": None, "bhp_mae_psi": 0.0, "wpimult": 0.1905 if is_bhp else None, "uncal_oil_rel_mae_pct": 72.1 if is_bhp else None, "uncal_wct_mae_pp": 31.0 if is_bhp else None, "is_outlier": True},
            {"well": "INJ_01", "group": "CORE_INJ", "role": "INJ", "is_core": True, "i_loc": 3, "j_loc": 10, "existing_k_range": [19, 34], "obs_oil_bopd": None, "sim_oil_bopd": None, "oil_rel_mae_pct": None, "obs_water_bwpd": None, "sim_water_bwpd": None, "wct_mae_pp": None, "obs_inj_bwpd": 3990.3, "sim_inj_bwpd": 3990.3, "bhp_mae_psi": 289.28, "wpimult": None, "uncal_oil_rel_mae_pct": None, "uncal_wct_mae_pp": None, "is_outlier": False},
        ]
        return {
            "data_source": "offline_sample",
            "scenario_key": sc,
            "scenario": {
                "label": sc,
                "prod_control": "bhp" if is_bhp else "lrat",
                "sector_dimens": [69, 26, 51],
                "coarsen_ijk": [2, 2, 2],
                "n_active": 41166,
                "eval_window": [dates[0], dates[-1]],
                "n_eval_steps": len(dates),
            },
            "sector_totals": {
                "obs_oil_mean_stbd": 27940.03,
                "sim_oil_mean_stbd": 33581.44 if is_bhp else 27840.0,
                "oil_rel_mae_pct": 20.52 if is_bhp else 0.94,
                "wct_mae_pp": 1.02 if is_bhp else 0.82,
                "obs_water_mean_stbd": 2311.93,
                "sim_water_mean_stbd": 2474.77 if is_bhp else 2350.0,
            },
            "injector_totals": {"obs_inj_mean_bwpd": 30886.9, "sim_inj_mean_bwpd": 30886.9, "inj_mae_bwpd": 0.0, "inj_rel_mae_pct": 0.0},
            "cross_scenario": {"obs_delta_oil_stbd": 5453.0, "sim_delta_oil_stbd": 4941.29, "oil_direction_match": True, "water_direction_match": True},
            "calibration_comparison": (
                {
                    "uncal_oil_rel_mae_pct": 61.82,
                    "cal_oil_rel_mae_pct": 20.52,
                    "uncal_wct_mae_pp": 3.06,
                    "cal_wct_mae_pp": 1.02,
                    "wpimult_multipliers": {"PRD_02": 0.2848, "PRD_09": 1.1184, "PRD_06": 0.1905},
                }
                if is_bhp
                else None
            ),
            "curves": {
                "dates": dates,
                "obs_oil_bopd": obs_oil,
                "sim_oil_bopd": sim_oil,
                "uncal_oil_bopd": uncal_oil,
                "obs_wct_pct": obs_wct,
                "sim_wct_pct": sim_wct,
                "uncal_wct_pct": uncal_wct,
            },
            "wells": sample_wells,
            "outlier_wells": [w for w in sample_wells if w["is_outlier"]],
        }

    def _offline_sample_measure_wells(self) -> Dict[str, Any]:
        return {
            "data_source": "offline_sample",
            "sector_dimens": [69, 26, 51],
            "sim_window": ["2026-01-02", "2027-01-01"],
            "wells": [
                {
                    "well": "PRD_02",
                    "role": "PRD",
                    "oil_bopd": 713.31,
                    "water_bwpd": 0.77,
                    "wct_pct": 0.11,
                    "inj_bwpd": 0.0,
                    "default_cell": {"i_loc": 43, "j_loc": 23, "k_loc": 46},
                    "existing_cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 47}, {"i_loc": 43, "j_loc": 23, "k_loc": 48}],
                    "measure_defaults": {
                        "perforation": {"well": "PRD_02", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}], "target_month": None},
                        "water_shutoff": {"well": "PRD_02", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 49}], "target_month": None},
                        "sidetrack": {"original_well": "PRD_02", "sidetrack_well": "ST_P0174", "cells": [{"i_loc": 44, "j_loc": 23, "k_loc": 46}], "shut_original": True, "bhp_psi": 2700.0, "control_mode": "BHP", "target_month": None},
                        "acidizing": {"well": "PRD_02", "track": "A1", "pi_multiplier": 1.80, "target_month": None},
                        "injection_adjust": {"adjustments": [{"well": "INJ_01", "rate_bwpd": 4500.0, "bhp_psi": 7200.0}], "target_month": None},
                        "new_well": {"well": "PNEW01", "role": "PRD", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}], "bhp_psi": 2600.0, "control_mode": "BHP", "rate_stbd": 2500.0, "target_month": None},
                    },
                },
                {
                    "well": "INJ_01",
                    "role": "INJ",
                    "oil_bopd": 0.0,
                    "water_bwpd": 0.0,
                    "wct_pct": 0.0,
                    "inj_bwpd": 3990.3,
                    "default_cell": {"i_loc": 3, "j_loc": 10, "k_loc": 31},
                    "existing_cells": [{"i_loc": 3, "j_loc": 10, "k_loc": 31}],
                    "measure_defaults": {
                        "perforation": {"well": "INJ_01", "cells": [{"i_loc": 3, "j_loc": 10, "k_loc": 30}], "target_month": None},
                        "water_shutoff": {"well": "INJ_01", "cells": [{"i_loc": 3, "j_loc": 10, "k_loc": 31}], "target_month": None},
                        "sidetrack": {"original_well": "INJ_01", "sidetrack_well": "ST_W0166", "cells": [{"i_loc": 4, "j_loc": 10, "k_loc": 31}], "shut_original": True, "bhp_psi": 2700.0, "control_mode": "BHP", "target_month": None},
                        "acidizing": {"well": "INJ_01", "track": "A1", "pi_multiplier": 1.80, "target_month": None},
                        "injection_adjust": {"adjustments": [{"well": "INJ_01", "rate_bwpd": 4500.0, "bhp_psi": 7200.0}], "target_month": None},
                        "new_well": {"well": "PNEW01", "role": "PRD", "cells": [{"i_loc": 43, "j_loc": 23, "k_loc": 46}], "bhp_psi": 2600.0, "control_mode": "BHP", "rate_stbd": 2500.0, "target_month": None},
                    },
                },
            ],
        }

    def _synthesize_offline_measure_result(self, norm_type: str, params: Dict[str, Any], cache_key: str) -> Dict[str, Any]:
        days = np.arange(0, 366, dtype=np.float64)
        base_sw_oil = np.where(days == 0, 0.0, 750.0 * np.exp(-0.0004 * days))
        base_sw_wat = np.where(days == 0, 0.0, 45.0 + 0.08 * days)
        base_sw_inj = np.zeros_like(days)
        case_sw_inj = np.zeros_like(days)

        if norm_type == "reperf":
            case_sw_oil = base_sw_oil * 1.32
            case_sw_wat = base_sw_wat * 1.05
        elif norm_type == "water_shutoff":
            case_sw_oil = base_sw_oil * 0.96
            case_sw_wat = base_sw_wat * 0.35
        elif norm_type == "acidizing":
            mult = max(0.5, min(3.0, float(params.get("pi_multiplier", 1.80))))
            gain = 1.0 + 0.32 * (mult - 1.0)
            case_sw_oil = base_sw_oil * gain
            case_sw_wat = base_sw_wat * (1.0 + 0.12 * (mult - 1.0))
        elif norm_type == "sidetrack":
            case_sw_oil = np.where(days < 20, 0.0, base_sw_oil * 1.45)
            case_sw_wat = np.where(days < 20, 0.0, base_sw_wat * 0.70)
        elif norm_type == "new_well":
            base_sw_oil = np.zeros_like(days)
            base_sw_wat = np.zeros_like(days)
            if str(params.get("role") or "PRD").upper() == "INJ":
                case_sw_oil = np.zeros_like(days)
                case_sw_wat = np.zeros_like(days)
                case_sw_inj = np.where(days == 0, 0.0, float(params.get("rate_stbd", 2500.0)))
            else:
                case_sw_oil = np.where(days == 0, 0.0, 1100.0 * np.exp(-0.0005 * days))
                case_sw_wat = np.where(days == 0, 0.0, 30.0 + 0.05 * days)
        else:  # injection_adjust
            base_sw_oil = np.zeros_like(days)
            case_sw_oil = np.zeros_like(days)
            base_sw_wat = np.zeros_like(days)
            case_sw_wat = np.zeros_like(days)
            base_sw_inj = np.where(days == 0, 0.0, 3990.0)
            adjs = params.get("adjustments") or []
            tgt_r = float(adjs[0].get("rate_bwpd", 4500.0)) if adjs else 4500.0
            case_sw_inj = np.where(days == 0, 0.0, tgt_r)

        sec_base_oil = np.where(days == 0, 0.0, 45800.0 - 2.0 * days)
        sec_case_oil = sec_base_oil + (case_sw_oil - base_sw_oil) + (0.08 * (case_sw_inj - base_sw_inj))
        sec_base_wat = np.where(days == 0, 0.0, 5200.0 + 1.2 * days)
        sec_case_wat = sec_base_wat + (case_sw_wat - base_sw_wat) + (0.02 * (case_sw_inj - base_sw_inj))
        sec_base_inj = np.where(days == 0, 0.0, 30700.0)
        sec_case_inj = sec_base_inj + (case_sw_inj - base_sw_inj)

        sw_bwct = 100.0 * np.where(base_sw_oil + base_sw_wat > 1.0, base_sw_wat / np.maximum(base_sw_oil + base_sw_wat, 1e-6), 0.0)
        sw_cwct = 100.0 * np.where(case_sw_oil + case_sw_wat > 1.0, case_sw_wat / np.maximum(case_sw_oil + case_sw_wat, 1e-6), 0.0)
        sec_bwct = 100.0 * np.where(sec_base_oil + sec_base_wat > 1.0, sec_base_wat / np.maximum(sec_base_oil + sec_base_wat, 1e-6), 0.0)
        sec_cwct = 100.0 * np.where(sec_case_oil + sec_case_wat > 1.0, sec_case_wat / np.maximum(sec_case_oil + sec_case_wat, 1e-6), 0.0)

        days_int = [int(d) for d in days]
        curves = {
            "days": days_int,
            "single_well": {
                "label": self._primary_well_label(norm_type, params),
                "days": days_int,
                "base_oil_bopd": [round(float(x), 2) for x in base_sw_oil],
                "case_oil_bopd": [round(float(x), 2) for x in case_sw_oil],
                "base_wct_pct": [round(float(x), 3) for x in sw_bwct],
                "case_wct_pct": [round(float(x), 3) for x in sw_cwct],
                "cum_delta_oil_bbl": [round(float(x), 1) for x in self._cum_trapezoid(case_sw_oil - base_sw_oil)],
                "base_inj_bwpd": [round(float(x), 2) for x in base_sw_inj],
                "case_inj_bwpd": [round(float(x), 2) for x in case_sw_inj],
            },
            "sector_total": {
                "label": "核心扇区汇总 (离线样例)",
                "days": days_int,
                "base_oil_bopd": [round(float(x), 2) for x in sec_base_oil],
                "case_oil_bopd": [round(float(x), 2) for x in sec_case_oil],
                "base_wct_pct": [round(float(x), 3) for x in sec_bwct],
                "case_wct_pct": [round(float(x), 3) for x in sec_cwct],
                "cum_delta_oil_bbl": [round(float(x), 1) for x in self._cum_trapezoid(sec_case_oil - sec_base_oil)],
                "base_inj_bwpd": [round(float(x), 2) for x in sec_base_inj],
                "case_inj_bwpd": [round(float(x), 2) for x in sec_case_inj],
            },
        }
        kpis = {
            "single_well": self._compute_window_kpis(base_sw_oil, case_sw_oil, base_sw_wat, case_sw_wat, base_sw_inj, case_sw_inj),
            "sector_total": self._compute_window_kpis(sec_base_oil, sec_case_oil, sec_base_wat, sec_case_wat, sec_base_inj, sec_case_inj),
        }
        return {
            "status": "DONE",
            "data_source": "offline_sample",
            "cache_key": cache_key,
            "measure_type": _public_measure_type(norm_type),
            "normalized_type": norm_type,
            "well": self._primary_well_label(norm_type, params),
            "target_month": params.get("target_month"),
            "params": params,
            "created_at": dt.datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": 0.05,
            "kpis": kpis,
            "curves": curves,
        }

    def _offline_sample_optimization(self) -> Dict[str, Any]:
        spec = default_sector_demo_joint_spec(self.sector_dir)
        evals = [
            {"eval_id": "eval_000", "stage": "baseline", "tag": "baseline", "status": "DONE", "feasible": True, "sim_sec": 0.0, "group_mults": {"inj_north_mult": 1.0, "inj_central_mult": 1.0, "inj_south_mult": 1.0}, "selected_measures": [], "delta_oil_bopd": 0.0, "delta_oil_cum_bbl": 0.0, "delta_water_bwpd": 0.0, "delta_inj_bwpd": 0.0, "sector_wct_pct": 10.538, "score": 0.0},
            {"eval_id": "eval_009", "stage": "stage2_refine", "tag": "surr_max_oil", "role_tag": "最大增油推荐", "status": "DONE", "feasible": True, "sim_sec": 15.4, "group_mults": {"inj_north_mult": 1.3172, "inj_central_mult": 1.0497, "inj_south_mult": 0.7128}, "selected_measures": ["reperf_PRD_09", "shutoff_PRD_06_wet"], "delta_oil_bopd": 1452.24, "delta_oil_cum_bbl": 530070.5, "delta_water_bwpd": -933.47, "delta_inj_bwpd": 2499.63, "sector_wct_pct": 8.625, "score": 1778.95},
            {"eval_id": "eval_011", "stage": "stage2_refine", "tag": "surr_water_saver", "role_tag": "控水稳油推荐", "status": "DONE", "feasible": True, "sim_sec": 19.9, "group_mults": {"inj_north_mult": 1.3003, "inj_central_mult": 0.9956, "inj_south_mult": 0.9082}, "selected_measures": ["reperf_PRD_04", "shutoff_PRD_06_wet", "shutoff_PRD_10_bot"], "delta_oil_bopd": 873.17, "delta_oil_cum_bbl": 318709.2, "delta_water_bwpd": -2143.28, "delta_inj_bwpd": 2903.18, "sector_wct_pct": 6.508, "score": 1623.32},
            {"eval_id": "eval_003", "stage": "stage1_explore", "tag": "anchor_joint", "role_tag": "备选优胜方案", "status": "DONE", "feasible": True, "sim_sec": 17.6, "group_mults": {"inj_north_mult": 1.18, "inj_central_mult": 1.05, "inj_south_mult": 0.8}, "selected_measures": ["reperf_PRD_02", "reperf_PRD_09", "shutoff_PRD_06_wet"], "delta_oil_bopd": 1389.68, "delta_oil_cum_bbl": 507234.1, "delta_water_bwpd": -825.78, "delta_inj_bwpd": 1529.07, "sector_wct_pct": 8.825, "score": 1678.7},
        ]
        return {
            "data_source": "offline_sample",
            "run_id": "opt_offline_sample",
            "created_at": "2026-12-24T20:15:11",
            "wall_elapsed_sec": 266.85,
            "spec": spec,
            "baseline_kpis": {"max_time_days": 365.0, "windows": {"d365": {"oil_bopd": 45746.4, "water_bwpd": 5388.42, "inj_bwpd": 30718.12, "wct_pct": 10.538}}},
            "surrogate_meta": {"n_train": 9, "oil_train_r2": 0.9782, "water_train_r2": 0.9964},
            "n_evaluations": len(evals),
            "n_done": len(evals),
            "n_feasible": len(evals),
            "pareto_eval_ids": ["eval_009", "eval_011"],
            "top3_finalists": evals[1:],
            "evaluations": evals,
            "opt_results_json": "offline_sample",
        }
