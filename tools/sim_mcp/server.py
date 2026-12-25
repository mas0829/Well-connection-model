#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Official MCP Server (FastMCP) + Persistent Python 3.7 Resident Cache Bridge.

Intended runtime: Python 3.11+ with `mcp` (FastMCP), `pydantic`, `pyyaml`, `openai`
(e.g. python),
automatically spawning the strictly Python 3.7.0 persistent worker daemon
(python -B -u worker_py37.py) that keeps INTERSECT indexes
(.SMSPEC, open .h5 handle, grid_index.npz, *_IX.ixf, .UNALN byte spans, .INIT
catalogs, and layer-slice LRUs) resident in RAM across tool calls.
"""

from contextlib import asynccontextmanager
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Sequence

from mcp.server.fastmcp import FastMCP

SIM_MCP_DIR = Path(__file__).resolve().parent
if str(SIM_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_MCP_DIR))

from deck_editor import ALLOWED_TEMPLATES, apply_whitelist_deck_edit  # noqa: E402
from llm_gateway import ModelGateway  # noqa: E402
from trace_logger import DEFAULT_TRACES_DIR, TraceLogger  # noqa: E402


DEFAULT_WORKER_PYTHON = os.environ.get("SIM_MCP_WORKER_PYTHON", sys.executable)
WORKER_SCRIPT = SIM_MCP_DIR / "worker_py37.py"
DEFAULT_RUNTIME_DIR = SIM_MCP_DIR / "runtime"


class PersistentWorkerClient:
    """Thread-safe JSON-RPC client over stdin/stdout to the resident Py3.7 worker."""

    def __init__(
        self,
        worker_python: str = DEFAULT_WORKER_PYTHON,
        worker_script: Path = WORKER_SCRIPT,
        runtime_dir: Path = DEFAULT_RUNTIME_DIR,
        max_cases: int = 4,
    ) -> None:
        self.worker_python = str(worker_python)
        self.worker_script = Path(worker_script)
        self.runtime_dir = Path(runtime_dir)
        self.max_cases = int(max_cases)
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._req_id = 0

    def start(self) -> None:
        with self._lock:
            self._ensure_started_locked()

    def _ensure_started_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [
            self.worker_python,
            "-B",
            "-u",
            str(self.worker_script),
            "--runtime-dir",
            str(self.runtime_dir),
            "--max-cases",
            str(self.max_cases),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            self._ensure_started_locked()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._req_id += 1
            req = {"id": self._req_id, "method": method, "params": params or {}}
            line = json.dumps(req, ensure_ascii=True) + "\n"
            try:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
                raw_resp = self._proc.stdout.readline()
            except BrokenPipeError:
                raw_resp = ""

            if not raw_resp:
                stderr_txt = ""
                if self._proc.stderr is not None and self._proc.poll() is not None:
                    stderr_txt = self._proc.stderr.read()
                self._proc = None
                raise RuntimeError("Resident Py3.7 worker exited unexpectedly: {}".format(stderr_txt.strip()))

            resp = json.loads(raw_resp)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error") or "Worker error")
            return resp["result"]

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is None:
                return
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"id": 0, "method": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=3.0)
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass


class SimMcpRuntime:
    """Cohesive runtime combining resident Py3.7 worker, safe deck editor, trace ledger, and LLM gateway."""

    def __init__(
        self,
        worker_python: str = DEFAULT_WORKER_PYTHON,
        runtime_dir: Path = DEFAULT_RUNTIME_DIR,
        traces_dir: Path = DEFAULT_TRACES_DIR,
        run_id: Optional[str] = None,
        llm_profile: Optional[str] = None,
    ) -> None:
        self.worker_python = worker_python
        self.runtime_dir = Path(runtime_dir)
        self.worker = PersistentWorkerClient(worker_python=worker_python, runtime_dir=runtime_dir)
        self.trace = TraceLogger(traces_dir=traces_dir, run_id=run_id)
        self.gateway = ModelGateway(active_profile=llm_profile)

    def start(self) -> None:
        self.worker.start()

    def close(self) -> None:
        self.worker.close()

    def _traced_worker_call(
        self,
        actor: str,
        method: str,
        params: Dict[str, Any],
        summary_fn: Any,
        artifact_keys: Sequence[str] = (),
        guardrail_fn: Any = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        try:
            res = self.worker.call(method, params)
            dur = round((time.time() - t0) * 1000.0, 2)
            arts = [str(res[k]) for k in artifact_keys if res.get(k)]
            if isinstance(res.get("layers"), list):
                for ly in res["layers"]:
                    if ly.get("csv_path"):
                        arts.append(str(ly["csv_path"]))
                    if ly.get("npz_path"):
                        arts.append(str(ly["npz_path"]))
            pg = guardrail_fn(res) if guardrail_fn else None
            self.trace.log_event(
                actor=actor,
                params=params,
                status="OK",
                duration_ms=res.get("elapsed_ms", dur),
                cache_hit=res.get("cache_hit") if "cache_hit" in res else res.get("index_cache_hit"),
                physics_guardrail=pg,
                artifacts=arts,
                summary=summary_fn(res),
            )
            return res
        except Exception as exc:
            dur = round((time.time() - t0) * 1000.0, 2)
            self.trace.log_event(
                actor=actor,
                params=params,
                status="ERROR",
                duration_ms=dur,
                error=str(exc),
                summary=str(exc)[:180],
            )
            raise

    def case_load(
        self,
        case_dir: str,
        stem: Optional[str] = None,
        case_id: Optional[str] = None,
        preload_indexes: Optional[List[str]] = None,
        grid_index_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._traced_worker_call(
            actor="mcp:case_load",
            method="case_load",
            params={
                "case_dir": case_dir,
                "stem": stem,
                "case_id": case_id,
                "preload_indexes": preload_indexes,
                "grid_index_path": grid_index_path,
            },
            summary_fn=lambda r: "Loaded case {} (stem={}, reused={})".format(
                r.get("case_id"), r.get("stem"), r.get("session_reused")
            ),
        )

    def case_cache_status(self, case_id: Optional[str] = None) -> Dict[str, Any]:
        return self.worker.call("cache_status", {"case_id": case_id})

    def summary_query(
        self,
        case_id: Optional[str] = None,
        entities: Optional[List[str]] = None,
        keywords: Optional[List[str]] = None,
        date_range: Optional[List[str]] = None,
        aggregate: str = "raw",
        start_date_for_window: Optional[str] = None,
        export_csv: bool = True,
        preview_limit: int = 40,
    ) -> Dict[str, Any]:
        return self._traced_worker_call(
            actor="mcp:summary_query",
            method="summary_query",
            params={
                "case_id": case_id,
                "entities": entities,
                "keywords": keywords,
                "date_range": date_range,
                "aggregate": aggregate,
                "start_date_for_window": start_date_for_window,
                "export_csv": export_csv,
                "preview_limit": preview_limit,
            },
            summary_fn=lambda r: "Summary {} rows={} vecs={} agg={}".format(
                r.get("stem"), r.get("rows_count"), r.get("matched_vectors"), r.get("aggregate")
            ),
            artifact_keys=("exported_csv",),
        )

    def well_cells_query(
        self,
        wells: List[str],
        case_id: Optional[str] = None,
        steps: Optional[List[str]] = None,
        source_mode: str = "init_plus_x",
        cutoff_date: Optional[str] = None,
        export_csv: bool = True,
        preview_limit: int = 40,
    ) -> Dict[str, Any]:
        return self._traced_worker_call(
            actor="mcp:well_cells_query",
            method="well_cells_query",
            params={
                "case_id": case_id,
                "wells": wells,
                "steps": steps,
                "source_mode": source_mode,
                "cutoff_date": cutoff_date,
                "export_csv": export_csv,
                "preview_limit": preview_limit,
            },
            summary_fn=lambda r: "Well cells {} mode={} cells={} rows={}".format(
                r.get("wells_queried"), r.get("mode"), r.get("unique_cells"), r.get("rows_returned")
            ),
            artifact_keys=("exported_csv",),
        )

    def layer_slice_extract(
        self,
        k_layers: List[int],
        case_id: Optional[str] = None,
        step_id: Optional[str] = None,
        mode: str = "init_plus_x",
    ) -> Dict[str, Any]:
        return self._traced_worker_call(
            actor="mcp:layer_slice_extract",
            method="layer_slice_extract",
            params={
                "case_id": case_id,
                "k_layers": k_layers,
                "step_id": step_id,
                "mode": mode,
            },
            summary_fn=lambda r: "Layer slices mode={} layers={}".format(
                r.get("mode"), [x.get("k") for x in (r.get("layers") or [])]
            ),
            guardrail_fn=lambda r: {
                "passed": all(c.get("passed", True) for c in (r.get("conservation_checks") or [])),
                "checks": r.get("conservation_checks"),
            },
        )

    def unaln_split_query(
        self,
        case_id: Optional[str] = None,
        date_iso: Optional[str] = None,
        pattern_set: Optional[str] = None,
        injectors: Optional[List[str]] = None,
        producers: Optional[List[str]] = None,
        min_flow: float = 0.0,
        export_matrix: bool = False,
        unaln_path: Optional[str] = None,
        preview_limit: int = 30,
    ) -> Dict[str, Any]:
        return self._traced_worker_call(
            actor="mcp:unaln_split_query",
            method="unaln_split_query",
            params={
                "case_id": case_id,
                "date_iso": date_iso,
                "pattern_set": pattern_set,
                "injectors": injectors,
                "producers": producers,
                "min_flow": min_flow,
                "export_matrix": export_matrix,
                "unaln_path": unaln_path,
                "preview_limit": preview_limit,
            },
            summary_fn=lambda r: "UNALN {} date={} pairs={}".format(
                r.get("pattern_set"), r.get("date"), r.get("pairs_count")
            ),
            artifact_keys=("pairs_csv", "matrix_csv"),
        )

    def afi_manifest_inspect(
        self,
        case_id: Optional[str] = None,
        afi_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._traced_worker_call(
            actor="mcp:afi_manifest_inspect",
            method="afi_manifest_inspect",
            params={"case_id": case_id, "afi_path": afi_path},
            summary_fn=lambda r: "AFI manifest {} sims={}".format(
                Path(r.get("afi_path", "")).name, len(r.get("simulations") or [])
            ),
        )

    def verify_4fold_run(
        self,
        outputs_dir: Optional[str] = None,
        case_id: Optional[str] = None,
        case_dir: Optional[str] = None,
        small_dir: Optional[str] = None,
        stem: Optional[str] = None,
        write_report_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._traced_worker_call(
            actor="mcp:verify_4fold_run",
            method="verify_4fold_run",
            params={
                "outputs_dir": outputs_dir,
                "case_id": case_id,
                "case_dir": case_dir,
                "small_dir": small_dir,
                "stem": stem,
                "write_report_dir": write_report_dir,
            },
            summary_fn=lambda r: "4-Fold Verification {} status={}".format(
                r.get("stem"), r.get("overall_status")
            ),
            artifact_keys=("report_json", "report_md"),
            guardrail_fn=lambda r: {
                "passed": bool(r.get("all_passed")),
                "overall_status": r.get("overall_status"),
            },
        )

    def deck_edit_apply(
        self,
        template_type: str,
        params: Dict[str, Any],
        source_path: Optional[str] = None,
        target_path: Optional[str] = None,
        case_id: Optional[str] = None,
        dry_run: bool = True,
        allow_in_place: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        known_wells: Optional[List[str]] = None
        try:
            wres = self.worker.call("list_known_wells", {"case_id": case_id, "limit": 10000})
            known_wells = wres.get("wells")
        except Exception:
            known_wells = None

        try:
            res = apply_whitelist_deck_edit(
                template_type=template_type,
                params=params,
                source_path=source_path,
                target_path=target_path,
                dry_run=dry_run,
                allow_in_place=allow_in_place,
                known_wells=known_wells,
                diff_output_dir=self.trace.diffs_dir,
            )
            dur = round((time.time() - t0) * 1000.0, 2)
            self.trace.log_event(
                actor="mcp:deck_edit_apply",
                params={"template_type": template_type, "source_path": source_path, "target_path": res.get("target_path"), "dry_run": dry_run},
                status="OK" if res["precheck_passed"] else "WARN",
                duration_ms=dur,
                diff_path=res.get("diff_path"),
                physics_guardrail={"passed": res["precheck_passed"], "errors": res["precheck_errors"]},
                artifacts=[res["target_path"]] if res.get("written") else [],
                summary="Deck edit {} dry_run={} precheck={} target={}".format(
                    template_type, dry_run, res["precheck_passed"], Path(res["target_path"]).name
                ),
            )
            return res
        except Exception as exc:
            dur = round((time.time() - t0) * 1000.0, 2)
            self.trace.log_event(
                actor="mcp:deck_edit_apply",
                params={"template_type": template_type, "source_path": source_path, "dry_run": dry_run},
                status="ERROR",
                duration_ms=dur,
                error=str(exc),
                summary=str(exc)[:180],
            )
            raise

    def trace_status(self, run_id: Optional[str] = None) -> Dict[str, Any]:
        return self.trace.status_summary(run_id)

    def trace_export_report(self, run_id: Optional[str] = None) -> Dict[str, Any]:
        return self.trace.export_report(run_id)

    def llm_gateway_status(self, profile: Optional[str] = None) -> Dict[str, Any]:
        return self.gateway.status(profile)

    def sector_measure_patch(
        self,
        sector_dir: str,
        measure_type: str,
        params: Dict[str, Any],
        dry_run: bool = True,
        mode: str = "replace",
        measure_id: Optional[str] = None,
        remove_measure_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply (replace or append) a Phase 2/3 whitelist 3D measure patch with grid validation & persistent overrides."""
        t0 = time.time()
        sb_dir = str((SIM_MCP_DIR.parent / "sector_builder").resolve())
        if sb_dir not in sys.path:
            sys.path.insert(0, sb_dir)
        import measure_templates as mt

        try:
            res = mt.apply_sector_measure_patch(
                sector_dir=sector_dir,
                measure_type=measure_type,
                params=params,
                dry_run=dry_run,
                mode=mode,
                measure_id=measure_id,
                remove_measure_id=remove_measure_id,
            )
            dur = round((time.time() - t0) * 1000.0, 2)
            self.trace.log_event(
                actor="mcp:sector_measure_patch",
                params={"sector_dir": sector_dir, "measure_type": measure_type, "mode": mode, "dry_run": dry_run},
                status="OK" if res["precheck_passed"] else "WARN",
                duration_ms=dur,
                physics_guardrail={"passed": res["precheck_passed"], "errors": res["precheck_errors"], "grid_validated": res.get("grid_validated")},
                human_gate={"required": True, "status": "PREVIEW_DRY_RUN" if dry_run else "EXPLICIT_WRITE_APPROVED"},
                artifacts=[res["patch_path"]] if res.get("written") else [],
                summary="Sector measure {} mode={} dry_run={} precheck={} active={}".format(
                    measure_type, mode, dry_run, res["precheck_passed"], res.get("active_measure_ids")
                ),
            )
            return res
        except Exception as exc:
            dur = round((time.time() - t0) * 1000.0, 2)
            self.trace.log_event(
                actor="mcp:sector_measure_patch",
                params={"sector_dir": sector_dir, "measure_type": measure_type, "dry_run": dry_run},
                status="ERROR",
                duration_ms=dur,
                error=str(exc),
                summary=str(exc)[:180],
            )
            raise

    def sector_build_sector_demo(
        self,
        out_dir: str,
        stem: Optional[str] = None,
        scenario_label: str = "opt1",
        coarsen_ijk: str = "2,2,2",
        prod_control: str = "lrat",
        end_date_iso: str = "2031-12-01",
    ) -> Dict[str, Any]:
        """Slice SECTOR_DEMO 3D corner-point black-oil sector from INTERSECT via Py3.7 slice_sector.py."""
        t0 = time.time()
        script_p = (SIM_MCP_DIR.parent / "sector_builder" / "slice_sector.py").resolve()
        cmd = [
            self.worker_python, "-B", str(script_p),
            "--out-dir", str(out_dir),
            "--label", str(scenario_label),
            "--coarsen", str(coarsen_ijk),
            "--prod-control", str(prod_control),
            "--end-date", str(end_date_iso),
        ]
        if stem:
            cmd.extend(["--stem", str(stem)])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        dur = round((time.time() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace")[-400:]
            self.trace.log_event(
                actor="mcp:sector_build_sector_demo",
                params={"out_dir": out_dir, "coarsen_ijk": coarsen_ijk, "prod_control": prod_control},
                status="ERROR",
                duration_ms=dur,
                error=err,
                summary="sector_build_sector_demo failed",
            )
            raise RuntimeError("sector_build_sector_demo failed: {}".format(err))
        res = json.loads(proc.stdout.decode("utf-8", errors="replace"))
        self.trace.log_event(
            actor="mcp:sector_build_sector_demo",
            params={"out_dir": out_dir, "coarsen_ijk": coarsen_ijk, "prod_control": prod_control},
            status="OK",
            duration_ms=dur,
            artifacts=[res.get("data_path", "")],
            summary="Built 3D sector {} dims={} active={}".format(
                scenario_label, res.get("sector_dimens"), res.get("n_active")
            ),
        )
        return res

    def sector_run_opm(
        self,
        data_path: str,
        output_dir: Optional[str] = None,
        n_procs: int = 8,
        threads_per_process: int = 2,
        timeout_sec: int = 600,
    ) -> Dict[str, Any]:
        """Run OPM Flow in WSL2 on a 3D sector .DATA deck and return convergence diagnostics."""
        t0 = time.time()
        script_p = (SIM_MCP_DIR.parent / "sector_builder" / "opm_adapter.py").resolve()
        cmd = [
            self.worker_python, "-B", str(script_p),
            "--data", str(data_path),
            "--np", str(int(n_procs)),
            "--threads", str(int(threads_per_process)),
            "--timeout", str(int(timeout_sec)),
        ]
        if output_dir:
            cmd.extend(["--out-dir", str(output_dir)])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=int(timeout_sec) + 30)
        dur = round((time.time() - t0) * 1000.0, 2)
        out_txt = proc.stdout.decode("utf-8", errors="replace").strip()
        if not out_txt:
            err = proc.stderr.decode("utf-8", errors="replace")[-400:]
            raise RuntimeError("sector_run_opm produced no output: {}".format(err))
        res = json.loads(out_txt)
        diag = res.get("diagnostics") or {}
        self.trace.log_event(
            actor="mcp:sector_run_opm",
            params={"data_path": data_path, "n_procs": n_procs, "threads": threads_per_process},
            status="OK" if res.get("status") == "DONE" else "ERROR",
            duration_ms=dur,
            artifacts=[res.get("output_dir", "")],
            summary="OPM Flow {} sim={}s errs={} warns={}".format(
                res.get("status"), diag.get("simulation_time_sec"), diag.get("error_count"), diag.get("warning_count")
            ),
        )
        return res

    def _get_job_manager(self) -> Any:
        if not hasattr(self, "_opt_job_mgr") or self._opt_job_mgr is None:
            opt_dir = str((SIM_MCP_DIR.parent / "sim_optimizer").resolve())
            if opt_dir not in sys.path:
                sys.path.insert(0, opt_dir)
            from spec_and_solver import BackgroundJobManager
            self._opt_job_mgr = BackgroundJobManager(self.runtime_dir / "opt_jobs")
        return self._opt_job_mgr

    def sector_reconcile(
        self,
        sector_dir: str,
        opm_out_dir: Optional[str] = None,
        plot_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """P0-3: Reconcile OPM Flow 3D sector outputs against INTERSECT ground truth (producers + injectors + outliers + MD)."""
        t0 = time.time()
        script_p = (SIM_MCP_DIR.parent / "sector_builder" / "reconcile_sector.py").resolve()
        cmd = [self.worker_python, "-B", str(script_p), "--sector-dir", str(sector_dir)]
        if opm_out_dir:
            cmd.extend(["--opm-out", str(opm_out_dir)])
        if plot_path:
            cmd.extend(["--plot", str(plot_path)])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
        dur = round((time.time() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace")[-400:]
            self.trace.log_event(
                actor="mcp:sector_reconcile",
                params={"sector_dir": sector_dir, "opm_out_dir": opm_out_dir},
                status="ERROR",
                duration_ms=dur,
                error=err,
                summary="sector_reconcile failed",
            )
            raise RuntimeError("sector_reconcile failed: {}".format(err))
        rep_json_p = Path(sector_dir).resolve() / "reconciliation_report.json"
        res = json.loads(rep_json_p.read_text(encoding="utf-8"))
        st = res.get("sector_totals") or {}
        self.trace.log_event(
            actor="mcp:sector_reconcile",
            params={"sector_dir": sector_dir, "opm_out_dir": opm_out_dir},
            status="OK",
            duration_ms=dur,
            artifacts=[res.get("report_json", ""), res.get("report_md", ""), res.get("plot_png", "")],
            summary="Reconciled {} ({}) oilRelMAE={}% wctMAE={}pp outliers={}".format(
                res.get("scenario_label"), res.get("prod_control"),
                st.get("oil_rel_mae_pct"), st.get("wct_mae_pp"), len(res.get("outlier_wells") or []),
            ),
        )
        return res

    def opt_submit_joint_job(
        self,
        sector_dir: str,
        n_init_samples: int = 8,
        n_refine_samples: int = 4,
        n_procs: int = 8,
        threads_per_process: int = 2,
        out_dir: Optional[str] = None,
        spec_override: Optional[Dict[str, Any]] = None,
        nl_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit a non-blocking Phase 3 dual-loop joint optimization job with dynamic OptimizationSpec or NL prompt."""
        opt_dir = str((SIM_MCP_DIR.parent / "sim_optimizer").resolve())
        if opt_dir not in sys.path:
            sys.path.insert(0, opt_dir)
        from spec_and_solver import default_sector_demo_joint_spec, validate_optimization_spec

        translation_mode = "default_or_override"
        if nl_prompt:
            from nl_agent import translate_nl_to_optimization_spec
            tr = translate_nl_to_optimization_spec(nl_prompt, sector_dir=sector_dir, gateway=self.gateway)
            spec = tr["spec"]
            translation_mode = tr["translation_mode"]
        else:
            spec = default_sector_demo_joint_spec(
                sector_dir=sector_dir,
                n_init_samples=n_init_samples,
                n_refine_samples=n_refine_samples,
                n_procs=n_procs,
                threads_per_process=threads_per_process,
            )

        if spec_override:
            for k, v in spec_override.items():
                if isinstance(v, dict) and isinstance(spec.get(k), dict):
                    spec[k].update(v)
                else:
                    spec[k] = v

        # Keep explicit runtime overrides consistent
        spec.setdefault("solver_config", {})["n_procs"] = int(n_procs)
        spec["solver_config"]["threads_per_process"] = int(threads_per_process)
        if not nl_prompt and not (spec_override and "budget" in spec_override):
            spec.setdefault("budget", {})["n_init_samples"] = int(n_init_samples)
            spec["budget"]["n_refine_samples"] = int(n_refine_samples)

        ok, errs = validate_optimization_spec(spec)
        if not ok:
            raise ValueError("Invalid OptimizationSpec: {}".format(errs))

        # Persist custom spec JSON so joint_optimizer.py runs the exact dynamic spec!
        specs_dir = self.runtime_dir / "opt_specs"
        specs_dir.mkdir(parents=True, exist_ok=True)
        spec_p = specs_dir / "spec_{}.json".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:20])
        spec_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

        script_p = (SIM_MCP_DIR.parent / "sim_optimizer" / "joint_optimizer.py").resolve()
        worker_py = self.worker_python
        out_dir_eff = Path(out_dir).resolve() if out_dir else (Path(sector_dir).resolve() / "opt_runs" / ("mcp_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")))
        cmd = [
            worker_py, "-B", str(script_p),
            "--sector-dir", str(sector_dir),
            "--spec-json", str(spec_p),
            "--out-dir", str(out_dir_eff),
        ]

        mgr = self._get_job_manager()
        job_id = mgr.submit_command(
            job_type="joint_3d_optimization",
            cmd=cmd,
            result_file=out_dir_eff / "optimization_results.json",
            metadata={"sector_dir": sector_dir, "spec_json": str(spec_p), "translation_mode": translation_mode},
        )
        self.trace.log_event(
            actor="mcp:opt_submit_joint_job",
            params={"sector_dir": sector_dir, "spec_json": str(spec_p), "nl_prompt": nl_prompt},
            status="OK",
            duration_ms=1.0,
            human_gate={"required": True, "status": "PENDING_ENGINEER_REVIEW_POST_OPT"},
            artifacts=[str(spec_p)],
            summary="Submitted detached optimization job {} ({})".format(job_id, translation_mode),
        )
        return {
            "job_id": job_id,
            "status": "RUNNING",
            "execution_mode": "detached_process",
            "spec_name": spec["name"],
            "spec_json": str(spec_p),
            "out_dir": str(out_dir_eff),
            "translation_mode": translation_mode,
        }

    def opt_job_cancel(self, job_id: str) -> Dict[str, Any]:
        """Cancel a detached Phase 3 optimization job by job_id."""
        mgr = self._get_job_manager()
        res = mgr.cancel(job_id)
        self.trace.log_event(
            actor="mcp:opt_job_cancel",
            params={"job_id": job_id},
            status="OK",
            summary="Cancelled job {} -> {}".format(job_id, res.get("status")),
        )
        return res

    def opt_approve_and_export_intersect(
        self,
        opt_results_json: str,
        eval_id: str,
        action: str = "preview",
        approved_by: Optional[str] = None,
        note: str = "",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        """P1-3: Human Gate 2 approval + full-field INTERSECT injection CSV & global IXF patch exporter."""
        opt_dir = str((SIM_MCP_DIR.parent / "sim_optimizer").resolve())
        if opt_dir not in sys.path:
            sys.path.insert(0, opt_dir)
        from intersect_exporter import approve_and_export_intersect_bundle
        return approve_and_export_intersect_bundle(
            opt_results_json=opt_results_json,
            eval_id=eval_id,
            action=action,
            approved_by=approved_by,
            note=note,
            dry_run=dry_run,
            trace_logger=self.trace,
        )

    def report_synthesize(
        self,
        sector_dir: Optional[str] = None,
        reconcile_json: Optional[str] = None,
        opt_results_json: Optional[str] = None,
        auto_heal_json: Optional[str] = None,
        audience: str = "engineer",
        out_dir: Optional[str] = None,
        profile: Optional[str] = None,
    ) -> Dict[str, Any]:
        """P0-4: Synthesize grounded engineering/leader report activating llm_profiles.yaml `reporter` role."""
        t0 = time.time()
        from report_synthesizer import synthesize_engineering_report
        target_out = Path(out_dir).resolve() if out_dir else (self.trace.run_dir / "reports")
        res = synthesize_engineering_report(
            out_dir=target_out,
            sector_dir=sector_dir,
            reconcile_json=reconcile_json,
            opt_results_json=opt_results_json,
            auto_heal_json=auto_heal_json,
            trace_jsonl=self.trace.jsonl_path if self.trace.jsonl_path.is_file() else None,
            audience=audience,
            gateway=self.gateway,
            profile=profile,
        )
        dur = round((time.time() - t0) * 1000.0, 2)
        self.trace.log_event(
            actor="mcp:report_synthesize",
            params={"sector_dir": sector_dir, "audience": audience},
            status="OK",
            duration_ms=dur,
            model_used=res.get("model_used"),
            artifacts=[res["report_md"], res["report_html"], res["facts_json"]],
            summary="Synthesized {} report mode={} sources={} risks={}".format(
                audience, res["synthesis_mode"], res["sources_count"], res["risk_flags_count"]
            ),
        )
        return res

    def opt_job_status(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        """Poll a specific optimization job_id or list recent jobs."""
        mgr = self._get_job_manager()
        if job_id:
            return mgr.poll_status(job_id)
        return {"jobs": mgr.list_jobs()}

    def opt_auto_heal_diagnose(
        self,
        sector_dir: str,
        prt_path: Optional[str] = None,
        log_path: Optional[str] = None,
        patch_path: Optional[str] = None,
        dry_run: bool = True,
        rerun_after_heal: bool = False,
    ) -> Dict[str, Any]:
        """Diagnose an OPM Flow failure from .PRT/log and propose/apply a minimal-diff auto-heal patch."""
        t0 = time.time()
        opt_dir = str((SIM_MCP_DIR.parent / "sim_optimizer").resolve())
        if opt_dir not in sys.path:
            sys.path.insert(0, opt_dir)
        from auto_heal import auto_heal_sector_run

        fake_fail = {"diagnostics": {"prt_path": prt_path}, "log_path": log_path}
        res = auto_heal_sector_run(
            sector_dir=sector_dir,
            failed_run_result=fake_fail,
            patch_path=patch_path,
            dry_run=dry_run,
            rerun_after_heal=rerun_after_heal,
        )
        dur = round((time.time() - t0) * 1000.0, 2)
        self.trace.log_event(
            actor="mcp:opt_auto_heal_diagnose",
            params={"sector_dir": sector_dir, "prt_path": prt_path, "dry_run": dry_run},
            status="OK",
            duration_ms=dur,
            summary="Auto-heal {} actions={} healed={}".format(
                res["diagnosis"]["primary_category"], len(res["actions_taken"]), res["healed"]
            ),
        )
        return res


def create_mcp_server(runtime: Optional[SimMcpRuntime] = None) -> FastMCP:
    rt = runtime or SimMcpRuntime()

    @asynccontextmanager
    async def lifespan(_server: FastMCP):
        rt.start()
        try:
            yield {"runtime": rt}
        finally:
            rt.close()

    mcp = FastMCP(
        name="reservoir-sim-base",
        instructions=(
            "Resident INTERSECT/ECLIPSE simulation parser, cache, whitelist safe deck editor, "
            "4-fold physics verification, and trace ledger MCP server."
        ),
        lifespan=lifespan,
    )

    @mcp.tool()
    def case_load(
        case_dir: str,
        stem: Optional[str] = None,
        case_id: Optional[str] = None,
        preload_indexes: Optional[List[str]] = None,
        grid_index_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register and scan a simulation case directory, preloading lightweight resident indexes (.SMSPEC/.h5/.afi/grid/ixf/unaln)."""
        return rt.case_load(case_dir, stem=stem, case_id=case_id, preload_indexes=preload_indexes, grid_index_path=grid_index_path)

    @mcp.tool()
    def case_cache_status(case_id: Optional[str] = None) -> Dict[str, Any]:
        """Inspect loaded cases, resident cache hits/misses, estimated RAM footprint, and discovered files."""
        return rt.case_cache_status(case_id=case_id)

    @mcp.tool()
    def summary_query(
        case_id: Optional[str] = None,
        entities: Optional[List[str]] = None,
        keywords: Optional[List[str]] = None,
        date_range: Optional[List[str]] = None,
        aggregate: Literal["raw", "monthly_calendar", "first_30d", "day_31_90"] = "raw",
        start_date_for_window: Optional[str] = None,
        export_csv: bool = True,
        preview_limit: int = 40,
    ) -> Dict[str, Any]:
        """Query well/group/field summary vectors from the resident .SMSPEC/.h5 cache (supports calendar-month & 30d/31-90d aggregations)."""
        return rt.summary_query(
            case_id=case_id,
            entities=entities,
            keywords=keywords,
            date_range=date_range,
            aggregate=aggregate,
            start_date_for_window=start_date_for_window,
            export_csv=export_csv,
            preview_limit=preview_limit,
        )

    @mcp.tool()
    def well_cells_query(
        wells: List[str],
        case_id: Optional[str] = None,
        steps: Optional[List[str]] = None,
        source_mode: Literal["init_plus_x", "gsg_direct"] = "init_plus_x",
        cutoff_date: Optional[str] = None,
        export_csv: bool = True,
        preview_limit: int = 40,
    ) -> Dict[str, Any]:
        """Query perforated (I,J,K), world X/Y/Z, and static/dynamic cell properties using cached IXF events & .INIT record catalogs."""
        return rt.well_cells_query(
            wells=wells,
            case_id=case_id,
            steps=steps,
            source_mode=source_mode,
            cutoff_date=cutoff_date,
            export_csv=export_csv,
            preview_limit=preview_limit,
        )

    @mcp.tool()
    def layer_slice_extract(
        k_layers: List[int],
        case_id: Optional[str] = None,
        step_id: Optional[str] = None,
        mode: Literal["init_plus_x", "gsg_direct"] = "init_plus_x",
    ) -> Dict[str, Any]:
        """Extract 2D (NX, NY) layer slices with LRU caching and saturation conservation guardrail checks."""
        return rt.layer_slice_extract(k_layers=k_layers, case_id=case_id, step_id=step_id, mode=mode)

    @mcp.tool()
    def unaln_split_query(
        case_id: Optional[str] = None,
        date_iso: Optional[str] = None,
        pattern_set: Optional[str] = None,
        injectors: Optional[List[str]] = None,
        producers: Optional[List[str]] = None,
        min_flow: float = 0.0,
        export_matrix: bool = False,
        unaln_path: Optional[str] = None,
        preview_limit: int = 30,
    ) -> Dict[str, Any]:
        """Seek-query .UNALN streamline injector->producer allocation fractions for a target date in milliseconds."""
        return rt.unaln_split_query(
            case_id=case_id,
            date_iso=date_iso,
            pattern_set=pattern_set,
            injectors=injectors,
            producers=producers,
            min_flow=min_flow,
            export_matrix=export_matrix,
            unaln_path=unaln_path,
            preview_limit=preview_limit,
        )

    @mcp.tool()
    def afi_manifest_inspect(
        case_id: Optional[str] = None,
        afi_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Inspect .afi simulation blocks, INCLUDE dependency tree, missing files, and CSVControl references."""
        return rt.afi_manifest_inspect(case_id=case_id, afi_path=afi_path)

    @mcp.tool()
    def verify_4fold_run(
        outputs_dir: Optional[str] = None,
        case_id: Optional[str] = None,
        case_dir: Optional[str] = None,
        small_dir: Optional[str] = None,
        stem: Optional[str] = None,
        write_report_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run 4-fold physical conservation, cross-file consistency, .gsg reconciliation, and WORKOVER contract verification."""
        return rt.verify_4fold_run(
            outputs_dir=outputs_dir,
            case_id=case_id,
            case_dir=case_dir,
            small_dir=small_dir,
            stem=stem,
            write_report_dir=write_report_dir,
        )

    @mcp.tool()
    def deck_edit_apply(
        template_type: Literal["injection_csv", "ixf_welopen", "ixf_pimult", "sector_data_patch", "afi_include_variant"],
        params: Dict[str, Any],
        source_path: Optional[str] = None,
        target_path: Optional[str] = None,
        case_id: Optional[str] = None,
        dry_run: bool = True,
        allow_in_place: bool = False,
    ) -> Dict[str, Any]:
        """Apply a whitelist-only safe deck edit template (defaults to dry_run=True), returning unified_diff, SHA-256, and prechecks."""
        return rt.deck_edit_apply(
            template_type=template_type,
            params=params,
            source_path=source_path,
            target_path=target_path,
            case_id=case_id,
            dry_run=dry_run,
            allow_in_place=allow_in_place,
        )

    @mcp.tool()
    def trace_status(run_id: Optional[str] = None) -> Dict[str, Any]:
        """Inspect current session trace ledger steps, cache hit rate, deck edits, and physics guardrail counts."""
        return rt.trace_status(run_id=run_id)

    @mcp.tool()
    def trace_export_report(run_id: Optional[str] = None) -> Dict[str, Any]:
        """Export an Apple-minimalist HTML + Markdown audit report from the current trace.jsonl ledger."""
        return rt.trace_export_report(run_id=run_id)

    @mcp.tool()
    def llm_gateway_status(profile: Optional[str] = None) -> Dict[str, Any]:
        """Inspect configured OpenAI-compatible model gateway profiles (DeepSeek API / intranet Ollama / vLLM) without exposing keys."""
        return rt.llm_gateway_status(profile=profile)

    @mcp.tool()
    def sector_build_sector_demo(
        out_dir: str,
        stem: Optional[str] = None,
        scenario_label: str = "opt1",
        coarsen_ijk: str = "2,2,2",
        prod_control: Literal["lrat", "bhp", "orat"] = "lrat",
        end_date_iso: str = "2031-12-01",
    ) -> Dict[str, Any]:
        """Slice an SECTOR_DEMO 3D corner-point black-oil sector deck from INTERSECT (.gsg/.INIT/.X0758/.ixf/.h5) for OPM Flow."""
        return rt.sector_build_sector_demo(
            out_dir=out_dir,
            stem=stem,
            scenario_label=scenario_label,
            coarsen_ijk=coarsen_ijk,
            prod_control=prod_control,
            end_date_iso=end_date_iso,
        )

    @mcp.tool()
    def sector_measure_patch(
        sector_dir: str,
        measure_type: Literal["reperf", "water_shutoff", "sidetrack", "injection_adjust", "new_well"],
        params: Dict[str, Any],
        dry_run: bool = True,
        mode: Literal["replace", "append"] = "replace",
        measure_id: Optional[str] = None,
        remove_measure_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply (replace or append) a whitelist 3D measure patch with real-grid ACTNUM/Peaceman validation, target_month ACTIONX, and persistent step overrides."""
        return rt.sector_measure_patch(
            sector_dir=sector_dir,
            measure_type=measure_type,
            params=params,
            dry_run=dry_run,
            mode=mode,
            measure_id=measure_id,
            remove_measure_id=remove_measure_id,
        )

    @mcp.tool()
    def sector_run_opm(
        data_path: str,
        output_dir: Optional[str] = None,
        n_procs: int = 8,
        threads_per_process: int = 2,
        timeout_sec: int = 600,
    ) -> Dict[str, Any]:
        """Execute OPM Flow inside WSL2 on a 3D sector .DATA deck and return convergence & timing diagnostics."""
        return rt.sector_run_opm(
            data_path=data_path,
            output_dir=output_dir,
            n_procs=n_procs,
            threads_per_process=threads_per_process,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    def sector_reconcile(
        sector_dir: str,
        opm_out_dir: Optional[str] = None,
        plot_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Reconcile OPM Flow 3D sector results against INTERSECT ground truth (producers + injectors + outlier flags + JSON/MD/PNG)."""
        return rt.sector_reconcile(
            sector_dir=sector_dir,
            opm_out_dir=opm_out_dir,
            plot_path=plot_path,
        )

    @mcp.tool()
    def opt_submit_joint_job(
        sector_dir: str,
        n_init_samples: int = 8,
        n_refine_samples: int = 4,
        n_procs: int = 8,
        threads_per_process: int = 2,
        out_dir: Optional[str] = None,
        spec_override: Optional[Dict[str, Any]] = None,
        nl_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit a Phase 3 dual-loop 3D optimization job accepting custom OptimizationSpec overrides or natural-language goal prompts."""
        return rt.opt_submit_joint_job(
            sector_dir=sector_dir,
            n_init_samples=n_init_samples,
            n_refine_samples=n_refine_samples,
            n_procs=n_procs,
            threads_per_process=threads_per_process,
            out_dir=out_dir,
            spec_override=spec_override,
            nl_prompt=nl_prompt,
        )

    @mcp.tool()
    def opt_job_status(job_id: Optional[str] = None) -> Dict[str, Any]:
        """Poll a background Phase 3 optimization job status/progress or list recent optimization jobs."""
        return rt.opt_job_status(job_id=job_id)

    @mcp.tool()
    def opt_job_cancel(job_id: str) -> Dict[str, Any]:
        """Terminate a detached OS-process Phase 3 optimization job cleanly."""
        return rt.opt_job_cancel(job_id=job_id)

    @mcp.tool()
    def opt_approve_and_export_intersect(
        opt_results_json: str,
        eval_id: str,
        action: Literal["preview", "approve", "reject"] = "preview",
        approved_by: Optional[str] = None,
        note: str = "",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        """Human Gate 2 approval state machine + full-field INTERSECT injection CSV & global IXF measure exporter (defaults to preview/dry_run=True)."""
        return rt.opt_approve_and_export_intersect(
            opt_results_json=opt_results_json,
            eval_id=eval_id,
            action=action,
            approved_by=approved_by,
            note=note,
            dry_run=dry_run,
        )

    @mcp.tool()
    def opt_auto_heal_diagnose(
        sector_dir: str,
        prt_path: Optional[str] = None,
        log_path: Optional[str] = None,
        patch_path: Optional[str] = None,
        dry_run: bool = True,
        rerun_after_heal: bool = False,
    ) -> Dict[str, Any]:
        """Diagnose an OPM Flow failure from .PRT/log and propose or apply a minimal-diff auto-heal repair."""
        return rt.opt_auto_heal_diagnose(
            sector_dir=sector_dir,
            prt_path=prt_path,
            log_path=log_path,
            patch_path=patch_path,
            dry_run=dry_run,
            rerun_after_heal=rerun_after_heal,
        )

    @mcp.tool()
    def report_synthesize(
        sector_dir: Optional[str] = None,
        reconcile_json: Optional[str] = None,
        opt_results_json: Optional[str] = None,
        auto_heal_json: Optional[str] = None,
        audience: Literal["engineer", "leader"] = "engineer",
        out_dir: Optional[str] = None,
        profile: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synthesize a grounded Markdown + HTML engineering/leader report from verified artifacts (activates `reporter` LLM role when configured)."""
        return rt.report_synthesize(
            sector_dir=sector_dir,
            reconcile_json=reconcile_json,
            opt_results_json=opt_results_json,
            auto_heal_json=auto_heal_json,
            audience=audience,
            out_dir=out_dir,
            profile=profile,
        )

    @mcp.resource("sim://cases")
    def resource_cases() -> str:
        """JSON status of currently resident cached simulation cases."""
        return json.dumps(rt.case_cache_status(), ensure_ascii=False, indent=2)

    @mcp.resource("sim://trace/latest")
    def resource_trace_latest() -> str:
        """JSON summary of the active trace audit ledger."""
        return json.dumps(rt.trace_status(), ensure_ascii=False, indent=2)

    return mcp


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Resident Simulation Cache & MCP Server (Phase 1)")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio)",
    )
    parser.add_argument("--worker-python", default=DEFAULT_WORKER_PYTHON, help="Python 3.7 executable for worker_py37.py")
    parser.add_argument("--runtime-dir", default=str(DEFAULT_RUNTIME_DIR), help="Runtime cache & export dir")
    parser.add_argument("--traces-dir", default=str(DEFAULT_TRACES_DIR), help="Trace ledger dir")
    parser.add_argument("--run-id", default=None, help="Optional trace run_id")
    parser.add_argument("--llm-profile", default=None, help="LLM gateway profile name (e.g. deepseek_api)")
    args = parser.parse_args()

    rt = SimMcpRuntime(
        worker_python=args.worker_python,
        runtime_dir=Path(args.runtime_dir),
        traces_dir=Path(args.traces_dir),
        run_id=args.run_id,
        llm_profile=args.llm_profile,
    )
    mcp = create_mcp_server(rt)
    try:
        mcp.run(transport=args.transport)
    finally:
        rt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
