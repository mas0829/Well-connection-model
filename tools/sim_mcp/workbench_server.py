#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3D Reservoir Simulation & Optimization LAN Web Workbench (FastAPI Server).

Serves the offline Apple-minimalist 3-step Web UI (`workbench_static/`) and delegates all
Step 1/2/3/Feedback/FIFO-Queue operations to `WorkbenchEngine` (`workbench_engine.py`).

Preserves 100% backward compatibility with all legacy `workbench_server.py` routes and
module-level symbols (`app`, `DEFAULT_SECTOR_DIR`, `DEFAULT_OPT_JSON`, `DEFAULT_WORKER_PY`,
`TranslateSpecReq`, `SubmitJobReq`, `HumanGateReq`, `_job_mgr`, `_trace`, `_jobs`).
"""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
import threading
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

SIM_MCP_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SIM_MCP_DIR.parent
OPT_DIR = TOOLS_DIR / "sim_optimizer"
SECTOR_DIR = TOOLS_DIR / "sector_builder"
STATIC_DIR = SIM_MCP_DIR / "workbench_static"

for _p in (str(SIM_MCP_DIR), str(OPT_DIR), str(SECTOR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench_engine import (  # noqa: E402
    DEFAULT_SECTOR_DIR,
    DEFAULT_WORKER_PY,
    WorkbenchEngine,
)
from workbench_v6_ext import WorkbenchV6Extension  # noqa: E402

DEFAULT_OPT_JSON = DEFAULT_SECTOR_DIR / "opt_runs" / "sector_demo_phase3_live" / "optimization_results.json"

_engine_lock = threading.Lock()
_engine_singleton: Optional[WorkbenchEngine] = None


def get_engine() -> WorkbenchEngine:
    """Return the process-wide singleton WorkbenchEngine (lazy initialization)."""
    global _engine_singleton
    with _engine_lock:
        if _engine_singleton is None:
            _engine_singleton = WorkbenchEngine()
        return _engine_singleton


def set_engine(engine: Optional[WorkbenchEngine]) -> None:
    """Override or reset the process-wide singleton WorkbenchEngine."""
    global _engine_singleton
    with _engine_lock:
        _engine_singleton = engine


class TranslateSpecReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    nl_prompt: str = ""
    sector_dir: Optional[str] = None
    form_overrides: Optional[Dict[str, Any]] = None


class SubmitJobReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    sector_dir: Optional[str] = None
    nl_prompt: Optional[str] = None
    n_init_samples: int = 8
    n_refine_samples: int = 4
    n_procs: int = 8
    form_overrides: Optional[Dict[str, Any]] = None
    spec_override: Optional[Dict[str, Any]] = None


class HumanGateReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    opt_results_json: Optional[str] = None
    eval_id: str
    action: str = "preview"  # preview | approve | reject
    approved_by: Optional[str] = None
    note: str = ""
    dry_run: bool = True


class MeasureActionReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    measure_type: str
    params: Dict[str, Any] = Field(default_factory=dict)
    target_month: Optional[str] = None


class OptTranslateReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    nl_prompt: str = ""
    form_overrides: Optional[Dict[str, Any]] = None
    sector_dir: Optional[str] = None


class OptSubmitReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    nl_prompt: Optional[str] = None
    form_overrides: Optional[Dict[str, Any]] = None
    spec_override: Optional[Dict[str, Any]] = None
    n_init_samples: Optional[int] = None
    n_refine_samples: Optional[int] = None
    n_procs: int = 8
    sector_dir: Optional[str] = None
    passcode: str = ""


class FeedbackReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    feedback_type: str = "交互建议"
    message: str = ""
    rating: Optional[str] = None
    author: Optional[str] = None
    step: str = "step1"
    well: Optional[str] = None
    job_id: Optional[str] = None
    measure_params: Optional[Dict[str, Any]] = None
    metric_snapshot: Optional[Dict[str, Any]] = None


class AfiScanReq(BaseModel):
    afi_path: str


class CaseSaveReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    caseId: str
    caseName: str = ""


class AgentChatReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    message: str
    llm_profile: str = "deepseek_api"
    model: Optional[str] = None
    context: Optional[Dict[str, Any]] = None


class HmObsUploadReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    wells_csv: Optional[str] = None
    plt_csv: Optional[str] = None
    source_name: Optional[str] = None
    pressure_unit: str = "auto"
    use_sector_sample: bool = False
    include_sample_plt: bool = False


class HmRunReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    stage: str = "opm_bhp"  # gpsnet | opm_bhp
    rounds: int = 3
    damping: float = 0.75
    min_mult: float = 0.03
    max_mult: float = 3.00
    use_plt: bool = True


class HmLockBaselineReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    baseline_name: Optional[str] = None
    note: str = ""


class SectorSliceReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    afi_path: str
    sector_name: Optional[str] = None
    roi_mode: str = "nearest"  # wells | nearest | box
    core_wells: Optional[Any] = None
    center_well: Optional[str] = None
    n_neighbors: int = 12
    box_ijk: Optional[Any] = None
    pad_ij: int = 4
    coarsen_ijk: Any = Field(default_factory=lambda: [2, 2, 2])
    prod_control: str = "bhp"
    restart_step: Optional[int] = None
    end_date: str = "2027-01-01"
    dry_run: bool = True
    auto_activate: bool = True


class SectorActivateReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    sector_id: Optional[str] = None
    sector_dir: Optional[str] = None


class JutulRunReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    water_weight: float = 0.25
    max_steps: int = 0
    sector_id: Optional[str] = None


def create_app(engine: Optional[WorkbenchEngine] = None) -> FastAPI:
    """Create FastAPI app wired to an injected WorkbenchEngine or the lazy singleton."""

    def _eng() -> WorkbenchEngine:
        return engine if engine is not None else get_engine()

    def _v6() -> WorkbenchV6Extension:
        eng = _eng()
        ext = getattr(eng, "_v6_ext", None)
        if ext is None:
            ext = WorkbenchV6Extension(eng)
            setattr(eng, "_v6_ext", ext)
        return ext

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Ensure engine initializes on server boot (e.g. startup orphan adoption).
        _eng()
        yield

    fastapi_app = FastAPI(
        title="3D Reservoir Simulation & Optimization LAN Workbench",
        lifespan=lifespan,
    )

    fastapi_app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR), check_dir=False),
        name="static",
    )

    @fastapi_app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_p = STATIC_DIR / "index.html"
        if index_p.is_file():
            return HTMLResponse(
                content=index_p.read_text(encoding="utf-8"),
                status_code=200,
                media_type="text/html; charset=utf-8",
            )
        placeholder = (
            "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'/>"
            "<title>SECTOR_DEMO Workbench</title></head>"
            "<body style='font-family:sans-serif;background:#FAF8F5;color:#2C3038;padding:32px;'>"
            "<h1>SECTOR_DEMO 油藏数模与优化工作台</h1>"
            "<p>静态界面文件 <code>workbench_static/index.html</code> 尚未就绪。</p>"
            "</body></html>"
        )
        return HTMLResponse(content=placeholder, status_code=503, media_type="text/html; charset=utf-8")

    @fastapi_app.get("/api/status")
    def api_status() -> Dict[str, Any]:
        return _eng().get_status_summary()

    @fastapi_app.get("/api/overview")
    def api_overview(scenario: str = Query(default="bhp_1y")) -> Dict[str, Any]:
        try:
            return _eng().get_overview(scenario=scenario)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/measure/wells")
    def api_measure_wells() -> Dict[str, Any]:
        return _eng().list_measure_wells()

    @fastapi_app.get("/api/measure/trials")
    def api_measure_trials(limit: int = Query(default=8, ge=1, le=50)) -> Dict[str, Any]:
        return _eng().list_measure_trials(limit=limit)

    @fastapi_app.post("/api/measure/preview")
    def api_measure_preview(req: MeasureActionReq) -> Dict[str, Any]:
        try:
            return _eng().preview_measure(req.model_dump())
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.post("/api/measure/run")
    def api_measure_run(req: MeasureActionReq) -> Dict[str, Any]:
        try:
            return _eng().enqueue_measure_run(req.model_dump())
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/jobs")
    def api_list_jobs(limit: int = Query(default=50, ge=1, le=500)) -> Dict[str, Any]:
        eng = _eng()
        return {
            "jobs": eng.list_jobs(limit=limit),
            "queue": eng.queue_summary(),
        }

    @fastapi_app.get("/api/jobs/{job_id}")
    def api_poll_job(job_id: str) -> Dict[str, Any]:
        try:
            return _eng().get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @fastapi_app.post("/api/jobs/submit")
    def api_submit_job(req: SubmitJobReq) -> Dict[str, Any]:
        try:
            return _eng().submit_opt_job(req.model_dump(), require_passcode=False)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.post("/api/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: str) -> Dict[str, Any]:
        try:
            return _eng().cancel_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @fastapi_app.post("/api/translate-spec")
    def api_translate_spec(req: TranslateSpecReq) -> Dict[str, Any]:
        try:
            return _eng().translate_opt_spec(
                nl_prompt=req.nl_prompt,
                form_overrides=req.form_overrides,
                sector_dir=req.sector_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/opt/latest")
    def api_opt_latest() -> Dict[str, Any]:
        return _eng().get_latest_optimization()

    @fastapi_app.post("/api/opt/translate")
    def api_opt_translate(req: OptTranslateReq) -> Dict[str, Any]:
        try:
            return _eng().translate_opt_spec(
                nl_prompt=req.nl_prompt,
                form_overrides=req.form_overrides,
                sector_dir=req.sector_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.post("/api/opt/submit")
    def api_opt_submit(req: OptSubmitReq) -> Dict[str, Any]:
        try:
            return _eng().submit_opt_job(req.model_dump(), require_passcode=True)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.post("/api/human-gate/export")
    def api_human_gate_export(req: HumanGateReq) -> Dict[str, Any]:
        try:
            return _eng().human_gate_action(req.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/human-gate/download/{eval_id}")
    def api_human_gate_download(
        eval_id: str,
        opt_results_json: Optional[str] = Query(default=None),
    ) -> Response:
        try:
            zip_bytes, filename = _eng().build_human_gate_zip(
                eval_id=eval_id,
                opt_results_json=opt_results_json,
            )
            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @fastapi_app.post("/api/feedback")
    def api_add_feedback(req: FeedbackReq) -> Dict[str, Any]:
        try:
            return _eng().add_feedback(req.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/feedback")
    def api_list_feedback(
        feedback_type: Optional[str] = Query(default=None),
        step: Optional[str] = Query(default=None),
        limit: int = Query(default=200, ge=1, le=2000),
    ) -> Dict[str, Any]:
        return _eng().list_feedback(feedback_type=feedback_type, step=step, limit=limit)

    @fastapi_app.get("/api/feedback/export")
    def api_export_feedback() -> Response:
        csv_text = _eng().export_feedback_csv()
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="workbench_feedback.csv"'},
        )

    # ==================== V6 PETREL RE WORKBENCH APIs ====================
    @fastapi_app.get("/api/afi/presets")
    def api_afi_presets() -> Dict[str, Any]:
        return _v6().list_afi_presets()

    @fastapi_app.get("/api/afi/browse")
    def api_afi_browse(path: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        try:
            return _v6().browse_directory(dir_path=path)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.post("/api/afi/scan")
    def api_afi_scan(req: AfiScanReq) -> Dict[str, Any]:
        try:
            return _v6().scan_afi(req.afi_path)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/grid/meta")
    def api_grid_meta() -> Dict[str, Any]:
        return _v6().get_grid_meta()

    @fastapi_app.get("/api/grid/slice")
    def api_grid_slice(
        axis: str = Query(default="K"),
        index: int = Query(default=18, ge=1, le=200),
        prop: str = Query(default="PERMX"),
    ) -> Dict[str, Any]:
        try:
            return _v6().get_grid_slice(axis=axis, index=index, prop=prop)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/grid/volume")
    def api_grid_volume(
        prop: str = Query(default="PERMX"),
        stride_i: int = Query(default=2, ge=1, le=6),
        stride_j: int = Query(default=1, ge=1, le=4),
        stride_k: int = Query(default=2, ge=1, le=6),
    ) -> Dict[str, Any]:
        try:
            return _v6().get_grid_volume(prop=prop, stride_i=stride_i, stride_j=stride_j, stride_k=stride_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/pipeline/status")
    def api_pipeline_status() -> Dict[str, Any]:
        return _v6().get_pipeline_status()

    @fastapi_app.get("/api/cases")
    def api_cases_list() -> Dict[str, Any]:
        return _v6().list_cases()

    @fastapi_app.post("/api/cases/save")
    def api_cases_save(req: CaseSaveReq) -> Dict[str, Any]:
        try:
            return _v6().save_case(req.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.delete("/api/cases/{case_id}")
    def api_cases_delete(case_id: str) -> Dict[str, Any]:
        try:
            return _v6().delete_case(case_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/agent/status")
    def api_agent_status() -> Dict[str, Any]:
        return _v6().get_agent_status(reload_env=True)

    @fastapi_app.post("/api/agent/chat")
    def api_agent_chat(req: AgentChatReq) -> Dict[str, Any]:
        try:
            return _v6().agent_chat(
                message=req.message,
                llm_profile=req.llm_profile,
                model_override=req.model,
                context=req.context,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ==================== LIGHTWEIGHT HISTORY MATCHING APIs (SCENARIO A) ====================
    @fastapi_app.get("/api/hm/obs/status")
    def api_hm_status() -> Dict[str, Any]:
        return _v6().get_hm_status()

    @fastapi_app.get("/api/hm/obs/template")
    def api_hm_template(kind: str = Query(default="wells")) -> Response:
        fname, csv_text = _v6().get_hm_template(kind=kind)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="{}"'.format(fname)},
        )

    @fastapi_app.post("/api/hm/obs/upload")
    def api_hm_upload(req: HmObsUploadReq) -> Dict[str, Any]:
        try:
            return _v6().upload_hm_observations(
                wells_csv=req.wells_csv,
                plt_csv=req.plt_csv,
                source_name=req.source_name,
                pressure_unit=req.pressure_unit,
                use_sector_sample=req.use_sector_sample,
                include_sample_plt=req.include_sample_plt,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.delete("/api/hm/obs/plt")
    def api_hm_clear_plt() -> Dict[str, Any]:
        return _v6().clear_hm_plt()

    @fastapi_app.post("/api/hm/run")
    def api_hm_run(req: HmRunReq) -> Dict[str, Any]:
        try:
            return _v6().run_history_match(
                stage=req.stage,
                rounds=req.rounds,
                damping=req.damping,
                min_mult=req.min_mult,
                max_mult=req.max_mult,
                use_plt=req.use_plt,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.post("/api/hm/lock_baseline")
    def api_hm_lock_baseline(req: HmLockBaselineReq) -> Dict[str, Any]:
        try:
            return _v6().lock_hm_baseline(
                baseline_name=req.baseline_name,
                note=req.note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ==================== GENERIC .AFI 3D SECTOR SLICER & MULTI-SECTOR APIs (P2) ====================
    @fastapi_app.get("/api/afi/inspect")
    def api_afi_inspect(
        afi_path: str = Query(...),
        force_refresh: bool = Query(default=False),
    ) -> Dict[str, Any]:
        try:
            return _v6().inspect_afi(afi_path=afi_path, force_refresh=force_refresh)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.post("/api/sector/slice")
    def api_sector_slice(req: SectorSliceReq) -> Dict[str, Any]:
        try:
            return _v6().slice_sector_from_afi(req.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @fastapi_app.get("/api/sectors")
    def api_sectors_list() -> Dict[str, Any]:
        return _v6().list_sectors()

    @fastapi_app.post("/api/sectors/activate")
    def api_sectors_activate(req: SectorActivateReq) -> Dict[str, Any]:
        try:
            return _v6().activate_sector(sector_id=req.sector_id, sector_dir=req.sector_dir)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ==================== JUTULDARCY 3D ADJOINT SENSITIVITY APIs (C2) ====================
    @fastapi_app.get("/api/opt/jutul/latest")
    def api_opt_jutul_latest() -> Dict[str, Any]:
        return _v6().get_latest_jutul()

    @fastapi_app.post("/api/opt/jutul/run")
    def api_opt_jutul_run(req: JutulRunReq) -> Dict[str, Any]:
        try:
            return _v6().run_jutul_sensitivity(
                water_weight=req.water_weight,
                max_steps=req.max_steps,
                sector_id=req.sector_id,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return fastapi_app


app = create_app()


def __getattr__(name: str) -> Any:
    """Lazy backward-compatible exports for legacy module-level symbols."""
    if name == "_jobs":
        return get_engine()._jobs
    if name == "_job_mgr":
        return get_engine()._job_mgr
    if name == "_trace":
        return get_engine().trace
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
