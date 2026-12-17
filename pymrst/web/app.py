# -*- coding: utf-8 -*-
"""Flask application factory and REST API endpoints for the GPSNet workbench."""
from __future__ import absolute_import

import matplotlib
matplotlib.use("Agg")

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from flask import Flask, Response, request, send_file
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge

from pymrst.torch_physics.hybrid_bridge import TORCH_AVAILABLE
from pymrst.web.reports_service import (
    REPORT_SPECS,
    BadReportRequestError,
    ReportNotFoundError,
    compare_reports,
    get_guide_document,
    get_report_csv,
    get_report_detail,
    list_reports,
    resolve_report_plot,
)
from pymrst.web.projects_service import (
    ArtifactNotFoundError,
    ProjectNotFoundError,
    create_project,
    delete_artifact,
    delete_project,
    get_artifact_series,
    list_artifacts,
    list_projects,
    resolve_artifact_download,
)
from pymrst.web.studio_runners import (
    build_stage2_topology_api,
    import_deck_for_project,
    import_observations_for_project,
    run_stage1_calibrate_api,
    run_stage2_prune_refit_api,
    run_stage2_split_factors_api,
    update_observation_masks_for_project,
)
from pymrst.web.studio_stage3_4_runners import (
    build_stage4_ensemble_api,
    run_stage3_optimize_controls_api,
    run_stage3_optimize_interventions_api,
    run_stage4_clrm_api,
    run_stage4_hybrid_train_opt_api,
    run_stage4_llm_diagnose_api,
    run_stage4_robust_opt_api,
)
from pymrst.web.runners import (
    MODULE_DEFINITIONS,
    JobNotFoundError,
    ModuleNotFoundError,
    cancel_job,
    get_job,
    list_jobs,
    list_modules_schema,
    run_module_sync,
    submit_module_job,
)
from pymrst.web.safety import (
    WORKSPACES_ROOT,
    ConflictError,
    InputValidationError,
    PathSafetyError,
    QuotaExceededError,
    sanitize_json_value,
    verify_protected_files,
)


def _json_response(payload: Dict[str, Any], status_code: int = 200) -> Response:
    clean = sanitize_json_value(payload)
    body = json.dumps(clean, ensure_ascii=False, allow_nan=False)
    return Response(body, status=status_code, mimetype="application/json; charset=utf-8")


def _error_response(
    message: str,
    status_code: int,
    code: str,
    error_fields: Optional[List[Dict[str, str]]] = None,
) -> Response:
    payload: Dict[str, Any] = {
        "ok": False,
        "error": str(code),
        "message": str(message),
    }
    if error_fields:
        payload["error_fields"] = list(error_fields)
    return _json_response(payload, status_code=status_code)


def _parse_json_body(required_dict: bool = True) -> Any:
    raw = request.get_data(as_text=True)
    if not raw or not raw.strip():
        return {} if required_dict else None
    try:
        data = json.loads(raw)
    except Exception as exc:
        raise BadRequest("Malformed JSON request body: {}".format(exc))
    if required_dict and not isinstance(data, dict):
        raise InputValidationError("JSON body must be an object")
    return data


def _extract_module_params(body: Dict[str, Any]) -> Dict[str, Any]:
    if "params" in body:
        params_val = body["params"]
        if params_val is None:
            params_dict = {}
        elif isinstance(params_val, dict):
            params_dict = dict(params_val)
        else:
            raise InputValidationError("params must be a JSON object")
        if "preset" in body and "preset" not in params_dict:
            params_dict["preset"] = body["preset"]
        extra_keys = set(body.keys()) - {"params", "preset"}
        if extra_keys:
            raise InputValidationError(
                "Unexpected top-level keys alongside params: {}".format(sorted(extra_keys))
            )
        return params_dict
    return dict(body)


def create_app(workspaces_root: Optional[Union[str, Path]] = None) -> Flask:
    """Create and configure the Flask web application."""
    app = Flask(
        __name__,
        static_folder="static",
        static_url_path="/static",
    )
    app.config["JSON_AS_ASCII"] = False
    app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB upload guard
    ws_root = WORKSPACES_ROOT if workspaces_root is None else Path(workspaces_root)
    app.config["WORKSPACES_ROOT"] = str(ws_root)

    # ------------------------------------------------------------------
    # Unified Error Handlers (all /api/* and generic HTTP errors -> JSON)
    # ------------------------------------------------------------------
    @app.errorhandler(BadRequest)
    @app.errorhandler(BadReportRequestError)
    @app.errorhandler(PathSafetyError)
    def _handle_400(exc: Exception) -> Response:
        msg = getattr(exc, "description", None) or str(exc)
        return _error_response(msg, 400, "BAD_REQUEST")

    @app.errorhandler(ReportNotFoundError)
    @app.errorhandler(ModuleNotFoundError)
    @app.errorhandler(JobNotFoundError)
    @app.errorhandler(ProjectNotFoundError)
    @app.errorhandler(ArtifactNotFoundError)
    def _handle_404(exc: Exception) -> Response:
        return _error_response(str(exc), 404, "NOT_FOUND")

    @app.errorhandler(ConflictError)
    def _handle_409(exc: Exception) -> Response:
        return _error_response(str(exc), 409, "CONFLICT")

    @app.errorhandler(RequestEntityTooLarge)
    @app.errorhandler(QuotaExceededError)
    def _handle_413(exc: Exception) -> Response:
        msg = getattr(exc, "description", None) or str(exc)
        return _error_response(msg, 413, "PAYLOAD_TOO_LARGE")

    @app.errorhandler(InputValidationError)
    def _handle_422(exc: Exception) -> Response:
        fields = getattr(exc, "error_fields", None)
        return _error_response(str(exc), 422, "VALIDATION_ERROR", error_fields=fields)

    @app.errorhandler(HTTPException)
    def _handle_http_exc(exc: HTTPException) -> Response:
        code_num = exc.code or 500
        return _error_response(exc.description or str(exc), code_num, "HTTP_{}".format(code_num))

    @app.errorhandler(Exception)
    def _handle_500(exc: Exception) -> Response:
        return _error_response(
            "Internal server error: {}: {}".format(type(exc).__name__, str(exc)),
            500,
            "INTERNAL_ERROR",
        )

    # ------------------------------------------------------------------
    # Frontend Root
    # ------------------------------------------------------------------
    @app.route("/", methods=["GET"])
    def index() -> Any:
        return app.send_static_file("index.html")

    # ------------------------------------------------------------------
    # System & Integrity Routes (never acquire _COMPUTE_LOCK)
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def api_health() -> Response:
        integrity = verify_protected_files()
        py_ver = "{}.{}.{}".format(
            sys.version_info.major, sys.version_info.minor, sys.version_info.micro
        )
        return _json_response({
            "ok": True,
            "python_version": py_ver,
            "torch_available": bool(TORCH_AVAILABLE),
            "protected_files_intact": bool(integrity["all_match"]),
            "protected_summary": integrity["summary"],
            "reports_count": len(REPORT_SPECS),
            "modules_count": len(MODULE_DEFINITIONS),
        })

    @app.route("/api/integrity", methods=["GET"])
    def api_integrity() -> Response:
        integrity = verify_protected_files()
        return _json_response({
            "ok": True,
            "core_all_match": integrity["core_all_match"],
            "baseline_report_all_match": integrity["baseline_report_all_match"],
            "all_match": integrity["all_match"],
            "summary": integrity["summary"],
            "files": integrity["files"],
        })

    # ------------------------------------------------------------------
    # R1: Project Guide & Read-Only Reports Browser
    # ------------------------------------------------------------------
    @app.route("/api/guide", methods=["GET"])
    def api_guide() -> Response:
        return _json_response(get_guide_document())

    @app.route("/api/reports", methods=["GET"])
    def api_reports_list() -> Response:
        return _json_response(list_reports())

    @app.route("/api/reports/compare", methods=["POST"])
    def api_reports_compare() -> Response:
        body = _parse_json_body(required_dict=True)
        return _json_response(compare_reports(body.get("report_ids")))

    @app.route("/api/reports/<report_id>", methods=["GET"])
    def api_report_detail(report_id: str) -> Response:
        return _json_response(get_report_detail(report_id))

    @app.route("/api/reports/<report_id>/csv/<path:filename>", methods=["GET"])
    def api_report_csv(report_id: str, filename: str) -> Response:
        limit_raw = request.args.get("limit", "500")
        return _json_response(get_report_csv(report_id, filename, limit=limit_raw))

    @app.route("/api/reports/<report_id>/plots/<path:filename>", methods=["GET"])
    def api_report_plot(report_id: str, filename: str) -> Any:
        plot_path = resolve_report_plot(report_id, filename)
        return send_file(str(plot_path), mimetype="image/png")

    # ------------------------------------------------------------------
    # R2: Interactive Computation Workbench & Background Jobs
    # ------------------------------------------------------------------
    @app.route("/api/modules", methods=["GET"])
    def api_modules_list() -> Response:
        return _json_response(list_modules_schema())

    @app.route("/api/modules/<module_id>/run", methods=["POST"])
    def api_module_run(module_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        params = _extract_module_params(body)
        return _json_response(run_module_sync(module_id, params))

    @app.route("/api/jobs", methods=["GET", "POST"])
    def api_jobs() -> Response:
        if request.method == "GET":
            return _json_response(list_jobs())
        body = _parse_json_body(required_dict=True)
        module_id = body.get("module_id")
        if not isinstance(module_id, str) or not module_id.strip():
            raise InputValidationError("module_id must be a non-empty string")
        raw_params = body.get("params", {})
        if raw_params is None:
            raw_params = {}
        if not isinstance(raw_params, dict):
            raise InputValidationError("params must be a JSON object")
        return _json_response(submit_module_job(module_id.strip(), raw_params), status_code=202)

    @app.route("/api/jobs/<job_id>", methods=["GET"])
    def api_job_detail(job_id: str) -> Response:
        return _json_response(get_job(job_id))

    @app.route("/api/jobs/<job_id>/cancel", methods=["POST"])
    def api_job_cancel(job_id: str) -> Response:
        payload, status_code = cancel_job(job_id)
        return _json_response(payload, status_code=status_code)

    @app.route("/api/jobs/<job_id>/stream", methods=["GET"])
    def api_job_stream(job_id: str) -> Response:
        # Validate job existence upfront so unknown IDs return JSON 404
        initial = get_job(job_id)

        def _events() -> Iterator[str]:
            t_start = time.perf_counter()
            last_sig = None
            cur = initial
            while True:
                job = cur.get("job") or {}
                sig = (
                    job.get("status"),
                    json.dumps(job.get("progress") or {}, sort_keys=True),
                    job.get("cancel_requested"),
                )
                if sig != last_sig:
                    last_sig = sig
                    yield "event: progress\ndata: {}\n\n".format(
                        json.dumps(cur, ensure_ascii=False, allow_nan=False)
                    )
                if job.get("status") in ("succeeded", "failed", "cancelled"):
                    yield "event: done\ndata: {}\n\n".format(
                        json.dumps(cur, ensure_ascii=False, allow_nan=False)
                    )
                    break
                if (time.perf_counter() - t_start) >= 30.0:
                    break
                time.sleep(0.25)
                cur = get_job(job_id)

        return Response(
            _events(),
            status=200,
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Real-Model Studio: Projects, Artifacts & Stage 0-2 Closed Loop
    # ------------------------------------------------------------------
    @app.route("/api/projects", methods=["GET", "POST"])
    def api_projects() -> Response:
        if request.method == "GET":
            return _json_response(list_projects(workspaces_root=ws_root))
        body = _parse_json_body(required_dict=True)
        name = body.get("name", "")
        template = body.get("template", "eclipse_upload")
        return _json_response(
            create_project(name=name, template=template, workspaces_root=ws_root),
            status_code=201,
        )

    @app.route("/api/projects/<project_id>", methods=["DELETE"])
    def api_project_delete(project_id: str) -> Response:
        return _json_response(delete_project(project_id, workspaces_root=ws_root))

    @app.route("/api/projects/<project_id>/artifacts", methods=["GET"])
    def api_project_artifacts(project_id: str) -> Response:
        return _json_response(list_artifacts(project_id, workspaces_root=ws_root))

    @app.route("/api/projects/<project_id>/artifacts/<artifact_id>", methods=["DELETE"])
    def api_project_artifact_delete(project_id: str, artifact_id: str) -> Response:
        cascade = str(request.args.get("cascade", "false")).strip().lower() in ("true", "1", "yes")
        return _json_response(
            delete_artifact(project_id, artifact_id, cascade=cascade, workspaces_root=ws_root)
        )

    @app.route("/api/projects/<project_id>/artifacts/<artifact_id>/series", methods=["GET"])
    def api_project_artifact_series(project_id: str, artifact_id: str) -> Response:
        return _json_response(
            get_artifact_series(
                project_id,
                artifact_id,
                wells=request.args.get("wells"),
                members=request.args.get("members"),
                stride=request.args.get("stride", "1"),
                fields=request.args.get("fields"),
                workspaces_root=ws_root,
            )
        )

    @app.route("/api/projects/<project_id>/artifacts/<artifact_id>/download", methods=["GET"])
    def api_project_artifact_download(project_id: str, artifact_id: str) -> Any:
        fname = request.args.get("file", "")
        if not fname:
            raise BadRequest("Query parameter 'file' is required.")
        target = resolve_artifact_download(project_id, artifact_id, fname, workspaces_root=ws_root)
        return send_file(str(target), as_attachment=True, download_name=target.name)

    @app.route("/api/projects/<project_id>/io/import-deck", methods=["POST"])
    def api_stage0_import_deck(project_id: str) -> Response:
        if request.content_type and "multipart/form-data" in request.content_type.lower():
            files_in = request.files.getlist("deck_files") or request.files.getlist("files")
            uploaded = []
            for f in files_in:
                if f and f.filename:
                    uploaded.append((f.filename, f.read()))
            entry_fn = request.form.get("entry_filename") or (uploaded[0][0] if uploaded else None)
            perm_fn = request.form.get("perm_inc_filename") or None
            meta_raw = request.form.get("options")
            jbody = json.loads(meta_raw) if meta_raw else {}
            if request.form.get("step_limit"):
                jbody["step_limit"] = request.form.get("step_limit")
            return _json_response(
                import_deck_for_project(
                    project_id,
                    uploaded_files=uploaded,
                    entry_filename=entry_fn,
                    perm_inc_filename=perm_fn,
                    json_body=jbody,
                    workspaces_root=ws_root,
                )
            )
        body = _parse_json_body(required_dict=True)
        return _json_response(
            import_deck_for_project(project_id, json_body=body, workspaces_root=ws_root)
        )

    @app.route("/api/projects/<project_id>/observations/import", methods=["POST"])
    def api_stage1_import_observations(project_id: str) -> Response:
        if request.content_type and "multipart/form-data" in request.content_type.lower():
            f = request.files.get("csv_file")
            if not f:
                raise InputValidationError("csv_file field is required in multipart upload.")
            jbody = {
                "deck_artifact_id": request.form.get("deck_artifact_id", ""),
                "rate_unit": request.form.get("rate_unit", "m3/d"),
                "bhp_unit": request.form.get("bhp_unit", "bar"),
                "producer_sign_convention": request.form.get("producer_sign_convention", "positive_surface"),
                "outlier_z_thresh": request.form.get("outlier_z_thresh", "4.0"),
                "derive_fw": request.form.get("derive_fw", "true"),
            }
            if request.form.get("column_map"):
                jbody["column_map"] = json.loads(request.form.get("column_map"))
            return _json_response(
                import_observations_for_project(
                    project_id,
                    csv_bytes=f.read(),
                    csv_filename=f.filename or "observations.csv",
                    json_body=jbody,
                    workspaces_root=ws_root,
                )
            )
        body = _parse_json_body(required_dict=True)
        return _json_response(
            import_observations_for_project(project_id, json_body=body, workspaces_root=ws_root)
        )

    @app.route("/api/projects/<project_id>/observations/<obs_id>/masks", methods=["PATCH"])
    def api_stage1_update_masks(project_id: str, obs_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        return _json_response(
            update_observation_masks_for_project(project_id, obs_id, body, workspaces_root=ws_root)
        )

    @app.route("/api/projects/<project_id>/stage1/calibrate", methods=["POST"])
    def api_stage1_calibrate(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        payload, status = run_stage1_calibrate_api(project_id, body, workspaces_root=ws_root)
        return _json_response(payload, status_code=status)

    @app.route("/api/projects/<project_id>/stage2/topology/build", methods=["POST"])
    def api_stage2_topology_build(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        return _json_response(build_stage2_topology_api(project_id, body, workspaces_root=ws_root))

    @app.route("/api/projects/<project_id>/stage2/prune-refit", methods=["POST"])
    def api_stage2_prune_refit(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        payload, status = run_stage2_prune_refit_api(project_id, body, workspaces_root=ws_root)
        return _json_response(payload, status_code=status)

    @app.route("/api/projects/<project_id>/stage2/split-factors", methods=["POST"])
    def api_stage2_split_factors(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        return _json_response(run_stage2_split_factors_api(project_id, body, workspaces_root=ws_root))

    @app.route("/api/projects/<project_id>/stage3/optimize-controls", methods=["POST"])
    def api_stage3_optimize_controls(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        payload, status = run_stage3_optimize_controls_api(project_id, body, workspaces_root=ws_root)
        return _json_response(payload, status_code=status)

    @app.route("/api/projects/<project_id>/stage3/optimize-interventions", methods=["POST"])
    def api_stage3_optimize_interventions(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        payload, status = run_stage3_optimize_interventions_api(project_id, body, workspaces_root=ws_root)
        return _json_response(payload, status_code=status)

    @app.route("/api/projects/<project_id>/stage4/ensemble/build", methods=["POST"])
    def api_stage4_ensemble_build(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        return _json_response(build_stage4_ensemble_api(project_id, body, workspaces_root=ws_root))

    @app.route("/api/projects/<project_id>/stage4/robust-opt", methods=["POST"])
    def api_stage4_robust_opt(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        payload, status = run_stage4_robust_opt_api(project_id, body, workspaces_root=ws_root)
        return _json_response(payload, status_code=status)

    @app.route("/api/projects/<project_id>/stage4/clrm/run", methods=["POST"])
    def api_stage4_clrm_run(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        payload, status = run_stage4_clrm_api(project_id, body, workspaces_root=ws_root)
        return _json_response(payload, status_code=status)

    @app.route("/api/projects/<project_id>/stage4/hybrid/train-and-opt", methods=["POST"])
    def api_stage4_hybrid_train_opt(project_id: str, ) -> Response:
        body = _parse_json_body(required_dict=True)
        payload, status = run_stage4_hybrid_train_opt_api(project_id, body, workspaces_root=ws_root)
        return _json_response(payload, status_code=status)

    @app.route("/api/projects/<project_id>/stage4/llm-diagnose", methods=["POST"])
    def api_stage4_llm_diagnose(project_id: str) -> Response:
        body = _parse_json_body(required_dict=True)
        return _json_response(run_stage4_llm_diagnose_api(project_id, body, workspaces_root=ws_root))

    return app
