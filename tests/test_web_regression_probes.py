# -*- coding: utf-8 -*-
"""Gate 2 adversarial & regression probes for pymrst.web (Python 3.7 / pytest 3.8 compatible)."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict

import pytest

from pymrst.web import create_app
from pymrst.web.safety import PROTECTED_FILES, compute_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reject_non_finite(constant):
    # type: (str) -> None
    raise AssertionError("Non-finite JSON constant in response: %r" % (constant,))


def _parse_strict_json(resp):
    # type: (Any) -> Dict[str, Any]
    ctype = resp.headers.get("Content-Type", "")
    assert "application/json" in ctype, "Expected JSON Content-Type, got %r" % (ctype,)
    text = resp.get_data(as_text=True)
    data = json.loads(text, parse_constant=_reject_non_finite)
    assert isinstance(data, dict)
    return data


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ---------------------------------------------------------------------------
# Regression tests for bugs uncovered during Gate 2 probing
# ---------------------------------------------------------------------------


def test_phase1_npv_opt_reactive_shutin_and_compare_all_no_typeerror(client):
    """Regression: runners.py must pass wcut_lim= (not wcut_limit=) to make_reactive_wcut_control_logic."""
    for payload in (
        {
            "preset": "synthetic_waterflood",
            "optimizer": "reactive_shutin",
            "wcut_max": 0.50,
            "max_it": 2,
        },
        {
            "preset": "synthetic_waterflood",
            "optimizer": "ks_slsqp",
            "enable_reactive_shutin": True,
            "wcut_max": 0.50,
            "max_it": 2,
        },
        {
            "preset": "synthetic_waterflood",
            "optimizer": "compare_all",
            "enable_reactive_shutin": True,
            "wcut_max": 0.50,
            "max_it": 2,
        },
    ):
        resp = client.post("/api/modules/phase1_npv_opt/run", json=payload)
        assert resp.status_code == 200, "phase1_npv_opt failed for %r: %s" % (
            payload,
            resp.get_data(as_text=True),
        )
        data = _parse_strict_json(resp)
        assert data["ok"] is True
        assert data["result"]["status"] == "ok"


def test_phase2_interventions_all_toggles_disabled_returns_422_not_500(client):
    """Regression: disabling rates, T, and WI simultaneously must yield 422 validation error, not 500."""
    resp = client.post(
        "/api/modules/phase2_interventions/run",
        json={
            "preset": "synthetic_interventions",
            "optimize_rates": False,
            "optimize_T": False,
            "optimize_WI": False,
            "conversion_mode": "none",
            "max_iter": 2,
        },
    )
    assert resp.status_code == 422, "Expected 422, got %d: %s" % (
        resp.status_code,
        resp.get_data(as_text=True),
    )
    err = _parse_strict_json(resp)
    assert err["ok"] is False


def test_phase3_hybrid_llm_propagates_query_llm_advisor_report_md(client):
    """Regression: runners.py must read advisor_out['report_md'], not silently drop it."""
    # 1. Deterministic offline brief must include the full 4-section report_md
    resp_off = client.post(
        "/api/modules/phase3_hybrid_llm/run",
        json={
            "preset": "synthetic_anomaly_radar",
            "z_threshold": 2.0,
            "min_consecutive": 1,
            "rolling_window": 1,
            "offline_only": True,
        },
    )
    assert resp_off.status_code == 200
    brief_off = _parse_strict_json(resp_off)["result"]["markdown_brief"]
    assert "矿场注水智能诊断与配注建议简报" in brief_off
    assert "残差异常雷达实时告警" in brief_off

    # 2. Tier-3 OpenAI-compatible HTTP reply must propagate into markdown_brief
    marker_text = "# MOCK_TIER3_LLM_BRIEF_UNIQUE_9911"

    class _OkHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = json.dumps({"choices": [{"message": {"content": marker_text}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), _OkHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    canary = "sk-CANARY-TIER3-BRIEF-001"
    try:
        resp_on = client.post(
            "/api/modules/phase3_hybrid_llm/run",
            json={
                "preset": "egg_cached_anomaly_advisor",
                "offline_only": False,
                "api_url": "http://127.0.0.1:%d/v1" % port,
                "api_key": canary,
                "model": "mock-model",
            },
        )
        assert resp_on.status_code == 200
        raw = resp_on.get_data(as_text=True)
        assert canary not in raw
        data_on = _parse_strict_json(resp_on)["result"]
        assert data_on["diagnostics"]["advisor_mode"] == "openai_compatible_http"
        assert marker_text in data_on["markdown_brief"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_phase3_hybrid_llm_invalid_api_url_no_500_and_no_key_leak(client):
    """Regression: malformed api_url with offline_only=False must not raise unhandled 500 or leak api_key."""
    canary = "sk-CANARY-BAD-URL-776655"
    for bad_url in ("not-a-valid-url", "localhost:8000/v1", "http://bad host/v1"):
        resp = client.post(
            "/api/modules/phase3_hybrid_llm/run",
            json={
                "preset": "egg_cached_anomaly_advisor",
                "offline_only": False,
                "api_url": bad_url,
                "api_key": canary,
                "model": "mock-model",
            },
        )
        raw = resp.get_data(as_text=True)
        assert canary not in raw
        assert resp.status_code in (200, 422), "Expected 200 fallback or 422 for %r, got %d: %s" % (
            bad_url,
            resp.status_code,
            raw,
        )
        _parse_strict_json(resp)


# ---------------------------------------------------------------------------
# Boundary, traversal, concurrency, secret non-leakage & hygiene probes
# ---------------------------------------------------------------------------


def test_non_finite_json_and_malformed_payloads_rejected(client):
    for raw in ("", "{bad", "null", "[]", '"str"', "123", '{"report_ids": ["egg_gpsnet_123", NaN]}'):
        r = client.post("/api/reports/compare", data=raw, content_type="application/json")
        assert r.status_code in (400, 422)
        assert _parse_strict_json(r)["ok"] is False

    for mod_id, raw in (
        ("phase1_forward_diag", "{bad"),
        ("phase1_forward_diag", "null"),
        ("phase1_forward_diag", "[]"),
        ("phase1_forward_diag", '{"n_steps": NaN}'),
        ("phase1_forward_diag", '{"oil_price": Infinity}'),
        ("phase1_forward_diag", '{"oil_price": -Infinity}'),
        ("phase1_forward_diag", '{"n_steps": 12.5}'),
        ("phase1_forward_diag", '{"n_steps": true}'),
        ("phase1_forward_diag", '{"oil_price": false}'),
        ("phase1_forward_diag", '{"params": {}, "extra": 1}'),
        ("phase3_hybrid_llm", '{"focus": NaN}'),
    ):
        r = client.post("/api/modules/%s/run" % mod_id, data=raw, content_type="application/json")
        assert r.status_code in (400, 422)
        assert _parse_strict_json(r)["ok"] is False

    for raw in ("null", '{"module_id": "   "}', '{"module_id": 123}', '{"module_id": "phase1_forward_diag", "params": []}'):
        r = client.post("/api/jobs", data=raw, content_type="application/json")
        assert r.status_code in (400, 422)
        assert _parse_strict_json(r)["ok"] is False


def test_path_traversal_and_extension_allowlist_variants(client):
    urls = (
        "/api/reports/egg_gpsnet_123/plots/%2e%2e%5cmetrics.json",
        "/api/reports/egg_gpsnet_123/plots/..%5c..%5cpymrst%5cad%5cadi.py",
        "/api/reports/egg_gpsnet_123/plots/calibrated_parameters.png%00.png",
        "/api/reports/egg_gpsnet_123/plots/trajectories.npz",
        "/api/reports/egg_gpsnet_123/csv/..\\..\\pymrst\\ad\\adi.py",
        "/api/reports/egg_gpsnet_123/csv/trajectories.npz",
        "/api/reports/egg_gpsnet_123/csv/calibrated_parameters.csv?limit=0",
        "/api/reports/egg_gpsnet_123/csv/calibrated_parameters.csv?limit=2001",
        "/api/reports/egg_gpsnet_123/csv/calibrated_parameters.csv?limit=abc",
        "/api/reports/%2e%2e",
        "/api/reports/egg_gpsnet_123%00",
    )
    for url in urls:
        resp = client.get(url)
        assert resp.status_code in (400, 404), "Unexpected %d for %s" % (resp.status_code, url)
        assert _parse_strict_json(resp)["ok"] is False


def test_egg_secondary_presets_and_modes_smoke(client):
    cases = (
        ("phase1_forward_diag", {"preset": "egg_15edge_calibrated", "n_steps": 30, "run_adjoint_diagnostics": True}),
        ("phase1_history_relperm", {"preset": "synthetic_dirty_twin", "relperm_mode": "corey", "loss_type": "l2", "maxiter": 3}),
        ("phase2_topology_split", {"preset": "dual_channel_aquifer", "n_channels": 1, "include_aquifer": False, "phase": "liquid", "maxiter": 3}),
        ("phase2_interventions", {"preset": "synthetic_interventions", "conversion_mode": "screen", "max_iter": 2}),
        ("phase3_hybrid_llm", {"preset": "egg_cached_anomaly_advisor", "z_threshold": 2.0, "min_consecutive": 2, "rolling_window": 2, "offline_only": True}),
    )
    for mod_id, params in cases:
        resp = client.post("/api/modules/%s/run" % mod_id, json=params)
        assert resp.status_code == 200, "Failed %s %r: %s" % (mod_id, params, resp.get_data(as_text=True))
        data = _parse_strict_json(resp)
        assert data["ok"] is True


def test_concurrent_reads_non_blocking_during_async_job(client):
    app = create_app()
    app.config["TESTING"] = True
    c_main = app.test_client()

    r_sub = c_main.post(
        "/api/jobs",
        json={
            "module_id": "phase1_npv_opt",
            "params": {"preset": "egg_15edge_npv", "optimizer": "ks_slsqp", "max_it": 3},
        },
    )
    assert r_sub.status_code == 202
    job_id = _parse_strict_json(r_sub)["job"]["job_id"]

    latencies = []
    errors = []

    def _reader():
        c_local = app.test_client()
        for ep in ("/api/health", "/api/reports", "/api/jobs/%s" % job_id):
            t0 = time.perf_counter()
            r = c_local.get(ep)
            latencies.append(time.perf_counter() - t0)
            if r.status_code != 200:
                errors.append((ep, r.status_code))

    threads = [threading.Thread(target=_reader) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)

    assert not errors
    assert max(latencies) < 2.0

    deadline = time.time() + 45.0
    final_status = None
    while time.time() < deadline:
        rj = c_main.get("/api/jobs/%s" % job_id)
        final_status = _parse_strict_json(rj)["job"]["status"]
        if final_status in ("succeeded", "failed"):
            break
        time.sleep(0.1)
    assert final_status == "succeeded"


def test_secret_api_key_non_leakage_on_http_error_and_offline_fallback(client):
    canary = "sk-CANARY-ERR-FALLBACK-443322"

    class _ErrHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"internal upstream error")

    srv = HTTPServer(("127.0.0.1", 0), _ErrHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        r = client.post(
            "/api/modules/phase3_hybrid_llm/run",
            json={
                "preset": "egg_cached_anomaly_advisor",
                "offline_only": False,
                "api_url": "http://127.0.0.1:%d/v1" % port,
                "api_key": canary,
                "model": "mock-model",
            },
        )
        assert r.status_code == 200
        raw = r.get_data(as_text=True)
        assert canary not in raw
        d = _parse_strict_json(r)
        assert d["result"]["diagnostics"]["advisor_mode"] == "offline_fallback"
    finally:
        srv.shutdown()
        srv.server_close()


def test_protected_25_sha256_intact():
    for rel_path, expected in PROTECTED_FILES.items():
        full = REPO_ROOT.joinpath(*rel_path.split("/"))
        assert full.is_file()
        assert compute_sha256(full) == expected
