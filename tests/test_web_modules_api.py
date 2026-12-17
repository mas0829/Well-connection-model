"""Black-box acceptance tests for pymrst.web R2 interactive compute modules & jobs API."""

import json
import time
from typing import Any, Dict, List

import numpy as np
import pytest

from pymrst.opt import SmoothResidualMLP
from pymrst.torch_physics import (
    TORCH_AVAILABLE,
    export_hybrid_mlp_weights,
    load_hybrid_weights_npz,
    reconstruct_smooth_mlp,
    save_hybrid_weights_npz,
)
from pymrst.web import create_app


EXPECTED_MODULE_IDS = [
    "phase1_forward_diag",
    "phase1_history_relperm",
    "phase1_npv_opt",
    "phase2_topology_split",
    "phase2_interventions",
    "phase3_robust",
    "phase3_clrm",
    "phase3_hybrid_llm",
]


def _reject_non_finite(constant):
    # type: (str) -> None
    raise AssertionError("Non-finite JSON constant encountered: %r" % (constant,))


def _parse_strict_json(resp):
    # type: (Any) -> Dict[str, Any]
    ctype = resp.headers.get("Content-Type", "")
    assert "application/json" in ctype, "Expected JSON Content-Type, got %r" % (ctype,)
    text = resp.get_data(as_text=True)
    data = json.loads(text, parse_constant=_reject_non_finite)
    assert isinstance(data, dict)
    return data


def _assert_valid_module_result(result, expected_module_id):
    # type: (Dict[str, Any], str) -> None
    assert result["module_id"] == expected_module_id
    assert result["status"] == "ok"
    assert isinstance(result["elapsed_s"], (int, float)) and result["elapsed_s"] >= 0.0
    assert isinstance(result["underlying_modules"], list) and len(result["underlying_modules"]) >= 1

    cards = result["summary_cards"]
    assert isinstance(cards, list) and len(cards) >= 1
    for card in cards:
        assert "label" in card and "value" in card

    tables = result["tables"]
    assert isinstance(tables, list) and len(tables) >= 1
    for tbl in tables:
        assert isinstance(tbl["columns"], list) and len(tbl["columns"]) >= 1
        assert isinstance(tbl["rows"], list)

    charts = result["charts"]
    assert isinstance(charts, list) and len(charts) >= 1
    for chart in charts:
        assert chart["type"] in ("line", "bar", "heatmap", "network")
        assert isinstance(chart["title"], str) and len(chart["title"]) > 0


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_modules_catalog_and_preset_defaults(client):
    resp = client.get("/api/modules")
    assert resp.status_code == 200
    data = _parse_strict_json(resp)
    assert data["ok"] is True
    modules = data["modules"]
    assert isinstance(modules, list)
    assert len(modules) == 8
    by_id = {m["id"]: m for m in modules}
    assert set(by_id.keys()) == set(EXPECTED_MODULE_IDS)

    for mid, mod in by_id.items():
        assert mod["group"] in ("phase1", "phase2", "phase3", "hybrid")
        assert isinstance(mod["title"], str) and len(mod["title"]) > 0
        assert isinstance(mod["underlying_modules"], list) and len(mod["underlying_modules"]) >= 1
        assert isinstance(mod["fields"], list) and len(mod["fields"]) >= 1
        assert isinstance(mod["presets"], list) and len(mod["presets"]) >= 2
        for preset in mod["presets"]:
            assert isinstance(preset["id"], str) and len(preset["id"]) > 0
            assert isinstance(preset["label"], str) and len(preset["label"]) > 0
            assert isinstance(preset["defaults"], dict)

    # Preset defaults coupling checks from SPEC.md
    npv_presets = {p["id"]: p["defaults"] for p in by_id["phase1_npv_opt"]["presets"]}
    assert npv_presets["synthetic_waterflood"]["early_days"] == 240.0
    assert npv_presets["synthetic_waterflood"]["n_ctrl_periods"] == 4
    assert npv_presets["synthetic_waterflood"]["total_inj_max_m3d"] == 120.0
    assert npv_presets["egg_15edge_npv"]["early_days"] == 1800.0
    assert npv_presets["egg_15edge_npv"]["n_ctrl_periods"] == 6
    assert npv_presets["egg_15edge_npv"]["total_inj_max_m3d"] == 636.0

    intv_presets = {p["id"]: p["defaults"] for p in by_id["phase2_interventions"]["presets"]}
    assert intv_presets["synthetic_interventions"]["convert_well_idx"] == 2
    assert intv_presets["synthetic_interventions"]["convert_step"] == 4
    assert intv_presets["egg_15edge_interventions"]["convert_well_idx"] == 9
    assert intv_presets["egg_15edge_interventions"]["convert_step"] == 38


@pytest.mark.parametrize(
    "module_id,payload",
    [
        (
            "phase1_forward_diag",
            {"preset": "synthetic_4edge", "n_steps": 6, "run_adjoint_diagnostics": True},
        ),
        (
            "phase1_history_relperm",
            {"preset": "synthetic_dirty_twin", "relperm_mode": "swof", "maxiter": 4, "seed": 42},
        ),
        (
            "phase1_npv_opt",
            {"preset": "synthetic_waterflood", "optimizer": "ks_slsqp", "max_it": 4},
        ),
        (
            "phase2_topology_split",
            {"preset": "dual_channel_aquifer", "n_channels": 2, "include_aquifer": True, "maxiter": 4},
        ),
        (
            "phase2_interventions",
            {
                "preset": "synthetic_interventions",
                "conversion_mode": "explicit",
                "convert_well_idx": 2,
                "convert_step": 4,
                "max_iter": 3,
            },
        ),
        (
            "phase3_robust",
            {
                "preset": "synthetic_perturbed_ensemble",
                "optimizer": "compare_both",
                "n_members": 4,
                "max_it": 3,
                "n_perturb": 4,
            },
        ),
        (
            "phase3_clrm",
            {
                "preset": "synthetic_clrm_twin",
                "n_members": 4,
                "n_mda": 2,
                "mpc_max_it": 3,
            },
        ),
        (
            "phase3_hybrid_llm",
            {
                "preset": "mini_2d_hybrid_opt",
                "n_members": 2,
                "mlp_max_iter": 12,
                "opt_max_iter": 3,
                "offline_only": True,
            },
        ),
    ],
)
def test_all_eight_modules_sync_run(client, module_id, payload):
    resp = client.post("/api/modules/%s/run" % (module_id,), json=payload)
    assert resp.status_code == 200, "Module %s failed: %s" % (module_id, resp.get_data(as_text=True))
    data = _parse_strict_json(resp)
    assert data["ok"] is True
    result = data["result"]
    _assert_valid_module_result(result, module_id)

    if module_id == "phase3_hybrid_llm":
        diag = result.get("diagnostics", {})
        assert diag.get("torch_available") is bool(TORCH_AVAILABLE)
        assert diag.get("bridge_parity_ok") is True
        brief = result.get("markdown_brief")
        assert isinstance(brief, str) and len(brief) > 40


def test_phase2_pruning_and_hybrid_cached_advisor_presets(client):
    resp_prune = client.post(
        "/api/modules/phase2_topology_split/run",
        json={"preset": "all_to_all_pruning", "n_stages": 2, "maxiter": 4},
    )
    assert resp_prune.status_code == 200
    res_prune = _parse_strict_json(resp_prune)["result"]
    _assert_valid_module_result(res_prune, "phase2_topology_split")
    chart_types = set(c["type"] for c in res_prune["charts"])
    assert "network" in chart_types or "heatmap" in chart_types

    resp_adv = client.post(
        "/api/modules/phase3_hybrid_llm/run",
        json={
            "preset": "egg_cached_anomaly_advisor",
            "z_threshold": 2.5,
            "min_consecutive": 1,
            "rolling_window": 2,
            "offline_only": True,
        },
    )
    assert resp_adv.status_code == 200
    res_adv = _parse_strict_json(resp_adv)["result"]
    _assert_valid_module_result(res_adv, "phase3_hybrid_llm")
    assert res_adv["diagnostics"]["bridge_parity_ok"] is True
    assert isinstance(res_adv.get("markdown_brief"), str) and len(res_adv["markdown_brief"]) > 40

    resp_radar = client.post(
        "/api/modules/phase3_hybrid_llm/run",
        json={
            "preset": "synthetic_anomaly_radar",
            "z_threshold": 2.8,
            "min_consecutive": 2,
            "rolling_window": 1,
            "offline_only": True,
        },
    )
    assert resp_radar.status_code == 200
    res_radar = _parse_strict_json(resp_radar)["result"]
    _assert_valid_module_result(res_radar, "phase3_hybrid_llm")


def test_input_validation_errors_422_and_unknown_404(client):
    # Unknown module -> 404
    r_unk = client.post("/api/modules/nonexistent_module/run", json={})
    assert r_unk.status_code == 404
    assert _parse_strict_json(r_unk)["ok"] is False

    # Non-dict JSON & malformed JSON -> 400 or 422
    for raw_body in ("[]", '"hello"', "123", "{bad json"):
        r_raw = client.post(
            "/api/modules/phase1_forward_diag/run",
            data=raw_body,
            content_type="application/json",
        )
        assert r_raw.status_code in (400, 422)
        assert _parse_strict_json(r_raw)["ok"] is False

    # Bool disguised as int / float must be rejected with 422
    r_bool_int = client.post("/api/modules/phase1_forward_diag/run", json={"n_steps": True})
    assert r_bool_int.status_code == 422
    assert _parse_strict_json(r_bool_int)["ok"] is False

    r_bool_flt = client.post("/api/modules/phase1_forward_diag/run", json={"oil_price": False})
    assert r_bool_flt.status_code == 422
    assert _parse_strict_json(r_bool_flt)["ok"] is False

    # Out-of-range & bad enum/bool string -> 422
    invalid_cases = [
        ("phase1_forward_diag", {"n_steps": 999}),
        ("phase1_forward_diag", {"n_steps": "abc"}),
        ("phase1_forward_diag", {"run_adjoint_diagnostics": "not_a_bool"}),
        ("phase1_npv_opt", {"wcut_max": 1.25}),
        ("phase2_interventions", {"preset": "synthetic_interventions", "convert_well_idx": -1}),
        ("phase2_interventions", {"preset": "synthetic_interventions", "convert_well_idx": 99}),
        # well 0 is INJ1 in synthetic_interventions -> invalid for explicit producer-to-injector conversion
        (
            "phase2_interventions",
            {"preset": "synthetic_interventions", "conversion_mode": "explicit", "convert_well_idx": 0},
        ),
        ("phase2_interventions", {"preset": "synthetic_interventions", "convert_step": 0}),
        ("phase2_interventions", {"preset": "synthetic_interventions", "convert_step": 122}),
    ]
    for mod_id, bad_params in invalid_cases:
        resp = client.post("/api/modules/%s/run" % (mod_id,), json=bad_params)
        assert resp.status_code == 422, "Expected 422 for %s %s, got %d" % (mod_id, bad_params, resp.status_code)
        err = _parse_strict_json(resp)
        assert err["ok"] is False
        assert "error" in err and "message" in err


def test_async_jobs_lifecycle_and_prequeue_validation(client):
    # Unknown module -> 404
    r_unk = client.post("/api/jobs", json={"module_id": "missing_module", "params": {}})
    assert r_unk.status_code == 404
    assert _parse_strict_json(r_unk)["ok"] is False

    # Validation error must be synchronous 422 before queueing
    r_bad = client.post(
        "/api/jobs",
        json={"module_id": "phase1_forward_diag", "params": {"n_steps": True}},
    )
    assert r_bad.status_code == 422
    assert _parse_strict_json(r_bad)["ok"] is False

    # Unknown job id -> 404
    r_missing_job = client.get("/api/jobs/no-such-job-id")
    assert r_missing_job.status_code == 404
    assert _parse_strict_json(r_missing_job)["ok"] is False

    # Submit valid job -> 202 Accepted
    r_sub = client.post(
        "/api/jobs",
        json={
            "module_id": "phase1_forward_diag",
            "params": {"preset": "synthetic_4edge", "n_steps": 5, "run_adjoint_diagnostics": True},
        },
    )
    assert r_sub.status_code == 202
    sub_data = _parse_strict_json(r_sub)
    assert sub_data["ok"] is True
    job = sub_data["job"]
    job_id = job["job_id"]
    assert job["module_id"] == "phase1_forward_diag"
    assert job["status"] in ("queued", "running", "succeeded")

    # Health check must stay fast and non-blocking while job runs
    t0 = time.time()
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert (time.time() - t0) < 2.0

    # Poll until finished
    deadline = time.time() + 30.0
    final_job = None
    while time.time() < deadline:
        r_poll = client.get("/api/jobs/%s" % (job_id,))
        assert r_poll.status_code == 200
        poll_data = _parse_strict_json(r_poll)
        assert poll_data["ok"] is True
        final_job = poll_data["job"]
        if final_job["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.1)

    assert final_job is not None
    assert final_job["status"] == "succeeded", "Async job failed: %s" % (final_job,)
    _assert_valid_module_result(final_job["result"], "phase1_forward_diag")


def test_npz_bridge_parity_without_torch_and_api_key_non_leakage(client, tmpdir):
    assert TORCH_AVAILABLE is False

    # 1. Direct .npz bridge roundtrip parity in temporary directory
    mlp = SmoothResidualMLP(d_in=4, d_out=3, hidden_dims=(8, 8), n_prod=1, n_inj=1, seed=7)
    x_test = np.linspace(-1.0, 1.0, 12, dtype=float).reshape(3, 4)
    y_phys = np.full((3, 3), 20.0, dtype=float)
    p_stat = np.ones((3, 1), dtype=float)
    y_orig, _ = mlp.forward(x_test, y_phys, p_stat)

    weights = export_hybrid_mlp_weights(mlp)
    npz_path = str(tmpdir.join("bridge_weights.npz"))
    save_hybrid_weights_npz(npz_path, weights)
    loaded = load_hybrid_weights_npz(npz_path)
    reconstructed = reconstruct_smooth_mlp(loaded["members"][0])
    y_recon, _ = reconstructed.forward(x_test, y_phys, p_stat)
    assert float(np.max(np.abs(y_orig - y_recon))) < 1e-12

    # 2. Secret api_key must never appear in sync run response or async job polling response
    secret_key = "sk-secret-non-leak-987654"
    r_sync = client.post(
        "/api/modules/phase3_hybrid_llm/run",
        json={
            "preset": "synthetic_anomaly_radar",
            "offline_only": True,
            "api_url": "https://example.invalid/v1/chat/completions",
            "api_key": secret_key,
            "model": "test-model",
        },
    )
    assert r_sync.status_code == 200
    raw_sync = r_sync.get_data(as_text=True)
    assert secret_key not in raw_sync

    r_job = client.post(
        "/api/jobs",
        json={
            "module_id": "phase3_hybrid_llm",
            "params": {
                "preset": "synthetic_anomaly_radar",
                "offline_only": True,
                "api_key": secret_key,
            },
        },
    )
    assert r_job.status_code == 202
    raw_job_sub = r_job.get_data(as_text=True)
    assert secret_key not in raw_job_sub
    job_id = _parse_strict_json(r_job)["job"]["job_id"]

    deadline = time.time() + 30.0
    while time.time() < deadline:
        r_poll = client.get("/api/jobs/%s" % (job_id,))
        raw_poll = r_poll.get_data(as_text=True)
        assert secret_key not in raw_poll
        st = _parse_strict_json(r_poll)["job"]["status"]
        if st in ("succeeded", "failed"):
            assert st == "succeeded"
            break
        time.sleep(0.1)


def _find_table(result, table_id):
    # type: (Dict[str, Any], str) -> Dict[str, Any]
    for tbl in result.get("tables", []):
        if tbl.get("id") == table_id:
            return tbl
    raise AssertionError("Table %r not found in result tables: %s" % (table_id, [t.get("id") for t in result.get("tables", [])]))


def _find_chart(result, chart_id):
    # type: (Dict[str, Any], str) -> Dict[str, Any]
    for ch in result.get("charts", []):
        if ch.get("id") == chart_id:
            return ch
    raise AssertionError("Chart %r not found in result charts: %s" % (chart_id, [c.get("id") for c in result.get("charts", [])]))


def _find_card(result, label_substr):
    # type: (Dict[str, Any], str) -> Dict[str, Any]
    for card in result.get("summary_cards", []):
        if label_substr in str(card.get("label", "")):
            return card
    raise AssertionError("Summary card matching %r not found in %s" % (label_substr, result.get("summary_cards", [])))


def test_regression_defect3_hybrid_anomaly_summary_and_brief(client):
    """Defect 3: anomaly_summary high_severity_count/flagged_wells, card, and real Tier 1 brief."""
    for preset in ("synthetic_anomaly_radar", "egg_cached_anomaly_advisor"):
        resp = client.post(
            "/api/modules/phase3_hybrid_llm/run",
            json={
                "preset": preset,
                "z_threshold": 2.5,
                "min_consecutive": 1,
                "rolling_window": 1,
                "offline_only": True,
            },
        )
        assert resp.status_code == 200
        res = _parse_strict_json(resp)["result"]
        alerts_tbl = _find_table(res, "hyb-alerts")
        sev_idx = alerts_tbl["columns"].index("severity")
        well_idx = alerts_tbl["columns"].index("well")
        rows = alerts_tbl["rows"]
        assert len(rows) > 0, "Expected anomaly alerts for %s" % (preset,)

        high_rows = [r for r in rows if str(r[sev_idx]).upper() == "HIGH"]
        assert len(high_rows) > 0, "Expected HIGH severity alerts for %s, got %s" % (preset, rows)
        alert_wells = set(str(r[well_idx]) for r in rows)

        anom = res["diagnostics"]["anomaly_summary"]
        assert anom["n_alerts"] == len(rows)
        assert anom["high_severity_count"] == len(high_rows) and anom["high_severity_count"] > 0
        assert isinstance(anom["flagged_wells"], list) and len(anom["flagged_wells"]) > 0
        assert set(str(w) for w in anom["flagged_wells"]) == alert_wells

        card = _find_card(res, "异常告警")
        assert str(card["value"]) == "%d / %d" % (len(rows), len(high_rows))

        brief = res.get("markdown_brief", "")
        assert "矿场注水智能诊断与配注建议简报" in brief
        assert "残差异常雷达实时告警" in brief


def test_regression_defect6_interventions_post_conversion_fwct_consistent(client):
    """Defect 6: phase2_interventions explicit conversion FWCT curve must be non-negative and match card."""
    resp = client.post(
        "/api/modules/phase2_interventions/run",
        json={
            "preset": "synthetic_interventions",
            "conversion_mode": "explicit",
            "convert_well_idx": 2,
            "convert_step": 4,
            "max_iter": 3,
        },
    )
    assert resp.status_code == 200
    res = _parse_strict_json(resp)["result"]
    fwct_chart = _find_chart(res, "intv-fwct")
    t_days = fwct_chart["x"]
    coop_series = None
    for s in fwct_chart["series"]:
        if "协同" in s["name"] or not s.get("dashed", False):
            coop_series = s["y"]
    assert coop_series is not None and len(coop_series) == len(t_days)
    for val in coop_series:
        assert 0.0 <= float(val) <= 1.0 + 1e-6, "Corrupted FWCT value: %r" % (val,)

    early_vals = [float(y) for t, y in zip(t_days, coop_series) if float(t) <= 240.0 + 1e-6]
    assert len(early_vals) >= 1
    early_max_curve = max(early_vals)
    fwct_card = _find_card(res, "早期最大 FWCT")
    assert abs(float(fwct_card["value"]) - early_max_curve) < 1e-3


def test_regression_defect7_topology_aquifer_volume_and_pruning_kept_edges(client):
    """Defect 7: dual_channel_aquifer V_aq > 0 and all_to_all_pruning p2-prune-rounds kept edges > 0."""
    resp_aq = client.post(
        "/api/modules/phase2_topology_split/run",
        json={"preset": "dual_channel_aquifer", "n_channels": 2, "include_aquifer": True, "maxiter": 4},
    )
    assert resp_aq.status_code == 200
    res_aq = _parse_strict_json(resp_aq)["result"]
    vaq_card = _find_card(res_aq, "V_aq")
    assert float(vaq_card["value"]) > 0.0, "Expected positive V_aq, got %r" % (vaq_card,)

    resp_pr = client.post(
        "/api/modules/phase2_topology_split/run",
        json={"preset": "all_to_all_pruning", "n_stages": 2, "maxiter": 4},
    )
    assert resp_pr.status_code == 200
    res_pr = _parse_strict_json(resp_pr)["result"]
    prune_tbl = _find_table(res_pr, "p2-prune-rounds")
    kept_idx = prune_tbl["columns"].index("保留边数")
    assert len(prune_tbl["rows"]) >= 1
    for row in prune_tbl["rows"]:
        assert int(row[kept_idx]) > 0, "Expected non-zero 保留边数 in p2-prune-rounds row: %r" % (row,)


def test_regression_defect8_history_relperm_param_table_populated(client):
    """Defect 8: hm-param-table rows must have non-empty parameter names and non-zero values."""
    resp = client.post(
        "/api/modules/phase1_history_relperm/run",
        json={"preset": "synthetic_dirty_twin", "relperm_mode": "swof", "maxiter": 4, "seed": 42},
    )
    assert resp.status_code == 200
    res = _parse_strict_json(resp)["result"]
    tbl = _find_table(res, "hm-param-table")
    rows = tbl["rows"]
    assert len(rows) >= 2
    for row in rows:
        pname = str(row[0]).strip()
        assert pname != "" and pname != "total_misfit", "Unexpected param row name: %r" % (row,)
    assert any(abs(float(r[1])) > 0.0 and abs(float(r[2])) > 0.0 for r in rows)


def test_regression_defect9_clrm_cycle_summary_nonzero_pred_err(client):
    """Defect 9: clrm-cycles table must report non-zero 前向预测误差."""
    resp = client.post(
        "/api/modules/phase3_clrm/run",
        json={"preset": "synthetic_clrm_twin", "n_members": 4, "n_mda": 2, "mpc_max_it": 3},
    )
    assert resp.status_code == 200
    res = _parse_strict_json(resp)["result"]
    tbl = _find_table(res, "clrm-cycles")
    pred_idx = tbl["columns"].index("前向预测误差")
    assert len(tbl["rows"]) >= 1
    assert any(abs(float(r[pred_idx])) > 0.0 for r in tbl["rows"]), (
        "Expected non-zero 前向预测误差 in clrm-cycles: %r" % (tbl["rows"],)
    )
