"""Black-box acceptance tests for pymrst.web R1 reports API & 25 protected files."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pytest

from pymrst.torch_physics import TORCH_AVAILABLE
from pymrst.web import create_app


REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_CORE_SHA256 = {
    "pymrst/ad/adi.py": "b35fc5ea4b82b335ad60d37dd1cd3f6081284b01ebfc6fdecb39087b3918ca2c",
    "pymrst/ad/adjoint.py": "e93d5a88948f793d5fe81fae79cb0159c6ab556d01a92688340250c1728ba127",
    "pymrst/ad/fluid.py": "bc09012baac91d411a8cdb99aa3527765043b801fc6cb77a8d6d1694cf1fe73e",
    "pymrst/ad/oilwater.py": "28f0bfdf0eceac84f9ff6702bbe5ca897965464ba57b0191c6987626728f37eb",
    "pymrst/ad/operators.py": "ac4acc2938bdb8a16331b8d8ffcca42ce5162387587fb03adf6801b01ac67d34",
    "pymrst/ad/solver.py": "1fd0057fc25ffd200c411df6160a5e8a73f2ece92304b5a3534ed004fa95e563",
    "pymrst/ad/__init__.py": "f1f9880c75e85a56372265c9c97ac8725ba18a6bea0f63ab142b349efd072fd0",
    "pymrst/network/gpsnet.py": "9af54e5a212f96970a10d58a228f89784444416400574b410f8df7764618d76c",
    "pymrst/network/network.py": "30f5ee279375b2ec7687c02e15079754acd2361c8783c1744e253deb3fa6dd23",
    "pymrst/network/__init__.py": "17386035dd30fbde366bcb4bd4f611c65b88298b1182eb5f81dfef1032ee8eb1",
}

EXPECTED_BASELINE_REPORT_SHA256 = {
    "reports/egg_gpsnet_123/REPORT.md": "e842a276a6ce8a0843b15b43ed2c710aedb42b7d292fc691d941a83f785a8473",
    "reports/egg_gpsnet_123/metrics.json": "e31505c83679739a01a50f4f1e9964e08e3bc1308ed5f7a11865ea7738ba3cdd",
    "reports/egg_gpsnet_123/calibrated_parameters.csv": "d28eb253d7107c94bf0931958d03f7671060eb70ecdb0f8f7e91ce13c84216d3",
    "reports/egg_gpsnet_123/calibration_checkpoint.json": "d15a307a53a3e32ada24994280b2fa09039cec1175a879224b696242cd664c3f",
    "reports/egg_gpsnet_123/calibration_history.csv": "d6dcb621a4da993c48ed32b64a6ecb28de8868a72d6f6bc7e92b6bc0a0cb40be",
    "reports/egg_gpsnet_123/trajectories.npz": "ccae72276267ad05e40124797984a080f7a02d0bdb2293a720cb99638824cde0",
    "reports/egg_gpsnet_123/plots/calibrated_parameters.png": "a2bb8b46ff9029d24b030bb26e192f67873d887ec9565b2ae1ffd2d90ec04cbb",
    "reports/egg_gpsnet_123/plots/calibration_convergence.png": "43677d4ba175638ef25f809e72b090a8f57371065389c0725ce4ad1ba51d453b",
    "reports/egg_gpsnet_123/plots/field_rates_watercut_bhp.png": "eb102bec8f22abcf491f27797397e66905987784b94ac1ab8e1164c23cba0a6d",
    "reports/egg_gpsnet_123/plots/injectors_bhp.png": "c2ccd32c9569461ae2b0ec5bddc6b1dd15a418a636403c5df990f3a08b1eedbe",
    "reports/egg_gpsnet_123/plots/injectors_qw.png": "a18057ebbbf1291ba9c845264d425230052c7c4ae1e4f344efe6e8518c48843e",
    "reports/egg_gpsnet_123/plots/producers_bhp.png": "4b025cf918e0fa1accb1d9036ed7b7110c631769e8cebaa760a3c65ca504c353",
    "reports/egg_gpsnet_123/plots/producers_qo.png": "dfedf3331419af32c3dd60107ed50d6da036845de79fc1d3e1f803abad6c660d",
    "reports/egg_gpsnet_123/plots/producers_qw.png": "cf02736a05a8cbe7ACda26ca82b14a10a579ff14bc21ff53efb4ce706d3edc81".lower(),
    "reports/egg_gpsnet_123/plots/producers_watercut.png": "f0d70a879e1173ca964c898afb4ce732c7bd9d2927b487a4a9486fcaa44ece99",
}

EXPECTED_REPORT_IDS = [
    "egg_gpsnet_123",
    "egg_npv_opt_123",
    "egg_gpsnet_robust_relperm_123",
    "egg_gpsnet_phase2",
    "dual_channel_aquifer",
    "egg_phase2_interventions_123",
    "egg_robust_opt_123",
    "egg_clrm_123",
    "egg_hybrid_phase3_123",
]


def _sha256_file(path):
    # type: (Path) -> str
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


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


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_25_protected_files_sha256_unchanged():
    assert len(EXPECTED_CORE_SHA256) == 10
    assert len(EXPECTED_BASELINE_REPORT_SHA256) == 15

    for rel_path, expected in EXPECTED_CORE_SHA256.items():
        full = REPO_ROOT / rel_path
        assert full.is_file(), "Missing protected core file: %s" % (rel_path,)
        actual = _sha256_file(full)
        assert actual == expected.lower(), "Core file modified: %s" % (rel_path,)

    baseline_dir = REPO_ROOT / "reports" / "egg_gpsnet_123"
    actual_files = []
    for root, _, filenames in os.walk(str(baseline_dir)):
        for fn in filenames:
            rel = Path(root, fn).relative_to(REPO_ROOT).as_posix()
            actual_files.append(rel)
    assert len(actual_files) == 15, "Unexpected file count in reports/egg_gpsnet_123: %s" % (actual_files,)
    assert set(actual_files) == set(EXPECTED_BASELINE_REPORT_SHA256.keys())

    for rel_path, expected in EXPECTED_BASELINE_REPORT_SHA256.items():
        full = REPO_ROOT / rel_path
        actual = _sha256_file(full)
        assert actual == expected.lower(), "Baseline report file modified: %s" % (rel_path,)


def test_static_root_serves_local_html_without_cdn(client):
    resp = client.get("/")
    assert resp.status_code == 200
    ctype = resp.headers.get("Content-Type", "")
    assert "text/html" in ctype
    html = resp.get_data(as_text=True)
    assert "<html" in html.lower()
    for forbidden in ("fonts.googleapis.com", "cdn.jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com", "https://", "http://"):
        assert forbidden not in html, "External reference %r found in index.html" % (forbidden,)


def test_health_and_integrity_endpoints(client):
    resp_h = client.get("/api/health")
    assert resp_h.status_code == 200
    health = _parse_strict_json(resp_h)
    assert health["ok"] is True
    assert str(health["python_version"]).startswith("3.7.")
    assert health["torch_available"] is bool(TORCH_AVAILABLE)
    assert health["protected_files_intact"] is True
    summary = health["protected_summary"]
    assert summary["total"] == 25
    assert summary["matched"] == 25
    assert summary["mismatched"] == []
    assert health["reports_count"] == 9
    assert health["modules_count"] == 8

    resp_i = client.get("/api/integrity")
    assert resp_i.status_code == 200
    integ = _parse_strict_json(resp_i)
    assert integ["ok"] is True
    assert integ["all_match"] is True
    assert integ["core_all_match"] is True
    assert integ["baseline_report_all_match"] is True
    files = integ["files"]
    assert isinstance(files, list)
    assert len(files) == 25
    seen_paths = set()
    for entry in files:
        assert entry["group"] in ("core", "baseline_report")
        assert entry["match"] is True
        assert entry["actual"].lower() == entry["expected"].lower()
        seen_paths.add(entry["path"])
    assert seen_paths == set(EXPECTED_CORE_SHA256.keys()) | set(EXPECTED_BASELINE_REPORT_SHA256.keys())


def test_guide_endpoint(client):
    resp = client.get("/api/guide")
    assert resp.status_code == 200
    data = _parse_strict_json(resp)
    assert data["ok"] is True
    assert data["path"] == "docs/GPSNet_项目全景与进展通俗指南.md"
    assert isinstance(data["title"], str) and len(data["title"]) > 0
    assert isinstance(data["markdown"], str) and "GPSNet" in data["markdown"]
    assert isinstance(data["toc"], list) and len(data["toc"]) > 0
    for item in data["toc"]:
        assert isinstance(item["level"], int)
        assert isinstance(item["text"], str) and len(item["text"]) > 0
        assert isinstance(item["anchor"], str) and len(item["anchor"]) > 0
    assert isinstance(data["size_bytes"], int) and data["size_bytes"] > 40000


def test_reports_list_all_nine_and_protection_flags(client):
    resp = client.get("/api/reports")
    assert resp.status_code == 200
    data = _parse_strict_json(resp)
    assert data["ok"] is True
    reports = data["reports"]
    assert isinstance(reports, list)
    assert len(reports) == 9
    ids = [r["id"] for r in reports]
    assert set(ids) == set(EXPECTED_REPORT_IDS)

    for rep in reports:
        assert isinstance(rep["title"], str) and len(rep["title"]) > 0
        assert isinstance(rep["phase"], str) and len(rep["phase"]) > 0
        assert isinstance(rep["summary"], str) and len(rep["summary"]) > 0
        assert rep["is_protected"] is (rep["id"] == "egg_gpsnet_123")
        assert isinstance(rep["files"], dict)
        for key in ("markdown", "csv", "json", "plots"):
            assert key in rep["files"]
            assert isinstance(rep["files"][key], list)
        assert len(rep["files"]["plots"]) >= 1
        assert isinstance(rep["kpis"], dict)


@pytest.mark.parametrize("report_id", EXPECTED_REPORT_IDS)
def test_report_detail_sanitized_json_csv_and_plots(client, report_id):
    resp = client.get("/api/reports/%s" % (report_id,))
    assert resp.status_code == 200
    data = _parse_strict_json(resp)
    assert data["ok"] is True
    rep = data["report"]
    assert rep["id"] == report_id
    assert rep["is_protected"] is (report_id == "egg_gpsnet_123")
    assert isinstance(rep["report_md"], str) and len(rep["report_md"]) > 50
    assert isinstance(rep["metrics"], dict) and len(rep["metrics"]) > 0
    assert isinstance(rep["normalized_kpis"], dict)
    assert isinstance(rep["csv_files"], list) and len(rep["csv_files"]) >= 1
    assert isinstance(rep["plots"], list) and len(rep["plots"]) >= 1

    if report_id == "egg_hybrid_phase3_123":
        assert isinstance(rep.get("brief_md"), str) and len(rep["brief_md"]) > 50
        assert isinstance(rep.get("diagnosis_packet"), dict) and len(rep["diagnosis_packet"]) > 0

    if report_id in (
        "egg_npv_opt_123",
        "egg_phase2_interventions_123",
        "egg_robust_opt_123",
        "egg_clrm_123",
        "egg_hybrid_phase3_123",
    ):
        npv_val = rep["normalized_kpis"].get("primary_npv_musd")
        assert isinstance(npv_val, (int, float)) and not isinstance(npv_val, bool)
        assert npv_val > 0.0

    # Verify first CSV file parses cleanly and respects limit
    first_csv = rep["csv_files"][0]["name"]
    csv_resp = client.get("/api/reports/%s/csv/%s?limit=3" % (report_id, first_csv))
    assert csv_resp.status_code == 200
    csv_data = _parse_strict_json(csv_resp)
    assert csv_data["ok"] is True
    assert csv_data["report_id"] == report_id
    assert csv_data["filename"] == first_csv
    assert isinstance(csv_data["columns"], list) and len(csv_data["columns"]) >= 1
    assert isinstance(csv_data["rows"], list) and len(csv_data["rows"]) <= 3
    for row in csv_data["rows"]:
        assert len(row) == len(csv_data["columns"])
    assert csv_data["total_rows"] >= len(csv_data["rows"])
    assert csv_data["truncated"] is (csv_data["total_rows"] > 3)

    # Verify first PNG plot returns 200 image/png with valid PNG signature
    first_plot = rep["plots"][0]
    plot_url = first_plot["url"]
    png_resp = client.get(plot_url)
    assert png_resp.status_code == 200
    assert png_resp.headers.get("Content-Type", "").startswith("image/png")
    assert png_resp.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_unknown_report_and_path_traversal_defense(client):
    r_missing = client.get("/api/reports/unknown_report_xyz")
    assert r_missing.status_code == 404
    err = _parse_strict_json(r_missing)
    assert err["ok"] is False
    assert "error" in err and "message" in err

    traversal_paths = [
        "/api/reports/egg_gpsnet_123/plots/../../pymrst/ad/adi.py",
        "/api/reports/egg_gpsnet_123/plots/%2e%2e%2fmetrics.json",
        "/api/reports/egg_gpsnet_123/plots/metrics.json",
        "/api/reports/egg_gpsnet_123/plots/trajectories.npz",
        "/api/reports/egg_gpsnet_123/csv/../../pymrst/ad/adi.py",
        "/api/reports/egg_gpsnet_123/csv/metrics.json",
        "/api/reports/egg_gpsnet_123/csv/nonexistent.csv",
        "/api/reports/egg_gpsnet_123/plots/nonexistent.png",
    ]
    for path in traversal_paths:
        resp = client.get(path)
        assert resp.status_code in (400, 404), "Unexpected status %d for %s" % (resp.status_code, path)
        err_body = _parse_strict_json(resp)
        assert err_body["ok"] is False


def test_reports_compare_success_dedup_and_validation_errors(client):
    # 1. Valid 2-report compare including egg_npv_opt_123 (Infinity sanitized)
    r2 = client.post(
        "/api/reports/compare",
        json={"report_ids": ["egg_gpsnet_123", "egg_npv_opt_123"]},
    )
    assert r2.status_code == 200
    d2 = _parse_strict_json(r2)
    assert d2["ok"] is True
    assert d2["report_ids"] == ["egg_gpsnet_123", "egg_npv_opt_123"]
    assert len(d2["items"]) == 2
    assert isinstance(d2["kpi_matrix"], dict)
    assert isinstance(d2["kpi_matrix"]["columns"], list)
    assert isinstance(d2["kpi_matrix"]["rows"], list)

    # 2. Order-preserving deduplication
    r_dup = client.post(
        "/api/reports/compare",
        json={"report_ids": ["egg_hybrid_phase3_123", "egg_clrm_123", "egg_hybrid_phase3_123"]},
    )
    assert r_dup.status_code == 200
    d_dup = _parse_strict_json(r_dup)
    assert d_dup["report_ids"] == ["egg_hybrid_phase3_123", "egg_clrm_123"]
    assert len(d_dup["items"]) == 2

    # 3. Full 9-report compare
    r_all = client.post("/api/reports/compare", json={"report_ids": EXPECTED_REPORT_IDS})
    assert r_all.status_code == 200
    d_all = _parse_strict_json(r_all)
    assert len(d_all["items"]) == 9

    # 4. Unknown report ID -> 404
    r_unk = client.post(
        "/api/reports/compare",
        json={"report_ids": ["egg_gpsnet_123", "does_not_exist"]},
    )
    assert r_unk.status_code == 404
    assert _parse_strict_json(r_unk)["ok"] is False

    # 5. Less than 2 unique reports -> 422
    for bad_ids in ([], ["egg_gpsnet_123"], ["egg_gpsnet_123", "egg_gpsnet_123"]):
        r_few = client.post("/api/reports/compare", json={"report_ids": bad_ids})
        assert r_few.status_code == 422
        assert _parse_strict_json(r_few)["ok"] is False

    # 6. Invalid types / non-object JSON -> 400 or 422
    for bad_payload in ({"report_ids": "egg_gpsnet_123"}, {"report_ids": [123, "egg_gpsnet_123"]}, {}):
        r_bad = client.post("/api/reports/compare", json=bad_payload)
        assert r_bad.status_code == 422
        assert _parse_strict_json(r_bad)["ok"] is False

    r_list_body = client.post(
        "/api/reports/compare",
        data=json.dumps(["egg_gpsnet_123", "egg_npv_opt_123"]),
        content_type="application/json",
    )
    assert r_list_body.status_code in (400, 422)
    assert _parse_strict_json(r_list_body)["ok"] is False
