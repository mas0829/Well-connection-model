"""Comprehensive API, security, Python 3.7 guardrail, and closed-loop lineage tests for pymrst/web Studio."""

from __future__ import absolute_import

import io
import json
from pathlib import Path
import socket
import threading
import time

import numpy as np
import pytest

from pymrst.ad.adjoint import SimulationSetup
from pymrst.io import init_eclipse_problem_ad, read_eclipse_deck
from pymrst.opt.ensemble import build_real_3d_gpsnet_ensemble
from pymrst.opt.hybrid_residual import WellTrajectoryData
from pymrst.opt.llm_advisor import build_diagnosis_packet, query_llm_advisor
from pymrst.opt.network_topology import build_dead_end_free_gpsnet
from pymrst.torch_physics.hybrid_bridge import TORCH_AVAILABLE
from pymrst.units import day
from pymrst.web import create_app, projects_service
from pymrst.web.projects_service import (
    audit_eclipse_deck,
    create_synthetic_real_format_deck,
    load_artifact_payload,
)
from pymrst.web.runners import JobContext, submit_custom_job
from pymrst.web.safety import PathSafetyError, scan_eclipse_includes_safe, verify_protected_files


@pytest.fixture()
def studio_client(tmpdir):
    ws = Path(str(tmpdir)) / "workspaces"
    app = create_app(workspaces_root=ws)
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, ws


def test_phase_a_project_crud_job_cancel_sse_and_422_error_fields(studio_client):
    client, _ws = studio_client

    # Create project with invalid slug -> 422
    r_bad = client.post("/api/projects", json={"name": "../bad slug!", "template": "synthetic_demo"})
    assert r_bad.status_code == 422

    # Create project cleanly
    r_cr = client.post("/api/projects", json={"name": "field_alpha", "template": "synthetic_demo"})
    assert r_cr.status_code == 201
    assert r_cr.get_json()["project"]["project_id"] == "field_alpha"

    # Duplicate project -> 409
    r_dup = client.post("/api/projects", json={"name": "field_alpha", "template": "synthetic_demo"})
    assert r_dup.status_code == 409

    # List projects -> 200
    r_ls = client.get("/api/projects")
    assert r_ls.status_code == 200
    assert any(p["project_id"] == "field_alpha" for p in r_ls.get_json()["projects"])

    # Cooperative job cancellation & delete guard (409 while running)
    started_ev = threading.Event()
    release_ev = threading.Event()

    def _slow_worker(ctx: JobContext):
        started_ev.set()
        for idx in range(30):
            ctx.check_cancelled()
            ctx.update_progress(stage="iter", iter_num=idx + 1, max_iter=30, metric_label="misfit", metric_val=1.0 / (idx + 1))
            time.sleep(0.05)
        release_ev.set()
        return {"done": True}

    submitted = submit_custom_job("test_slow_job", {"note": "x"}, _slow_worker, project_id="field_alpha")
    jid = submitted["job"]["job_id"]
    assert started_ev.wait(timeout=5.0)

    # Deleting project while job active -> 409 Conflict
    r_del_busy = client.delete("/api/projects/field_alpha")
    assert r_del_busy.status_code == 409

    # Cancel active job -> 202 (or 200 if transitioned fast)
    r_can = client.post("/api/jobs/{}/cancel".format(jid))
    assert r_can.status_code in (200, 202)

    # Wait until cancelled & inspect SSE stream
    for _ in range(40):
        st = client.get("/api/jobs/{}".format(jid)).get_json()["job"]["status"]
        if st == "cancelled":
            break
        time.sleep(0.05)
    assert client.get("/api/jobs/{}".format(jid)).get_json()["job"]["status"] == "cancelled"

    # Cancelling terminal job -> 409
    r_can2 = client.post("/api/jobs/{}/cancel".format(jid))
    assert r_can2.status_code == 409

    r_sse = client.get("/api/jobs/{}/stream".format(jid))
    assert r_sse.status_code == 200
    assert "text/event-stream" in r_sse.mimetype
    assert b"event: done" in r_sse.data

    # Error fields on Stage 1 calibration validation -> 422
    r_422 = client.post(
        "/api/projects/field_alpha/stage1/calibrate",
        json={
            "deck_artifact_id": "",
            "obs_artifact_id": "",
            "relperm": {
                "mode": "corey",
                "active_params": ["swcr", "sowcr", "nw"],
                "box_lims": {"swcr": [0.4, 0.6], "sowcr": [0.4, 0.6], "nw": [0.5, 2.0]},
            },
        },
    )
    assert r_422.status_code == 422
    body_422 = r_422.get_json()
    assert body_422["ok"] is False
    assert isinstance(body_422.get("error_fields"), list) and len(body_422["error_fields"]) >= 3

    # Delete project cleanly once idle -> 200
    r_del_ok = client.delete("/api/projects/field_alpha")
    assert r_del_ok.status_code == 200


def test_eclipse_include_traversal_guard_and_deck_auditor(tmpdir):
    root = Path(str(tmpdir)) / "proj_uploads"
    root.mkdir(parents=True, exist_ok=True)
    outside = Path(str(tmpdir)) / "secret.inc"
    outside.write_text("PERMX\n 100.0 /\n", encoding="utf-8")

    # 1) Traversal '..' rejected
    bad1 = root / "bad1.DATA"
    bad1.write_text("RUNSPEC\nGRID\nINCLUDE\n '../secret.inc' /\n", encoding="utf-8")
    with pytest.raises(PathSafetyError):
        scan_eclipse_includes_safe(bad1, root)

    # 2) Drive-qualified path rejected
    bad2 = root / "bad2.DATA"
    bad2.write_text("RUNSPEC\nGRID\nINCLUDE\n 'C:/Windows/win.ini' /\n", encoding="utf-8")
    with pytest.raises(PathSafetyError):
        scan_eclipse_includes_safe(bad2, root)

    # 3) Deck Auditor catches EDIT + UnhandledKeywords + WPIMULT + SATNUM > 1 + GAS
    aud_file = root / "AUDIT.DATA"
    aud_file.write_text(
        "RUNSPEC\nOIL\nWATER\nGAS\nEDIT\n  DUMMY\nREGIONS\nSATNUM\n  1 2 /\n",
        encoding="utf-8",
    )
    fake_deck = {
        "UnhandledKeywords": ["DUMMY_KW"],
        "GRID": {},
        "REGIONS": {"SATNUM": np.array([1, 2, 3])},
        "RUNSPEC": {"GAS": True},
        "PROPS": {"SGOF": []},
        "SCHEDULE": {"control": [{"WPIMULT": [["W1", 0.5]]}]},
    }
    warns = audit_eclipse_deck([aud_file], fake_deck, None)
    codes = {w["code"] for w in warns}
    assert "EDIT_SECTION_SKIPPED" in codes
    assert "UNHANDLED_KEYWORDS" in codes
    assert "WPIMULT_IGNORED" in codes
    assert "PORV_DERIVED_FROM_GEOM" in codes
    assert "MULTI_REGION_SINGLE_FALLBACK" in codes
    assert "THREE_PHASE_GAS_IGNORED" in codes


def test_real_3d_gpsnet_ensemble_and_python37_socket_timeout_fallback(monkeypatch, tmpdir):
    td = Path(str(tmpdir)) / "real_ens"
    dpath, ppath, _ = create_synthetic_real_format_deck(td)
    raw = read_eclipse_deck(dpath)
    s0, m, sch = init_eclipse_problem_ad(raw)
    setup = SimulationSetup(model=m, schedule=sch, state0=s0)
    wells = list(sch.control[0].W or [])
    inj = [i for i, w in enumerate(wells) if int(w.sign) > 0]
    prod = [i for i, w in enumerate(wells) if int(w.sign) < 0]
    edges = np.array([(u, v) for u in inj for v in prod], dtype=np.intp)
    gpsnet = build_dead_end_free_gpsnet(
        m,
        wells,
        edges=edges,
        n_interior=4,
        p0=float(np.mean(s0.pressure)),
        s0=np.mean(s0.s, axis=0),
        fluid=m.fluid,
    )

    # Disallow silent fallback by default
    with pytest.raises(FileNotFoundError):
        build_real_3d_gpsnet_ensemble(dpath, setup, gpsnet, [], allow_fallback=False)

    # Real PERM*.INC builds real_3d_gpsnet ensemble cleanly
    ens = build_real_3d_gpsnet_ensemble(
        dpath, setup, gpsnet, [ppath, ppath, ppath, ppath], n_train=2, n_test=2, allow_fallback=False
    )
    assert ens.source == "real_3d_gpsnet"
    assert len(ens.members) == 4

    # Python 3.7 socket.timeout during HTTP advisor call degrades to offline_fallback without leaking secret
    import urllib.request

    def _raise_timeout(*args, **kwargs):
        raise socket.timeout("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_timeout)
    pkt = build_diagnosis_packet(field_name="TestField", horizon_days=360.0)
    adv = query_llm_advisor(
        pkt,
        offline_only=False,
        api_url="https://api.example.invalid/v1/chat/completions",
        api_key="sk-secret-key-xyz",
        model="test-model",
        timeout_s=1.0,
    )
    assert adv["mode"] == "offline_fallback"
    assert "sk-secret-key-xyz" not in json.dumps(adv)


def test_full_closed_loop_stage0_to_stage4_lineage_and_redaction(studio_client):
    client, _ws = studio_client
    assert TORCH_AVAILABLE is False

    # Create project
    assert client.post("/api/projects", json={"name": "closed_loop_demo", "template": "synthetic_demo"}).status_code == 201

    # Stage 0: Import real-format ECLIPSE .DATA + PERM.INC
    r_s0 = client.post("/api/projects/closed_loop_demo/io/import-deck", json={"use_synthetic_demo": True})
    assert r_s0.status_code == 200
    d0 = r_s0.get_json()
    deck_aid = d0["artifact_id"]
    assert d0["grid_summary"]["n_active_cells"] == 36
    assert len(d0["schedule_summary"]["wells"]) == 4

    # Paginated artifact /series read on deck_model
    r_ser = client.get("/api/projects/closed_loop_demo/artifacts/{}/series?wells=PROD1,PROD2&stride=2".format(deck_aid))
    assert r_ser.status_code == 200
    assert r_ser.get_json()["series"]["well_names"] == ["PROD1", "PROD2"]

    # Stage 1B: Import dirty CSV observations + mask outliers
    r_obs = client.post(
        "/api/projects/closed_loop_demo/observations/import",
        json={"deck_artifact_id": deck_aid, "source": "synthetic_dirty", "outlier_z_thresh": 4.0},
    )
    assert r_obs.status_code == 200
    obs_data = r_obs.get_json()
    obs_aid = obs_data["obs_artifact_id"]
    assert obs_data["qc_summary"]["n_outliers"] >= 2
    assert len(obs_data["qc_summary"]["shutin_conflicts"]) >= 1

    r_mask = client.patch(
        "/api/projects/closed_loop_demo/observations/{}/masks".format(obs_aid),
        json={"mask_outliers": True, "mask_shutin_bhp": True},
    )
    assert r_mask.status_code == 200
    obs_masked_aid = r_mask.get_json()["obs_artifact_id"]

    # Stage 1C: Joint HM + RelPerm calibration (sync + progress check)
    r_cal = client.post(
        "/api/projects/closed_loop_demo/stage1/calibrate",
        json={
            "deck_artifact_id": deck_aid,
            "obs_artifact_id": obs_masked_aid,
            "topology_init": {"mode": "all_to_all", "nc_per_edge": 4},
            "calibrator": {"maxiter": 6},
            "relperm": {"mode": "swof", "active_params": ["swcr", "sowcr", "krw", "kro"]},
            "async": False,
        },
    )
    assert r_cal.status_code == 200
    cal_data = r_cal.get_json()
    cal_aid = cal_data["cal_artifact_id"]
    assert len(cal_data["relperm_curves"]["sw"]) > 10
    assert len(cal_data["per_well"]["wells"]) == 4

    # Stage 2A: Build custom DeadEndFreeGPSNet with dual channel + virtual aquifer
    r_topo = client.post(
        "/api/projects/closed_loop_demo/stage2/topology/build",
        json={
            "deck_artifact_id": deck_aid,
            "edges": [
                {"u": 0, "v": 2, "n_channels": 2},
                {"u": 0, "v": 3, "n_channels": 1},
                {"u": 1, "v": 2, "n_channels": 1},
                {"u": 1, "v": 3, "n_channels": 1},
            ],
            "n_interior": 4,
            "aquifer": {"enabled": True, "pv_aq": 40000.0, "T_aq": 1.0e-11, "targets": "producers"},
        },
    )
    assert r_topo.status_code == 200
    topo_data = r_topo.get_json()
    assert topo_data["validation"]["n_deg0_non_well"] == 0
    assert topo_data["validation"]["n_deg1_non_well"] == 0
    topo_aid = topo_data["net_artifact_id"]

    # Stage 2B: Sparse L1 pruning + refit
    r_prune = client.post(
        "/api/projects/closed_loop_demo/stage2/prune-refit",
        json={
            "net_artifact_id": topo_aid,
            "obs_artifact_id": obs_masked_aid,
            "pruning_config": {"n_prune_rounds": 1, "sparse_maxiter": 5, "refit_maxiter": 5},
            "async": False,
        },
    )
    assert r_prune.status_code == 200
    pruned_aid = r_prune.get_json()["pruned_net_artifact_id"]

    # Stage 2C: Split factors + 4-CSV export download
    r_sf = client.post(
        "/api/projects/closed_loop_demo/stage2/split-factors",
        json={"net_artifact_id": pruned_aid, "phase": "water", "n_stages": 2, "include_aquifer": True},
    )
    assert r_sf.status_code == 200
    sf_data = r_sf.get_json()
    assert len(sf_data["csv_download_urls"]) == 4
    first_dl_url = next(iter(sf_data["csv_download_urls"].values()))
    r_dl = client.get(first_dl_url)
    assert r_dl.status_code == 200
    assert len(r_dl.data) > 10

    # Stage 3A: NPV / Redline / Rate optimization + 3D fine-grid check
    r_s3a = client.post(
        "/api/projects/closed_loop_demo/stage3/optimize-controls",
        json={
            "net_artifact_id": pruned_aid,
            "control_spec": {"n_ctrl_periods": 3, "rate_bounds_per_inj": [[5.0, 150.0], [5.0, 150.0]]},
            "solver": {"method": "ks_slsqp", "max_it": 3},
            "validate_on_3d": True,
            "async": False,
        },
    )
    assert r_s3a.status_code == 200
    s3a_data = r_s3a.get_json()
    assert s3a_data["validation_3d"] is not None
    assert len(s3a_data["channeling_table"]) >= 1

    # Stage 3B: Time-varying interventions + conversion screening
    r_s3b = client.post(
        "/api/projects/closed_loop_demo/stage3/optimize-interventions",
        json={
            "net_artifact_id": pruned_aid,
            "conversion": {"mode": "screen_candidates"},
            "max_iter": 3,
            "async": False,
        },
    )
    assert r_s3b.status_code == 200
    assert "net_npv_musd" in r_s3b.get_json()["capex_breakdown"]

    # Stage 4A: Ensemble builder (no silent fallback check + perturbed build) & Robust Opt
    r_ens_bad = client.post(
        "/api/projects/closed_loop_demo/stage4/ensemble/build",
        json={"net_artifact_id": pruned_aid, "mode": "real_3d_perm", "perm_files": [], "allow_fallback": False},
    )
    assert r_ens_bad.status_code == 422

    r_ens = client.post(
        "/api/projects/closed_loop_demo/stage4/ensemble/build",
        json={"net_artifact_id": pruned_aid, "mode": "perturbed", "n_train": 3, "n_test": 2},
    )
    assert r_ens.status_code == 200
    ens_aid = r_ens.get_json()["ens_artifact_id"]

    r_rob = client.post(
        "/api/projects/closed_loop_demo/stage4/robust-opt",
        json={"ens_artifact_id": ens_aid, "method": "adjoint_ks", "max_it": 2, "async": False},
    )
    assert r_rob.status_code == 200
    rob_data = r_rob.get_json()
    assert len(rob_data["fan_charts"]["fopr"]["p50"]) == 12

    # Stage 4B: CLRM ES-MDA + MPC
    r_clrm = client.post(
        "/api/projects/closed_loop_demo/stage4/clrm/run",
        json={"ens_artifact_id": ens_aid, "clrm_cfg": {"n_mda": 2, "mpc_max_it": 2}, "async": False},
    )
    assert r_clrm.status_code == 200
    assert len(r_clrm.get_json()["cycles"]) >= 2

    # Stage 4C: Hybrid MLP + .npz parity < 1e-12 + Anomaly Radar & secret redaction
    r_hyb = client.post(
        "/api/projects/closed_loop_demo/stage4/hybrid/train-and-opt",
        json={"net_artifact_id": pruned_aid, "mlp_cfg": {"n_members": 2, "max_iter": 20}, "opt_cfg": {"max_iter": 2}, "async": False},
    )
    assert r_hyb.status_code == 200
    hyb_data = r_hyb.get_json()
    hyb_aid = hyb_data["hybrid_artifact_id"]
    assert hyb_data["bridge_parity"]["torch_available"] is False
    assert hyb_data["bridge_parity"]["npz_parity_max_diff"] < 1e-12
    assert hyb_data["bridge_parity"]["physics_violations"] == 0

    r_dl_npz = client.get(hyb_data["bridge_parity"]["npz_download_url"])
    assert r_dl_npz.status_code == 200
    assert r_dl_npz.data[:2] == b"PK"

    r_llm = client.post(
        "/api/projects/closed_loop_demo/stage4/llm-diagnose",
        json={
            "hybrid_artifact_id": hyb_aid,
            "anomaly_cfg": {"z_threshold": 2.0, "min_consecutive": 1, "inject_demo_anomaly": True},
            "advisor_cfg": {"offline_only": False, "api_url": "https://127.0.0.1:9/bad", "api_key": "sk-topsecret-never-leak"},
        },
    )
    assert r_llm.status_code == 200
    llm_json = json.dumps(r_llm.get_json())
    assert "sk-topsecret-never-leak" not in llm_json

    # Verify disk unpickling works after clearing in-memory payload cache
    projects_service._PAYLOAD_CACHE.clear()
    reloaded_cal = load_artifact_payload("closed_loop_demo", cal_aid, workspaces_root=_ws)
    assert np.isfinite(float(reloaded_cal["setup"].model.fluid.krW(0.5)))

    # Check non-empty artifact lineage DAG & strict 25-file integrity
    arts = client.get("/api/projects/closed_loop_demo/artifacts").get_json()["artifacts"]
    assert len(arts) >= 9
    assert verify_protected_files()["all_match"] is True
