"""Tests for Phase 3 item (2): Hybrid GPSNet residual MLP, PyTorch bridge & LLM advisor."""

from __future__ import annotations

import json
from typing import Any, List, Tuple

import numpy as np
import pytest

from pymrst.ad import (
    ADIFluid,
    Schedule,
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
)
from pymrst.core import cart_grid, compute_geometry, make_rock, vertical_well
from pymrst.opt import (
    BlackBoxWellEnsemble,
    HybridResidualEnsemble,
    InjectorRateControlSpec,
    ReservoirDiagnosisPacket,
    SmoothResidualMLP,
    WellTrajectoryData,
    build_dead_end_free_gpsnet,
    build_diagnosis_packet,
    build_llm_prompt,
    dead_end_free_simulation_setup,
    detect_residual_anomalies,
    fast_simulate_schedule_ad,
    generate_offline_chinese_brief,
    make_hybrid_adjoint_ks_eval,
    optimize_hybrid_controls,
    query_llm_advisor,
)
from pymrst.torch_physics import (
    TORCH_AVAILABLE,
    TorchHybridResidualModule,
    export_hybrid_mlp_weights,
    load_hybrid_weights_npz,
    reconstruct_smooth_mlp,
    save_hybrid_weights_npz,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise


def _make_mini_setup(*, n_steps: int = 10, dt_days: float = 25.0) -> Tuple[Any, Any, Schedule]:
    with gravity_context("reset", "off"):
        G = compute_geometry(cart_grid([8, 8, 1], [400.0, 400.0, 15.0]))
        rock = make_rock(G, 250.0 * milli * darcy, 0.22)
        fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[0.8 * centi * poise, 2.2 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            s_min=[0.1, 0.15],
            c=[4e-5 / barsa, 2e-5 / barsa],
            p_ref=120.0 * barsa,
            c_r=1e-5 / barsa,
        )
        model_true = TwoPhaseOilWaterModel(
            G, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-8
        )
        W: List[Any] = []
        W = vertical_well(
            W, G, rock, 0, 0, [0], radius=0.1, well_type="rate", val=45.0 / day,
            comp_i=[1.0, 0.0], name="INJ1", sign=1, lims={"rate": 45.0 / day, "bhp": 420.0 * barsa},
        )
        W = vertical_well(
            W, G, rock, 7, 0, [0], radius=0.1, well_type="rate", val=35.0 / day,
            comp_i=[1.0, 0.0], name="INJ2", sign=1, lims={"rate": 35.0 / day, "bhp": 420.0 * barsa},
        )
        W = vertical_well(
            W, G, rock, 0, 7, [0], radius=0.1, well_type="bhp", val=90.0 * barsa,
            comp_i=[0.0, 1.0], name="PROD1", sign=-1,
        )
        W = vertical_well(
            W, G, rock, 7, 7, [0], radius=0.1, well_type="bhp", val=90.0 * barsa,
            comp_i=[0.0, 1.0], name="PROD2", sign=-1,
        )
        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        sched = simple_schedule(dts, W=W)
        gpsnet = build_dead_end_free_gpsnet(
            model_true,
            W,
            edges=[[0, 2], [0, 3], [1, 2], [1, 3]],
            n_interior=4,
            channel_T_ratios=[3.5, 0.7, 0.8, 1.3],
            p0=120.0 * barsa,
            s0=[0.1, 0.9],
            fluid=fluid,
        )
        setup = dead_end_free_simulation_setup(gpsnet, sched)
        return gpsnet, setup, sched


def test_smooth_residual_mlp_backprop_and_input_jacobian_fd() -> None:
    """Analytic weight gradient, input Jacobian, and physical projection match FD & bounds."""
    rng = np.random.RandomState(11)
    T, d_in, n_prod, n_inj = 12, 10, 2, 2
    d_out = 2 * n_prod + n_inj
    X = rng.randn(T, d_in) * 2.0 + 1.0
    Y_phys = np.hstack(
        [
            rng.uniform(5.0, 40.0, size=(T, n_prod)),
            rng.uniform(0.0, 30.0, size=(T, n_prod)),
            rng.uniform(95.0, 140.0, size=(T, n_inj)),
        ]
    )
    Y_true = Y_phys + rng.randn(T, d_out) * 3.0
    p_stat = np.ones((T, n_prod), dtype=np.float64)
    p_stat[9:, 0] = 0.0  # shut in producer 0 near end
    out_masks = np.hstack([p_stat, p_stat, np.ones((T, n_inj), dtype=np.float64)])

    mlp = SmoothResidualMLP(
        d_in, d_out, hidden_dims=(8, 6), n_prod=n_prod, n_inj=n_inj, is_residual=True, seed=5
    )
    mlp.x_mean = np.mean(X, axis=0)
    mlp.x_std = np.std(X, axis=0) + 0.1
    mlp.y_scale = np.full(d_out, 5.0, dtype=np.float64)
    theta = mlp.get_weights() + 0.15 * rng.randn(mlp.n_weights)

    loss0, grad_w = mlp.loss_and_grad_weights(
        theta, X, Y_phys, Y_true, p_stat, out_masks, l2_reg=1e-2, fluid_cons_weight=0.1
    )
    assert np.isfinite(loss0)
    eps = 1e-6
    for idx in rng.choice(mlp.n_weights, size=min(20, mlp.n_weights), replace=False):
        tp, tm = theta.copy(), theta.copy()
        tp[idx] += eps
        tm[idx] -= eps
        lp, _ = mlp.loss_and_grad_weights(
            tp, X, Y_phys, Y_true, p_stat, out_masks, l2_reg=1e-2, fluid_cons_weight=0.1
        )
        lm, _ = mlp.loss_and_grad_weights(
            tm, X, Y_phys, Y_true, p_stat, out_masks, l2_reg=1e-2, fluid_cons_weight=0.1
        )
        fd = (lp - lm) / (2.0 * eps)
        assert np.isclose(grad_w[idx], fd, rtol=1e-5, atol=1e-7)

    # Check exact input Jacobian d(raw)/dX
    raw0, J_in = mlp.forward_and_input_jacobian(X)
    assert J_in.shape == (T, d_out, d_in)
    for k_in in range(d_in):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, k_in] += eps
        Xm[:, k_in] -= eps
        rp, _ = mlp._raw_forward_cache(Xp)
        rm, _ = mlp._raw_forward_cache(Xm)
        fd_j = (rp - rm) / (2.0 * eps)
        assert np.allclose(J_in[:, :, k_in], fd_j, rtol=1e-6, atol=1e-8)

    # Check non-negativity & shut-in zero masking
    Yh, _ = mlp.forward(X, Y_phys - 200.0, p_stat)
    assert np.all(Yh[:, : 2 * n_prod] >= 0.0)
    assert np.all(Yh[9:, 0] == 0.0)
    assert np.all(Yh[9:, n_prod] == 0.0)
    assert np.all(Yh[:, 2 * n_prod :] >= mlp.p_min_bar)


def test_hybrid_adjoint_end_to_end_central_fd_parity() -> None:
    """End-to-end Hybrid NPV & KS-FWCT adjoint gradients (incl. cum features) match central FD."""
    gpsnet, setup, _ = _make_mini_setup(n_steps=8, dt_days=25.0)
    spec = InjectorRateControlSpec(
        setup.schedule,
        n_ctrl_periods=2,
        rate_bounds=(5.0 / day, 90.0 / day),
        total_inj_max=160.0 / day,
        bhp_limit=420.0 * barsa,
    )
    # Generate 2 synthetic perturbed truth trajectories so residual MLP weights are active
    phys_list: List[WellTrajectoryData] = []
    true_list: List[WellTrajectoryData] = []
    for u_val in (0.3, 0.7):
        u_t = np.full(spec.dim, u_val, dtype=np.float64)
        sc_t = spec.schedule_from_u(u_t)
        _, st_p, rep_p = fast_simulate_schedule_ad(setup.state0, setup.model, sc_t)
        assert not rep_p["Failure"]
        p_traj = WellTrajectoryData.from_states(st_p, sc_t)
        # Perturb truth linearly + nonlinearly based on cum injection
        t_traj = WellTrajectoryData(
            dts=p_traj.dts.copy(),
            qWs=p_traj.qWs * 1.12,
            qOs=p_traj.qOs * 0.92,
            bhp=p_traj.bhp + 3.0 * barsa,
            status=p_traj.status.copy(),
            well_names=list(p_traj.well_names),
            well_signs=p_traj.well_signs.copy(),
            inj_indices=p_traj.inj_indices.copy(),
            prod_indices=p_traj.prod_indices.copy(),
        )
        phys_list.append(p_traj)
        true_list.append(t_traj)

    ens = HybridResidualEnsemble(
        hidden_dims=(12, 8), n_members=2, l2_reg=1e-3, max_iter=80, seed=7
    )
    ens.fit(phys_list, true_list)

    eval_fn = make_hybrid_adjoint_ks_eval(
        setup.model,
        setup.state0,
        spec,
        ens,
        wcut_max=0.60,
        early_window_days=180.0,
        ks_rho=30.0,
        n_wct_blocks=2,
    )
    u0 = np.array([0.45, 0.55, 0.60, 0.35], dtype=np.float64)
    ev0 = eval_fn(u0)
    assert not ev0["failed"]

    g_obj = np.asarray(ev0["grad_obj"], dtype=np.float64)
    J_ks = np.asarray(ev0["J_ks"], dtype=np.float64)
    assert g_obj.size == spec.dim
    assert J_ks.shape == (2, spec.dim)

    eps = 1e-6
    for idx in range(spec.dim):
        up, um = u0.copy(), u0.copy()
        up[idx] += eps
        um[idx] -= eps
        evp = eval_fn(up)
        evm = eval_fn(um)
        fd_obj = (float(evp["obj"]) - float(evm["obj"])) / (2.0 * eps)
        fd_ks = (np.asarray(evp["g_ks"]) - np.asarray(evm["g_ks"])) / (2.0 * eps)

        rel_obj = abs(g_obj[idx] - fd_obj) / max(abs(fd_obj), 1e2)
        assert rel_obj < 1e-4, f"Hybrid NPV adjoint mismatch idx={idx}: adj={g_obj[idx]}, fd={fd_obj}"
        for b_i in range(2):
            rel_ks = abs(J_ks[b_i, idx] - fd_ks[b_i]) / max(abs(fd_ks[b_i]), 1e-4)
            assert rel_ks < 1e-4, f"Hybrid KS[{b_i}] adjoint mismatch idx={idx}: adj={J_ks[b_i, idx]}, fd={fd_ks[b_i]}"


def test_pytorch_weight_bridge_roundtrip_and_import_guard(tmpdir: Any) -> None:
    """Exported MLP weights serialize cleanly to .npz and reconstruct bit-identical outputs."""
    rng = np.random.RandomState(3)
    mlp = SmoothResidualMLP(6, 4, hidden_dims=(10, 6), n_prod=1, n_inj=2, is_residual=True, seed=9)
    X = rng.randn(8, 6)
    Yp = np.abs(rng.randn(8, 4)) * 20.0 + 5.0
    p_stat = np.ones((8, 1), dtype=np.float64)
    mlp.fit(X, Yp, Yp + 1.5, p_stat, np.ones_like(Yp), max_iter=30)

    payload = export_hybrid_mlp_weights(mlp)
    npz_path = tmpdir.join("hybrid_weights.npz")
    save_hybrid_weights_npz(str(npz_path), payload)
    loaded = load_hybrid_weights_npz(str(npz_path))
    assert loaded["n_members"] == 1

    mlp_re = reconstruct_smooth_mlp(loaded["members"][0])
    y_orig, r_orig = mlp.forward(X, Yp, p_stat)
    y_re, r_re = mlp_re.forward(X, Yp, p_stat)
    assert np.allclose(y_orig, y_re, rtol=1e-12, atol=1e-12)
    assert np.allclose(r_orig, r_re, rtol=1e-12, atol=1e-12)

    if not TORCH_AVAILABLE:
        with pytest.raises(ImportError, match="PyTorch is required"):
            TorchHybridResidualModule(loaded["members"][0])


def test_residual_anomaly_radar_precision_and_root_causes() -> None:
    """Anomaly radar stays silent on clean data and pins exact channeling & BHP surges."""
    _, setup, _ = _make_mini_setup(n_steps=16, dt_days=20.0)
    _, states, rep = fast_simulate_schedule_ad(setup.state0, setup.model, setup.schedule)
    assert not rep["Failure"]
    phys = WellTrajectoryData.from_states(states, setup.schedule)

    ens = HybridResidualEnsemble(hidden_dims=(10, 6), n_members=2, max_iter=40, seed=13)
    ens.fit([phys], [phys])
    pred = ens.predict_trajectory(phys)

    clean_rad = detect_residual_anomalies(phys, pred, z_threshold=3.5, min_consecutive=2)
    assert clean_rad["summary"]["n_alerts"] == 0

    # Inject a channeling water spike on PROD1 (idx 2 -> prod loc 0) and BHP surge on INJ1 (idx 0 -> inj loc 0)
    obs_dirty = WellTrajectoryData(
        dts=phys.dts.copy(),
        qWs=phys.qWs.copy(),
        qOs=phys.qOs.copy(),
        bhp=phys.bhp.copy(),
        status=phys.status.copy(),
        well_names=list(phys.well_names),
        well_signs=phys.well_signs.copy(),
        inj_indices=phys.inj_indices.copy(),
        prod_indices=phys.prod_indices.copy(),
    )
    obs_dirty.qWs[8:13, 2] -= 80.0 / day  # sudden +80 m3/d produced water surge
    obs_dirty.qOs[8:13, 2] += 15.0 / day  # oil drop
    obs_dirty.bhp[10:14, 0] += 35.0 * barsa  # +35 bar injection pressure surge

    rad = detect_residual_anomalies(obs_dirty, pred, z_threshold=3.0, min_consecutive=2)
    alerts = rad["alerts"]
    assert len(alerts) >= 2
    by_well = {a["well"]: a for a in alerts}
    assert "PROD1" in by_well
    assert by_well["PROD1"]["root_cause"] == "water_channeling_breakthrough"
    assert by_well["PROD1"]["start_step"] <= 8 <= by_well["PROD1"]["end_step"]
    assert by_well["PROD1"]["severity"] in ("MEDIUM", "HIGH")

    assert "INJ1" in by_well
    assert by_well["INJ1"]["root_cause"] == "wellbore_skin_damage_or_plugging"
    assert by_well["INJ1"]["start_step"] <= 10 <= by_well["INJ1"]["end_step"]


def test_three_tier_llm_advisor_and_diagnosis_packet() -> None:
    """Diagnosis packet JSON, grounded offline brief, custom callable, and fallback behave cleanly."""
    packet = build_diagnosis_packet(
        field_name="Egg Synthetic",
        horizon_days=3600.0,
        field_metrics={"Net_NPV_MUSD": 42.85, "Max_FWCT_5yr": 0.7611},
        hybrid_accuracy={"FOPR_RMSE_m3d": 2.41, "FWCT_RMSE": 0.004},
        channeling_highlights=[{"edge": "Edge_13 (I7->P4)", "dNPV_dlnT_MUSD": -1.54}],
        anomaly_report={
            "summary": {"n_alerts": 1, "high_severity_count": 1, "flagged_wells": ["PROD1"]},
            "alerts": [
                {
                    "well": "PROD1",
                    "well_role": "producer",
                    "channel": "qW / WCT",
                    "start_day": 180.0,
                    "end_day": 260.0,
                    "peak_abs_z": 6.4,
                    "mean_residual": 78.2,
                    "unit": "m3/d",
                    "root_cause": "water_channeling_breakthrough",
                    "severity": "HIGH",
                }
            ],
        },
        recommendations=["下调 INJECT7 配注并封堵 Edge_13 盗流通道"],
    )
    js_str = packet.to_json()
    parsed = json.loads(js_str)
    assert parsed["field_name"] == "Egg Synthetic"
    assert parsed["anomaly_alerts"][0]["well"] == "PROD1"

    sys_p, usr_p = build_llm_prompt(packet)
    assert "Egg Synthetic" in usr_p
    assert "严禁编造" in sys_p

    off = query_llm_advisor(packet, offline_only=True)
    assert off["mode"] == "offline_deterministic"
    assert "PROD1" in off["report_md"]
    assert "42.85" in off["report_md"]

    custom = query_llm_advisor(packet, llm_fn=lambda s, u: f"MOCK_LLM_OK:{len(u)}")
    assert custom["mode"] == "custom_callable"
    assert custom["report_md"].startswith("MOCK_LLM_OK:")

    def _boom(s: str, u: str) -> str:
        raise RuntimeError("network offline")

    fb = query_llm_advisor(packet, llm_fn=_boom)
    assert fb["mode"] == "offline_fallback"
    assert "custom_callable_failed" in str(fb["error"])
    assert "PROD1" in fb["report_md"]


def test_optimize_hybrid_controls_and_blackbox_api_smoke() -> None:
    """optimize_hybrid_controls improves Hybrid NPV smoothly and BlackBoxWellEnsemble runs cleanly."""
    gpsnet, setup, _ = _make_mini_setup(n_steps=10, dt_days=25.0)
    spec = InjectorRateControlSpec(
        setup.schedule,
        n_ctrl_periods=2,
        rate_bounds=(5.0 / day, 90.0 / day),
        total_inj_max=140.0 / day,
        bhp_limit=420.0 * barsa,
    )
    phys_list, true_list = [], []
    for uv in (0.25, 0.75):
        sc = spec.schedule_from_u(np.full(spec.dim, uv, dtype=np.float64))
        _, st, _ = fast_simulate_schedule_ad(setup.state0, setup.model, sc)
        pt = WellTrajectoryData.from_states(st, sc)
        phys_list.append(pt)
        true_list.append(pt)

    bb = BlackBoxWellEnsemble(hidden_dims=(10, 6), n_members=2, max_iter=30, seed=4)
    bb.fit(phys_list, true_list)
    bb_pred = bb.predict_trajectory(phys_list[0])
    assert np.all(bb_pred["FOPR"] >= 0.0)

    ens = HybridResidualEnsemble(hidden_dims=(10, 6), n_members=2, max_iter=30, seed=5)
    ens.fit(phys_list, true_list)
    res = optimize_hybrid_controls(
        setup.model,
        setup.state0,
        spec,
        ens,
        wcut_max=0.90,
        early_window_days=200.0,
        n_wct_blocks=2,
        max_iter=15,
        obj_scale=1e6,
    )
    assert res["feasible"]
    assert res["hybrid_npv_disc"] > 0.0
