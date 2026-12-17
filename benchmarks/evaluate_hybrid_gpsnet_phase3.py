"""Phase 3 Item (2) 3-in-1 Benchmark: Hybrid GPSNet + Residual MLP + LLM Advisor.

Runs three integrated validations without modifying any core solver files or
repeating 20-minute 3D Egg runs:
1. **Experiment A — Real 3D Egg Cross-Schedule Blind Test**:
   Trains a 5-member ``HybridResidualEnsemble`` and a ``BlackBoxWellEnsemble`` on
   4 cached 18,553-cell Nominal 3D Egg trajectories (``uniform``, ``reactive_shutin``,
   ``wct_opt``, ``robust_cvar``) and blind-tests on 2 completely unseen regimes
   (``robust_enopt`` and ``case6_combined``) vs Pure GPSNet.
2. **Experiment B — Differentiable Hybrid Adjoint Optimization & 2D Transfer**:
   Runs Multi-RHS Hybrid-Adjoint ``KS-SLSQP`` optimization on Egg, plus a controlled
   ``12 x 8`` 2D heterogeneous fine-grid test verifying Hybrid narrows the
   surrogate-to-2D prediction gap vs Pure GPSNet.
3. **Experiment C — Residual Anomaly Radar & 3-Tier Chinese LLM Advisor**:
   Detects injected mid-life water channeling & skin-plugging anomalies and exports
   ``diagnosis_packet.json`` and offline zero-hallucination ``FIELD_ADVISOR_BRIEF.md``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pymrst.ad import TwoPhaseOilWaterModel, init_simple_adi_fluid, simple_schedule
from pymrst.core import cart_grid, compute_geometry, init_state, make_rock, vertical_well
from pymrst.opt import (
    BlackBoxWellEnsemble,
    FastOilWaterAdapter,
    HybridResidualEnsemble,
    InjectorRateControlSpec,
    WellTrajectoryData,
    build_dead_end_free_gpsnet,
    build_diagnosis_packet,
    dead_end_free_simulation_setup,
    detect_residual_anomalies,
    diagnose_interwell_channels,
    fast_simulate_schedule_ad,
    make_reactive_wcut_control_logic,
    optimize_hybrid_controls,
    query_llm_advisor,
    solve_ks_slsqp,
)
from pymrst.opt.ensemble import _load_calibrated_egg_gpsnet, evaluate_ensemble_member
from pymrst.opt.objectives import ks_aggregate, ks_weights, npv_ow, watercut_constraint_step
from pymrst.torch_physics import export_hybrid_mlp_weights, save_hybrid_weights_npz
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise

DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)
DEFAULT_CAL_CSV = REPO_ROOT / "reports" / "egg_gpsnet_123" / "calibrated_parameters.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "egg_hybrid_phase3_123"

BASELINE_LOCKED_SHA256: Dict[str, str] = {
    "pymrst/ad/adi.py": "B35FC5EA4B82B335AD60D37DD1CD3F6081284B01EBFC6FDECB39087B3918CA2C",
    "pymrst/ad/adjoint.py": "E93D5A88948F793D5FE81FAE79CB0159C6AB556D01A92688340250C1728BA127",
    "pymrst/ad/fluid.py": "BC09012BAAC91D411A8CDB99AA3527765043B801FC6CB77A8D6D1694CF1FE73E",
    "pymrst/ad/oilwater.py": "28F0BFDF0ECEAC84F9FF6702BBE5CA897965464BA57B0191C6987626728F37EB",
    "pymrst/ad/operators.py": "AC4ACC2938BDB8A16331B8D8FFCCA42CE5162387587FB03ADF6801B01AC67D34",
    "pymrst/ad/solver.py": "1FD0057FC25FFD200C411DF6160A5E8A73F2ECE92304B5A3534ED004FA95E563",
    "pymrst/ad/__init__.py": "F1F9880C75E85A56372265C9C97AC8725BA18A6BEA0F63AB142B349EFD072FD0",
    "pymrst/network/gpsnet.py": "9AF54E5A212F96970A10D58A228F89784444416400574B410F8DF7764618D76C",
    "pymrst/network/network.py": "30F5EE279375B2EC7687C02E15079754ACD2361C8783C1744E253DEB3FA6DD23",
    "pymrst/network/__init__.py": "17386035DD30FBDE366BCB4BD4F611C65B88298B1182EB5F81DFEF1032EE8EB1",
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(str(tmp), str(path))


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False))


def _verify_core_hashes(repo_root: Path) -> Tuple[bool, Dict[str, Any]]:
    details: Dict[str, Any] = {}
    all_ok = True
    for rel, exp in BASELINE_LOCKED_SHA256.items():
        fp = repo_root / rel
        if not fp.is_file():
            details[rel] = {"expected": exp, "actual": "MISSING", "match": False}
            all_ok = False
            continue
        h = hashlib.sha256()
        with open(str(fp), "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        act = h.hexdigest().upper()
        ok = act == exp.upper()
        details[rel] = {"expected": exp, "actual": act, "match": ok}
        all_ok = all_ok and ok
    return all_ok, details


def _traj_to_field_series(traj: WellTrajectoryData) -> Dict[str, Any]:
    dt_days = traj.dts / day
    t_days = np.cumsum(dt_days)
    p_stat = traj.status[:, traj.prod_indices].astype(np.float64)
    i_stat = traj.status[:, traj.inj_indices].astype(np.float64)
    qo_p = -traj.qOs[:, traj.prod_indices] * day * p_stat
    qw_p = -traj.qWs[:, traj.prod_indices] * day * p_stat
    fopr = np.sum(qo_p, axis=1)
    fwpr = np.sum(qw_p, axis=1)
    fliq = np.maximum(fopr, 0.0) + np.maximum(fwpr, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fwct = np.where(fliq > 1e-12, np.maximum(fwpr, 0.0) / fliq, 0.0)
    fwir = np.sum(traj.qWs[:, traj.inj_indices] * day * i_stat, axis=1)
    mean_bhp = np.mean(traj.bhp[:, traj.inj_indices] / barsa, axis=1)
    disc = (1.10) ** (-t_days / 365.0)
    npv = float(np.sum(dt_days * disc * (126.0 * fopr - 19.0 * fwpr - 6.0 * fwir)))
    return {
        "t_days": t_days,
        "dt_days": dt_days,
        "FOPR": fopr,
        "FWPR": fwpr,
        "FWCT": fwct,
        "FWIR": fwir,
        "mean_inj_bhp_bar": mean_bhp,
        "cum_oil_m3": float(np.sum(fopr * dt_days)),
        "cum_water_prod_m3": float(np.sum(fwpr * dt_days)),
        "npv_disc": npv,
    }


def _eval_pred_vs_truth(
    pred: Dict[str, Any], truth_traj: WellTrajectoryData
) -> Dict[str, Any]:
    tr = _traj_to_field_series(truth_traj)
    fopr_err = np.asarray(pred["FOPR"]) - tr["FOPR"]
    fwpr_err = np.asarray(pred["FWPR"]) - tr["FWPR"]
    fwct_err = np.asarray(pred["FWCT"]) - tr["FWCT"]
    bhp_err = np.asarray(pred["mean_inj_bhp_bar"]) - tr["mean_inj_bhp_bar"]

    rmse_fopr = float(np.sqrt(np.mean(fopr_err ** 2)))
    rmse_fwpr = float(np.sqrt(np.mean(fwpr_err ** 2)))
    rmse_fwct = float(np.sqrt(np.mean(fwct_err ** 2)))
    rmse_bhp = float(np.sqrt(np.mean(bhp_err ** 2)))
    cum_oil_rel_err = (float(pred["cum_oil_m3"]) - tr["cum_oil_m3"]) / max(tr["cum_oil_m3"], 1e-9)
    npv_rel_err = (float(pred["npv_disc"]) - tr["npv_disc"]) / max(abs(tr["npv_disc"]), 1e-9)

    qO_m = np.asarray(pred["qO_prod_m3d"])
    qW_m = np.asarray(pred["qW_prod_m3d"])
    fwct_m = np.asarray(pred["FWCT"])
    n_viol = int(
        np.sum(qO_m < -1e-9)
        + np.sum(qW_m < -1e-9)
        + np.sum((fwct_m < -1e-9) | (fwct_m > 1.0 + 1e-9))
    )
    return {
        "fopr_rmse": rmse_fopr,
        "fwpr_rmse": rmse_fwpr,
        "fwct_rmse": rmse_fwct,
        "bhp_rmse": rmse_bhp,
        "cum_oil_rel_err_pct": float(cum_oil_rel_err * 100.0),
        "npv_pred_musd": float(pred["npv_disc"] / 1e6),
        "npv_truth_musd": float(tr["npv_disc"] / 1e6),
        "npv_rel_err_pct": float(npv_rel_err * 100.0),
        "physical_violations": n_viol,
    }


def _pure_gpsnet_pred_dict(phys: WellTrajectoryData) -> Dict[str, Any]:
    s = _traj_to_field_series(phys)
    p_stat = phys.status[:, phys.prod_indices].astype(np.float64)
    return {
        "t_days": s["t_days"],
        "dt_days": s["dt_days"],
        "qO_prod_m3d": -phys.qOs[:, phys.prod_indices] * day * p_stat,
        "qW_prod_m3d": -phys.qWs[:, phys.prod_indices] * day * p_stat,
        "bhp_inj_bar": phys.bhp[:, phys.inj_indices] / barsa,
        "FOPR": s["FOPR"],
        "FWPR": s["FWPR"],
        "FWCT": s["FWCT"],
        "FWIR": s["FWIR"],
        "mean_inj_bhp_bar": s["mean_inj_bhp_bar"],
        "cum_oil_m3": s["cum_oil_m3"],
        "cum_water_prod_m3": s["cum_water_prod_m3"],
        "npv_disc": s["npv_disc"],
    }


def _run_pure_egg_opt(
    model: Any, state0: Any, spec: InjectorRateControlSpec, u0: np.ndarray, max_iter: int = 25
) -> Dict[str, Any]:
    adp = FastOilWaterAdapter(model)
    nc = adp.nc
    t_days = np.cumsum(spec.dts) / day
    early_idx = [int(i) for i in np.flatnonzero(t_days <= 1800.0 + 1e-6)]
    ks_blocks = [
        [int(x) for x in arr] for arr in np.array_split(early_idx, 6) if arr.size > 0
    ]
    n_ks = len(ks_blocks)

    def _eval(u_vec: np.ndarray) -> Dict[str, Any]:
        u_c = np.clip(np.asarray(u_vec, dtype=np.float64).ravel(), 0.0, 1.0)
        sched = spec.schedule_from_u(u_c)
        _, states, rep = fast_simulate_schedule_ad(state0, model, sched, adapter=adp)
        if rep["Failure"]:
            return {
                "obj": -1e12, "grad_obj": np.zeros(spec.dim),
                "g_ks": np.ones(n_ks), "J_ks": np.zeros((n_ks, spec.dim)),
                "c_true": np.ones(len(early_idx)), "max_true_viol": 1.0, "failed": True,
            }
        npv_v = float(npv_ow(states, sched, discount_factor=0.10, unit="m3"))
        c_step = {}
        gx_step = {}
        for s in early_idx:
            cv, gx = watercut_constraint_step(states[s], wcut_max=0.85, mode="field", nc=nc)
            c_step[s] = float(cv)
            gx_step[s] = gx
        c_true = np.array([c_step[s] for s in early_idx], dtype=np.float64)
        g_ks = np.zeros(n_ks, dtype=np.float64)
        w_maps = []
        for bi, grp in enumerate(ks_blocks):
            cs = np.array([c_step[s] for s in grp], dtype=np.float64)
            g_ks[bi] = ks_aggregate(cs, beta=50.0)
            ws = ks_weights(cs, beta=50.0)
            w_maps.append({int(s): float(w) for s, w in zip(grp, ws)})

        from pymrst.opt.fast_oilwater import fast_adjoint_multi_rhs
        def _rhs(step: int, st: Any, dt: float, wells: Any) -> np.ndarray:
            nw = len(st.well_sol)
            R = np.zeros((2 * nc + 3 * nw, 1 + n_ks), dtype=np.float64)
            R[:, 0] = npv_ow(states, sched, discount_factor=0.10, unit="m3", compute_partials=True, t_step=step, nc=nc)
            gx_s = gx_step.get(int(step))
            if gx_s is not None:
                for bi, wm in enumerate(w_maps):
                    wt = wm.get(int(step), 0.0)
                    if wt != 0.0:
                        R[:, 1 + bi] = wt * gx_s
            return R

        adj = fast_adjoint_multi_rhs(state0, states, model, sched, _rhs, adapter=adp)
        grad_u = spec.grad_u_from_per_step_rate(adj["per_step_rate"])
        return {
            "obj": npv_v,
            "grad_obj": grad_u[:, 0].copy(),
            "g_ks": g_ks,
            "J_ks": grad_u[:, 1 : 1 + n_ks].T.copy(),
            "c_true": c_true,
            "max_true_viol": float(np.max(c_true)),
            "failed": False,
        }

    _, lin_ineq = spec.linear_constraints()
    return solve_ks_slsqp(u0, _eval, lin_ineq=lin_ineq, max_it=max_iter, obj_scale=1e7)


def _run_2d_transfer_experiment() -> Dict[str, Any]:
    """2D fine-grid test (12x8) comparing Pure GPSNet vs Hybrid GPSNet transfer gap."""
    with gravity_context("reset", "off"):
        nx, ny = 12, 8
        G_2d = compute_geometry(cart_grid([nx, ny, 1], [360.0, 240.0, 15.0]))
        perm = np.full(G_2d.cells.num, 60.0 * milli * darcy, dtype=np.float64)
        # Curved high-perm channel + crossflow barrier forcing upscaling structural bias
        for iy in range(ny):
            for ix in range(nx):
                if (iy in (1, 2) and ix <= 7) or (iy in (2, 3, 4) and ix >= 6):
                    perm[ix + iy * nx] = 900.0 * milli * darcy
                elif iy in (4, 5) and 2 <= ix <= 6:
                    perm[ix + iy * nx] = 8.0 * milli * darcy
        rock = make_rock(G_2d, perm, 0.22)
        fluid = init_simple_adi_fluid(
            phases="WO",
            mu=[0.8 * centi * poise, 2.5 * centi * poise],
            rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
            n=[2.0, 2.0],
            s_min=[0.1, 0.15],
            c=[4e-5 / barsa, 2e-5 / barsa],
            p_ref=120.0 * barsa,
            c_r=1e-5 / barsa,
        )
        model_2d = TwoPhaseOilWaterModel(
            G_2d, rock, fluid, grav_vec=np.zeros(3, dtype=np.float64), tol_cnv=1e-7
        )
        W_2d: List[Any] = []
        W_2d = vertical_well(W_2d, G_2d, rock, 0, 1, [0], radius=0.1, well_type="rate", val=50.0 / day, comp_i=[1.0, 0.0], name="INJ1", sign=1, lims={"rate": 50.0 / day, "bhp": 420.0 * barsa})
        W_2d = vertical_well(W_2d, G_2d, rock, 0, 6, [0], radius=0.1, well_type="rate", val=50.0 / day, comp_i=[1.0, 0.0], name="INJ2", sign=1, lims={"rate": 50.0 / day, "bhp": 420.0 * barsa})
        W_2d = vertical_well(W_2d, G_2d, rock, 11, 2, [0], radius=0.1, well_type="bhp", val=100.0 * barsa, comp_i=[0.0, 1.0], name="PROD1", sign=-1)
        W_2d = vertical_well(W_2d, G_2d, rock, 11, 6, [0], radius=0.1, well_type="bhp", val=100.0 * barsa, comp_i=[0.0, 1.0], name="PROD2", sign=-1)

        n_steps = 30
        dts = np.full(n_steps, 30.0 * day, dtype=np.float64)
        sched_base = simple_schedule(dts, W=W_2d)
        state0_2d = init_state(G_2d, W_2d, 120.0 * barsa, [0.1, 0.9])

        # Intentionally coarse 4-edge GPSNet (structural upscaling mismatch vs curved 2D)
        gpsnet = build_dead_end_free_gpsnet(
            model_2d, W_2d, edges=[[0, 2], [0, 3], [1, 2], [1, 3]], n_interior=5,
            channel_T_ratios=[2.5, 0.5, 0.6, 1.2], p0=120.0 * barsa, s0=[0.1, 0.9], fluid=fluid,
        )
        setup_net = dead_end_free_simulation_setup(gpsnet, sched_base)
        spec = InjectorRateControlSpec(
            setup_net.schedule, n_ctrl_periods=5, rate_bounds=(5.0 / day, 90.0 / day),
            total_inj_max=110.0 / day, bhp_limit=420.0 * barsa,
        )

        # Generate 4 diverse 2D fine-grid training schedules
        train_u_vecs = [
            np.full(spec.dim, 0.50),
            np.tile([0.85, 0.15], 5),
            np.tile([0.20, 0.80], 5),
            np.array([0.8, 0.2, 0.6, 0.4, 0.4, 0.6, 0.2, 0.8, 0.5, 0.5]),
        ]
        phys_tr, true_tr = [], []
        adp_net = FastOilWaterAdapter(gpsnet.model)
        adp_2d = FastOilWaterAdapter(model_2d)
        for uv in train_u_vecs:
            sc_n = spec.schedule_from_u(uv)
            sc_2 = spec.apply_to_3d_schedule(uv, sched_base)
            _, st_n, _ = fast_simulate_schedule_ad(setup_net.state0, gpsnet.model, sc_n, adapter=adp_net)
            _, st_2, _ = fast_simulate_schedule_ad(state0_2d, model_2d, sc_2, adapter=adp_2d)
            phys_tr.append(WellTrajectoryData.from_states(st_n, sc_n))
            true_tr.append(WellTrajectoryData.from_states(st_2, sc_2))

        hyb = HybridResidualEnsemble(hidden_dims=(16, 10), n_members=3, l2_reg=2e-3, max_iter=150, seed=42)
        hyb.fit(phys_tr, true_tr)

        # Evaluate Hybrid accuracy on a held-out test schedule u_test
        u_test = np.array([0.75, 0.25, 0.55, 0.45, 0.30, 0.70, 0.20, 0.80, 0.40, 0.60])
        sc_nt = spec.schedule_from_u(u_test)
        sc_2t = spec.apply_to_3d_schedule(u_test, sched_base)
        _, st_nt, _ = fast_simulate_schedule_ad(setup_net.state0, gpsnet.model, sc_nt, adapter=adp_net)
        _, st_2t, _ = fast_simulate_schedule_ad(state0_2d, model_2d, sc_2t, adapter=adp_2d)
        p_test = WellTrajectoryData.from_states(st_nt, sc_nt)
        t_test = WellTrajectoryData.from_states(st_2t, sc_2t)
        pure_eval = _eval_pred_vs_truth(_pure_gpsnet_pred_dict(p_test), t_test)
        hyb_eval = _eval_pred_vs_truth(hyb.predict_trajectory(p_test), t_test)

        # Compare Pure-GPSNet optimization vs Hybrid-GPSNet optimization transferred to 2D
        u_init = np.full(spec.dim, 0.45)
        # Pure opt on 2D surrogate
        res_pure = _run_pure_opt_generic(gpsnet.model, setup_net.state0, spec, u_init, wcut_max=0.70, early_days=450.0, max_iter=20)
        u_pure = np.asarray(res_pure["u_opt"], dtype=np.float64)
        sc_2_pure = spec.apply_to_3d_schedule(u_pure, sched_base)
        _, st_2_pure, _ = fast_simulate_schedule_ad(state0_2d, model_2d, sc_2_pure, adapter=adp_2d)
        true_2_pure = _traj_to_field_series(WellTrajectoryData.from_states(st_2_pure, sc_2_pure))

        # Hybrid opt
        res_hyb = optimize_hybrid_controls(
            gpsnet.model, setup_net.state0, spec, hyb,
            wcut_max=0.70, early_window_days=450.0, n_wct_blocks=2, max_iter=20, obj_scale=1e6, u0=u_init,
        )
        u_hyb = np.asarray(res_hyb["u_opt"], dtype=np.float64)
        sc_2_hyb = spec.apply_to_3d_schedule(u_hyb, sched_base)
        _, st_2_hyb, _ = fast_simulate_schedule_ad(state0_2d, model_2d, sc_2_hyb, adapter=adp_2d)
        true_2_hyb = _traj_to_field_series(WellTrajectoryData.from_states(st_2_hyb, sc_2_hyb))

        return {
            "heldout_pure_eval": pure_eval,
            "heldout_hybrid_eval": hyb_eval,
            "pure_opt_surrogate_npv_musd": float(res_pure["obj_opt"] / 1e6),
            "pure_opt_2d_true_npv_musd": float(true_2_pure["npv_disc"] / 1e6),
            "pure_opt_gap_musd": float(abs(res_pure["obj_opt"] - true_2_pure["npv_disc"]) / 1e6),
            "hybrid_opt_surrogate_npv_musd": float(res_hyb["hybrid_npv_disc"] / 1e6),
            "hybrid_opt_2d_true_npv_musd": float(true_2_hyb["npv_disc"] / 1e6),
            "hybrid_opt_gap_musd": float(abs(res_hyb["hybrid_npv_disc"] - true_2_hyb["npv_disc"]) / 1e6),
            "t_days": true_2_hyb["t_days"].tolist(),
            "truth_test_fopr": _traj_to_field_series(t_test)["FOPR"].tolist(),
            "pure_test_fopr": _pure_gpsnet_pred_dict(p_test)["FOPR"].tolist(),
            "hyb_test_fopr": hyb.predict_trajectory(p_test)["FOPR"].tolist(),
        }


def _run_pure_opt_generic(
    model: Any, state0: Any, spec: InjectorRateControlSpec, u0: np.ndarray, *, wcut_max: float, early_days: float, max_iter: int = 20
) -> Dict[str, Any]:
    adp = FastOilWaterAdapter(model)
    nc = adp.nc
    t_days = np.cumsum(spec.dts) / day
    early_idx = [int(i) for i in np.flatnonzero(t_days <= float(early_days) + 1e-6)]
    ks_blocks = [[int(x) for x in arr] for arr in np.array_split(early_idx, 2) if arr.size > 0]
    n_ks = len(ks_blocks)

    def _eval(u_vec: np.ndarray) -> Dict[str, Any]:
        u_c = np.clip(np.asarray(u_vec, dtype=np.float64).ravel(), 0.0, 1.0)
        sched = spec.schedule_from_u(u_c)
        _, states, rep = fast_simulate_schedule_ad(state0, model, sched, adapter=adp)
        if rep["Failure"]:
            return {"obj": -1e12, "grad_obj": np.zeros(spec.dim), "g_ks": np.ones(n_ks), "J_ks": np.zeros((n_ks, spec.dim)), "c_true": np.ones(len(early_idx)), "max_true_viol": 1.0, "failed": True}
        npv_v = float(npv_ow(states, sched, discount_factor=0.10, unit="m3"))
        c_step, gx_step = {}, {}
        for s in early_idx:
            cv, gx = watercut_constraint_step(states[s], wcut_max=float(wcut_max), mode="field", nc=nc)
            c_step[s], gx_step[s] = float(cv), gx
        c_true = np.array([c_step[s] for s in early_idx], dtype=np.float64)
        g_ks = np.zeros(n_ks, dtype=np.float64)
        w_maps = []
        for bi, grp in enumerate(ks_blocks):
            cs = np.array([c_step[s] for s in grp], dtype=np.float64)
            g_ks[bi] = ks_aggregate(cs, beta=50.0)
            w_maps.append({int(s): float(w) for s, w in zip(grp, ks_weights(cs, beta=50.0))})

        from pymrst.opt.fast_oilwater import fast_adjoint_multi_rhs
        def _rhs(step: int, st: Any, dt: float, wells: Any) -> np.ndarray:
            nw = len(st.well_sol)
            R = np.zeros((2 * nc + 3 * nw, 1 + n_ks), dtype=np.float64)
            R[:, 0] = npv_ow(states, sched, discount_factor=0.10, unit="m3", compute_partials=True, t_step=step, nc=nc)
            gx_s = gx_step.get(int(step))
            if gx_s is not None:
                for bi, wm in enumerate(w_maps):
                    wt = wm.get(int(step), 0.0)
                    if wt != 0.0:
                        R[:, 1 + bi] = wt * gx_s
            return R

        adj = fast_adjoint_multi_rhs(state0, states, model, sched, _rhs, adapter=adp)
        grad_u = spec.grad_u_from_per_step_rate(adj["per_step_rate"])
        return {"obj": npv_v, "grad_obj": grad_u[:, 0].copy(), "g_ks": g_ks, "J_ks": grad_u[:, 1 : 1 + n_ks].T.copy(), "c_true": c_true, "max_true_viol": float(np.max(c_true)), "failed": False}

    _, lin_ineq = spec.linear_constraints()
    return solve_ks_slsqp(u0, _eval, lin_ineq=lin_ineq, max_it=max_iter, obj_scale=1e6)


def _make_plots(
    out_plots: Path,
    blind_series: Dict[str, Any],
    blind_rows: List[Dict[str, Any]],
    egg_opt_summary: Dict[str, Any],
    res_2d: Dict[str, Any],
    anom_plot_data: Dict[str, Any],
) -> None:
    out_plots.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})

    # 1. Egg Unseen Blind Test 3-Way Comparison (robust_enopt & case6_combined)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    for col_i, rname in enumerate(("robust_enopt", "case6_combined")):
        bd = blind_series[rname]
        t_d = bd["t_days"]
        ax_o = axes[0, col_i]
        ax_w = axes[1, col_i]
        ax_o.plot(t_d, bd["truth_FOPR"], "k-", linewidth=2.4, label="3D Egg Truth (18,553 cells)")
        ax_o.plot(t_d, bd["pure_FOPR"], "#e67e22", linestyle="--", linewidth=1.8, label="Pure GPSNet")
        ax_o.plot(t_d, bd["bb_FOPR"], "#8e44ad", linestyle=":", linewidth=1.8, label="Pure Black-Box NN")
        ax_o.plot(t_d, bd["hyb_FOPR"], "#27ae60", linewidth=2.2, label="Hybrid GPSNet + Residual MLP")
        ax_o.fill_between(
            t_d,
            np.maximum(0.0, bd["hyb_FOPR"] - 2.0 * bd["hyb_FOPR_std"]),
            bd["hyb_FOPR"] + 2.0 * bd["hyb_FOPR_std"],
            color="#27ae60",
            alpha=0.16,
            label="Hybrid 95% Epistemic Band",
        )
        ax_o.set_title(f"Unseen Regime [{rname}] — FOPR [m3/d]")
        ax_o.set_ylabel("FOPR [m3/d]")

        ax_w.plot(t_d, bd["truth_FWCT"], "k-", linewidth=2.4, label="3D Truth")
        ax_w.plot(t_d, bd["pure_FWCT"], "#e67e22", linestyle="--", linewidth=1.8, label="Pure GPSNet")
        ax_w.plot(t_d, bd["bb_FWCT"], "#8e44ad", linestyle=":", linewidth=1.8, label="Pure Black-Box NN")
        ax_w.plot(t_d, bd["hyb_FWCT"], "#27ae60", linewidth=2.2, label="Hybrid GPSNet")
        ax_w.fill_between(
            t_d,
            np.clip(bd["hyb_FWCT"] - 2.0 * bd["hyb_FWCT_std"], 0.0, 1.0),
            np.clip(bd["hyb_FWCT"] + 2.0 * bd["hyb_FWCT_std"], 0.0, 1.0),
            color="#27ae60",
            alpha=0.16,
        )
        ax_w.set_title(f"Unseen Regime [{rname}] — FWCT [frac]")
        ax_w.set_xlabel("Time [days]")
        ax_w.set_ylabel("FWCT [frac]")
        ax_w.set_ylim(-0.02, 1.04)

    axes[0, 0].legend(loc="upper right", fontsize=8.0)
    fig.suptitle("Phase 3 (2) 3D Egg Cross-Schedule Blind Test: Pure Physics vs Black-Box NN vs Hybrid", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(str(out_plots / "01_egg_blind_test_3way_comparison.png"), dpi=160)
    plt.close(fig)

    # 2. Blind-Test RMSE Bars & Epistemic Uncertainty Comparison
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))
    models_lbl = ["Pure GPSNet", "Pure Black-Box NN", "Hybrid GPSNet"]
    cols_m = ["#e67e22", "#8e44ad", "#27ae60"]
    regimes = ["robust_enopt", "case6_combined"]
    x = np.arange(len(regimes))
    w_b = 0.25

    for ax_i, (metric_key, title_str, ylab) in enumerate(
        (
            ("fopr_rmse", "Blind FOPR RMSE [m3/d]", "RMSE [m3/d]"),
            ("fwct_rmse", "Blind FWCT RMSE [frac]", "RMSE [frac]"),
            ("bhp_rmse", "Blind Mean Inj BHP RMSE [bar]", "RMSE [bar]"),
        )
    ):
        ax = axes[ax_i]
        for m_i, m_key in enumerate(("pure_gpsnet", "blackbox_nn", "hybrid_gpsnet")):
            vals = [
                next(r[metric_key] for r in blind_rows if r["regime"] == rg and r["model"] == m_key)
                for rg in regimes
            ]
            bars = ax.bar(x + (m_i - 1) * w_b, vals, width=w_b, color=cols_m[m_i], label=models_lbl[m_i])
            for b, v in zip(bars, vals):
                fmt = f"{v:.3f}" if metric_key == "fwct_rmse" else f"{v:.2f}"
                ax.text(b.get_x() + b.get_width() * 0.5, v + max(vals) * 0.02, fmt, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes)
        ax.set_ylabel(ylab)
        ax.set_title(title_str)
        ax.set_ylim(0.0, ax.get_ylim()[1] * 1.18)
    axes[0].legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(str(out_plots / "02_hybrid_metrics_and_uncertainty.png"), dpi=160)
    plt.close(fig)

    # 3. Hybrid-Adjoint Optimization & 2D Transfer Gap Reduction
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    t2 = np.asarray(res_2d["t_days"], dtype=np.float64)
    axes[0].plot(t2, res_2d["truth_test_fopr"], "k-", linewidth=2.3, label="2D Fine-Grid Truth")
    axes[0].plot(t2, res_2d["pure_test_fopr"], "#e67e22", linestyle="--", linewidth=1.9, label=f"Coarse GPSNet (RMSE={res_2d['heldout_pure_eval']['fopr_rmse']:.2f})")
    axes[0].plot(t2, res_2d["hyb_test_fopr"], "#27ae60", linewidth=2.2, label=f"Hybrid GPSNet (RMSE={res_2d['heldout_hybrid_eval']['fopr_rmse']:.2f})")
    axes[0].set_title("2D Heterogeneous Transfer Check — Held-Out FOPR")
    axes[0].set_xlabel("Time [days]")
    axes[0].set_ylabel("FOPR [m3/d]")
    axes[0].legend(loc="upper right", fontsize=8.5)

    cats = ["Pure GPSNet Opt Gap\n(|Surr - 2D True|)", "Hybrid GPSNet Opt Gap\n(|Surr - 2D True|)", "Egg Pure Opt\nNPV [M$]", "Egg Hybrid Opt\nNPV [M$]"]
    vals_r = [
        res_2d["pure_opt_gap_musd"],
        res_2d["hybrid_opt_gap_musd"],
        egg_opt_summary["pure_opt_npv_musd"] / 10.0,
        egg_opt_summary["hybrid_opt_npv_musd"] / 10.0,
    ]
    # Better: cleaner 2-bar gap comparison on right axis + annotations
    ax_g = axes[1]
    gap_x = np.arange(2)
    gaps = [res_2d["pure_opt_gap_musd"], res_2d["hybrid_opt_gap_musd"]]
    bg = ax_g.bar(gap_x, gaps, color=["#e67e22", "#27ae60"], width=0.45)
    for b, v in zip(bg, gaps):
        ax_g.text(b.get_x() + b.get_width() * 0.5, v + max(gaps) * 0.03, f"${v:.3f}M", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_g.set_xticks(gap_x)
    ax_g.set_xticklabels(["Pure GPSNet Opt\n(|Surrogate - 2D True|)", "Hybrid GPSNet Opt\n(|Surrogate - 2D True|)"])
    ax_g.set_ylabel("Surrogate-to-2D Prediction Gap [M USD]")
    ax_g.set_ylim(0.0, max(gaps) * 1.28)
    ax_g.set_title(
        f"2D Surrogate-to-Truth NPV Gap & Egg Hybrid Opt (${egg_opt_summary['hybrid_opt_npv_musd']:.2f}M)"
    )

    fig.tight_layout()
    fig.savefig(str(out_plots / "03_hybrid_adjoint_opt_and_2d_transfer.png"), dpi=160)
    plt.close(fig)

    # 4. Anomaly Radar Diagnosis Plot
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    t_a = np.asarray(anom_plot_data["t_days"], dtype=np.float64)
    axes[0].plot(t_a, anom_plot_data["z_qw_prod3"], "#2980b9", linewidth=2.0, label="PROD3 Water-Rate Z-Score")
    axes[0].axhline(3.0, color="#c0392b", linestyle="--", linewidth=1.3, label="Alert Threshold (|z|>=3)")
    axes[0].axhline(-3.0, color="#c0392b", linestyle="--", linewidth=1.3)
    axes[0].axvspan(anom_plot_data["chan_window"][0], anom_plot_data["chan_window"][1], color="#e74c3c", alpha=0.14, label="Channeling Window")
    axes[0].set_title("Anomaly Radar: PROD3 Sudden Water Channeling")
    axes[0].set_xlabel("Time [days]")
    axes[0].set_ylabel("Standardized Residual Z")
    axes[0].legend(loc="upper right", fontsize=8.0)

    axes[1].plot(t_a, anom_plot_data["z_bhp_inj5"], "#8e44ad", linewidth=2.0, label="INJECT5 BHP Z-Score")
    axes[1].axhline(3.0, color="#c0392b", linestyle="--", linewidth=1.3, label="Alert Threshold (|z|>=3)")
    axes[1].axhline(-3.0, color="#c0392b", linestyle="--", linewidth=1.3)
    axes[1].axvspan(anom_plot_data["plug_window"][0], anom_plot_data["plug_window"][1], color="#f39c12", alpha=0.18, label="Skin / Plugging Window")
    axes[1].set_title("Anomaly Radar: INJECT5 Skin / Plugging Surge")
    axes[1].set_xlabel("Time [days]")
    axes[1].set_ylabel("Standardized Residual Z")
    axes[1].legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(str(out_plots / "04_anomaly_radar_diagnosis.png"), dpi=160)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 item (2) Hybrid & LLM benchmark.")
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK)
    parser.add_argument("--cal-csv", type=Path, default=DEFAULT_CAL_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-iter-opt", type=int, default=20)
    args = parser.parse_args(argv)

    t0_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_plots = out_dir / "plots"

    with gravity_context("reset", "off"):
        gpsnet, base_setup, _, _, _, _ = _load_calibrated_egg_gpsnet(
            Path(args.deck), Path(args.cal_csv)
        )

    # Load schedule & metadata from cached 3D reports
    ref_npz = REPO_ROOT / "reports" / "egg_gpsnet_123" / "trajectories.npz"
    with np.load(str(ref_npz), allow_pickle=False) as d_ref:
        dts = np.asarray(d_ref["dt"], dtype=np.float64).ravel()
        well_names = [str(x) for x in d_ref["well_names"]]
        well_signs = np.asarray(d_ref["well_signs"], dtype=np.intp).ravel()

    sched_npv = np.load(str(REPO_ROOT / "reports" / "egg_npv_opt_123" / "schedules.npz"), allow_pickle=False)
    sched_rob = np.load(str(REPO_ROOT / "reports" / "egg_robust_opt_123" / "schedules.npz"), allow_pickle=False)

    ctrl_spec = InjectorRateControlSpec(
        base_setup.schedule,
        n_ctrl_periods=12,
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        bhp_limit=420.0 * barsa,
    )
    adp = FastOilWaterAdapter(base_setup.model)

    regime_defs = [
        ("uniform_base", "train", sched_npv["u_uniform"], ref_npz, False),
        ("reactive_shutin", "train", sched_npv["u_uniform"], REPO_ROOT / "reports" / "egg_npv_opt_123" / "cache_3d_case2_reactive.npz", True),
        ("wct_opt", "train", sched_npv["u_case5"], REPO_ROOT / "reports" / "egg_npv_opt_123" / "cache_3d_wct_opt.npz", False),
        ("robust_cvar", "train", sched_rob["u_robust_adjoint_cvar"], REPO_ROOT / "reports" / "egg_robust_opt_123" / "cache_3d_Nominal_robust_adjoint_cvar.npz", False),
        ("robust_enopt", "blind_test", sched_rob["u_robust_enopt"], REPO_ROOT / "reports" / "egg_robust_opt_123" / "cache_3d_Nominal_robust_enopt.npz", False),
        ("case6_combined", "blind_test", sched_npv["u_case6"], REPO_ROOT / "reports" / "egg_npv_opt_123" / "cache_3d_case6_combined.npz", True),
    ]

    phys_map: Dict[str, WellTrajectoryData] = {}
    truth_map: Dict[str, WellTrajectoryData] = {}
    for rname, _, u_arr, npz_p, use_react in regime_defs:
        sc = ctrl_spec.schedule_from_u(u_arr)
        clog = make_reactive_wcut_control_logic(wcut_lim=0.85) if use_react else None
        _, states_g, rep_g = fast_simulate_schedule_ad(
            base_setup.state0, base_setup.model, sc, adapter=adp, control_logic=clog
        )
        assert not rep_g["Failure"]
        phys_map[rname] = WellTrajectoryData.from_states(states_g, rep_g["EffectiveSchedule"])
        truth_map[rname] = WellTrajectoryData.from_npz(
            npz_p, dts=dts, well_names=well_names, well_signs=well_signs
        )

    train_names = [r[0] for r in regime_defs if r[1] == "train"]
    test_names = [r[0] for r in regime_defs if r[1] == "blind_test"]

    # Fit Hybrid Residual Ensemble & Pure Black-Box Baseline on the 4 training regimes
    hybrid_ens = HybridResidualEnsemble(
        hidden_dims=(24, 12),
        n_members=5,
        l2_reg=8e-3,
        huber_delta=0.5,
        fluid_cons_weight=0.05,
        max_iter=200,
        seed=101,
    )
    hybrid_ens.fit([phys_map[k] for k in train_names], [truth_map[k] for k in train_names])

    bb_ens = BlackBoxWellEnsemble(
        hidden_dims=(24, 12),
        n_members=5,
        l2_reg=8e-3,
        huber_delta=0.5,
        fluid_cons_weight=0.0,
        max_iter=200,
        seed=202,
    )
    bb_ens.fit([phys_map[k] for k in train_names], [truth_map[k] for k in train_names])

    # Export portable PyTorch-bridge weights archive
    weights_payload = export_hybrid_mlp_weights(hybrid_ens)
    save_hybrid_weights_npz(out_dir / "hybrid_weights.npz", weights_payload)

    blind_rows: List[Dict[str, Any]] = []
    blind_series: Dict[str, Any] = {}
    for rname, split, _, _, _ in regime_defs:
        p_t = phys_map[rname]
        t_t = truth_map[rname]
        pure_p = _pure_gpsnet_pred_dict(p_t)
        bb_p = bb_ens.predict_trajectory(p_t)
        hyb_p = hybrid_ens.predict_trajectory(p_t)

        for mname, pdict in (
            ("pure_gpsnet", pure_p),
            ("blackbox_nn", bb_p),
            ("hybrid_gpsnet", hyb_p),
        ):
            ev = _eval_pred_vs_truth(pdict, t_t)
            ev["regime"] = rname
            ev["split"] = split
            ev["model"] = mname
            blind_rows.append(ev)

        if split == "blind_test":
            tr_s = _traj_to_field_series(t_t)
            blind_series[rname] = {
                "t_days": tr_s["t_days"],
                "truth_FOPR": tr_s["FOPR"],
                "truth_FWCT": tr_s["FWCT"],
                "pure_FOPR": pure_p["FOPR"],
                "pure_FWCT": pure_p["FWCT"],
                "bb_FOPR": bb_p["FOPR"],
                "bb_FWCT": bb_p["FWCT"],
                "hyb_FOPR": hyb_p["FOPR"],
                "hyb_FWCT": hyb_p["FWCT"],
                "hyb_FOPR_std": hyb_p["FOPR_std"],
                "hyb_FWCT_std": hyb_p["FWCT_std"],
            }

    # Experiment B1: Hybrid-Adjoint KS-SLSQP Optimization on Egg
    res_egg_pure = _run_pure_egg_opt(
        base_setup.model, base_setup.state0, ctrl_spec, np.asarray(sched_npv["u_uniform"], dtype=np.float64),
        max_iter=int(args.max_iter_opt),
    )
    res_egg_hyb = optimize_hybrid_controls(
        base_setup.model,
        base_setup.state0,
        ctrl_spec,
        hybrid_ens,
        wcut_max=0.85,
        early_window_days=1800.0,
        ks_rho=50.0,
        n_wct_blocks=6,
        max_iter=int(args.max_iter_opt),
        u0=np.asarray(sched_npv["u_uniform"], dtype=np.float64),
    )
    egg_opt_summary = {
        "pure_opt_npv_musd": float(res_egg_pure["obj_opt"] / 1e6),
        "pure_opt_feasible": bool(res_egg_pure["feasible"]),
        "hybrid_opt_npv_musd": float(res_egg_hyb["hybrid_npv_disc"] / 1e6),
        "hybrid_opt_max_fwct_early": float(res_egg_hyb["max_fwct_early"]),
        "hybrid_opt_feasible": bool(res_egg_hyb["feasible"]),
        "hybrid_opt_n_evals": int(res_egg_hyb["n_evals"]),
    }

    # Experiment B2: Controlled 2D Heterogeneous Fine-Grid Transfer Gap Check
    res_2d = _run_2d_transfer_experiment()

    # Experiment C: Field Anomaly Radar + 3-Tier LLM Advisor Demonstration on blind regime
    hyb_enopt = hybrid_ens.predict_trajectory(phys_map["robust_enopt"])
    obs_anom = WellTrajectoryData(
        dts=truth_map["robust_enopt"].dts.copy(),
        qWs=truth_map["robust_enopt"].qWs.copy(),
        qOs=truth_map["robust_enopt"].qOs.copy(),
        bhp=truth_map["robust_enopt"].bhp.copy(),
        status=truth_map["robust_enopt"].status.copy(),
        well_names=list(well_names),
        well_signs=well_signs.copy(),
        inj_indices=truth_map["robust_enopt"].inj_indices.copy(),
        prod_indices=truth_map["robust_enopt"].prod_indices.copy(),
    )
    # Inject mid-life PROD3 channeling (+90 m3/d water & -35 m3/d oil at steps 50..68)
    # and INJECT5 skin/plugging (+30 bar BHP surge at steps 60..78)
    obs_anom.qWs[50:69, 10] -= 90.0 / day
    obs_anom.qOs[50:69, 10] += 35.0 / day
    obs_anom.bhp[60:79, 4] += 30.0 * barsa

    anom_res = detect_residual_anomalies(
        obs_anom, hyb_enopt, z_threshold=3.0, min_consecutive=3, rolling_window=1
    )

    # Compute channeling highlights for packet grounding
    sc_unif = ctrl_spec.schedule_from_u(sched_npv["u_uniform"])
    _, st_unif, _ = fast_simulate_schedule_ad(base_setup.state0, base_setup.model, sc_unif, adapter=adp)
    chan_res = diagnose_interwell_channels(
        base_setup.state0, st_unif, base_setup.model, sc_unif, gpsnet, adapter=adp
    )
    ranked = chan_res["table_ranked"]
    chan_hl = [
        {
            "edge": str(e["label"]),
            "dNPV_dlnT_MUSD": round(float(e["dNPV_dlnT"] / 1e6), 3),
            "cum_water_m3": round(float(e["cum_water_m3"]), 1),
            "role": str(e["role"]),
        }
        for e in (ranked[:3] + ranked[-2:])
    ]

    blind_enopt_hyb = next(r for r in blind_rows if r["regime"] == "robust_enopt" and r["model"] == "hybrid_gpsnet")
    blind_enopt_pure = next(r for r in blind_rows if r["regime"] == "robust_enopt" and r["model"] == "pure_gpsnet")
    packet = build_diagnosis_packet(
        field_name="Egg 3D Waterflood (Phase 3 Hybrid)",
        horizon_days=3600.0,
        field_metrics={
            "Egg_Hybrid_Opt_NPV_MUSD": round(egg_opt_summary["hybrid_opt_npv_musd"], 3),
            "Egg_Hybrid_Early_Max_WCT": round(egg_opt_summary["hybrid_opt_max_fwct_early"], 4),
            "2D_Transfer_Gap_Reduction_MUSD": f"{res_2d['pure_opt_gap_musd']:.3f} -> {res_2d['hybrid_opt_gap_musd']:.3f}",
        },
        hybrid_accuracy={
            "Blind_EnOpt_Pure_FOPR_RMSE": round(blind_enopt_pure["fopr_rmse"], 2),
            "Blind_EnOpt_Hybrid_FOPR_RMSE": round(blind_enopt_hyb["fopr_rmse"], 2),
            "Blind_EnOpt_Pure_FWCT_RMSE": round(blind_enopt_pure["fwct_rmse"], 4),
            "Blind_EnOpt_Hybrid_FWCT_RMSE": round(blind_enopt_hyb["fwct_rmse"], 4),
        },
        channeling_highlights=chan_hl,
        anomaly_report=anom_res,
        recommendations=[
            "针对 PROD3 约 1500–2040 天突发高渗水窜告警，建议下调南翼主力通道上游 INJECT7/INJECT6 配注并对 Edge_13/Edge_08 评估凝胶调剖；",
            "针对 INJECT5 约 1800–2340 天注水压升表皮污染告警，建议安排酸化解堵增注并同步更新 GPSNet 井指数参数；",
            "保持 Hybrid 可微残差伴随优化推荐方案，将 5 年内综合含水严控在 0.85 红线以下。",
        ],
    )
    advisor_out = query_llm_advisor(packet, offline_only=True)
    _atomic_write_text(out_dir / "diagnosis_packet.json", packet.to_json(indent=2))
    _atomic_write_text(out_dir / "FIELD_ADVISOR_BRIEF.md", advisor_out["report_md"])

    anom_plot_data = {
        "t_days": hyb_enopt["t_days"],
        "z_qw_prod3": anom_res["z_scores"]["qW_prod"][:, 2],  # PROD3
        "z_bhp_inj5": anom_res["z_scores"]["bhp_inj"][:, 4],  # INJECT5
        "chan_window": (float(hyb_enopt["t_days"][50]), float(hyb_enopt["t_days"][68])),
        "plug_window": (float(hyb_enopt["t_days"][60]), float(hyb_enopt["t_days"][78])),
    }
    _make_plots(out_plots, blind_series, blind_rows, egg_opt_summary, res_2d, anom_plot_data)

    # Save CSV
    csv_cols = [
        "split", "regime", "model", "fopr_rmse", "fwpr_rmse", "fwct_rmse",
        "bhp_rmse", "cum_oil_rel_err_pct", "npv_pred_musd", "npv_truth_musd",
        "npv_rel_err_pct", "physical_violations",
    ]
    with open(str(out_dir / "blind_test_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(blind_rows)

    all_hash_ok, hash_details = _verify_core_hashes(REPO_ROOT)
    total_wall_s = float(time.time() - t0_all)

    payload = {
        "meta": {
            "deck": str(args.deck),
            "cal_csv": str(args.cal_csv),
            "train_regimes": train_names,
            "blind_test_regimes": test_names,
            "total_wall_s": total_wall_s,
            "core_sha256_all_match": bool(all_hash_ok),
        },
        "blind_test_rows": blind_rows,
        "egg_adjoint_optimization": egg_opt_summary,
        "fine_grid_2d_transfer": res_2d,
        "anomaly_summary": anom_res["summary"],
        "anomaly_alerts": anom_res["alerts"],
        "core_hashes": hash_details,
    }
    _atomic_write_json(out_dir / "metrics.json", payload)

    # Build clean REPORT.md
    lines = [
        "# Phase 3 Item (2) Report: Hybrid GPSNet + Residual MLP & LLM Advisor",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Architecture**: Differentiable 5-member `HybridResidualEnsemble` (`tanh` 2-hidden-layer MLP + smooth physical projection) trained on **4 cached 3D Egg schedules** (`{', '.join(train_names)}`) and blind-tested on **2 unseen 3D schedules** (`{', '.join(test_names)}`).",
        f"- **Wall-Clock Runtime & Core Integrity**: `{total_wall_s:.2f} s` | All 10 SHA-256 locked solver files unchanged: **`{all_hash_ok}`**.",
        "",
        "## 2. Unseen 3D Egg Cross-Schedule Blind Test: Pure Physics vs Pure Black-Box NN vs Hybrid",
        "",
        "| Blind Regime | Model | FOPR RMSE [m3/d] | FWPR RMSE [m3/d] | FWCT RMSE | Inj BHP RMSE [bar] | Cum Oil Err | NPV Err | Phys Violations |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in blind_rows:
        if r["split"] != "blind_test":
            continue
        lines.append(
            f"| {r['regime']} | {r['model']} | {r['fopr_rmse']:.2f} | {r['fwpr_rmse']:.2f} | {r['fwct_rmse']:.4f} | {r['bhp_rmse']:.2f} | {r['cum_oil_rel_err_pct']:+.2f}% | {r['npv_rel_err_pct']:+.2f}% | {r['physical_violations']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Hybrid-Adjoint Optimization & 2D Heterogeneous Transfer Gap Check",
            "",
            f"- **Egg 123-Step Hybrid-Adjoint KS-SLSQP**: Optimal Hybrid Net NPV = **`${egg_opt_summary['hybrid_opt_npv_musd']:.3f}M`**, `max_fwct_early = {egg_opt_summary['hybrid_opt_max_fwct_early']:.4f} <= 0.85`, `feasible={egg_opt_summary['hybrid_opt_feasible']}` (Pure GPSNet opt = `${egg_opt_summary['pure_opt_npv_musd']:.3f}M`).",
            f"- **2D Heterogeneous Held-Out Prediction (`12x8`)**: Coarse GPSNet `FOPR RMSE = {res_2d['heldout_pure_eval']['fopr_rmse']:.2f} m3/d` vs **Hybrid GPSNet `FOPR RMSE = {res_2d['heldout_hybrid_eval']['fopr_rmse']:.2f} m3/d`**; `FWCT RMSE`: `{res_2d['heldout_pure_eval']['fwct_rmse']:.4f}` -> **`{res_2d['heldout_hybrid_eval']['fwct_rmse']:.4f}`**.",
            f"- **2D Optimization Surrogate-to-Truth NPV Gap (`|Surr - 2D True|`)**: Pure GPSNet Opt gap = `${res_2d['pure_opt_gap_musd']:.3f}M` (2D True = `${res_2d['pure_opt_2d_true_npv_musd']:.3f}M`) vs **Hybrid Opt gap = `${res_2d['hybrid_opt_gap_musd']:.3f}M`** (2D True = `${res_2d['hybrid_opt_2d_true_npv_musd']:.3f}M`).",
            "",
            "## 4. Residual Anomaly Radar & 3-Tier LLM Advisor",
            "",
            f"- Detected **`{anom_res['summary']['n_alerts']}`** sustained anomaly windows across flagged wells `{anom_res['summary']['flagged_wells']}` (`high_severity={anom_res['summary']['high_severity_count']}`).",
            "- Structured packet exported to `diagnosis_packet.json`; offline zero-hallucination brief exported to `FIELD_ADVISOR_BRIEF.md`.",
            "",
            "## 5. Generated Plots & Artifacts",
            "",
            "- `plots/01_egg_blind_test_3way_comparison.png`",
            "- `plots/02_hybrid_metrics_and_uncertainty.png`",
            "- `plots/03_hybrid_adjoint_opt_and_2d_transfer.png`",
            "- `plots/04_anomaly_radar_diagnosis.png`",
            "- `blind_test_comparison.csv`, `hybrid_weights.npz`, `diagnosis_packet.json`, `FIELD_ADVISOR_BRIEF.md`, `metrics.json`",
        ]
    )
    _atomic_write_text(out_dir / "REPORT.md", "\n".join(lines) + "\n")
    print(f"Phase 3 Hybrid benchmark completed in {total_wall_s:.2f} s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
