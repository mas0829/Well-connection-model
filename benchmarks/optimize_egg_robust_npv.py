"""Multi-realization ensemble robust NPV & water-cut control benchmark on the Egg model.

Implements Phase 2 (Milestone M4) of the Egg waterflooding robust optimization workflow:
- Constructs the 100-realization 3D-corridor-grounded ``EGG_15_EDGES`` GPSNet ensemble
  from ``PERM1_ECL.INC``..``PERM100_ECL.INC`` (with automatic perturbed fallback if absent)
  and partitions it via deterministic quantile stratification into 20 training and 80
  held-out geological realizations.
- Compares 5 strategies under identical Egg control & safety constraints
  (``q_inj in [0, 150] m3/d``, ``sum(q_inj) <= 636 m3/d``, ``bhp <= 420 bar``,
  ``FWCT(<=1800d) <= 0.85``):
  1. ``uniform_base``: Uniform ``79.5 m3/d`` baseline.
  2. ``det_nominal``: Phase 1 deterministic nominal WCT-constrained policy.
  3. ``robust_adjoint_mean_cvar``: Exact Multi-RHS Ensemble-Adjoint Mean-CVaR + CVaR WCT.
  4. ``robust_adjoint_cvar``: Exact Multi-RHS Ensemble-Adjoint Pure CVaR + KS worst-case WCT.
  5. ``robust_enopt``: Gradient-free temporal-covariance EnOpt (Mean-CVaR + CVaR WCT).
- Evaluates out-of-sample held-out NPV & early-WCT risk distributions across all 80
  test realizations, selects representative ``P10``, ``P50``, ``P90`` 3D realizations,
  and performs 4-model x 3-policy fine-scale 18,553-cell 3D Egg transfer validation.
- Writes reproducible CSV, JSON, NPZ, Matplotlib 2.2.3 PNG plots, and ``REPORT.md``
  deliverables under ``--output-dir``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pymrst.ad import NonLinearSolver, simulate_schedule_ad
from pymrst.core.state import State, WellSol
from pymrst.io import init_eclipse_problem_ad
from pymrst.opt import (
    EGG_15_EDGES,
    FastOilWaterAdapter,
    GeologicalEnsemble,
    InjectorRateControlSpec,
    RealizationMember,
    build_egg_3d_gpsnet_ensemble,
    cvar_lower,
    cvar_upper,
    evaluate_ensemble,
    evaluate_ensemble_member,
    fast_simulate_schedule_ad,
    ks_aggregate,
    ks_weights,
    make_ensemble_adjoint_ks_eval,
    mean_cvar_value_and_weights,
    project_controls_feasible,
    select_representative_realizations,
    smooth_cvar_upper,
    solve_enopt,
    solve_ks_slsqp,
    step_production_metrics,
    temporal_smoothness_penalty,
)
from pymrst.units import barsa, day, gravity_context

DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)
DEFAULT_PERM_DIR = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\Permeability_Realizations"
)

BASELINE_CORE_SHA256: Dict[str, str] = {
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

POLICIES: Tuple[str, ...] = (
    "uniform_base",
    "det_nominal",
    "robust_adjoint_mean_cvar",
    "robust_adjoint_cvar",
    "robust_enopt",
)

POLICY_LABELS: Dict[str, str] = {
    "uniform_base": "Uniform Base (79.5 m3/d)",
    "det_nominal": "Det Nominal (Phase 1 WCT-Opt)",
    "robust_adjoint_mean_cvar": "Robust Adjoint Mean-CVaR",
    "robust_adjoint_cvar": "Robust Adjoint Pure CVaR",
    "robust_enopt": "Robust EnOpt (Mean-CVaR)",
}

POLICY_COLORS: Dict[str, str] = {
    "uniform_base": "#495057",
    "det_nominal": "#E67700",
    "robust_adjoint_mean_cvar": "#1C7ED6",
    "robust_adjoint_cvar": "#2B8A3E",
    "robust_enopt": "#7048E8",
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(str(tmp), str(path))


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2))


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "wb") as f:
        np.savez(f, **arrays)
    os.replace(str(tmp), str(path))


def _compute_core_hashes(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    for rel_path, expected in BASELINE_CORE_SHA256.items():
        fpath = repo_root / rel_path
        if not fpath.is_file():
            results[rel_path] = {"expected": expected, "actual": "MISSING", "match": False}
            continue
        h = hashlib.sha256()
        with open(str(fpath), "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        actual = h.hexdigest().upper()
        results[rel_path] = {
            "expected": expected,
            "actual": actual,
            "match": actual == expected.upper(),
        }
    return results


def _reconstruct_states(
    qWs: np.ndarray,
    qOs: np.ndarray,
    bhp: np.ndarray,
    status: np.ndarray,
    wtype: np.ndarray,
    well_names: Sequence[str],
    well_signs: np.ndarray,
) -> List[State]:
    states: List[State] = []
    n_steps, n_wells = qWs.shape
    for i in range(n_steps):
        wlist: List[WellSol] = []
        for j in range(n_wells):
            wlist.append(
                WellSol(
                    flux=np.empty(0, dtype=np.float64),
                    pressure=float(bhp[i, j]),
                    qWs=float(qWs[i, j]),
                    qOs=float(qOs[i, j]),
                    status=bool(status[i, j]),
                    name=str(well_names[j]),
                    type=str(wtype[i, j]),
                    sign=int(well_signs[j]),
                )
            )
        states.append(
            State(
                pressure=np.zeros(0, dtype=np.float64),
                s=np.zeros((0, 2), dtype=np.float64),
                flux=np.zeros(0, dtype=np.float64),
                well_sol=wlist,
            )
        )
    return states


def _apply_member_wi_to_schedule(schedule: Any, wi_list: Sequence[np.ndarray]) -> None:
    for ctrl in schedule.control:
        if ctrl.W is None:
            continue
        for k, w in enumerate(ctrl.W):
            if k >= len(wi_list):
                break
            wi_arr = np.asarray(wi_list[k], dtype=np.float64).ravel()
            n_perf = int(w.cells.size)
            if wi_arr.size == n_perf:
                w.WI = wi_arr.copy()
            elif wi_arr.size == 1:
                w.WI = np.full(n_perf, float(wi_arr[0]), dtype=np.float64)
            else:
                w.WI = np.full(n_perf, float(np.sum(wi_arr)), dtype=np.float64)


def _load_or_solve_det_nominal(
    phase1_dir: Path,
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    u0: np.ndarray,
    early_steps: Sequence[int],
    *,
    econ: Dict[str, float],
    wct_limit: float,
    smooth_weight: float,
    obj_scale: float,
) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    """Load Phase 1 winning nominal WCT-constrained schedule or solve on-the-fly."""
    sched_path = phase1_dir / "schedules.npz"
    met_path = phase1_dir / "metrics.json"
    if sched_path.is_file():
        win_key = "case5_ks_slsqp"
        if met_path.is_file():
            try:
                p1_met = json.loads(met_path.read_text(encoding="utf-8"))
                win_key = str(p1_met.get("meta", {}).get("winning_wct_case", win_key))
            except Exception:
                pass
        key_map = {
            "case5_ks_slsqp": "u_case5",
            "case4_alm": "u_case4",
            "case3a_uncon_le": "u_case3a",
            "case3b_uncon_eq": "u_case3b",
            "case6_combined": "u_case6",
        }
        cand_keys = [key_map.get(win_key, "u_" + win_key), "u_case5", "u_case4"]
        with np.load(str(sched_path), allow_pickle=False) as d:
            for k in cand_keys:
                if k in d:
                    u_raw = np.asarray(d[k], dtype=np.float64).ravel()
                    if u_raw.size == spec.dim:
                        u_proj = project_controls_feasible(u_raw, spec)
                        return u_proj, u_raw.copy(), f"phase1:{win_key} ({k})"

    print("[Phase1 Fallback] Solving deterministic nominal WCT-constrained baseline...", flush=True)
    base_W = ensemble.base_setup.schedule.control[0].W or []
    nom_member = RealizationMember(
        realization_id="Nominal",
        index=0,
        weight=1.0,
        pv=np.asarray(ensemble.base_setup.model.operators.pv, dtype=np.float64).copy(),
        T=np.asarray(ensemble.base_setup.model.operators.T, dtype=np.float64).copy(),
        WI=[np.asarray(w.WI, dtype=np.float64).copy() for w in base_W],
    )
    nom_ens = GeologicalEnsemble(
        base_setup=ensemble.base_setup,
        members=[nom_member],
        train_indices=np.array([0], dtype=np.intp),
        test_indices=np.empty(0, dtype=np.intp),
        source="nominal",
    )
    lin_eq, lin_ineq = spec.linear_constraints()
    u_curr = u0.copy()
    for beta, mit in ((120.0, 24), (240.0, 18)):
        eval_fn = make_ensemble_adjoint_ks_eval(
            nom_ens,
            spec,
            indices=[0],
            econ=econ,
            alpha=1.0,
            risk_aversion=0.0,
            wct_limit=float(wct_limit),
            early_steps=early_steps,
            wct_risk_mode="ks_worst",
            ks_beta_time=float(beta),
            ks_beta_ens=float(beta),
            smooth_weight=float(smooth_weight),
            obj_scale=float(obj_scale),
            workers=1,
        )
        res = solve_ks_slsqp(
            u_curr,
            eval_fn,
            lin_eq=lin_eq,
            lin_ineq=lin_ineq,
            max_it=mit,
            ftol=1e-5,
            obj_scale=float(obj_scale),
            viol_tol=1e-3,
            verbose=False,
        )
        u_curr = res["u_opt"].copy()
    return project_controls_feasible(u_curr, spec), None, "solved_on_the_fly"


_GPS_WORKER_STATE: Dict[str, Any] = {}


def _init_gps_worker(
    deck_str: str,
    perm_dir_str: str,
    cal_csv_str: str,
    cache_path_str: str,
    n_train: int,
    n_test: int,
    seed: int,
    n_ctrl: int,
    econ: Dict[str, float],
    early_steps: List[int],
) -> None:
    """Initialize cached GPSNet ensemble once per ProcessPoolExecutor worker."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    ens = build_egg_3d_gpsnet_ensemble(
        Path(deck_str),
        Path(cal_csv_str),
        perm_dir=Path(perm_dir_str),
        n_train=int(n_train),
        n_test=int(n_test),
        seed=int(seed),
        nc_per_edge=10,
        corridor_radius_m=40.0,
        cache_path=Path(cache_path_str),
        force_rebuild=False,
    )
    spec = InjectorRateControlSpec(
        ens.base_setup.schedule,
        n_ctrl_periods=int(n_ctrl),
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        total_inj_eq=False,
        bhp_limit=420.0 * barsa,
    )
    _GPS_WORKER_STATE["ensemble"] = ens
    _GPS_WORKER_STATE["spec"] = spec
    _GPS_WORKER_STATE["econ"] = dict(econ)
    _GPS_WORKER_STATE["early_steps"] = list(early_steps)


def _worker_eval_gps_chunk(
    task: Tuple[np.ndarray, List[int], float, bool, float, Optional[List[List[int]]]],
) -> List[Dict[str, Any]]:
    """Evaluate a chunk of GPSNet ensemble members inside a worker process."""
    u_vec, idx_list, wct_lim, compute_grad_npv, ks_beta_time, ks_groups = task
    ens: GeologicalEnsemble = _GPS_WORKER_STATE["ensemble"]
    spec: InjectorRateControlSpec = _GPS_WORKER_STATE["spec"]
    econ: Dict[str, float] = _GPS_WORKER_STATE["econ"]
    early_steps: List[int] = _GPS_WORKER_STATE["early_steps"]

    out: List[Dict[str, Any]] = []
    for idx in idx_list:
        m = ens.members[int(idx)]
        r = evaluate_ensemble_member(
            m,
            ens.base_setup,
            spec,
            u_vec,
            econ=econ,
            wct_limit=float(wct_lim),
            early_steps=early_steps,
            compute_grad_npv=bool(compute_grad_npv),
            ks_beta=float(ks_beta_time),
            ks_period_groups=ks_groups,
        )
        out.append(
            {
                "index": int(r["index"]),
                "weight": float(r["weight"]),
                "failed": bool(r["failed"]),
                "npv_disc": float(r["npv_disc"]),
                "max_fwct_early": float(r["max_fwct_early"]),
                "c_early": r["c_early"],
                "g_ks": r["g_ks"],
                "grad_npv_u": r["grad_npv_u"],
                "J_ks_u": r["J_ks_u"],
            }
        )
    return out


def _eval_gps_pool(
    pool: Optional[ProcessPoolExecutor],
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    u_vec: np.ndarray,
    indices: Sequence[int],
    *,
    econ: Dict[str, float],
    wct_limit: float,
    early_steps: Sequence[int],
    compute_grad_npv: bool = False,
    ks_beta_time: float = 150.0,
    ks_groups: Optional[List[List[int]]] = None,
) -> Dict[str, Any]:
    """Parallel GPSNet ensemble evaluation across ``pool`` (or sequential fallback)."""
    use_idx = [int(i) for i in indices]
    if pool is None or len(use_idx) <= 1:
        return evaluate_ensemble(
            ensemble,
            spec,
            u_vec,
            indices=use_idx,
            econ=econ,
            wct_limit=float(wct_limit),
            early_steps=early_steps,
            compute_grad_npv=bool(compute_grad_npv),
            ks_beta=float(ks_beta_time),
            ks_period_groups=ks_groups,
            workers=1,
        )

    n_chunks = min(len(use_idx), int(getattr(pool, "_max_workers", 4)))
    chunks = [arr.tolist() for arr in np.array_split(np.asarray(use_idx, dtype=np.intp), n_chunks)]
    tasks = [
        (u_vec, ch, float(wct_limit), bool(compute_grad_npv), float(ks_beta_time), ks_groups)
        for ch in chunks
        if len(ch) > 0
    ]
    res_map: Dict[int, Dict[str, Any]] = {}
    for ch_res in pool.map(_worker_eval_gps_chunk, tasks):
        for r in ch_res:
            res_map[int(r["index"])] = r

    member_results = [res_map[i] for i in use_idx]
    w_raw = np.array([float(r["weight"]) for r in member_results], dtype=np.float64)
    w_sum = float(np.sum(w_raw))
    weights = w_raw / w_sum if w_sum > 0.0 else np.full(len(use_idx), 1.0 / len(use_idx), dtype=np.float64)
    npv_arr = np.array([float(r["npv_disc"]) for r in member_results], dtype=np.float64)
    max_fwct_arr = np.array([float(r["max_fwct_early"]) for r in member_results], dtype=np.float64)
    any_failed = bool(any(bool(r["failed"]) for r in member_results))
    return {
        "members": member_results,
        "weights": weights,
        "npv_disc": npv_arr,
        "max_fwct_early": max_fwct_arr,
        "wct_viol": max_fwct_arr - float(wct_limit),
        "any_failed": any_failed,
        "g_ks": np.vstack([np.asarray(r["g_ks"], dtype=np.float64) for r in member_results]) if ks_groups is not None else None,
        "grad_npv_u": np.vstack([np.asarray(r["grad_npv_u"], dtype=np.float64) for r in member_results]) if compute_grad_npv else None,
        "J_ks_u": np.stack([np.asarray(r["J_ks_u"], dtype=np.float64) for r in member_results], axis=0) if ks_groups is not None else None,
    }


def _make_pooled_ks_eval(
    pool: Optional[ProcessPoolExecutor],
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    *,
    indices: Sequence[int],
    econ: Dict[str, float],
    alpha: float,
    risk_aversion: float,
    tau_npv: float,
    wct_limit: float,
    early_steps: Sequence[int],
    wct_risk_mode: str,
    wct_alpha: float,
    tau_wct: float,
    ks_beta_time: float,
    ks_beta_ens: float,
    smooth_weight: float,
    obj_scale: float,
) -> Any:
    if pool is None:
        return make_ensemble_adjoint_ks_eval(
            ensemble,
            spec,
            indices=indices,
            econ=econ,
            alpha=float(alpha),
            risk_aversion=float(risk_aversion),
            tau_npv=float(tau_npv),
            wct_limit=float(wct_limit),
            early_steps=early_steps,
            wct_risk_mode=wct_risk_mode,
            wct_alpha=float(wct_alpha),
            tau_wct=float(tau_wct),
            ks_beta_time=float(ks_beta_time),
            ks_beta_ens=float(ks_beta_ens),
            smooth_weight=float(smooth_weight),
            obj_scale=float(obj_scale),
            workers=1,
        )

    early_use = [int(s) for s in early_steps]
    mode = str(wct_risk_mode).lower()
    if mode == "ks_worst":
        early_set = set(early_use)
        early_periods = sorted(set(int(spec.step_to_ctrl[s]) for s in early_use))
        ks_groups: List[List[int]] = [
            [int(s) for s in spec.period_step_indices(p) if int(s) in early_set]
            for p in early_periods
        ]
        ks_groups = [g for g in ks_groups if len(g) > 0]
    else:
        ks_groups = [early_use] if early_use else []
    n_ks = len(ks_groups)
    obj_sc = float(obj_scale)

    def _eval_ks(u: np.ndarray) -> Dict[str, Any]:
        u_c = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
        res = _eval_gps_pool(
            pool,
            ensemble,
            spec,
            u_c,
            indices,
            econ=econ,
            wct_limit=float(wct_limit),
            early_steps=early_use,
            compute_grad_npv=True,
            ks_beta_time=float(ks_beta_time),
            ks_groups=ks_groups if n_ks > 0 else None,
        )
        if res["any_failed"]:
            return {
                "obj": -1e12,
                "grad_obj": np.zeros(spec.dim, dtype=np.float64),
                "g_ks": np.ones(max(n_ks, 1), dtype=np.float64),
                "J_ks": np.zeros((max(n_ks, 1), spec.dim), dtype=np.float64),
                "c_true": np.ones(max(len(early_use), 1), dtype=np.float64),
                "max_true_viol": 1.0,
                "failed": True,
            }
        weights = res["weights"]
        risk_npv, w_npv, npv_info = mean_cvar_value_and_weights(
            res["npv_disc"],
            alpha=float(alpha),
            risk_aversion=float(risk_aversion),
            tau=float(tau_npv),
            weights=weights,
            tail="lower",
        )
        sm_val, sm_grad = temporal_smoothness_penalty(
            u_c.reshape(spec.n_ctrl, spec.n_inj), weight=float(smooth_weight)
        )
        obj = float(risk_npv - sm_val * obj_sc)
        grad_obj = np.einsum("r,rd->d", w_npv, res["grad_npv_u"]) - sm_grad.ravel() * obj_sc

        if n_ks == 0:
            g_ks = np.empty(0, dtype=np.float64)
            J_ks = np.empty((0, spec.dim), dtype=np.float64)
            c_true = np.empty(0, dtype=np.float64)
            max_true_viol = -float(wct_limit)
        elif mode == "ks_worst":
            g_ks_mat = res["g_ks"]
            J_ks_u = res["J_ks_u"]
            g_ks = np.zeros(n_ks, dtype=np.float64)
            J_ks = np.zeros((n_ks, spec.dim), dtype=np.float64)
            for k in range(n_ks):
                g_ks[k] = ks_aggregate(g_ks_mat[:, k], beta=float(ks_beta_ens))
                w_ens_k = ks_weights(g_ks_mat[:, k], beta=float(ks_beta_ens))
                J_ks[k] = np.einsum("r,rd->d", w_ens_k, J_ks_u[:, k, :])
            c_true = np.concatenate([np.asarray(m["c_early"], dtype=np.float64) for m in res["members"]])
            max_true_viol = float(np.max(c_true))
        else:
            c_max_smooth = res["g_ks"][:, 0]
            J_ks_u = res["J_ks_u"]
            g_ks_val, w_wct, _ = smooth_cvar_upper(
                c_max_smooth, alpha=float(wct_alpha), tau=float(tau_wct), weights=weights
            )
            g_ks = np.array([g_ks_val], dtype=np.float64)
            J_ks = np.einsum("r,rd->d", w_wct, J_ks_u[:, 0, :])[None, :]
            c_true_val, _, _ = cvar_upper(res["wct_viol"], alpha=float(wct_alpha), weights=weights)
            c_true = np.array([c_true_val], dtype=np.float64)
            max_true_viol = float(c_true_val)

        return {
            "obj": obj,
            "grad_obj": grad_obj,
            "g_ks": g_ks,
            "J_ks": J_ks,
            "c_true": c_true,
            "max_true_viol": max_true_viol,
            "risk_npv": float(risk_npv),
            "mean_npv": float(npv_info["mean"]),
            "cvar_npv": float(npv_info["cvar"]),
            "failed": False,
        }

    return _eval_ks


def _run_robust_adjoint_continuation(
    name: str,
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    u_init: np.ndarray,
    early_steps: Sequence[int],
    *,
    econ: Dict[str, float],
    alpha: float,
    risk_aversion: float,
    tau_npv: float,
    wct_limit: float,
    wct_risk_mode: str,
    wct_alpha: float,
    stage_params: Sequence[Tuple[float, float, float, int]],
    smooth_weight: float,
    obj_scale: float,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict[str, Any]:
    """2-stage continuation solve via ensemble adjoint + ``solve_ks_slsqp``."""
    lin_eq, lin_ineq = spec.linear_constraints()
    t0_all = time.time()
    u_curr = project_controls_feasible(u_init, spec)
    best_overall: Optional[Dict[str, Any]] = None
    all_hist: List[Dict[str, Any]] = []
    total_evals = 0
    total_iters = 0

    for st_idx, (tau_wct, beta_t, beta_e, mit) in enumerate(stage_params):
        eval_ks = _make_pooled_ks_eval(
            pool,
            ensemble,
            spec,
            indices=ensemble.train_indices,
            econ=econ,
            alpha=float(alpha),
            risk_aversion=float(risk_aversion),
            tau_npv=float(tau_npv),
            wct_limit=float(wct_limit),
            early_steps=early_steps,
            wct_risk_mode=wct_risk_mode,
            wct_alpha=float(wct_alpha),
            tau_wct=float(tau_wct),
            ks_beta_time=float(beta_t),
            ks_beta_ens=float(beta_e),
            smooth_weight=float(smooth_weight),
            obj_scale=float(obj_scale),
        )
        res_st = solve_ks_slsqp(
            u_curr,
            eval_ks,
            lin_eq=lin_eq,
            lin_ineq=lin_ineq,
            max_it=int(mit),
            ftol=1e-5,
            obj_scale=float(obj_scale),
            viol_tol=1e-3,
            verbose=True,
        )
        for h in res_st["history"]:
            total_evals += 1
            hc = dict(h)
            hc["eval"] = int(total_evals)
            hc["stage"] = int(st_idx + 1)
            all_hist.append(hc)
        total_iters += int(res_st["n_iters"])
        u_curr = project_controls_feasible(res_st["u_opt"], spec)
        if best_overall is None or (
            res_st["feasible"]
            and (not best_overall["feasible"] or res_st["obj_opt"] > best_overall["obj_opt"])
        ):
            best_overall = res_st

    assert best_overall is not None
    u_opt = project_controls_feasible(best_overall["u_opt"], spec)
    return {
        "name": name,
        "u_opt": u_opt,
        "obj_opt": float(best_overall["obj_opt"]),
        "max_viol": float(best_overall["max_viol"]),
        "feasible": bool(best_overall["feasible"]),
        "n_evals": int(total_evals),
        "n_iters": int(total_iters),
        "wall_time_s": float(time.time() - t0_all),
        "history": all_hist,
    }


def _evaluate_policy_split(
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
    u_vec: np.ndarray,
    indices: Sequence[int],
    *,
    econ: Dict[str, float],
    wct_limit: float,
    early_days: float,
    alpha: float,
    collect_fwct_curves: bool = False,
) -> Dict[str, Any]:
    """Evaluate a feasible policy on ``indices``, returning per-member rows, summaries, and optional FWCT curves."""
    u_c = np.clip(np.asarray(u_vec, dtype=np.float64).ravel(), 0.0, 1.0)
    use_idx = [int(i) for i in indices]
    sub_members = ensemble.select_subset(use_idx)

    rows: List[Dict[str, Any]] = []
    fwct_curves: List[np.ndarray] = []
    t_days_ref: Optional[np.ndarray] = None

    for m in sub_members:
        setup_m = ensemble.apply_member(m.index)
        sched_m = spec.schedule_from_u(u_c, template_schedule=setup_m.schedule)
        _apply_member_wi_to_schedule(sched_m, m.WI)
        adp = FastOilWaterAdapter(setup_m.model)
        _, states, rep = fast_simulate_schedule_ad(
            setup_m.state0, setup_m.model, sched_m, adapter=adp
        )
        failed = bool(rep.get("Failure", False)) or (len(states) != int(sched_m.step.val.size))
        if failed:
            rows.append(
                {
                    "index": int(m.index),
                    "realization_id": m.realization_id,
                    "weight": float(m.weight),
                    "npv_disc_usd": -1e12,
                    "npv_undisc_usd": -1e12,
                    "cum_oil_m3": 0.0,
                    "cum_water_prod_m3": 0.0,
                    "cum_water_inj_m3": 0.0,
                    "max_fwct_early": 1.0,
                    "fwct_end": 1.0,
                    "max_inj_bhp_bar": 0.0,
                    "wct_exceeded": True,
                }
            )
            if collect_fwct_curves:
                fwct_curves.append(np.ones(int(sched_m.step.val.size), dtype=np.float64))
            continue

        met = step_production_metrics(
            states,
            sched_m,
            oil_price=float(econ["oil_price"]),
            water_prod_cost=float(econ["water_prod_cost"]),
            water_inj_cost=float(econ["water_inj_cost"]),
            discount_factor=float(econ["discount_factor"]),
            early_window_days=float(early_days),
        )
        if t_days_ref is None:
            t_days_ref = np.asarray(met["t_days"], dtype=np.float64).copy()
        inj_bhp_bar = met["bhp"][:, spec.inj_indices] / barsa
        max_bhp = float(np.max(inj_bhp_bar)) if inj_bhp_bar.size > 0 else 0.0
        max_fwct = float(met["max_fwct_early"])
        rows.append(
            {
                "index": int(m.index),
                "realization_id": m.realization_id,
                "weight": float(m.weight),
                "npv_disc_usd": float(met["npv_disc"]),
                "npv_undisc_usd": float(met["npv_undisc"]),
                "cum_oil_m3": float(met["cum_oil_m3"]),
                "cum_water_prod_m3": float(met["cum_water_prod_m3"]),
                "cum_water_inj_m3": float(met["cum_water_inj_m3"]),
                "max_fwct_early": max_fwct,
                "fwct_end": float(met["fwct_end"]),
                "max_inj_bhp_bar": max_bhp,
                "wct_exceeded": bool(max_fwct > float(wct_limit)),
            }
        )
        if collect_fwct_curves:
            fwct_curves.append(np.asarray(met["FWCT"], dtype=np.float64))

    w_raw = np.array([float(r["weight"]) for r in rows], dtype=np.float64)
    w_sum = float(np.sum(w_raw))
    weights = w_raw / w_sum if w_sum > 0.0 else np.full(len(rows), 1.0 / len(rows), dtype=np.float64)

    npv_arr = np.array([float(r["npv_disc_usd"]) for r in rows], dtype=np.float64)
    oil_arr = np.array([float(r["cum_oil_m3"]) for r in rows], dtype=np.float64)
    wp_arr = np.array([float(r["cum_water_prod_m3"]) for r in rows], dtype=np.float64)
    wct_arr = np.array([float(r["max_fwct_early"]) for r in rows], dtype=np.float64)
    bhp_arr = np.array([float(r["max_inj_bhp_bar"]) for r in rows], dtype=np.float64)

    cvar_npv, _, _ = cvar_lower(npv_arr, alpha=float(alpha), weights=weights)
    cvar_wct, _, _ = cvar_upper(wct_arr, alpha=float(alpha), weights=weights)

    summary = {
        "mean_npv": float(np.sum(weights * npv_arr)),
        "std_npv": float(np.std(npv_arr)),
        "p10_npv": float(np.percentile(npv_arr, 10.0)),
        "p50_npv": float(np.percentile(npv_arr, 50.0)),
        "p90_npv": float(np.percentile(npv_arr, 90.0)),
        "cvar_npv": float(cvar_npv),
        "wct_exceed_prob": float(np.mean(wct_arr > float(wct_limit))),
        "mean_max_fwct_early": float(np.sum(weights * wct_arr)),
        "cvar_max_fwct_early": float(cvar_wct),
        "worst_fwct_early": float(np.max(wct_arr)),
        "mean_cum_oil_m3": float(np.sum(weights * oil_arr)),
        "mean_cum_water_prod_m3": float(np.sum(weights * wp_arr)),
        "max_inj_bhp_bar": float(np.max(bhp_arr)),
    }

    out: Dict[str, Any] = {
        "rows": rows,
        "weights": weights,
        "summary": summary,
        "npv_disc": npv_arr,
        "max_fwct_early": wct_arr,
        "t_days": t_days_ref,
    }
    if collect_fwct_curves and fwct_curves:
        out["fwct_curves"] = np.vstack(fwct_curves)
    return out


def _worker_run_3d_case(
    args_tuple: Tuple[str, str, Optional[str], Optional[np.ndarray], Optional[float], str],
) -> Dict[str, Any]:
    """Top-level ProcessPoolExecutor worker running one 123-step 3D Egg validation simulation."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    case_name, deck_str, perm_inc_str, u_opt, reactive_wct, cache_path_str = args_tuple
    cache_path = Path(cache_path_str)

    if cache_path.is_file():
        with np.load(str(cache_path), allow_pickle=False) as d:
            print(f"[3D Val - {case_name}] Loaded cached 3D results from {cache_path.name}", flush=True)
            return {
                "case": case_name,
                "t_fwd_s": float(np.asarray(d["t_fwd_s"]).ravel()[0]),
                "total_iters": int(np.asarray(d["total_iters"]).ravel()[0]),
                "total_cuts": int(np.asarray(d["total_cuts"]).ravel()[0]),
                "failure": bool(int(np.asarray(d["failure"]).ravel()[0])),
                "qWs": d["qWs"].copy(),
                "qOs": d["qOs"].copy(),
                "bhp": d["bhp"].copy(),
                "well_status": d["well_status"].copy(),
                "well_type": d["well_type"].copy(),
                "cached": True,
            }

    print(
        f"[3D Val - {case_name}] Starting 18,553-cell 3D Egg run (perm={Path(perm_inc_str).name if perm_inc_str else 'Nominal'})...",
        flush=True,
    )
    with gravity_context("reset", "on"):
        state0_3d, model_3d, sched_3d = init_eclipse_problem_ad(
            deck_str, perm_inc_path=perm_inc_str, step_limit=123
        )
        if u_opt is not None:
            spec_tmp = InjectorRateControlSpec(
                sched_3d,
                n_ctrl_periods=12,
                rate_bounds=(0.0, 150.0 / day),
                total_inj_max=636.0 / day,
                bhp_limit=420.0 * barsa,
            )
            sched_run = spec_tmp.apply_to_3d_schedule(u_opt, sched_3d)
        else:
            sched_run = sched_3d

        solver = NonLinearSolver()
        t0 = time.time()
        ws_list, states_3d, rep = simulate_schedule_ad(
            state0_3d, model_3d, sched_run, non_linear_solver=solver
        )
        t_fwd = float(time.time() - t0)

    n_steps = len(states_3d)
    qWs = np.array([[w.qWs for w in row] for row in ws_list], dtype=np.float64)
    qOs = np.array([[w.qOs for w in row] for row in ws_list], dtype=np.float64)
    bhp = np.array([[w.pressure for w in row] for row in ws_list], dtype=np.float64)
    w_stat = np.array([[bool(w.status) for w in row] for row in ws_list], dtype=bool)
    w_type = np.array([[str(w.type) for w in row] for row in ws_list], dtype="U16")

    step_reps = rep.get("ControlstepReports", [])
    tot_its = int(sum(int(r.get("Iterations", 0)) for r in step_reps))
    tot_cuts = int(sum(int(r.get("TimestepCuts", 0)) for r in step_reps))
    failure = bool(rep.get("Failure", False)) or (n_steps != int(sched_run.step.val.size))

    _atomic_save_npz(
        cache_path,
        t_fwd_s=np.array([t_fwd], dtype=np.float64),
        total_iters=np.array([tot_its], dtype=np.intp),
        total_cuts=np.array([tot_cuts], dtype=np.intp),
        failure=np.array([1 if failure else 0], dtype=np.intp),
        qWs=qWs,
        qOs=qOs,
        bhp=bhp,
        well_status=w_stat,
        well_type=w_type,
    )
    print(
        f"[3D Val - {case_name}] Finished in {t_fwd:.1f}s | failure={failure}, iters={tot_its}, cuts={tot_cuts}",
        flush=True,
    )
    return {
        "case": case_name,
        "t_fwd_s": t_fwd,
        "total_iters": tot_its,
        "total_cuts": tot_cuts,
        "failure": failure,
        "qWs": qWs,
        "qOs": qOs,
        "bhp": bhp,
        "well_status": w_stat,
        "well_type": w_type,
        "cached": False,
    }


def _generate_plots(
    plots_dir: Path,
    heldout_evals: Dict[str, Dict[str, Any]],
    opt_histories: Dict[str, List[Dict[str, Any]]],
    schedules_u: Dict[str, np.ndarray],
    spec: InjectorRateControlSpec,
    val_3d_records: List[Dict[str, Any]],
    win_adj_key: str,
    alpha: float,
    wct_redline: float,
    early_days: float,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # 1. Held-out NPV CDF & Boxplot
    fig, (ax_cdf, ax_box) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    for pol in POLICIES:
        npvs_m = np.sort(heldout_evals[pol]["npv_disc"]) / 1e6
        cdf = np.arange(1, npvs_m.size + 1, dtype=np.float64) / float(npvs_m.size)
        ls = "--" if pol == "uniform_base" else ("-." if pol == "det_nominal" else "-")
        ax_cdf.plot(npvs_m, cdf, linestyle=ls, linewidth=2.1, color=POLICY_COLORS[pol], label=POLICY_LABELS[pol])
    ax_cdf.axhline(float(alpha), color="#C92A2A", linestyle=":", linewidth=1.3, label=f"Tail alpha={alpha:.2f}")
    ax_cdf.set_xlabel("Held-Out Discounted NPV [M USD]")
    ax_cdf.set_ylabel("Empirical CDF")
    ax_cdf.set_title(f"Held-Out NPV Empirical CDF (N={heldout_evals['det_nominal']['npv_disc'].size})", fontsize=10.5)
    ax_cdf.grid(True, alpha=0.3)
    ax_cdf.legend(loc="upper left", fontsize=7.8)

    box_data = [heldout_evals[pol]["npv_disc"] / 1e6 for pol in POLICIES]
    short_labels = ["Uniform\nBase", "Det\nNominal", "Rob Adj\nMean-CVaR", "Rob Adj\nPure CVaR", "Rob\nEnOpt"]
    bp = ax_box.boxplot(box_data, labels=short_labels, patch_artist=True, showfliers=True)
    for patch, pol in zip(bp["boxes"], POLICIES):
        patch.set_facecolor(POLICY_COLORS[pol])
        patch.set_alpha(0.65)
    for med in bp["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.8)
    ax_box.set_ylabel("Held-Out Discounted NPV [M USD]")
    ax_box.set_title("Held-Out NPV Spread & Downside Tail", fontsize=10.5)
    ax_box.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Out-of-Sample Held-Out NPV Distribution Across Geological Realizations", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = plots_dir / "01_heldout_npv_cdf_and_boxplot.png"
    fig.savefig(str(p1), dpi=180)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Tail Risk CVaR vs Mean NPV & Early-WCT Exceedance
    fig, (ax_pareto, ax_exc) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    for pol in POLICIES:
        sm = heldout_evals[pol]["summary"]
        mean_m = sm["mean_npv"] / 1e6
        cvar_m = sm["cvar_npv"] / 1e6
        exc_pct = 100.0 * sm["wct_exceed_prob"]
        sz = 120.0 + 4.0 * exc_pct
        ax_pareto.scatter([mean_m], [cvar_m], s=sz, color=POLICY_COLORS[pol], edgecolor="#111111", linewidth=1.0, zorder=4, label=POLICY_LABELS[pol])
        ax_pareto.annotate(
            f"{short_labels[POLICIES.index(pol)].replace(chr(10), ' ')}\n(exc={exc_pct:.1f}%)",
            (mean_m, cvar_m),
            textcoords="offset points",
            xytext=(6, -4),
            fontsize=7.6,
        )
    ax_pareto.set_xlabel("Held-Out Mean NPV [M USD]")
    ax_pareto.set_ylabel(f"Held-Out CVaR_{alpha:.2f} NPV [M USD]")
    ax_pareto.set_title("Mean-CVaR Risk-Return Tradeoff (Held-Out)", fontsize=10.5)
    ax_pareto.grid(True, alpha=0.3)
    ax_pareto.legend(loc="lower right", fontsize=7.6)

    xs = np.arange(len(POLICIES))
    exc_vals = [100.0 * heldout_evals[pol]["summary"]["wct_exceed_prob"] for pol in POLICIES]
    cvar_wcts = [heldout_evals[pol]["summary"]["cvar_max_fwct_early"] for pol in POLICIES]
    bars = ax_exc.bar(xs, exc_vals, color=[POLICY_COLORS[p] for p in POLICIES], alpha=0.85, edgecolor="#222222")
    for b_rect, ev, cw in zip(bars, exc_vals, cvar_wcts):
        ax_exc.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            ev + 1.2,
            f"{ev:.1f}%\n(CVaR={cw:.3f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax_exc.set_xticks(xs)
    ax_exc.set_xticklabels(short_labels, fontsize=8.2)
    ax_exc.set_ylabel(f"Early FWCT > {wct_redline:.2f} Exceedance [%]")
    ax_exc.set_ylim(0.0, max(exc_vals + [10.0]) * 1.22)
    ax_exc.set_title("Out-of-Sample Early Breakthrough Exceedance Probability", fontsize=10.5)
    ax_exc.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Tail-Risk Control: Expected Value vs Worst-15% CVaR & Water-Cut Reliability", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = plots_dir / "02_tail_risk_cvar_vs_mean.png"
    fig.savefig(str(p2), dpi=180)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Early WCT Risk Envelopes (Median + P90 across held-out realizations)
    fig, (ax_env, ax_hist) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    t_days = heldout_evals["det_nominal"].get("t_days")
    if t_days is None:
        t_days = spec.t_cum / day
    for pol in POLICIES:
        curves = heldout_evals[pol].get("fwct_curves")
        if curves is None:
            continue
        p50_c = np.percentile(curves, 50.0, axis=0)
        p90_c = np.percentile(curves, 90.0, axis=0)
        col = POLICY_COLORS[pol]
        ax_env.plot(t_days, p50_c, color=col, linewidth=2.0, label=f"{POLICY_LABELS[pol]} (P50)")
        ax_env.fill_between(t_days, p50_c, p90_c, color=col, alpha=0.14)
        ax_env.plot(t_days, p90_c, color=col, linewidth=1.1, linestyle="--", alpha=0.85)
    ax_env.axvspan(0.0, float(early_days), color="#FFF3BF", alpha=0.35, label="5-yr Window")
    ax_env.plot([0.0, float(early_days)], [float(wct_redline), float(wct_redline)], color="#C92A2A", linestyle="--", linewidth=1.8, label=f"Redline ({wct_redline:.2f})")
    ax_env.set_xlabel("Time [days]")
    ax_env.set_ylabel("Field Water Cut (FWCT) [frac]")
    ax_env.set_ylim(-0.02, 1.03)
    ax_env.set_title("Held-Out FWCT P50 (Solid) & P90 Envelope (Shaded/Dashed)", fontsize=10.5)
    ax_env.grid(True, alpha=0.3)
    ax_env.legend(loc="lower right", fontsize=7.2)

    wct_box = [heldout_evals[pol]["max_fwct_early"] for pol in POLICIES]
    bp_w = ax_hist.boxplot(wct_box, labels=short_labels, patch_artist=True, showfliers=True)
    for patch, pol in zip(bp_w["boxes"], POLICIES):
        patch.set_facecolor(POLICY_COLORS[pol])
        patch.set_alpha(0.65)
    for med in bp_w["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.8)
    ax_hist.axhline(float(wct_redline), color="#C92A2A", linestyle="--", linewidth=1.6, label=f"Redline ({wct_redline:.2f})")
    ax_hist.set_ylabel(f"Max FWCT (t <= {early_days:.0f} d)")
    ax_hist.set_title("Distribution of Early-Window Peak FWCT (Held-Out)", fontsize=10.5)
    ax_hist.grid(True, axis="y", alpha=0.3)
    ax_hist.legend(loc="lower left", fontsize=8.0)

    fig.suptitle("Early-Window Water-Cut Risk Envelopes Across 80 Held-Out Realizations", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p3 = plots_dir / "03_early_wct_risk_envelopes.png"
    fig.savefig(str(p3), dpi=180)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Robust Optimization Convergence
    fig, (ax_obj, ax_viol) = plt.subplots(1, 2, figsize=(13.6, 5.0))
    for pol, lbl in (
        ("robust_adjoint_mean_cvar", "Robust Adjoint Mean-CVaR (KS-SLSQP)"),
        ("robust_adjoint_cvar", "Robust Adjoint Pure CVaR (KS-SLSQP)"),
        ("robust_enopt", "Robust EnOpt (Mean-CVaR)"),
    ):
        hist = opt_histories.get(pol, [])
        if not hist:
            continue
        if pol == "robust_enopt":
            xs_h = [int(h["n_evals"]) for h in hist]
            ys_o = [float(h["obj"]) / 1e6 for h in hist]
            ys_v = [float(h["wct_viol"]) for h in hist]
        else:
            xs_h = [int(h["eval"]) for h in hist if not h.get("failed", False)]
            ys_o = [float(h["obj"]) / 1e6 for h in hist if not h.get("failed", False)]
            ys_v = [float(h["max_viol"]) for h in hist if not h.get("failed", False)]
        ax_obj.plot(xs_h, ys_o, "-o", markersize=3.2, linewidth=1.8, color=POLICY_COLORS[pol], label=lbl)
        ax_viol.plot(xs_h, ys_v, "-o", markersize=3.2, linewidth=1.8, color=POLICY_COLORS[pol], label=lbl)

    ax_obj.set_xlabel("Training Ensemble Evaluations")
    ax_obj.set_ylabel("Training Risk Objective [M USD]")
    ax_obj.set_title("Training Risk-Objective Convergence", fontsize=10.5)
    ax_obj.grid(True, alpha=0.3)
    ax_obj.legend(loc="lower right", fontsize=8.0)

    ax_viol.axhline(0.0, color="#2B8A3E", linestyle="--", linewidth=1.4, label="Feasibility Boundary (0.0)")
    ax_viol.set_xlabel("Training Ensemble Evaluations")
    ax_viol.set_ylabel(f"Early WCT Constraint Violation (WCT - {wct_redline:.2f})")
    ax_viol.set_title("Training WCT Risk Feasibility Convergence", fontsize=10.5)
    ax_viol.grid(True, alpha=0.3)
    ax_viol.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Robust Optimization Convergence: Multi-RHS Ensemble Adjoint vs Gradient-Free EnOpt", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p4 = plots_dir / "04_robust_opt_convergence.png"
    fig.savefig(str(p4), dpi=180)
    plt.close(fig)
    generated.append(p4.name)

    # 5. Policy Schedule Comparison (2x2 heatmaps)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2))
    sched_items = [
        ("det_nominal", "Deterministic Nominal (Phase 1)"),
        ("robust_adjoint_mean_cvar", "Robust Adjoint Mean-CVaR"),
        ("robust_adjoint_cvar", "Robust Adjoint Pure CVaR"),
        ("robust_enopt", "Robust EnOpt (Mean-CVaR)"),
    ]
    im_last = None
    for idx, (pol, title) in enumerate(sched_items):
        ax = axes[idx // 2, idx % 2]
        q_2d = spec.rates_from_u(schedules_u[pol]) * day
        im_last = ax.imshow(q_2d.T, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=150.0)
        ax.set_title(title, fontsize=10.0)
        ax.set_yticks(np.arange(spec.n_inj))
        ax.set_yticklabels(spec.inj_names, fontsize=8.0)
        ax.set_xticks(np.arange(spec.n_ctrl))
        ax.set_xticklabels([f"P{k + 1}" for k in range(spec.n_ctrl)], fontsize=7.8)
        for ii in range(spec.n_inj):
            for kk in range(spec.n_ctrl):
                val = q_2d[kk, ii]
                tcol = "white" if val > 95.0 else "#111111"
                ax.text(kk, ii, f"{val:.0f}", ha="center", va="center", color=tcol, fontsize=6.5)
    cbar = fig.colorbar(im_last, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Injection Target Rate [m3/day]")
    fig.suptitle("Optimized 8-Injector Rate Schedules (12 x 300-day Control Periods)", fontsize=12)
    p5 = plots_dir / "05_policy_schedule_comparison.png"
    fig.savefig(str(p5), dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p5.name)

    # 6. 3D Nominal / P10 / P50 / P90 Validation
    fig, (ax_npv, ax_wct) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    q_order = ["Nominal", "P10", "P50", "P90"]
    pol_3d = ["det_nominal", win_adj_key, "robust_enopt"]
    if val_3d_records:
        rec_map = {(r["quantile_label"], r["policy"]): r for r in val_3d_records}
        x_q = np.arange(len(q_order))
        width = 0.25
        for p_idx, pol in enumerate(pol_3d):
            npv_vals = [rec_map.get((q, pol), {}).get("npv_disc_usd", 0.0) / 1e6 for q in q_order]
            wct_vals = [rec_map.get((q, pol), {}).get("max_fwct_early", 0.0) for q in q_order]
            off = (p_idx - 1) * width
            bars_n = ax_npv.bar(x_q + off, npv_vals, width=width, color=POLICY_COLORS[pol], alpha=0.88, edgecolor="#222222", label=POLICY_LABELS[pol])
            bars_w = ax_wct.bar(x_q + off, wct_vals, width=width, color=POLICY_COLORS[pol], alpha=0.88, edgecolor="#222222", label=POLICY_LABELS[pol])
            for br, nv in zip(bars_n, npv_vals):
                ax_npv.text(br.get_x() + br.get_width() / 2.0, nv + 0.3, f"{nv:.1f}", ha="center", va="bottom", fontsize=7.0)
            for br, wv in zip(bars_w, wct_vals):
                ax_wct.text(br.get_x() + br.get_width() / 2.0, wv + 0.01, f"{wv:.3f}", ha="center", va="bottom", fontsize=7.0)

        ax_npv.set_xticks(x_q)
        ax_npv.set_xticklabels(q_order, fontsize=9.2)
        ax_npv.set_ylabel("3D Discounted NPV [M USD]")
        ax_npv.set_title("3D Fine-Scale Egg NPV (Nominal, P10, P50, P90)", fontsize=10.5)
        ax_npv.set_ylim(0.0, max(1.0, ax_npv.get_ylim()[1] * 1.12))
        ax_npv.grid(True, axis="y", alpha=0.3)
        ax_npv.legend(loc="lower right", fontsize=7.6)

        ax_wct.axhline(float(wct_redline), color="#C92A2A", linestyle="--", linewidth=1.6, label=f"Redline ({wct_redline:.2f})")
        ax_wct.set_xticks(x_q)
        ax_wct.set_xticklabels(q_order, fontsize=9.2)
        ax_wct.set_ylabel(f"3D Max FWCT (t <= {early_days:.0f} d)")
        ax_wct.set_title("3D Early-Window Peak Water Cut", fontsize=10.5)
        ax_wct.set_ylim(0.0, 1.05)
        ax_wct.grid(True, axis="y", alpha=0.3)
        ax_wct.legend(loc="lower right", fontsize=7.6)
    else:
        ax_npv.text(0.5, 0.5, "3D Validation Skipped (--skip-3d)", ha="center", va="center", transform=ax_npv.transAxes)
        ax_wct.text(0.5, 0.5, "3D Validation Skipped (--skip-3d)", ha="center", va="center", transform=ax_wct.transAxes)

    fig.suptitle("18,553-Cell 3D Egg Fine-Scale Transfer Validation Across Representative Realizations", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p6 = plots_dir / "06_3d_p10_p50_p90_validation.png"
    fig.savefig(str(p6), dpi=180)
    plt.close(fig)
    generated.append(p6.name)

    return generated


def _write_report(
    report_path: Path,
    meta: Dict[str, Any],
    opt_stats: Dict[str, Dict[str, Any]],
    train_summary: Dict[str, Dict[str, Any]],
    heldout_summary: Dict[str, Dict[str, Any]],
    rep_3d: Dict[str, Dict[str, Any]],
    val_3d_records: List[Dict[str, Any]],
    core_hashes: Dict[str, Dict[str, Any]],
    plot_names: Sequence[str],
) -> None:
    lines: List[str] = []
    lines.append("# Egg Model Multi-Realization Robust Waterflooding Optimization Report")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    det_ho = heldout_summary["det_nominal"]
    win_adj = meta["winning_robust_adjoint"]
    adj_ho = heldout_summary[win_adj]
    en_ho = heldout_summary["robust_enopt"]
    lines.append(
        f"- **Ensemble & Split**: `{meta['n_total']}` Egg realizations (`source={meta['ensemble_source']}`), "
        f"stratified into `{meta['n_train']}` training and `{meta['n_test']}` out-of-sample held-out realizations (`seed={meta['seed']}`)."
    )
    lines.append(
        f"- **Risk Formulation**: Lower-tail NPV CVaR (`alpha={meta['alpha']:.2f}`, `risk_aversion={meta['risk_aversion']:.2f}`) "
        f"with early-window field water-cut redline `FWCT(<= {meta['early_days']:.0f} d) <= {meta['wcut_redline']:.2f}`, "
        f"injector box `[0, 150] m3/d`, field capacity `<= 636 m3/d`, and BHP safety ceiling `420 bar`."
    )
    lines.append(
        f"- **Winning Robust Adjoint (`{win_adj}`) vs Deterministic Nominal (`det_nominal`) on {meta['n_test']} Held-Out Realizations**: "
        f"Mean NPV `${adj_ho['mean_npv']/1e6:.3f}M` vs `${det_ho['mean_npv']/1e6:.3f}M`, "
        f"CVaR_{meta['alpha']:.2f} NPV `${adj_ho['cvar_npv']/1e6:.3f}M` vs `${det_ho['cvar_npv']/1e6:.3f}M`, "
        f"P10 NPV `${adj_ho['p10_npv']/1e6:.3f}M` vs `${det_ho['p10_npv']/1e6:.3f}M`, "
        f"early-WCT exceedance probability `{100*adj_ho['wct_exceed_prob']:.2f}%` vs `{100*det_ho['wct_exceed_prob']:.2f}%`."
    )
    lines.append(
        f"- **Gradient-Free EnOpt (`robust_enopt`) on Held-Out**: Mean NPV `${en_ho['mean_npv']/1e6:.3f}M`, "
        f"CVaR_{meta['alpha']:.2f} NPV `${en_ho['cvar_npv']/1e6:.3f}M`, "
        f"early-WCT exceedance `{100*en_ho['wct_exceed_prob']:.2f}%`."
    )
    lines.append(f"- **Core Solver Verification**: All 10 SHA-256-tracked core files match baseline: `{meta['core_hashes_all_match']}`.")
    lines.append("")

    lines.append("## 2. Multi-Realization Geological Ensemble & Split (R1)")
    lines.append("")
    lines.append(
        f"- **3D Rock Grounding**: Each realization scales the calibrated `EGG_15_EDGES` GPSNet surrogate using exact 3D Peaceman `WI` ratios "
        f"and 40 m directional interwell corridor longitudinal-binned harmonic permeability (`alpha_T`) and sweep heterogeneity (`alpha_pv`)."
    )
    lines.append(f"- **Total Realizations**: `{meta['n_total']}` | **Train**: `{meta['n_train']}` | **Held-Out**: `{meta['n_test']}`.")
    lines.append("- **Representative 3D Validation Models (ranked by `det_nominal` GPSNet NPV)**:")
    lines.append("")
    lines.append("| Quantile | Realization ID | Index | GPSNet Det Nominal NPV [M USD] | Perm INC |")
    lines.append("| :--- | :--- | :---: | :---: | :--- |")
    for ql in ("Nominal", "P10", "P50", "P90"):
        rr = rep_3d[ql]
        p_name = Path(rr["perm_inc_path"]).name if rr.get("perm_inc_path") else "mDARCY.INC (Nominal)"
        lines.append(
            "| {} | {} | {} | ${:.3f}M | `{}` |".format(
                ql, rr["realization_id"], rr["index"], float(rr["det_npv_disc_usd"]) / 1e6, p_name
            )
        )
    lines.append("")

    lines.append("## 3. Training Convergence & Feasibility")
    lines.append("")
    lines.append("| Optimizer | Training Risk Obj [M USD] | Feasible | Max WCT Viol | Evals | Wall Time [s] | Max Inj BHP [bar] | Max Period Inj [m3/d] |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for pol in ("robust_adjoint_mean_cvar", "robust_adjoint_cvar", "robust_enopt"):
        st = opt_stats[pol]
        lines.append(
            "| {} | ${:.3f}M | {} | {:+.4e} | {} | {:.1f} | {:.2f} | {:.2f} |".format(
                POLICY_LABELS[pol],
                st["obj_opt"] / 1e6,
                st["feasible"],
                st["max_viol"],
                st["n_evals"],
                st["wall_time_s"],
                st["max_inj_bhp_bar"],
                st["max_period_inj_m3d"],
            )
        )
    lines.append("")
    lines.append(f"![Training Convergence](plots/{plot_names[3]})")
    lines.append(f"![Policy Schedules](plots/{plot_names[4]})")
    lines.append("")

    lines.append("## 4. Out-of-Sample Held-Out Risk-Control Comparison")
    lines.append("")
    lines.append("| Policy | Mean NPV [M USD] | Std NPV [M USD] | P10 NPV [M USD] | P50 NPV [M USD] | P90 NPV [M USD] | CVaR NPV [M USD] | WCT Exceed Prob | Mean Max FWCT | CVaR Max FWCT | Worst FWCT | Max BHP [bar] |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for pol in POLICIES:
        sm = heldout_summary[pol]
        lines.append(
            "| {} | ${:.3f}M | ${:.3f}M | ${:.3f}M | ${:.3f}M | ${:.3f}M | ${:.3f}M | {:.2f}% | {:.4f} | {:.4f} | {:.4f} | {:.2f} |".format(
                POLICY_LABELS[pol],
                sm["mean_npv"] / 1e6,
                sm["std_npv"] / 1e6,
                sm["p10_npv"] / 1e6,
                sm["p50_npv"] / 1e6,
                sm["p90_npv"] / 1e6,
                sm["cvar_npv"] / 1e6,
                100.0 * sm["wct_exceed_prob"],
                sm["mean_max_fwct_early"],
                sm["cvar_max_fwct_early"],
                sm["worst_fwct_early"],
                sm["max_inj_bhp_bar"],
            )
        )
    lines.append("")
    lines.append(f"![Held-Out CDF and Boxplot](plots/{plot_names[0]})")
    lines.append(f"![Tail Risk CVaR vs Mean](plots/{plot_names[1]})")
    lines.append(f"![Early WCT Risk Envelopes](plots/{plot_names[2]})")
    lines.append("")

    lines.append("## 5. 3D Fine-Scale Egg Transfer Validation (Nominal, P10, P50, P90)")
    lines.append("")
    if val_3d_records:
        lines.append("| Quantile | Realization | Policy | 3D Disc NPV [M USD] | 3D Undisc NPV [M USD] | Cum Oil [m3] | Cum Water [m3] | Max FWCT (<=1800d) | FWCT @ 3600d | Max BHP [bar] | Runtime [s] |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in val_3d_records:
            lines.append(
                "| {} | {} | {} | ${:.3f}M | ${:.3f}M | {:,.0f} | {:,.0f} | {:.4f} | {:.4f} | {:.2f} | {:.1f} |".format(
                    r["quantile_label"],
                    r["realization_id"],
                    POLICY_LABELS.get(r["policy"], r["policy"]),
                    r["npv_disc_usd"] / 1e6,
                    r["npv_undisc_usd"] / 1e6,
                    r["cum_oil_m3"],
                    r["cum_water_prod_m3"],
                    r["max_fwct_early"],
                    r["fwct_end"],
                    r["max_inj_bhp_bar"],
                    r["t_3d_s"],
                )
            )
    else:
        lines.append("3D validation skipped (`--skip-3d`).")
    lines.append("")
    lines.append(f"![3D P10 P50 P90 Validation](plots/{plot_names[5]})")
    lines.append("")

    lines.append("## 6. Core Solver Verification")
    lines.append("")
    lines.append(f"All 10 SHA-256-tracked core solver files match baseline: **`{meta['core_hashes_all_match']}`**.")
    lines.append("")
    lines.append("| File | Expected SHA-256 | Actual SHA-256 | Match |")
    lines.append("| :--- | :--- | :--- | :---: |")
    for rel, info in core_hashes.items():
        lines.append(f"| `{rel}` | `{info['expected']}` | `{info['actual']}` | {info['match']} |")
    lines.append("")

    _atomic_write_text(report_path, "\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Multi-realization robust Egg waterflooding optimization benchmark"
    )
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK)
    parser.add_argument("--perm-dir", type=Path, default=DEFAULT_PERM_DIR)
    parser.add_argument("--cal-dir", type=Path, default=REPO_ROOT / "reports" / "egg_gpsnet_123")
    parser.add_argument("--phase1-dir", type=Path, default=REPO_ROOT / "reports" / "egg_npv_opt_123")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "egg_robust_opt_123")
    parser.add_argument("--n-train", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=80)
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--risk-aversion", type=float, default=0.5)
    parser.add_argument("--wcut-redline", type=float, default=0.85)
    parser.add_argument("--early-days", type=float, default=1800.0)
    parser.add_argument("--discount", type=float, default=0.10)
    parser.add_argument("--n-ctrl", type=int, default=12)
    parser.add_argument("--smooth-weight", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-3d", action="store_true")
    parser.add_argument("--force-ensemble", action="store_true")
    parser.add_argument("--force-opt", action="store_true")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    cal_csv = Path(args.cal_dir) / "calibrated_parameters.csv"
    econ: Dict[str, float] = {
        "oil_price": 126.0,
        "water_prod_cost": 19.0,
        "water_inj_cost": 6.0,
        "discount_factor": float(args.discount),
    }

    print("[R1] Building / loading 3D-corridor-grounded Egg GPSNet ensemble...", flush=True)
    ens_cache_path = out_dir / "ensemble_cache.npz"
    ensemble = build_egg_3d_gpsnet_ensemble(
        Path(args.deck),
        cal_csv,
        perm_dir=Path(args.perm_dir),
        n_train=int(args.n_train),
        n_test=int(args.n_test),
        seed=int(args.seed),
        nc_per_edge=10,
        corridor_radius_m=40.0,
        cache_path=ens_cache_path,
        force_rebuild=bool(args.force_ensemble),
    )
    print(
        f"[R1] Ensemble ready: source={ensemble.source}, N={len(ensemble.members)}, "
        f"train={ensemble.train_indices.size}, test={ensemble.test_indices.size}",
        flush=True,
    )

    spec = InjectorRateControlSpec(
        ensemble.base_setup.schedule,
        n_ctrl_periods=int(args.n_ctrl),
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        total_inj_eq=False,
        bhp_limit=420.0 * barsa,
    )
    u0 = project_controls_feasible(spec.u_from_schedule(ensemble.base_setup.schedule), spec)
    t_days = spec.t_cum / day
    early_steps = [int(i) for i, td in enumerate(t_days) if td <= float(args.early_days) + 1e-6]

    # Probe training spread for consistent objective & smooth CVaR scaling
    base_tr_eval = evaluate_ensemble(
        ensemble,
        spec,
        u0,
        indices=ensemble.train_indices,
        econ=econ,
        wct_limit=float(args.wcut_redline),
        early_steps=early_steps,
        workers=1,
    )
    obj_scale = max(abs(float(np.mean(base_tr_eval["npv_disc"]))), 1e6)
    tau_npv = max(2.5e5, 0.025 * float(np.ptp(base_tr_eval["npv_disc"])))

    u_det, u_det_raw_p1, det_src = _load_or_solve_det_nominal(
        Path(args.phase1_dir),
        ensemble,
        spec,
        u0,
        early_steps,
        econ=econ,
        wct_limit=float(args.wcut_redline),
        smooth_weight=float(args.smooth_weight),
        obj_scale=obj_scale,
    )
    print(f"[Baseline] Loaded det_nominal ({det_src})", flush=True)

    opt_cache_path = out_dir / "opt_cache.npz"
    opt_hist_path = out_dir / "opt_history_cache.json"
    if opt_cache_path.is_file() and opt_hist_path.is_file() and not args.force_opt:
        print("[Opt] Loading cached robust optimization solutions (--force-opt to recompute)...", flush=True)
        with np.load(str(opt_cache_path), allow_pickle=False) as oc:
            u_rob_mc = np.asarray(oc["u_robust_adjoint_mean_cvar"], dtype=np.float64)
            u_rob_cvar = np.asarray(oc["u_robust_adjoint_cvar"], dtype=np.float64)
            u_rob_enopt = np.asarray(oc["u_robust_enopt"], dtype=np.float64)
        hist_bundle = json.loads(opt_hist_path.read_text(encoding="utf-8"))
        opt_stats = hist_bundle["opt_stats"]
        opt_histories = hist_bundle["opt_histories"]
    else:
        use_gps_pool = (
            int(args.workers) > 1
            and ensemble.source == "egg_3d_perm"
            and ens_cache_path.is_file()
        )
        gps_pool: Optional[ProcessPoolExecutor] = None
        if use_gps_pool:
            n_gps_w = max(1, min(int(args.workers), len(ensemble.train_indices)))
            gps_pool = ProcessPoolExecutor(
                max_workers=n_gps_w,
                initializer=_init_gps_worker,
                initargs=(
                    str(args.deck),
                    str(args.perm_dir),
                    str(cal_csv),
                    str(ens_cache_path),
                    int(args.n_train),
                    int(args.n_test),
                    int(args.seed),
                    int(args.n_ctrl),
                    econ,
                    early_steps,
                ),
            )
            print(f"[Opt] Initialized {n_gps_w}-worker GPSNet ProcessPoolExecutor for ensemble evaluations.", flush=True)

        try:
            print("\n[Opt 1/3] Running Robust Adjoint Mean-CVaR (KS-SLSQP, wct_risk_mode='cvar')...", flush=True)
            res_mc = _run_robust_adjoint_continuation(
                "robust_adjoint_mean_cvar",
                ensemble,
                spec,
                u0,
                early_steps,
                econ=econ,
                alpha=float(args.alpha),
                risk_aversion=float(args.risk_aversion),
                tau_npv=tau_npv,
                wct_limit=float(args.wcut_redline),
                wct_risk_mode="cvar",
                wct_alpha=float(args.alpha),
                stage_params=((1e-2, 120.0, 120.0, 20), (4e-3, 240.0, 240.0, 15)),
                smooth_weight=float(args.smooth_weight),
                obj_scale=obj_scale,
                pool=gps_pool,
            )
            u_rob_mc = res_mc["u_opt"]
            print(
                f"[Opt 1/3] Done in {res_mc['wall_time_s']:.1f}s ({res_mc['n_evals']} evals) | "
                f"feas={res_mc['feasible']} | viol={res_mc['max_viol']:+.4e} | obj=${res_mc['obj_opt']/1e6:.3f}M",
                flush=True,
            )

            print("\n[Opt 2/3] Running Robust Adjoint Pure CVaR (KS-SLSQP, wct_risk_mode='cvar', wct_alpha=0.08, safety buffer 0.842)...", flush=True)
            res_cvar = _run_robust_adjoint_continuation(
                "robust_adjoint_cvar",
                ensemble,
                spec,
                u0,
                early_steps,
                econ=econ,
                alpha=float(args.alpha),
                risk_aversion=1.0,
                tau_npv=tau_npv,
                wct_limit=max(0.05, float(args.wcut_redline) - 0.008),
                wct_risk_mode="cvar",
                wct_alpha=min(float(args.alpha), 0.08),
                stage_params=((1e-2, 120.0, 120.0, 22), (4e-3, 240.0, 240.0, 16)),
                smooth_weight=float(args.smooth_weight),
                obj_scale=obj_scale,
                pool=gps_pool,
            )
            u_rob_cvar = res_cvar["u_opt"]
            print(
                f"[Opt 2/3] Done in {res_cvar['wall_time_s']:.1f}s ({res_cvar['n_evals']} evals) | "
                f"feas={res_cvar['feasible']} | viol={res_cvar['max_viol']:+.4e} | obj=${res_cvar['obj_opt']/1e6:.3f}M",
                flush=True,
            )

            print("\n[Opt 3/3] Running Gradient-Free Robust EnOpt (pairing='full', n_perturbations=64, max_it=30)...", flush=True)
            enopt_wct_lim = max(0.05, float(args.wcut_redline) - 0.005)
            if gps_pool is not None:
                def _enopt_pool_eval(u_vec: np.ndarray, sub_idx: Optional[Sequence[int]]) -> Dict[str, Any]:
                    use_i = list(ensemble.train_indices) if sub_idx is None else [int(x) for x in sub_idx]
                    r_p = _eval_gps_pool(
                        gps_pool,
                        ensemble,
                        spec,
                        u_vec,
                        use_i,
                        econ=econ,
                        wct_limit=enopt_wct_lim,
                        early_steps=early_steps,
                        compute_grad_npv=False,
                    )
                    return {
                        "values": r_p["npv_disc"],
                        "wct_viol": r_p["wct_viol"],
                        "weights": r_p["weights"],
                        "failed": r_p["any_failed"],
                    }
                res_enopt = solve_enopt(
                    u0,
                    spec,
                    eval_ensemble_fn=_enopt_pool_eval,
                    indices=ensemble.train_indices,
                    econ=econ,
                    alpha=float(args.alpha),
                    risk_aversion=float(args.risk_aversion),
                    tau_npv=tau_npv,
                    wct_limit=enopt_wct_lim,
                    early_steps=early_steps,
                    wct_risk_mode="cvar",
                    wct_alpha=float(args.alpha),
                    tau_wct=5e-3,
                    wct_penalty_weight=15.0,
                    penalty_ramp=True,
                    smooth_weight=float(args.smooth_weight),
                    obj_scale=obj_scale,
                    n_perturbations=64,
                    antithetic=True,
                    pairing="full",
                    sigma=0.05,
                    corr_len_periods=1.5,
                    max_it=30,
                    step_size0=0.20,
                    backtrack_max=8,
                    step_decay=0.5,
                    viol_tol=1e-3,
                    seed=int(args.seed),
                    workers=1,
                    verbose=True,
                )
            else:
                res_enopt = solve_enopt(
                    u0,
                    spec,
                    ensemble,
                    indices=ensemble.train_indices,
                    econ=econ,
                    alpha=float(args.alpha),
                    risk_aversion=float(args.risk_aversion),
                    tau_npv=tau_npv,
                    wct_limit=enopt_wct_lim,
                    early_steps=early_steps,
                    wct_risk_mode="cvar",
                    wct_alpha=float(args.alpha),
                    tau_wct=5e-3,
                    wct_penalty_weight=15.0,
                    penalty_ramp=True,
                    smooth_weight=float(args.smooth_weight),
                    obj_scale=obj_scale,
                    n_perturbations=64,
                    antithetic=True,
                    pairing="full",
                    sigma=0.05,
                    corr_len_periods=1.5,
                    max_it=30,
                    step_size0=0.20,
                    backtrack_max=8,
                    step_decay=0.5,
                    viol_tol=1e-3,
                    seed=int(args.seed),
                    workers=int(args.workers),
                    verbose=True,
                )
            u_rob_enopt = project_controls_feasible(res_enopt["u_opt"], spec)
            print(
                f"[Opt 3/3] Done in {res_enopt['wall_time_s']:.1f}s ({res_enopt['n_evals']} evals) | "
                f"feas={res_enopt['feasible']} | cvar_viol={res_enopt['cvar_wct_viol']:+.4e} | obj=${res_enopt['obj_opt']/1e6:.3f}M",
                flush=True,
            )
        finally:
            if gps_pool is not None:
                gps_pool.shutdown(wait=True)

        opt_stats = {}
        for pol, res_p, u_sol in (
            ("robust_adjoint_mean_cvar", res_mc, u_rob_mc),
            ("robust_adjoint_cvar", res_cvar, u_rob_cvar),
            ("robust_enopt", res_enopt, u_rob_enopt),
        ):
            mv = float(res_p["cvar_wct_viol"]) if pol == "robust_enopt" else float(res_p["max_viol"])
            q_2d = spec.rates_from_u(u_sol) * day
            opt_stats[pol] = {
                "obj_opt": float(res_p["obj_opt"]),
                "feasible": bool(res_p["feasible"]),
                "max_viol": mv,
                "n_evals": int(res_p["n_evals"]),
                "wall_time_s": float(res_p["wall_time_s"]),
                "max_inj_bhp_bar": 0.0,  # populated below from training split evaluation
                "max_period_inj_m3d": float(np.max(np.sum(q_2d, axis=1))),
            }
        opt_histories = {
            "robust_adjoint_mean_cvar": res_mc["history"],
            "robust_adjoint_cvar": res_cvar["history"],
            "robust_enopt": res_enopt["history"],
        }
        _atomic_save_npz(
            opt_cache_path,
            u_robust_adjoint_mean_cvar=u_rob_mc,
            u_robust_adjoint_cvar=u_rob_cvar,
            u_robust_enopt=u_rob_enopt,
        )
        _atomic_write_json(
            opt_hist_path,
            {"opt_stats": opt_stats, "opt_histories": opt_histories},
        )

    schedules_u: Dict[str, np.ndarray] = {
        "uniform_base": u0,
        "det_nominal": u_det,
        "robust_adjoint_mean_cvar": u_rob_mc,
        "robust_adjoint_cvar": u_rob_cvar,
        "robust_enopt": u_rob_enopt,
    }

    # Evaluate all 5 policies on train and held-out sets
    print("\n[Eval] Evaluating all 5 policies on train & held-out splits...", flush=True)
    train_evals: Dict[str, Dict[str, Any]] = {}
    heldout_evals: Dict[str, Dict[str, Any]] = {}
    for pol in POLICIES:
        train_evals[pol] = _evaluate_policy_split(
            ensemble,
            spec,
            schedules_u[pol],
            ensemble.train_indices,
            econ=econ,
            wct_limit=float(args.wcut_redline),
            early_days=float(args.early_days),
            alpha=float(args.alpha),
            collect_fwct_curves=False,
        )
        heldout_evals[pol] = _evaluate_policy_split(
            ensemble,
            spec,
            schedules_u[pol],
            ensemble.test_indices,
            econ=econ,
            wct_limit=float(args.wcut_redline),
            early_days=float(args.early_days),
            alpha=float(args.alpha),
            collect_fwct_curves=True,
        )
        sm = heldout_evals[pol]["summary"]
        print(
            f"  [Held-Out {pol}] Mean=${sm['mean_npv']/1e6:.3f}M | CVaR=${sm['cvar_npv']/1e6:.3f}M | "
            f"P10=${sm['p10_npv']/1e6:.3f}M | Exc={100*sm['wct_exceed_prob']:.2f}% | MaxBHP={sm['max_inj_bhp_bar']:.1f} bar",
            flush=True,
        )

    for pol in ("robust_adjoint_mean_cvar", "robust_adjoint_cvar", "robust_enopt"):
        opt_stats[pol]["max_inj_bhp_bar"] = float(train_evals[pol]["summary"]["max_inj_bhp_bar"])
        q_2d = spec.rates_from_u(schedules_u[pol]) * day
        opt_stats[pol]["max_period_inj_m3d"] = float(np.max(np.sum(q_2d, axis=1)))

    # Select winning robust adjoint policy strictly from training-split metrics (zero held-out leakage)
    adj_cands = ("robust_adjoint_mean_cvar", "robust_adjoint_cvar")
    feas_adj = [k for k in adj_cands if opt_stats[k]["feasible"]]
    pool_adj = feas_adj if feas_adj else list(adj_cands)
    win_adj_key = max(
        pool_adj,
        key=lambda k: (
            -float(train_evals[k]["summary"]["wct_exceed_prob"]),
            float(train_evals[k]["summary"]["cvar_npv"]),
            float(opt_stats[k]["obj_opt"]),
        ),
    )
    print(f"\n[Summary] Winning robust_adjoint policy (selected on training split): {win_adj_key}", flush=True)

    # Full N_total evaluation of uniform_base and det_nominal for ensemble_manifest.csv & P10/P50/P90 ranking
    all_idx = list(range(len(ensemble.members)))
    full_base_map: Dict[int, float] = {}
    for idx_list, ev_d in (
        (ensemble.train_indices, train_evals["uniform_base"]),
        (ensemble.test_indices, heldout_evals["uniform_base"]),
    ):
        for r in ev_d["rows"]:
            full_base_map[int(r["index"])] = float(r["npv_disc_usd"])
    full_det_map: Dict[int, float] = {}
    for ev_d in (train_evals["det_nominal"], heldout_evals["det_nominal"]):
        for r in ev_d["rows"]:
            full_det_map[int(r["index"])] = float(r["npv_disc_usd"])
    missing_idx = [i for i in all_idx if i not in full_det_map]
    if missing_idx:
        extra_base = _evaluate_policy_split(
            ensemble, spec, u0, missing_idx, econ=econ, wct_limit=float(args.wcut_redline), early_days=float(args.early_days), alpha=float(args.alpha)
        )
        extra_det = _evaluate_policy_split(
            ensemble, spec, u_det, missing_idx, econ=econ, wct_limit=float(args.wcut_redline), early_days=float(args.early_days), alpha=float(args.alpha)
        )
        for r in extra_base["rows"]:
            full_base_map[int(r["index"])] = float(r["npv_disc_usd"])
        for r in extra_det["rows"]:
            full_det_map[int(r["index"])] = float(r["npv_disc_usd"])

    train_set = set(int(i) for i in ensemble.train_indices)
    test_set = set(int(i) for i in ensemble.test_indices)
    manifest_rows: List[Dict[str, Any]] = []
    det_npv_all = np.zeros(len(ensemble.members), dtype=np.float64)
    ids_all: List[str] = []
    for m in ensemble.members:
        sp_lbl = "train" if m.index in train_set else ("test" if m.index in test_set else "unused")
        det_v = full_det_map[m.index]
        det_npv_all[m.index] = det_v
        ids_all.append(m.realization_id)
        manifest_rows.append(
            {
                "index": int(m.index),
                "realization_id": m.realization_id,
                "split": sp_lbl,
                "perm_inc_path": m.perm_inc_path or "",
                "wi_scale_mean": float(m.metadata.get("wi_scale_mean", 1.0)),
                "t_scale_mean": float(m.metadata.get("t_scale_mean", 1.0)),
                "pv_scale_mean": float(m.metadata.get("pv_scale_mean", 1.0)),
                "base_npv_disc_usd": float(full_base_map[m.index]),
                "det_npv_disc_usd": det_v,
            }
        )

    rep_q = select_representative_realizations(det_npv_all, ids_all, quantiles=(0.10, 0.50, 0.90))
    # Nominal GPSNet evaluation under det_nominal
    with gravity_context("reset", "on"):
        _, _, sched_3d_ref = init_eclipse_problem_ad(str(args.deck), step_limit=1)
    adp_nom = FastOilWaterAdapter(ensemble.base_setup.model)
    sched_nom_det = spec.schedule_from_u(u_det, template_schedule=ensemble.base_setup.schedule)
    _, sts_nom_det, _ = fast_simulate_schedule_ad(
        ensemble.base_setup.state0, ensemble.base_setup.model, sched_nom_det, adapter=adp_nom
    )
    nom_det_met = step_production_metrics(sts_nom_det, sched_nom_det, **econ, early_window_days=float(args.early_days))

    rep_3d: Dict[str, Dict[str, Any]] = {
        "Nominal": {
            "index": -1,
            "realization_id": "Nominal",
            "perm_inc_path": None,
            "det_npv_disc_usd": float(nom_det_met["npv_disc"]),
        }
    }
    for ql in ("P10", "P50", "P90"):
        r_idx = int(rep_q[ql]["index"])
        mem_q = ensemble.members[r_idx]
        rep_3d[ql] = {
            "index": r_idx,
            "realization_id": mem_q.realization_id,
            "perm_inc_path": mem_q.perm_inc_path,
            "det_npv_disc_usd": float(rep_q[ql]["value"]),
            "target_quantile": float(rep_q[ql]["target_quantile"]),
        }

    # 3D Fine-Scale Egg Transfer Validation (Nominal, P10, P50, P90 x 3 policies)
    val_3d_records: List[Dict[str, Any]] = []
    val_3d_dict: Dict[str, Dict[str, Any]] = {}
    if not args.skip_3d:
        print("\n[3D Validation] Running 4-model x 3-policy 18,553-cell 3D Egg validation...", flush=True)
        with gravity_context("reset", "on"):
            _, _, sched_3d_full = init_eclipse_problem_ad(str(args.deck), step_limit=123)
        well_names_3d = [str(w.name) for w in (sched_3d_full.control[0].W or [])]
        well_signs_3d = np.array([int(w.sign) for w in (sched_3d_full.control[0].W or [])], dtype=np.intp)
        inj_idx_3d = np.array([k for k, s in enumerate(well_signs_3d) if s > 0], dtype=np.intp)

        # Reuse Phase 1 cache_3d_wct_opt.npz for (Nominal, det_nominal) if u_det matches Phase 1
        p1_cache_wct = Path(args.phase1_dir) / "cache_3d_wct_opt.npz"
        nom_det_cache = out_dir / "cache_3d_Nominal_det_nominal.npz"
        if (
            p1_cache_wct.is_file()
            and not nom_det_cache.is_file()
            and u_det_raw_p1 is not None
            and np.allclose(u_det, u_det_raw_p1, atol=1e-8)
        ):
            shutil.copy2(str(p1_cache_wct), str(nom_det_cache))
            print(f"[3D Validation] Reused Phase 1 3D cache -> {nom_det_cache.name}", flush=True)

        val_policies = ("det_nominal", win_adj_key, "robust_enopt")
        jobs: List[Tuple[str, str, Optional[str], Optional[np.ndarray], Optional[float], str]] = []
        job_meta: Dict[str, Tuple[str, str, str]] = {}
        for ql in ("Nominal", "P10", "P50", "P90"):
            rr = rep_3d[ql]
            r_id = str(rr["realization_id"])
            p_inc = rr["perm_inc_path"]
            for pol in val_policies:
                cname = f"{r_id}__{pol}"
                cfile = out_dir / f"cache_3d_{r_id}_{pol}.npz"
                jobs.append((cname, str(args.deck), p_inc, schedules_u[pol], None, str(cfile)))
                job_meta[cname] = (ql, r_id, pol)

        results_3d: Dict[str, Dict[str, Any]] = {}
        uncached_jobs = [j for j in jobs if not Path(j[5]).is_file()]
        cached_jobs = [j for j in jobs if Path(j[5]).is_file()]
        for j in cached_jobs:
            r3d = _worker_run_3d_case(j)
            results_3d[r3d["case"]] = r3d
        if uncached_jobs:
            max_w = max(1, min(int(args.workers), len(uncached_jobs)))
            if max_w > 1:
                with ProcessPoolExecutor(max_workers=max_w) as pool:
                    futs = {pool.submit(_worker_run_3d_case, j): j[0] for j in uncached_jobs}
                    for fut in as_completed(futs):
                        r3d = fut.result()
                        results_3d[r3d["case"]] = r3d
            else:
                for j in uncached_jobs:
                    r3d = _worker_run_3d_case(j)
                    results_3d[r3d["case"]] = r3d

        for ql in ("Nominal", "P10", "P50", "P90"):
            r_id = str(rep_3d[ql]["realization_id"])
            for pol in val_policies:
                cname = f"{r_id}__{pol}"
                r3d = results_3d[cname]
                if r3d["failure"]:
                    raise RuntimeError(f"3D Egg validation failed on {cname}")
                sts_3d = _reconstruct_states(
                    r3d["qWs"], r3d["qOs"], r3d["bhp"], r3d["well_status"], r3d["well_type"],
                    well_names_3d, well_signs_3d,
                )
                m3d = step_production_metrics(sts_3d, sched_3d_full, **econ, early_window_days=float(args.early_days))
                max_bhp_3d = float(np.max(m3d["bhp"][:, inj_idx_3d] / barsa))
                rec = {
                    "quantile_label": ql,
                    "realization_id": r_id,
                    "policy": pol,
                    "npv_disc_usd": float(m3d["npv_disc"]),
                    "npv_undisc_usd": float(m3d["npv_undisc"]),
                    "cum_oil_m3": float(m3d["cum_oil_m3"]),
                    "cum_water_prod_m3": float(m3d["cum_water_prod_m3"]),
                    "max_fwct_early": float(m3d["max_fwct_early"]),
                    "fwct_end": float(m3d["fwct_end"]),
                    "max_inj_bhp_bar": max_bhp_3d,
                    "t_3d_s": float(r3d["t_fwd_s"]),
                }
                val_3d_records.append(rec)
                val_3d_dict[cname] = rec

    # Write CSV deliverables
    with open(str(out_dir / "ensemble_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        cols = [
            "index", "realization_id", "split", "perm_inc_path",
            "wi_scale_mean", "t_scale_mean", "pv_scale_mean",
            "base_npv_disc_usd", "det_npv_disc_usd",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in manifest_rows:
            writer.writerow(r)

    with open(str(out_dir / "heldout_evaluation.csv"), "w", newline="", encoding="utf-8") as f:
        cols = [
            "policy", "index", "realization_id", "npv_disc_usd", "npv_undisc_usd",
            "cum_oil_m3", "cum_water_prod_m3", "cum_water_inj_m3",
            "max_fwct_early", "fwct_end", "max_inj_bhp_bar", "wct_exceeded",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for pol in POLICIES:
            for r in heldout_evals[pol]["rows"]:
                row_out = {k: r[k] for k in cols if k != "policy"}
                row_out["policy"] = pol
                writer.writerow(row_out)

    with open(str(out_dir / "policy_summary.csv"), "w", newline="", encoding="utf-8") as f:
        cols = [
            "policy", "split", "mean_npv_usd", "std_npv_usd",
            "p10_npv_usd", "p50_npv_usd", "p90_npv_usd", "cvar_npv_usd",
            "wct_exceed_prob", "mean_max_fwct_early", "cvar_max_fwct_early",
            "worst_fwct_early", "max_inj_bhp_bar",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for split_lbl, ev_map in (("train", train_evals), ("heldout", heldout_evals)):
            for pol in POLICIES:
                sm = ev_map[pol]["summary"]
                writer.writerow(
                    {
                        "policy": pol,
                        "split": split_lbl,
                        "mean_npv_usd": sm["mean_npv"],
                        "std_npv_usd": sm["std_npv"],
                        "p10_npv_usd": sm["p10_npv"],
                        "p50_npv_usd": sm["p50_npv"],
                        "p90_npv_usd": sm["p90_npv"],
                        "cvar_npv_usd": sm["cvar_npv"],
                        "wct_exceed_prob": sm["wct_exceed_prob"],
                        "mean_max_fwct_early": sm["mean_max_fwct_early"],
                        "cvar_max_fwct_early": sm["cvar_max_fwct_early"],
                        "worst_fwct_early": sm["worst_fwct_early"],
                        "max_inj_bhp_bar": sm["max_inj_bhp_bar"],
                    }
                )

    with open(str(out_dir / "validation_3d.csv"), "w", newline="", encoding="utf-8") as f:
        cols = [
            "quantile_label", "realization_id", "policy",
            "npv_disc_usd", "npv_undisc_usd", "cum_oil_m3", "cum_water_prod_m3",
            "max_fwct_early", "fwct_end", "max_inj_bhp_bar", "t_3d_s",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in val_3d_records:
            writer.writerow(r)

    # Save schedules.npz
    sched_save: Dict[str, np.ndarray] = {}
    for pol in POLICIES:
        u_arr = np.asarray(schedules_u[pol], dtype=np.float64)
        sched_save["u_" + pol] = u_arr
        sched_save["q_" + pol + "_m3d"] = spec.rates_from_u(u_arr) * day
    _atomic_save_npz(out_dir / "schedules.npz", **sched_save)

    # Core solver verification & plots
    core_hashes = _compute_core_hashes(REPO_ROOT)
    all_hashes_match = all(v["match"] for v in core_hashes.values())

    print("\n[Report] Generating 6 plots & REPORT.md...", flush=True)
    plot_names = _generate_plots(
        plots_dir,
        heldout_evals,
        opt_histories,
        schedules_u,
        spec,
        val_3d_records,
        win_adj_key,
        float(args.alpha),
        float(args.wcut_redline),
        float(args.early_days),
    )

    meta = {
        "deck": str(args.deck),
        "perm_dir": str(args.perm_dir),
        "ensemble_source": str(ensemble.source),
        "n_total": int(len(ensemble.members)),
        "n_train": int(ensemble.train_indices.size),
        "n_test": int(ensemble.test_indices.size),
        "alpha": float(args.alpha),
        "risk_aversion": float(args.risk_aversion),
        "wcut_redline": float(args.wcut_redline),
        "early_days": float(args.early_days),
        "discount_factor": float(args.discount),
        "n_ctrl": int(args.n_ctrl),
        "smooth_weight": float(args.smooth_weight),
        "seed": int(args.seed),
        "winning_robust_adjoint": win_adj_key,
        "core_hashes_all_match": all_hashes_match,
    }

    train_summary = {pol: train_evals[pol]["summary"] for pol in POLICIES}
    heldout_summary = {pol: heldout_evals[pol]["summary"] for pol in POLICIES}

    metrics_out = {
        "meta": meta,
        "economics": econ,
        "optimization": opt_stats,
        "train_summary": train_summary,
        "heldout_summary": heldout_summary,
        "representative_3d_realizations": rep_3d,
        "validation_3d": val_3d_dict,
        "core_solver_verification": {"all_match": all_hashes_match, "files": core_hashes},
        "plots": plot_names,
    }
    _atomic_write_json(out_dir / "metrics.json", metrics_out)
    _write_report(
        out_dir / "REPORT.md",
        meta,
        opt_stats,
        train_summary,
        heldout_summary,
        rep_3d,
        val_3d_records,
        core_hashes,
        plot_names,
    )
    print(f"[Done] All robust optimization deliverables written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
