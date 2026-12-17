"""Full 10-year Egg waterflooding NPV & water-cut control optimization benchmark.

Implements Plan B for GPSNet Phase 1 ①:
- Loads the calibrated 150-cell ``EGG_15_EDGES`` GPSNet surrogate from
  ``reports/egg_gpsnet_123/calibrated_parameters.csv``.
- Accelerates forward & Multi-RHS adjoint sweeps via ``FastOilWaterAdapter``
  (>70x speedup vs sparse ADI with <1e-12 parity; zero edits to core solver files).
- Evaluates & compares 7 structured GPSNet strategies (Uniform Baseline, Reactive
  High-WCT Producer Shut-In Baseline, Unconstrained <=636 & ==636, ALM+unitBoxBFGS
  5-year WCT-constrained, KS+Multi-RHS SLSQP 5-year WCT-constrained, Combined
  Proactive Injection + Reactive High-WCT Producer Shut-In).
- Computes 15-edge interwell channeling & profile-control sensitivities
  d(NPV, FOPT, FWPT)/d(ln T_e) and edge phase flux splits.
- Validates top optimized schedules on the 18,553-cell 3D fine-scale Egg model
  and writes plots, CSVs, JSON metrics, and ``REPORT.md`` under ``--output-dir``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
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

from pymrst.ad import NonLinearSolver, add_parameter, simulate_schedule_ad
from pymrst.ad.adjoint import _copy_well
from pymrst.core.state import State, WellSol
from pymrst.io import init_eclipse_problem_ad
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    FastOilWaterAdapter,
    InjectorRateControlSpec,
    diagnose_interwell_channels,
    fast_adjoint_multi_rhs,
    fast_simulate_schedule_ad,
    ks_aggregate,
    ks_weights,
    make_reactive_wcut_control_logic,
    npv_ow,
    simulate_schedule_with_control_logic,
    solve_alm_projected_lbfgs,
    solve_ks_slsqp,
    step_production_metrics,
    temporal_smoothness_penalty,
    unit_box_bfgs,
    watercut_constraint_step,
)
from pymrst.units import barsa, day, gravity_context

DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)

EGG_15_EDGES = np.array(
    [
        [0, 8], [1, 8], [1, 9], [2, 8], [2, 10],
        [3, 8], [3, 9], [3, 10], [3, 11],
        [4, 9], [4, 11], [5, 10], [6, 10], [6, 11], [7, 11],
    ],
    dtype=np.intp,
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


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(str(tmp), str(path))


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2))


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "wb") as f:
        np.savez(f, **arrays)
    os.replace(str(tmp), str(path))


def _compute_core_hashes(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    for rel_path, expected in BASELINE_CORE_SHA256.items():
        fpath = repo_root / rel_path
        if not fpath.exists():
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


def _build_calibrated_egg_gpsnet(
    deck_path: Path, cal_params_csv: Path, nc_per_edge: int = 10
) -> Tuple[Any, Any, Any, Any]:
    """Initialize 3D Egg setup + calibrated EGG_15_EDGES GPSNet surrogate."""
    with gravity_context("reset", "on"):
        state0_3d, model_3d, sched_3d = init_eclipse_problem_ad(str(deck_path), step_limit=123)
        W_egg = sched_3d.control[0].W or []
        Wnw = [_copy_well(w) for w in W_egg]
        for wc, w in zip(Wnw, W_egg):
            wc.cells = w.cells[-1:].copy()
        ntwrk = Network(Wnw, model_3d.G, edges=EGG_15_EDGES)
        gpsnet = GPSNet(
            model_3d,
            ntwrk,
            W_egg,
            nc=int(nc_per_edge),
            p0=400.0 * barsa,
            s0=[0.1, 0.9],
            grav_vec=np.zeros(3, dtype=np.float64),
        )

    setup = gpsnet_simulation_setup(gpsnet, sched_3d)
    ce, cix = gpsnet.get_mapping("cells")
    fe, fix = gpsnet.get_mapping("faces")
    params = add_parameter(
        None, setup, name="porevolume", scaling="linear",
        lumping=ce, subset=cix, relative_limits=(0.01, 5.0),
    )
    params = add_parameter(
        params, setup, name="conntrans", scaling="log", relative_limits=(0.001, 20.0)
    )
    params = add_parameter(
        params, setup, name="transmissibility", scaling="log",
        lumping=fe, subset=fix, relative_limits=(0.001, 100.0),
    )

    with open(str(cal_params_csv), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for p in params:
        vals = np.array(
            [float(r["cal_value"]) for r in rows if r["param_group"] == p.name],
            dtype=np.float64,
        )
        if vals.size != p.n_param:
            raise ValueError(
                f"Expected {p.n_param} calibrated values for {p.name}, got {vals.size}."
            )
        p.set_parameter(setup, vals)

    return (state0_3d, model_3d, sched_3d), gpsnet, setup, params


def _extract_metrics_compact(m: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "npv_disc_usd": float(m["npv_disc"]),
        "npv_undisc_usd": float(m["npv_undisc"]),
        "cum_oil_m3": float(m["cum_oil_m3"]),
        "cum_water_prod_m3": float(m["cum_water_prod_m3"]),
        "cum_water_inj_m3": float(m["cum_water_inj_m3"]),
        "wor": float(m["cum_water_prod_m3"] / max(m["cum_oil_m3"], 1e-12)),
        "max_fwct_early": float(m["max_fwct_early"]),
        "fwct_at_early": float(m["fwct_at_early"]),
        "fwct_end": float(m["fwct_end"]),
        "shut_in_events": list(m["shut_in_events"]),
    }


def _run_unconstrained_npv(
    setup: Any,
    adp: FastOilWaterAdapter,
    spec: InjectorRateControlSpec,
    u0: np.ndarray,
    *,
    econ: Dict[str, float],
    obj_scale: float,
    smooth_weight: float,
    max_it: int = 35,
    template_schedule: Optional[Any] = None,
) -> Dict[str, Any]:
    """Solve NPV maximization without WCT constraints via ``unit_box_bfgs``."""
    t0 = time.time()
    nc = adp.nc
    lin_eq, lin_ineq = spec.linear_constraints()
    history: List[Dict[str, Any]] = []
    best = {"obj": -float("inf"), "u": u0.copy(), "failed": True}

    def _fg(u_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        u_c = np.clip(u_vec, 0.0, 1.0)
        sched = spec.schedule_from_u(u_c, template_schedule=template_schedule)
        _, sts, rep = fast_simulate_schedule_ad(
            setup.state0, setup.model, sched, adapter=adp
        )
        if rep["Failure"]:
            history.append({"eval": len(history) + 1, "obj": -1e12, "max_viol": 0.0, "failed": True})
            return -1e6, np.zeros(spec.dim, dtype=np.float64)

        npv_val = npv_ow(sts, sched, **econ)
        sm_val, sm_grad = temporal_smoothness_penalty(
            u_c.reshape(spec.n_ctrl, spec.n_inj), weight=smooth_weight
        )

        def _rhs(step: int, state: State, dt: float, wells: Any) -> np.ndarray:
            return (
                npv_ow(
                    sts,
                    sched,
                    compute_partials=True,
                    t_step=step,
                    nc=nc,
                    **econ,
                )
                / obj_scale
            )

        adj = fast_adjoint_multi_rhs(
            setup.state0, sts, setup.model, sched, _rhs, adapter=adp
        )
        grad_u = spec.grad_u_from_per_step_rate(adj["per_step_rate"][:, :, 0]) - sm_grad.ravel()
        history.append({"eval": len(history) + 1, "obj": float(npv_val), "max_viol": 0.0, "failed": False})
        if npv_val > best["obj"]:
            best["obj"] = float(npv_val)
            best["u"] = u_c.copy()
            best["failed"] = False
        return float(npv_val / obj_scale - sm_val), grad_u

    _, u_bfgs, bfgs_hist = unit_box_bfgs(
        u0,
        _fg,
        maximize=True,
        lin_eq=lin_eq,
        lin_ineq=lin_ineq,
        max_it=max_it,
        grad_tol=1e-4,
        obj_change_tol=1e-6,
        max_initial_update=0.10,
        verbose=False,
    )
    u_opt = best["u"] if not best["failed"] else u_bfgs
    return {
        "u_opt": u_opt,
        "obj_opt": float(best["obj"]),
        "n_evals": len(history),
        "n_iters": max(0, len(bfgs_hist["val"]) - 1),
        "wall_time_s": float(time.time() - t0),
        "history": history,
    }


def _run_alm_wct(
    setup: Any,
    adp: FastOilWaterAdapter,
    spec: InjectorRateControlSpec,
    u0: np.ndarray,
    early_steps: Sequence[int],
    *,
    wct_limit: float,
    econ: Dict[str, float],
    obj_scale: float,
    smooth_weight: float,
    template_schedule: Optional[Any] = None,
    max_outer: int = 7,
    inner_max_it: int = 16,
) -> Dict[str, Any]:
    """Solve 5-year WCT-constrained NPV optimization via PHR ALM + ``unit_box_bfgs``."""
    nc = adp.nc
    lin_eq, lin_ineq = spec.linear_constraints()
    early_arr = list(early_steps)

    def _eval_alm(u_vec: np.ndarray, mu: np.ndarray, rho: float) -> Dict[str, Any]:
        u_c = np.clip(u_vec, 0.0, 1.0)
        sched = spec.schedule_from_u(u_c, template_schedule=template_schedule)
        _, sts, rep = fast_simulate_schedule_ad(
            setup.state0, setup.model, sched, adapter=adp
        )
        if rep["Failure"]:
            return {
                "L_val": 1e6,
                "L_grad": np.zeros(spec.dim, dtype=np.float64),
                "obj": -1e12,
                "c_vec": np.ones(len(early_arr), dtype=np.float64),
                "max_viol": 1.0,
                "failed": True,
            }

        npv_val = npv_ow(sts, sched, **econ)
        sm_val, sm_grad = temporal_smoothness_penalty(
            u_c.reshape(spec.n_ctrl, spec.n_inj), weight=smooth_weight
        )

        c_vec = np.zeros(len(early_arr), dtype=np.float64)
        c_grads: Dict[int, np.ndarray] = {}
        for idx, s in enumerate(early_arr):
            cv, gx = watercut_constraint_step(sts[s], wcut_max=wct_limit, mode="field", nc=nc)
            c_vec[idx] = cv
            c_grads[s] = gx

        eff = np.maximum(0.0, mu + rho * c_vec)
        eff_map = {s: float(eff[idx]) for idx, s in enumerate(early_arr)}

        def _rhs(step: int, state: State, dt: float, wells: Any) -> np.ndarray:
            g = -npv_ow(sts, sched, compute_partials=True, t_step=step, nc=nc, **econ) / obj_scale
            if step in eff_map and eff_map[step] > 0.0:
                g = g + eff_map[step] * c_grads[step]
            return g

        adj = fast_adjoint_multi_rhs(
            setup.state0, sts, setup.model, sched, _rhs, adapter=adp
        )
        L_grad = spec.grad_u_from_per_step_rate(adj["per_step_rate"][:, :, 0]) + sm_grad.ravel()
        pen_term = (0.5 / rho) * float(np.sum(eff * eff - mu * mu))
        return {
            "L_val": float(-npv_val / obj_scale + sm_val + pen_term),
            "L_grad": L_grad,
            "obj": float(npv_val),
            "c_vec": c_vec,
            "max_viol": float(np.max(c_vec)),
            "failed": False,
        }

    return solve_alm_projected_lbfgs(
        u0,
        _eval_alm,
        lin_eq=lin_eq,
        lin_ineq=lin_ineq,
        rho0=25.0,
        rho_scale=3.0,
        rho_max=1e5,
        max_outer=max_outer,
        inner_max_it=inner_max_it,
        viol_tol=1e-3,
        grad_tol=1e-4,
        verbose=True,
    )


def _run_ks_slsqp_wct(
    setup: Any,
    adp: FastOilWaterAdapter,
    spec: InjectorRateControlSpec,
    early_steps: Sequence[int],
    u0: np.ndarray,
    *,
    wct_limit: float,
    econ: Dict[str, float],
    obj_scale: float,
    smooth_weight: float,
    betas: Sequence[float] = (120.0, 320.0),
    stage_max_its: Sequence[int] = (28, 22),
    template_schedule: Optional[Any] = None,
) -> Dict[str, Any]:
    """Solve 5-year WCT-constrained NPV opt via 2-stage continuation KS + Multi-RHS ``SLSQP``."""
    nc = adp.nc
    lin_eq, lin_ineq = spec.linear_constraints()
    early_set = set(int(s) for s in early_steps)
    early_periods = sorted(set(int(spec.step_to_ctrl[s]) for s in early_steps))
    period_to_steps = {
        p: [int(s) for s in spec.period_step_indices(p) if int(s) in early_set]
        for p in early_periods
    }
    n_ks = len(early_periods)

    t0_all = time.time()
    all_hist: List[Dict[str, Any]] = []
    u_curr = u0.copy()
    best_overall: Optional[Dict[str, Any]] = None
    total_evals = 0
    total_iters = 0

    for st_idx, (beta, mit) in enumerate(zip(betas, stage_max_its)):

        def _eval_ks(u_vec: np.ndarray, b_val: float = float(beta)) -> Dict[str, Any]:
            u_c = np.clip(u_vec, 0.0, 1.0)
            sched = spec.schedule_from_u(u_c, template_schedule=template_schedule)
            _, sts, rep = fast_simulate_schedule_ad(
                setup.state0, setup.model, sched, adapter=adp
            )
            if rep["Failure"]:
                return {
                    "obj": -1e12,
                    "grad_obj": np.zeros(spec.dim, dtype=np.float64),
                    "g_ks": np.ones(n_ks, dtype=np.float64),
                    "J_ks": np.zeros((n_ks, spec.dim), dtype=np.float64),
                    "c_true": np.ones(len(early_steps), dtype=np.float64),
                    "max_true_viol": 1.0,
                    "failed": True,
                }

            npv_val = npv_ow(sts, sched, **econ)
            sm_val, sm_grad = temporal_smoothness_penalty(
                u_c.reshape(spec.n_ctrl, spec.n_inj), weight=smooth_weight
            )
            # Keep objective comparison consistent while gently regularizing SLSQP direction
            obj_eff = float(npv_val - sm_val * obj_scale)

            step_c: Dict[int, float] = {}
            step_gx: Dict[int, np.ndarray] = {}
            for s in early_steps:
                cv, gx = watercut_constraint_step(sts[s], wcut_max=wct_limit, mode="field", nc=nc)
                step_c[int(s)] = cv
                step_gx[int(s)] = gx

            g_ks = np.zeros(n_ks, dtype=np.float64)
            step_weight_col: Dict[int, Tuple[int, float]] = {}
            for k_col, p in enumerate(early_periods):
                s_list = period_to_steps[p]
                c_sub = np.array([step_c[s] for s in s_list], dtype=np.float64)
                g_ks[k_col] = ks_aggregate(c_sub, beta=b_val)
                w_sub = ks_weights(c_sub, beta=b_val)
                for s, w in zip(s_list, w_sub):
                    step_weight_col[s] = (k_col, float(w))

            m_rhs = 1 + n_ks

            def _rhs(step: int, state: State, dt: float, wells: Any) -> np.ndarray:
                nw = len(state.well_sol)
                R = np.zeros((2 * nc + 3 * nw, m_rhs), dtype=np.float64)
                R[:, 0] = npv_ow(sts, sched, compute_partials=True, t_step=step, nc=nc, **econ)
                if step in step_weight_col:
                    col_id, w_val = step_weight_col[step]
                    R[:, 1 + col_id] = w_val * step_gx[step]
                return R

            adj = fast_adjoint_multi_rhs(
                setup.state0, sts, setup.model, sched, _rhs, adapter=adp
            )
            grad_all = spec.grad_u_from_per_step_rate(adj["per_step_rate"])
            grad_obj = grad_all[:, 0] - (sm_grad.ravel() * obj_scale)
            J_ks = grad_all[:, 1:].T

            c_true = np.array([step_c[int(s)] for s in early_steps], dtype=np.float64)
            return {
                "obj": float(npv_val),
                "obj_reg": obj_eff,
                "grad_obj": grad_obj,
                "g_ks": g_ks,
                "J_ks": J_ks,
                "c_true": c_true,
                "max_true_viol": float(np.max(c_true)),
                "failed": False,
            }

        res_stage = solve_ks_slsqp(
            u_curr,
            _eval_ks,
            lin_eq=lin_eq,
            lin_ineq=lin_ineq,
            max_it=int(mit),
            ftol=1e-5,
            obj_scale=obj_scale,
            viol_tol=1e-3,
            verbose=True,
        )
        for h in res_stage["history"]:
            total_evals += 1
            h_copy = dict(h)
            h_copy["eval"] = total_evals
            h_copy["stage"] = st_idx + 1
            h_copy["beta"] = float(beta)
            all_hist.append(h_copy)

        total_iters += int(res_stage["n_iters"])
        u_curr = res_stage["u_opt"].copy()
        if best_overall is None or (
            res_stage["feasible"]
            and (not best_overall["feasible"] or res_stage["obj_opt"] > best_overall["obj_opt"])
        ):
            best_overall = res_stage

    assert best_overall is not None
    return {
        "u_opt": best_overall["u_opt"],
        "obj_opt": float(best_overall["obj_opt"]),
        "max_viol": float(best_overall["max_viol"]),
        "feasible": bool(best_overall["feasible"]),
        "n_evals": total_evals,
        "n_iters": total_iters,
        "wall_time_s": float(time.time() - t0_all),
        "history": all_hist,
    }


def _worker_run_3d_case(args_tuple: Tuple[str, str, Optional[np.ndarray], Optional[float], str]) -> Dict[str, Any]:
    """Top-level worker running one 123-step 3D fine-scale Egg validation simulation."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    case_name, deck_str, u_opt, reactive_wct, cache_path_str = args_tuple
    cache_path = Path(cache_path_str)

    if cache_path.exists():
        d = np.load(str(cache_path))
        print(f"[3D Val - {case_name}] Loaded cached 3D results from {cache_path.name}", flush=True)
        return {
            "case": case_name,
            "t_fwd_s": float(np.asarray(d["t_fwd_s"]).ravel()[0]),
            "total_iters": int(np.asarray(d["total_iters"]).ravel()[0]),
            "total_cuts": int(np.asarray(d["total_cuts"]).ravel()[0]),
            "failure": bool(int(np.asarray(d["failure"]).ravel()[0])),
            "qWs": d["qWs"],
            "qOs": d["qOs"],
            "bhp": d["bhp"],
            "well_status": d["well_status"],
            "well_type": d["well_type"],
            "cached": True,
        }

    print(f"[3D Val - {case_name}] Starting 18,553-cell 3D Egg forward run (reactive_wct={reactive_wct})...", flush=True)
    with gravity_context("reset", "on"):
        state0_3d, model_3d, sched_3d = init_eclipse_problem_ad(deck_str, step_limit=123)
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
        if reactive_wct is not None:
            logic = make_reactive_wcut_control_logic(wcut_lim=float(reactive_wct))
            ws_list, states_3d, rep = simulate_schedule_with_control_logic(
                state0_3d, model_3d, sched_run, non_linear_solver=solver, control_logic=logic
            )
        else:
            ws_list, states_3d, rep = simulate_schedule_ad(
                state0_3d, model_3d, sched_run, non_linear_solver=solver
            )
        t_fwd = float(time.time() - t0)

    n_steps = len(states_3d)
    nw = len(ws_list[0]) if n_steps > 0 else 0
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
    gps_cases: Dict[str, Dict[str, Any]],
    solver_cmp: Dict[str, Any],
    diag_base: Dict[str, Any],
    diag_opt: Dict[str, Any],
    val_3d: Dict[str, Dict[str, Any]],
    spec: InjectorRateControlSpec,
    wct_redline: float,
    early_days: float,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    case_styles = [
        ("case1_uniform", "Case 1: Uniform Base", "#495057", "--", 1.8),
        ("case2_reactive", "Case 2: Reactive Shut-In (RC)", "#F59F00", "-.", 1.9),
        ("case3a_uncon_le", "Case 3a: Unconstrained (<=636)", "#7048E8", ":", 1.8),
        ("case4_alm", "Case 4: ALM WCT-Opt", "#D9480F", "-", 2.1),
        ("case5_ks_slsqp", "Case 5: KS-SLSQP WCT-Opt", "#1C7ED6", "-", 2.1),
        ("case6_combined", "Case 6: Combined Opt + RC", "#2B8A3E", "-", 2.4),
    ]

    # 1. NPV & Cumulative Cashflow Comparison
    fig, (ax_bar, ax_cf) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    bar_keys = [
        ("case1_uniform", "Case 1\nUniform"),
        ("case2_reactive", "Case 2\nReactive"),
        ("case3b_uncon_eq", "Case 3b\nUncon(=636)"),
        ("case3a_uncon_le", "Case 3a\nUncon(<=636)"),
        ("case4_alm", "Case 4\nALM WCT"),
        ("case5_ks_slsqp", "Case 5\nKS-SLSQP"),
        ("case6_combined", "Case 6\nCombined"),
    ]
    npv_m = [gps_cases[k]["metrics"]["npv_disc"] / 1e6 for k, _ in bar_keys]
    cols = ["#868E96", "#F59F00", "#845EF7", "#5F3DC4", "#D9480F", "#1C7ED6", "#2B8A3E"]
    xs = np.arange(len(bar_keys))
    bars = ax_bar.bar(xs, npv_m, color=cols, alpha=0.88, edgecolor="#222222", linewidth=0.7)
    base_npv_m = gps_cases["case1_uniform"]["metrics"]["npv_disc"] / 1e6
    ax_bar.axhline(base_npv_m, color="#333333", linestyle="--", linewidth=1.2, label="Uniform Base")
    for b_rect, v_m in zip(bars, npv_m):
        pct = 100.0 * (v_m - base_npv_m) / base_npv_m
        ax_bar.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            v_m + 0.15,
            f"${v_m:.2f}M\n({pct:+.1f}%)",
            ha="center", va="bottom", fontsize=7.8,
        )
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels([lbl for _, lbl in bar_keys], fontsize=8.2)
    ax_bar.set_ylabel("Discounted NPV (10% yr) [M USD]")
    ax_bar.set_title("10-Year Discounted NPV Comparison (GPSNet)", fontsize=10.5)
    ax_bar.set_ylim(min(npv_m) * 0.85, max(npv_m) * 1.12)
    ax_bar.grid(True, axis="y", alpha=0.3)

    for key, label, col, ls, lw in case_styles:
        m = gps_cases[key]["metrics"]
        ax_cf.plot(m["t_days"], m["cum_cf_disc"] / 1e6, linestyle=ls, color=col, linewidth=lw, label=label)
    ax_cf.axvline(early_days, color="#E03131", linestyle=":", linewidth=1.2, label="5-yr Window (1800 d)")
    ax_cf.set_xlabel("Time [days]")
    ax_cf.set_ylabel("Cumulative Discounted Cash Flow [M USD]")
    ax_cf.set_title("Cumulative Discounted Cash Flow Trajectories", fontsize=10.5)
    ax_cf.grid(True, alpha=0.3)
    ax_cf.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Egg 10-Year Waterflooding Optimization: NPV & Cash Flow Performance", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = plots_dir / "01_npv_cashflow_comparison.png"
    fig.savefig(str(p1), dpi=180)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Field Rates & WCT Redline (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), sharex=True)
    panels = [
        (axes[0, 0], "FOPR", "Field Oil Rate (FOPR) [m3/d]"),
        (axes[0, 1], "FWPR", "Field Water Prod Rate (FWPR) [m3/d]"),
        (axes[1, 0], "FWCT", "Field Water Cut (FWCT) [frac]"),
        (axes[1, 1], "FWIR", "Field Water Inj Rate (FWIR) [m3/d]"),
    ]
    for ax, fkey, ylabel in panels:
        for key, label, col, ls, lw in case_styles:
            m = gps_cases[key]["metrics"]
            ax.plot(m["t_days"], m[fkey], linestyle=ls, color=col, linewidth=lw, label=label)
        if fkey == "FWCT":
            ax.axvspan(0.0, early_days, color="#FFF3BF", alpha=0.45, label="5-yr Control Window")
            ax.plot([0.0, early_days], [wct_redline, wct_redline], color="#C92A2A", linestyle="--", linewidth=1.8, label=f"Redline ({wct_redline:.2f})")
            ax.set_ylim(-0.02, 1.03)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("Time [days]")
    axes[1, 1].set_xlabel("Time [days]")
    axes[0, 0].legend(loc="upper right", fontsize=7.6)
    axes[1, 0].legend(loc="lower right", fontsize=7.4)
    fig.suptitle("Field Production, Water-Cut Redline Control & Injection Profiles", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = plots_dir / "02_field_rates_and_wct_redline.png"
    fig.savefig(str(p2), dpi=180)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Per-Producer WCT & Reactive Shut-In (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), sharex=True, sharey=True)
    prod_names = gps_cases["case1_uniform"]["metrics"]["prod_names"]
    sub_cases = [
        ("case1_uniform", "Case 1: Uniform Base", "#495057", "--", 1.8),
        ("case2_reactive", "Case 2: Reactive Shut-In", "#F59F00", "-.", 2.0),
        ("case5_ks_slsqp", "Case 5: KS-SLSQP WCT-Opt", "#1C7ED6", "-", 2.0),
        ("case6_combined", "Case 6: Combined Opt+RC", "#2B8A3E", "-", 2.2),
    ]
    for p_idx, pname in enumerate(prod_names):
        ax = axes[p_idx // 2, p_idx % 2]
        for key, label, col, ls, lw in sub_cases:
            m = gps_cases[key]["metrics"]
            t_d = m["t_days"]
            wct_p = m["prod_wct"][:, p_idx].copy()
            # Mask out zero values after shut-in for cleaner visual drop/marker
            ev_match = [e for e in m["shut_in_events"] if e["well"] == pname]
            ax.plot(t_d, wct_p, linestyle=ls, color=col, linewidth=lw, label=label)
            if ev_match:
                k_sh = ev_match[0]["first_shut_step"]
                ax.scatter([t_d[k_sh]], [wct_p[max(k_sh - 1, 0)]], color=col, s=55, zorder=5, edgecolor="#111111")
        ax.axhline(wct_redline, color="#C92A2A", linestyle=":", linewidth=1.3, label=f"Threshold {wct_redline:.2f}")
        ax.set_title(pname, fontsize=10.5)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, alpha=0.3)
        if p_idx // 2 == 1:
            ax.set_xlabel("Time [days]")
        if p_idx % 2 == 0:
            ax.set_ylabel("Producer Water Cut [frac]")
    axes[0, 0].legend(loc="lower right", fontsize=7.6)
    fig.suptitle("Per-Producer Water Cut & Reactive High-WCT Shut-In Behavior", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = plots_dir / "03_producer_wct_and_shutin.png"
    fig.savefig(str(p3), dpi=180)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Optimal Injector Schedules Heatmaps (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2))
    sched_keys = [
        ("case3a_uncon_le", "Case 3a: Unconstrained (<=636 m3/d)"),
        ("case4_alm", "Case 4: ALM WCT-Opt (FWCT<=0.85)"),
        ("case5_ks_slsqp", "Case 5: KS-SLSQP WCT-Opt (FWCT<=0.85)"),
        ("case6_combined", "Case 6: Combined Opt + Reactive Shut-In"),
    ]
    im_last = None
    for idx, (key, title) in enumerate(sched_keys):
        ax = axes[idx // 2, idx % 2]
        q_2d = spec.rates_from_u(gps_cases[key]["u_opt"]) * day  # (12, 8)
        im_last = ax.imshow(q_2d.T, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=150.0)
        ax.set_title(title, fontsize=10.0)
        ax.set_yticks(np.arange(spec.n_inj))
        ax.set_yticklabels(spec.inj_names, fontsize=8.0)
        ax.set_xticks(np.arange(spec.n_ctrl))
        ax.set_xticklabels([f"P{k+1}\n({int((k+1)*300)}d)" for k in range(spec.n_ctrl)], fontsize=7.2, rotation=30)
        for ii in range(spec.n_inj):
            for kk in range(spec.n_ctrl):
                val = q_2d[kk, ii]
                tcol = "white" if val > 95.0 else "#111111"
                ax.text(kk, ii, f"{val:.0f}", ha="center", va="center", color=tcol, fontsize=6.5)
    cbar = fig.colorbar(im_last, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Injection Target Rate [m3/day]")
    fig.suptitle("Optimized 8-Injector Rate Schedules (12 x 300-day Control Periods)", fontsize=12)
    p4 = plots_dir / "04_optimal_injector_schedules.png"
    fig.savefig(str(p4), dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p4.name)

    # 5. ALM vs KS-SLSQP Convergence Comparison
    fig, (ax_obj, ax_viol) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    h_alm = solver_cmp["alm"]["history"]
    h_ks = solver_cmp["ks_slsqp"]["history"]
    ev_alm = [h["eval"] for h in h_alm if not h.get("failed")]
    ob_alm = [h["obj"] / 1e6 for h in h_alm if not h.get("failed")]
    vl_alm = [max(h["max_viol"], 1e-5) for h in h_alm if not h.get("failed")]
    ev_ks = [h["eval"] for h in h_ks if not h.get("failed")]
    ob_ks = [h["obj"] / 1e6 for h in h_ks if not h.get("failed")]
    vl_ks = [max(h["max_viol"], 1e-5) for h in h_ks if not h.get("failed")]

    ax_obj.plot(ev_alm, ob_alm, "-o", markersize=3, linewidth=1.6, color="#D9480F", label="ALM + unitBoxBFGS (scalar adj)")
    ax_obj.plot(ev_ks, ob_ks, "-s", markersize=3, linewidth=1.6, color="#1C7ED6", label="KS + Multi-RHS SLSQP")
    ax_obj.axhline(base_npv_m, color="#495057", linestyle="--", linewidth=1.1, label="Uniform Baseline")
    ax_obj.set_xlabel("Forward + Adjoint Evaluations")
    ax_obj.set_ylabel("Discounted NPV [M USD]")
    ax_obj.set_title("Objective Trajectory per Evaluation", fontsize=10.5)
    ax_obj.grid(True, alpha=0.3)
    ax_obj.legend(loc="best", fontsize=8.5)

    ax_viol.plot(ev_alm, [h["max_viol"] for h in h_alm if not h.get("failed")], "-o", markersize=3, linewidth=1.6, color="#D9480F", label="ALM + unitBoxBFGS")
    ax_viol.plot(ev_ks, [h["max_viol"] for h in h_ks if not h.get("failed")], "-s", markersize=3, linewidth=1.6, color="#1C7ED6", label="KS + Multi-RHS SLSQP")
    ax_viol.axhline(0.0, color="#2B8A3E", linestyle="--", linewidth=1.3, label="Feasible Redline Boundary (0.0)")
    ax_viol.set_xlabel("Forward + Adjoint Evaluations")
    ax_viol.set_ylabel("Max 5-yr WCT Violation (max(FWCT - 0.85))")
    ax_viol.set_title("Nonlinear WCT Constraint Feasibility Convergence", fontsize=10.5)
    ax_viol.grid(True, alpha=0.3)
    ax_viol.legend(loc="best", fontsize=8.5)

    fig.suptitle("Dual Constrained Solver Benchmark: ALM + unitBoxBFGS vs KS + Multi-RHS SLSQP", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p5 = plots_dir / "05_alm_vs_ksslsqp_convergence.png"
    fig.savefig(str(p5), dpi=180)
    plt.close(fig)
    generated.append(p5.name)

    # 6. 15-Edge Channeling Diagnostics & Profile-Control Sensitivity
    rows_rank = diag_base["table_ranked"]
    labels = [r["label"] for r in rows_rank]
    dnpv_base = np.array([r["dNPV_dlnT"] / 1e6 for r in rows_rank])
    opt_map = {r["edge_id"]: r for r in diag_opt["table_unsorted"]}
    dnpv_opt = np.array([opt_map[r["edge_id"]]["dNPV_dlnT"] / 1e6 for r in rows_rank])
    cum_w_base = np.array([r["cum_water_m3"] / 1e3 for r in rows_rank])
    cum_o_base = np.array([r["cum_oil_m3"] / 1e3 for r in rows_rank])
    cum_w_opt = np.array([opt_map[r["edge_id"]]["cum_water_m3"] / 1e3 for r in rows_rank])
    cum_o_opt = np.array([opt_map[r["edge_id"]]["cum_oil_m3"] / 1e3 for r in rows_rank])

    fig, (ax_s, ax_f) = plt.subplots(1, 2, figsize=(15.0, 6.2), sharey=True)
    y = np.arange(len(labels))
    h_b = 0.38
    ax_s.barh(y - h_b / 2, dnpv_base, height=h_b, color=["#C92A2A" if v < 0 else "#2B8A3E" for v in dnpv_base], alpha=0.88, label="Baseline (Uniform)")
    ax_s.barh(y + h_b / 2, dnpv_opt, height=h_b, color="#3B7EA1", alpha=0.75, label="After WCT-Opt")
    ax_s.axvline(0.0, color="#111111", linewidth=1.1)
    ax_s.set_yticks(y)
    ax_s.set_yticklabels(labels, fontsize=8.3)
    ax_s.set_xlabel("d(NPV) / d(ln T_e) [M USD]  (Negative = Thief Channel)")
    ax_s.set_title("Interwell Transmissibility Sensitivity", fontsize=10.5)
    ax_s.grid(True, axis="x", alpha=0.3)
    ax_s.legend(loc="lower right", fontsize=8.2)

    ax_f.barh(y - h_b / 2, cum_w_base, height=h_b, color="#1C7ED6", alpha=0.80, label="Cum Water (Base) [10^3 m3]")
    ax_f.barh(y + h_b / 2, cum_w_opt, height=h_b, color="#74C0FC", alpha=0.90, label="Cum Water (Opt) [10^3 m3]")
    ax_f.barh(y - h_b / 2, -cum_o_base, height=h_b, color="#2B8A3E", alpha=0.80, label="-Cum Oil (Base) [10^3 m3]")
    ax_f.axvline(0.0, color="#111111", linewidth=1.1)
    ax_f.set_xlabel("Oil Throughput (-x) vs Water Throughput (+x) [10^3 m3]")
    ax_f.set_title("15-Edge Phase Throughput Split", fontsize=10.5)
    ax_f.grid(True, axis="x", alpha=0.3)
    ax_f.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("15-Edge Adjoint Channeling & Profile-Control Diagnostics", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p6 = plots_dir / "06_channeling_diagnostics_15edges.png"
    fig.savefig(str(p6), dpi=180)
    plt.close(fig)
    generated.append(p6.name)

    # 7. 3D Egg Fine-Scale Transfer Validation (2x2 if 3D data present)
    if val_3d:
        fig, ((ax_n, ax_w), (ax_r, ax_c)) = plt.subplots(2, 2, figsize=(13.6, 8.8))
        pairs = [
            ("case1_uniform", "Uniform\nBase"),
            ("case2_reactive", "Reactive\nShut-In"),
            ("case_wct_opt", "Proactive\nWCT-Opt"),
            ("case6_combined", "Combined\nOpt+RC"),
        ]
        x_p = np.arange(len(pairs))
        w_p = 0.36
        g_npv = [val_3d[k]["gps_metrics"]["npv_disc"] / 1e6 for k, _ in pairs]
        d3_npv = [val_3d[k]["d3_metrics"]["npv_disc"] / 1e6 for k, _ in pairs]
        ax_n.bar(x_p - w_p / 2, g_npv, width=w_p, color="#E05A2B", alpha=0.88, label="GPSNet (150 cells)")
        ax_n.bar(x_p + w_p / 2, d3_npv, width=w_p, color="#111111", alpha=0.82, label="3D Egg (18,553 cells)")
        for i in range(len(pairs)):
            ax_n.text(x_p[i] - w_p / 2, g_npv[i] + 0.1, f"${g_npv[i]:.2f}M", ha="center", va="bottom", fontsize=7.5)
            ax_n.text(x_p[i] + w_p / 2, d3_npv[i] + 0.1, f"${d3_npv[i]:.2f}M", ha="center", va="bottom", fontsize=7.5)
        ax_n.set_xticks(x_p)
        ax_n.set_xticklabels([l for _, l in pairs], fontsize=8.5)
        ax_n.set_ylabel("Discounted NPV [M USD]")
        ax_n.set_title("GPSNet vs True 3D Egg NPV Transfer", fontsize=10.5)
        ax_n.set_ylim(min(min(g_npv), min(d3_npv)) * 0.85, max(max(g_npv), max(d3_npv)) * 1.12)
        ax_n.grid(True, axis="y", alpha=0.3)
        ax_n.legend(loc="lower right", fontsize=8.0)

        g_wp = [val_3d[k]["gps_metrics"]["cum_water_prod_m3"] / 1e6 for k, _ in pairs]
        d3_wp = [val_3d[k]["d3_metrics"]["cum_water_prod_m3"] / 1e6 for k, _ in pairs]
        g_op = [val_3d[k]["gps_metrics"]["cum_oil_m3"] / 1e3 for k, _ in pairs]
        d3_op = [val_3d[k]["d3_metrics"]["cum_oil_m3"] / 1e3 for k, _ in pairs]
        ax_w.bar(x_p - w_p / 2, g_wp, width=w_p, color="#1C7ED6", alpha=0.88, label="GPSNet Cum Water [10^6 m3]")
        ax_w.bar(x_p + w_p / 2, d3_wp, width=w_p, color="#1864AB", alpha=0.88, label="3D Egg Cum Water [10^6 m3]")
        ax_w.set_xticks(x_p)
        ax_w.set_xticklabels([l for _, l in pairs], fontsize=8.5)
        ax_w.set_ylabel("Cumulative Water Produced [10^6 m3]")
        ax_w.set_title("Water Breakthrough & Cutback Reduction", fontsize=10.5)
        ax_w.grid(True, axis="y", alpha=0.3)
        ax_w.legend(loc="upper right", fontsize=8.0)

        for k, lbl, col in [
            ("case1_uniform", "3D Uniform Base", "#495057"),
            ("case2_reactive", "3D Reactive Shut-In", "#F59F00"),
            ("case_wct_opt", "3D Proactive WCT-Opt", "#1C7ED6"),
            ("case6_combined", "3D Combined Opt+RC", "#2B8A3E"),
        ]:
            m3 = val_3d[k]["d3_metrics"]
            mg = val_3d[k]["gps_metrics"]
            ax_r.plot(m3["t_days"], m3["FWCT"], color=col, linewidth=2.1, label=lbl)
            ax_r.plot(mg["t_days"], mg["FWCT"], color=col, linewidth=1.3, linestyle="--", alpha=0.75)
            ax_c.plot(m3["t_days"], m3["cum_cf_disc"] / 1e6, color=col, linewidth=2.1, label=lbl)

        ax_r.axvspan(0.0, early_days, color="#FFF3BF", alpha=0.4)
        ax_r.plot([0.0, early_days], [wct_redline, wct_redline], color="#C92A2A", linestyle="--", linewidth=1.6, label="Redline 0.85")
        ax_r.set_xlabel("Time [days]")
        ax_r.set_ylabel("Field Water Cut (FWCT) [frac]")
        ax_r.set_title("3D Egg FWCT (Solid) vs GPSNet Prediction (Dashed)", fontsize=10.5)
        ax_r.set_ylim(-0.02, 1.03)
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(loc="lower right", fontsize=7.6)

        ax_c.axvline(early_days, color="#E03131", linestyle=":", linewidth=1.2)
        ax_c.set_xlabel("Time [days]")
        ax_c.set_ylabel("3D Cumulative Discounted Cash Flow [M USD]")
        ax_c.set_title("3D Egg Cumulative Cash Flow Comparison", fontsize=10.5)
        ax_c.grid(True, alpha=0.3)
        ax_c.legend(loc="lower right", fontsize=7.8)

        fig.suptitle("3D Fine-Scale Egg Model (18,553 Cells) Transfer Validation", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p7 = plots_dir / "07_3d_transfer_validation.png"
        fig.savefig(str(p7), dpi=180)
        plt.close(fig)
        generated.append(p7.name)

    return generated


def _write_report(
    report_path: Path,
    meta: Dict[str, Any],
    gps_cases: Dict[str, Dict[str, Any]],
    solver_cmp: Dict[str, Any],
    diag_base: Dict[str, Any],
    diag_opt: Dict[str, Any],
    val_3d: Dict[str, Dict[str, Any]],
    core_hashes: Dict[str, Dict[str, Any]],
) -> None:
    lines: List[str] = []
    lines.append("# Egg Model 10-Year NPV & Water-Cut Control Optimization Report (`EGG_15_EDGES` GPSNet + 3D Validation)")
    lines.append("")
    lines.append("## 1. Executive Summary & Experimental Design")
    lines.append("")
    lines.append("- **Reservoir & Surrogate**: Egg Model (`18,553` active cells, `123` steps / `3,600` days) & calibrated `EGG_15_EDGES` GPSNet (`150` cells, `42` calibrated `pv`/`WI`/`T` parameters from `reports/egg_gpsnet_123/calibrated_parameters.csv`).")
    lines.append("- **Controls (`96` variables)**: `8` water injectors' rates ONLY (`[0, 150] m3/d`), `12` periods of `300 d` each; producers fixed at `395 bar` (plus reactive high-WCT shut-in where noted); capacity cap `sum(q_inj) <= 636 m3/d`, safety ceiling `420 bar`.")
    lines.append("- **Egg Classic Economics**: `oil_price = 126.0 USD/m3`, `water_prod_cost = 19.0 USD/m3`, `water_inj_cost = 6.0 USD/m3`, **discount rate = `10%/yr`**.")
    lines.append(f"- **Breakthrough Window Water-Cut Redline**: `FWCT(t <= {meta['early_days']:.0f} d) <= {meta['wcut_redline']:.2f}` (periods `0..5`, steps `0..62`).")
    lines.append("- **Non-Destructive GPSNet Acceleration (`pymrst/opt/fast_oilwater.py`)**:")
    lines.append(f"  - Calibrated 123-step forward runtime: **`{meta['t_fast_gpsnet_s']:.3f} s`** vs `{meta['t_sparse_gpsnet_s']:.2f} s` sparse ADI (**`{meta['speedup_vs_sparse_gpsnet']:.2f}x`** speedup) and `{meta['t_3d_ref_s']:.2f} s` 3D Egg (**`{meta['speedup_vs_3d']:.1f}x`** speedup).")
    lines.append(f"  - Exact equivalence against `trajectories.npz`: `max |qOs diff| = {meta['parity_max_qos_diff']:.3e} m3/s`, `max |qWs diff| = {meta['parity_max_qws_diff']:.3e} m3/s`, `max |bhp diff| = {meta['parity_max_bhp_bar_diff']:.3e} bar`.")
    lines.append(f"- **Core Solver Integrity**: All 10 SHA-256-tracked files in `pymrst/ad/*.py` & `pymrst/network/*.py` match baseline hashes: **`{meta['core_hashes_all_match']}`**.")
    lines.append("")

    lines.append("## 2. Strategy Comparison on Calibrated GPSNet (Full 10 Years)")
    lines.append("")
    lines.append("| Case | Discounted NPV [M USD] | Gain vs Base | Undisc NPV [M USD] | Cum Oil [m3] | Cum Water Prod [m3] | Cum Inj [m3] | WOR | Max FWCT (<=1800d) | FWCT @ 3600d | Shut-Ins |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    base_npv = gps_cases["case1_uniform"]["metrics"]["npv_disc"]
    order = [
        ("case1_uniform", "Case 1: Uniform Base (79.5 m3/d)"),
        ("case2_reactive", "Case 2: Reactive Shut-In Base (WCT>=0.85)"),
        ("case3b_uncon_eq", "Case 3b: Unconstrained (sum q=636)"),
        ("case3a_uncon_le", "Case 3a: Unconstrained (sum q<=636)"),
        ("case4_alm", "Case 4: ALM + unitBoxBFGS (FWCT<=0.85)"),
        ("case5_ks_slsqp", "Case 5: KS + Multi-RHS SLSQP (FWCT<=0.85)"),
        ("case6_combined", "Case 6: Combined Opt + Reactive Shut-In"),
    ]
    for key, label in order:
        c = gps_cases[key]
        m = c["metrics"]
        gain_pct = 100.0 * (m["npv_disc"] - base_npv) / base_npv
        wor = m["cum_water_prod_m3"] / max(m["cum_oil_m3"], 1e-12)
        shut_str = ", ".join(f"{e['well']}@{e['first_shut_day']:.0f}d" for e in m["shut_in_events"]) or "None"
        lines.append(
            "| {} | ${:.3f}M | {:+.2f}% | ${:.3f}M | {:,.0f} | {:,.0f} | {:,.0f} | {:.2f} | {:.4f} | {:.4f} | {} |".format(
                label, m["npv_disc"] / 1e6, gain_pct, m["npv_undisc"] / 1e6,
                m["cum_oil_m3"], m["cum_water_prod_m3"], m["cum_water_inj_m3"],
                wor, m["max_fwct_early"], m["fwct_end"], shut_str,
            )
        )
    lines.append("")

    lines.append("## 3. Dual Nonlinear Solver Comparison: ALM + `unitBoxBFGS` vs KS + Multi-RHS `SLSQP`")
    lines.append("")
    lines.append("| Solver | Feasible (max FWCT<=0.85) | Max 5-yr FWCT | Max Viol | Discounted NPV [M USD] | Evals (Fwd+Adj) | Wall Time [s] |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for skey, slabel in [("alm", "Case 4: ALM + unitBoxBFGS (scalar adjoint)"), ("ks_slsqp", "Case 5: KS + Multi-RHS SLSQP (2-stage beta)")]:
        sr = solver_cmp[skey]
        lines.append("| {} | {} | {:.4f} | {:+.4e} | ${:.3f}M | {} | {:.2f} |".format(
            slabel, sr["feasible"], sr["max_fwct_early"], sr["max_viol"],
            sr["obj_opt"] / 1e6, sr["n_evals"], sr["wall_time_s"]
        ))
    lines.append("")

    lines.append("## 4. 15-Edge Interwell Channeling & Profile-Control Adjoint Diagnostics")
    lines.append("")
    lines.append("Negative `dNPV / d(ln T_e)` flags early water-breakthrough thief conduits where conformance control / profile modification improves NPV.")
    lines.append("")
    lines.append("| Rank | Edge | Cum Water Base [m3] | Cum Oil Base [m3] | BT Day (50% WCT) | dNPV/d(ln T_e) [USD] | dFOPT/d(ln T_e) [m3] | dFWPT/d(ln T_e) [m3] | Role |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for rank, r in enumerate(diag_base["table_ranked"], 1):
        bt50 = f"{r['bt_day_50pct']:.0f} d" if np.isfinite(r["bt_day_50pct"]) else ">3600 d"
        lines.append("| {} | {} | {:,.0f} | {:,.0f} | {} | {:+,.0f} | {:+,.0f} | {:+,.0f} | {} |".format(
            rank, r["label"], r["cum_water_m3"], r["cum_oil_m3"], bt50,
            r["dNPV_dlnT"], r["dFOPT_dlnT"], r["dFWPT_dlnT"], r["role"],
        ))
    lines.append("")

    if val_3d:
        lines.append("## 5. 3D Fine-Scale Egg Model (`18,553` Cells) Transfer Validation")
        lines.append("")
        lines.append("| Case | Model | Discounted NPV [M USD] | NPV Gain vs Base | Cum Oil [m3] | Cum Water Prod [m3] | Max FWCT (<=1800d) | FWCT @ 3600d | Shut-Ins | Runtime [s] |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |")
        base_3d_npv = val_3d["case1_uniform"]["d3_metrics"]["npv_disc"]
        base_gps_npv = val_3d["case1_uniform"]["gps_metrics"]["npv_disc"]
        for k, label in [
            ("case1_uniform", "Case 1: Uniform Base"),
            ("case2_reactive", "Case 2: Reactive Shut-In (RC)"),
            ("case_wct_opt", "WCT-Constrained Proactive Opt"),
            ("case6_combined", "Case 6: Combined Opt + RC"),
        ]:
            if k not in val_3d:
                continue
            v = val_3d[k]
            mg, m3 = v["gps_metrics"], v["d3_metrics"]
            g_gain = 100.0 * (mg["npv_disc"] - base_gps_npv) / base_gps_npv
            d3_gain = 100.0 * (m3["npv_disc"] - base_3d_npv) / base_3d_npv
            g_sh = ", ".join(f"{e['well']}@{e['first_shut_day']:.0f}d" for e in mg["shut_in_events"]) or "None"
            d3_sh = ", ".join(f"{e['well']}@{e['first_shut_day']:.0f}d" for e in m3["shut_in_events"]) or "None"
            lines.append("| {} | GPSNet | ${:.3f}M | {:+.2f}% | {:,.0f} | {:,.0f} | {:.4f} | {:.4f} | {} | {:.2f} |".format(
                label, mg["npv_disc"] / 1e6, g_gain, mg["cum_oil_m3"], mg["cum_water_prod_m3"],
                mg["max_fwct_early"], mg["fwct_end"], g_sh, meta["t_fast_gpsnet_s"]
            ))
            lines.append("| {} | **3D Egg** | **${:.3f}M** | **{:+.2f}%** | {:,.0f} | {:,.0f} | {:.4f} | {:.4f} | {} | {:.1f} |".format(
                label, m3["npv_disc"] / 1e6, d3_gain, m3["cum_oil_m3"], m3["cum_water_prod_m3"],
                m3["max_fwct_early"], m3["fwct_end"], d3_sh, v["t_3d_s"]
            ))
        lines.append("")

    _atomic_write_text(report_path, "\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="10-year Egg NPV & Water-Cut Control Optimization Benchmark")
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK)
    parser.add_argument("--cal-dir", type=Path, default=REPO_ROOT / "reports" / "egg_gpsnet_123")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "egg_npv_opt_123")
    parser.add_argument("--wcut-redline", type=float, default=0.85)
    parser.add_argument("--early-days", type=float, default=1800.0)
    parser.add_argument("--discount", type=float, default=0.10)
    parser.add_argument("--n-ctrl", type=int, default=12)
    parser.add_argument("--smooth-weight", type=float, default=1e-3)
    parser.add_argument("--skip-3d", action="store_true")
    parser.add_argument("--force-opt", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    cal_csv = Path(args.cal_dir) / "calibrated_parameters.csv"
    cal_traj = Path(args.cal_dir) / "trajectories.npz"
    cal_metrics = json.loads((Path(args.cal_dir) / "metrics.json").read_text(encoding="utf-8"))

    econ = {
        "oil_price": 126.0,
        "water_prod_cost": 19.0,
        "water_inj_cost": 6.0,
        "discount_factor": float(args.discount),
    }

    print("[Setup] Building calibrated EGG_15_EDGES GPSNet & FastOilWaterAdapter...", flush=True)
    (state0_3d, model_3d, sched_3d), gpsnet, setup, _ = _build_calibrated_egg_gpsnet(
        args.deck, cal_csv, nc_per_edge=10
    )
    adp = FastOilWaterAdapter(setup.model)

    # Verify fast forward parity & runtime speedup against existing Egg benchmark
    t0_fast = time.time()
    ws_fast, sts_base, rep_base = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp
    )
    t_fast_s = float(time.time() - t0_fast)
    assert not rep_base["Failure"], "Calibrated GPSNet baseline failed!"

    d_ref = np.load(str(cal_traj))
    qo_fast = np.array([[w.qOs for w in row] for row in ws_fast], dtype=np.float64)
    qw_fast = np.array([[w.qWs for w in row] for row in ws_fast], dtype=np.float64)
    bhp_fast = np.array([[w.pressure for w in row] for row in ws_fast], dtype=np.float64)
    parity_qos = float(np.max(np.abs(qo_fast - d_ref["qOs_cal"])))
    parity_qws = float(np.max(np.abs(qw_fast - d_ref["qWs_cal"])))
    parity_bhp = float(np.max(np.abs(bhp_fast - d_ref["bhp_cal"])) / barsa)
    t_sparse_gps = float(cal_metrics["runtime"]["t_gps_cal_fwd_s"])
    t_3d_ref = float(cal_metrics["runtime"]["t_3d_fwd_s"])
    print(
        f"[Setup] Fast GPSNet time: {t_fast_s:.3f}s ({t_sparse_gps/t_fast_s:.2f}x vs sparse {t_sparse_gps:.2f}s, {t_3d_ref/t_fast_s:.1f}x vs 3D {t_3d_ref:.1f}s) | max |qOs diff|={parity_qos:.3e}",
        flush=True,
    )

    spec_le = InjectorRateControlSpec(
        setup.schedule,
        n_ctrl_periods=int(args.n_ctrl),
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        total_inj_eq=False,
        bhp_limit=420.0 * barsa,
    )
    spec_eq = InjectorRateControlSpec(
        setup.schedule,
        n_ctrl_periods=int(args.n_ctrl),
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        total_inj_eq=True,
        bhp_limit=420.0 * barsa,
    )
    u0 = spec_le.u_from_schedule(setup.schedule)
    t_days = spec_le.t_cum / day
    early_steps = [int(i) for i, td in enumerate(t_days) if td <= float(args.early_days) + 1e-6]

    m_case1 = step_production_metrics(sts_base, setup.schedule, **econ, early_window_days=args.early_days)
    obj_scale = max(abs(m_case1["npv_disc"]), 1e6)
    print(
        f"[Case 1 - Uniform Base] NPV=${m_case1['npv_disc']/1e6:.3f}M | Undisc=${m_case1['npv_undisc']/1e6:.3f}M | max FWCT(<=1800d)={m_case1['max_fwct_early']:.4f} | FWCT@3600d={m_case1['fwct_end']:.4f}",
        flush=True,
    )

    opt_cache_path = out_dir / "gpsnet_opt_cache.npz"
    if opt_cache_path.exists() and not args.force_opt:
        print("[Opt] Loading cached GPSNet optimization solutions (use --force-opt to recompute)...", flush=True)
        oc = np.load(str(opt_cache_path), allow_pickle=False)
        u_case3a = oc["u_case3a"]
        u_case3b = oc["u_case3b"]
        u_case4 = oc["u_case4"]
        u_case5 = oc["u_case5"]
        u_case6 = oc["u_case6"]
        solver_cmp = json.loads((out_dir / "solver_cmp_cache.json").read_text(encoding="utf-8"))
        hist_3a = solver_cmp.pop("_hist_3a")
        hist_3b = solver_cmp.pop("_hist_3b")
        hist_6b = solver_cmp.pop("_hist_6b")
    else:
        # Case 3a & 3b: Unconstrained WCT NPV optimization
        print("\n[Case 3a] Running Unconstrained NPV Optimization (sum q_inj <= 636 m3/d)...", flush=True)
        res_3a = _run_unconstrained_npv(
            setup, adp, spec_le, u0, econ=econ, obj_scale=obj_scale, smooth_weight=args.smooth_weight, max_it=35
        )
        u_case3a = res_3a["u_opt"]
        hist_3a = res_3a["history"]
        print(f"[Case 3a] Done in {res_3a['wall_time_s']:.1f}s ({res_3a['n_evals']} evals) | NPV=${res_3a['obj_opt']/1e6:.3f}M", flush=True)

        print("\n[Case 3b] Running Unconstrained Pure Spatial Optimization (sum q_inj == 636 m3/d)...", flush=True)
        res_3b = _run_unconstrained_npv(
            setup, adp, spec_eq, u0, econ=econ, obj_scale=obj_scale, smooth_weight=args.smooth_weight, max_it=35
        )
        u_case3b = res_3b["u_opt"]
        hist_3b = res_3b["history"]
        print(f"[Case 3b] Done in {res_3b['wall_time_s']:.1f}s ({res_3b['n_evals']} evals) | NPV=${res_3b['obj_opt']/1e6:.3f}M", flush=True)

        # Case 4: ALM + unitBoxBFGS (WCT <= 0.85 over 0..1800 d)
        print("\n[Case 4] Running ALM + unitBoxBFGS (FWCT(<=1800d) <= {:.2f})...".format(args.wcut_redline), flush=True)
        res_alm = _run_alm_wct(
            setup, adp, spec_le, u0, early_steps,
            wct_limit=args.wcut_redline, econ=econ, obj_scale=obj_scale, smooth_weight=args.smooth_weight,
        )
        u_case4 = res_alm["u_opt"]
        print(
            f"[Case 4 - ALM] Done in {res_alm['wall_time_s']:.1f}s ({res_alm['n_evals']} evals) | feas={res_alm['feasible']} | viol={res_alm['max_viol']:+.4e} | NPV=${res_alm['obj_opt']/1e6:.3f}M",
            flush=True,
        )

        # Case 5: KS + Multi-RHS SLSQP (WCT <= 0.85 over 0..1800 d, 2-stage continuation)
        print("\n[Case 5] Running KS + Multi-RHS SLSQP (FWCT(<=1800d) <= {:.2f})...".format(args.wcut_redline), flush=True)
        res_ks = _run_ks_slsqp_wct(
            setup, adp, spec_le, early_steps, u0,
            wct_limit=args.wcut_redline, econ=econ, obj_scale=obj_scale, smooth_weight=args.smooth_weight,
        )
        u_case5 = res_ks["u_opt"]
        print(
            f"[Case 5 - KS-SLSQP] Done in {res_ks['wall_time_s']:.1f}s ({res_ks['n_evals']} evals) | feas={res_ks['feasible']} | viol={res_ks['max_viol']:+.4e} | NPV=${res_ks['obj_opt']/1e6:.3f}M",
            flush=True,
        )

        # Case 6: Combined Proactive Injection Opt + Reactive High-WCT Producer Shut-In
        print("\n[Case 6] Running Combined Proactive + Reactive Shut-In Fixed-Point Co-Optimization...", flush=True)
        # Start from the better feasible WCT-Opt solution (or ALM/KS)
        c4_feas = res_alm["feasible"]
        c5_feas = res_ks["feasible"]
        if c4_feas and c5_feas:
            u_seed6 = u_case4.copy() if res_alm["obj_opt"] >= res_ks["obj_opt"] else u_case5.copy()
        elif c5_feas:
            u_seed6 = u_case5.copy()
        else:
            u_seed6 = u_case4.copy()

        t0_c6 = time.time()
        u_curr6 = u_seed6.copy()
        hist_6b: List[Dict[str, Any]] = []
        for fp_round in range(1, 3):
            logic6 = make_reactive_wcut_control_logic(wcut_lim=args.wcut_redline)
            _, _, rep6 = fast_simulate_schedule_ad(
                setup.state0, setup.model, spec_le.schedule_from_u(u_curr6),
                adapter=adp, control_logic=logic6,
            )
            eff_sched6 = rep6["EffectiveSchedule"]
            res_fp = _run_alm_wct(
                setup, adp, spec_le, u_curr6, early_steps,
                wct_limit=args.wcut_redline, econ=econ, obj_scale=obj_scale, smooth_weight=args.smooth_weight,
                template_schedule=eff_sched6, max_outer=4, inner_max_it=12,
            )
            u_curr6 = res_fp["u_opt"].copy()
            hist_6b.append({"round": fp_round, "obj_fixed_shutin": float(res_fp["obj_opt"]), "n_evals": int(res_fp["n_evals"]), "shut_events": list(logic6.shut_in_events)})
            print(f"  [Case 6 Round {fp_round}] NPV=${res_fp['obj_opt']/1e6:.3f}M | shut_events={len(logic6.shut_in_events)} | evals={res_fp['n_evals']}", flush=True)
        u_case6 = u_curr6
        print(f"[Case 6] Fixed-point co-optimization done in {time.time() - t0_c6:.1f}s", flush=True)

        solver_cmp = {
            "alm": {
                "obj_opt": float(res_alm["obj_opt"]),
                "max_viol": float(res_alm["max_viol"]),
                "feasible": bool(res_alm["feasible"]),
                "n_evals": int(res_alm["n_evals"]),
                "wall_time_s": float(res_alm["wall_time_s"]),
                "history": res_alm["history"],
                "outer_history": res_alm["outer_history"],
            },
            "ks_slsqp": {
                "obj_opt": float(res_ks["obj_opt"]),
                "max_viol": float(res_ks["max_viol"]),
                "feasible": bool(res_ks["feasible"]),
                "n_evals": int(res_ks["n_evals"]),
                "wall_time_s": float(res_ks["wall_time_s"]),
                "history": res_ks["history"],
            },
            "meta_3a": {"n_evals": res_3a["n_evals"], "wall_time_s": res_3a["wall_time_s"]},
            "meta_3b": {"n_evals": res_3b["n_evals"], "wall_time_s": res_3b["wall_time_s"]},
        }
        _atomic_save_npz(
            opt_cache_path,
            u_case3a=u_case3a,
            u_case3b=u_case3b,
            u_case4=u_case4,
            u_case5=u_case5,
            u_case6=u_case6,
        )
        save_cmp = dict(solver_cmp)
        save_cmp["_hist_3a"] = hist_3a
        save_cmp["_hist_3b"] = hist_3b
        save_cmp["_hist_6b"] = hist_6b
        _atomic_write_json(out_dir / "solver_cmp_cache.json", save_cmp)

    # Re-evaluate all 7 GPSNet cases cleanly for consistent final metrics & trajectories
    gps_cases: Dict[str, Dict[str, Any]] = {}
    gps_cases["case1_uniform"] = {"u_opt": u0, "states": sts_base, "schedule": setup.schedule, "metrics": m_case1}

    logic_c2 = make_reactive_wcut_control_logic(wcut_lim=args.wcut_redline)
    _, sts_c2, rep_c2 = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp, control_logic=logic_c2
    )
    assert not rep_c2["Failure"], "Case 2 reactive shut-in failed on GPSNet!"
    gps_cases["case2_reactive"] = {
        "u_opt": u0,
        "states": sts_c2,
        "schedule": rep_c2["EffectiveSchedule"],
        "metrics": step_production_metrics(sts_c2, setup.schedule, **econ, early_window_days=args.early_days),
    }

    for key, u_sol, sp in [
        ("case3b_uncon_eq", u_case3b, spec_eq),
        ("case3a_uncon_le", u_case3a, spec_le),
        ("case4_alm", u_case4, spec_le),
        ("case5_ks_slsqp", u_case5, spec_le),
    ]:
        sched_k = sp.schedule_from_u(u_sol)
        _, sts_k, rep_k = fast_simulate_schedule_ad(setup.state0, setup.model, sched_k, adapter=adp)
        assert not rep_k["Failure"], f"{key} failed forward verification on GPSNet!"
        gps_cases[key] = {
            "u_opt": u_sol,
            "states": sts_k,
            "schedule": sched_k,
            "metrics": step_production_metrics(sts_k, sched_k, **econ, early_window_days=args.early_days),
        }

    logic_c6 = make_reactive_wcut_control_logic(wcut_lim=args.wcut_redline)
    sched_c6_in = spec_le.schedule_from_u(u_case6)
    _, sts_c6, rep_c6 = fast_simulate_schedule_ad(
        setup.state0, setup.model, sched_c6_in, adapter=adp, control_logic=logic_c6
    )
    assert not rep_c6["Failure"], "Case 6 combined failed forward verification on GPSNet!"
    gps_cases["case6_combined"] = {
        "u_opt": u_case6,
        "states": sts_c6,
        "schedule": rep_c6["EffectiveSchedule"],
        "metrics": step_production_metrics(sts_c6, sched_c6_in, **econ, early_window_days=args.early_days),
    }

    # Update solver_cmp exact max_fwct_early from recomputed metrics
    solver_cmp["alm"]["max_fwct_early"] = gps_cases["case4_alm"]["metrics"]["max_fwct_early"]
    solver_cmp["ks_slsqp"]["max_fwct_early"] = gps_cases["case5_ks_slsqp"]["metrics"]["max_fwct_early"]

    # Pick winning WCT-constrained proactive schedule for diagnostics & 3D transfer validation
    m4 = gps_cases["case4_alm"]["metrics"]
    m5 = gps_cases["case5_ks_slsqp"]["metrics"]
    f4 = m4["max_fwct_early"] <= args.wcut_redline + 2e-3
    f5 = m5["max_fwct_early"] <= args.wcut_redline + 2e-3
    if f4 and f5:
        win_wct_key = "case4_alm" if m4["npv_disc"] >= m5["npv_disc"] else "case5_ks_slsqp"
    elif f5:
        win_wct_key = "case5_ks_slsqp"
    else:
        win_wct_key = "case4_alm"
    u_wct_win = gps_cases[win_wct_key]["u_opt"]
    print(f"\n[Summary] Winning WCT-Opt case: {win_wct_key} | NPV=${gps_cases[win_wct_key]['metrics']['npv_disc']/1e6:.3f}M | max FWCT(<=1800d)={gps_cases[win_wct_key]['metrics']['max_fwct_early']:.4f}", flush=True)

    # 15-Edge Channeling & Profile-Control Diagnostics
    print("\n[Diagnostics] Computing 15-edge Multi-RHS channeling & profile-control sensitivities...", flush=True)
    diag_base = diagnose_interwell_channels(
        setup.state0, sts_base, setup.model, setup.schedule, gpsnet, adapter=adp, **econ
    )
    diag_opt = diagnose_interwell_channels(
        setup.state0, gps_cases[win_wct_key]["states"], setup.model, gps_cases[win_wct_key]["schedule"],
        gpsnet, adapter=adp, **econ
    )

    # Write solver_comparison.csv and channeling_diagnostics.csv
    with open(str(out_dir / "solver_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "npv_disc_usd", "npv_undisc_usd", "cum_oil_m3", "cum_water_prod_m3", "cum_water_inj_m3", "max_fwct_early", "fwct_end", "n_shut_ins"])
        for k in ["case1_uniform", "case2_reactive", "case3b_uncon_eq", "case3a_uncon_le", "case4_alm", "case5_ks_slsqp", "case6_combined"]:
            mm = gps_cases[k]["metrics"]
            w.writerow([k, mm["npv_disc"], mm["npv_undisc"], mm["cum_oil_m3"], mm["cum_water_prod_m3"], mm["cum_water_inj_m3"], mm["max_fwct_early"], mm["fwct_end"], len(mm["shut_in_events"])])

    with open(str(out_dir / "channeling_diagnostics.csv"), "w", newline="", encoding="utf-8") as f:
        fields = [
            "edge_id", "label", "injector", "producer", "edge_pv_interior_m3",
            "edge_T_mean", "cum_water_m3", "cum_oil_m3", "bt_day_5pct",
            "bt_day_50pct", "final_wct", "dNPV_dlnT", "dFOPT_dlnT", "dFWPT_dlnT", "role",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in diag_base["table_ranked"]:
            writer.writerow(row)

    # 3D Fine-Scale Egg Transfer Validation
    val_3d: Dict[str, Dict[str, Any]] = {}
    if not args.skip_3d:
        print("\n[3D Validation] Running / loading 18,553-cell 3D Egg validation simulations...", flush=True)
        well_names = [str(w.name) for w in (sched_3d.control[0].W or [])]
        well_signs = np.array([int(w.sign) for w in (sched_3d.control[0].W or [])], dtype=np.intp)

        # Reuse Case 1 cached 3D baseline
        st_3d_base = _reconstruct_states(
            d_ref["qWs"], d_ref["qOs"], d_ref["bhp"], d_ref["well_status"], d_ref["well_type"],
            well_names, well_signs,
        )
        m_3d_base = step_production_metrics(st_3d_base, sched_3d, **econ, early_window_days=args.early_days)
        val_3d["case1_uniform"] = {
            "gps_metrics": gps_cases["case1_uniform"]["metrics"],
            "d3_metrics": m_3d_base,
            "t_3d_s": t_3d_ref,
            "failure": False,
        }

        jobs = [
            ("case2_reactive", str(args.deck), None, float(args.wcut_redline), str(out_dir / "cache_3d_case2_reactive.npz")),
            ("case_wct_opt", str(args.deck), u_wct_win, None, str(out_dir / "cache_3d_wct_opt.npz")),
            ("case6_combined", str(args.deck), u_case6, float(args.wcut_redline), str(out_dir / "cache_3d_case6_combined.npz")),
        ]
        results_3d: Dict[str, Dict[str, Any]] = {}
        max_w = max(1, min(int(args.workers), len(jobs)))
        if max_w > 1 and not all(Path(j[4]).exists() for j in jobs):
            with ProcessPoolExecutor(max_workers=max_w) as pool:
                futs = {pool.submit(_worker_run_3d_case, j): j[0] for j in jobs}
                for fut in as_completed(futs):
                    r3d = fut.result()
                    results_3d[r3d["case"]] = r3d
        else:
            for j in jobs:
                r3d = _worker_run_3d_case(j)
                results_3d[r3d["case"]] = r3d

        gps_key_map = {
            "case2_reactive": "case2_reactive",
            "case_wct_opt": win_wct_key,
            "case6_combined": "case6_combined",
        }
        for ckey, r3d in results_3d.items():
            assert not r3d["failure"], f"3D Egg validation failed on {ckey}!"
            sts_3d = _reconstruct_states(
                r3d["qWs"], r3d["qOs"], r3d["bhp"], r3d["well_status"], r3d["well_type"],
                well_names, well_signs,
            )
            m3d = step_production_metrics(sts_3d, sched_3d, **econ, early_window_days=args.early_days)
            val_3d[ckey] = {
                "gps_metrics": gps_cases[gps_key_map[ckey]]["metrics"],
                "d3_metrics": m3d,
                "t_3d_s": r3d["t_fwd_s"],
                "total_iters": r3d["total_iters"],
                "total_cuts": r3d["total_cuts"],
                "failure": r3d["failure"],
            }

    core_hashes = _compute_core_hashes(REPO_ROOT)
    all_hashes_match = all(v["match"] for v in core_hashes.values())

    meta = {
        "deck": str(args.deck),
        "wcut_redline": float(args.wcut_redline),
        "early_days": float(args.early_days),
        "discount_factor": float(args.discount),
        "n_ctrl": int(args.n_ctrl),
        "smooth_weight": float(args.smooth_weight),
        "t_fast_gpsnet_s": t_fast_s,
        "t_sparse_gpsnet_s": t_sparse_gps,
        "t_3d_ref_s": t_3d_ref,
        "speedup_vs_sparse_gpsnet": float(t_sparse_gps / t_fast_s),
        "speedup_vs_3d": float(t_3d_ref / t_fast_s),
        "parity_max_qos_diff": parity_qos,
        "parity_max_qws_diff": parity_qws,
        "parity_max_bhp_bar_diff": parity_bhp,
        "winning_wct_case": win_wct_key,
        "core_hashes_all_match": all_hashes_match,
    }

    print("\n[Report] Generating plots & REPORT.md...", flush=True)
    plot_names = _generate_plots(
        plots_dir, gps_cases, solver_cmp, diag_base, diag_opt, val_3d, spec_le, args.wcut_redline, args.early_days
    )

    _atomic_save_npz(
        out_dir / "schedules.npz",
        u_uniform=u0,
        u_case3a=u_case3a,
        u_case3b=u_case3b,
        u_case4=u_case4,
        u_case5=u_case5,
        u_case6=u_case6,
        q_case3a_m3d=spec_le.rates_from_u(u_case3a) * day,
        q_case4_m3d=spec_le.rates_from_u(u_case4) * day,
        q_case5_m3d=spec_le.rates_from_u(u_case5) * day,
        q_case6_m3d=spec_le.rates_from_u(u_case6) * day,
    )

    metrics_out = {
        "meta": meta,
        "economics": econ,
        "gpsnet_cases": {k: _extract_metrics_compact(v["metrics"]) for k, v in gps_cases.items()},
        "solver_comparison": {
            "alm": {k: v for k, v in solver_cmp["alm"].items() if k not in ("history",)},
            "ks_slsqp": {k: v for k, v in solver_cmp["ks_slsqp"].items() if k not in ("history",)},
        },
        "channeling_ranked": diag_base["table_ranked"],
        "validation_3d": {
            k: {
                "gps": _extract_metrics_compact(v["gps_metrics"]),
                "d3": _extract_metrics_compact(v["d3_metrics"]),
                "t_3d_s": float(v["t_3d_s"]),
            }
            for k, v in val_3d.items()
        },
        "core_solver_verification": {"all_match": all_hashes_match, "files": core_hashes},
        "plots": plot_names,
    }
    _atomic_write_json(out_dir / "metrics.json", metrics_out)
    _write_report(
        out_dir / "REPORT.md", meta, gps_cases, solver_cmp, diag_base, diag_opt, val_3d, core_hashes
    )
    print(f"[Done] Deliverables written cleanly to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
