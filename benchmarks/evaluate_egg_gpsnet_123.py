"""Full-horizon Egg oil-water benchmark: 3D fine-scale vs EGG_15_EDGES GPSNet.

Runs (or reuses validated cached) 3D Egg AD reference simulation, uncalibrated
GPSNet surrogate, discrete-adjoint L-BFGS-B calibration over (porevolume,
conntrans, transmissibility), and post-calibration GPSNet forward simulation.
Generates ``REPORT.md``, ``metrics.json``, ``calibration_history.csv``,
``calibrated_parameters.csv``, ``trajectories.npz``, ``calibration_checkpoint.json``,
and 9 comparison PNG plots under ``--output-dir``.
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
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pymrst.ad import (
    NonLinearSolver,
    add_parameter,
    evaluate_match,
    match_observed_ow,
    simulate_schedule_ad,
)
from pymrst.ad.adjoint import _copy_well
from pymrst.core.state import State, WellSol
from pymrst.io import init_eclipse_problem_ad
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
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


class _LineSearchAbort(Exception):
    """Raised when evaluate_match fails nonlinear convergence during line search."""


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
            results[rel_path] = {
                "expected": expected,
                "actual": "MISSING",
                "match": False,
            }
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


def _compute_mass_balance_errors(
    model: Any,
    state0: State,
    states: Sequence[State],
    well_sols: Sequence[Sequence[WellSol]],
    dt_arr: np.ndarray,
) -> Tuple[float, float]:
    """Compute global water and oil mass balance relative errors."""
    pv0 = model._pore_volume(state0.pressure)
    w0 = float(np.sum(pv0 * model.fluid.bW(state0.pressure) * state0.s[:, 0]))
    o0 = float(np.sum(pv0 * model.fluid.bO(state0.pressure) * state0.s[:, 1]))

    st_end = states[-1]
    pv_end = model._pore_volume(st_end.pressure)
    w_end = float(np.sum(pv_end * model.fluid.bW(st_end.pressure) * st_end.s[:, 0]))
    o_end = float(np.sum(pv_end * model.fluid.bO(st_end.pressure) * st_end.s[:, 1]))

    cum_qw = sum(
        float(dt_arr[i]) * sum(float(ws.qWs) for ws in well_sols[i])
        for i in range(len(states))
    )
    cum_qo = sum(
        float(dt_arr[i]) * sum(float(ws.qOs) for ws in well_sols[i])
        for i in range(len(states))
    )

    err_w = abs((w_end - w0) - cum_qw) / max(w0, abs(cum_qw), 1.0)
    err_o = abs((o_end - o0) - cum_qo) / max(o0, abs(cum_qo), 1.0)
    return float(err_w), float(err_o)


def _extract_well_arrays(
    well_sols: Sequence[Sequence[WellSol]], n_wells: int
) -> Dict[str, np.ndarray]:
    """Pack per-step WellSol lists into (n_steps, n_wells) NumPy arrays."""
    n_steps = len(well_sols)
    qWs = np.zeros((n_steps, n_wells), dtype=np.float64)
    qOs = np.zeros((n_steps, n_wells), dtype=np.float64)
    bhp = np.zeros((n_steps, n_wells), dtype=np.float64)
    status = np.zeros((n_steps, n_wells), dtype=bool)
    wtype = np.empty((n_steps, n_wells), dtype="U16")
    for i, step_ws in enumerate(well_sols):
        for j, ws in enumerate(step_ws):
            qWs[i, j] = float(ws.qWs)
            qOs[i, j] = float(ws.qOs)
            bhp[i, j] = float(ws.pressure)
            status[i, j] = bool(ws.status)
            wtype[i, j] = str(ws.type)
    return {
        "qWs": qWs,
        "qOs": qOs,
        "bhp": bhp,
        "well_status": status,
        "well_type": wtype,
    }


def _reconstruct_states_from_arrays(
    qWs: np.ndarray,
    qOs: np.ndarray,
    bhp: np.ndarray,
    well_status: np.ndarray,
    well_type: np.ndarray,
    well_names: Sequence[str],
    well_signs: np.ndarray,
) -> List[State]:
    """Reconstruct lightweight State objects with full WellSol fields for match_observed_ow."""
    n_steps, n_wells = qWs.shape
    states: List[State] = []
    for i in range(n_steps):
        ws_list: List[WellSol] = []
        for j in range(n_wells):
            ws_list.append(
                WellSol(
                    flux=np.empty(0, dtype=np.float64),
                    pressure=float(bhp[i, j]),
                    qWs=float(qWs[i, j]),
                    qOs=float(qOs[i, j]),
                    status=bool(well_status[i, j]),
                    name=str(well_names[j]),
                    type=str(well_type[i, j]),
                    sign=int(well_signs[j]),
                )
            )
        states.append(
            State(
                pressure=np.empty(0, dtype=np.float64),
                flux=np.empty(0, dtype=np.float64),
                s=np.empty((0, 2), dtype=np.float64),
                well_sol=ws_list,
            )
        )
    return states


def _validate_cached_ref(
    npz_path: Path,
    expected_n_steps: int,
    dt_arr: np.ndarray,
    well_names: Sequence[str],
) -> Optional[Dict[str, Any]]:
    if not npz_path.exists():
        return None
    required_keys = (
        "n_steps",
        "dt",
        "well_names",
        "well_signs",
        "qWs",
        "qOs",
        "bhp",
        "well_status",
        "well_type",
        "t_3d_fwd_s",
        "total_iters",
        "total_cuts",
        "mass_balance_err_w",
        "mass_balance_err_o",
    )
    try:
        with np.load(str(npz_path), allow_pickle=False) as data:
            for k in required_keys:
                if k not in data:
                    return None
            n_cached = int(np.asarray(data["n_steps"]).ravel()[0])
            if n_cached != expected_n_steps:
                return None
            nw = len(well_names)
            if list(data["well_names"]) != list(well_names):
                return None
            dt_cached = np.asarray(data["dt"], dtype=np.float64)
            if dt_cached.shape != dt_arr.shape or not np.allclose(dt_cached, dt_arr, rtol=1e-10, atol=1e-12):
                return None
            for arr_key in ("qWs", "qOs", "bhp", "well_status", "well_type"):
                if data[arr_key].shape != (expected_n_steps, nw):
                    return None
            t_3d = float(np.asarray(data["t_3d_fwd_s"]).ravel()[0])
            if not (np.isfinite(t_3d) and t_3d > 0.0):
                return None
            return {k: data[k].copy() for k in data.files}
    except Exception:
        return None


def _sum_solver_stats(report: Dict[str, Any]) -> Tuple[int, int]:
    reps = report.get("ControlstepReports", [])
    total_iters = sum(int(r.get("Iterations", 0)) for r in reps)
    total_cuts = sum(int(r.get("TimestepCuts", 0)) for r in reps)
    return int(total_iters), int(total_cuts)


def _write_calibration_history_csv(
    csv_path: Path, rows: Sequence[Dict[str, Any]]
) -> None:
    fieldnames = [
        "record_type",
        "eval_idx",
        "iter_idx",
        "misfit",
        "grad_l2",
        "grad_linf",
        "eval_dt_s",
        "cumulative_cal_s",
    ]
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    with open(str(tmp), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})
    os.replace(str(tmp), str(csv_path))


def _compute_series_metrics(
    y: np.ndarray,
    y_ref: np.ndarray,
    dt_days: np.ndarray,
    *,
    compute_cum: bool = True,
) -> Dict[str, Optional[float]]:
    diff = y - y_ref
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    tot_days = float(np.sum(dt_days))
    weights = dt_days / tot_days if tot_days > 0.0 else np.full_like(dt_days, 1.0 / len(dt_days))
    rmse_tw = float(np.sqrt(np.sum(weights * (diff ** 2))))
    mae = float(np.mean(np.abs(diff)))

    if not compute_cum:
        return {
            "rmse": rmse,
            "rmse_tw": rmse_tw,
            "mae": mae,
            "cum_vol": None,
            "cum_vol_ref": None,
            "cum_vol_rel_err_signed": None,
            "cum_vol_rel_err_abs": None,
        }

    cum = float(np.sum(y * dt_days))
    cum_ref = float(np.sum(y_ref * dt_days))
    if abs(cum_ref) > 1e-6:
        rel_signed: Optional[float] = float((cum - cum_ref) / abs(cum_ref))
        rel_abs: Optional[float] = float(abs(cum - cum_ref) / abs(cum_ref))
    else:
        rel_signed = None
        rel_abs = None
    return {
        "rmse": rmse,
        "rmse_tw": rmse_tw,
        "mae": mae,
        "cum_vol": cum,
        "cum_vol_ref": cum_ref,
        "cum_vol_rel_err_signed": rel_signed,
        "cum_vol_rel_err_abs": rel_abs,
    }


def _compute_wct_array(qo_prod: np.ndarray, qw_prod: np.ndarray) -> np.ndarray:
    qo_pos = np.maximum(qo_prod, 0.0)
    qw_pos = np.maximum(qw_prod, 0.0)
    ql = qo_pos + qw_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        wct = np.where(ql > 1e-12, qw_pos / ql, 0.0)
    return wct


def _build_derived_curves(
    arrs: Dict[str, np.ndarray],
    well_names: Sequence[str],
    well_signs: np.ndarray,
) -> Dict[str, Any]:
    """Compute physical reporting curves (m3/day, bar, WCT) from SI arrays."""
    qWs = arrs["qWs"]
    qOs = arrs["qOs"]
    bhp_bar = arrs["bhp"] / barsa
    wtype = arrs["well_type"]
    status = arrs["well_status"]

    inj_idx = [j for j, s in enumerate(well_signs) if int(s) > 0]
    prod_idx = [j for j, s in enumerate(well_signs) if int(s) < 0]

    # Producers: positive production rates
    qO_prod = -qOs[:, prod_idx] * day
    qW_prod = -qWs[:, prod_idx] * day
    wct_prod = _compute_wct_array(qO_prod, qW_prod)
    bhp_prod = bhp_bar[:, prod_idx]

    # Injectors: positive injection water rate, qO = 0, WCT = 1.0
    qW_inj = qWs[:, inj_idx] * day
    qO_inj = -qOs[:, inj_idx] * day
    wct_inj = np.ones_like(qW_inj)
    bhp_inj = bhp_bar[:, inj_idx]

    # Field totals
    fopr = np.sum(qO_prod, axis=1)
    fwpr = np.sum(qW_prod, axis=1)
    fwct = _compute_wct_array(fopr, fwpr)
    fwir = np.sum(qW_inj, axis=1)
    mean_inj_bhp = np.mean(bhp_inj, axis=1)
    mean_prod_bhp = np.mean(bhp_prod, axis=1)

    # Diagnostics
    crossflow_events: List[Dict[str, Any]] = []
    for t in range(qOs.shape[0]):
        for local_k, j in enumerate(prod_idx):
            if float(qOs[t, j]) > 1e-12 or float(qWs[t, j]) > 1e-12:
                crossflow_events.append(
                    {
                        "step": int(t),
                        "well": str(well_names[j]),
                        "qOs_m3_s": float(qOs[t, j]),
                        "qWs_m3_s": float(qWs[t, j]),
                    }
                )

    inj_bhp_limit_hits: Dict[str, Any] = {}
    for local_k, j in enumerate(inj_idx):
        wname = str(well_names[j])
        switched_steps = [
            int(t)
            for t in range(bhp_bar.shape[0])
            if bool(status[t, j])
            and (str(wtype[t, j]).lower() == "bhp" or float(bhp_bar[t, j]) >= 420.0 - 1e-3)
        ]
        inj_bhp_limit_hits[wname] = {
            "hit_count": len(switched_steps),
            "first_step": switched_steps[0] if switched_steps else None,
            "max_bhp_bar": float(np.max(bhp_bar[:, j])),
        }

    per_well: Dict[str, Dict[str, np.ndarray]] = {}
    for local_k, j in enumerate(prod_idx):
        per_well[str(well_names[j])] = {
            "sign": -1,
            "qO": qO_prod[:, local_k],
            "qW": qW_prod[:, local_k],
            "WCT": wct_prod[:, local_k],
            "BHP": bhp_prod[:, local_k],
        }
    for local_k, j in enumerate(inj_idx):
        per_well[str(well_names[j])] = {
            "sign": 1,
            "qO": qO_inj[:, local_k],
            "qW": qW_inj[:, local_k],
            "WCT": wct_inj[:, local_k],
            "BHP": bhp_inj[:, local_k],
        }

    return {
        "field": {
            "FOPR": fopr,
            "FWPR": fwpr,
            "FWCT": fwct,
            "FWIR": fwir,
            "mean_inj_bhp": mean_inj_bhp,
            "mean_prod_bhp": mean_prod_bhp,
        },
        "per_well": per_well,
        "prod_names": [str(well_names[j]) for j in prod_idx],
        "inj_names": [str(well_names[j]) for j in inj_idx],
        "crossflow_count": len(crossflow_events),
        "crossflow_events_sample": crossflow_events[:10],
        "inj_bhp_limit_hits": inj_bhp_limit_hits,
    }


def _generate_plots(
    plots_dir: Path,
    t_days: np.ndarray,
    curves_ref: Dict[str, Any],
    curves_uncal: Dict[str, Any],
    curves_cal: Dict[str, Any],
    history_rows: Sequence[Dict[str, Any]],
    param_rows: Sequence[Dict[str, Any]],
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    st_ref = dict(color="#111111", linestyle="-", linewidth=2.0, label="3D Egg (Ref)")
    st_unc = dict(color="#3B7EA1", linestyle="--", linewidth=1.6, label="GPSNet (Uncalibrated)")
    st_cal = dict(color="#E05A2B", linestyle="-", linewidth=1.8, label="GPSNet (Calibrated)")

    # 1. field_rates_watercut_bhp.png (2x3)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    field_specs = [
        ("FOPR", "Field Oil Prod Rate (FOPR) [m3/day]"),
        ("FWPR", "Field Water Prod Rate (FWPR) [m3/day]"),
        ("FWCT", "Field Water Cut (FWCT) [fraction]"),
        ("FWIR", "Field Water Inj Rate (FWIR) [m3/day]"),
        ("mean_inj_bhp", "Mean Injector BHP [bar]"),
        ("mean_prod_bhp", "Mean Producer BHP [bar]"),
    ]
    for idx, (key, title) in enumerate(field_specs):
        ax = axes[idx // 3, idx % 3]
        ax.plot(t_days, curves_ref["field"][key], **st_ref)
        ax.plot(t_days, curves_uncal["field"][key], **st_unc)
        ax.plot(t_days, curves_cal["field"][key], **st_cal)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        if idx // 3 == 1:
            ax.set_xlabel("Time [days]")
        if key == "FWCT":
            ax.set_ylim(-0.02, 1.05)
    axes[0, 0].legend(loc="best", fontsize=8.5)
    fig.suptitle("Egg Model (123-Step Schedule): Field-Wide Comparison", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    p1 = plots_dir / "field_rates_watercut_bhp.png"
    fig.savefig(str(p1), dpi=180)
    plt.close(fig)
    generated.append(p1.name)

    # 2-5. Producer 2x2 plots (qO, qW, WCT, BHP)
    prod_names = curves_ref["prod_names"]
    prod_plot_specs = [
        ("producers_qo.png", "qO", "Producers Oil Rate qO [m3/day]", "qO [m3/day]"),
        ("producers_qw.png", "qW", "Producers Water Rate qW [m3/day]", "qW [m3/day]"),
        ("producers_watercut.png", "WCT", "Producers Water Cut [fraction]", "Water Cut [fraction]"),
        ("producers_bhp.png", "BHP", "Producers BHP [bar]", "BHP [bar]"),
    ]
    for fname, metric_key, suptitle, ylabel in prod_plot_specs:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for idx, wname in enumerate(prod_names):
            ax = axes[idx // 2, idx % 2]
            ax.plot(t_days, curves_ref["per_well"][wname][metric_key], **st_ref)
            ax.plot(t_days, curves_uncal["per_well"][wname][metric_key], **st_unc)
            ax.plot(t_days, curves_cal["per_well"][wname][metric_key], **st_cal)
            ax.set_title(wname, fontsize=10.5)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if idx // 2 == 1:
                ax.set_xlabel("Time [days]")
            if metric_key == "WCT":
                ax.set_ylim(-0.02, 1.05)
        axes[0, 0].legend(loc="best", fontsize=8.5)
        fig.suptitle(suptitle, fontsize=12)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        pf = plots_dir / fname
        fig.savefig(str(pf), dpi=180)
        plt.close(fig)
        generated.append(pf.name)

    # 6-7. Injector 2x4 plots (BHP with 420 bar ref, qW)
    inj_names = curves_ref["inj_names"]
    inj_plot_specs = [
        ("injectors_bhp.png", "BHP", "Injectors BHP [bar] (420 bar Limit)", "BHP [bar]", True),
        ("injectors_qw.png", "qW", "Injectors Water Rate qW [m3/day]", "qW [m3/day]", False),
    ]
    for fname, metric_key, suptitle, ylabel, add_bhp_limit in inj_plot_specs:
        fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex=True)
        for idx, wname in enumerate(inj_names):
            ax = axes[idx // 4, idx % 4]
            ax.plot(t_days, curves_ref["per_well"][wname][metric_key], **st_ref)
            ax.plot(t_days, curves_uncal["per_well"][wname][metric_key], **st_unc)
            ax.plot(t_days, curves_cal["per_well"][wname][metric_key], **st_cal)
            if add_bhp_limit:
                ax.axhline(420.0, color="#999999", linestyle=":", linewidth=1.2, label="420 bar limit")
            ax.set_title(wname, fontsize=10)
            if idx % 4 == 0:
                ax.set_ylabel(ylabel)
            if idx // 4 == 1:
                ax.set_xlabel("Time [days]")
            ax.grid(True, alpha=0.3)
        axes[0, 0].legend(loc="best", fontsize=7.5)
        fig.suptitle(suptitle, fontsize=12)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
        pf = plots_dir / fname
        fig.savefig(str(pf), dpi=180)
        plt.close(fig)
        generated.append(pf.name)

    # 8. calibration_convergence.png (1x2)
    iter_rows = [r for r in history_rows if r["record_type"] == "iter"]
    eval_rows = [r for r in history_rows if r["record_type"] == "eval"]

    fig, (ax_m, ax_g) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    if iter_rows:
        iters = np.array([int(r["iter_idx"]) for r in iter_rows], dtype=np.float64)
        it_misfit = np.maximum(np.array([float(r["misfit"]) for r in iter_rows], dtype=np.float64), 1e-30)
        it_gl2 = np.maximum(np.array([float(r["grad_l2"]) for r in iter_rows], dtype=np.float64), 1e-30)
        it_glinf = np.maximum(np.array([float(r["grad_linf"]) for r in iter_rows], dtype=np.float64), 1e-30)
        ax_m.semilogy(iters, it_misfit, "-o", color="#E05A2B", linewidth=1.8, markersize=4, label="Iter Misfit")
        ax_g.semilogy(iters, it_gl2, "-o", color="#3B7EA1", linewidth=1.8, markersize=4, label=r"$||\nabla J||_2$")
        ax_g.semilogy(iters, it_glinf, "--s", color="#2B8A3E", linewidth=1.4, markersize=3.5, label=r"$||\nabla J||_\infty$")

    if eval_rows:
        # Map evals onto fractional x along [0, max_iter] or plot eval index on secondary x?
        # Plot evaluation markers at their current iter_idx (or sequential fractional position)
        ev_x = np.array([float(r["iter_idx"]) for r in eval_rows], dtype=np.float64)
        ev_m = np.maximum(np.array([float(r["misfit"]) for r in eval_rows], dtype=np.float64), 1e-30)
        ax_m.scatter(ev_x, ev_m, s=18, color="#555555", alpha=0.55, zorder=4, label="Eval trials")

    ax_m.set_title("Objective Misfit Convergence", fontsize=10.5)
    ax_m.set_xlabel("L-BFGS-B Iteration")
    ax_m.set_ylabel("Misfit J (log scale)")
    ax_m.grid(True, which="both", alpha=0.3)
    ax_m.legend(loc="best", fontsize=8.5)

    ax_g.set_title("Scaled Gradient Norm Convergence", fontsize=10.5)
    ax_g.set_xlabel("L-BFGS-B Iteration")
    ax_g.set_ylabel("Gradient Norm (log scale)")
    ax_g.grid(True, which="both", alpha=0.3)
    ax_g.legend(loc="best", fontsize=8.5)

    fig.suptitle("Discrete-Adjoint L-BFGS-B Calibration Convergence", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    p8 = plots_dir / "calibration_convergence.png"
    fig.savefig(str(p8), dpi=180)
    plt.close(fig)
    generated.append(p8.name)

    # 9. calibrated_parameters.png (1x3)
    groups = [
        ("porevolume", "Edge Pore Volume (pv)", "#3B7EA1"),
        ("transmissibility", "Edge Transmissibility (T)", "#E05A2B"),
        ("conntrans", "Well Connection Factor (WI)", "#2B8A3E"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for idx, (gkey, title, col) in enumerate(groups):
        ax = axes[idx]
        g_rows = [r for r in param_rows if r["param_group"] == gkey]
        xs = np.arange(len(g_rows))
        mults = np.array([float(r["multiplier"]) for r in g_rows], dtype=np.float64)
        mlo = np.array([float(r["mult_lo"]) for r in g_rows], dtype=np.float64)
        mhi = np.array([float(r["mult_hi"]) for r in g_rows], dtype=np.float64)
        labels = [str(r["entity"]).split(" ")[0] for r in g_rows]

        ax.bar(xs, mults, color=col, alpha=0.85, edgecolor="#222222", linewidth=0.6, label="Cal / Init")
        ax.axhline(1.0, color="#111111", linestyle="--", linewidth=1.2, label="Initial (1.0x)")
        ax.plot(xs, mlo, color="#666666", linestyle=":", linewidth=1.1, marker="_", markersize=7, label="Box lo/hi mult")
        ax.plot(xs, mhi, color="#666666", linestyle=":", linewidth=1.1, marker="_", markersize=7)

        ax.set_yscale("log")
        ymin = max(1e-4, float(np.min(mlo)) * 0.5)
        ymax = float(np.max(mhi)) * 5.5
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("Multiplier (cal / init, log scale)")
        ax.grid(True, which="both", axis="y", alpha=0.3)
        ax.text(
            0.03,
            0.96,
            "mult range: [{:.3g}, {:.3g}]\nbounds: [{:.3g}, {:.3g}]".format(
                float(np.min(mults)), float(np.max(mults)), float(np.min(mlo)), float(np.max(mhi))
            ),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
        )
        if idx == 0:
            ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("Calibrated GPSNet Parameter Multipliers & Effective Box Bounds", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    p9 = plots_dir / "calibrated_parameters.png"
    fig.savefig(str(p9), dpi=180)
    plt.close(fig)
    generated.append(p9.name)

    return generated


def _fmt_num(val: Optional[float], fmt: str = "{:.3f}") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    return fmt.format(val)


def _fmt_pct(val: Optional[float]) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    return "{:+.2f}%".format(100.0 * val)


def _generate_report(
    report_path: Path,
    metrics: Dict[str, Any],
    param_rows: Sequence[Dict[str, Any]],
    history_rows: Sequence[Dict[str, Any]],
    plot_names: Sequence[str],
) -> None:
    lines: List[str] = []
    meta = metrics["meta"]
    rt = metrics["runtime"]
    cal = metrics["calibration"]
    mb = metrics["mass_balance"]
    ss = metrics["solver_stats"]
    diag = metrics["diagnostics"]
    core_hash_info = metrics["core_solver_verification"]

    lines.append("# Full-Horizon Egg Model Evaluation: `pymrst` `EGG_15_EDGES` GPSNet vs 3D Fine-Scale Reference")
    lines.append("")
    lines.append("## 1. Executive Summary & Simulation Completion")
    lines.append("")
    lines.append("- **Deck**: `{}` (`{}` steps, `{:.1f}` days total)".format(
        meta["deck"], meta["n_steps"], meta["total_days"]
    ))
    lines.append("- **3D Fine-Scale Egg**: `18,553` active cells, `59,205` faces, `8` water injectors (`INJECT1`..`INJECT8`), `4` producers (`PROD1`..`PROD4`), `Failure == {}` (reused cache: `{}`)".format(
        ss["egg_3d"]["failure"], meta["used_cached_3d_ref"]
    ))
    lines.append("- **GPSNet Surrogate**: `EGG_15_EDGES` (`12` nodes, `15` edges, `nc={}`, `{} ` cells, `{}` calibration parameters: `15` `pv`, `12` `WI`, `15` `T`)".format(
        meta["nc"], meta["gpsnet_cells"], cal["n_params"]
    ))
    lines.append("- **Completion Status**: 3D Egg `Failure={}`, GPSNet Uncalibrated `Failure={}`, GPSNet Calibrated `Failure={}`".format(
        ss["egg_3d"]["failure"], ss["gpsnet_uncal"]["failure"], ss["gpsnet_cal"]["failure"]
    ))
    lines.append("- **Misfit Reduction**: `{:.6e}` (uncalibrated) -> `{:.6e}` (calibrated) (**{:.2f}%** reduction; recomputed forward misfit `{:.6e}`, diff `{:.3e}`)".format(
        cal["misfit_init"], cal["misfit_opt"], cal["rel_drop_pct"], cal["misfit_cal_recomputed"], cal["misfit_recompute_diff"]
    ))
    lines.append("- **Runtime & Speedup**:")
    lines.append("  - 3D Egg forward (`t_3d_fwd_s`): **`{:.2f} s`** (`{:.2f} min`)".format(rt["t_3d_fwd_s"], rt["t_3d_fwd_s"] / 60.0))
    lines.append("  - GPSNet uncalibrated forward (`t_gps_uncal_fwd_s`): **`{:.2f} s`** -> **`{:.2f}x` speedup**".format(rt["t_gps_uncal_fwd_s"], rt["speedup_uncal"]))
    lines.append("  - GPSNet calibrated forward (`t_gps_cal_fwd_s`): **`{:.2f} s`** -> **`{:.2f}x` speedup**".format(rt["t_gps_cal_fwd_s"], rt["speedup_cal"]))
    lines.append("  - Discrete-adjoint calibration (`t_cal_s`): **`{:.2f} s`** (`{:.2f} min`, `{}` evaluations, `{}` L-BFGS-B iterations; amortization = **`{:.2f}`** 3D forward runs)".format(
        rt["t_cal_s"], rt["t_cal_s"] / 60.0, cal["n_evals"], cal["n_iters"], rt["amortization_runs"]
    ))
    lines.append("- **Core Solver Integrity (R3)**: All 10 files in `pymrst/ad/*.py` and `pymrst/network/*.py` match baseline SHA-256 hashes: **`{}`**.".format(
        core_hash_info["all_match"]
    ))
    lines.append("")

    lines.append("## 2. Physical & Solver Configuration Notes")
    lines.append("")
    lines.append("- **3D Egg Initialization**: `EQUIL` hydrostatic equilibrium pressure & saturation with gravity ON (`[0, 0, 9.80665] m/s^2`), `tol_cnv=1e-3`, `tol_mb=1e-7`, `tol_well=1e-6`.")
    lines.append("- **GPSNet Initialization**: Uniform `p0 = 400.0 bar`, `s0 = [0.1, 0.9]`, zero gravity (`grav_vec = [0, 0, 0]`), `tol_cnv=1e-6`, matching MRST `eggGPSNetAdjoint.m`.")
    lines.append("- **Parameterization & Bounds**:")
    lines.append("  - `porevolume` (`15` edge-lumped interior cell parameters, excluding well end-cells): `linear` scaling, `relative_limits=(0.01, 5.0)`.")
    lines.append("  - `conntrans` (`12` per-well `WI` parameters): `log` scaling, `relative_limits=(0.001, 20.0)` with `uniform_limits=True` (box bounds `[0.001*min(WI_init), 20.0*max(WI_init)]`).")
    lines.append("  - `transmissibility` (`15` edge-lumped face parameters): `log` scaling, `relative_limits=(0.001, 100.0)`.")
    lines.append("- **Optimizer Termination**: `{}`".format(cal["termination_reason"]))
    if cal["resumed"]:
        lines.append("- **Resume Note**: Calibration was resumed from `calibration_checkpoint.json` using `--resume`; SciPy L-BFGS-B restarts from `best_pvec` with a reset inverse-Hessian approximation, while prior evaluation/iteration rows and cumulative calibration wall-clock time were preserved.")
    if cal["line_search_aborted"]:
        lines.append("- **Line-Search Recovery Note**: A trial parameter evaluation failed nonlinear convergence during L-BFGS-B line search (`{}`). Optimization cleanly fell back to the best converged iterate `(best_pvec, best_misfit)`.".format(cal["termination_reason"]))
    lines.append("")

    lines.append("## 3. Solver Statistics & Global Mass Balance")
    lines.append("")
    lines.append("| Simulation | Failure | Steps | Newton Iters | Timestep Cuts | Forward Time [s] | Water MB RelErr | Oil MB RelErr |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, s_key, mb_key, t_val in [
        ("3D Egg Reference", "egg_3d", "egg_3d", rt["t_3d_fwd_s"]),
        ("GPSNet Uncalibrated", "gpsnet_uncal", "gpsnet_uncal", rt["t_gps_uncal_fwd_s"]),
        ("GPSNet Calibrated", "gpsnet_cal", "gpsnet_cal", rt["t_gps_cal_fwd_s"]),
    ]:
        s_info = ss[s_key]
        m_info = mb[mb_key]
        lines.append("| {} | {} | {} | {} | {} | {:.2f} | {:.3e} | {:.3e} |".format(
            label, s_info["failure"], s_info["n_steps"], s_info["total_iters"],
            s_info["total_cuts"], t_val, m_info["water_rel_err"], m_info["oil_rel_err"]
        ))
    lines.append("")

    lines.append("## 4. Field-Wide Accuracy Metrics (Uncalibrated vs Calibrated against 3D Egg)")
    lines.append("")
    lines.append("| Series | Unit | Uncal RMSE | Cal RMSE | Uncal RMSE_tw | Cal RMSE_tw | Uncal MAE | Cal MAE | Ref CumVol [m3] | Uncal CumVol RelErr | Cal CumVol RelErr |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    field_labels = [
        ("FOPR", "m3/day"),
        ("FWPR", "m3/day"),
        ("FWCT", "frac"),
        ("FWIR", "m3/day"),
        ("mean_inj_bhp", "bar"),
        ("mean_prod_bhp", "bar"),
    ]
    for fkey, funit in field_labels:
        u = metrics["accuracy"]["uncal"]["field"][fkey]
        c = metrics["accuracy"]["cal"]["field"][fkey]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            fkey,
            funit,
            _fmt_num(u["rmse"]),
            _fmt_num(c["rmse"]),
            _fmt_num(u["rmse_tw"]),
            _fmt_num(c["rmse_tw"]),
            _fmt_num(u["mae"]),
            _fmt_num(c["mae"]),
            _fmt_num(u["cum_vol_ref"], "{:.1f}"),
            _fmt_pct(u["cum_vol_rel_err_signed"]),
            _fmt_pct(c["cum_vol_rel_err_signed"]),
        ))
    lines.append("")

    lines.append("## 5. Per-Well Producer Accuracy (`PROD1`..`PROD4`)")
    lines.append("")
    lines.append("| Well | Metric | Unit | Uncal RMSE | Cal RMSE | Uncal MAE | Cal MAE | Ref CumVol [m3] | Uncal CumVol RelErr | Cal CumVol RelErr |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for wname in metrics["meta"]["prod_names"]:
        for mkey, munit in [("qO", "m3/day"), ("qW", "m3/day"), ("WCT", "frac"), ("BHP", "bar")]:
            u = metrics["accuracy"]["uncal"]["per_well"][wname][mkey]
            c = metrics["accuracy"]["cal"]["per_well"][wname][mkey]
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                wname, mkey, munit,
                _fmt_num(u["rmse"]), _fmt_num(c["rmse"]),
                _fmt_num(u["mae"]), _fmt_num(c["mae"]),
                _fmt_num(u["cum_vol_ref"], "{:.1f}"),
                _fmt_pct(u["cum_vol_rel_err_signed"]),
                _fmt_pct(c["cum_vol_rel_err_signed"]),
            ))
    lines.append("")
    lines.append("- **Producer Crossflow Check** (`qOs > 0` or `qWs > 0` at any step): 3D Egg = `{}` events, GPSNet Uncalibrated = `{}` events, GPSNet Calibrated = `{}` events.".format(
        diag["egg_3d"]["crossflow_count"],
        diag["gpsnet_uncal"]["crossflow_count"],
        diag["gpsnet_cal"]["crossflow_count"],
    ))
    lines.append("")

    lines.append("## 6. Per-Well Injector Accuracy (`INJECT1`..`INJECT8`) & 420 bar BHP Limit Check")
    lines.append("")
    lines.append("Note: Water injectors have $q_O \\equiv 0$, $V_{\\text{ref},O} = 0$, and $WCT \\equiv 1.0$; oil cumulative volume relative error is therefore `N/A`. Rate-target injectors can switch to `420 bar` BHP control if near-well pressure hits the upper BHP limit.")
    lines.append("")
    lines.append("| Well | Metric | Unit | Uncal RMSE | Cal RMSE | Uncal MAE | Cal MAE | Ref CumVol [m3] | Uncal CumVol RelErr | Cal CumVol RelErr | 3D/Uncal/Cal 420-bar Hits |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for wname in metrics["meta"]["inj_names"]:
        hits_str = "{}/{}/{}".format(
            diag["egg_3d"]["inj_bhp_limit_hits"][wname]["hit_count"],
            diag["gpsnet_uncal"]["inj_bhp_limit_hits"][wname]["hit_count"],
            diag["gpsnet_cal"]["inj_bhp_limit_hits"][wname]["hit_count"],
        )
        for mkey, munit in [("qW", "m3/day"), ("BHP", "bar")]:
            u = metrics["accuracy"]["uncal"]["per_well"][wname][mkey]
            c = metrics["accuracy"]["cal"]["per_well"][wname][mkey]
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                wname, mkey, munit,
                _fmt_num(u["rmse"]), _fmt_num(c["rmse"]),
                _fmt_num(u["mae"]), _fmt_num(c["mae"]),
                _fmt_num(u["cum_vol_ref"], "{:.1f}"),
                _fmt_pct(u["cum_vol_rel_err_signed"]),
                _fmt_pct(c["cum_vol_rel_err_signed"]),
                hits_str if mkey == "BHP" else "-",
            ))
    lines.append("")

    lines.append("## 7. Adjoint Calibration Convergence & Calibrated Parameters (`pv`, `T`, `WI`)")
    lines.append("")
    iter_rows = [r for r in history_rows if r["record_type"] == "iter"]
    lines.append("- **Iteration Trace Summary** (`{}` iterations, `{}` evaluations):".format(
        cal["n_iters"], cal["n_evals"]
    ))
    if iter_rows:
        sample_idx = sorted(set([0, len(iter_rows) // 4, len(iter_rows) // 2, (3 * len(iter_rows)) // 4, len(iter_rows) - 1]))
        lines.append("")
        lines.append("| Iter | Eval | Misfit | ||grad||_2 | ||grad||_inf | Cumul. Time [s] |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for idx in sample_idx:
            r = iter_rows[idx]
            lines.append("| {} | {} | {:.6e} | {:.4e} | {:.4e} | {:.2f} |".format(
                r["iter_idx"], r["eval_idx"], float(r["misfit"]),
                float(r["grad_l2"]), float(r["grad_linf"]), float(r["cumulative_cal_s"])
            ))
    lines.append("")
    lines.append("### Parameter Summary Ranges & Multipliers (`cal / init`)")
    lines.append("")
    lines.append("| Group | Count | Unit | Init Range [min, max] | Cal Range [min, max] | Multiplier Range [min, max] | Multiplier Mean / Median | At Lower / Upper Bound |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for gkey, ps in metrics["parameters_summary"].items():
        lines.append("| {} | {} | {} | [{:.3e}, {:.3e}] | [{:.3e}, {:.3e}] | [{:.4f}x, {:.4f}x] | {:.4f}x / {:.4f}x | {} / {} |".format(
            gkey, ps["count"], ps["unit"],
            ps["init_min"], ps["init_max"],
            ps["cal_min"], ps["cal_max"],
            ps["mult_min"], ps["mult_max"],
            ps["mult_mean"], ps["mult_median"],
            ps["n_at_lower"], ps["n_at_upper"],
        ))
    lines.append("")

    lines.append("## 8. Core Solver Verification (R3 SHA-256 Baseline Check)")
    lines.append("")
    if core_hash_info["all_match"]:
        lines.append("Zero core solver files (`pymrst/ad/*.py` or `pymrst/network/*.py`) were modified. All 10 SHA-256 digests match the unmodified baseline exactly:")
    else:
        lines.append("WARNING: One or more core solver files differ from the baseline SHA-256 digests:")
    lines.append("")
    lines.append("| File | Baseline SHA-256 | Current SHA-256 | Match |")
    lines.append("| :--- | :--- | :--- | :---: |")
    for rel_path, info in core_hash_info["files"].items():
        lines.append("| `{}` | `{}` | `{}` | {} |".format(
            rel_path, info["expected"][:16] + "...", info["actual"][:16] + "...", info["match"]
        ))
    lines.append("")

    lines.append("## 9. Generated Plots & Artifacts")
    lines.append("")
    for pname in plot_names:
        lines.append("- `plots/{}`".format(pname))
    lines.append("- `metrics.json`, `calibration_history.csv`, `calibrated_parameters.csv`, `trajectories.npz`, `calibration_checkpoint.json`")
    lines.append("")

    _atomic_write_text(report_path, "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Egg 123-step 3D fine-scale vs EGG_15_EDGES GPSNet."
    )
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK, help="Path to Egg_Model_ECL.DATA")
    parser.add_argument("--steps", type=int, default=None, help="Schedule step limit (default: full 123 steps)")
    parser.add_argument("--nc", type=int, default=10, help="Cells per GPSNet edge")
    parser.add_argument("--maxiter", type=int, default=50, help="L-BFGS-B maximum iterations")
    parser.add_argument("--maxfun", type=int, default=90, help="L-BFGS-B maximum function evaluations")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/egg_gpsnet_123"), help="Output directory")
    parser.add_argument("--force-ref", action="store_true", help="Re-run 3D Egg even if valid trajectories.npz exists")
    parser.add_argument("--resume", action="store_true", help="Resume L-BFGS-B from calibration_checkpoint.json")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    traj_path = output_dir / "trajectories.npz"
    ckpt_path = output_dir / "calibration_checkpoint.json"
    hist_csv_path = output_dir / "calibration_history.csv"
    param_csv_path = output_dir / "calibrated_parameters.csv"
    metrics_json_path = output_dir / "metrics.json"
    report_md_path = output_dir / "REPORT.md"

    with gravity_context("reset", "on"):
        t_init0 = time.time()
        state0_egg, model_egg, sched_egg = init_eclipse_problem_ad(
            args.deck, step_limit=args.steps
        )
        t_init = time.time() - t_init0

        W_egg = sched_egg.control[0].W or []
        expected_n_steps = int(sched_egg.step.val.size)
        dt_arr = sched_egg.step.val.astype(np.float64).copy()
        dt_days = dt_arr / day
        t_days = np.cumsum(dt_days)
        well_names = [str(w.name) for w in W_egg]
        well_signs = np.array([int(w.sign) for w in W_egg], dtype=np.intp)
        n_wells = len(well_names)

        print(
            "[Setup] Loaded Egg deck in {:.2f} s | steps={} ({:.1f} d), cells={}, faces={}, wells={}".format(
                t_init, expected_n_steps, float(np.sum(dt_days)), model_egg.G.cells.num, model_egg.G.faces.num, n_wells
            ),
            flush=True,
        )

        # Build GPSNet surrogate inside gravity_context while passing grav_vec=0
        Wnw = []
        for w in W_egg:
            wc = _copy_well(w)
            wc.cells = w.cells[-1:].copy()
            Wnw.append(wc)

        ntwrk = Network(Wnw, model_egg.G, edges=EGG_15_EDGES)
        gpsnet = GPSNet(
            model_egg,
            ntwrk,
            W_egg,
            nc=args.nc,
            p0=400.0 * barsa,
            s0=[0.1, 0.9],
            grav_vec=np.zeros(3, dtype=np.float64),
        )
        setup = gpsnet_simulation_setup(gpsnet, sched_egg)
        print(
            "[GPSNet] cells={}, edges={}, nc={}".format(
                gpsnet.model.G.cells.num, ntwrk.network.num_edges, args.nc
            ),
            flush=True,
        )

        # ------------------------------------------------------------------
        # Run 1: 3D Egg Fine-Scale Reference (cached or fresh)
        # ------------------------------------------------------------------
        cached_ref = None if args.force_ref else _validate_cached_ref(
            traj_path, expected_n_steps, dt_arr, well_names
        )
        used_cached_3d = cached_ref is not None
        if used_cached_3d and cached_ref is not None:
            t_3d_fwd_s = float(np.asarray(cached_ref["t_3d_fwd_s"]).ravel()[0])
            total_iters_3d = int(np.asarray(cached_ref["total_iters"]).ravel()[0])
            total_cuts_3d = int(np.asarray(cached_ref["total_cuts"]).ravel()[0])
            err_w_3d = float(np.asarray(cached_ref["mass_balance_err_w"]).ravel()[0])
            err_o_3d = float(np.asarray(cached_ref["mass_balance_err_o"]).ravel()[0])
            arrs_3d = {
                "qWs": cached_ref["qWs"],
                "qOs": cached_ref["qOs"],
                "bhp": cached_ref["bhp"],
                "well_status": cached_ref["well_status"],
                "well_type": cached_ref["well_type"],
            }
            states_ref = _reconstruct_states_from_arrays(
                arrs_3d["qWs"],
                arrs_3d["qOs"],
                arrs_3d["bhp"],
                arrs_3d["well_status"],
                arrs_3d["well_type"],
                well_names,
                well_signs,
            )
            print(
                "[Run 1 - 3D Egg Ref] Reused validated cache ({} steps, recorded t_3d_fwd_s={:.2f} s)".format(
                    expected_n_steps, t_3d_fwd_s
                ),
                flush=True,
            )
        else:
            print("[Run 1 - 3D Egg Ref] Starting {}-step 3D fine-scale simulation...".format(expected_n_steps), flush=True)
            solver_3d = NonLinearSolver()
            t0_3d = time.time()
            well_sols_3d, states_3d, rep_3d = simulate_schedule_ad(
                state0_egg, model_egg, sched_egg, non_linear_solver=solver_3d
            )
            t_3d_fwd_s = time.time() - t0_3d
            if rep_3d["Failure"] or len(states_3d) != expected_n_steps:
                raise RuntimeError(
                    "3D Egg reference simulation failed (Failure={}, len={}/{}).".format(
                        rep_3d["Failure"], len(states_3d), expected_n_steps
                    )
                )
            total_iters_3d, total_cuts_3d = _sum_solver_stats(rep_3d)
            err_w_3d, err_o_3d = _compute_mass_balance_errors(
                model_egg, state0_egg, states_3d, well_sols_3d, dt_arr
            )
            arrs_3d = _extract_well_arrays(well_sols_3d, n_wells)
            states_ref = states_3d
            _atomic_save_npz(
                traj_path,
                n_steps=np.array([expected_n_steps], dtype=np.intp),
                dt=dt_arr,
                well_names=np.array(well_names),
                well_signs=well_signs,
                qWs=arrs_3d["qWs"],
                qOs=arrs_3d["qOs"],
                bhp=arrs_3d["bhp"],
                well_status=arrs_3d["well_status"],
                well_type=arrs_3d["well_type"],
                t_3d_fwd_s=np.array([t_3d_fwd_s], dtype=np.float64),
                total_iters=np.array([total_iters_3d], dtype=np.intp),
                total_cuts=np.array([total_cuts_3d], dtype=np.intp),
                mass_balance_err_w=np.array([err_w_3d], dtype=np.float64),
                mass_balance_err_o=np.array([err_o_3d], dtype=np.float64),
            )
            print(
                "[Run 1 - 3D Egg Ref] Done in {:.2f} s | iters={}, cuts={}, mb_w={:.3e}, mb_o={:.3e}".format(
                    t_3d_fwd_s, total_iters_3d, total_cuts_3d, err_w_3d, err_o_3d
                ),
                flush=True,
            )

    # ------------------------------------------------------------------
    # Run 2: GPSNet Uncalibrated Baseline
    # ------------------------------------------------------------------
    print("[Run 2 - GPSNet Uncal] Starting {}-step uncalibrated GPSNet forward run...".format(expected_n_steps), flush=True)
    solver_uncal = NonLinearSolver()
    t0_uncal = time.time()
    well_sols_uncal, states_uncal, rep_uncal = simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, non_linear_solver=solver_uncal
    )
    t_gps_uncal_fwd_s = time.time() - t0_uncal
    if rep_uncal["Failure"] or len(states_uncal) != expected_n_steps:
        raise RuntimeError(
            "GPSNet uncalibrated forward run failed (Failure={}, len={}/{}).".format(
                rep_uncal["Failure"], len(states_uncal), expected_n_steps
            )
        )
    total_iters_uncal, total_cuts_uncal = _sum_solver_stats(rep_uncal)
    err_w_uncal, err_o_uncal = _compute_mass_balance_errors(
        setup.model, setup.state0, states_uncal, well_sols_uncal, dt_arr
    )
    arrs_uncal = _extract_well_arrays(well_sols_uncal, n_wells)

    def mismatch_fn(
        model: Any,
        states: Sequence[State],
        schedule: Any,
        observed: Sequence[Any],
        *,
        compute_partials: bool = False,
        t_step: Optional[int] = None,
        state: Optional[State] = None,
        from_states: bool = False,
    ) -> List[Any]:
        return match_observed_ow(
            model,
            states,
            schedule,
            observed,
            water_rate_weight=day / 150.0,
            oil_rate_weight=day / 150.0,
            bhp_weight=1.0 / (40.0 * barsa),
            compute_partials=compute_partials,
            t_step=t_step,
            state=state,
            from_states=from_states,
            match_only_producers=False,
        )

    misfit_terms0 = mismatch_fn(
        setup.model, states_uncal, setup.schedule, states_ref, compute_partials=False
    )
    misfit0 = float(np.sum([float(np.asarray(t).ravel()[0]) for t in misfit_terms0]))
    print(
        "[Run 2 - GPSNet Uncal] Done in {:.2f} s | iters={}, cuts={}, mb_w={:.3e}, mb_o={:.3e}, misfit0={:.6e}".format(
            t_gps_uncal_fwd_s, total_iters_uncal, total_cuts_uncal, err_w_uncal, err_o_uncal, misfit0
        ),
        flush=True,
    )

    # ------------------------------------------------------------------
    # Run 3: Discrete-Adjoint L-BFGS-B Calibration
    # ------------------------------------------------------------------
    cell_edge, cell_ix = gpsnet.get_mapping("cells")
    face_edge, face_ix = gpsnet.get_mapping("faces")
    params = add_parameter(
        None,
        setup,
        name="porevolume",
        scaling="linear",
        lumping=cell_edge,
        subset=cell_ix,
        relative_limits=(0.01, 5.0),
    )
    params = add_parameter(
        params,
        setup,
        name="conntrans",
        scaling="log",
        relative_limits=(0.001, 20.0),
    )
    params = add_parameter(
        params,
        setup,
        name="transmissibility",
        scaling="log",
        lumping=face_edge,
        subset=face_ix,
        relative_limits=(0.001, 100.0),
    )

    pinit = gpsnet.get_scaled_parameter_vector(setup, params, connscale=1.0)
    bounds = [(0.0, 1.0)] * int(pinit.size)

    resumed = False
    if args.resume and ckpt_path.exists():
        with open(str(ckpt_path), "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        p_start = np.array(ckpt["best_pvec"], dtype=np.float64)
        best_pvec = p_start.copy()
        best_misfit = float(ckpt["best_misfit"])
        eval_count = int(ckpt["eval_count"])
        iter_count = int(ckpt["iter_count"])
        prior_cal_s = float(ckpt["cumulative_cal_s"])
        history_rows: List[Dict[str, Any]] = list(ckpt.get("history_rows", []))
        resumed = True
        rem_maxiter = int(args.maxiter) - iter_count
        rem_maxfun = int(args.maxfun) - eval_count
        print(
            "[Run 3 - Calibration] Resuming from checkpoint: eval={}, iter={}, best_misfit={:.6e}, prior_cal_s={:.2f}, rem_maxiter={}, rem_maxfun={}".format(
                eval_count, iter_count, best_misfit, prior_cal_s, rem_maxiter, rem_maxfun
            ),
            flush=True,
        )
    else:
        p_start = pinit.copy()
        best_pvec = pinit.copy()
        best_misfit = float("inf")
        eval_count = 0
        iter_count = 0
        prior_cal_s = 0.0
        history_rows = []
        rem_maxiter = int(args.maxiter)
        rem_maxfun = int(args.maxfun)
        print(
            "[Run 3 - Calibration] Starting L-BFGS-B: n_params={}, maxiter={}, maxfun={}".format(
                int(pinit.size), rem_maxiter, rem_maxfun
            ),
            flush=True,
        )

    eval_cache: Dict[bytes, Tuple[float, float, float, int, float]] = {}
    t_cal_session0 = time.time()
    line_search_aborted = False
    termination_reason = ""

    state_cal_box: Dict[str, Any] = {
        "eval_count": eval_count,
        "iter_count": iter_count,
        "best_pvec": best_pvec,
        "best_misfit": best_misfit,
        "last_eval": None,
    }

    def _save_ckpt(cum_s: float) -> None:
        _atomic_write_json(
            ckpt_path,
            {
                "best_pvec": [float(v) for v in state_cal_box["best_pvec"]],
                "best_misfit": float(state_cal_box["best_misfit"]),
                "eval_count": int(state_cal_box["eval_count"]),
                "iter_count": int(state_cal_box["iter_count"]),
                "cumulative_cal_s": float(cum_s),
                "maxiter": int(args.maxiter),
                "maxfun": int(args.maxfun),
                "history_rows": history_rows,
            },
        )

    def obj_fn_wrapped(pvec: np.ndarray) -> Tuple[float, np.ndarray]:
        p_raw = np.asarray(pvec, dtype=np.float64).ravel().copy()
        p_clip = np.clip(p_raw, 0.0, 1.0)
        state_cal_box["eval_count"] += 1
        ev_idx = int(state_cal_box["eval_count"])
        t_ev0 = time.time()

        try:
            val, grad, _, _, _ = evaluate_match(
                p_clip,
                mismatch_fn,
                setup,
                params,
                states_ref,
                gradient="adjoint",
                enforce_bounds=True,
            )
        except RuntimeError as exc:
            dt_ev = time.time() - t_ev0
            print(
                "[eval {}] FAILED nonlinear convergence after {:.2f} s | p in [{:.4f}, {:.4f}], mean={:.4f} | error: {}".format(
                    ev_idx,
                    dt_ev,
                    float(np.min(p_clip)),
                    float(np.max(p_clip)),
                    float(np.mean(p_clip)),
                    str(exc),
                ),
                flush=True,
            )
            raise _LineSearchAbort(str(exc))

        dt_ev = time.time() - t_ev0
        cum_s = prior_cal_s + (time.time() - t_cal_session0)
        misfit = float(val)
        grad_arr = np.asarray(grad, dtype=np.float64).ravel()
        grad_l2 = float(np.linalg.norm(grad_arr))
        grad_linf = float(np.max(np.abs(grad_arr))) if grad_arr.size > 0 else 0.0

        rec = (misfit, grad_l2, grad_linf, ev_idx, cum_s)
        eval_cache[p_raw.tobytes()] = rec
        eval_cache[p_clip.tobytes()] = rec
        state_cal_box["last_eval"] = rec

        if misfit < state_cal_box["best_misfit"]:
            state_cal_box["best_misfit"] = misfit
            state_cal_box["best_pvec"] = p_clip.copy()

        if ev_idx == 1 and not any(r["record_type"] == "iter" for r in history_rows):
            diff0 = abs(misfit - misfit0)
            if diff0 > 1e-10 * max(1.0, abs(misfit0)):
                print(
                    "[warn] Eval #1 misfit ({:.6e}) differs from Run 2 misfit0 ({:.6e}) by {:.3e}".format(
                        misfit, misfit0, diff0
                    ),
                    flush=True,
                )
            history_rows.append(
                {
                    "record_type": "iter",
                    "eval_idx": ev_idx,
                    "iter_idx": 0,
                    "misfit": misfit,
                    "grad_l2": grad_l2,
                    "grad_linf": grad_linf,
                    "eval_dt_s": dt_ev,
                    "cumulative_cal_s": cum_s,
                }
            )

        history_rows.append(
            {
                "record_type": "eval",
                "eval_idx": ev_idx,
                "iter_idx": int(state_cal_box["iter_count"]),
                "misfit": misfit,
                "grad_l2": grad_l2,
                "grad_linf": grad_linf,
                "eval_dt_s": dt_ev,
                "cumulative_cal_s": cum_s,
            }
        )
        _write_calibration_history_csv(hist_csv_path, history_rows)
        _save_ckpt(cum_s)

        print(
            "[eval {:3d}] misfit={:.6e} |grad|_2={:.3e} |grad|_inf={:.3e} dt={:.2f}s cum={:.2f}s".format(
                ev_idx, misfit, grad_l2, grad_linf, dt_ev, cum_s
            ),
            flush=True,
        )
        return misfit, grad_arr

    def callback_fn(xk: np.ndarray) -> None:
        state_cal_box["iter_count"] += 1
        it_idx = int(state_cal_box["iter_count"])
        xk_raw = np.asarray(xk, dtype=np.float64).ravel()
        xk_clip = np.clip(xk_raw, 0.0, 1.0)
        cached = eval_cache.get(xk_raw.tobytes())
        if cached is None:
            cached = eval_cache.get(xk_clip.tobytes())
        if cached is None:
            cached = state_cal_box["last_eval"]

        cum_s = prior_cal_s + (time.time() - t_cal_session0)
        if cached is not None:
            misfit, grad_l2, grad_linf, ev_idx, _ = cached
        else:
            misfit = float(state_cal_box["best_misfit"])
            grad_l2 = float("nan")
            grad_linf = float("nan")
            ev_idx = int(state_cal_box["eval_count"])

        history_rows.append(
            {
                "record_type": "iter",
                "eval_idx": ev_idx,
                "iter_idx": it_idx,
                "misfit": misfit,
                "grad_l2": grad_l2,
                "grad_linf": grad_linf,
                "eval_dt_s": 0.0,
                "cumulative_cal_s": cum_s,
            }
        )
        _write_calibration_history_csv(hist_csv_path, history_rows)
        _save_ckpt(cum_s)
        print(
            "[iter {:3d}] eval={} misfit={:.6e} |grad|_2={:.3e} cum={:.2f}s".format(
                it_idx, ev_idx, misfit, grad_l2, cum_s
            ),
            flush=True,
        )

    if rem_maxiter > 0 and rem_maxfun > 0:
        try:
            res = minimize(
                obj_fn_wrapped,
                p_start,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                callback=callback_fn,
                options={
                    "maxiter": rem_maxiter,
                    "maxfun": rem_maxfun,
                    "ftol": 1e-12,
                    "gtol": 1e-6,
                },
            )
            msg = res.message.decode("utf-8", errors="replace") if isinstance(res.message, bytes) else str(res.message)
            termination_reason = "L-BFGS-B completed: {}".format(msg)
        except _LineSearchAbort as abort_exc:
            line_search_aborted = True
            termination_reason = "LineSearchAbort (fallback to best_pvec): {}".format(str(abort_exc))
            print("[Run 3 - Calibration] {}".format(termination_reason), flush=True)
    else:
        termination_reason = "Resumed budget already satisfied (maxiter={}, maxfun={})".format(
            args.maxiter, args.maxfun
        )
        print("[Run 3 - Calibration] {}".format(termination_reason), flush=True)

    t_cal_s = prior_cal_s + (time.time() - t_cal_session0)
    opt_pvec = state_cal_box["best_pvec"].copy()
    misfit_opt = float(state_cal_box["best_misfit"])
    if not np.isfinite(misfit_opt):
        misfit_opt = misfit0
        opt_pvec = pinit.copy()

    # ------------------------------------------------------------------
    # Run 4: Post-Calibration GPSNet Forward Verification
    # ------------------------------------------------------------------
    print("[Run 4 - GPSNet Cal] Running calibrated forward verification...", flush=True)
    setup_cal = setup.copy()
    offset = 0
    for p in params:
        chunk = opt_pvec[offset : offset + p.n_param]
        offset += p.n_param
        pval = p.unscale(chunk)
        p.set_parameter(setup_cal, pval)

    solver_cal = NonLinearSolver()
    t0_cal_fwd = time.time()
    well_sols_cal, states_cal, rep_cal = simulate_schedule_ad(
        setup_cal.state0, setup_cal.model, setup_cal.schedule, non_linear_solver=solver_cal
    )
    t_gps_cal_fwd_s = time.time() - t0_cal_fwd
    if rep_cal["Failure"] or len(states_cal) != expected_n_steps:
        raise RuntimeError(
            "GPSNet calibrated forward run failed (Failure={}, len={}/{}).".format(
                rep_cal["Failure"], len(states_cal), expected_n_steps
            )
        )
    total_iters_cal, total_cuts_cal = _sum_solver_stats(rep_cal)
    err_w_cal, err_o_cal = _compute_mass_balance_errors(
        setup_cal.model, setup_cal.state0, states_cal, well_sols_cal, dt_arr
    )
    arrs_cal = _extract_well_arrays(well_sols_cal, n_wells)

    misfit_terms_cal = mismatch_fn(
        setup_cal.model, states_cal, setup_cal.schedule, states_ref, compute_partials=False
    )
    misfit_cal_recomputed = float(
        np.sum([float(np.asarray(t).ravel()[0]) for t in misfit_terms_cal])
    )
    misfit_diff = abs(misfit_cal_recomputed - misfit_opt)
    if misfit_diff > 1e-10 * max(1.0, abs(misfit_opt)):
        print(
            "[warn] Recomputed calibrated misfit ({:.6e}) differs from best_misfit ({:.6e}) by {:.3e}".format(
                misfit_cal_recomputed, misfit_opt, misfit_diff
            ),
            flush=True,
        )
    rel_drop_pct = 100.0 * (misfit0 - misfit_opt) / max(misfit0, 1e-30)
    print(
        "[Run 4 - GPSNet Cal] Done in {:.2f} s | iters={}, cuts={}, mb_w={:.3e}, mb_o={:.3e}, misfit_opt={:.6e} (-{:.2f}%)".format(
            t_gps_cal_fwd_s, total_iters_cal, total_cuts_cal, err_w_cal, err_o_cal, misfit_opt, rel_drop_pct
        ),
        flush=True,
    )

    # Save full trajectories.npz (preserving 3D ref keys + adding uncal & cal)
    _atomic_save_npz(
        traj_path,
        n_steps=np.array([expected_n_steps], dtype=np.intp),
        dt=dt_arr,
        well_names=np.array(well_names),
        well_signs=well_signs,
        qWs=arrs_3d["qWs"],
        qOs=arrs_3d["qOs"],
        bhp=arrs_3d["bhp"],
        well_status=arrs_3d["well_status"],
        well_type=arrs_3d["well_type"],
        t_3d_fwd_s=np.array([t_3d_fwd_s], dtype=np.float64),
        total_iters=np.array([total_iters_3d], dtype=np.intp),
        total_cuts=np.array([total_cuts_3d], dtype=np.intp),
        mass_balance_err_w=np.array([err_w_3d], dtype=np.float64),
        mass_balance_err_o=np.array([err_o_3d], dtype=np.float64),
        qWs_uncal=arrs_uncal["qWs"],
        qOs_uncal=arrs_uncal["qOs"],
        bhp_uncal=arrs_uncal["bhp"],
        well_status_uncal=arrs_uncal["well_status"],
        well_type_uncal=arrs_uncal["well_type"],
        qWs_cal=arrs_cal["qWs"],
        qOs_cal=arrs_cal["qOs"],
        bhp_cal=arrs_cal["bhp"],
        well_status_cal=arrs_cal["well_status"],
        well_type_cal=arrs_cal["well_type"],
    )

    # ------------------------------------------------------------------
    # Extract Parameter Values & Bounds -> calibrated_parameters.csv
    # ------------------------------------------------------------------
    end_nodes = gpsnet.graph.end_nodes
    edge_labels = [
        "Edge_{:02d} ({}->{})".format(i, well_names[int(u)], well_names[int(v)])
        for i, (u, v) in enumerate(end_nodes)
    ]
    param_units = {
        "porevolume": "m3",
        "conntrans": "m3/(s*Pa)",
        "transmissibility": "m3/(s*Pa)",
    }

    param_rows: List[Dict[str, Any]] = []
    parameters_summary: Dict[str, Dict[str, Any]] = {}
    for p in params:
        init_vals = p.get_parameter(setup)
        cal_vals = p.get_parameter(setup_cal)
        mults = cal_vals / init_vals
        box_lo = np.broadcast_to(p.box_lims[:, 0], (p.n_param,)).astype(np.float64)
        box_hi = np.broadcast_to(p.box_lims[:, 1], (p.n_param,)).astype(np.float64)
        mult_lo = box_lo / init_vals
        mult_hi = box_hi / init_vals
        entities = well_names if p.name == "conntrans" else edge_labels
        unit_str = param_units.get(p.name, "SI")

        n_at_lo = 0
        n_at_hi = 0
        for idx in range(p.n_param):
            at_lo = bool(abs(cal_vals[idx] - box_lo[idx]) <= 1e-4 * max(abs(box_lo[idx]), 1e-30))
            at_hi = bool(abs(cal_vals[idx] - box_hi[idx]) <= 1e-4 * max(abs(box_hi[idx]), 1e-30))
            if at_lo:
                n_at_lo += 1
            if at_hi:
                n_at_hi += 1
            param_rows.append(
                {
                    "param_group": p.name,
                    "index": idx,
                    "entity": entities[idx],
                    "unit": unit_str,
                    "init_value": float(init_vals[idx]),
                    "cal_value": float(cal_vals[idx]),
                    "multiplier": float(mults[idx]),
                    "box_lo": float(box_lo[idx]),
                    "box_hi": float(box_hi[idx]),
                    "mult_lo": float(mult_lo[idx]),
                    "mult_hi": float(mult_hi[idx]),
                    "at_lower_bound": at_lo,
                    "at_upper_bound": at_hi,
                }
            )
        parameters_summary[p.name] = {
            "count": int(p.n_param),
            "unit": unit_str,
            "init_min": float(np.min(init_vals)),
            "init_max": float(np.max(init_vals)),
            "cal_min": float(np.min(cal_vals)),
            "cal_max": float(np.max(cal_vals)),
            "mult_min": float(np.min(mults)),
            "mult_max": float(np.max(mults)),
            "mult_mean": float(np.mean(mults)),
            "mult_median": float(np.median(mults)),
            "n_at_lower": n_at_lo,
            "n_at_upper": n_at_hi,
        }

    param_fieldnames = [
        "param_group",
        "index",
        "entity",
        "unit",
        "init_value",
        "cal_value",
        "multiplier",
        "box_lo",
        "box_hi",
        "mult_lo",
        "mult_hi",
        "at_lower_bound",
        "at_upper_bound",
    ]
    tmp_pcsv = param_csv_path.with_name(param_csv_path.name + ".tmp")
    with open(str(tmp_pcsv), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=param_fieldnames)
        writer.writeheader()
        for row in param_rows:
            writer.writerow(row)
    os.replace(str(tmp_pcsv), str(param_csv_path))

    # ------------------------------------------------------------------
    # Compute Metrics, Generate Plots, Core Hashes & Report
    # ------------------------------------------------------------------
    curves_ref = _build_derived_curves(arrs_3d, well_names, well_signs)
    curves_uncal = _build_derived_curves(arrs_uncal, well_names, well_signs)
    curves_cal = _build_derived_curves(arrs_cal, well_names, well_signs)

    def _evaluate_accuracy(curves_sim: Dict[str, Any]) -> Dict[str, Any]:
        field_res: Dict[str, Any] = {}
        for fkey, comp_cum in [
            ("FOPR", True),
            ("FWPR", True),
            ("FWCT", False),
            ("FWIR", True),
            ("mean_inj_bhp", False),
            ("mean_prod_bhp", False),
        ]:
            field_res[fkey] = _compute_series_metrics(
                curves_sim["field"][fkey],
                curves_ref["field"][fkey],
                dt_days,
                compute_cum=comp_cum,
            )

        well_res: Dict[str, Any] = {}
        for wname in well_names:
            w_ref = curves_ref["per_well"][wname]
            w_sim = curves_sim["per_well"][wname]
            w_sign = int(w_ref["sign"])
            if w_sign < 0:
                well_res[wname] = {
                    "qO": _compute_series_metrics(w_sim["qO"], w_ref["qO"], dt_days, compute_cum=True),
                    "qW": _compute_series_metrics(w_sim["qW"], w_ref["qW"], dt_days, compute_cum=True),
                    "WCT": _compute_series_metrics(w_sim["WCT"], w_ref["WCT"], dt_days, compute_cum=False),
                    "BHP": _compute_series_metrics(w_sim["BHP"], w_ref["BHP"], dt_days, compute_cum=False),
                }
            else:
                qo_m = _compute_series_metrics(w_sim["qO"], w_ref["qO"], dt_days, compute_cum=True)
                qo_m["cum_vol_rel_err_signed"] = None
                qo_m["cum_vol_rel_err_abs"] = None
                well_res[wname] = {
                    "qO": qo_m,
                    "qW": _compute_series_metrics(w_sim["qW"], w_ref["qW"], dt_days, compute_cum=True),
                    "WCT": _compute_series_metrics(w_sim["WCT"], w_ref["WCT"], dt_days, compute_cum=False),
                    "BHP": _compute_series_metrics(w_sim["BHP"], w_ref["BHP"], dt_days, compute_cum=False),
                }
        return {"field": field_res, "per_well": well_res}

    core_hashes = _compute_core_hashes(REPO_ROOT)
    core_all_match = all(v["match"] for v in core_hashes.values())

    plot_names = _generate_plots(
        plots_dir,
        t_days,
        curves_ref,
        curves_uncal,
        curves_cal,
        history_rows,
        param_rows,
    )

    metrics: Dict[str, Any] = {
        "meta": {
            "deck": str(args.deck),
            "n_steps": expected_n_steps,
            "total_days": float(np.sum(dt_days)),
            "nc": int(args.nc),
            "gpsnet_cells": int(gpsnet.model.G.cells.num),
            "n_edges": int(ntwrk.network.num_edges),
            "well_names": well_names,
            "prod_names": curves_ref["prod_names"],
            "inj_names": curves_ref["inj_names"],
            "used_cached_3d_ref": bool(used_cached_3d),
        },
        "runtime": {
            "t_3d_fwd_s": float(t_3d_fwd_s),
            "t_gps_uncal_fwd_s": float(t_gps_uncal_fwd_s),
            "t_gps_cal_fwd_s": float(t_gps_cal_fwd_s),
            "t_cal_s": float(t_cal_s),
            "speedup_uncal": float(t_3d_fwd_s / max(t_gps_uncal_fwd_s, 1e-12)),
            "speedup_cal": float(t_3d_fwd_s / max(t_gps_cal_fwd_s, 1e-12)),
            "amortization_runs": float(t_cal_s / max(t_3d_fwd_s, 1e-12)),
        },
        "calibration": {
            "n_params": int(pinit.size),
            "maxiter_budget": int(args.maxiter),
            "maxfun_budget": int(args.maxfun),
            "n_evals": int(state_cal_box["eval_count"]),
            "n_iters": int(state_cal_box["iter_count"]),
            "misfit_init": float(misfit0),
            "misfit_opt": float(misfit_opt),
            "misfit_cal_recomputed": float(misfit_cal_recomputed),
            "misfit_recompute_diff": float(misfit_diff),
            "rel_drop_pct": float(rel_drop_pct),
            "resumed": bool(resumed),
            "line_search_aborted": bool(line_search_aborted),
            "termination_reason": termination_reason,
        },
        "solver_stats": {
            "egg_3d": {
                "failure": False,
                "n_steps": expected_n_steps,
                "total_iters": total_iters_3d,
                "total_cuts": total_cuts_3d,
            },
            "gpsnet_uncal": {
                "failure": bool(rep_uncal["Failure"]),
                "n_steps": len(states_uncal),
                "total_iters": total_iters_uncal,
                "total_cuts": total_cuts_uncal,
            },
            "gpsnet_cal": {
                "failure": bool(rep_cal["Failure"]),
                "n_steps": len(states_cal),
                "total_iters": total_iters_cal,
                "total_cuts": total_cuts_cal,
            },
        },
        "mass_balance": {
            "egg_3d": {"water_rel_err": float(err_w_3d), "oil_rel_err": float(err_o_3d)},
            "gpsnet_uncal": {"water_rel_err": float(err_w_uncal), "oil_rel_err": float(err_o_uncal)},
            "gpsnet_cal": {"water_rel_err": float(err_w_cal), "oil_rel_err": float(err_o_cal)},
        },
        "diagnostics": {
            "egg_3d": {
                "crossflow_count": curves_ref["crossflow_count"],
                "crossflow_events_sample": curves_ref["crossflow_events_sample"],
                "inj_bhp_limit_hits": curves_ref["inj_bhp_limit_hits"],
            },
            "gpsnet_uncal": {
                "crossflow_count": curves_uncal["crossflow_count"],
                "crossflow_events_sample": curves_uncal["crossflow_events_sample"],
                "inj_bhp_limit_hits": curves_uncal["inj_bhp_limit_hits"],
            },
            "gpsnet_cal": {
                "crossflow_count": curves_cal["crossflow_count"],
                "crossflow_events_sample": curves_cal["crossflow_events_sample"],
                "inj_bhp_limit_hits": curves_cal["inj_bhp_limit_hits"],
            },
        },
        "accuracy": {
            "uncal": _evaluate_accuracy(curves_uncal),
            "cal": _evaluate_accuracy(curves_cal),
        },
        "parameters_summary": parameters_summary,
        "core_solver_verification": {
            "all_match": bool(core_all_match),
            "files": core_hashes,
        },
        "plots": plot_names,
    }

    _atomic_write_json(metrics_json_path, metrics)
    _generate_report(report_md_path, metrics, param_rows, history_rows, plot_names)
    print(
        "[Complete] Wrote REPORT.md, metrics.json, CSVs, trajectories.npz, and {} plots to {}".format(
            len(plot_names), output_dir
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
