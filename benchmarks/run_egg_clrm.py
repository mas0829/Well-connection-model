"""Closed-Loop Reservoir Management (CLRM) twin benchmark on the Egg model.

Couples online Subspace ES-MDA ensemble data assimilation (with GPSNet graph
localization and RTPS spread inflation) with receding-horizon Multi-RHS adjoint
MPC optimization on a held-out synthetic-truth Egg realization (default:
``PERM71_ECL``, index 70, strictly excluded from the 20-realization training
prior).

Compares closed-loop ``clrm_mpc`` against open-loop baselines
(``det_nominal``, ``robust_adjoint_cvar``, ``robust_enopt``, and optionally
``uniform_base``) under identical Egg control bounds (``0 <= q_inj <= 150 m3/d``,
``sum(q_inj) <= 636 m3/d``, ``bhp <= 420 bar``), Egg Classic economics, and
early breakthrough redline (``FWCT(t <= 1800 d) <= 0.85``).

Supports ``--truth-mode 3d`` (default, 18,553-cell 3D Egg twin) and
``--truth-mode gpsnet`` (fast surrogate twin for rapid verification).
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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pymrst.ad import NonLinearSolver, simulate_schedule_ad
from pymrst.ad.adjoint import SimulationSetup
from pymrst.core.state import State, WellSol
from pymrst.io import init_eclipse_problem_ad
from pymrst.opt import (
    ClosedLoopConfig,
    FastOilWaterAdapter,
    GeologicalEnsemble,
    InjectorRateControlSpec,
    MemberParameterTransform,
    WellObservationSpec,
    build_egg_3d_gpsnet_ensemble,
    fast_simulate_schedule_ad,
    npv_ow_offset,
    project_controls_feasible,
    run_closed_loop_mpc,
    step_production_metrics,
)
from pymrst.opt.ensemble import _apply_member_wi_to_schedule, _load_calibrated_egg_gpsnet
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

POLICY_LABELS: Dict[str, str] = {
    "uniform_base": "Uniform Base (79.5 m3/d)",
    "det_nominal": "Open-Loop Det Nominal",
    "robust_adjoint_cvar": "Open-Loop Robust CVaR",
    "robust_enopt": "Open-Loop Robust EnOpt",
    "clrm_mpc": "Closed-Loop MPC (ES-MDA)",
}

POLICY_COLORS: Dict[str, str] = {
    "uniform_base": "#495057",
    "det_nominal": "#E67700",
    "robust_adjoint_cvar": "#1C7ED6",
    "robust_enopt": "#7048E8",
    "clrm_mpc": "#2B8A3E",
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


def _states_to_arrays(states: Sequence[State]) -> Dict[str, np.ndarray]:
    qWs = np.array([[float(w.qWs) for w in st.well_sol] for st in states], dtype=np.float64)
    qOs = np.array([[float(w.qOs) for w in st.well_sol] for st in states], dtype=np.float64)
    bhp = np.array([[float(w.pressure) for w in st.well_sol] for st in states], dtype=np.float64)
    w_stat = np.array([[bool(w.status) for w in st.well_sol] for st in states], dtype=bool)
    w_type = np.array([[str(w.type) for w in st.well_sol] for st in states], dtype="U16")
    return {
        "qWs": qWs,
        "qOs": qOs,
        "bhp": bhp,
        "well_status": w_stat,
        "well_type": w_type,
    }


def _parse_cycle_periods(raw: str, n_ctrl: int) -> Tuple[int, ...]:
    parts = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not parts or parts[0] != 0:
        raise ValueError(f"--cycle-periods must start with 0, got {raw!r}.")
    for i, p in enumerate(parts):
        if p < 0 or p >= n_ctrl:
            raise ValueError(f"Cycle period {p} out of range [0, {n_ctrl - 1}].")
        if i > 0 and p <= parts[i - 1]:
            raise ValueError(f"--cycle-periods must be strictly increasing, got {raw!r}.")
    return tuple(parts)


def _parse_alphas(raw: Optional[str]) -> Optional[Tuple[float, ...]]:
    if raw is None or not str(raw).strip():
        return None
    parts = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not parts or any(a <= 0.0 for a in parts):
        raise ValueError(f"--alphas must be positive floats, got {raw!r}.")
    return tuple(parts)


def _find_truth_member(
    ensemble: GeologicalEnsemble,
    truth_id_or_index: str,
) -> Tuple[int, Any]:
    s_arg = str(truth_id_or_index).strip()
    for pos, m in enumerate(ensemble.members):
        if m.realization_id.upper() == s_arg.upper():
            return pos, m
    try:
        idx_int = int(s_arg)
        for pos, m in enumerate(ensemble.members):
            if int(m.index) == idx_int:
                return pos, m
    except ValueError:
        pass
    raise ValueError(f"Could not find truth realization {truth_id_or_index!r} in ensemble.")


def _load_openloop_schedules(
    phase2_dir: Path,
    phase1_dir: Path,
    ensemble: GeologicalEnsemble,
    spec: InjectorRateControlSpec,
) -> Dict[str, np.ndarray]:
    """Load open-loop reference schedules from Phase 2 (and fallback to Phase 1/base)."""
    u_base = project_controls_feasible(spec.u_from_schedule(ensemble.base_setup.schedule), spec)
    schedules: Dict[str, np.ndarray] = {"uniform_base": u_base}

    p2_sched = phase2_dir / "schedules.npz"
    if p2_sched.is_file():
        with np.load(str(p2_sched), allow_pickle=False) as d:
            for key_name, pol_name in (
                ("u_uniform_base", "uniform_base"),
                ("u_det_nominal", "det_nominal"),
                ("u_robust_adjoint_cvar", "robust_adjoint_cvar"),
                ("u_robust_enopt", "robust_enopt"),
            ):
                if key_name in d:
                    u_raw = np.asarray(d[key_name], dtype=np.float64).ravel()
                    if u_raw.size == spec.dim:
                        schedules[pol_name] = project_controls_feasible(u_raw, spec)

    if "det_nominal" not in schedules:
        p1_sched = phase1_dir / "schedules.npz"
        if p1_sched.is_file():
            with np.load(str(p1_sched), allow_pickle=False) as d:
                for k in ("u_case5", "u_case4", "u_case3a"):
                    if k in d:
                        u_raw = np.asarray(d[k], dtype=np.float64).ravel()
                        if u_raw.size == spec.dim:
                            schedules["det_nominal"] = project_controls_feasible(u_raw, spec)
                            break

    if "det_nominal" not in schedules:
        schedules["det_nominal"] = u_base.copy()
    if "robust_adjoint_cvar" not in schedules:
        schedules["robust_adjoint_cvar"] = schedules["det_nominal"].copy()
    if "robust_enopt" not in schedules:
        schedules["robust_enopt"] = schedules["robust_adjoint_cvar"].copy()

    return schedules


def _run_or_load_openloop_truth(
    pol: str,
    u_vec: np.ndarray,
    *,
    truth_mode: str,
    truth_id: str,
    truth_setup: SimulationSetup,
    spec: InjectorRateControlSpec,
    phase2_dir: Path,
    out_dir: Path,
    well_names: Sequence[str],
    well_signs: np.ndarray,
) -> Dict[str, Any]:
    """Run or load cached open-loop trajectory on the synthetic truth reservoir."""
    if truth_mode == "3d":
        local_cache = out_dir / f"cache_3d_{truth_id}_{pol}.npz"
        p2_cache = phase2_dir / f"cache_3d_{truth_id}_{pol}.npz"
        cache_to_load: Optional[Path] = None
        if local_cache.is_file():
            cache_to_load = local_cache
        elif p2_cache.is_file():
            shutil.copy2(str(p2_cache), str(local_cache))
            cache_to_load = local_cache

        if cache_to_load is not None:
            with np.load(str(cache_to_load), allow_pickle=False) as d:
                t_fwd = float(np.asarray(d["t_fwd_s"]).ravel()[0])
                failure = bool(int(np.asarray(d["failure"]).ravel()[0]))
                states = _reconstruct_states(
                    d["qWs"],
                    d["qOs"],
                    d["bhp"],
                    d["well_status"],
                    d["well_type"],
                    well_names,
                    well_signs,
                )
                print(
                    f"[Open-Loop 3D {pol}] Loaded cached trajectory from {cache_to_load.name} (t_3d={t_fwd:.1f}s)",
                    flush=True,
                )
                return {
                    "states": states,
                    "t_fwd_s": t_fwd,
                    "failure": failure,
                    "cached": True,
                }

        print(f"[Open-Loop 3D {pol}] Running 123-step 3D Egg simulation on {truth_id}...", flush=True)
        with gravity_context("reset", "on"):
            sched_run = spec.apply_to_3d_schedule(u_vec, truth_setup.schedule)
            solver = NonLinearSolver()
            t0 = time.time()
            ws_list, states, rep = simulate_schedule_ad(
                truth_setup.state0.copy(),
                truth_setup.model,
                sched_run,
                non_linear_solver=solver,
            )
            t_fwd = float(time.time() - t0)

        failure = bool(rep.get("Failure", False)) or (len(states) != int(sched_run.step.val.size))
        step_reps = rep.get("ControlstepReports", [])
        tot_its = int(sum(int(r.get("Iterations", 0)) for r in step_reps))
        tot_cuts = int(sum(int(r.get("TimestepCuts", 0)) for r in step_reps))
        arrs = _states_to_arrays(states)
        _atomic_save_npz(
            local_cache,
            t_fwd_s=np.array([t_fwd], dtype=np.float64),
            total_iters=np.array([tot_its], dtype=np.intp),
            total_cuts=np.array([tot_cuts], dtype=np.intp),
            failure=np.array([1 if failure else 0], dtype=np.intp),
            **arrs,
        )
        print(f"[Open-Loop 3D {pol}] Finished in {t_fwd:.1f}s (failure={failure})", flush=True)
        return {"states": states, "t_fwd_s": t_fwd, "failure": failure, "cached": False}

    # Fast GPSNet truth mode
    sched_run = spec.schedule_from_u(u_vec, template_schedule=truth_setup.schedule)
    w_base = truth_setup.schedule.control[0].W or []
    _apply_member_wi_to_schedule(sched_run, [np.asarray(w.WI, dtype=np.float64) for w in w_base])
    adp = FastOilWaterAdapter(truth_setup.model)
    t0 = time.time()
    _, states, rep = fast_simulate_schedule_ad(
        truth_setup.state0.copy(), truth_setup.model, sched_run, adapter=adp
    )
    t_fwd = float(time.time() - t0)
    failure = bool(rep.get("Failure", False)) or (len(states) != int(sched_run.step.val.size))
    return {"states": states, "t_fwd_s": t_fwd, "failure": failure, "cached": False}


def _summarize_policy_on_truth(
    pol: str,
    u_vec: np.ndarray,
    states: Sequence[State],
    truth_setup: SimulationSetup,
    spec: InjectorRateControlSpec,
    econ: Dict[str, float],
    *,
    truth_mode: str,
    truth_id: str,
    wct_redline: float,
    early_days: float,
    wall_time_s: float,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    sched_ref = (
        spec.apply_to_3d_schedule(u_vec, truth_setup.schedule)
        if truth_mode == "3d"
        else spec.schedule_from_u(u_vec, template_schedule=truth_setup.schedule)
    )
    met = step_production_metrics(
        states,
        sched_ref,
        oil_price=float(econ["oil_price"]),
        water_prod_cost=float(econ["water_prod_cost"]),
        water_inj_cost=float(econ["water_inj_cost"]),
        discount_factor=float(econ["discount_factor"]),
        early_window_days=float(early_days),
    )
    _, step_cfs = npv_ow_offset(
        states,
        sched_ref,
        time_offset=0.0,
        oil_price=float(econ["oil_price"]),
        water_prod_cost=float(econ["water_prod_cost"]),
        water_inj_cost=float(econ["water_inj_cost"]),
        discount_factor=float(econ["discount_factor"]),
        unit="m3",
        return_step_cashflows=True,
    )
    cum_npv_disc = np.cumsum(step_cfs)

    q_2d_m3d = spec.rates_from_u(u_vec) * day
    max_inj_rate = float(np.max(q_2d_m3d))
    min_inj_rate = float(np.min(q_2d_m3d))
    max_period_inj = float(np.max(np.sum(q_2d_m3d, axis=1)))
    inj_bhp_bar = np.asarray(met["bhp"], dtype=np.float64)[:, spec.inj_indices] / barsa
    max_bhp_bar = float(np.max(inj_bhp_bar)) if inj_bhp_bar.size > 0 else 0.0
    max_fwct_early = float(met["max_fwct_early"])

    wct_feasible = bool(max_fwct_early <= float(wct_redline) + 1e-3)
    bhp_feasible = bool(max_bhp_bar <= 420.0 + 1e-3)
    rate_feasible = bool(
        min_inj_rate >= -1e-6
        and max_inj_rate <= 150.0 + 1e-4
        and max_period_inj <= 636.0 + 1e-3
    )

    row = {
        "policy": pol,
        "label": POLICY_LABELS.get(pol, pol),
        "mode": "closed_loop" if pol == "clrm_mpc" else "open_loop",
        "truth_realization": truth_id,
        "truth_mode": truth_mode,
        "npv_disc_usd": float(met["npv_disc"]),
        "npv_undisc_usd": float(met["npv_undisc"]),
        "cum_oil_m3": float(met["cum_oil_m3"]),
        "cum_water_prod_m3": float(met["cum_water_prod_m3"]),
        "cum_water_inj_m3": float(met["cum_water_inj_m3"]),
        "max_fwct_early": max_fwct_early,
        "fwct_end": float(met["fwct_end"]),
        "max_inj_bhp_bar": max_bhp_bar,
        "max_inj_rate_m3d": max_inj_rate,
        "min_inj_rate_m3d": min_inj_rate,
        "max_period_inj_m3d": max_period_inj,
        "wct_feasible": wct_feasible,
        "bhp_feasible": bhp_feasible,
        "rate_feasible": rate_feasible,
        "all_feasible": bool(wct_feasible and bhp_feasible and rate_feasible),
        "wall_time_s": float(wall_time_s),
        "npv_gain_vs_det_usd": 0.0,
        "npv_gain_vs_det_pct": 0.0,
        "npv_gain_vs_cvar_usd": 0.0,
        "npv_gain_vs_cvar_pct": 0.0,
    }
    arrs = _states_to_arrays(states)
    traj = {
        "t_days": np.asarray(met["t_days"], dtype=np.float64),
        "qWs": arrs["qWs"],
        "qOs": arrs["qOs"],
        "bhp": arrs["bhp"],
        "fwct": np.asarray(met["FWCT"], dtype=np.float64),
        "oil_rate_m3d": np.asarray(met["FOPR"], dtype=np.float64),
        "water_rate_m3d": np.asarray(met["FWPR"], dtype=np.float64),
        "cum_npv_disc_usd": np.asarray(cum_npv_disc, dtype=np.float64),
        "step_cashflow_disc_usd": np.asarray(step_cfs, dtype=np.float64),
    }
    return row, traj


def _generate_plots(
    plots_dir: Path,
    policy_order: Sequence[str],
    policy_rows: Dict[str, Dict[str, Any]],
    trajs: Dict[str, Dict[str, np.ndarray]],
    cycle_rows: Sequence[Dict[str, Any]],
    assim_rows: Sequence[Dict[str, Any]],
    schedules_u: Dict[str, np.ndarray],
    spec: InjectorRateControlSpec,
    truth_id: str,
    truth_mode: str,
    wct_redline: float,
    early_days: float,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []
    t_days = trajs["clrm_mpc"]["t_days"]

    # 1. CLRM vs Open-Loop Realized NPV Bar & Cumulative Discounted NPV Curve
    fig, (ax_bar, ax_cum) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    xs = np.arange(len(policy_order))
    npv_vals = [policy_rows[p]["npv_disc_usd"] / 1e6 for p in policy_order]
    cols = [POLICY_COLORS.get(p, "#333333") for p in policy_order]
    labels_short = [
        POLICY_LABELS.get(p, p).replace("Open-Loop ", "OL ").replace("Closed-Loop ", "CL ")
        for p in policy_order
    ]
    bars = ax_bar.bar(xs, npv_vals, color=cols, alpha=0.88, edgecolor="#222222")
    for br, val, pol in zip(bars, npv_vals, policy_order):
        ax_bar.text(
            br.get_x() + br.get_width() / 2.0,
            val + 0.35,
            f"${val:.2f}M",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if pol == "clrm_mpc" else "normal",
        )
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels(labels_short, fontsize=8.0, rotation=12)
    ax_bar.set_ylabel("Realized Discounted NPV [M USD]")
    ax_bar.set_ylim(0.0, max(npv_vals) * 1.15)
    ax_bar.set_title(f"Realized NPV on Held-Out {truth_id} ({truth_mode.upper()})", fontsize=10.5)
    ax_bar.grid(True, axis="y", alpha=0.3)

    for pol in policy_order:
        lw = 2.6 if pol == "clrm_mpc" else 1.8
        ls = "-" if pol in ("clrm_mpc", "robust_adjoint_cvar") else ("-." if pol == "det_nominal" else "--")
        ax_cum.plot(
            t_days,
            trajs[pol]["cum_npv_disc_usd"] / 1e6,
            color=POLICY_COLORS.get(pol, "#333333"),
            linewidth=lw,
            linestyle=ls,
            label=POLICY_LABELS.get(pol, pol),
        )
    for cr in cycle_rows:
        if cr["assimilated"]:
            ax_cum.axvline(float(cr["t_end_days"]), color="#868E96", linestyle=":", linewidth=1.0, alpha=0.8)
    ax_cum.set_xlabel("Time [days]")
    ax_cum.set_ylabel("Cumulative Discounted NPV [M USD]")
    ax_cum.set_title("Cumulative Cashflow Trajectory (Dotted = MPC Re-Opt)", fontsize=10.5)
    ax_cum.grid(True, alpha=0.3)
    ax_cum.legend(loc="lower right", fontsize=7.8)

    fig.suptitle(f"Closed-Loop Reservoir Management vs Open-Loop Baselines ({truth_id})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = plots_dir / "01_clrm_vs_openloop_npv_and_cashflow.png"
    fig.savefig(str(p1), dpi=180)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Field Oil/Water Rates & FWCT Redline Compliance
    fig, (ax_oil, ax_wct) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    for pol in policy_order:
        lw = 2.6 if pol == "clrm_mpc" else 1.7
        ls = "-" if pol in ("clrm_mpc", "robust_adjoint_cvar") else ("-." if pol == "det_nominal" else "--")
        col = POLICY_COLORS.get(pol, "#333333")
        ax_oil.plot(t_days, trajs[pol]["oil_rate_m3d"], color=col, linewidth=lw, linestyle=ls, label=POLICY_LABELS.get(pol, pol))
        ax_wct.plot(t_days, trajs[pol]["fwct"], color=col, linewidth=lw, linestyle=ls, label=POLICY_LABELS.get(pol, pol))

    for cr in cycle_rows:
        if cr["assimilated"]:
            ax_oil.axvline(float(cr["t_end_days"]), color="#868E96", linestyle=":", linewidth=1.0, alpha=0.8)
            ax_wct.axvline(float(cr["t_end_days"]), color="#868E96", linestyle=":", linewidth=1.0, alpha=0.8)

    ax_oil.set_xlabel("Time [days]")
    ax_oil.set_ylabel("Field Oil Production Rate [m3/day]")
    ax_oil.set_title("Field Oil Production Rate Trajectory", fontsize=10.5)
    ax_oil.grid(True, alpha=0.3)
    ax_oil.legend(loc="upper right", fontsize=7.6)

    ax_wct.axvspan(0.0, float(early_days), color="#FFF3BF", alpha=0.35, label="Early Window (<=1800d)")
    ax_wct.plot(
        [0.0, float(early_days)],
        [float(wct_redline), float(wct_redline)],
        color="#C92A2A",
        linestyle="--",
        linewidth=1.8,
        label=f"Redline ({wct_redline:.2f})",
    )
    ax_wct.set_xlabel("Time [days]")
    ax_wct.set_ylabel("Field Water Cut (FWCT) [frac]")
    ax_wct.set_ylim(-0.02, 1.02)
    ax_wct.set_title("Field Water-Cut Evolution & Early Breakthrough Redline", fontsize=10.5)
    ax_wct.grid(True, alpha=0.3)
    ax_wct.legend(loc="lower right", fontsize=7.6)

    fig.suptitle(f"Production Dynamics & Safety Redline Compliance ({truth_id})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = plots_dir / "02_field_rates_and_wct_redline.png"
    fig.savefig(str(p2), dpi=180)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Assimilation Mismatch Reduction & Parameter Spread across ES-MDA Iterations
    fig, (ax_mf, ax_sp) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    assim_cycles = [cr for cr in cycle_rows if cr["assimilated"]]
    if assim_cycles:
        cyc_x = np.arange(len(assim_cycles))
        x_lbls = [f"C{cr['cycle']}\n(t={cr['t_end_days']:.0f}d)" for cr in assim_cycles]
        mf_prior = [float(cr["misfit_prior_mean"]) for cr in assim_cycles]
        mf_post = [float(cr["misfit_post_mean"]) for cr in assim_cycles]
        w = 0.34
        b1 = ax_mf.bar(cyc_x - w / 2.0, mf_prior, width=w, color="#E67700", alpha=0.85, edgecolor="#222222", label="Prior Ensemble")
        b2 = ax_mf.bar(cyc_x + w / 2.0, mf_post, width=w, color="#2B8A3E", alpha=0.88, edgecolor="#222222", label="Assimilated Posterior")
        for br, val in zip(b1, mf_prior):
            ax_mf.text(br.get_x() + br.get_width() / 2.0, val * 1.02, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
        for br, val in zip(b2, mf_post):
            ax_mf.text(br.get_x() + br.get_width() / 2.0, val * 1.02, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax_mf.set_xticks(cyc_x)
        ax_mf.set_xticklabels(x_lbls, fontsize=8.2)
        ax_mf.set_ylabel("Normalized Data Mismatch (MSE)")
        ax_mf.set_title("Historical Data Mismatch: Prior vs Post ES-MDA", fontsize=10.5)
        ax_mf.grid(True, axis="y", alpha=0.3)
        ax_mf.legend(loc="upper right", fontsize=8.0)

        # Iteration-level spread & misfit trajectory
        by_cyc: Dict[int, List[Dict[str, Any]]] = {}
        for r in assim_rows:
            by_cyc.setdefault(int(r["cycle"]), []).append(r)
        cyc_colors = ["#1C7ED6", "#2B8A3E", "#7048E8", "#E67700", "#C92A2A"]
        for k_idx, (cid, rows_c) in enumerate(sorted(by_cyc.items())):
            iters = [int(r["iter"]) + 1 for r in rows_c]
            spreads = [float(r["param_spread"]) for r in rows_c]
            col = cyc_colors[k_idx % len(cyc_colors)]
            t_d = float(rows_c[0]["t_end_days"])
            ax_sp.plot(iters, spreads, "-o", linewidth=1.9, markersize=4.5, color=col, label=f"Cycle {cid} (t={t_d:.0f}d)")
        if assim_cycles:
            ax_sp.axhline(float(assim_cycles[0]["param_spread_prior"]), color="#495057", linestyle="--", linewidth=1.3, label="Prior Spread")
        ax_sp.set_xlabel("ES-MDA Assimilation Iteration")
        ax_sp.set_ylabel("Mean Log-Parameter Std")
        ax_sp.set_title("Ensemble Parameter Spread Across ES-MDA Iterations", fontsize=10.5)
        ax_sp.grid(True, alpha=0.3)
        ax_sp.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(f"Online Subspace ES-MDA Data Assimilation Diagnostics ({truth_id})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p3 = plots_dir / "03_assimilation_mismatch_and_param_spread.png"
    fig.savefig(str(p3), dpi=180)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Out-of-Sample Forward Prediction Improvement on Unseen Cycle Windows
    fig, (ax_pred, ax_mpc) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    xs_c = np.arange(len(cycle_rows))
    lbls_c = [f"C{cr['cycle']}\n({cr['t_start_days']:.0f}-{cr['t_end_days']:.0f}d)" for cr in cycle_rows]
    pe_prior = [float(cr["pred_err_prior_cycle"]) for cr in cycle_rows]
    pe_assim = [float(cr["pred_err_assimilated_cycle"]) for cr in cycle_rows]
    w = 0.34
    bp1 = ax_pred.bar(xs_c - w / 2.0, pe_prior, width=w, color="#E67700", alpha=0.85, edgecolor="#222222", label="Prior Ensemble Forecast")
    bp2 = ax_pred.bar(xs_c + w / 2.0, pe_assim, width=w, color="#1C7ED6", alpha=0.88, edgecolor="#222222", label="Assimilated Ensemble Forecast")
    for br, val in zip(bp1, pe_prior):
        ax_pred.text(br.get_x() + br.get_width() / 2.0, val * 1.02, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)
    for br, val in zip(bp2, pe_assim):
        ax_pred.text(br.get_x() + br.get_width() / 2.0, val * 1.02, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax_pred.set_xticks(xs_c)
    ax_pred.set_xticklabels(lbls_c, fontsize=7.8)
    ax_pred.set_ylabel("Unseen-Cycle Prediction Mismatch (MSE)")
    ax_pred.set_title("Out-of-Sample Forward Prediction Error per Cycle", fontsize=10.5)
    ax_pred.grid(True, axis="y", alpha=0.3)
    ax_pred.legend(loc="upper right", fontsize=7.8)

    if assim_cycles:
        cx_a = np.arange(len(assim_cycles))
        ax_lbls = [f"t={cr['t_end_days']:.0f}d" for cr in assim_cycles]
        mean_npvs = [float(cr["mpc_mean_npv"]) / 1e6 for cr in assim_cycles]
        cvar_npvs = [float(cr["mpc_cvar_npv"]) / 1e6 for cr in assim_cycles]
        ax_mpc.plot(cx_a, mean_npvs, "-o", color="#2B8A3E", linewidth=2.0, label="Remaining Ensemble Mean NPV")
        ax_mpc.plot(cx_a, cvar_npvs, "-s", color="#1C7ED6", linewidth=2.0, label="Remaining Ensemble CVaR NPV")
        ax_mpc.set_xticks(cx_a)
        ax_mpc.set_xticklabels(ax_lbls, fontsize=8.2)
        ax_mpc.set_ylabel("Remaining-Horizon Discounted NPV [M USD]")
        ax_mpc.set_title("Receding-Horizon MPC Expected & CVaR NPV", fontsize=10.5)
        ax_mpc.grid(True, alpha=0.3)
        ax_mpc.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(f"Out-of-Sample Forecast Improvement & Receding-Horizon Value ({truth_id})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p4 = plots_dir / "04_forward_prediction_improvement.png"
    fig.savefig(str(p4), dpi=180)
    plt.close(fig)
    generated.append(p4.name)

    # 5. Adaptive CLRM Injector Schedule vs Open-Loop Robust CVaR & Adaptation Delta
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    q_cvar = spec.rates_from_u(schedules_u["robust_adjoint_cvar"]) * day
    q_clrm = spec.rates_from_u(schedules_u["clrm_mpc"]) * day
    q_diff = q_clrm - q_cvar

    panels = [
        (axes[0], q_cvar, "Open-Loop Robust CVaR [m3/d]", "YlGnBu", 0.0, 150.0),
        (axes[1], q_clrm, "Closed-Loop MPC (CLRM) [m3/d]", "YlGnBu", 0.0, 150.0),
        (axes[2], q_diff, "CLRM Adaptation Delta (CLRM - CVaR)", "RdBu_r", -80.0, 80.0),
    ]
    for ax, mat, title, cmap, vmin, vmax in panels:
        im = ax.imshow(mat.T, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10.0)
        ax.set_yticks(np.arange(spec.n_inj))
        ax.set_yticklabels(spec.inj_names, fontsize=8.0)
        ax.set_xticks(np.arange(spec.n_ctrl))
        ax.set_xticklabels([f"P{k + 1}" for k in range(spec.n_ctrl)], fontsize=7.5)
        for ii in range(spec.n_inj):
            for kk in range(spec.n_ctrl):
                val = mat[kk, ii]
                if cmap == "RdBu_r":
                    tcol = "white" if abs(val) > 45.0 else "#111111"
                    txt = f"{val:+.0f}"
                else:
                    tcol = "white" if val > 95.0 else "#111111"
                    txt = f"{val:.0f}"
                ax.text(kk, ii, txt, ha="center", va="center", color=tcol, fontsize=6.4)
        fig.colorbar(im, ax=ax, shrink=0.86, pad=0.03)

    fig.suptitle(f"Closed-Loop Control Schedule Adaptation on {truth_id} (12 x 300-day Periods)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p5 = plots_dir / "05_clrm_adaptive_injector_schedules.png"
    fig.savefig(str(p5), dpi=180)
    plt.close(fig)
    generated.append(p5.name)

    return generated


def _write_report(
    report_path: Path,
    meta: Dict[str, Any],
    obs_meta: Dict[str, Any],
    assim_summary: Dict[str, Any],
    cycle_rows: Sequence[Dict[str, Any]],
    policy_order: Sequence[str],
    policy_rows: Dict[str, Dict[str, Any]],
    core_hashes: Dict[str, Dict[str, Any]],
    plot_names: Sequence[str],
) -> None:
    clrm = policy_rows["clrm_mpc"]
    det = policy_rows["det_nominal"]
    cvar = policy_rows["robust_adjoint_cvar"]
    enopt = policy_rows["robust_enopt"]

    lines: List[str] = []
    lines.append("# Egg Model Online Closed-Loop Reservoir Management (CLRM) Report")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(
        f"- **Held-Out Twin Truth**: `{meta['truth_realization']}` (ensemble index `{meta['truth_index']}`, "
        f"split=`{meta['truth_split']}`, `truth_in_train={meta['truth_in_train']}`, simulation mode=`{meta['truth_mode']}`)."
    )
    lines.append(
        f"- **Closed-Loop Architecture**: `20`-member GPSNet prior ensemble (`source={meta['ensemble_source']}`), "
        f"`{assim_summary['n_assim_cycles']}` online Subspace ES-MDA assimilation + Multi-RHS adjoint MPC cycles "
        f"at `cycle_periods={meta['cycle_periods']}` (`n_mda={meta['n_mda']}`, `rtps_alpha={meta['rtps_alpha']:.2f}`, "
        f"`use_localization={meta['use_localization']}`, `risk_aversion={meta['risk_aversion']:.2f}`)."
    )
    lines.append(
        f"- **Realized NPV Comparison**: `clrm_mpc` achieves `${clrm['npv_disc_usd']/1e6:.3f}M` "
        f"(vs `det_nominal` `${det['npv_disc_usd']/1e6:.3f}M` [{clrm['npv_gain_vs_det_pct']:+.2f}%], "
        f"`robust_adjoint_cvar` `${cvar['npv_disc_usd']/1e6:.3f}M` [{clrm['npv_gain_vs_cvar_pct']:+.2f}%], "
        f"`robust_enopt` `${enopt['npv_disc_usd']/1e6:.3f}M`)."
    )
    lines.append(
        f"- **Assimilation & Out-of-Sample Forecast Skill**: Mean data mismatch dropped from "
        f"`{assim_summary['initial_misfit_prior_mean']:.3f}` to `{assim_summary['final_misfit_post_mean']:.3f}`, "
        f"and post-assimilation out-of-sample unseen-cycle prediction error dropped by "
        f"`{assim_summary['pred_err_reduction_pct_post_assim']:.2f}%` "
        f"(`{assim_summary['mean_pred_err_prior_post_assim']:.3f}` -> `{assim_summary['mean_pred_err_assimilated_post_assim']:.3f}`)."
    )
    lines.append(
        f"- **Constraint & Safety Compliance**: `max_fwct_early={clrm['max_fwct_early']:.4f} <= {meta['wcut_redline']:.2f}`, "
        f"`max_inj_bhp_bar={clrm['max_inj_bhp_bar']:.2f} <= 420.00 bar`, "
        f"`max_period_inj_m3d={clrm['max_period_inj_m3d']:.2f} <= 636.00 m3/d`, "
        f"`all_feasible={clrm['all_feasible']}`."
    )
    lines.append(f"- **Runtime & Core Integrity**: CLRM wall-clock time `{meta['clrm_wall_time_s']:.1f}s` | All 10 SHA-256 core files match: `{meta['core_hashes_all_match']}`.")
    lines.append("")

    lines.append("## 2. Experimental Setup & Core Integrity")
    lines.append("")
    lines.append(
        f"- **Deck & Permeability Set**: `{meta['deck']}` (`123` steps / `3,600` days; `12 x 300 d` periods; `8` injectors `[0, 150] m3/d`, `sum <= 636 m3/d`; producers fixed at `395 bar`)."
    )
    lines.append(
        f"- **Economics**: `oil_price=$126/m3`, `water_prod_cost=$19/m3`, `water_inj_cost=$6/m3`, `discount_factor=0.10/yr`."
    )
    lines.append(
        f"- **Synthetic Observations**: Channels `{obs_meta['channels']}`, `step_stride={obs_meta['step_stride']}`, "
        f"`sigma_qo={obs_meta['sigma_qo_m3d']} m3/d` (+`{100*obs_meta['rel_sigma_qo']:.1f}%`), "
        f"`sigma_qw={obs_meta['sigma_qw_m3d']} m3/d` (+`{100*obs_meta['rel_sigma_qw']:.1f}%`), "
        f"`sigma_bhp={obs_meta['sigma_bhp_bar']} bar`, total cumulative scalar observations `n_obs_cum={obs_meta['n_obs_cum']}`."
    )
    lines.append("")

    lines.append("## 3. Cycle-by-Cycle Assimilation & Prediction Diagnostics")
    lines.append("")
    lines.append(
        "| Cycle | Periods | Time [d] | Obs (Cycle / Cum) | Prior Forecast Err | Assim Forecast Err | Forecast Delta | Prior Misfit | Post Misfit | Spread (Prior -> Post) | MPC Mean NPV [M USD] | MPC Feas | MPC Time [s] |"
    )
    lines.append(
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for cr in cycle_rows:
        p_rng = f"P{cr['p_start']}..P{cr['p_end'] - 1}"
        t_rng = f"{cr['t_start_days']:.0f}..{cr['t_end_days']:.0f}"
        obs_str = f"{cr['n_obs_cycle']} / {cr['n_obs_cum']}"
        delta_str = f"{cr['pred_err_reduction_pct']:+.1f}%" if cr["cycle"] > 0 else "0.0% (base)"
        if cr["assimilated"]:
            mf_pr = f"{cr['misfit_prior_mean']:.3f}"
            mf_po = f"{cr['misfit_post_mean']:.3f}"
            sp_str = f"{cr['param_spread_prior']:.3f} -> {cr['param_spread_post']:.3f}"
            mpc_npv = f"${cr['mpc_mean_npv']/1e6:.3f}M"
            mpc_feas = str(cr["mpc_feasible"])
            mpc_t = f"{cr['mpc_wall_time_s']:.1f}"
        else:
            mf_pr = "-"
            mf_po = "-"
            sp_str = "-"
            mpc_npv = "-"
            mpc_feas = "-"
            mpc_t = "-"
        lines.append(
            f"| {cr['cycle']} | {p_rng} | {t_rng} | {obs_str} | {cr['pred_err_prior_cycle']:.3f} | "
            f"{cr['pred_err_assimilated_cycle']:.3f} | {delta_str} | {mf_pr} | {mf_po} | {sp_str} | {mpc_npv} | {mpc_feas} | {mpc_t} |"
        )
    lines.append("")
    lines.append(f"![Assimilation Mismatch and Spread](plots/{plot_names[2]})")
    lines.append(f"![Forward Prediction Improvement](plots/{plot_names[3]})")
    lines.append("")

    lines.append("## 4. Closed-Loop vs Open-Loop Performance on Held-Out 3D Egg")
    lines.append("")
    lines.append(
        "| Policy | Mode | Disc NPV [M USD] | Undisc NPV [M USD] | Cum Oil [m3] | Cum Water Prod [m3] | Max FWCT (<=1800d) | FWCT @ 3600d | Max Inj BHP [bar] | Max Period Inj [m3/d] | Feasible | vs Det Nominal |"
    )
    lines.append(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for pol in policy_order:
        r = policy_rows[pol]
        lines.append(
            "| {} | {} | ${:.3f}M | ${:.3f}M | {:,.0f} | {:,.0f} | {:.4f} | {:.4f} | {:.2f} | {:.2f} | {} | {:+.2f}% |".format(
                r["label"],
                r["mode"],
                r["npv_disc_usd"] / 1e6,
                r["npv_undisc_usd"] / 1e6,
                r["cum_oil_m3"],
                r["cum_water_prod_m3"],
                r["max_fwct_early"],
                r["fwct_end"],
                r["max_inj_bhp_bar"],
                r["max_period_inj_m3d"],
                r["all_feasible"],
                r["npv_gain_vs_det_pct"],
            )
        )
    lines.append("")
    lines.append(f"![CLRM vs Open-Loop NPV and Cashflow](plots/{plot_names[0]})")
    lines.append(f"![Field Rates and WCT Redline](plots/{plot_names[1]})")
    lines.append("")

    lines.append("## 5. Control Schedule Adaptation")
    lines.append("")
    assim_days_str = ", ".join(f"{cr['t_end_days']:.0f}" for cr in cycle_rows if cr["assimilated"]) or "none"
    lines.append(
        f"Closed-loop MPC starts Period 0 from the risk-averse open-loop prior (`robust_adjoint_cvar`) and re-optimizes remaining-horizon injector rates at `t = {assim_days_str} d` as ES-MDA assimilates true well rates and injector BHPs."
    )
    lines.append("")
    lines.append(f"![CLRM Adaptive Injector Schedules](plots/{plot_names[4]})")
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

    lines.append("## 7. Generated Plots")
    lines.append("")
    for pname in plot_names:
        lines.append(f"- `plots/{pname}`")
    lines.append("")

    _atomic_write_text(report_path, "\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Online Closed-Loop Reservoir Management (CLRM) twin benchmark on the Egg model"
    )
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK)
    parser.add_argument("--perm-dir", type=Path, default=DEFAULT_PERM_DIR)
    parser.add_argument("--cal-dir", type=Path, default=REPO_ROOT / "reports" / "egg_gpsnet_123")
    parser.add_argument("--phase1-dir", type=Path, default=REPO_ROOT / "reports" / "egg_npv_opt_123")
    parser.add_argument("--phase2-dir", type=Path, default=REPO_ROOT / "reports" / "egg_robust_opt_123")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "reports" / "egg_clrm_123")
    parser.add_argument("--truth-realization", type=str, default="PERM71_ECL")
    parser.add_argument("--truth-mode", type=str, choices=("3d", "gpsnet"), default="3d")
    parser.add_argument("--cycle-periods", type=str, default="0,1,3,6,9")
    parser.add_argument("--n-mda", type=int, default=4)
    parser.add_argument("--alphas", type=str, default="12.0,8.0,6.0,4.0")
    parser.add_argument("--rtps-alpha", type=float, default=0.10)
    parser.add_argument("--min-std-floor", type=float, default=0.02)
    parser.add_argument("--no-localization", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--risk-aversion", type=float, default=0.25)
    parser.add_argument("--wcut-redline", type=float, default=0.85)
    parser.add_argument("--wct-safety-buffer", type=float, default=0.01)
    parser.add_argument("--early-days", type=float, default=1800.0)
    parser.add_argument("--discount", type=float, default=0.10)
    parser.add_argument("--n-ctrl", type=int, default=12)
    parser.add_argument("--smooth-weight", type=float, default=1e-3)
    parser.add_argument("--mpc-optimizer", type=str, choices=("adjoint_ks", "enopt"), default="adjoint_ks")
    parser.add_argument("--mpc-max-it", type=int, default=6)
    parser.add_argument("--step-stride", type=int, default=10)
    parser.add_argument("--sigma-qo", type=float, default=12.0)
    parser.add_argument("--sigma-qw", type=float, default=12.0)
    parser.add_argument("--sigma-bhp", type=float, default=5.0)
    parser.add_argument("--rel-sigma-qo", type=float, default=0.06)
    parser.add_argument("--rel-sigma-qw", type=float, default=0.06)
    parser.add_argument("--obs-seed", type=int, default=123)
    parser.add_argument("--assim-seed", type=int, default=456)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--include-uniform-3d", action="store_true")
    parser.add_argument("--n-train", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=80)
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    t_bench_start = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    cal_csv = Path(args.cal_dir) / "calibrated_parameters.csv"
    ens_cache_path = Path(args.phase2_dir) / "ensemble_cache.npz"
    if not ens_cache_path.is_file():
        ens_cache_path = out_dir / "ensemble_cache.npz"

    econ: Dict[str, float] = {
        "oil_price": 126.0,
        "water_prod_cost": 19.0,
        "water_inj_cost": 6.0,
        "discount_factor": float(args.discount),
    }

    print("[CLRM] Loading calibrated Egg GPSNet & geological ensemble...", flush=True)
    gpsnet, _, _, _, _, _ = _load_calibrated_egg_gpsnet(Path(args.deck), cal_csv, nc_per_edge=10)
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
        force_rebuild=False,
    )

    truth_pos, truth_member = _find_truth_member(ensemble, args.truth_realization)
    truth_id = str(truth_member.realization_id)
    train_set = set(int(i) for i in ensemble.train_indices)
    test_set = set(int(i) for i in ensemble.test_indices)
    truth_in_train = bool(truth_pos in train_set)
    truth_split = "train" if truth_pos in train_set else ("test" if truth_pos in test_set else "unused")
    if truth_in_train:
        raise ValueError(
            f"Truth realization {truth_id!r} (pos={truth_pos}) is inside train_indices; "
            "held-out twin validation requires a non-training realization!"
        )

    print(
        f"[CLRM] Truth={truth_id} (index={truth_member.index}, split={truth_split}, mode={args.truth_mode}) | "
        f"Prior train N={ensemble.train_indices.size}",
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
    cycle_periods = _parse_cycle_periods(args.cycle_periods, spec.n_ctrl)
    alphas_cfg = _parse_alphas(args.alphas)
    n_mda_cfg = len(alphas_cfg) if alphas_cfg is not None else int(args.n_mda)
    transform = MemberParameterTransform(ensemble.base_setup, gpsnet=gpsnet)
    obs_spec = WellObservationSpec(
        channels=("prod_qo", "prod_qw", "inj_bhp"),
        sigma_qo_m3d=float(args.sigma_qo),
        sigma_qw_m3d=float(args.sigma_qw),
        sigma_bhp_bar=float(args.sigma_bhp),
        rel_sigma_qo=float(args.rel_sigma_qo),
        rel_sigma_qw=float(args.rel_sigma_qw),
        step_stride=max(1, int(args.step_stride)),
    )

    # Prior-only ensemble (strictly the 20 training realizations, zero truth leakage)
    prior_members = [ensemble.members[int(i)] for i in ensemble.train_indices]
    prior_ensemble = GeologicalEnsemble(
        base_setup=ensemble.base_setup.copy(),
        members=prior_members,
        train_indices=np.arange(len(prior_members), dtype=np.intp),
        test_indices=np.empty(0, dtype=np.intp),
        source=str(ensemble.source),
        metadata=dict(ensemble.metadata),
    )

    # Setup synthetic truth reservoir
    truth_sim_fn: Optional[Callable[[State, Any], Tuple[List[State], Dict[str, Any]]]] = None
    if args.truth_mode == "3d":
        if not truth_member.perm_inc_path or not Path(truth_member.perm_inc_path).is_file():
            raise FileNotFoundError(
                f"3D truth mode requires permeability INC file for {truth_id}, got {truth_member.perm_inc_path!r}."
            )
        with gravity_context("reset", "on"):
            state0_3d, model_3d, sched_3d = init_eclipse_problem_ad(
                str(args.deck), perm_inc_path=truth_member.perm_inc_path, step_limit=spec.n_steps
            )
        truth_setup = SimulationSetup(model=model_3d, schedule=sched_3d, state0=state0_3d)
        nl_solver_truth = NonLinearSolver()

        def _sim_3d_cycle(st_in: State, sch_c: Any) -> Tuple[List[State], Dict[str, Any]]:
            with gravity_context("reset", "on"):
                _, sts_c, rep_c = simulate_schedule_ad(
                    st_in, model_3d, sch_c, non_linear_solver=nl_solver_truth
                )
            return sts_c, rep_c

        truth_sim_fn = _sim_3d_cycle
    else:
        truth_setup = ensemble.apply_member(truth_pos)
        adp_gps_truth = FastOilWaterAdapter(truth_setup.model)

        def _sim_gps_cycle(st_in: State, sch_c: Any) -> Tuple[List[State], Dict[str, Any]]:
            _, sts_c, rep_c = fast_simulate_schedule_ad(
                st_in, truth_setup.model, sch_c, adapter=adp_gps_truth
            )
            return sts_c, rep_c

        truth_sim_fn = _sim_gps_cycle

    well_names_truth = [str(w.name) for w in (truth_setup.schedule.control[0].W or [])]
    well_signs_truth = np.array(
        [int(w.sign) for w in (truth_setup.schedule.control[0].W or [])], dtype=np.intp
    )

    # Load open-loop baseline policies from Phase 2
    schedules_u = _load_openloop_schedules(
        Path(args.phase2_dir), Path(args.phase1_dir), ensemble, spec
    )
    u_init_clrm = schedules_u["robust_adjoint_cvar"].copy()

    clrm_cfg = ClosedLoopConfig(
        cycle_periods=cycle_periods,
        n_mda=n_mda_cfg,
        alphas=alphas_cfg,
        rtps_alpha=float(args.rtps_alpha),
        min_std_floor=float(args.min_std_floor),
        use_localization=not bool(args.no_localization),
        loc_hop_scale=1.5,
        loc_floor=0.15,
        alpha_cvar=float(args.alpha),
        risk_aversion=float(args.risk_aversion),
        wct_limit=float(args.wcut_redline),
        wct_safety_buffer=float(args.wct_safety_buffer),
        wct_risk_mode="cvar",
        wct_alpha=min(float(args.alpha), 0.10),
        early_days=float(args.early_days),
        smooth_weight=float(args.smooth_weight),
        mpc_optimizer=str(args.mpc_optimizer),
        mpc_max_it=int(args.mpc_max_it),
        obs_seed=int(args.obs_seed),
        assim_seed=int(args.assim_seed),
        workers=int(args.workers),
        verbose=True,
    )

    print("\n[CLRM] Running closed-loop ES-MDA + receding-horizon MPC experiment...", flush=True)
    clrm_res = run_closed_loop_mpc(
        truth_setup,
        prior_ensemble,
        spec,
        transform,
        obs_spec,
        clrm_cfg,
        u_init=u_init_clrm,
        econ=econ,
        gpsnet_for_loc=gpsnet,
        truth_sim_fn=truth_sim_fn,
    )
    schedules_u["clrm_mpc"] = np.asarray(clrm_res["u_clrm"], dtype=np.float64)

    if args.truth_mode == "3d":
        # Save 3D CLRM trajectory cache consistent with Phase 2 format
        arrs_clrm = _states_to_arrays(clrm_res["states_true"])
        _atomic_save_npz(
            out_dir / f"cache_3d_{truth_id}_clrm_mpc.npz",
            t_fwd_s=np.array([float(clrm_res["wall_time_s"])], dtype=np.float64),
            total_iters=np.array([0], dtype=np.intp),
            total_cuts=np.array([0], dtype=np.intp),
            failure=np.array([0], dtype=np.intp),
            **arrs_clrm,
        )

    # Evaluate open-loop baselines on the exact same truth reservoir
    policy_order: List[str] = []
    if args.truth_mode == "gpsnet" or args.include_uniform_3d:
        policy_order.append("uniform_base")
    policy_order.extend(["det_nominal", "robust_adjoint_cvar", "robust_enopt", "clrm_mpc"])

    policy_rows: Dict[str, Dict[str, Any]] = {}
    trajs: Dict[str, Dict[str, np.ndarray]] = {}

    for pol in policy_order:
        if pol == "clrm_mpc":
            row, traj = _summarize_policy_on_truth(
                pol,
                schedules_u[pol],
                clrm_res["states_true"],
                truth_setup,
                spec,
                econ,
                truth_mode=args.truth_mode,
                truth_id=truth_id,
                wct_redline=float(args.wcut_redline),
                early_days=float(args.early_days),
                wall_time_s=float(clrm_res["wall_time_s"]),
            )
        else:
            ol_res = _run_or_load_openloop_truth(
                pol,
                schedules_u[pol],
                truth_mode=args.truth_mode,
                truth_id=truth_id,
                truth_setup=truth_setup,
                spec=spec,
                phase2_dir=Path(args.phase2_dir),
                out_dir=out_dir,
                well_names=well_names_truth,
                well_signs=well_signs_truth,
            )
            if ol_res["failure"]:
                raise RuntimeError(f"Open-loop truth simulation failed for {pol} on {truth_id}.")
            row, traj = _summarize_policy_on_truth(
                pol,
                schedules_u[pol],
                ol_res["states"],
                truth_setup,
                spec,
                econ,
                truth_mode=args.truth_mode,
                truth_id=truth_id,
                wct_redline=float(args.wcut_redline),
                early_days=float(args.early_days),
                wall_time_s=float(ol_res["t_fwd_s"]),
            )
        policy_rows[pol] = row
        trajs[pol] = traj

    det_npv = float(policy_rows["det_nominal"]["npv_disc_usd"])
    cvar_npv = float(policy_rows["robust_adjoint_cvar"]["npv_disc_usd"])
    for pol in policy_order:
        r = policy_rows[pol]
        r["npv_gain_vs_det_usd"] = float(r["npv_disc_usd"] - det_npv)
        r["npv_gain_vs_det_pct"] = 100.0 * float(r["npv_disc_usd"] - det_npv) / max(abs(det_npv), 1.0)
        r["npv_gain_vs_cvar_usd"] = float(r["npv_disc_usd"] - cvar_npv)
        r["npv_gain_vs_cvar_pct"] = 100.0 * float(r["npv_disc_usd"] - cvar_npv) / max(abs(cvar_npv), 1.0)

    # Build cycle_summary and assimilation_history rows
    cycle_rows: List[Dict[str, Any]] = []
    assim_rows: List[Dict[str, Any]] = []
    for cr in clrm_res["cycles"]:
        pe_pr = float(cr["pred_err_prior_cycle"])
        pe_as = float(cr["pred_err_assimilated_cycle"])
        pe_red_pct = 100.0 * (1.0 - pe_as / pe_pr) if (np.isfinite(pe_pr) and pe_pr > 0.0 and np.isfinite(pe_as)) else 0.0
        mf_pr = cr["misfit_prior_mean"]
        mf_po = cr["misfit_post_mean"]
        if mf_pr is not None and mf_po is not None and float(mf_pr) > 0.0:
            mf_red_pct = 100.0 * (1.0 - float(mf_po) / float(mf_pr))
        else:
            mf_red_pct = None

        cycle_rows.append(
            {
                "cycle": int(cr["cycle"]),
                "p_start": int(cr["p_start"]),
                "p_end": int(cr["p_end"]),
                "s_start": int(cr["s_start"]),
                "s_end": int(cr["s_end"]),
                "t_start_days": float(cr["t_start_days"]),
                "t_end_days": float(cr["t_end_days"]),
                "assimilated": bool(cr["assimilated"]),
                "n_obs_cycle": int(cr["n_obs_cycle"]),
                "n_obs_cum": int(cr["n_obs_cum"]),
                "pred_err_prior_cycle": pe_pr,
                "pred_err_assimilated_cycle": pe_as,
                "pred_err_reduction_pct": float(pe_red_pct),
                "misfit_prior_mean": float(mf_pr) if mf_pr is not None else None,
                "misfit_post_mean": float(mf_po) if mf_po is not None else None,
                "misfit_reduction_pct": float(mf_red_pct) if mf_red_pct is not None else None,
                "param_spread_prior": float(cr["param_spread_prior"]) if cr["param_spread_prior"] is not None else None,
                "param_spread_post": float(cr["param_spread_post"]) if cr["param_spread_post"] is not None else None,
                "mpc_obj_opt": float(cr["mpc_obj_opt"]) if cr["mpc_obj_opt"] is not None else None,
                "mpc_mean_npv": float(cr["mpc_mean_npv"]) if cr["mpc_mean_npv"] is not None else None,
                "mpc_cvar_npv": float(cr["mpc_cvar_npv"]) if cr["mpc_cvar_npv"] is not None else None,
                "mpc_max_viol": float(cr["mpc_max_viol"]) if cr["mpc_max_viol"] is not None else None,
                "mpc_feasible": bool(cr["mpc_feasible"]) if cr["mpc_feasible"] is not None else None,
                "mpc_n_evals": int(cr["mpc_n_evals"]) if cr["mpc_n_evals"] is not None else None,
                "mpc_n_iters": int(cr["mpc_n_iters"]) if cr["mpc_n_iters"] is not None else None,
                "mpc_wall_time_s": float(cr["mpc_wall_time_s"]) if cr["mpc_wall_time_s"] is not None else None,
            }
        )
        if cr["assim_history"]:
            for ah in cr["assim_history"]:
                assim_rows.append(
                    {
                        "cycle": int(cr["cycle"]),
                        "t_end_days": float(cr["t_end_days"]),
                        "iter": int(ah["iter"]),
                        "alpha": float(ah["alpha"]),
                        "n_failed": int(ah["n_failed"]),
                        "misfit_mean": float(ah["misfit_mean"]),
                        "param_spread": float(ah["param_spread"]),
                    }
                )

    assim_cycles = [r for r in cycle_rows if r["assimilated"]]
    post_assim_cycles = [r for r in cycle_rows if r["cycle"] >= 1]
    init_mf = float(assim_cycles[0]["misfit_prior_mean"]) if assim_cycles else 0.0
    fin_mf = float(assim_cycles[-1]["misfit_post_mean"]) if assim_cycles else 0.0
    init_sp = float(assim_cycles[0]["param_spread_prior"]) if assim_cycles else 0.0
    fin_sp = float(assim_cycles[-1]["param_spread_post"]) if assim_cycles else 0.0
    mean_pe_prior = (
        float(np.mean([r["pred_err_prior_cycle"] for r in post_assim_cycles]))
        if post_assim_cycles
        else 0.0
    )
    mean_pe_assim = (
        float(np.mean([r["pred_err_assimilated_cycle"] for r in post_assim_cycles]))
        if post_assim_cycles
        else 0.0
    )
    pe_red_post_pct = 100.0 * (1.0 - mean_pe_assim / max(mean_pe_prior, 1e-12))

    assim_summary = {
        "n_assim_cycles": len(assim_cycles),
        "initial_misfit_prior_mean": init_mf,
        "final_misfit_post_mean": fin_mf,
        "misfit_reduction_pct_final": 100.0 * (1.0 - fin_mf / max(init_mf, 1e-12)),
        "initial_param_spread": init_sp,
        "final_param_spread": fin_sp,
        "pred_err_prior_cycles": [float(r["pred_err_prior_cycle"]) for r in cycle_rows],
        "pred_err_assimilated_cycles": [float(r["pred_err_assimilated_cycle"]) for r in cycle_rows],
        "mean_pred_err_prior_post_assim": mean_pe_prior,
        "mean_pred_err_assimilated_post_assim": mean_pe_assim,
        "pred_err_reduction_pct_post_assim": float(pe_red_post_pct),
    }

    # Write CSV deliverables
    with open(str(out_dir / "cycle_summary.csv"), "w", newline="", encoding="utf-8") as f:
        cols = [
            "cycle", "p_start", "p_end", "s_start", "s_end", "t_start_days", "t_end_days",
            "assimilated", "n_obs_cycle", "n_obs_cum", "pred_err_prior_cycle",
            "pred_err_assimilated_cycle", "pred_err_reduction_pct", "misfit_prior_mean",
            "misfit_post_mean", "misfit_reduction_pct", "param_spread_prior",
            "param_spread_post", "mpc_obj_opt", "mpc_mean_npv", "mpc_cvar_npv",
            "mpc_max_viol", "mpc_feasible", "mpc_n_evals", "mpc_n_iters", "mpc_wall_time_s",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in cycle_rows:
            writer.writerow(r)

    with open(str(out_dir / "assimilation_history.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["cycle", "t_end_days", "iter", "alpha", "n_failed", "misfit_mean", "param_spread"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in assim_rows:
            writer.writerow(r)

    with open(str(out_dir / "policy_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        cols = [
            "policy", "label", "mode", "truth_realization", "truth_mode",
            "npv_disc_usd", "npv_undisc_usd", "cum_oil_m3", "cum_water_prod_m3",
            "cum_water_inj_m3", "max_fwct_early", "fwct_end", "max_inj_bhp_bar",
            "max_inj_rate_m3d", "min_inj_rate_m3d", "max_period_inj_m3d",
            "wct_feasible", "bhp_feasible", "rate_feasible", "all_feasible",
            "wall_time_s", "npv_gain_vs_det_usd", "npv_gain_vs_det_pct",
            "npv_gain_vs_cvar_usd", "npv_gain_vs_cvar_pct",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for pol in policy_order:
            writer.writerow(policy_rows[pol])

    # Save trajectories.npz and schedules.npz (strictly allow_pickle=False compatible)
    traj_save: Dict[str, np.ndarray] = {
        "t_days": np.asarray(trajs["clrm_mpc"]["t_days"], dtype=np.float64),
        "dts_days": np.asarray(spec.dts / day, dtype=np.float64),
        "policy_names": np.asarray(policy_order, dtype="U32"),
    }
    for pol in policy_order:
        tr_p = trajs[pol]
        for k in (
            "qWs", "qOs", "bhp", "fwct", "oil_rate_m3d", "water_rate_m3d",
            "cum_npv_disc_usd", "step_cashflow_disc_usd",
        ):
            traj_save[f"{pol}_{k}"] = np.asarray(tr_p[k], dtype=np.float64)
    _atomic_save_npz(out_dir / "trajectories.npz", **traj_save)

    sched_save: Dict[str, np.ndarray] = {
        "policy_names": np.asarray(policy_order, dtype="U32"),
        "cycle_periods": np.asarray(cycle_periods, dtype=np.intp),
        "u_clrm_init": np.asarray(clrm_res["u_init"], dtype=np.float64),
        "q_clrm_init_m3d": np.asarray(spec.rates_from_u(clrm_res["u_init"]) * day, dtype=np.float64),
    }
    for pol in policy_order:
        u_arr = np.asarray(schedules_u[pol], dtype=np.float64)
        sched_save[f"u_{pol}"] = u_arr
        sched_save[f"q_{pol}_m3d"] = spec.rates_from_u(u_arr) * day
    _atomic_save_npz(out_dir / "schedules.npz", **sched_save)

    # Generate plots
    print("\n[Report] Generating 5 CLRM plots & REPORT.md...", flush=True)
    plot_names = _generate_plots(
        plots_dir,
        policy_order,
        policy_rows,
        trajs,
        cycle_rows,
        assim_rows,
        schedules_u,
        spec,
        truth_id,
        args.truth_mode,
        float(args.wcut_redline),
        float(args.early_days),
    )

    core_hashes = _compute_core_hashes(REPO_ROOT)
    all_hashes_match = all(v["match"] for v in core_hashes.values())
    total_wall = float(time.time() - t_bench_start)

    meta = {
        "deck": str(args.deck),
        "perm_dir": str(args.perm_dir),
        "ensemble_source": str(ensemble.source),
        "n_total": int(len(ensemble.members)),
        "n_train": int(ensemble.train_indices.size),
        "n_test": int(ensemble.test_indices.size),
        "truth_realization": truth_id,
        "truth_index": int(truth_member.index),
        "truth_split": truth_split,
        "truth_in_train": truth_in_train,
        "truth_mode": str(args.truth_mode),
        "cycle_periods": [int(p) for p in cycle_periods],
        "n_mda": int(n_mda_cfg),
        "alphas": [float(a) for a in alphas_cfg] if alphas_cfg is not None else None,
        "rtps_alpha": float(args.rtps_alpha),
        "min_std_floor": float(args.min_std_floor),
        "use_localization": not bool(args.no_localization),
        "alpha_cvar": float(args.alpha),
        "risk_aversion": float(args.risk_aversion),
        "wcut_redline": float(args.wcut_redline),
        "wct_safety_buffer": float(args.wct_safety_buffer),
        "early_days": float(args.early_days),
        "discount_factor": float(args.discount),
        "n_ctrl": int(spec.n_ctrl),
        "smooth_weight": float(args.smooth_weight),
        "mpc_optimizer": str(args.mpc_optimizer),
        "mpc_max_it": int(args.mpc_max_it),
        "step_stride": int(obs_spec.step_stride),
        "obs_seed": int(args.obs_seed),
        "assim_seed": int(args.assim_seed),
        "seed": int(args.seed),
        "clrm_wall_time_s": float(clrm_res["wall_time_s"]),
        "wall_time_s": total_wall,
        "core_hashes_all_match": all_hashes_match,
    }
    obs_meta = {
        "channels": list(obs_spec.channels),
        "sigma_qo_m3d": float(obs_spec.sigma_qo_m3d),
        "sigma_qw_m3d": float(obs_spec.sigma_qw_m3d),
        "sigma_bhp_bar": float(obs_spec.sigma_bhp_bar),
        "rel_sigma_qo": float(obs_spec.rel_sigma_qo),
        "rel_sigma_qw": float(obs_spec.rel_sigma_qw),
        "step_stride": int(obs_spec.step_stride),
        "n_obs_cum": int(clrm_res["d_obs_cum"].size),
    }

    metrics_out = {
        "meta": meta,
        "economics": econ,
        "observations": obs_meta,
        "assimilation_summary": assim_summary,
        "cycles": cycle_rows,
        "policies": policy_rows,
        "core_solver_verification": {"all_match": all_hashes_match, "files": core_hashes},
        "plots": plot_names,
    }
    _atomic_write_json(out_dir / "metrics.json", metrics_out)
    _write_report(
        out_dir / "REPORT.md",
        meta,
        obs_meta,
        assim_summary,
        cycle_rows,
        policy_order,
        policy_rows,
        core_hashes,
        plot_names,
    )

    print(
        f"\n[Done] CLRM ({args.truth_mode}) on {truth_id}: "
        f"clrm_mpc=${policy_rows['clrm_mpc']['npv_disc_usd']/1e6:.3f}M vs "
        f"det=${det_npv/1e6:.3f}M / cvar=${cvar_npv/1e6:.3f}M | "
        f"wall={total_wall:.1f}s -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
