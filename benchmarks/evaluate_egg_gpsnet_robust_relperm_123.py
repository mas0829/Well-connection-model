"""Fast 123-step Egg GPSNet evaluation: Robust History Matching & SWOF RelPerm Inversion.

Reuses the validated 123-step 3D Egg reference trajectories cached in
``reports/egg_gpsnet_123/trajectories.npz`` (zero 3D simulation cost; no
100-realization sweep) and benchmarks:
1. Uncalibrated EGG_15_EDGES GPSNet
2. Fast Baseline pv/WI/T-only L2 calibration
3. Joint pv/WI/T + SWOF RelPerm (swcr, sowcr, krw, kro) with Robust Objective
   (direct water-cut fw + Huber loss + light Tikhonov prior)
4. Dirty-data stress comparison (20% NaN missingness + Gaussian noise + 8%
   outlier spikes): Robust (Huber + fw + Tikhonov) vs Plain L2 evaluated on
   clean held-out 3D Egg trajectories.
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

from pymrst.ad.adjoint import _copy_well
from pymrst.core.state import State, WellSol
from pymrst.io import init_eclipse_problem_ad
from pymrst.network import GPSNet, Network, gpsnet_simulation_setup
from pymrst.opt import (
    EGG_15_EDGES,
    CalibrationResult,
    FastOilWaterAdapter,
    ObservedWellData,
    RobustHistoryMatchObjective,
    SWOFEndpointScaler,
    calibrate_gpsnet,
    fast_simulate_schedule_ad,
)
from pymrst.units import barsa, day, gravity_context

DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)
DEFAULT_REF_NPZ = Path("reports/egg_gpsnet_123/trajectories.npz")
DEFAULT_OUTPUT_DIR = Path("reports/egg_gpsnet_robust_relperm_123")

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


def _compute_mass_balance_errors(
    model: Any,
    state0: State,
    states: Sequence[State],
    well_sols: Sequence[Sequence[WellSol]],
    dt_arr: np.ndarray,
) -> Tuple[float, float]:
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
    qWs = arrs["qWs"]
    qOs = arrs["qOs"]
    bhp_bar = arrs["bhp"] / barsa

    inj_idx = [j for j, s in enumerate(well_signs) if int(s) > 0]
    prod_idx = [j for j, s in enumerate(well_signs) if int(s) < 0]

    qO_prod = -qOs[:, prod_idx] * day
    qW_prod = -qWs[:, prod_idx] * day
    wct_prod = _compute_wct_array(qO_prod, qW_prod)
    bhp_prod = bhp_bar[:, prod_idx]

    qW_inj = qWs[:, inj_idx] * day
    qO_inj = -qOs[:, inj_idx] * day
    wct_inj = np.ones_like(qW_inj)
    bhp_inj = bhp_bar[:, inj_idx]

    fopr = np.sum(qO_prod, axis=1)
    fwpr = np.sum(qW_prod, axis=1)
    fwct = _compute_wct_array(fopr, fwpr)
    fwir = np.sum(qW_inj, axis=1)
    mean_inj_bhp = np.mean(bhp_inj, axis=1)
    mean_prod_bhp = np.mean(bhp_prod, axis=1)

    per_well: Dict[str, Dict[str, Any]] = {}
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
    }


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


def _evaluate_accuracy(
    curves_sim: Dict[str, Any],
    curves_ref: Dict[str, Any],
    dt_days: np.ndarray,
    well_names: Sequence[str],
) -> Dict[str, Any]:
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
        if int(w_ref["sign"]) < 0:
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


def _load_cached_egg_ref(
    ref_npz: Path, expected_n_steps: int, dt_arr: np.ndarray, well_names: Sequence[str]
) -> Dict[str, Any]:
    if not ref_npz.is_file():
        raise FileNotFoundError(
            f"Cached 3D Egg reference not found at {ref_npz}. "
            "Run benchmarks/evaluate_egg_gpsnet_123.py or pass --ref-npz."
        )
    with np.load(str(ref_npz), allow_pickle=False) as data:
        if int(np.asarray(data["n_steps"]).ravel()[0]) != expected_n_steps:
            raise ValueError("Cached reference step count mismatch.")
        if list(data["well_names"]) != list(well_names):
            raise ValueError("Cached reference well_names mismatch.")
        dt_cached = np.asarray(data["dt"], dtype=np.float64)
        if dt_cached.shape != dt_arr.shape or not np.allclose(dt_cached, dt_arr, rtol=1e-10, atol=1e-12):
            raise ValueError("Cached reference dt array mismatch.")
        return {k: data[k].copy() for k in data.files}


def _inject_dirty_observations(
    obs_clean: ObservedWellData,
    seed: int,
    *,
    nan_frac: float = 0.20,
    spike_frac: float = 0.08,
) -> Tuple[ObservedWellData, Dict[str, Any]]:
    """Inject realistic missingness (NaNs), Gaussian noise, and large outlier spikes."""
    rng = np.random.RandomState(int(seed))
    qws = obs_clean.qWs.copy()
    qos = obs_clean.qOs.copy()
    bhp = obs_clean.bhp.copy()
    fw = obs_clean.fw.copy()

    n_steps, nw = qws.shape
    prod_mask = obs_clean.signs < 0

    # 1. Moderate Gaussian noise
    qw_std = max(float(np.std(qws)), 1e-6)
    qo_std = max(float(np.std(qos[:, prod_mask])), 1e-6)
    qws += 0.02 * qw_std * rng.randn(n_steps, nw)
    qos[:, prod_mask] += 0.02 * qo_std * rng.randn(n_steps, int(np.sum(prod_mask)))
    bhp += 0.4 * barsa * rng.randn(n_steps, nw)
    fw_fin = np.isfinite(fw)
    fw[fw_fin] = np.clip(fw[fw_fin] + 0.01 * rng.randn(int(np.sum(fw_fin))), 0.0, 1.0)

    # 2. Large outlier spikes (5x-10x scale)
    n_spikes_total = 0
    for arr, ref_scale in (
        (qws, np.maximum(np.abs(obs_clean.qWs), 1e-4)),
        (qos, np.maximum(np.abs(obs_clean.qOs), 1e-4)),
        (bhp, np.full((n_steps, nw), 15.0 * barsa)),
    ):
        smask = rng.rand(n_steps, nw) < float(spike_frac)
        if arr is qos:
            smask[:, ~prod_mask] = False
        mult = rng.uniform(5.0, 10.0, size=(n_steps, nw)) * rng.choice([-1.0, 1.0], size=(n_steps, nw))
        arr[smask] += mult[smask] * ref_scale[smask]
        n_spikes_total += int(np.count_nonzero(smask))

    spike_fw = fw_fin & (rng.rand(n_steps, nw) < float(spike_frac))
    fw[spike_fw] = np.clip(
        fw[spike_fw] + rng.choice([-0.45, 0.45], size=int(np.sum(spike_fw))),
        0.0,
        1.0,
    )
    n_spikes_total += int(np.count_nonzero(spike_fw))

    # 3. Random NaN missingness per well / timestep / quantity
    nan_qws = rng.rand(n_steps, nw) < float(nan_frac)
    nan_qos = rng.rand(n_steps, nw) < float(nan_frac)
    nan_bhp = rng.rand(n_steps, nw) < float(nan_frac)
    nan_fw = fw_fin & (rng.rand(n_steps, nw) < float(nan_frac))

    qws[nan_qws] = np.nan
    qos[nan_qos] = np.nan
    bhp[nan_bhp] = np.nan
    fw[nan_fw] = np.nan

    obs_dirty = ObservedWellData.from_arrays(
        qWs=qws,
        qOs=qos,
        bhp=bhp,
        fw=fw,
        well_status=obs_clean.status,
        well_signs=obs_clean.signs,
        well_names=obs_clean.well_names,
    )
    stats = {
        "seed": int(seed),
        "nan_frac_target": float(nan_frac),
        "spike_frac_target": float(spike_frac),
        "nan_counts": {
            "qWs": int(np.count_nonzero(np.isnan(obs_dirty.qWs))),
            "qOs": int(np.count_nonzero(np.isnan(obs_dirty.qOs))),
            "bhp": int(np.count_nonzero(np.isnan(obs_dirty.bhp))),
            "fw_prod": int(np.count_nonzero(np.isnan(obs_dirty.fw[:, prod_mask]))),
        },
        "total_spikes_injected": int(n_spikes_total),
    }
    return obs_dirty, stats


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})
    os.replace(str(tmp), str(path))


def _generate_plots(
    plots_dir: Path,
    t_days: np.ndarray,
    curves_ref: Dict[str, Any],
    curves_uncal: Dict[str, Any],
    curves_base: Dict[str, Any],
    curves_joint: Dict[str, Any],
    curves_dirty_l2: Dict[str, Any],
    curves_dirty_rob: Dict[str, Any],
    res_base: CalibrationResult,
    res_joint: CalibrationResult,
    rp_spec: SWOFEndpointScaler,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    st_ref = dict(color="#111111", linestyle="-", linewidth=2.0, label="3D Egg (Ref)")
    st_unc = dict(color="#868E96", linestyle=":", linewidth=1.5, label="Uncalibrated GPSNet")
    st_base = dict(color="#3B7EA1", linestyle="--", linewidth=1.7, label="Baseline (pv/WI/T L2)")
    st_jnt = dict(color="#E05A2B", linestyle="-", linewidth=1.9, label="Joint (pv/WI/T + SWOF + Robust)")

    # 1. Field rates, watercut & BHP comparison
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), sharex=True)
    specs = [
        ("FOPR", "Field Oil Prod Rate (FOPR) [m3/day]"),
        ("FWPR", "Field Water Prod Rate (FWPR) [m3/day]"),
        ("FWCT", "Field Water Cut (FWCT) [fraction]"),
        ("FWIR", "Field Water Inj Rate (FWIR) [m3/day]"),
        ("mean_inj_bhp", "Mean Injector BHP [bar]"),
        ("mean_prod_bhp", "Mean Producer BHP [bar]"),
    ]
    for idx, (key, title) in enumerate(specs):
        ax = axes[idx // 3, idx % 3]
        ax.plot(t_days, curves_ref["field"][key], **st_ref)
        ax.plot(t_days, curves_uncal["field"][key], **st_unc)
        ax.plot(t_days, curves_base["field"][key], **st_base)
        ax.plot(t_days, curves_joint["field"][key], **st_jnt)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        if idx // 3 == 1:
            ax.set_xlabel("Time [days]")
        if key == "FWCT":
            ax.set_ylim(-0.02, 1.05)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Egg 123-Step Benchmark: Baseline vs Joint Robust+RelPerm GPSNet", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p1 = plots_dir / "field_rates_watercut_bhp.png"
    fig.savefig(str(p1), dpi=180)
    plt.close(fig)
    generated.append(p1.name)

    # 2-4. Producer watercut, qO, qW
    prod_names = curves_ref["prod_names"]
    for fname, mkey, suptitle, ylabel in [
        ("producers_watercut.png", "WCT", "Producers Water Cut [fraction]", "Water Cut [fraction]"),
        ("producers_qo.png", "qO", "Producers Oil Rate qO [m3/day]", "qO [m3/day]"),
        ("producers_qw.png", "qW", "Producers Water Rate qW [m3/day]", "qW [m3/day]"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for idx, wname in enumerate(prod_names):
            ax = axes[idx // 2, idx % 2]
            ax.plot(t_days, curves_ref["per_well"][wname][mkey], **st_ref)
            ax.plot(t_days, curves_uncal["per_well"][wname][mkey], **st_unc)
            ax.plot(t_days, curves_base["per_well"][wname][mkey], **st_base)
            ax.plot(t_days, curves_joint["per_well"][wname][mkey], **st_jnt)
            ax.set_title(wname, fontsize=10.5)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if idx // 2 == 1:
                ax.set_xlabel("Time [days]")
            if mkey == "WCT":
                ax.set_ylim(-0.02, 1.05)
        axes[0, 0].legend(loc="best", fontsize=8)
        fig.suptitle(suptitle, fontsize=12)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
        pf = plots_dir / fname
        fig.savefig(str(pf), dpi=180)
        plt.close(fig)
        generated.append(pf.name)

    # 5. Dirty-data stress comparison (clean held-out evaluation)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)
    st_dl2 = dict(color="#C92A2A", linestyle="--", linewidth=1.7, label="Dirty Data: Plain L2")
    st_drob = dict(color="#2B8A3E", linestyle="-", linewidth=1.9, label="Dirty Data: Huber + fw + Tikhonov + SWOF")
    for idx, (key, title) in enumerate([
        ("FOPR", "Clean Held-Out FOPR [m3/day]"),
        ("FWPR", "Clean Held-Out FWPR [m3/day]"),
        ("FWCT", "Clean Held-Out FWCT [fraction]"),
        ("mean_inj_bhp", "Clean Held-Out Mean Injector BHP [bar]"),
    ]):
        ax = axes[idx // 2, idx % 2]
        ax.plot(t_days, curves_ref["field"][key], **st_ref)
        ax.plot(t_days, curves_dirty_l2["field"][key], **st_dl2)
        ax.plot(t_days, curves_dirty_rob["field"][key], **st_drob)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, alpha=0.3)
        if idx // 2 == 1:
            ax.set_xlabel("Time [days]")
        if key == "FWCT":
            ax.set_ylim(-0.02, 1.05)
    axes[0, 0].legend(loc="best", fontsize=8.5)
    fig.suptitle("Dirty-Data Stress Test (20% NaN + Noise + 8% 5x-10x Outliers) on Clean 3D Ref", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p_dirty = plots_dir / "dirty_data_stress_comparison.png"
    fig.savefig(str(p_dirty), dpi=180)
    plt.close(fig)
    generated.append(p_dirty.name)

    # 6. Calibration convergence comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for res_obj, lbl, col in [
        (res_base, "Baseline (pv/WI/T L2)", "#3B7EA1"),
        (res_joint, "Joint (pv/WI/T + SWOF + Robust)", "#E05A2B"),
    ]:
        it_rows = [r for r in res_obj.history_rows if r["record_type"] == "iter"]
        if it_rows:
            its = np.array([int(r["iter_idx"]) for r in it_rows], dtype=np.float64)
            dm = np.maximum(np.array([float(r["data_misfit"]) for r in it_rows], dtype=np.float64), 1e-30)
            dm_norm = dm / max(float(dm[0]), 1e-30)
            gl2 = np.maximum(np.array([float(r["grad_l2"]) for r in it_rows], dtype=np.float64), 1e-30)
            ax1.semilogy(its, dm_norm, "-o", color=col, linewidth=1.8, markersize=3.5, label=lbl)
            ax2.semilogy(its, gl2, "-o", color=col, linewidth=1.8, markersize=3.5, label=lbl)
    ax1.set_title("Normalized Data Misfit (J / J0)")
    ax1.set_xlabel("L-BFGS-B Iteration")
    ax1.set_ylabel("J_data / J_data(0)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="best", fontsize=8.5)
    ax2.set_title("Scaled Gradient Norm ||grad||_2")
    ax2.set_xlabel("L-BFGS-B Iteration")
    ax2.set_ylabel("||grad||_2")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="best", fontsize=8.5)
    fig.suptitle("Fast Vectorized L-BFGS-B Convergence", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    p_conv = plots_dir / "calibration_convergence.png"
    fig.savefig(str(p_conv), dpi=180)
    plt.close(fig)
    generated.append(p_conv.name)

    # 7. Calibrated SWOF RelPerm curves + Parameter multipliers
    fig, (ax_kr, ax_bar) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    sw_grid = np.linspace(0.0, 1.0, 201)
    krw0, _, kro0, _ = rp_spec.eval_kr_and_state_derivs(sw_grid, rp_spec.get_defaults())
    cal_rp_vals = [
        res_joint.opt_relperm_values[p] for p in rp_spec.active_params
    ] if res_joint.opt_relperm_values is not None else rp_spec.get_defaults()
    krwc, _, kroc, _ = rp_spec.eval_kr_and_state_derivs(sw_grid, cal_rp_vals)
    ax_kr.plot(sw_grid, krw0, "--", color="#3B7EA1", linewidth=1.6, label="Base SWOF krw")
    ax_kr.plot(sw_grid, kro0, "--", color="#2B8A3E", linewidth=1.6, label="Base SWOF kro")
    ax_kr.plot(sw_grid, krwc, "-", color="#1864AB", linewidth=2.2, label="Calibrated SWOF krw")
    ax_kr.plot(sw_grid, kroc, "-", color="#E05A2B", linewidth=2.2, label="Calibrated SWOF kro")
    ax_kr.set_title("Egg SWOF Relative Permeability Curves (Base vs Calibrated)")
    ax_kr.set_xlabel("Water Saturation sW [-]")
    ax_kr.set_ylabel("Relative Permeability kr [-]")
    ax_kr.set_xlim(0.0, 1.0)
    ax_kr.set_ylim(-0.02, 1.05)
    ax_kr.grid(True, alpha=0.3)
    ax_kr.legend(loc="best", fontsize=8.5)

    # Bar summary of group multipliers (min, median, max)
    groups = ["porevolume", "conntrans", "transmissibility", "relperm"]
    xs = np.arange(len(groups))
    meds = [res_joint.parameter_summary[g]["mult_median"] for g in groups]
    mins = [res_joint.parameter_summary[g]["mult_min"] for g in groups]
    maxs = [res_joint.parameter_summary[g]["mult_max"] for g in groups]
    yerr_lo = [max(0.0, m - lo) for m, lo in zip(meds, mins)]
    yerr_hi = [max(0.0, hi - m) for m, hi in zip(meds, maxs)]
    ax_bar.bar(xs, meds, yerr=[yerr_lo, yerr_hi], capsize=6, color=["#3B7EA1", "#2B8A3E", "#E05A2B", "#7048E8"], alpha=0.85, edgecolor="#222222")
    ax_bar.axhline(1.0, color="#111111", linestyle="--", linewidth=1.2)
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels(["PV (15)", "WI (12)", "T (15)", "SWOF (4)"])
    ax_bar.set_yscale("log")
    ax_bar.set_ylabel("Multiplier (cal / init, median & min-max)")
    ax_bar.set_title("Joint Calibrated Parameter Multiplier Spread")
    ax_bar.grid(True, which="both", axis="y", alpha=0.3)
    fig.tight_layout()
    p_rp = plots_dir / "calibrated_parameters_and_relperm.png"
    fig.savefig(str(p_rp), dpi=180)
    plt.close(fig)
    generated.append(p_rp.name)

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
    plot_names: Sequence[str],
) -> None:
    lines: List[str] = []
    meta = metrics["meta"]
    rt = metrics["runtime"]
    ss = metrics["solver_stats"]
    mb = metrics["mass_balance"]
    cals = metrics["calibrations"]
    acc = metrics["accuracy"]
    dirty_stats = metrics["dirty_data_stress"]
    core_hash = metrics["core_solver_verification"]

    lines.append("# Fast 123-Step Egg Evaluation: Robust History Matching & SWOF Relative Permeability Inversion")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append("- **Deck & Reference**: `{}` (`{}` steps, `{:.1f}` days), reusing validated 3D Egg reference from `{}` (zero 3D simulation cost; no 100-realization sweep).".format(
        meta["deck"], meta["n_steps"], meta["total_days"], meta["ref_npz"]
    ))
    lines.append("- **GPSNet Surrogate**: `EGG_15_EDGES` (`12` nodes, `15` edges, `nc={}`, `{}` cells).".format(
        meta["nc"], meta["gpsnet_cells"]
    ))
    lines.append("- **Core Solver Integrity (R3)**: All 10 SHA-256-tracked core files match baseline: **`{}`**.".format(
        core_hash["all_match"]
    ))
    lines.append("- **Completion Status (`Failure == False`)**:")
    for k, lbl in [
        ("uncal", "Uncalibrated GPSNet"),
        ("baseline_l2", "Baseline (pv/WI/T L2)"),
        ("joint_robust_relperm", "Joint (pv/WI/T + SWOF + Huber + fw + Tikhonov)"),
        ("dirty_l2", "Dirty-Data Stress: Plain L2"),
        ("dirty_robust", "Dirty-Data Stress: Robust (Huber + fw + Tikhonov + SWOF)"),
    ]:
        lines.append("  - {}: `Failure={}`, steps=`{}/{}`, mass-balance `(W={:.3e}, O={:.3e})`".format(
            lbl, ss[k]["failure"], ss[k]["n_steps"], meta["n_steps"], mb[k]["water_rel_err"], mb[k]["oil_rel_err"]
        ))
    lines.append("- **Runtime Summary** (total wall-clock = **`{:.2f} s`** = `{:.2f} min`):".format(
        rt["total_benchmark_s"], rt["total_benchmark_s"] / 60.0
    ))
    lines.append("  - Uncalibrated forward: `{:.2f} s`".format(rt["t_uncal_fwd_s"]))
    lines.append("  - Baseline `pv`/`WI`/`T` L2 calibration (`{}` evals, `{}` iters): **`{:.2f} s`** (misfit drop `{:.2f}%`)".format(
        cals["baseline_l2"]["n_evals"], cals["baseline_l2"]["n_iters"], rt["t_cal_baseline_s"], cals["baseline_l2"]["data_rel_drop_pct"]
    ))
    lines.append("  - Joint `pv`/`WI`/`T` + `SWOF` Robust calibration (`{}` evals, `{}` iters): **`{:.2f} s`** (data misfit drop `{:.2f}%`)".format(
        cals["joint_robust_relperm"]["n_evals"], cals["joint_robust_relperm"]["n_iters"], rt["t_cal_joint_s"], cals["joint_robust_relperm"]["data_rel_drop_pct"]
    ))
    lines.append("")

    lines.append("## 2. Clean 123-Step Field Accuracy: Uncalibrated vs Baseline vs Joint Robust+SWOF")
    lines.append("")
    lines.append("| Series | Unit | Uncal RMSE | Baseline L2 RMSE | Joint Robust+SWOF RMSE | Ref CumVol [m3] | Baseline CumVol RelErr | Joint CumVol RelErr |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fkey, funit in [
        ("FOPR", "m3/day"),
        ("FWPR", "m3/day"),
        ("FWCT", "frac"),
        ("FWIR", "m3/day"),
        ("mean_inj_bhp", "bar"),
        ("mean_prod_bhp", "bar"),
    ]:
        u = acc["uncal"]["field"][fkey]
        b = acc["baseline_l2"]["field"][fkey]
        j = acc["joint_robust_relperm"]["field"][fkey]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            fkey, funit,
            _fmt_num(u["rmse"]), _fmt_num(b["rmse"]), _fmt_num(j["rmse"]),
            _fmt_num(u["cum_vol_ref"], "{:.1f}"),
            _fmt_pct(b["cum_vol_rel_err_signed"]),
            _fmt_pct(j["cum_vol_rel_err_signed"]),
        ))
    lines.append("")

    lines.append("## 3. Joint Calibrated `SWOF` RelPerm Endpoints & Structural Summary")
    lines.append("")
    lines.append("| Parameter | Initial | Joint Calibrated | Multiplier |")
    lines.append("| :--- | :---: | :---: | :---: |")
    init_rp = cals["joint_robust_relperm"]["init_relperm_values"]
    opt_rp = cals["joint_robust_relperm"]["opt_relperm_values"]
    for pname in ("swcr", "sowcr", "krw", "kro"):
        v0 = float(init_rp[pname])
        v1 = float(opt_rp[pname])
        lines.append("| `{}` | {:.5f} | {:.5f} | {:.4f}x |".format(pname, v0, v1, v1 / max(v0, 1e-30)))
    lines.append("")

    lines.append("## 4. Dirty-Data Stress Comparison (Evaluated on Clean Held-Out 3D Egg Reference)")
    lines.append("")
    lines.append("Corrupted observations injected with seed `{}`: `{:.0f}%` random `NaN`s (`qWs={}`, `qOs={}`, `bhp={}`, `fw_prod={}`), Gaussian noise, and `{:.0f}%` large outlier spikes (`{}` spikes at `5x-10x` scale).".format(
        dirty_stats["seed"],
        100.0 * dirty_stats["nan_frac_target"],
        dirty_stats["nan_counts"]["qWs"],
        dirty_stats["nan_counts"]["qOs"],
        dirty_stats["nan_counts"]["bhp"],
        dirty_stats["nan_counts"]["fw_prod"],
        100.0 * dirty_stats["spike_frac_target"],
        dirty_stats["total_spikes_injected"],
    ))
    lines.append("")
    lines.append("| Clean Held-Out Metric | Unit | Dirty Plain L2 RMSE | Dirty Robust (Huber+fw+Tikhonov+SWOF) RMSE | Dirty L2 CumVol RelErr | Dirty Robust CumVol RelErr |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for fkey, funit in [
        ("FOPR", "m3/day"),
        ("FWPR", "m3/day"),
        ("FWCT", "frac"),
        ("FWIR", "m3/day"),
        ("mean_inj_bhp", "bar"),
    ]:
        dl2 = acc["dirty_l2"]["field"][fkey]
        drob = acc["dirty_robust"]["field"][fkey]
        lines.append("| {} | {} | {} | {} | {} | {} |".format(
            fkey, funit,
            _fmt_num(dl2["rmse"]), _fmt_num(drob["rmse"]),
            _fmt_pct(dl2["cum_vol_rel_err_signed"]), _fmt_pct(drob["cum_vol_rel_err_signed"]),
        ))
    lines.append("")
    lines.append("- **Clean Held-Out Rate+BHP L2 Mismatch**: Dirty Plain L2 = `{:.6e}`, Dirty Robust = `{:.6e}`.".format(
        dirty_stats["clean_heldout_misfit_l2"], dirty_stats["clean_heldout_misfit_robust"]
    ))
    lines.append("")

    lines.append("## 5. Generated Artifacts & Plots")
    lines.append("")
    for pname in plot_names:
        lines.append("- `plots/{}`".format(pname))
    lines.append("- `metrics.json`, `calibrated_parameters.csv`, `calibration_history.csv`, `trajectories.npz`")
    lines.append("")

    _atomic_write_text(report_path, "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast 123-step Egg robust history-matching & SWOF relperm benchmark."
    )
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK, help="Path to Egg_Model_ECL.DATA")
    parser.add_argument("--ref-npz", type=Path, default=DEFAULT_REF_NPZ, help="Path to cached 3D trajectories.npz")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--maxiter", type=int, default=35, help="L-BFGS-B maxiter")
    parser.add_argument("--maxfun", type=int, default=65, help="L-BFGS-B maxfun")
    parser.add_argument("--nc", type=int, default=10, help="Cells per GPSNet edge")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for dirty-data stress test")
    args = parser.parse_args()

    t_bench0 = time.time()
    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    with gravity_context("reset", "on"):
        _, model_egg, sched_egg = init_eclipse_problem_ad(args.deck, step_limit=None)
        W_egg = sched_egg.control[0].W or []
        n_steps = int(sched_egg.step.val.size)
        dt_arr = sched_egg.step.val.astype(np.float64).copy()
        dt_days = dt_arr / day
        t_days = np.cumsum(dt_days)
        well_names = [str(w.name) for w in W_egg]
        well_signs = np.array([int(w.sign) for w in W_egg], dtype=np.intp)
        n_wells = len(well_names)

        cached_ref = _load_cached_egg_ref(args.ref_npz, n_steps, dt_arr, well_names)
        arrs_3d = {
            "qWs": cached_ref["qWs"],
            "qOs": cached_ref["qOs"],
            "bhp": cached_ref["bhp"],
            "well_status": cached_ref["well_status"],
            "well_type": cached_ref["well_type"],
        }
        obs_clean = ObservedWellData.from_arrays(
            qWs=arrs_3d["qWs"],
            qOs=arrs_3d["qOs"],
            bhp=arrs_3d["bhp"],
            well_status=arrs_3d["well_status"],
            well_signs=well_signs,
            well_names=well_names,
        )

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
            nc=int(args.nc),
            p0=400.0 * barsa,
            s0=[0.1, 0.9],
            grav_vec=np.zeros(3, dtype=np.float64),
        )
        setup = gpsnet_simulation_setup(gpsnet, sched_egg)
        base_fluid = setup.model.fluid

    print(
        "[Setup] Loaded Egg ({} steps, {} wells) & reused cached 3D ref from {}".format(
            n_steps, n_wells, args.ref_npz
        ),
        flush=True,
    )

    # 1. Uncalibrated GPSNet forward run
    t0_unc = time.time()
    adp_unc = FastOilWaterAdapter(setup.model)
    ws_uncal, st_uncal, rep_uncal = fast_simulate_schedule_ad(
        setup.state0, setup.model, setup.schedule, adapter=adp_unc
    )
    t_uncal_fwd_s = time.time() - t0_unc
    if rep_uncal["Failure"] or len(st_uncal) != n_steps:
        raise RuntimeError("Uncalibrated GPSNet forward failed.")
    mb_uncal = _compute_mass_balance_errors(setup.model, setup.state0, st_uncal, ws_uncal, dt_arr)
    arrs_uncal = _extract_well_arrays(ws_uncal, n_wells)
    print("[Run 1 - Uncalibrated] {:.2f} s | mb=({:.2e}, {:.2e})".format(
        t_uncal_fwd_s, mb_uncal[0], mb_uncal[1]
    ), flush=True)

    # 2. Fast Baseline pv/WI/T-only L2 calibration
    obj_base = RobustHistoryMatchObjective(
        obs_clean,
        water_rate_weight=day / 150.0,
        oil_rate_weight=day / 150.0,
        bhp_weight=1.0 / (40.0 * barsa),
        fw_weight=0.0,
        loss_type="l2",
        normalization="match_observed_ow",
    )
    res_base = calibrate_gpsnet(
        gpsnet,
        setup,
        objective=obj_base,
        maxiter=int(args.maxiter),
        maxfun=int(args.maxfun),
        verbose=False,
    )
    mb_base = _compute_mass_balance_errors(
        res_base.opt_setup.model, res_base.opt_setup.state0, res_base.opt_states, res_base.opt_well_sols, dt_arr
    )
    arrs_base = _extract_well_arrays(res_base.opt_well_sols, n_wells)
    print("[Run 2 - Baseline L2] {:.2f} s | evals={} iters={} drop={:.2f}%".format(
        res_base.elapsed_s, res_base.n_evals, res_base.n_iters, res_base.data_rel_drop_pct
    ), flush=True)

    # 3. Joint pv/WI/T + SWOF RelPerm + Robust Objective (fw + Huber + light Tikhonov)
    rp_spec = SWOFEndpointScaler(
        base_fluid,
        active_params=("swcr", "sowcr", "krw", "kro"),
        scaling={"krw": "log", "kro": "log"},
    )
    obj_joint = RobustHistoryMatchObjective(
        obs_clean,
        water_rate_weight=day / 150.0,
        oil_rate_weight=day / 150.0,
        bhp_weight=1.0 / (40.0 * barsa),
        fw_weight=5.0,
        channel_weights={"qWs": 1.0, "qOs": 1.0, "bhp": 1.0, "fw": 0.5},
        loss_type="huber",
        huber_delta=1.0,
        normalization="valid_time_weighted",
    )
    res_joint = calibrate_gpsnet(
        gpsnet,
        setup,
        objective=obj_joint,
        relperm_spec=rp_spec,
        base_fluid=base_fluid,
        prior_weights={
            "porevolume": 1e-5,
            "conntrans": 1e-5,
            "transmissibility": 1e-5,
            "relperm": 1e-4,
        },
        maxiter=int(args.maxiter),
        maxfun=int(args.maxfun),
        verbose=False,
    )
    mb_joint = _compute_mass_balance_errors(
        res_joint.opt_setup.model, res_joint.opt_setup.state0, res_joint.opt_states, res_joint.opt_well_sols, dt_arr
    )
    arrs_joint = _extract_well_arrays(res_joint.opt_well_sols, n_wells)
    print("[Run 3 - Joint Robust+SWOF] {:.2f} s | evals={} iters={} drop={:.2f}% | rp={}".format(
        res_joint.elapsed_s, res_joint.n_evals, res_joint.n_iters, res_joint.data_rel_drop_pct,
        res_joint.opt_relperm_values,
    ), flush=True)

    # 4. Dirty-data stress comparison (Plain L2 vs Robust Huber + fw + Tikhonov + SWOF)
    obs_dirty, dirty_stats = _inject_dirty_observations(obs_clean, seed=int(args.seed))

    obj_dirty_l2 = RobustHistoryMatchObjective(
        obs_dirty,
        water_rate_weight=day / 150.0,
        oil_rate_weight=day / 150.0,
        bhp_weight=1.0 / (40.0 * barsa),
        fw_weight=0.0,
        loss_type="l2",
        normalization="valid_time_weighted",
    )
    res_dirty_l2 = calibrate_gpsnet(
        gpsnet,
        setup,
        objective=obj_dirty_l2,
        prior_weights=0.0,
        maxiter=int(args.maxiter),
        maxfun=int(args.maxfun),
        verbose=False,
    )
    mb_dirty_l2 = _compute_mass_balance_errors(
        res_dirty_l2.opt_setup.model, res_dirty_l2.opt_setup.state0, res_dirty_l2.opt_states, res_dirty_l2.opt_well_sols, dt_arr
    )
    arrs_dirty_l2 = _extract_well_arrays(res_dirty_l2.opt_well_sols, n_wells)

    obj_dirty_rob = RobustHistoryMatchObjective(
        obs_dirty,
        water_rate_weight=day / 150.0,
        oil_rate_weight=day / 150.0,
        bhp_weight=1.0 / (40.0 * barsa),
        fw_weight=5.0,
        channel_weights={"qWs": 1.0, "qOs": 1.0, "bhp": 1.0, "fw": 0.5},
        loss_type="huber",
        huber_delta=0.4,
        normalization="valid_time_weighted",
    )
    res_dirty_rob = calibrate_gpsnet(
        gpsnet,
        setup,
        objective=obj_dirty_rob,
        relperm_spec=rp_spec,
        base_fluid=base_fluid,
        prior_weights={
            "porevolume": 2e-5,
            "conntrans": 2e-5,
            "transmissibility": 2e-5,
            "relperm": 1e-4,
        },
        maxiter=int(args.maxiter),
        maxfun=int(args.maxfun),
        verbose=False,
    )
    mb_dirty_rob = _compute_mass_balance_errors(
        res_dirty_rob.opt_setup.model, res_dirty_rob.opt_setup.state0, res_dirty_rob.opt_states, res_dirty_rob.opt_well_sols, dt_arr
    )
    arrs_dirty_rob = _extract_well_arrays(res_dirty_rob.opt_well_sols, n_wells)

    clean_eval_l2 = obj_base.evaluate(res_dirty_l2.opt_states, setup.schedule)
    clean_eval_rob = obj_base.evaluate(res_dirty_rob.opt_states, setup.schedule)
    dirty_stats["clean_heldout_misfit_l2"] = float(clean_eval_l2)
    dirty_stats["clean_heldout_misfit_robust"] = float(clean_eval_rob)
    print("[Run 4 - Dirty Stress] Plain L2 {:.2f}s (clean_misfit={:.4e}) vs Robust {:.2f}s (clean_misfit={:.4e})".format(
        res_dirty_l2.elapsed_s, clean_eval_l2, res_dirty_rob.elapsed_s, clean_eval_rob
    ), flush=True)

    # Derived curves & accuracy metrics
    curves_ref = _build_derived_curves(arrs_3d, well_names, well_signs)
    curves_uncal = _build_derived_curves(arrs_uncal, well_names, well_signs)
    curves_base = _build_derived_curves(arrs_base, well_names, well_signs)
    curves_joint = _build_derived_curves(arrs_joint, well_names, well_signs)
    curves_dirty_l2 = _build_derived_curves(arrs_dirty_l2, well_names, well_signs)
    curves_dirty_rob = _build_derived_curves(arrs_dirty_rob, well_names, well_signs)

    # Save CSVs (joint calibration parameters & combined history)
    param_fields = [
        "param_group", "index", "entity", "unit", "init_value", "cal_value",
        "multiplier", "box_lo", "box_hi", "mult_lo", "mult_hi", "at_lower_bound", "at_upper_bound",
    ]
    _write_csv(output_dir / "calibrated_parameters.csv", param_fields, res_joint.parameter_rows)

    hist_rows_combined: List[Dict[str, Any]] = []
    for scenario_name, res_obj in [
        ("baseline_l2", res_base),
        ("joint_robust_relperm", res_joint),
        ("dirty_l2", res_dirty_l2),
        ("dirty_robust", res_dirty_rob),
    ]:
        for r in res_obj.history_rows:
            row = dict(r)
            row["scenario"] = scenario_name
            hist_rows_combined.append(row)
    hist_fields = [
        "scenario", "record_type", "eval_idx", "iter_idx", "misfit",
        "data_misfit", "reg_loss", "grad_l2", "grad_linf", "eval_dt_s", "cumulative_cal_s",
    ]
    _write_csv(output_dir / "calibration_history.csv", hist_fields, hist_rows_combined)

    # Save trajectories.npz
    _atomic_save_npz(
        output_dir / "trajectories.npz",
        n_steps=np.array([n_steps], dtype=np.intp),
        dt=dt_arr,
        well_names=np.array(well_names),
        well_signs=well_signs,
        qWs_ref=arrs_3d["qWs"],
        qOs_ref=arrs_3d["qOs"],
        bhp_ref=arrs_3d["bhp"],
        qWs_uncal=arrs_uncal["qWs"],
        qOs_uncal=arrs_uncal["qOs"],
        bhp_uncal=arrs_uncal["bhp"],
        qWs_base=arrs_base["qWs"],
        qOs_base=arrs_base["qOs"],
        bhp_base=arrs_base["bhp"],
        qWs_joint=arrs_joint["qWs"],
        qOs_joint=arrs_joint["qOs"],
        bhp_joint=arrs_joint["bhp"],
        qWs_dirty_l2=arrs_dirty_l2["qWs"],
        qOs_dirty_l2=arrs_dirty_l2["qOs"],
        bhp_dirty_l2=arrs_dirty_l2["bhp"],
        qWs_dirty_rob=arrs_dirty_rob["qWs"],
        qOs_dirty_rob=arrs_dirty_rob["qOs"],
        bhp_dirty_rob=arrs_dirty_rob["bhp"],
        qWs_dirty_obs=obs_dirty.qWs,
        qOs_dirty_obs=obs_dirty.qOs,
        bhp_dirty_obs=obs_dirty.bhp,
        fw_dirty_obs=obs_dirty.fw,
    )

    plot_names = _generate_plots(
        plots_dir,
        t_days,
        curves_ref,
        curves_uncal,
        curves_base,
        curves_joint,
        curves_dirty_l2,
        curves_dirty_rob,
        res_base,
        res_joint,
        rp_spec,
    )

    core_hashes = _compute_core_hashes(REPO_ROOT)
    core_all_match = all(v["match"] for v in core_hashes.values())
    total_bench_s = time.time() - t_bench0

    def _cal_summary(r: CalibrationResult) -> Dict[str, Any]:
        return {
            "n_params": r.n_params,
            "n_evals": r.n_evals,
            "n_iters": r.n_iters,
            "misfit_init": r.misfit_init,
            "misfit_opt": r.misfit_opt,
            "data_misfit_init": r.data_misfit_init,
            "data_misfit_opt": r.data_misfit_opt,
            "reg_loss_opt": r.reg_loss_opt,
            "misfit_recompute_diff": r.misfit_recompute_diff,
            "rel_drop_pct": r.rel_drop_pct,
            "data_rel_drop_pct": r.data_rel_drop_pct,
            "elapsed_s": r.elapsed_s,
            "success": r.success,
            "line_search_aborted": r.line_search_aborted,
            "termination_reason": r.termination_reason,
            "init_relperm_values": r.init_relperm_values,
            "opt_relperm_values": r.opt_relperm_values,
        }

    metrics: Dict[str, Any] = {
        "meta": {
            "deck": str(args.deck),
            "ref_npz": str(args.ref_npz),
            "n_steps": n_steps,
            "total_days": float(np.sum(dt_days)),
            "nc": int(args.nc),
            "gpsnet_cells": int(gpsnet.model.G.cells.num),
            "n_edges": int(ntwrk.network.num_edges),
            "well_names": well_names,
            "prod_names": curves_ref["prod_names"],
            "inj_names": curves_ref["inj_names"],
        },
        "runtime": {
            "t_uncal_fwd_s": float(t_uncal_fwd_s),
            "t_cal_baseline_s": float(res_base.elapsed_s),
            "t_cal_joint_s": float(res_joint.elapsed_s),
            "t_cal_dirty_l2_s": float(res_dirty_l2.elapsed_s),
            "t_cal_dirty_robust_s": float(res_dirty_rob.elapsed_s),
            "total_benchmark_s": float(total_bench_s),
        },
        "solver_stats": {
            "uncal": {
                "failure": bool(rep_uncal["Failure"]),
                "n_steps": len(st_uncal),
                "total_iters": int(rep_uncal["TotalIterations"]),
                "total_cuts": int(rep_uncal["TotalCuts"]),
            },
            "baseline_l2": {
                "failure": bool(res_base.opt_report["Failure"]),
                "n_steps": len(res_base.opt_states),
                "total_iters": int(res_base.opt_report["TotalIterations"]),
                "total_cuts": int(res_base.opt_report["TotalCuts"]),
            },
            "joint_robust_relperm": {
                "failure": bool(res_joint.opt_report["Failure"]),
                "n_steps": len(res_joint.opt_states),
                "total_iters": int(res_joint.opt_report["TotalIterations"]),
                "total_cuts": int(res_joint.opt_report["TotalCuts"]),
            },
            "dirty_l2": {
                "failure": bool(res_dirty_l2.opt_report["Failure"]),
                "n_steps": len(res_dirty_l2.opt_states),
                "total_iters": int(res_dirty_l2.opt_report["TotalIterations"]),
                "total_cuts": int(res_dirty_l2.opt_report["TotalCuts"]),
            },
            "dirty_robust": {
                "failure": bool(res_dirty_rob.opt_report["Failure"]),
                "n_steps": len(res_dirty_rob.opt_states),
                "total_iters": int(res_dirty_rob.opt_report["TotalIterations"]),
                "total_cuts": int(res_dirty_rob.opt_report["TotalCuts"]),
            },
        },
        "mass_balance": {
            "uncal": {"water_rel_err": mb_uncal[0], "oil_rel_err": mb_uncal[1]},
            "baseline_l2": {"water_rel_err": mb_base[0], "oil_rel_err": mb_base[1]},
            "joint_robust_relperm": {"water_rel_err": mb_joint[0], "oil_rel_err": mb_joint[1]},
            "dirty_l2": {"water_rel_err": mb_dirty_l2[0], "oil_rel_err": mb_dirty_l2[1]},
            "dirty_robust": {"water_rel_err": mb_dirty_rob[0], "oil_rel_err": mb_dirty_rob[1]},
        },
        "calibrations": {
            "baseline_l2": _cal_summary(res_base),
            "joint_robust_relperm": _cal_summary(res_joint),
            "dirty_l2": _cal_summary(res_dirty_l2),
            "dirty_robust": _cal_summary(res_dirty_rob),
        },
        "accuracy": {
            "uncal": _evaluate_accuracy(curves_uncal, curves_ref, dt_days, well_names),
            "baseline_l2": _evaluate_accuracy(curves_base, curves_ref, dt_days, well_names),
            "joint_robust_relperm": _evaluate_accuracy(curves_joint, curves_ref, dt_days, well_names),
            "dirty_l2": _evaluate_accuracy(curves_dirty_l2, curves_ref, dt_days, well_names),
            "dirty_robust": _evaluate_accuracy(curves_dirty_rob, curves_ref, dt_days, well_names),
        },
        "dirty_data_stress": dirty_stats,
        "parameters_summary_joint": res_joint.parameter_summary,
        "core_solver_verification": {
            "all_match": bool(core_all_match),
            "files": core_hashes,
        },
        "plots": plot_names,
    }

    _atomic_write_json(output_dir / "metrics.json", metrics)
    _generate_report(output_dir / "REPORT.md", metrics, plot_names)
    print(
        "[Complete] Wrote REPORT.md, metrics.json, CSVs, trajectories.npz, and {} plots to {} in {:.2f}s".format(
            len(plot_names), output_dir, total_bench_s
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
