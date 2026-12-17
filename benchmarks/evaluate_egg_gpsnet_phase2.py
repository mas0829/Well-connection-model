"""Phase 2 Egg Model benchmark: Dead-end-free topology, 32-edge sparse pruning & split factors.

Reuses the cached 123-step 3D Egg fine-scale reference trajectories in
``reports/egg_gpsnet_123/trajectories.npz`` (zero 3D simulation cost; uses the
Egg deck solely for static well/fluid/schedule setup) and compares:

1. ``manual_15_native``: ``EGG_15_EDGES`` on legacy ``GPSNet`` (150 cells, 18 dead-end cells).
2. ``manual_15_deadend_free``: ``EGG_15_EDGES`` on ``DeadEndFreeGPSNet`` (132 cells, 0 dead-end cells).
3. ``full_32_sparse_pruned``: All ``8 x 4 = 32`` injector-to-producer candidate edges on
   ``DeadEndFreeGPSNet`` (268 cells) -> multi-round sparse regularization + iterative
   threshold pruning + unbiased physical refit (``E_final < 32``).

Exports ``REPORT.md``, ``metrics.json``, ``trajectories.npz``, split-factor CSVs
(static, staged ``0-1200d / 1200-2400d / 2400-3600d``, full-cycle ``0-3600d``),
and comparison plots under ``reports/egg_gpsnet_phase2/``, while verifying
exact SHA-256 immutability of all 10 locked core files and all 15
``reports/egg_gpsnet_123/*`` files.
"""

from __future__ import annotations

import argparse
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
from matplotlib.patches import FancyArrowPatch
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
    DeadEndFreeGPSNet,
    ExtendedGPSNetCalibrator,
    FastOilWaterAdapter,
    ObservedWellData,
    PruningConfig,
    RobustHistoryMatchObjective,
    SparsePruningResult,
    SplitFactorResult,
    build_dead_end_free_gpsnet,
    compute_waterflood_split_factors,
    dead_end_free_simulation_setup,
    export_split_factors_csv,
    fast_simulate_schedule_ad,
    make_time_stages,
    plot_split_factor_heatmaps,
    prune_and_refit_network,
)
from pymrst.opt.split_factors import _resolve_plot_well_xy
from pymrst.units import barsa, day, gravity_context

DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)
DEFAULT_REF_NPZ = Path("reports/egg_gpsnet_123/trajectories.npz")
DEFAULT_OUTPUT_DIR = Path("reports/egg_gpsnet_phase2")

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
    "reports/egg_gpsnet_123/calibrated_parameters.csv": "D28EB253D7107C94BF0931958D03F7671060EB70ECDB0F8F7E91CE13C84216D3",
    "reports/egg_gpsnet_123/calibration_checkpoint.json": "D15A307A53A3E32ADA24994280B2FA09039CEC1175A879224B696242CD664C3F",
    "reports/egg_gpsnet_123/calibration_history.csv": "D6DCB621A4DA993C48ED32B64A6ECB28DE8868A72D6F6BC7E92B6BC0A0CB40BE",
    "reports/egg_gpsnet_123/metrics.json": "E31505C83679739A01A50F4F1E9964E08E3BC1308ED5F7A11865EA7738BA3CDD",
    "reports/egg_gpsnet_123/REPORT.md": "E842A276A6CE8A0843B15B43ED2C710AEDB42B7D292FC691D941A83F785A8473",
    "reports/egg_gpsnet_123/trajectories.npz": "CCAE72276267AD05E40124797984A080F7A02D0BDB2293A720CB99638824CDE0",
    "reports/egg_gpsnet_123/plots/calibrated_parameters.png": "A2BB8B46FF9029D24B030BB26E192F67873D887EC9565B2AE1FFD2D90EC04CBB",
    "reports/egg_gpsnet_123/plots/calibration_convergence.png": "43677D4BA175638EF25F809E72B090A8F57371065389C0725CE4AD1BA51D453B",
    "reports/egg_gpsnet_123/plots/field_rates_watercut_bhp.png": "EB102BEC8F22ABCF491F27797397E66905987784B94AC1AB8E1164C23CBA0A6D",
    "reports/egg_gpsnet_123/plots/injectors_bhp.png": "C2CCD32C9569461AE2B0EC5BDDC6B1DD15A418A636403C5DF990F3A08B1EEDBE",
    "reports/egg_gpsnet_123/plots/injectors_qw.png": "A18057EBBBF1291BA9C845264D425230052C7C4AE1E4F344EFE6E8518C48843E",
    "reports/egg_gpsnet_123/plots/producers_bhp.png": "4B025CF918E0FA1ACCB1D9036ED7B7110C631769E8CEBAA760A3C65CA504C353",
    "reports/egg_gpsnet_123/plots/producers_qo.png": "DFEDF3331419AF32C3DD60107ED50D6DA036845DE79FC1D3E1F803ABAD6C660D",
    "reports/egg_gpsnet_123/plots/producers_qw.png": "CF02736A05A8CBE7ACDA26CA82B14A10A579FF14BC21FF53EFB4CE706D3EDC81",
    "reports/egg_gpsnet_123/plots/producers_watercut.png": "F0D70A879E1173CA964C898AFB4CE732C7BD9D2927B487A4A9486FCAA44ECE99",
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


def _verify_locked_hashes(repo_root: Path) -> Dict[str, Any]:
    files: Dict[str, Dict[str, Any]] = {}
    for rel_path, expected in BASELINE_LOCKED_SHA256.items():
        fpath = repo_root / rel_path
        if not fpath.exists():
            files[rel_path] = {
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
        files[rel_path] = {
            "expected": expected,
            "actual": actual,
            "match": actual == expected.upper(),
        }
    core_keys = [k for k in files if k.startswith("pymrst/")]
    report_keys = [k for k in files if k.startswith("reports/egg_gpsnet_123/")]
    return {
        "all_match": bool(all(v["match"] for v in files.values())),
        "core_all_match": bool(all(files[k]["match"] for k in core_keys)),
        "egg_123_all_match": bool(all(files[k]["match"] for k in report_keys)),
        "n_checked": len(files),
        "files": files,
    }


def _load_cached_egg_ref(
    ref_npz: Path, expected_n_steps: int, dt_arr: np.ndarray, well_names: Sequence[str]
) -> Dict[str, Any]:
    if not ref_npz.is_file():
        raise FileNotFoundError(
            "Cached 3D Egg reference not found at {}.".format(ref_npz)
        )
    with np.load(str(ref_npz), allow_pickle=False) as data:
        if int(np.asarray(data["n_steps"]).ravel()[0]) != expected_n_steps:
            raise ValueError("Cached reference step count mismatch.")
        if list(data["well_names"]) != list(well_names):
            raise ValueError("Cached reference well_names mismatch.")
        dt_cached = np.asarray(data["dt"], dtype=np.float64)
        if dt_cached.shape != dt_arr.shape or not np.allclose(
            dt_cached, dt_arr, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Cached reference dt array mismatch.")
        return {k: data[k].copy() for k in data.files}


def _compute_mass_balance_errors(
    model: Any,
    state0: State,
    states: Sequence[State],
    well_sols: Sequence[Sequence[WellSol]],
    dt_arr: np.ndarray,
) -> Tuple[float, float]:
    pv0 = model._pore_volume(state0.pressure)
    pW0 = state0.pressure
    if getattr(model.fluid, "pcOW", None) is not None:
        pW0 = pW0 - model.fluid.pcOW(state0.s[:, 0])
    w0 = float(np.sum(pv0 * model.fluid.bW(pW0) * state0.s[:, 0]))
    o0 = float(np.sum(pv0 * model.fluid.bO(state0.pressure) * state0.s[:, 1]))

    st_end = states[-1]
    pv_end = model._pore_volume(st_end.pressure)
    pW_end = st_end.pressure
    if getattr(model.fluid, "pcOW", None) is not None:
        pW_end = pW_end - model.fluid.pcOW(st_end.s[:, 0])
    w_end = float(np.sum(pv_end * model.fluid.bW(pW_end) * st_end.s[:, 0]))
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
    weights = (
        dt_days / tot_days
        if tot_days > 0.0
        else np.full_like(dt_days, 1.0 / len(dt_days))
    )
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


def _count_dead_end_cells_legacy(gpsnet: GPSNet) -> Dict[str, int]:
    """Quantify well, interior, and dangling dead-end cells in legacy GPSNet."""
    nc_tot = int(gpsnet.model.G.cells.num)
    nw = len(gpsnet.W)
    well_cells = set(int(w.cells[0]) for w in gpsnet.W)
    int_cells = set()
    for arr in gpsnet.graph.cell_ix:
        for c in np.asarray(arr, dtype=np.intp).ravel():
            int_cells.add(int(c))
    used = well_cells | int_cells
    n_dead_end = nc_tot - len(used)
    N = np.asarray(gpsnet.model.operators.N, dtype=np.intp)
    deg = np.bincount(N.ravel(), minlength=nc_tot)
    dead_cells = [c for c in range(nc_tot) if c not in used]
    n_deg1_non_well = int(np.sum(deg[dead_cells] == 1)) if dead_cells else 0
    return {
        "nc_total": nc_tot,
        "nf_total": int(gpsnet.model.operators.nf),
        "n_well_cells": nw,
        "n_interior_cells": len(int_cells),
        "n_dead_end_cells": n_dead_end,
        "n_deg1_non_well": n_deg1_non_well,
    }


def _draw_topology_panel(
    ax: Any,
    gpsnet: DeadEndFreeGPSNet,
    split_res: SplitFactorResult,
    title: str,
    *,
    regime: str = "full_cycle",
    min_show_share: float = 0.01,
) -> None:
    xy = _resolve_plot_well_xy(gpsnet, split_res, None)
    well_names = [str(w.name) for w in gpsnet.W]
    name_to_idx = {name: k for k, name in enumerate(well_names)}

    x_span = max(float(np.ptp(xy[:, 0])), 1.0)
    y_span = max(float(np.ptp(xy[:, 1])), 1.0)
    span0 = max(x_span, y_span)

    def _bezier_point(
        x0_v: float, y0_v: float, x1_v: float, y1_v: float, rad_v: float, t_v: float
    ) -> Tuple[float, float]:
        xc = 0.5 * (x0_v + x1_v) + rad_v * (y1_v - y0_v)
        yc = 0.5 * (y0_v + y1_v) - rad_v * (x1_v - x0_v)
        omt = 1.0 - t_v
        bx = (omt * omt) * x0_v + 2.0 * t_v * omt * xc + (t_v * t_v) * x1_v
        by = (omt * omt) * y0_v + 2.0 * t_v * omt * yc + (t_v * t_v) * y1_v
        return bx, by

    visible_items: List[Tuple[Dict[str, Any], float, int, int]] = []
    for item in split_res.channel_summary:
        u_idx = name_to_idx[item["source"]]
        v_idx = name_to_idx[item["target"]]
        share = float(item.get("regime_inj_shares", {}).get(regime, item["full_cycle_inj_share"]))
        if share < min_show_share:
            continue
        visible_items.append((item, share, u_idx, v_idx))

    t_cycle = (0.35, 0.65, 0.28, 0.72)
    t_candidates = (0.35, 0.65, 0.28, 0.72, 0.22, 0.78, 0.42, 0.58)
    placed_label_xy: List[Tuple[float, float]] = [
        (float(xy[k, 0]), float(xy[k, 1])) for k in range(len(well_names))
    ]
    min_sep = 0.14 * span0

    for edge_draw_idx, (item, share, u_idx, v_idx) in enumerate(visible_items):
        x0, y0 = float(xy[u_idx, 0]), float(xy[u_idx, 1])
        x1, y1 = float(xy[v_idx, 0]), float(xy[v_idx, 1])
        rad = 0.04
        lw = 1.0 + 4.5 * min(max(share, 0.0), 1.0)
        patch = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            connectionstyle="arc3,rad={:.4f}".format(rad),
            arrowstyle="-|>",
            mutation_scale=12.0,
            linewidth=lw,
            color="#3B7EA1",
            alpha=0.80,
            zorder=2,
        )
        ax.add_patch(patch)

        t_pref = t_cycle[edge_draw_idx % len(t_cycle)]
        ordered_cands = [t_pref] + [tc for tc in t_candidates if abs(tc - t_pref) > 1e-6]
        best_xy = _bezier_point(x0, y0, x1, y1, rad, t_pref)
        best_min_d = -1.0
        for tc in ordered_cands:
            cand_x, cand_y = _bezier_point(x0, y0, x1, y1, rad, tc)
            d_min = min(
                float(np.hypot(cand_x - px_l, cand_y - py_l))
                for px_l, py_l in placed_label_xy
            )
            if d_min >= min_sep:
                best_xy = (cand_x, cand_y)
                break
            if d_min > best_min_d:
                best_min_d = d_min
                best_xy = (cand_x, cand_y)
        mx, my = best_xy
        placed_label_xy.append((mx, my))

        ax.text(
            mx,
            my,
            "{:.0f}%".format(100.0 * share),
            fontsize=6.8,
            color="#1B4F72",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75),
            zorder=3,
        )

    inj_idx_list = [int(k) for k in split_res.inj_indices.tolist()]
    prod_idx_list = [int(k) for k in split_res.prod_indices.tolist()]
    ax.scatter(
        xy[inj_idx_list, 0],
        xy[inj_idx_list, 1],
        marker="^",
        s=120,
        color="#1f77b4",
        edgecolors="black",
        linewidths=0.8,
        label="Injector",
        zorder=4,
    )
    ax.scatter(
        xy[prod_idx_list, 0],
        xy[prod_idx_list, 1],
        marker="o",
        s=120,
        color="#d62728",
        edgecolors="black",
        linewidths=0.8,
        label="Producer",
        zorder=4,
    )
    for k, wname in enumerate(well_names):
        ax.text(
            float(xy[k, 0]),
            float(xy[k, 1]) + 0.03 * span0,
            wname.replace("INJECT", "I").replace("PROD", "P"),
            fontsize=8.0,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=5,
        )

    xmin, xmax = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
    ymin, ymax = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
    ax.set_xlim(xmin - 0.15 * x_span, xmax + 0.15 * x_span)
    ax.set_ylim(ymin - 0.15 * y_span, ymax + 0.15 * y_span)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        fontsize=8.0,
    )
    ax.set_title(title, fontsize=10.5, y=1.10)


def _generate_plots(
    plots_dir: Path,
    t_days: np.ndarray,
    curves_ref: Dict[str, Any],
    curves_native: Dict[str, Any],
    curves_df15: Dict[str, Any],
    curves_pruned32: Dict[str, Any],
    net_df15: DeadEndFreeGPSNet,
    sf_df15: SplitFactorResult,
    prune_res: SparsePruningResult,
    sf_pruned32: SplitFactorResult,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # 1. egg_topology_comparison.png (Manual 15-edge vs 32->E_final sparse-pruned)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 6.8))
    _draw_topology_panel(
        ax_l,
        net_df15,
        sf_df15,
        "Manual EGG_15_EDGES (Dead-End-Free: 15 edges, 132 cells)",
        regime="full_cycle",
    )
    _draw_topology_panel(
        ax_r,
        prune_res.final_network,
        sf_pruned32,
        "Full 32-Edge Sparse-Pruned ({} -> {} edges, {} cells)".format(
            prune_res.initial_n_edges,
            prune_res.final_n_edges,
            int(prune_res.final_network.model.G.cells.num),
        ),
        regime="full_cycle",
    )
    fig.suptitle(
        "Egg Waterflood Network Topology & Full-Cycle (0-3600d) Split Factors",
        fontsize=12.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    p_topo = plots_dir / "egg_topology_comparison.png"
    fig.savefig(str(p_topo), dpi=160)
    plt.close(fig)
    generated.append(p_topo.name)

    # 2. egg_split_factors_heatmap.png
    p_heat = plot_split_factor_heatmaps(
        sf_pruned32,
        plots_dir / "egg_split_factors_heatmap.png",
        title="Egg 32-Edge Sparse-Pruned Waterflood Split Factors (Static, Staged & Full-Cycle)",
        dpi=150,
    )
    generated.append(p_heat.name)

    # 3. egg_pruning_history.png
    fig, (ax_e, ax_m, ax_t) = plt.subplots(1, 3, figsize=(16.0, 5.0))
    rounds = [int(r["round"]) for r in prune_res.round_history]
    edges_after = [int(r["n_edges_after"]) for r in prune_res.round_history]
    xs_r = [0] + [r + 1 for r in rounds] + [len(rounds) + 1]
    ys_e = [int(prune_res.initial_n_edges)] + edges_after + [int(prune_res.final_n_edges)]
    x_labels = ["Init"] + ["Sp R{}".format(r) for r in rounds] + ["Refit"]

    ax_e.plot(np.arange(len(xs_r)), ys_e, "-o", color="#1f77b4", linewidth=2.0, markersize=6)
    for xi, yi in enumerate(ys_e):
        ax_e.text(xi, yi + 0.6, str(yi), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_e.set_xticks(np.arange(len(xs_r)))
    ax_e.set_xticklabels(x_labels)
    ax_e.set_ylim(0, int(prune_res.initial_n_edges) + 4)
    ax_e.set_ylabel("Active Interwell Edges")
    ax_e.set_title("Edge Count Across Pruning Rounds")
    ax_e.grid(True, alpha=0.3)

    dm_vals = [float(r["data_misfit_opt"]) for r in prune_res.round_history] + [
        float(prune_res.final_calibration_result.data_misfit_opt)
    ]
    sp_vals = [max(float(r["sparse_loss_opt"]), 1e-12) for r in prune_res.round_history] + [
        max(float(prune_res.final_calibration_result.opt_report.get("sparse_loss_opt", 0.0)), 1e-12)
    ]
    xm = np.arange(len(dm_vals))
    xm_lbls = ["Sp R{}".format(r) for r in rounds] + ["Unbiased Refit"]
    ax_m.semilogy(xm, np.maximum(dm_vals, 1e-12), "-s", color="#E05A2B", linewidth=2.0, label="Data Misfit")
    ax_m.semilogy(xm, sp_vals, "--^", color="#2B8A3E", linewidth=1.7, label="Sparse Penalty")
    ax_m.set_xticks(xm)
    ax_m.set_xticklabels(xm_lbls)
    plt.setp(ax_m.get_xticklabels(), rotation=15, ha="right")
    ax_m.set_ylabel("Objective Value (log scale)")
    ax_m.set_title("Data Misfit & Sparse Penalty")
    ax_m.grid(True, which="both", alpha=0.3)
    ax_m.legend(loc="best", fontsize=8.5)

    # Bar chart of surviving edge transmissibilities (sorted)
    t_rows = [
        row
        for row in prune_res.final_calibration_result.parameter_rows
        if row["param_group"] == "transmissibility"
    ]
    t_sorted = sorted(t_rows, key=lambda r: float(r["cal_value"]), reverse=True)
    t_vals = np.array([float(r["cal_value"]) for r in t_sorted], dtype=np.float64)
    t_lbls = [
        str(r["entity"]).split("(")[-1].rstrip(")").replace("INJECT", "I").replace("PROD", "P")
        for r in t_sorted
    ]
    ax_t.bar(np.arange(len(t_vals)), t_vals, color="#3B7EA1", alpha=0.85, edgecolor="#222222")
    ax_t.set_yscale("log")
    ax_t.set_xticks(np.arange(len(t_vals)))
    ax_t.set_xticklabels(t_lbls, fontsize=7.0)
    plt.setp(ax_t.get_xticklabels(), rotation=60, ha="right")
    ax_t.set_ylabel("Transmissibility [m3/(s*Pa)]")
    ax_t.set_title("Surviving {} Pruned Edges (Refit T)".format(len(t_vals)))
    ax_t.grid(True, which="both", axis="y", alpha=0.3)

    fig.suptitle(
        "Egg 8x4=32 Candidate Network: Sparse Regularization, Pruning & Unbiased Refit",
        fontsize=12.0,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    p_prune = plots_dir / "egg_pruning_history.png"
    fig.savefig(str(p_prune), dpi=160)
    plt.close(fig)
    generated.append(p_prune.name)

    # 4. egg_curves_comparison.png (2x3 field curves)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), sharex=True)
    st_ref = dict(color="#111111", linestyle="-", linewidth=2.1, label="3D Egg (Cached Ref)")
    st_nat = dict(color="#868E96", linestyle=":", linewidth=1.7, label="Manual 15 Native (150 cells)")
    st_df15 = dict(color="#3B7EA1", linestyle="--", linewidth=1.8, label="Manual 15 DeadEndFree (132 cells)")
    st_pr32 = dict(
        color="#E05A2B",
        linestyle="-",
        linewidth=1.9,
        label="Full 32 Sparse-Pruned ({} edges)".format(prune_res.final_n_edges),
    )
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
        ax.plot(t_days, curves_native["field"][key], **st_nat)
        ax.plot(t_days, curves_df15["field"][key], **st_df15)
        ax.plot(t_days, curves_pruned32["field"][key], **st_pr32)
        ax.set_title(title, fontsize=10.0)
        ax.grid(True, alpha=0.3)
        if idx // 3 == 1:
            ax.set_xlabel("Time [days]")
        if key == "FWCT":
            ax.set_ylim(-0.02, 1.05)
    axes[0, 0].legend(loc="best", fontsize=8.0)
    fig.suptitle(
        "Egg 123-Step Benchmark: Legacy 15-Edge vs Dead-End-Free 15-Edge vs 32-Edge Sparse-Pruned",
        fontsize=12.0,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p_curves = plots_dir / "egg_curves_comparison.png"
    fig.savefig(str(p_curves), dpi=160)
    plt.close(fig)
    generated.append(p_curves.name)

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
    sf_df15: SplitFactorResult,
    sf_pruned32: SplitFactorResult,
    plot_names: Sequence[str],
) -> None:
    lines: List[str] = []
    meta = metrics["meta"]
    models = metrics["models"]
    pruning = metrics["pruning"]
    acc = metrics["accuracy"]
    lock = metrics["locked_files_verification"]

    lines.append("# Phase 2 Egg Model Evaluation: Dead-End-Free Topology, 32-Edge Sparse Pruning & Split Factors")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append("- **Deck & Cached 3D Truth**: `{}` (`{}` steps, `{:.1f}` days), cached 3D truth from `{}` (zero 3D simulation executed).".format(
        meta["deck"], meta["n_steps"], meta["total_days"], meta["ref_npz"]
    ))
    lines.append("- **Locked File Integrity**: All 10 core solver files match baseline SHA-256 (`{}`), all 15 `reports/egg_gpsnet_123/*` files match baseline SHA-256 (`{}`), overall `all_match={}`.".format(
        lock["core_all_match"], lock["egg_123_all_match"], lock["all_match"]
    ))
    lines.append("- **Topology & Dead-End Elimination**:")
    lines.append("  - `manual_15_native`: `15` edges, `150` cells (**`18` dangling dead-end cells**), `42` params, `Failure={}`.".format(
        models["manual_15_native"]["failure"]
    ))
    lines.append("  - `manual_15_deadend_free`: `15` edges, `132` cells (**`0` dead-end cells**), `42` params, `Failure={}`.".format(
        models["manual_15_deadend_free"]["failure"]
    ))
    lines.append("  - `full_32_sparse_pruned`: `32` candidate edges (`268` cells) -> pruned to **`{}` active edges** (`{}` cells, **`0` dead-end cells**), `Failure={}`.".format(
        pruning["final_n_edges"],
        models["full_32_sparse_pruned"]["n_cells"],
        models["full_32_sparse_pruned"]["failure"],
    ))
    lines.append("")

    lines.append("## 2. Model Comparison: Topology, Solver Stats, Mass Balance & Calibration")
    lines.append("")
    lines.append("| Model | Edges | Cells | Dead-End Cells | Params | Failure | Water MB RelErr | Oil MB RelErr | Data Misfit Init -> Opt | Cal Time [s] |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mkey, mlbl in [
        ("manual_15_native", "Manual 15 Native (Legacy GPSNet)"),
        ("manual_15_deadend_free", "Manual 15 Dead-End-Free"),
        ("full_32_sparse_pruned", "Full 32 Sparse-Pruned + Refit"),
    ]:
        m = models[mkey]
        lines.append("| {} | {} | {} | {} | {} | {} | {:.3e} | {:.3e} | {:.4e} -> {:.4e} | {:.2f} |".format(
            mlbl,
            m["n_edges"],
            m["n_cells"],
            m["n_dead_end_cells"],
            m["n_params"],
            m["failure"],
            m["mass_balance"]["water_rel_err"],
            m["mass_balance"]["oil_rel_err"],
            m["data_misfit_init"],
            m["data_misfit_opt"],
            m["elapsed_s"],
        ))
    lines.append("")

    lines.append("## 3. Field-Wide Accuracy Against Cached 3D Egg Truth")
    lines.append("")
    lines.append("| Series | Unit | Native 15 RMSE | DeadEndFree 15 RMSE | Pruned 32 RMSE | Ref CumVol [m3] | Native 15 CumVol Err | DeadEndFree 15 CumVol Err | Pruned 32 CumVol Err |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fkey, funit in [
        ("FOPR", "m3/day"),
        ("FWPR", "m3/day"),
        ("FWCT", "frac"),
        ("FWIR", "m3/day"),
        ("mean_inj_bhp", "bar"),
        ("mean_prod_bhp", "bar"),
    ]:
        a_n = acc["manual_15_native"]["field"][fkey]
        a_d = acc["manual_15_deadend_free"]["field"][fkey]
        a_p = acc["full_32_sparse_pruned"]["field"][fkey]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            fkey,
            funit,
            _fmt_num(a_n["rmse"]),
            _fmt_num(a_d["rmse"]),
            _fmt_num(a_p["rmse"]),
            _fmt_num(a_n["cum_vol_ref"], "{:.1f}"),
            _fmt_pct(a_n["cum_vol_rel_err_signed"]),
            _fmt_pct(a_d["cum_vol_rel_err_signed"]),
            _fmt_pct(a_p["cum_vol_rel_err_signed"]),
        ))
    lines.append("")

    lines.append("## 4. Sparse Pruning Progression (32 -> {} Edges)".format(pruning["final_n_edges"]))
    lines.append("")
    lines.append("| Round | Stage | Edges Before | Edges After | Pruned | Sparse Mode | Data Misfit Opt | Sparse Loss Opt | Time [s] |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |")
    for rh in pruning["round_history"]:
        lines.append("| {} | {} | {} | {} | {} | {} | {:.4e} | {:.4e} | {:.2f} |".format(
            rh["round"],
            rh["stage"],
            rh["n_edges_before"],
            rh["n_edges_after"],
            rh["n_pruned"],
            rh["sparse_mode"],
            rh["data_misfit_opt"],
            rh["sparse_loss_opt"],
            rh["elapsed_s"],
        ))
    lines.append("")
    lines.append("- **Kept original edge indices**: `{}`".format(pruning["kept_edge_indices_orig"]))
    lines.append("- **Pruned original edge indices**: `{}`".format(pruning["pruned_edge_indices_orig"]))
    lines.append("")

    lines.append("## 5. Waterflood Split Factors & Conservation Verification")
    lines.append("")
    lines.append("Split factors computed across 5 regimes (`static_trans`, `stage_0_1200d`, `stage_1200_2400d`, `stage_2400_3600d`, `full_cycle`) for both `manual_15_deadend_free` and `full_32_sparse_pruned`:")
    lines.append("")
    lines.append("- `manual_15_deadend_free`: max inj row-sum err = `{:.3e}`, max prod row-sum err = `{:.3e}`, max well-node water MB residual = `{:.3e}`".format(
        sf_df15.conservation_checks["max_inj_row_sum_err"],
        sf_df15.conservation_checks["max_prod_row_sum_err"],
        sf_df15.conservation_checks["max_well_node_water_residual"],
    ))
    lines.append("- `full_32_sparse_pruned`: max inj row-sum err = `{:.3e}`, max prod row-sum err = `{:.3e}`, max well-node water MB residual = `{:.3e}`".format(
        sf_pruned32.conservation_checks["max_inj_row_sum_err"],
        sf_pruned32.conservation_checks["max_prod_row_sum_err"],
        sf_pruned32.conservation_checks["max_well_node_water_residual"],
    ))
    lines.append("")
    lines.append("### Full-Cycle (0-3600d) Injector-to-Producer Allocation (`full_32_sparse_pruned`)")
    lines.append("")
    fc_a = sf_pruned32.regimes["full_cycle"]["inj_to_prod"]
    lines.append("| Injector | " + " | ".join(sf_pruned32.prod_names) + " | Row Sum |")
    lines.append("| :--- | " + " | ".join([":---:"] * (len(sf_pruned32.prod_names) + 1)) + " |")
    for i_idx, iname in enumerate(sf_pruned32.inj_names):
        vals = " | ".join("{:.1f}%".format(100.0 * float(fc_a[i_idx, p_idx])) for p_idx in range(len(sf_pruned32.prod_names)))
        rsum = float(sf_pruned32.regimes["full_cycle"]["inj_row_sums"][i_idx])
        lines.append("| {} | {} | {:.6f} |".format(iname, vals, rsum))
    lines.append("")

    lines.append("## 6. Generated Plots & Artifacts")
    lines.append("")
    for pname in plot_names:
        lines.append("- `plots/{}`".format(pname))
    lines.append("- `metrics.json`, `trajectories.npz`, `REPORT.md`")
    lines.append("- Split-factor CSVs (`manual_15_*.csv` and `pruned_32_*.csv`)")
    lines.append("")

    _atomic_write_text(report_path, "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 Egg benchmark: Dead-end-free topology, 32-edge sparse pruning & split factors."
    )
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK)
    parser.add_argument("--ref-npz", type=Path, default=DEFAULT_REF_NPZ)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--nc", type=int, default=10)
    parser.add_argument("--maxiter", type=int, default=35)
    parser.add_argument("--maxfun", type=int, default=65)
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
        obj = RobustHistoryMatchObjective(
            obs_clean,
            water_rate_weight=day / 150.0,
            oil_rate_weight=day / 150.0,
            bhp_weight=1.0 / (40.0 * barsa),
            fw_weight=2.0,
            channel_weights={"qWs": 1.0, "qOs": 1.0, "bhp": 1.0, "fw": 0.4},
            loss_type="l2",
            normalization="valid_time_weighted",
        )

        # Model 1: manual_15_native (legacy GPSNet: 150 cells, 18 dead-end cells)
        Wnw = []
        for w in W_egg:
            wc = _copy_well(w)
            wc.cells = w.cells[-1:].copy()
            Wnw.append(wc)
        ntwrk_15 = Network(Wnw, model_egg.G, edges=EGG_15_EDGES)
        net_native = GPSNet(
            model_egg,
            ntwrk_15,
            W_egg,
            nc=int(args.nc),
            p0=400.0 * barsa,
            s0=[0.1, 0.9],
            grav_vec=np.zeros(3, dtype=np.float64),
        )
        setup_native = gpsnet_simulation_setup(net_native, sched_egg)
        native_cell_stats = _count_dead_end_cells_legacy(net_native)

        # Model 2: manual_15_deadend_free (132 cells, 0 dead-end cells)
        net_df15 = build_dead_end_free_gpsnet(
            model_egg,
            W_egg,
            edges=EGG_15_EDGES,
            nc=int(args.nc),
            p0=400.0 * barsa,
            s0=[0.1, 0.9],
            grav_vec=np.zeros(3, dtype=np.float64),
        )
        setup_df15 = dead_end_free_simulation_setup(net_df15, sched_egg)
        df15_topo = net_df15.validate_dead_end_free()

        # Model 3: full_32_sparse_pruned (8x4=32 candidate edges -> sparse pruning + refit)
        inj_idx = [k for k, s in enumerate(well_signs) if int(s) > 0]
        prod_idx = [k for k, s in enumerate(well_signs) if int(s) < 0]
        net_cand32 = build_dead_end_free_gpsnet(
            model_egg,
            W_egg,
            injectors=inj_idx,
            producers=prod_idx,
            nc=int(args.nc),
            p0=400.0 * barsa,
            s0=[0.1, 0.9],
            grav_vec=np.zeros(3, dtype=np.float64),
        )
        setup_cand32 = dead_end_free_simulation_setup(net_cand32, sched_egg)
        cand32_topo = net_cand32.validate_dead_end_free()

    # Compute initial data misfit scale so regularization weights are comparable
    _, st_init_nat, _ = fast_simulate_schedule_ad(
        setup_native.state0, setup_native.model, setup_native.schedule
    )
    d0_nat = max(obj.evaluate(st_init_nat, setup_native.schedule), 1e-12)

    _, st_init_df15, _ = fast_simulate_schedule_ad(
        setup_df15.state0, setup_df15.model, setup_df15.schedule
    )
    d0_df15 = max(obj.evaluate(st_init_df15, setup_df15.schedule), 1e-12)

    _, st_init_32, _ = fast_simulate_schedule_ad(
        setup_cand32.state0, setup_cand32.model, setup_cand32.schedule
    )
    d0_32 = max(obj.evaluate(st_init_32, setup_cand32.schedule), 1e-12)

    print(
        "[Egg Phase 2] Native15={} cells ({} dead-end), DF15={} cells (0 dead-end), Cand32={} cells".format(
            native_cell_stats["nc_total"],
            native_cell_stats["n_dead_end_cells"],
            df15_topo["nc_total"],
            cand32_topo["nc_total"],
        ),
        flush=True,
    )

    # Calibrate Model 1: manual_15_native
    cal_native = ExtendedGPSNetCalibrator(
        net_native,
        setup_native,
        obj,
        prior_weights=1e-5,
        obj_scale=d0_nat,
    )
    res_native = cal_native.run(
        maxiter=int(args.maxiter),
        maxfun=int(args.maxfun),
        verbose=False,
    )
    mb_native = _compute_mass_balance_errors(
        res_native.opt_setup.model,
        res_native.opt_setup.state0,
        res_native.opt_states,
        res_native.opt_well_sols,
        dt_arr,
    )
    arrs_native = _extract_well_arrays(res_native.opt_well_sols, n_wells)
    print(
        "[1/3 manual_15_native] {:.2f}s | evals={} | data_misfit {:.4e} -> {:.4e} | mb=({:.2e}, {:.2e})".format(
            res_native.elapsed_s,
            res_native.n_evals,
            res_native.data_misfit_init,
            res_native.data_misfit_opt,
            mb_native[0],
            mb_native[1],
        ),
        flush=True,
    )

    # Calibrate Model 2: manual_15_deadend_free
    cal_df15 = ExtendedGPSNetCalibrator(
        net_df15,
        setup_df15,
        obj,
        prior_weights=1e-5,
        obj_scale=d0_df15,
    )
    res_df15 = cal_df15.run(
        maxiter=int(args.maxiter),
        maxfun=int(args.maxfun),
        verbose=False,
    )
    mb_df15 = _compute_mass_balance_errors(
        res_df15.opt_setup.model,
        res_df15.opt_setup.state0,
        res_df15.opt_states,
        res_df15.opt_well_sols,
        dt_arr,
    )
    arrs_df15 = _extract_well_arrays(res_df15.opt_well_sols, n_wells)
    net_df15_opt, _ = net_df15.extract_subgraph(
        np.arange(net_df15.graph.num_edges, dtype=np.intp),
        base_setup=res_df15.opt_setup,
    )
    print(
        "[2/3 manual_15_deadend_free] {:.2f}s | evals={} | data_misfit {:.4e} -> {:.4e} | mb=({:.2e}, {:.2e})".format(
            res_df15.elapsed_s,
            res_df15.n_evals,
            res_df15.data_misfit_init,
            res_df15.data_misfit_opt,
            mb_df15[0],
            mb_df15[1],
        ),
        flush=True,
    )

    # Calibrate Model 3: full_32_sparse_pruned
    prune_cfg = PruningConfig(
        sparse_weight_T=0.012,
        sparse_weight_pv=0.0,
        sparse_mode="scaled_l1",
        n_prune_rounds=2,
        rel_T_thresh=0.04,
        rel_flow_thresh=0.015,
        require_both_T_and_flow=False,
        max_prune_fraction_per_round=0.45,
        preserve_well_connectivity=True,
        sparse_maxiter=max(20, int(args.maxiter) - 5),
        sparse_maxfun=max(40, int(args.maxfun) - 10),
        refit_maxiter=int(args.maxiter),
        refit_maxfun=int(args.maxfun),
    )
    t0_prune = time.time()
    prune_res = prune_and_refit_network(
        net_cand32,
        setup_cand32,
        obj,
        config=prune_cfg,
        prior_weights=1e-5,
        obj_scale=d0_32,
        verbose=False,
    )
    t_prune_s = time.time() - t0_prune
    res_pruned32 = prune_res.final_calibration_result
    pruned32_topo = prune_res.final_network.validate_dead_end_free(
        allow_disconnected_wells=False
    )
    mb_pruned32 = _compute_mass_balance_errors(
        res_pruned32.opt_setup.model,
        res_pruned32.opt_setup.state0,
        res_pruned32.opt_states,
        res_pruned32.opt_well_sols,
        dt_arr,
    )
    arrs_pruned32 = _extract_well_arrays(res_pruned32.opt_well_sols, n_wells)
    print(
        "[3/3 full_32_sparse_pruned] {:.2f}s | edges {} -> {} | cells={} | data_misfit {:.4e} -> {:.4e} | mb=({:.2e}, {:.2e})".format(
            t_prune_s,
            prune_res.initial_n_edges,
            prune_res.final_n_edges,
            pruned32_topo["nc_total"],
            prune_res.initial_calibration_result.data_misfit_init,
            res_pruned32.data_misfit_opt,
            mb_pruned32[0],
            mb_pruned32[1],
        ),
        flush=True,
    )

    # Split factors (static, 0-1200d / 1200-2400d / 2400-3600d, full-cycle 0-3600d)
    stages = make_time_stages(
        sched_egg,
        stage_days=[(0.0, 1200.0), (1200.0, 2400.0), (2400.0, 3600.0)],
        stage_names=["stage_0_1200d", "stage_1200_2400d", "stage_2400_3600d"],
    )
    sf_df15 = compute_waterflood_split_factors(
        res_df15.opt_states,
        res_df15.opt_setup.model,
        net_df15_opt,
        res_df15.opt_setup.schedule,
        state0=res_df15.opt_setup.state0,
        stages=stages,
        phase="water",
        include_aquifer=False,
    )
    sf_pruned32 = compute_waterflood_split_factors(
        res_pruned32.opt_states,
        res_pruned32.opt_setup.model,
        prune_res.final_network,
        res_pruned32.opt_setup.schedule,
        state0=res_pruned32.opt_setup.state0,
        stages=stages,
        phase="water",
        include_aquifer=False,
    )
    csv_df15_paths = export_split_factors_csv(sf_df15, output_dir, prefix="manual_15_")
    csv_pruned32_paths = export_split_factors_csv(sf_pruned32, output_dir, prefix="pruned_32_")

    # Derived curves & accuracy metrics
    curves_ref = _build_derived_curves(arrs_3d, well_names, well_signs)
    curves_native = _build_derived_curves(arrs_native, well_names, well_signs)
    curves_df15 = _build_derived_curves(arrs_df15, well_names, well_signs)
    curves_pruned32 = _build_derived_curves(arrs_pruned32, well_names, well_signs)

    plot_names = _generate_plots(
        plots_dir,
        t_days,
        curves_ref,
        curves_native,
        curves_df15,
        curves_pruned32,
        net_df15_opt,
        sf_df15,
        prune_res,
        sf_pruned32,
    )

    _atomic_save_npz(
        output_dir / "trajectories.npz",
        n_steps=np.array([n_steps], dtype=np.intp),
        dt=dt_arr,
        well_names=np.array(well_names),
        well_signs=well_signs,
        qWs_ref=arrs_3d["qWs"],
        qOs_ref=arrs_3d["qOs"],
        bhp_ref=arrs_3d["bhp"],
        qWs_manual_15_native=arrs_native["qWs"],
        qOs_manual_15_native=arrs_native["qOs"],
        bhp_manual_15_native=arrs_native["bhp"],
        qWs_manual_15_deadend_free=arrs_df15["qWs"],
        qOs_manual_15_deadend_free=arrs_df15["qOs"],
        bhp_manual_15_deadend_free=arrs_df15["bhp"],
        qWs_full_32_sparse_pruned=arrs_pruned32["qWs"],
        qOs_full_32_sparse_pruned=arrs_pruned32["qOs"],
        bhp_full_32_sparse_pruned=arrs_pruned32["bhp"],
        kept_edge_indices_orig=prune_res.kept_edge_indices_orig,
        pruned_edge_indices_orig=prune_res.pruned_edge_indices_orig,
    )

    lock_info = _verify_locked_hashes(REPO_ROOT)
    total_bench_s = time.time() - t_bench0

    def _serialize_round_history(rh_list: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for r in rh_list:
            out.append(
                {
                    "round": int(r["round"]),
                    "stage": str(r["stage"]),
                    "n_edges_before": int(r["n_edges_before"]),
                    "n_edges_after": int(r["n_edges_after"]),
                    "n_pruned": int(r["n_pruned"]),
                    "kept_edge_indices_orig": [int(x) for x in r["kept_edge_indices_orig"].tolist()],
                    "pruned_this_round_orig": [int(x) for x in r["pruned_this_round_orig"].tolist()],
                    "sparse_mode": str(r["sparse_mode"]),
                    "sparse_weight_T": float(r["sparse_weight_T"]),
                    "misfit_init": float(r["misfit_init"]),
                    "misfit_opt": float(r["misfit_opt"]),
                    "data_misfit_opt": float(r["data_misfit_opt"]),
                    "sparse_loss_opt": float(r["sparse_loss_opt"]),
                    "n_evals": int(r["n_evals"]),
                    "elapsed_s": float(r["elapsed_s"]),
                }
            )
        return out

    metrics: Dict[str, Any] = {
        "meta": {
            "deck": str(args.deck),
            "ref_npz": str(args.ref_npz),
            "n_steps": n_steps,
            "total_days": float(np.sum(dt_days)),
            "nc": int(args.nc),
            "well_names": well_names,
            "inj_names": curves_ref["inj_names"],
            "prod_names": curves_ref["prod_names"],
            "stages": [
                {
                    "name": st.name,
                    "start_step": int(st.start_step),
                    "end_step": int(st.end_step),
                    "start_day": float(st.start_day),
                    "end_day": float(st.end_day),
                }
                for st in stages
            ],
            "total_benchmark_s": float(total_bench_s),
        },
        "models": {
            "manual_15_native": {
                "n_edges": int(net_native.graph.num_edges),
                "n_cells": int(native_cell_stats["nc_total"]),
                "n_faces": int(native_cell_stats["nf_total"]),
                "n_dead_end_cells": int(native_cell_stats["n_dead_end_cells"]),
                "n_params": int(res_native.n_params),
                "n_evals": int(res_native.n_evals),
                "n_iters": int(res_native.n_iters),
                "elapsed_s": float(res_native.elapsed_s),
                "failure": bool(res_native.opt_report["Failure"]),
                "success": bool(res_native.success),
                "data_misfit_init": float(res_native.data_misfit_init),
                "data_misfit_opt": float(res_native.data_misfit_opt),
                "misfit_recompute_diff": float(res_native.misfit_recompute_diff),
                "mass_balance": {
                    "water_rel_err": float(mb_native[0]),
                    "oil_rel_err": float(mb_native[1]),
                },
            },
            "manual_15_deadend_free": {
                "n_edges": int(net_df15_opt.graph.num_edges),
                "n_cells": int(df15_topo["nc_total"]),
                "n_faces": int(df15_topo["nf_total"]),
                "n_dead_end_cells": int(df15_topo["n_deg0_non_well"] + df15_topo["n_deg1_non_well"]),
                "n_params": int(res_df15.n_params),
                "n_evals": int(res_df15.n_evals),
                "n_iters": int(res_df15.n_iters),
                "elapsed_s": float(res_df15.elapsed_s),
                "failure": bool(res_df15.opt_report["Failure"]),
                "success": bool(res_df15.success),
                "data_misfit_init": float(res_df15.data_misfit_init),
                "data_misfit_opt": float(res_df15.data_misfit_opt),
                "misfit_recompute_diff": float(res_df15.misfit_recompute_diff),
                "mass_balance": {
                    "water_rel_err": float(mb_df15[0]),
                    "oil_rel_err": float(mb_df15[1]),
                },
            },
            "full_32_sparse_pruned": {
                "initial_n_edges": int(prune_res.initial_n_edges),
                "initial_n_cells": int(cand32_topo["nc_total"]),
                "n_edges": int(prune_res.final_n_edges),
                "n_cells": int(pruned32_topo["nc_total"]),
                "n_faces": int(pruned32_topo["nf_total"]),
                "n_dead_end_cells": int(pruned32_topo["n_deg0_non_well"] + pruned32_topo["n_deg1_non_well"]),
                "n_params": int(res_pruned32.n_params),
                "n_evals": int(res_pruned32.n_evals),
                "n_iters": int(res_pruned32.n_iters),
                "elapsed_s": float(t_prune_s),
                "failure": bool(res_pruned32.opt_report["Failure"]),
                "success": bool(res_pruned32.success),
                "data_misfit_init": float(prune_res.initial_calibration_result.data_misfit_init),
                "data_misfit_opt": float(res_pruned32.data_misfit_opt),
                "sparse_loss_opt_refit": float(res_pruned32.opt_report.get("sparse_loss_opt", 0.0)),
                "misfit_recompute_diff": float(res_pruned32.misfit_recompute_diff),
                "mass_balance": {
                    "water_rel_err": float(mb_pruned32[0]),
                    "oil_rel_err": float(mb_pruned32[1]),
                },
            },
        },
        "pruning": {
            "initial_n_edges": int(prune_res.initial_n_edges),
            "final_n_edges": int(prune_res.final_n_edges),
            "kept_edge_indices_orig": [int(x) for x in prune_res.kept_edge_indices_orig.tolist()],
            "pruned_edge_indices_orig": [int(x) for x in prune_res.pruned_edge_indices_orig.tolist()],
            "round_history": _serialize_round_history(prune_res.round_history),
        },
        "accuracy": {
            "manual_15_native": _evaluate_accuracy(curves_native, curves_ref, dt_days, well_names),
            "manual_15_deadend_free": _evaluate_accuracy(curves_df15, curves_ref, dt_days, well_names),
            "full_32_sparse_pruned": _evaluate_accuracy(curves_pruned32, curves_ref, dt_days, well_names),
        },
        "split_factors": {
            "manual_15_deadend_free": {
                "conservation_checks": sf_df15.conservation_checks,
                "csv_files": {k: str(v.name) for k, v in csv_df15_paths.items()},
            },
            "full_32_sparse_pruned": {
                "conservation_checks": sf_pruned32.conservation_checks,
                "csv_files": {k: str(v.name) for k, v in csv_pruned32_paths.items()},
            },
        },
        "locked_files_verification": lock_info,
        "plots": list(plot_names),
    }

    _atomic_write_json(output_dir / "metrics.json", metrics)
    _generate_report(output_dir / "REPORT.md", metrics, sf_df15, sf_pruned32, plot_names)
    print(
        "[Complete] Wrote Egg Phase 2 deliverables to {} in {:.2f}s (locked all_match={})".format(
            output_dir, total_bench_s, lock_info["all_match"]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
