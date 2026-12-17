"""Phase 2 controlled synthetic validation: 2-layer heterogeneous reservoir + edge aquifer.

Builds a controlled 3D 2-layer heterogeneous oil-water fine-grid truth
(``20 x 10 x 2``, high-permeability fast layer 0 vs low-permeability slow layer 1
with ``kz ~ 0``, plus an internal large-pore-volume ``sW=1.0`` edge aquifer zone
under net voidage / pressure drawdown so ``V_aq_true`` supplies ~15%-40% of total
produced water) and compares two dead-end-free surrogates:

1. ``single_channel_no_aquifer``: ``DeadEndFreeGPSNet`` (``n_channels=1``, ``aquifer=None``, 4 edges).
2. ``dual_channel_with_aquifer``: ``DeadEndFreeGPSNet`` (``n_channels=2``, 8 fast/slow edges)
   + ``AquiferSpec`` (``pv_aq``, ``T_aq`` connected to producers).

Exports ``REPORT.md``, ``metrics.json``, ``trajectories.npz``, split-factor CSVs
(including ``"AQUIFER"`` source shares and fast vs slow channel shares), and
plots under ``reports/dual_channel_aquifer/``.
"""

from __future__ import annotations

import argparse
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

from pymrst.ad import (
    ADIFluid,
    TwoPhaseOilWaterModel,
    init_simple_adi_fluid,
    simple_schedule,
)
from pymrst.core import (
    Rock,
    cart_grid,
    compute_geometry,
    init_state,
    vertical_well,
)
from pymrst.core.state import State, WellSol
from pymrst.opt import (
    AquiferCalibrationConfig,
    AquiferSpec,
    CalibrationResult,
    DeadEndFreeGPSNet,
    ExtendedGPSNetCalibrator,
    FastOilWaterAdapter,
    ObservedWellData,
    RobustHistoryMatchObjective,
    SplitFactorResult,
    build_dead_end_free_gpsnet,
    compute_waterflood_split_factors,
    dead_end_free_simulation_setup,
    export_split_factors_csv,
    fast_simulate_schedule_ad,
    make_time_stages,
    plot_network_topology,
    plot_split_factor_heatmaps,
)
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise

DEFAULT_OUTPUT_DIR = Path("reports/dual_channel_aquifer")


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


def _compute_mass_balance_errors(
    model: Any,
    state0: State,
    states: Sequence[State],
    well_sols: Sequence[Sequence[WellSol]],
    dt_arr: np.ndarray,
) -> Tuple[float, float]:
    adp = FastOilWaterAdapter(model)

    def _phase_mass(st: State) -> Tuple[float, float]:
        p = st.pressure.astype(np.float64, copy=False)
        sW = st.s[:, 0].astype(np.float64, copy=False)
        pr = adp._eval_state_props(p, sW)
        mw = float(np.sum(pr["pv"] * pr["bW"] * sW))
        mo = float(np.sum(pr["pv"] * pr["bO"] * (1.0 - sW)))
        return mw, mo

    mw0, mo0 = _phase_mass(state0)
    mw_end, mo_end = _phase_mass(states[-1])

    cum_qw = sum(
        float(dt_arr[i]) * sum(float(ws.qWs) for ws in well_sols[i])
        for i in range(len(states))
    )
    cum_qo = sum(
        float(dt_arr[i]) * sum(float(ws.qOs) for ws in well_sols[i])
        for i in range(len(states))
    )

    err_w = abs((mw_end - mw0) - cum_qw) / max(abs(mw0), abs(cum_qw), 1.0)
    err_o = abs((mo_end - mo0) - cum_qo) / max(abs(mo0), abs(cum_qo), 1.0)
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
    y: np.ndarray, y_ref: np.ndarray, dt_days: np.ndarray
) -> Dict[str, float]:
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
    return {"rmse": rmse, "rmse_tw": rmse_tw, "mae": mae}


def _build_fine_grid_truth(
    *,
    n_steps: int = 40,
    dt_days: float = 35.0,
) -> Dict[str, Any]:
    """Build controlled 20x10x2 2-layer heterogeneous reservoir + edge aquifer truth."""
    p0 = 150.0 * barsa
    fluid: ADIFluid = init_simple_adi_fluid(
        phases="WO",
        mu=[0.6 * centi * poise, 2.2 * centi * poise],
        rho=[1000.0 * kilogram / (meter ** 3), 820.0 * kilogram / (meter ** 3)],
        n=[2.0, 2.0],
        s_min=[0.15, 0.15],
        c=[5e-5 / barsa, 3e-5 / barsa],
        p_ref=p0,
        c_r=2e-5 / barsa,
    )
    fluid.pcOW = lambda sW: 0.25 * barsa * ((1.0 - sW) ** 2)

    with gravity_context("reset", "off"):
        nx, ny, nz = 20, 10, 2
        Lx, Ly, Lz = 600.0, 300.0, 20.0
        G = compute_geometry(cart_grid([nx, ny, nz], [Lx, Ly, Lz]))
        centroids = np.asarray(G.cells.centroids, dtype=np.float64)
        cx = centroids[:, 0]
        cz = centroids[:, 2]

        # Oil reservoir: x < 480 m (ix=0..15); Edge aquifer: x >= 480 m (ix=16..19)
        aq_mask = cx >= 480.0
        layer0_mask = cz < 10.0
        layer1_mask = cz >= 10.0

        nc = int(G.cells.num)
        perm = np.zeros((nc, 3), dtype=np.float64)
        poro = np.zeros(nc, dtype=np.float64)

        # Layer 0: fast high-permeability thief layer (1500 mD)
        perm[layer0_mask & (~aq_mask), 0] = 1500.0 * milli * darcy
        perm[layer0_mask & (~aq_mask), 1] = 1500.0 * milli * darcy
        perm[layer0_mask & (~aq_mask), 2] = 0.01 * milli * darcy
        poro[layer0_mask & (~aq_mask)] = 0.25

        # Layer 1: slow low-permeability matrix layer (25 mD)
        perm[layer1_mask & (~aq_mask), 0] = 25.0 * milli * darcy
        perm[layer1_mask & (~aq_mask), 1] = 25.0 * milli * darcy
        perm[layer1_mask & (~aq_mask), 2] = 0.01 * milli * darcy
        poro[layer1_mask & (~aq_mask)] = 0.20

        # Edge aquifer zone (high-storage water-saturated edge fringe)
        perm[aq_mask, 0] = 200.0 * milli * darcy
        perm[aq_mask, 1] = 200.0 * milli * darcy
        perm[aq_mask, 2] = 50.0 * milli * darcy
        poro[aq_mask] = 0.30

        rock = Rock(perm=perm, poro=poro)
        model_true = TwoPhaseOilWaterModel(
            G,
            rock,
            fluid,
            grav_vec=np.zeros(3, dtype=np.float64),
            tol_cnv=1e-9,
            tol_mb=1e-11,
            tol_well=1e-11,
        )

        # Reference rock/model for sizing surrogate oil-zone channels (without aquifer PV inflation)
        rock_res = Rock(
            perm=perm[~aq_mask],
            poro=poro[~aq_mask],
        )
        G_oil = compute_geometry(cart_grid([16, 10, 2], [480.0, 300.0, 20.0]))
        model_res_ref = TwoPhaseOilWaterModel(
            G_oil,
            rock_res,
            fluid,
            grav_vec=np.zeros(3, dtype=np.float64),
            tol_cnv=1e-8,
        )

        # Inflate internal aquifer cell pore volumes (~1.62e7 m3 total edge aquifer storage)
        aq_pv_scale = 75.0
        model_true.operators.pv[aq_mask] *= aq_pv_scale
        pv_aq_true = float(np.sum(model_true.operators.pv[aq_mask]))

        # Wells in oil zone: 2 injectors at ix=1, 2 producers at ix=13 (adjacent to aquifer edge)
        W: List[Any] = []
        W = vertical_well(
            W,
            G,
            rock,
            1,
            2,
            [0, 1],
            well_type="rate",
            val=110.0 / day,
            comp_i=[1.0, 0.0],
            name="INJ1",
            sign=1,
        )
        W = vertical_well(
            W,
            G,
            rock,
            1,
            7,
            [0, 1],
            well_type="rate",
            val=80.0 / day,
            comp_i=[1.0, 0.0],
            name="INJ2",
            sign=1,
        )
        W = vertical_well(
            W,
            G,
            rock,
            13,
            2,
            [0, 1],
            well_type="bhp",
            val=106.0 * barsa,
            comp_i=[0.0, 1.0],
            name="PROD1",
            sign=-1,
        )
        W = vertical_well(
            W,
            G,
            rock,
            13,
            7,
            [0, 1],
            well_type="bhp",
            val=106.0 * barsa,
            comp_i=[0.0, 1.0],
            name="PROD2",
            sign=-1,
        )

        state0 = init_state(G, W, p0, np.array([0.18, 0.82], dtype=np.float64))
        state0.s[aq_mask, 0] = 1.0
        state0.s[aq_mask, 1] = 0.0

        dts = np.full(int(n_steps), float(dt_days) * day, dtype=np.float64)
        schedule = simple_schedule(dts, W=W)

    # Run fine-grid truth via FastOilWaterAdapter
    t0_truth = time.time()
    adp_true = FastOilWaterAdapter(model_true)
    ws_true, states_true, rep_true = fast_simulate_schedule_ad(
        state0, model_true, schedule, adapter=adp_true
    )
    t_truth_s = time.time() - t0_truth
    if rep_true.get("Failure", False) or len(states_true) != n_steps:
        raise RuntimeError("Fine-grid truth simulation failed.")

    mb_true = _compute_mass_balance_errors(model_true, state0, states_true, ws_true, dts)

    # Compute exact fine-grid aquifer-to-reservoir water influx V_aq_true
    N = np.asarray(model_true.operators.N, dtype=np.intp)
    T_vec = np.asarray(model_true.operators.T, dtype=np.float64).ravel()
    c1 = adp_true.c1
    c2 = adp_true.c2
    in_aq_1 = aq_mask[c1]
    in_aq_2 = aq_mask[c2]
    bnd_faces = np.flatnonzero(in_aq_1 != in_aq_2)
    bnd_sgn = np.where(in_aq_1[bnd_faces], 1.0, -1.0)

    v_aq_true = 0.0
    v_aq_step = np.zeros(n_steps, dtype=np.float64)
    for t, st in enumerate(states_true):
        p = st.pressure.astype(np.float64, copy=False)
        sW = st.s[:, 0].astype(np.float64, copy=False)
        pr = adp_true._eval_state_props(p, sW)
        c1_b = c1[bnd_faces]
        c2_b = c2[bnd_faces]
        dpW = (pr["pW"][c2_b] - pr["pW"][c1_b]) - 0.5 * (
            pr["rhoW"][c1_b] + pr["rhoW"][c2_b]
        ) * adp_true.gdz[bnd_faces]
        ucw = np.where(dpW <= 0.0, c1_b, c2_b)
        bWvW_b = -pr["bW"][ucw] * pr["mobW"][ucw] * T_vec[bnd_faces] * dpW
        step_influx = float(dts[t]) * float(np.sum(bnd_sgn * bWvW_b))
        v_aq_step[t] = step_influx
        v_aq_true += step_influx

    # Exact fine-grid aquifer-zone mass balance verification
    pr0 = adp_true._eval_state_props(state0.pressure, state0.s[:, 0])
    pr_end = adp_true._eval_state_props(states_true[-1].pressure, states_true[-1].s[:, 0])
    m_aq_0 = float(np.sum(pr0["pv"][aq_mask] * pr0["bW"][aq_mask] * state0.s[aq_mask, 0]))
    m_aq_end = float(
        np.sum(pr_end["pv"][aq_mask] * pr_end["bW"][aq_mask] * states_true[-1].s[aq_mask, 0])
    )
    aq_mb_err_true = abs((m_aq_end - m_aq_0) + v_aq_true) / max(m_aq_0, abs(v_aq_true), 1.0)

    arrs_true = _extract_well_arrays(ws_true, len(W))
    prod_idx = [k for k, w in enumerate(W) if int(w.sign) < 0]
    inj_idx = [k for k, w in enumerate(W) if int(w.sign) > 0]
    total_prod_water_true = float(
        np.sum(dts[:, None] * (-arrs_true["qWs"][:, prod_idx]))
    )
    total_prod_oil_true = float(
        np.sum(dts[:, None] * (-arrs_true["qOs"][:, prod_idx]))
    )
    total_inj_water_true = float(
        np.sum(dts[:, None] * arrs_true["qWs"][:, inj_idx])
    )
    aq_share_water_true = float(v_aq_true / max(total_prod_water_true, 1e-12))

    # Well (x, y) coordinates on oil-zone grid
    well_coords = np.array(
        [np.mean(centroids[np.asarray(w.cells, dtype=np.intp)], axis=0) for w in W],
        dtype=np.float64,
    )

    return {
        "model_true": model_true,
        "model_res_ref": model_res_ref,
        "W": W,
        "state0": state0,
        "schedule": schedule,
        "fluid": fluid,
        "p0": p0,
        "dts": dts,
        "well_coords": well_coords,
        "states_true": states_true,
        "ws_true": ws_true,
        "arrs_true": arrs_true,
        "report_true": rep_true,
        "t_truth_s": float(t_truth_s),
        "mass_balance_true": mb_true,
        "pv_aq_true": pv_aq_true,
        "v_aq_true": float(v_aq_true),
        "v_aq_step": v_aq_step,
        "aq_mb_err_true": float(aq_mb_err_true),
        "total_prod_water_true": total_prod_water_true,
        "total_prod_oil_true": total_prod_oil_true,
        "total_inj_water_true": total_inj_water_true,
        "aq_share_water_true": aq_share_water_true,
    }


def _generate_plots(
    plots_dir: Path,
    t_days: np.ndarray,
    curves_true: Dict[str, Any],
    curves_single: Dict[str, Any],
    curves_dual: Dict[str, Any],
    net_dual: DeadEndFreeGPSNet,
    split_dual: SplitFactorResult,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # 1. dual_aquifer_curves_comparison.png (2x3: FOPR, FWPR, FWCT, PROD1 qO, PROD2 qO, mean_prod_bhp)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), sharex=True)
    st_ref = dict(color="#111111", linestyle="-", linewidth=2.2, label="Fine-Grid 2-Layer+Aquifer Truth")
    st_sgl = dict(color="#3B7EA1", linestyle="--", linewidth=1.8, label="Single-Channel No-Aquifer (4 edges)")
    st_dul = dict(color="#E05A2B", linestyle="-", linewidth=2.0, label="Dual-Channel + Virtual Aquifer (8 edges + AQ)")

    panels = [
        ("field", "FOPR", "Field Oil Prod Rate (FOPR) [m3/day]"),
        ("field", "FWPR", "Field Water Prod Rate (FWPR) [m3/day]"),
        ("field", "FWCT", "Field Water Cut (FWCT) [fraction]"),
        ("PROD1", "qO", "PROD1 Oil Rate qO [m3/day]"),
        ("PROD2", "qO", "PROD2 Oil Rate qO [m3/day]"),
        ("field", "mean_prod_bhp", "Mean Producer BHP [bar]"),
    ]
    for idx, (scope, key, title) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        for curves, st in (
            (curves_true, st_ref),
            (curves_single, st_sgl),
            (curves_dual, st_dul),
        ):
            y = curves["field"][key] if scope == "field" else curves["per_well"][scope][key]
            ax.plot(t_days, y, **st)
        ax.set_title(title, fontsize=10.0)
        ax.grid(True, alpha=0.3)
        if idx // 3 == 1:
            ax.set_xlabel("Time [days]")
        if key == "FWCT":
            ax.set_ylim(-0.02, 1.05)

    axes[0, 0].legend(loc="best", fontsize=8.0)
    fig.suptitle(
        "Dual-Channel + Virtual Aquifer Validation Against 2-Layer Heterogeneous Edge-Aquifer Truth",
        fontsize=12.0,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p_curves = plots_dir / "dual_aquifer_curves_comparison.png"
    fig.savefig(str(p_curves), dpi=160)
    plt.close(fig)
    generated.append(p_curves.name)

    # 2. dual_aquifer_topology.png
    p_topo = plot_network_topology(
        net_dual,
        split_dual,
        plots_dir / "dual_aquifer_topology.png",
        regime="full_cycle",
        title="Dual-Channel + Virtual Aquifer Full-Cycle Split Factors (Water)",
        min_show_share=0.005,
        dpi=160,
    )
    generated.append(p_topo.name)

    # 3. dual_aquifer_split_heatmap.png
    p_heat = plot_split_factor_heatmaps(
        split_dual,
        plots_dir / "dual_aquifer_split_heatmap.png",
        title="Dual-Channel + Virtual Aquifer Multi-Stage Split Factors",
        dpi=150,
    )
    generated.append(p_heat.name)

    return generated


def _generate_report(
    report_path: Path,
    metrics: Dict[str, Any],
    split_dual: SplitFactorResult,
    plot_names: Sequence[str],
) -> None:
    lines: List[str] = []
    tr = metrics["truth"]
    comp = metrics["comparison"]
    sgl = metrics["models"]["single_channel_no_aquifer"]
    dul = metrics["models"]["dual_channel_with_aquifer"]
    aq_rec = metrics["aquifer_recovery"]

    lines.append("# Controlled Validation: Dual-Channel Parallel Edges + Virtual Aquifer vs Single-Channel Baseline")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append("- **Fine-Grid Synthetic Truth**: `20 x 10 x 2` 2-layer heterogeneous reservoir (`k_layer0 = 1500 mD` fast thief zone, `k_layer1 = 25 mD` slow matrix, `kz = 0.01 mD`) + internal large-PV edge aquifer (`sW0=1.0`, `cW=5e-5/bar`, `cR=2e-5/bar`).")
    lines.append("- **Schedule & Regime**: `{}` steps (`{:.0f}` days), total water injection `{:.1f} m3` vs total produced water `{:.1f} m3` (net voidage / pressure drawdown).".format(
        tr["n_steps"], tr["total_days"], tr["total_inj_water_m3"], tr["total_prod_water_m3"]
    ))
    lines.append("- **Ground-Truth Edge Aquifer Influx (`V_aq_true`)**: **`{:.1f} m3`** (**`{:.2f}%`** of total produced water; truth aquifer MB err = `{:.3e}`).".format(
        tr["v_aq_true_m3"], 100.0 * tr["aquifer_share_of_prod_water_true"], tr["aq_mass_balance_err"]
    ))
    lines.append("- **Surrogate Misfit Reduction**: `single_channel_no_aquifer` data misfit `{:.4e}` vs `dual_channel_with_aquifer` **`{:.4e}`** (**`{:.2f}%` reduction**).".format(
        sgl["data_misfit_opt"], dul["data_misfit_opt"], comp["misfit_reduction_vs_single_pct"]
    ))
    lines.append("- **Quantitative Aquifer Recovery (`V_aq_est`)**: **`{:.1f} m3`** (**`{:.2f}%`** of total produced water in surrogate; `V_aq_est / V_aq_true = {:.3f}`).".format(
        aq_rec["v_aq_est_m3"],
        100.0 * aq_rec["aquifer_share_of_prod_water_est"],
        aq_rec["v_aq_est_to_true_ratio"],
    ))
    lines.append("")

    lines.append("## 2. Solver Completion & Global Mass Balance")
    lines.append("")
    lines.append("| Simulation | Edges | Cells | Failure | Water MB RelErr | Oil MB RelErr | Data Misfit Opt |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    lines.append("| Fine-Grid 2-Layer+Aquifer Truth | - | 400 | {} | {:.3e} | {:.3e} | - |".format(
        tr["failure"], tr["mass_balance"]["water_rel_err"], tr["mass_balance"]["oil_rel_err"]
    ))
    lines.append("| Single-Channel No-Aquifer | {} | {} | {} | {:.3e} | {:.3e} | {:.4e} |".format(
        sgl["n_edges"], sgl["n_cells"], sgl["failure"],
        sgl["mass_balance"]["water_rel_err"], sgl["mass_balance"]["oil_rel_err"], sgl["data_misfit_opt"]
    ))
    lines.append("| Dual-Channel + Virtual Aquifer | {} | {} | {} | {:.3e} | {:.3e} | {:.4e} |".format(
        dul["n_edges"], dul["n_cells"], dul["failure"],
        dul["mass_balance"]["water_rel_err"], dul["mass_balance"]["oil_rel_err"], dul["data_misfit_opt"]
    ))
    lines.append("")

    lines.append("## 3. Field Rate & Water-Cut RMSE Comparison")
    lines.append("")
    lines.append("| Field Series | Unit | Single-Channel RMSE | Dual-Channel + Aquifer RMSE | RMSE Reduction |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for key, unit in [("FOPR", "m3/day"), ("FWPR", "m3/day"), ("FWCT", "frac")]:
        r_s = metrics["accuracy"]["single_channel_no_aquifer"][key]["rmse"]
        r_d = metrics["accuracy"]["dual_channel_with_aquifer"][key]["rmse"]
        red = 100.0 * (r_s - r_d) / max(r_s, 1e-12)
        lines.append("| {} | {} | {:.3f} | {:.3f} | {:.2f}% |".format(key, unit, r_s, r_d, red))
    lines.append("")

    lines.append("## 4. Producer Inflow Source Shares (Full-Cycle, Including `AQUIFER`)")
    lines.append("")
    fc_b = split_dual.regimes["full_cycle"]["prod_from_source"]
    lines.append("| Producer | " + " | ".join(split_dual.source_names) + " | Row Sum |")
    lines.append("| :--- | " + " | ".join([":---:"] * (len(split_dual.source_names) + 1)) + " |")
    for p_idx, pname in enumerate(split_dual.prod_names):
        vals = " | ".join("{:.2f}%".format(100.0 * float(fc_b[p_idx, s_idx])) for s_idx in range(len(split_dual.source_names)))
        rsum = float(split_dual.regimes["full_cycle"]["prod_row_sums"][p_idx])
        lines.append("| {} | {} | {:.6f} |".format(pname, vals, rsum))
    lines.append("")

    lines.append("## 5. Parallel Channel Summary (Fast vs Slow)")
    lines.append("")
    lines.append("| Edge ID | Source | Target | Channel | Static G [m3/(s*Pa)] | Cum Water Prod [m3] | Cum Oil Prod [m3] |")
    lines.append("| :---: | :--- | :--- | :--- | :---: | :---: | :---: |")
    for ch in split_dual.channel_summary:
        lines.append("| {} | {} | {} | {} | {:.3e} | {:.1f} | {:.1f} |".format(
            ch["edge_id"],
            ch["source"],
            ch["target"],
            ch["channel_name"],
            ch["static_conductance"],
            ch["cum_water_prod_end_m3"],
            ch["cum_oil_prod_end_m3"],
        ))
    lines.append("")

    lines.append("## 6. Generated Plots & Artifacts")
    lines.append("")
    for pname in plot_names:
        lines.append("- `plots/{}`".format(pname))
    lines.append("- `metrics.json`, `trajectories.npz`, `REPORT.md`")
    lines.append("- Split-factor CSVs (`split_factors_long.csv`, `inj_to_prod_allocation.csv`, `prod_from_source_share.csv`, `channel_split_summary.csv`)")
    lines.append("")

    _atomic_write_text(report_path, "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled 2-layer heterogeneous + edge-aquifer validation benchmark."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-steps", type=int, default=40)
    parser.add_argument("--dt-days", type=float, default=35.0)
    parser.add_argument("--maxiter", type=int, default=60)
    parser.add_argument("--maxfun", type=int, default=110)
    args = parser.parse_args()

    t_bench0 = time.time()
    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    truth = _build_fine_grid_truth(n_steps=int(args.n_steps), dt_days=float(args.dt_days))
    W = truth["W"]
    schedule = truth["schedule"]
    dts = truth["dts"]
    dt_days = dts / day
    t_days = np.cumsum(dt_days)
    well_names = [str(w.name) for w in W]
    well_signs = np.array([int(w.sign) for w in W], dtype=np.intp)
    n_wells = len(W)

    print(
        "[Truth] 20x10x2 + Edge Aquifer ({} steps, {:.0f}d) | V_aq_true={:.1f} m3 ({:.1f}% of prod water) | MB=({:.2e}, {:.2e})".format(
            int(args.n_steps),
            float(np.sum(dt_days)),
            truth["v_aq_true"],
            100.0 * truth["aq_share_water_true"],
            truth["mass_balance_true"][0],
            truth["mass_balance_true"][1],
        ),
        flush=True,
    )

    obs = ObservedWellData.from_states(truth["states_true"])
    obj = RobustHistoryMatchObjective(
        obs,
        water_rate_weight=day / 120.0,
        oil_rate_weight=day / 120.0,
        bhp_weight=1.0 / (25.0 * barsa),
        fw_weight=3.0,
        channel_weights={"qWs": 1.0, "qOs": 1.0, "bhp": 1.0, "fw": 0.5},
        loss_type="l2",
        normalization="valid_time_weighted",
    )

    # Surrogate 1: single_channel_no_aquifer (4 edges, 0 dead-end cells)
    net_single = build_dead_end_free_gpsnet(
        truth["model_res_ref"],
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=8,
        n_channels=1,
        aquifer=None,
        p0=truth["p0"],
        s0=[0.18, 0.82],
        fluid=truth["fluid"],
        grav_vec=np.zeros(3, dtype=np.float64),
        well_coords=truth["well_coords"],
    )
    setup_single = dead_end_free_simulation_setup(net_single, schedule)
    topo_single = net_single.validate_dead_end_free()
    _, st_s_init, _ = fast_simulate_schedule_ad(
        setup_single.state0, setup_single.model, setup_single.schedule
    )
    d0_single = max(obj.evaluate(st_s_init, setup_single.schedule), 1e-12)

    cal_single = ExtendedGPSNetCalibrator(
        net_single,
        setup_single,
        obj,
        prior_weights=1e-5,
        obj_scale=d0_single,
    )
    res_single = cal_single.run(
        maxiter=int(args.maxiter),
        maxfun=int(args.maxfun),
        verbose=False,
    )
    mb_single = _compute_mass_balance_errors(
        res_single.opt_setup.model,
        res_single.opt_setup.state0,
        res_single.opt_states,
        res_single.opt_well_sols,
        dts,
    )
    arrs_single = _extract_well_arrays(res_single.opt_well_sols, n_wells)
    print(
        "[1/2 single_channel_no_aquifer] {:.2f}s | data_misfit {:.4e} -> {:.4e} | mb=({:.2e}, {:.2e})".format(
            res_single.elapsed_s,
            res_single.data_misfit_init,
            res_single.data_misfit_opt,
            mb_single[0],
            mb_single[1],
        ),
        flush=True,
    )

    # Surrogate 2: dual_channel_with_aquifer (8 parallel fast/slow edges + virtual aquifer)
    t_edge_med = float(np.median(net_single.graph.T))
    aq_init = AquiferSpec(
        pv_aq=4.0e6,
        T_aq=[0.5 * t_edge_med, 0.5 * t_edge_med],
        targets="producers",
        p0_aq=truth["p0"],
        sW0_aq=1.0,
        lump_T=False,
        name="AQUIFER",
    )
    net_dual = build_dead_end_free_gpsnet(
        truth["model_res_ref"],
        W,
        injectors=[0, 1],
        producers=[2, 3],
        nc=8,
        n_channels=2,
        aquifer=aq_init,
        p0=truth["p0"],
        s0=[0.18, 0.82],
        fluid=truth["fluid"],
        grav_vec=np.zeros(3, dtype=np.float64),
        well_coords=truth["well_coords"],
    )
    setup_dual = dead_end_free_simulation_setup(net_dual, schedule)
    topo_dual = net_dual.validate_dead_end_free()
    _, st_d_init, _ = fast_simulate_schedule_ad(
        setup_dual.state0, setup_dual.model, setup_dual.schedule
    )
    d0_dual = max(obj.evaluate(st_d_init, setup_dual.schedule), 1e-12)

    cal_dual = ExtendedGPSNetCalibrator(
        net_dual,
        setup_dual,
        obj,
        aquifer_config=AquiferCalibrationConfig(
            include_aquifer_pv=True,
            include_aquifer_trans=True,
            pv_aq_relative_limits=(0.05, 50.0),
            T_aq_relative_limits=(1e-3, 100.0),
            lump_aquifer_T=False,
        ),
        prior_weights=1e-5,
        obj_scale=d0_dual,
    )
    res_dual = cal_dual.run(
        maxiter=int(args.maxiter),
        maxfun=int(args.maxfun),
        verbose=False,
    )
    mb_dual = _compute_mass_balance_errors(
        res_dual.opt_setup.model,
        res_dual.opt_setup.state0,
        res_dual.opt_states,
        res_dual.opt_well_sols,
        dts,
    )
    arrs_dual = _extract_well_arrays(res_dual.opt_well_sols, n_wells)
    net_dual_opt, _ = net_dual.extract_subgraph(
        np.arange(net_dual.graph.num_edges, dtype=np.intp),
        base_setup=res_dual.opt_setup,
    )
    print(
        "[2/2 dual_channel_with_aquifer] {:.2f}s | data_misfit {:.4e} -> {:.4e} | mb=({:.2e}, {:.2e})".format(
            res_dual.elapsed_s,
            res_dual.data_misfit_init,
            res_dual.data_misfit_opt,
            mb_dual[0],
            mb_dual[1],
        ),
        flush=True,
    )

    # Split factors on calibrated dual-channel + aquifer model
    stages = make_time_stages(schedule, n_stages=3)
    split_dual = compute_waterflood_split_factors(
        res_dual.opt_states,
        res_dual.opt_setup.model,
        net_dual_opt,
        res_dual.opt_setup.schedule,
        state0=res_dual.opt_setup.state0,
        stages=stages,
        phase="water",
        include_aquifer=True,
    )
    csv_paths = export_split_factors_csv(split_dual, output_dir, prefix="")

    # Curves & accuracy metrics
    curves_true = _build_derived_curves(truth["arrs_true"], well_names, well_signs)
    curves_single = _build_derived_curves(arrs_single, well_names, well_signs)
    curves_dual = _build_derived_curves(arrs_dual, well_names, well_signs)

    acc_single = {
        k: _compute_series_metrics(curves_single["field"][k], curves_true["field"][k], dt_days)
        for k in ("FOPR", "FWPR", "FWCT", "mean_prod_bhp")
    }
    acc_dual = {
        k: _compute_series_metrics(curves_dual["field"][k], curves_true["field"][k], dt_days)
        for k in ("FOPR", "FWPR", "FWCT", "mean_prod_bhp")
    }

    misfit_red_pct = (
        100.0
        * (res_single.data_misfit_opt - res_dual.data_misfit_opt)
        / max(res_single.data_misfit_opt, 1e-12)
    )

    pv_aq_est = float(
        res_dual.opt_setup.model.operators.pv[net_dual_opt.graph.aquifer_cell_ix[0]]
    )
    T_aq_est = [
        float(x)
        for x in np.asarray(
            res_dual.opt_setup.model.operators.T, dtype=np.float64
        )[net_dual_opt.graph.aquifer_face_ix].tolist()
    ]
    v_aq_est = float(split_dual.aquifer_summary["total_aquifer_water_m3"])
    aq_share_est = float(split_dual.aquifer_summary["aquifer_share_of_total_prod_water"])

    plot_names = _generate_plots(
        plots_dir,
        t_days,
        curves_true,
        curves_single,
        curves_dual,
        net_dual_opt,
        split_dual,
    )

    _atomic_save_npz(
        output_dir / "trajectories.npz",
        n_steps=np.array([int(args.n_steps)], dtype=np.intp),
        dt=dts,
        well_names=np.array(well_names),
        well_signs=well_signs,
        qWs_true=truth["arrs_true"]["qWs"],
        qOs_true=truth["arrs_true"]["qOs"],
        bhp_true=truth["arrs_true"]["bhp"],
        qWs_single=arrs_single["qWs"],
        qOs_single=arrs_single["qOs"],
        bhp_single=arrs_single["bhp"],
        qWs_dual=arrs_dual["qWs"],
        qOs_dual=arrs_dual["qOs"],
        bhp_dual=arrs_dual["bhp"],
        v_aq_step_true=truth["v_aq_step"],
    )

    total_bench_s = time.time() - t_bench0
    metrics: Dict[str, Any] = {
        "meta": {
            "n_steps": int(args.n_steps),
            "total_days": float(np.sum(dt_days)),
            "well_names": well_names,
            "inj_names": curves_true["inj_names"],
            "prod_names": curves_true["prod_names"],
            "total_benchmark_s": float(total_bench_s),
        },
        "truth": {
            "grid": [20, 10, 2],
            "n_cells": 400,
            "n_steps": int(args.n_steps),
            "total_days": float(np.sum(dt_days)),
            "failure": bool(truth["report_true"]["Failure"]),
            "t_fwd_s": float(truth["t_truth_s"]),
            "mass_balance": {
                "water_rel_err": float(truth["mass_balance_true"][0]),
                "oil_rel_err": float(truth["mass_balance_true"][1]),
            },
            "pv_aq_true_m3": float(truth["pv_aq_true"]),
            "v_aq_true_m3": float(truth["v_aq_true"]),
            "aq_mass_balance_err": float(truth["aq_mb_err_true"]),
            "total_prod_water_m3": float(truth["total_prod_water_true"]),
            "total_prod_oil_m3": float(truth["total_prod_oil_true"]),
            "total_inj_water_m3": float(truth["total_inj_water_true"]),
            "aquifer_share_of_prod_water_true": float(truth["aq_share_water_true"]),
        },
        "models": {
            "single_channel_no_aquifer": {
                "n_edges": int(net_single.graph.num_edges),
                "n_cells": int(topo_single["nc_total"]),
                "n_dead_end_cells": int(topo_single["n_deg0_non_well"] + topo_single["n_deg1_non_well"]),
                "n_params": int(res_single.n_params),
                "n_evals": int(res_single.n_evals),
                "n_iters": int(res_single.n_iters),
                "elapsed_s": float(res_single.elapsed_s),
                "failure": bool(res_single.opt_report["Failure"]),
                "success": bool(res_single.success),
                "data_misfit_init": float(res_single.data_misfit_init),
                "data_misfit_opt": float(res_single.data_misfit_opt),
                "misfit_recompute_diff": float(res_single.misfit_recompute_diff),
                "mass_balance": {
                    "water_rel_err": float(mb_single[0]),
                    "oil_rel_err": float(mb_single[1]),
                },
            },
            "dual_channel_with_aquifer": {
                "n_edges": int(net_dual_opt.graph.num_edges),
                "n_cells": int(topo_dual["nc_total"]),
                "n_dead_end_cells": int(topo_dual["n_deg0_non_well"] + topo_dual["n_deg1_non_well"]),
                "n_aquifer_cells": int(topo_dual["n_aquifer_cells"]),
                "n_aquifer_faces": int(topo_dual["n_aquifer_faces"]),
                "n_params": int(res_dual.n_params),
                "n_evals": int(res_dual.n_evals),
                "n_iters": int(res_dual.n_iters),
                "elapsed_s": float(res_dual.elapsed_s),
                "failure": bool(res_dual.opt_report["Failure"]),
                "success": bool(res_dual.success),
                "data_misfit_init": float(res_dual.data_misfit_init),
                "data_misfit_opt": float(res_dual.data_misfit_opt),
                "misfit_recompute_diff": float(res_dual.misfit_recompute_diff),
                "mass_balance": {
                    "water_rel_err": float(mb_dual[0]),
                    "oil_rel_err": float(mb_dual[1]),
                },
            },
        },
        "accuracy": {
            "single_channel_no_aquifer": acc_single,
            "dual_channel_with_aquifer": acc_dual,
        },
        "comparison": {
            "misfit_reduction_vs_single_pct": float(misfit_red_pct),
            "dual_beats_single_misfit": bool(
                res_dual.data_misfit_opt < res_single.data_misfit_opt
            ),
            "dual_beats_single_fopr_rmse": bool(
                acc_dual["FOPR"]["rmse"] < acc_single["FOPR"]["rmse"]
            ),
            "dual_beats_single_fwpr_rmse": bool(
                acc_dual["FWPR"]["rmse"] < acc_single["FWPR"]["rmse"]
            ),
            "dual_beats_single_fwct_rmse": bool(
                acc_dual["FWCT"]["rmse"] < acc_single["FWCT"]["rmse"]
            ),
        },
        "aquifer_recovery": {
            "pv_aq_est_m3": pv_aq_est,
            "T_aq_est": T_aq_est,
            "v_aq_true_m3": float(truth["v_aq_true"]),
            "v_aq_est_m3": v_aq_est,
            "v_aq_est_to_true_ratio": float(v_aq_est / max(truth["v_aq_true"], 1e-12)),
            "aquifer_share_of_prod_water_true": float(truth["aq_share_water_true"]),
            "aquifer_share_of_prod_water_est": aq_share_est,
            "aquifer_summary": split_dual.aquifer_summary,
        },
        "split_factors": {
            "conservation_checks": split_dual.conservation_checks,
            "csv_files": {k: str(v.name) for k, v in csv_paths.items()},
        },
        "plots": list(plot_names),
    }

    _atomic_write_json(output_dir / "metrics.json", metrics)
    _generate_report(output_dir / "REPORT.md", metrics, split_dual, plot_names)
    print(
        "[Complete] Wrote Dual-Channel+Aquifer deliverables to {} in {:.2f}s (misfit drop vs baseline={:.2f}%, V_aq_est={:.1f} vs V_aq_true={:.1f})".format(
            output_dir,
            total_bench_s,
            misfit_red_pct,
            v_aq_est,
            truth["v_aq_true"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
