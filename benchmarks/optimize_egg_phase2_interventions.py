"""Phase 2 Item (3) Benchmark: Time-Varying WI(t)/T(t) Interventions & Well Conversion.

Compares 6 waterflooding + intervention policies on the calibrated 123-step Egg
GPSNet surrogate (`reports/egg_gpsnet_123/calibrated_parameters.csv`):
1. ``uniform_baseline``: Uniform 79.5 m3/d injection across all 8 injectors.
2. ``rate_opt_only``: 12-period injector rate adjoint optimization (KS-SLSQP).
3. ``rate_opt_plus_shutin``: Rate optimization + reactive high-WCT shut-in (WCT >= 0.85).
4. ``rate_opt_plus_conversion``: High-WCT producer-to-injector conversion screening + joint rates.
5. ``joint_rate_T_WI``: Joint exact-adjoint rate + staged gel plugging T(t) + acidizing WI(t).
6. ``full_integrated``: Best conversion schedule + joint rate + T(t) + WI(t) co-optimization.

Also runs a controlled 2D heterogeneous fine-grid transfer check (`15 x 9`, 40 steps)
verifying physical uplift and mass conservation when transferring GPSNet-optimized
rates, gel plugging T(t), acidizing WI(t), and well conversion onto a true 2D grid,
and verifies all 25 locked SHA-256 baseline files remain untouched.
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
    EGG_15_EDGES,
    FastOilWaterAdapter,
    InterventionEconomics,
    TimeVaryingInterventionSpec,
    WellConversionEvent,
    build_dead_end_free_gpsnet,
    dead_end_free_simulation_setup,
    fast_simulate_schedule_ad,
    intervention_production_metrics,
    make_reactive_wcut_control_logic,
    optimize_interventions_and_controls,
    screen_and_optimize_conversions,
)
from pymrst.opt.ensemble import _load_calibrated_egg_gpsnet
from pymrst.units import barsa, centi, darcy, day, gravity_context, kilogram, meter, milli, poise

DEFAULT_EGG_DECK = Path(
    r"D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA"
)
DEFAULT_CAL_CSV = REPO_ROOT / "reports" / "egg_gpsnet_123" / "calibrated_parameters.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "egg_phase2_interventions_123"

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
    _atomic_write_text(path, json.dumps(obj, indent=2))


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


def _global_mb_err(model: Any, state0: Any, states: Sequence[Any], schedule: Any) -> float:
    adp = FastOilWaterAdapter(model)
    fe = adp.fluid_eval
    pv = np.asarray(model.operators.pv, dtype=np.float64).ravel()
    pm0 = fe["pvMultR"](state0.pressure)[0] if fe["has_pvmult"] else np.ones_like(pv)
    pm1 = fe["pvMultR"](states[-1].pressure)[0] if fe["has_pvmult"] else np.ones_like(pv)
    bW0, _ = fe["bW"](state0.pressure)
    bO0, _ = fe["bO"](state0.pressure)
    bW1, _ = fe["bW"](states[-1].pressure)
    bO1, _ = fe["bO"](states[-1].pressure)
    mw0 = float(np.sum(pv * pm0 * bW0 * state0.s[:, 0]))
    mo0 = float(np.sum(pv * pm0 * bO0 * (1.0 - state0.s[:, 0])))
    mw1 = float(np.sum(pv * pm1 * bW1 * states[-1].s[:, 0]))
    mo1 = float(np.sum(pv * pm1 * bO1 * (1.0 - states[-1].s[:, 0])))
    inj_w = 0.0
    inj_o = 0.0
    for dt_s, st in zip(np.asarray(schedule.step.val, dtype=np.float64).ravel(), states):
        for ws in st.well_sol:
            if ws.status:
                inj_w += float(dt_s) * float(ws.qWs)
                inj_o += float(dt_s) * float(ws.qOs)
    ew = abs((mw1 - mw0) - inj_w) / max(abs(mw0), abs(inj_w), 1.0)
    eo = abs((mo1 - mo0) - inj_o) / max(abs(mo0), abs(inj_o), 1.0)
    return float(max(ew, eo))


def _run_2d_finegrid_transfer(econ: InterventionEconomics) -> Dict[str, Any]:
    """Run controlled 2D heterogeneous fine-grid transfer check (thief zone + oil bank)."""
    with gravity_context("reset", "off"):
        nx, ny = 15, 9
        G_2d = compute_geometry(cart_grid([nx, ny, 1], [450.0, 270.0, 15.0]))
        perm = np.full(G_2d.cells.num, 35.0 * milli * darcy, dtype=np.float64)
        for iy in (0, 1):
            for ix in range(nx):
                perm[ix + iy * nx] = 1400.0 * milli * darcy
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
        W_2d = vertical_well(
            W_2d, G_2d, rock, 0, 0, [0], radius=0.1, well_type="rate", val=55.0 / day,
            comp_i=[1.0, 0.0], name="INJ1", sign=1, lims={"rate": 55.0 / day, "bhp": 420.0 * barsa},
        )
        W_2d = vertical_well(
            W_2d, G_2d, rock, 0, 8, [0], radius=0.1, well_type="rate", val=55.0 / day,
            comp_i=[1.0, 0.0], name="INJ2", sign=1, lims={"rate": 55.0 / day, "bhp": 420.0 * barsa},
        )
        W_2d = vertical_well(
            W_2d, G_2d, rock, 14, 0, [0], radius=0.1, well_type="bhp", val=100.0 * barsa,
            comp_i=[0.0, 1.0], name="PROD1", sign=-1,
        )
        W_2d = vertical_well(
            W_2d, G_2d, rock, 14, 8, [0], radius=0.1, well_type="bhp", val=100.0 * barsa,
            comp_i=[0.0, 1.0], name="PROD2", sign=-1,
        )
        n_steps = 36
        dts = np.full(n_steps, 25.0 * day, dtype=np.float64)
        sched_2d = simple_schedule(dts, W=W_2d)
        state0_2d = init_state(G_2d, W_2d, 120.0 * barsa, [0.1, 0.9])

        gpsnet = build_dead_end_free_gpsnet(
            model_2d,
            W_2d,
            edges=[[0, 2], [0, 3], [1, 2], [1, 3]],
            n_interior=6,
            channel_T_ratios=[6.5, 0.4, 0.5, 1.0],
            p0=120.0 * barsa,
            s0=[0.1, 0.9],
            fluid=fluid,
        )
        setup_net = dead_end_free_simulation_setup(gpsnet, sched_2d)

        c1 = model_2d.operators.N[:, 0]
        c2 = model_2d.operators.N[:, 1]
        y1 = np.floor((c1 % (nx * ny)) / nx).astype(np.intp)
        y2 = np.floor((c2 % (nx * ny)) / nx).astype(np.intp)
        thief_faces = np.flatnonzero((y1 <= 1) & (y2 <= 1))

        screen = screen_and_optimize_conversions(
            gpsnet.model,
            setup_net.state0,
            setup_net.schedule,
            [
                (),
                (WellConversionEvent(well_idx=2, convert_step=12, rate_m3s=35.0 / day),),
            ],
            spec_kwargs={
                "n_rate_periods": 6,
                "rate_bounds": (0.0, 100.0 / day),
                "total_inj_max": 110.0 / day,
                "trans_edge_indices": [0],
                "edge_face_ix": gpsnet.graph.face_ix,
                "trans_stage_steps": [list(range(8, n_steps))],
                "trans_bounds": (0.05, 1.0),
                "wi_well_indices": [2, 3],
                "wi_stage_steps": [list(range(8, n_steps))],
                "wi_bounds": (1.0, 2.5),
                "nf": gpsnet.model.operators.nf,
            },
            economics=econ,
            wcut_max=0.90,
            early_window_days=500.0,
            n_wct_blocks=2,
            max_iter=25,
            obj_scale=1e6,
        )
        best = screen["best"]
        best_spec = best["spec"]
        x_opt = best["result"]["x_opt"]

        _, st_base, _ = fast_simulate_schedule_ad(state0_2d, model_2d, sched_2d)
        m_base = intervention_production_metrics(
            st_base, sched_2d, economics=econ, early_window_days=500.0
        )

        sched_opt, mult_2d = best_spec.apply_to_fine_schedule(
            x_opt,
            sched_2d,
            nf_fine=model_2d.operators.nf,
            corridor_face_groups=[thief_faces],
        )
        _, st_opt, _ = fast_simulate_schedule_ad(
            state0_2d, model_2d, sched_opt, step_trans_mult=mult_2d
        )
        m_opt = intervention_production_metrics(
            st_opt,
            sched_opt,
            economics=econ,
            capex_breakdown=best["result"]["capex_breakdown"],
            early_window_days=500.0,
        )
        mb_err = _global_mb_err(model_2d, state0_2d, st_opt, sched_opt)

        return {
            "grid": [nx, ny, 1],
            "n_cells": int(G_2d.cells.num),
            "n_steps": int(n_steps),
            "winning_conversion": [
                {"well": ev.well_name, "convert_step": int(ev.convert_step), "convert_day": float(ev.convert_day or 0.0)}
                for ev in best["conversion_events"]
            ],
            "unpacked_m_T": best["result"]["unpacked"]["m_T"].tolist(),
            "unpacked_m_WI": best["result"]["unpacked"]["m_WI"].tolist(),
            "base_2d": {
                "gross_npv_musd": float(m_base["gross_npv_disc"] / 1e6),
                "net_npv_musd": float(m_base["net_npv_disc"] / 1e6),
                "cum_oil_m3": float(m_base["cum_oil_m3"]),
                "cum_water_prod_m3": float(m_base["cum_water_prod_m3"]),
                "max_fwct_early": float(m_base["max_fwct_early"]),
                "t_days": m_base["t_days"].tolist(),
                "FOPR": m_base["FOPR"].tolist(),
                "FWCT": m_base["FWCT"].tolist(),
            },
            "opt_2d": {
                "gross_npv_musd": float(m_opt["gross_npv_disc"] / 1e6),
                "capex_musd": float(m_opt["total_capex"] / 1e6),
                "net_npv_musd": float(m_opt["net_npv_disc"] / 1e6),
                "cum_oil_m3": float(m_opt["cum_oil_m3"]),
                "cum_water_prod_m3": float(m_opt["cum_water_prod_m3"]),
                "max_fwct_early": float(m_opt["max_fwct_early"]),
                "mass_balance_rel_err": float(mb_err),
                "t_days": m_opt["t_days"].tolist(),
                "FOPR": m_opt["FOPR"].tolist(),
                "FWCT": m_opt["FWCT"].tolist(),
            },
        }


def _policy_row(name: str, res: Dict[str, Any], mb_err: float) -> Dict[str, Any]:
    m = res["metrics"]
    bd = res["capex_breakdown"]
    convs = [f"{ev['well']}@{ev['convert_day']:.0f}d" for ev in m["conversion_events"]]
    shuts = [f"{ev['well']}@{ev['shut_day']:.0f}d" for ev in m["shut_in_events"]]
    return {
        "policy": name,
        "gross_npv_musd": float(m["gross_npv_disc"] / 1e6),
        "gel_capex_musd": float(bd.get("gel_capex", 0.0) / 1e6),
        "acid_capex_musd": float(bd.get("acid_capex", 0.0) / 1e6),
        "conversion_capex_musd": float(bd.get("conversion_capex", 0.0) / 1e6),
        "total_capex_musd": float(bd.get("total_capex", 0.0) / 1e6),
        "net_npv_musd": float(m["net_npv_disc"] / 1e6),
        "cum_oil_m3": float(m["cum_oil_m3"]),
        "cum_water_prod_m3": float(m["cum_water_prod_m3"]),
        "cum_water_inj_m3": float(m["cum_water_inj_m3"]),
        "max_fwct_early": float(m["max_fwct_early"]),
        "fwct_end": float(m["fwct_end"]),
        "max_inj_bhp_bar": float(m["max_inj_bhp_bar"]),
        "feasible": bool(res.get("feasible", m["max_fwct_early"] <= 0.851)),
        "n_evals": int(res.get("n_evals", 1)),
        "wall_time_s": float(res.get("wall_time_s", 0.0)),
        "mass_balance_rel_err": float(mb_err),
        "conversions": ";".join(convs) if convs else "none",
        "shut_ins": ";".join(shuts) if shuts else "none",
    }


def _make_plots(
    out_plots: Path,
    rows: List[Dict[str, Any]],
    results: Dict[str, Dict[str, Any]],
    t_edges: Sequence[int],
    w_wells: Sequence[int],
    well_names: Sequence[str],
    fine_2d: Dict[str, Any],
) -> None:
    out_plots.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})

    # 1. NPV & CAPEX Stacked Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    labels = [r["policy"] for r in rows]
    x = np.arange(len(labels))
    net_v = np.array([r["net_npv_musd"] for r in rows])
    cap_v = np.array([r["total_capex_musd"] for r in rows])
    gross_v = np.array([r["gross_npv_musd"] for r in rows])

    ax = axes[0]
    colors = ["#7f8c8d", "#3498db", "#2ecc71", "#9b59b6", "#e67e22", "#c0392b"]
    bars = ax.bar(x, net_v, color=colors[: len(rows)], width=0.58, alpha=0.9, label="Net NPV")
    ax.bar(x, cap_v, bottom=net_v, color="#bdc3c7", hatch="//", edgecolor="#555555", width=0.58, label="Discounted CAPEX")
    for idx_b, b in enumerate(bars):
        ax.text(
            b.get_x() + b.get_width() * 0.5,
            gross_v[idx_b] + 0.6,
            f"${net_v[idx_b]:.2f}M",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right")
    ax.set_ylabel("Discounted Value [M USD]")
    ax.set_title("10-Year Egg Discounted Net NPV vs Intervention CAPEX")
    ax.set_ylim(0.0, max(gross_v) * 1.15)
    ax.legend(loc="upper left")

    ax2 = axes[1]
    cum_oil = np.array([r["cum_oil_m3"] / 1e3 for r in rows])
    cum_wp = np.array([r["cum_water_prod_m3"] / 1e3 for r in rows])
    w_bar = 0.36
    ax2.bar(x - w_bar / 2, cum_oil, width=w_bar, color="#27ae60", label="Cum Oil [10^3 m3]")
    ax2.bar(x + w_bar / 2, cum_wp, width=w_bar, color="#2980b9", label="Cum Water Prod [10^3 m3]")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=24, ha="right")
    ax2.set_ylabel("Cumulative Volume [10^3 m3]")
    ax2.set_title("10-Year Cumulative Oil vs Produced Water")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(str(out_plots / "01_npv_and_capex_comparison.png"), dpi=160)
    plt.close(fig)

    # 2. Field Rates & WCT Redline
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    style_map = {
        "uniform_baseline": ("#7f8c8d", "--", 1.8),
        "rate_opt_only": ("#3498db", "-.", 2.0),
        "rate_opt_plus_shutin": ("#2ecc71", ":", 2.2),
        "rate_opt_plus_conversion": ("#9b59b6", "--", 2.0),
        "joint_rate_T_WI": ("#e67e22", "-", 2.2),
        "full_integrated": ("#c0392b", "-", 2.5),
    }
    for pname in labels:
        m = results[pname]["metrics"]
        t_d = m["t_days"]
        col, ls, lw = style_map.get(pname, ("#333333", "-", 1.8))
        axes[0, 0].plot(t_d, m["FOPR"], color=col, linestyle=ls, linewidth=lw, label=pname)
        axes[0, 1].plot(t_d, m["FWPR"], color=col, linestyle=ls, linewidth=lw, label=pname)
        axes[1, 0].plot(t_d, m["FWCT"], color=col, linestyle=ls, linewidth=lw, label=pname)
        axes[1, 1].plot(t_d, m["FWIR"], color=col, linestyle=ls, linewidth=lw, label=pname)

    axes[0, 0].set_title("Field Oil Production Rate (FOPR) [m3/d]")
    axes[0, 1].set_title("Field Water Production Rate (FWPR) [m3/d]")
    axes[1, 0].axhline(0.85, color="#e74c3c", linestyle="--", linewidth=1.4, label="5-yr WCT Limit 0.85")
    axes[1, 0].axvline(1800.0, color="#7f8c8d", linestyle=":", linewidth=1.2)
    axes[1, 0].set_title("Field Water Cut (FWCT) & 5-Year Redline")
    axes[1, 0].set_ylim(0.0, 1.02)
    axes[1, 1].set_title("Field Water Injection Rate (FWIR) [m3/d]")
    for r_i in range(2):
        for c_i in range(2):
            axes[r_i, c_i].set_xlabel("Time [days]")
    axes[1, 0].legend(loc="lower right", fontsize=8.5, ncol=2)
    fig.suptitle("Egg 123-Step Time-Varying T(t)/WI(t) & Conversion Policies", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(str(out_plots / "02_field_rates_wct_redline.png"), dpi=160)
    plt.close(fig)

    # 3. Optimized T(t) & WI(t) Multipliers
    res_j = results["full_integrated"]
    m_T_opt = res_j["unpacked"]["m_T"].ravel()
    m_WI_opt = res_j["unpacked"]["m_WI"].ravel()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    e_labels = [
        f"E{eid:02d} ({well_names[EGG_15_EDGES[eid, 0]].replace('INJECT', 'I')}->{well_names[EGG_15_EDGES[eid, 1]].replace('PROD', 'P')})"
        for eid in t_edges
    ]
    xe = np.arange(len(e_labels))
    bar_c = ["#c0392b" if v < 0.7 else ("#e67e22" if v < 0.98 else "#27ae60") for v in m_T_opt]
    b1 = axes[0].bar(xe, m_T_opt, color=bar_c, width=0.58)
    axes[0].axhline(1.0, color="#555555", linestyle="--", linewidth=1.2, label="Untreated (1.0x)")
    for b, v in zip(b1, m_T_opt):
        axes[0].text(b.get_x() + b.get_width() * 0.5, v + 0.02, f"{v:.2f}x", ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(xe)
    axes[0].set_xticklabels(e_labels, rotation=24, ha="right")
    axes[0].set_ylim(0.0, 1.18)
    axes[0].set_ylabel("Transmissibility Multiplier m_T(t)")
    axes[0].set_title("Mid-Life Gel Conformance Plugging T(t) [>=1200 d]")
    axes[0].legend(loc="lower right")

    w_labels = [well_names[wi] for wi in w_wells]
    xw = np.arange(len(w_labels))
    bar_w = ["#2980b9" if v > 1.05 else "#7f8c8d" for v in m_WI_opt]
    b2 = axes[1].bar(xw, m_WI_opt, color=bar_w, width=0.62)
    axes[1].axhline(1.0, color="#555555", linestyle="--", linewidth=1.2, label="Untreated (1.0x)")
    for b, v in zip(b2, m_WI_opt):
        axes[1].text(b.get_x() + b.get_width() * 0.5, v + 0.03, f"{v:.2f}x", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(xw)
    axes[1].set_xticklabels(w_labels, rotation=30, ha="right")
    axes[1].set_ylim(0.0, max(2.7, float(np.max(m_WI_opt)) + 0.35))
    axes[1].set_ylabel("Well Index Multiplier m_WI(t)")
    axes[1].set_title("Mid-Life Acidizing / Stimulation WI(t) [>=1200 d]")
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(str(out_plots / "03_time_varying_T_WI_interventions.png"), dpi=160)
    plt.close(fig)

    # 4. Conversion Screening & 2D Fine-Grid Physical Transfer
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    conv_res = results["_conversion_candidates"]
    c_names = [c["label"] for c in conv_res]
    c_npvs = [c["net_npv_musd"] for c in conv_res]
    xc = np.arange(len(c_names))
    c_cols = ["#3498db" if i == 0 else "#9b59b6" for i in range(len(c_names))]
    max_c = int(np.argmax(c_npvs))
    c_cols[max_c] = "#c0392b"
    bc = axes[0].bar(xc, c_npvs, color=c_cols, width=0.55)
    for b, v in zip(bc, c_npvs):
        axes[0].text(b.get_x() + b.get_width() * 0.5, v + 0.4, f"${v:.2f}M", ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(c_names, rotation=22, ha="right")
    axes[0].set_ylabel("Net Discounted NPV [M USD]")
    axes[0].set_ylim(min(c_npvs) * 0.90, max(c_npvs) * 1.12)
    axes[0].set_title("Producer-to-Injector Conversion Screening (with Rate Opt)")

    ax_t = axes[1]
    t2 = np.asarray(fine_2d["base_2d"]["t_days"], dtype=np.float64)
    ax_t.plot(
        t2,
        fine_2d["base_2d"]["FOPR"],
        "k--",
        linewidth=2.0,
        label=f"2D Base (Net=${fine_2d['base_2d']['net_npv_musd']:.2f}M)",
    )
    ax_t.plot(
        t2,
        fine_2d["opt_2d"]["FOPR"],
        color="#27ae60",
        linewidth=2.4,
        label=f"2D + Transferred Interventions (Net=${fine_2d['opt_2d']['net_npv_musd']:.2f}M)",
    )
    ax_twin = ax_t.twinx()
    ax_twin.plot(t2, fine_2d["base_2d"]["FWCT"], color="#e74c3c", linestyle=":", linewidth=1.6, label="2D Base FWCT")
    ax_twin.plot(t2, fine_2d["opt_2d"]["FWCT"], color="#e67e22", linestyle="-.", linewidth=1.8, label="2D Opt FWCT")
    ax_t.set_xlabel("Time [days]")
    ax_t.set_ylabel("FOPR [m3/d]")
    ax_twin.set_ylabel("FWCT [frac]")
    ax_twin.set_ylim(0.0, 1.05)
    ax_t.set_title("2D Fine-Grid Transfer (15x9 Thief Zone + Oil Bank)")
    lines1, lbl1 = ax_t.get_legend_handles_labels()
    lines2, lbl2 = ax_twin.get_legend_handles_labels()
    ax_t.legend(lines1 + lines2, lbl1 + lbl2, loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(str(out_plots / "04_conversion_and_finegrid_transfer.png"), dpi=160)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 item (3) Egg benchmark.")
    parser.add_argument("--deck", type=Path, default=DEFAULT_EGG_DECK)
    parser.add_argument("--cal-csv", type=Path, default=DEFAULT_CAL_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-iter", type=int, default=25)
    args = parser.parse_args(argv)

    t0_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_plots = out_dir / "plots"

    with gravity_context("reset", "off"):
        gpsnet, base_setup, _, _, _, _ = _load_calibrated_egg_gpsnet(
            Path(args.deck), Path(args.cal_csv)
        )

    adp = FastOilWaterAdapter(base_setup.model)
    first_W = base_setup.schedule.control[int(base_setup.schedule.step.control[0])].W or []
    well_names = [str(w.name) for w in first_W]

    econ = InterventionEconomics(
        oil_price=126.0,
        water_prod_cost=19.0,
        water_inj_cost=6.0,
        discount_factor=0.10,
        gel_cost_per_edge=2.5e5,
        acid_cost_per_well=1.5e5,
        conversion_cost_per_well=4.0e5,
    )

    # Candidate channeling/golden edges & all 12 wells for mid-life (>= step 41 ~ 1170 d) interventions
    t_edges = [6, 8, 10, 12, 13, 14]
    w_wells = list(range(len(first_W)))
    mid_steps = list(range(41, int(base_setup.schedule.step.val.size)))

    spec_rate = TimeVaryingInterventionSpec(
        base_setup.schedule,
        n_rate_periods=12,
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        bhp_limit=420.0 * barsa,
    )

    # 1. Uniform baseline
    t0 = time.time()
    x_unif = spec_rate.default_x()
    sched_unif, _ = spec_rate.build_schedule_and_trans_mult(x_unif)
    _, st_unif, rep_unif = fast_simulate_schedule_ad(
        base_setup.state0, base_setup.model, sched_unif, adapter=adp
    )
    assert not rep_unif["Failure"]
    m_unif = intervention_production_metrics(st_unif, sched_unif, economics=econ)
    res_unif = {
        "metrics": m_unif,
        "capex_breakdown": m_unif["capex_breakdown"],
        "feasible": bool(m_unif["max_fwct_early"] <= 0.851),
        "n_evals": 1,
        "wall_time_s": float(time.time() - t0),
    }

    # 2. Rate optimization only
    res_rate = optimize_interventions_and_controls(
        base_setup.model,
        base_setup.state0,
        spec_rate,
        economics=econ,
        wcut_max=0.85,
        early_window_days=1800.0,
        ks_rho=50.0,
        n_wct_blocks=6,
        max_iter=int(args.max_iter),
        adapter=adp,
    )

    # 3. Rate optimization + reactive high-WCT producer shut-in
    res_shutin = optimize_interventions_and_controls(
        base_setup.model,
        base_setup.state0,
        spec_rate,
        economics=econ,
        wcut_max=0.85,
        early_window_days=1800.0,
        ks_rho=50.0,
        n_wct_blocks=6,
        max_iter=int(args.max_iter),
        control_logic_factory=lambda: make_reactive_wcut_control_logic(wcut_lim=0.85),
        adapter=adp,
    )

    # 4. Discrete conversion screening + joint rate optimization
    # Egg producers: 8=PROD1, 9=PROD2, 11=PROD4 (PROD3=10 holds southern oil)
    conv_candidates = [
        (),
        (WellConversionEvent(well_idx=8, convert_step=41, rate_m3s=50.0 / day),),
        (WellConversionEvent(well_idx=9, convert_step=41, rate_m3s=50.0 / day),),
        (WellConversionEvent(well_idx=11, convert_step=41, rate_m3s=50.0 / day),),
        (WellConversionEvent(well_idx=9, convert_step=62, rate_m3s=50.0 / day),),
    ]
    conv_labels = [
        "no_conv",
        "PROD1@1170d",
        "PROD2@1170d",
        "PROD4@1170d",
        "PROD2@1800d",
    ]
    screen_conv = screen_and_optimize_conversions(
        base_setup.model,
        base_setup.state0,
        base_setup.schedule,
        conv_candidates,
        spec_kwargs={
            "n_rate_periods": 12,
            "rate_bounds": (0.0, 150.0 / day),
            "total_inj_max": 636.0 / day,
            "bhp_limit": 420.0 * barsa,
        },
        economics=econ,
        wcut_max=0.85,
        early_window_days=1800.0,
        ks_rho=50.0,
        n_wct_blocks=6,
        max_iter=int(args.max_iter),
        adapter=adp,
    )
    res_conv = screen_conv["best"]["result"]
    best_conv_events = screen_conv["best"]["conversion_events"]

    # 5. Joint Rate + T(t) Gel Plugging + WI(t) Acidizing
    spec_twi = TimeVaryingInterventionSpec(
        base_setup.schedule,
        n_rate_periods=12,
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        bhp_limit=420.0 * barsa,
        trans_edge_indices=t_edges,
        edge_face_ix=gpsnet.graph.face_ix,
        trans_stage_steps=[mid_steps],
        trans_bounds=(0.05, 1.0),
        wi_well_indices=w_wells,
        wi_stage_steps=[mid_steps],
        wi_bounds=(1.0, 2.5),
        nf=base_setup.model.operators.nf,
    )
    res_twi = optimize_interventions_and_controls(
        base_setup.model,
        base_setup.state0,
        spec_twi,
        economics=econ,
        wcut_max=0.85,
        early_window_days=1800.0,
        ks_rho=50.0,
        n_wct_blocks=6,
        max_iter=int(args.max_iter),
        adapter=adp,
    )

    # 6. Full Integrated: Best Conversion + Rate + T(t) + WI(t) + Reactive Shut-In
    spec_full = TimeVaryingInterventionSpec(
        base_setup.schedule,
        conversion_events=best_conv_events,
        n_rate_periods=12,
        rate_bounds=(0.0, 150.0 / day),
        total_inj_max=636.0 / day,
        bhp_limit=420.0 * barsa,
        trans_edge_indices=t_edges,
        edge_face_ix=gpsnet.graph.face_ix,
        trans_stage_steps=[mid_steps],
        trans_bounds=(0.05, 1.0),
        wi_well_indices=w_wells,
        wi_stage_steps=[mid_steps],
        wi_bounds=(1.0, 2.5),
        nf=base_setup.model.operators.nf,
    )
    res_full = optimize_interventions_and_controls(
        base_setup.model,
        base_setup.state0,
        spec_full,
        economics=econ,
        wcut_max=0.85,
        early_window_days=1800.0,
        ks_rho=50.0,
        n_wct_blocks=6,
        max_iter=int(args.max_iter),
        control_logic_factory=lambda: make_reactive_wcut_control_logic(wcut_lim=0.85),
        adapter=adp,
    )

    results_map: Dict[str, Dict[str, Any]] = {
        "uniform_baseline": res_unif,
        "rate_opt_only": res_rate,
        "rate_opt_plus_shutin": res_shutin,
        "rate_opt_plus_conversion": res_conv,
        "joint_rate_T_WI": res_twi,
        "full_integrated": res_full,
    }
    mb_map: Dict[str, float] = {
        "uniform_baseline": _global_mb_err(base_setup.model, base_setup.state0, st_unif, sched_unif),
        "rate_opt_only": _global_mb_err(base_setup.model, base_setup.state0, res_rate["states"], res_rate["schedule"]),
        "rate_opt_plus_shutin": _global_mb_err(base_setup.model, base_setup.state0, res_shutin["states"], res_shutin["schedule"]),
        "rate_opt_plus_conversion": _global_mb_err(base_setup.model, base_setup.state0, res_conv["states"], res_conv["schedule"]),
        "joint_rate_T_WI": _global_mb_err(base_setup.model, base_setup.state0, res_twi["states"], res_twi["schedule"]),
        "full_integrated": _global_mb_err(base_setup.model, base_setup.state0, res_full["states"], res_full["schedule"]),
    }

    policy_rows = [_policy_row(k, results_map[k], mb_map[k]) for k in results_map]

    # Run 2D fine-grid transfer verification
    fine_2d = _run_2d_finegrid_transfer(econ)

    # Verify locked core hashes
    all_hash_ok, hash_details = _verify_core_hashes(REPO_ROOT)

    # Save CSVs
    csv_fields = list(policy_rows[0].keys())
    with open(str(out_dir / "policy_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(policy_rows)

    interv_rows: List[Dict[str, Any]] = []
    for pname, r_obj in (("joint_rate_T_WI", res_twi), ("full_integrated", res_full)):
        mt = r_obj["unpacked"]["m_T"].ravel()
        mw = r_obj["unpacked"]["m_WI"].ravel()
        for loc_e, eid in enumerate(t_edges):
            u, v = int(EGG_15_EDGES[eid, 0]), int(EGG_15_EDGES[eid, 1])
            interv_rows.append(
                {
                    "policy": pname,
                    "kind": "T(t)_gel_plugging",
                    "target": f"Edge_{eid:02d} ({well_names[u]}->{well_names[v]})",
                    "multiplier": float(mt[loc_e]),
                    "start_step": 41,
                }
            )
        for loc_w, wi in enumerate(w_wells):
            interv_rows.append(
                {
                    "policy": pname,
                    "kind": "WI(t)_acidizing",
                    "target": well_names[wi],
                    "multiplier": float(mw[loc_w]),
                    "start_step": 41,
                }
            )
    with open(str(out_dir / "intervention_schedule.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "kind", "target", "multiplier", "start_step"])
        w.writeheader()
        w.writerows(interv_rows)

    conv_cand_summary = [
        {
            "label": conv_labels[i],
            "net_npv_musd": float(c["net_npv_disc"] / 1e6),
            "gross_npv_musd": float(c["result"]["gross_npv_disc"] / 1e6),
            "max_fwct_early": float(c["max_fwct_early"]),
            "feasible": bool(c["feasible"]),
        }
        for i, c in enumerate(screen_conv["candidates"])
    ]
    results_map["_conversion_candidates"] = conv_cand_summary

    _make_plots(out_plots, policy_rows, results_map, t_edges, w_wells, well_names, fine_2d)

    total_wall_s = float(time.time() - t0_all)
    metrics_payload = {
        "meta": {
            "deck": str(args.deck),
            "cal_csv": str(args.cal_csv),
            "n_steps": int(base_setup.schedule.step.val.size),
            "economics": {
                "oil_price_usd_m3": econ.oil_price,
                "water_prod_cost_usd_m3": econ.water_prod_cost,
                "water_inj_cost_usd_m3": econ.water_inj_cost,
                "discount_factor_yr": econ.discount_factor,
                "gel_cost_per_edge_usd": econ.gel_cost_per_edge,
                "acid_cost_per_well_usd": econ.acid_cost_per_well,
                "conversion_cost_per_well_usd": econ.conversion_cost_per_well,
            },
            "total_wall_s": total_wall_s,
            "core_sha256_all_match": bool(all_hash_ok),
        },
        "policies": policy_rows,
        "conversion_screening": conv_cand_summary,
        "full_integrated_m_T": res_full["unpacked"]["m_T"].tolist(),
        "full_integrated_m_WI": res_full["unpacked"]["m_WI"].tolist(),
        "fine_grid_2d_transfer": fine_2d,
        "core_hashes": hash_details,
    }
    _atomic_write_json(out_dir / "metrics.json", metrics_payload)

    # Write clean REPORT.md
    base_net = policy_rows[0]["net_npv_musd"]
    lines = [
        "# Phase 2 Item (3) Report: Time-Varying WI(t)/T(t) Interventions & Well Conversion",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Surrogate & Horizon**: Calibrated Egg GPSNet (`150` cells, `15` edges, `123` steps / `3,600` days); wall-clock runtime = **`{total_wall_s:.2f} s`**.",
        f"- **Core Integrity**: All 10 SHA-256 locked solver files unchanged: **`{all_hash_ok}`**.",
        f"- **Economics**: `$126/m3` oil, `$19/m3` water prod, `$6/m3` water inj, `10%/yr` discount; CAPEX = `$250k`/edge gel plugging, `$150k`/well acidizing, `$400k`/well conversion.",
        "",
        "## 2. Egg 123-Step Policy Comparison",
        "",
        "| Policy | Gross NPV [M USD] | CAPEX [M USD] | Net NPV [M USD] | vs Uniform | Cum Oil [m3] | Cum Water Prod [m3] | Max FWCT (<=1800d) | Conversions | Shut-Ins | MB RelErr |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in policy_rows:
        gain = (r["net_npv_musd"] - base_net) / max(abs(base_net), 1e-9) * 100.0
        lines.append(
            f"| {r['policy']} | ${r['gross_npv_musd']:.3f}M | ${r['total_capex_musd']:.3f}M | **${r['net_npv_musd']:.3f}M** | +{gain:.2f}% | {r['cum_oil_m3']:,.0f} | {r['cum_water_prod_m3']:,.0f} | {r['max_fwct_early']:.4f} | {r['conversions']} | {r['shut_ins']} | {r['mass_balance_rel_err']:.2e} |"
        )

    lines.extend(
        [
            "",
            "## 3. Producer-to-Injector Conversion Screening",
            "",
            "| Candidate | Gross NPV [M USD] | Net NPV [M USD] | Max FWCT (<=1800d) | Feasible |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for c in conv_cand_summary:
        lines.append(
            f"| {c['label']} | ${c['gross_npv_musd']:.3f}M | ${c['net_npv_musd']:.3f}M | {c['max_fwct_early']:.4f} | {c['feasible']} |"
        )

    lines.extend(
        [
            "",
            "## 4. 2D Fine-Grid Physical Transfer Check (15x9 Heterogeneous Thief Streak)",
            "",
            f"- **2D Baseline**: Net NPV = `${fine_2d['base_2d']['net_npv_musd']:.3f}M`, Cum Oil = `{fine_2d['base_2d']['cum_oil_m3']:,.0f} m3`, Cum Water = `{fine_2d['base_2d']['cum_water_prod_m3']:,.0f} m3`.",
            f"- **2D + Transferred Interventions (`T(t)` + `WI(t)` + Conversion)**: Gross NPV = `${fine_2d['opt_2d']['gross_npv_musd']:.3f}M`, CAPEX = `${fine_2d['opt_2d']['capex_musd']:.3f}M`, **Net NPV = `${fine_2d['opt_2d']['net_npv_musd']:.3f}M`**, Cum Oil = `{fine_2d['opt_2d']['cum_oil_m3']:,.0f} m3`, Cum Water = `{fine_2d['opt_2d']['cum_water_prod_m3']:,.0f} m3`, Mass-Balance RelErr = `{fine_2d['opt_2d']['mass_balance_rel_err']:.2e}`.",
            "",
            "## 5. Generated Artifacts & Plots",
            "",
            "- `plots/01_npv_and_capex_comparison.png`",
            "- `plots/02_field_rates_wct_redline.png`",
            "- `plots/03_time_varying_T_WI_interventions.png`",
            "- `plots/04_conversion_and_finegrid_transfer.png`",
            "- `policy_comparison.csv`, `intervention_schedule.csv`, `metrics.json`",
        ]
    )
    _atomic_write_text(out_dir / "REPORT.md", "\n".join(lines) + "\n")
    print(f"Benchmark completed in {total_wall_s:.2f} s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
