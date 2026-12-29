#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated OPM Flow 3D Sector vs INTERSECT Reconciliation & Cross-Scenario Verification.

Compares OPM Flow .SMSPEC/.UNSMRY results against `reference_intersect/intersect_core_obs.csv`
across all 26 SECTOR_DEMO core wells (sector totals + per-well metrics + optional BASE - OPT1 delta),
writing reconciliation_report.json, reconciliation_report.md, and Apple-minimalist PNG figure.
"""

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

SECTOR_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SECTOR_DIR.parent
INTERSECT_PARSER_DIR = TOOLS_DIR / "intersect_parser"
for p_str in (str(INTERSECT_PARSER_DIR), str(SECTOR_DIR)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

import ecl_common  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opm_adapter import read_opm_summary_to_df  # noqa: E402
from history_match import normalize_obs_dataframe  # noqa: E402


PALETTE = {
    "bg": "#FAF8F5",
    "card": "#FFFFFF",
    "border": "#E4DFD5",
    "spine": "#C8C2B6",
    "grid": "#ECE8DF",
    "text": "#2C3038",
    "muted": "#5E6570",
    "blue_deep": "#1F4E79",
    "blue_mid": "#4F81BD",
    "amber": "#C97A2B",
    "terra": "#B85042",
}


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _safe_r2(obs: np.ndarray, sim: np.ndarray) -> Optional[float]:
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    if ss_tot < 1e-12:
        return None
    return float(1.0 - np.sum((obs - sim) ** 2) / ss_tot)


def reconcile_single_scenario(
    sector_dir: Union[str, Path],
    opm_out_dir: Optional[Union[str, Path]] = None,
    plot_path: Optional[Union[str, Path]] = None,
    obs_csv_override: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compare OPM Flow core-26-well output against INTERSECT/field observations for one scenario."""
    sdir = Path(sector_dir).resolve()
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    data_p = Path(manifest["data_path"])
    out_d = Path(opm_out_dir).resolve() if opm_out_dir else (sdir / "opm_out")
    ref_csv = Path(obs_csv_override).resolve() if obs_csv_override else Path(manifest["reference_obs_csv"])

    with ref_csv.open("r", encoding="utf-8-sig", newline="") as f:
        df_obs_raw = pd.read_csv(f)
    df_obs, obs_qc = normalize_obs_dataframe(df_obs_raw)

    core_prds = list(manifest["core_producers"])
    core_injs = list(manifest["core_injectors"])
    core_all = core_prds + core_injs

    df_opm = read_opm_summary_to_df(
        out_d,
        case_stem=data_p.stem,
        wanted_keywords=["WOPR", "WWPR", "WGPR", "WLPR", "WWCT", "WBHP", "WBP9", "WWIR"],
        wanted_wells=core_all,
    )

    # Pivot OPM summary to (date, well) columns
    piv = df_opm.pivot_table(index=["date", "entity"], columns="keyword", values="value", aggfunc="last").reset_index()
    piv = piv.rename(columns={"entity": "well"})

    # Align by exact date & well
    merged = pd.merge(df_obs, piv, on=["date", "well"], how="inner")
    if merged.empty:
        raise ValueError("No overlapping (date, well) rows between OPM {} and INTERSECT {}".format(out_d, ref_csv))

    prd_m = merged[merged["well"].isin(core_prds)].copy()
    # Skip step 0 (initial date) if OPM reports 0 before first timestep
    dates_sorted = sorted(prd_m["date"].unique())
    if len(dates_sorted) > 2:
        prd_eval = prd_m[prd_m["date"] > dates_sorted[0]].copy()
    else:
        prd_eval = prd_m.copy()

    # Core-16-producer totals per date
    tot = prd_eval.groupby("date", as_index=False).agg(
        {
            "wopr_stbd": "sum",
            "wwpr_stbd": "sum",
            "wlpr_stbd": "sum",
            "WOPR": "sum",
            "WWPR": "sum",
            "WLPR": "sum",
        }
    ).sort_values("date")

    obs_qo = tot["wopr_stbd"].values.astype(np.float64)
    sim_qo = tot["WOPR"].values.astype(np.float64)
    obs_qw = tot["wwpr_stbd"].values.astype(np.float64)
    sim_qw = tot["WWPR"].values.astype(np.float64)
    obs_ql = obs_qo + obs_qw
    sim_ql = sim_qo + sim_qw
    obs_fw = np.where(obs_ql > 1.0, obs_qw / obs_ql, 0.0)
    sim_fw = np.where(sim_ql > 1.0, sim_qw / sim_ql, 0.0)

    oil_mae = float(np.mean(np.abs(sim_qo - obs_qo)))
    oil_rel_mae_pct = 100.0 * oil_mae / max(1.0, float(np.mean(obs_qo)))
    wat_mae = float(np.mean(np.abs(sim_qw - obs_qw)))
    wat_rel_mae_pct = 100.0 * wat_mae / max(1.0, float(np.mean(obs_qw)))
    wct_mae_pp = 100.0 * float(np.mean(np.abs(sim_fw - obs_fw)))

    # Per-well producer metrics
    per_well: List[Dict[str, Any]] = []
    outlier_wells: List[Dict[str, Any]] = []
    for w in sorted(core_prds):
        sub = prd_eval[prd_eval["well"] == w]
        if sub.empty:
            continue
        oq = sub["wopr_stbd"].values.astype(np.float64)
        sq = sub["WOPR"].values.astype(np.float64)
        ow = sub["wwpr_stbd"].values.astype(np.float64)
        sw = sub["WWPR"].values.astype(np.float64)
        ofw = np.where(oq + ow > 1.0, ow / np.maximum(oq + ow, 1e-6), 0.0)
        sfw = np.where(sq + sw > 1.0, sw / np.maximum(sq + sw, 1e-6), 0.0)
        obhp = sub["wbhp_psia"].values.astype(np.float64)
        sbhp = sub["WBHP"].values.astype(np.float64) if "WBHP" in sub.columns else np.full_like(obhp, np.nan)
        fin_b = np.isfinite(obhp) & np.isfinite(sbhp) & (obhp > 100.0) & (sbhp > 100.0)
        owbp9 = sub["wbp9_psia"].values.astype(np.float64) if "wbp9_psia" in sub.columns else np.full_like(obhp, np.nan)
        swbp9 = sub["WBP9"].values.astype(np.float64) if "WBP9" in sub.columns else np.full_like(obhp, np.nan)
        fin_p9 = np.isfinite(owbp9) & np.isfinite(swbp9) & (owbp9 > 100.0) & (swbp9 > 100.0)
        rel_mae_o = round(100.0 * float(np.mean(np.abs(sq - oq))) / max(1.0, float(np.mean(oq))), 2)
        wct_mae_w = round(100.0 * float(np.mean(np.abs(sfw - ofw))), 2)
        rec = {
            "well": w,
            "n_steps": int(len(sub)),
            "obs_oil_mean_stbd": round(float(np.mean(oq)), 2),
            "sim_oil_mean_stbd": round(float(np.mean(sq)), 2),
            "oil_rel_mae_pct": rel_mae_o,
            "obs_water_mean_stbd": round(float(np.mean(ow)), 2),
            "sim_water_mean_stbd": round(float(np.mean(sw)), 2),
            "wct_mae_pp": wct_mae_w,
            "bhp_mae_psi": round(float(np.mean(np.abs(sbhp[fin_b] - obhp[fin_b]))), 2) if np.any(fin_b) else None,
            "wbp9_mae_psi": round(float(np.mean(np.abs(swbp9[fin_p9] - owbp9[fin_p9]))), 2) if np.any(fin_p9) else None,
            "wbp9_bias_psi": round(float(np.mean(swbp9[fin_p9] - owbp9[fin_p9])), 2) if np.any(fin_p9) else None,
        }
        per_well.append(rec)
        if rel_mae_o > 20.0 or wct_mae_w > 10.0:
            outlier_wells.append(
                {
                    "well": w,
                    "oil_rel_mae_pct": rel_mae_o,
                    "wct_mae_pp": wct_mae_w,
                    "reason": "Oil RelMAE > 20% or WCT MAE > 10pp",
                }
            )

    # Core-10-injector totals & per-well injector metrics
    inj_m = merged[merged["well"].isin(core_injs)].copy()
    if len(dates_sorted) > 2:
        inj_eval = inj_m[inj_m["date"] > dates_sorted[0]].copy()
    else:
        inj_eval = inj_m.copy()

    per_well_injectors: List[Dict[str, Any]] = []
    injector_totals: Dict[str, Any] = {}
    if not inj_eval.empty and "WWIR" in inj_eval.columns:
        inj_tot = inj_eval.groupby("date", as_index=False).agg({"wwir_stbd": "sum", "WWIR": "sum"}).sort_values("date")
        obs_qi = inj_tot["wwir_stbd"].values.astype(np.float64)
        sim_qi = inj_tot["WWIR"].values.astype(np.float64)
        inj_mae = float(np.mean(np.abs(sim_qi - obs_qi)))
        injector_totals = {
            "obs_inj_mean_bwpd": round(float(np.mean(obs_qi)), 2),
            "sim_inj_mean_bwpd": round(float(np.mean(sim_qi)), 2),
            "inj_mae_bwpd": round(inj_mae, 2),
            "inj_rel_mae_pct": round(100.0 * inj_mae / max(1.0, float(np.mean(obs_qi))), 2),
        }
        for w in sorted(core_injs):
            sub = inj_eval[inj_eval["well"] == w]
            if sub.empty:
                continue
            oi = sub["wwir_stbd"].values.astype(np.float64)
            si = sub["WWIR"].values.astype(np.float64)
            obhp = sub["wbhp_psia"].values.astype(np.float64)
            sbhp = sub["WBHP"].values.astype(np.float64) if "WBHP" in sub.columns else np.full_like(obhp, np.nan)
            fin_b = np.isfinite(obhp) & np.isfinite(sbhp) & (obhp > 100.0) & (sbhp > 100.0)
            per_well_injectors.append(
                {
                    "well": w,
                    "n_steps": int(len(sub)),
                    "obs_inj_mean_bwpd": round(float(np.mean(oi)), 2),
                    "sim_inj_mean_bwpd": round(float(np.mean(si)), 2),
                    "inj_rel_mae_pct": round(100.0 * float(np.mean(np.abs(si - oi))) / max(1.0, float(np.mean(oi))), 2),
                    "bhp_mae_psi": round(float(np.mean(np.abs(sbhp[fin_b] - obhp[fin_b]))), 2) if np.any(fin_b) else None,
                }
            )

    # Optional Apple-minimalist reconciliation chart
    fig_path_str: Optional[str] = None
    if plot_path is not None:
        plt.rcParams.update(
            {
                "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                "axes.unicode_minus": False,
                "figure.facecolor": PALETTE["bg"],
                "axes.facecolor": PALETTE["card"],
            }
        )
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=220)
        x_idx = np.arange(len(tot))
        x_ticks = np.linspace(0, max(0, len(tot) - 1), min(6, len(tot)), dtype=int)
        x_lbls = [tot["date"].iloc[i][:7] for i in x_ticks]

        panels = [
            (axes[0], obs_qo, sim_qo, "SECTOR_DEMO 核心16采油井 总产油 (STB/D)", "Oil Rate (STB/D)"),
            (axes[1], obs_qw, sim_qw, "SECTOR_DEMO 核心16采油井 总产水 (STB/D)", "Water Rate (STB/D)"),
            (axes[2], obs_fw * 100.0, sim_fw * 100.0, "SECTOR_DEMO 核心16采油井 综合含水 (%)", "Water Cut (%)"),
        ]
        for ax, y_obs, y_sim, title, ylab in panels:
            ax.plot(x_idx, y_obs, color=PALETTE["text"], lw=2.2, label="INTERSECT 真值")
            ax.plot(x_idx, y_sim, color=PALETTE["blue_deep"], lw=2.0, ls="--", label="OPM Flow 三维扇区")
            ax.set_title(title, fontsize=10.5, fontweight="bold", color=PALETTE["text"])
            ax.set_ylabel(ylab, fontsize=9.2, color=PALETTE["muted"])
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_lbls, fontsize=8.2, rotation=20)
            ax.grid(True, color=PALETTE["grid"], lw=0.7)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.legend(frameon=False, fontsize=8.5)

        fig.suptitle(
            "Phase 2 OPM Flow 三维扇区 vs INTERSECT 对账 ({} | 网格 {} | 产油RelMAE={:.1f}% | 含水MAE={:.2f}pp)".format(
                manifest["scenario_label"].upper(),
                "x".join(str(x) for x in manifest["sector_dimens"]),
                oil_rel_mae_pct,
                wct_mae_pp,
            ),
            fontsize=11.5,
            fontweight="bold",
            color=PALETTE["text"],
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        pp = Path(plot_path)
        pp.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(pp), dpi=220, facecolor=PALETTE["bg"])
        plt.close(fig)
        fig_path_str = str(pp)

    wbp9_maes = [r["wbp9_mae_psi"] for r in per_well if r.get("wbp9_mae_psi") is not None]
    wbp9_biases = [r["wbp9_bias_psi"] for r in per_well if r.get("wbp9_bias_psi") is not None]
    result = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "scenario_label": manifest["scenario_label"],
        "obs_source": str(ref_csv),
        "obs_qc": obs_qc,
        "sector_dimens": manifest["sector_dimens"],
        "coarsen_ijk": manifest["coarsen_ijk"],
        "n_active": manifest["n_active"],
        "prod_control": manifest["prod_control"],
        "n_eval_steps": int(len(tot)),
        "eval_window": [str(tot["date"].iloc[0]), str(tot["date"].iloc[-1])],
        "sector_totals": {
            "obs_oil_mean_stbd": round(float(np.mean(obs_qo)), 2),
            "sim_oil_mean_stbd": round(float(np.mean(sim_qo)), 2),
            "oil_mae_stbd": round(oil_mae, 2),
            "oil_rel_mae_pct": round(oil_rel_mae_pct, 2),
            "oil_r2": _safe_r2(obs_qo, sim_qo),
            "oil_pearson_r": _safe_pearson(obs_qo, sim_qo),
            "obs_water_mean_stbd": round(float(np.mean(obs_qw)), 2),
            "sim_water_mean_stbd": round(float(np.mean(sim_qw)), 2),
            "water_mae_stbd": round(wat_mae, 2),
            "water_rel_mae_pct": round(wat_rel_mae_pct, 2),
            "water_pearson_r": _safe_pearson(obs_qw, sim_qw),
            "wct_mae_pp": round(wct_mae_pp, 2),
            "obs_wct_start_pct": round(float(obs_fw[0] * 100.0), 2),
            "obs_wct_end_pct": round(float(obs_fw[-1] * 100.0), 2),
            "sim_wct_start_pct": round(float(sim_fw[0] * 100.0), 2),
            "sim_wct_end_pct": round(float(sim_fw[-1] * 100.0), 2),
            "wbp9_mae_psi": round(float(np.mean(wbp9_maes)), 2) if wbp9_maes else None,
            "wbp9_bias_psi": round(float(np.mean(wbp9_biases)), 2) if wbp9_biases else None,
        },
        "injector_totals": injector_totals,
        "per_well": per_well,
        "per_well_injectors": per_well_injectors,
        "outlier_wells": outlier_wells,
        "plot_png": fig_path_str,
    }

    rep_json_p = sdir / "reconciliation_report.json"
    rep_md_p = sdir / "reconciliation_report.md"
    result["report_json"] = str(rep_json_p)
    result["report_md"] = str(rep_md_p)

    # Render Markdown reconciliation report
    st = result["sector_totals"]
    md_lines = [
        "# OPM Flow 3D Sector vs INTERSECT Reconciliation Report",
        "",
        "- **Scenario**: `{}` (`prod_control={}`)".format(manifest["scenario_label"], manifest["prod_control"]),
        "- **Grid**: `{}` (coarsen `{}`, `{:,}` active cells)".format(
            "x".join(str(x) for x in manifest["sector_dimens"]), manifest["coarsen_ijk"], manifest["n_active"]
        ),
        "- **Eval Window**: `{}` -> `{}` (`{}` steps)".format(
            result["eval_window"][0], result["eval_window"][1], result["n_eval_steps"]
        ),
        "",
        "## 1. Sector Totals (Core 16 Producers & Core 10 Injectors)",
        "",
        "| Metric | INTERSECT Truth | OPM Flow 3D Sector | Error / Correlation |",
        "| :--- | ---: | ---: | :--- |",
        "| Oil Rate Mean (STB/D) | {:,.2f} | {:,.2f} | MAE={:,.2f} (`{:.2f}%`), R2={}, r={} |".format(
            st["obs_oil_mean_stbd"], st["sim_oil_mean_stbd"], st["oil_mae_stbd"], st["oil_rel_mae_pct"],
            "{:.4f}".format(st["oil_r2"]) if st["oil_r2"] is not None else "N/A",
            "{:.4f}".format(st["oil_pearson_r"]) if st["oil_pearson_r"] is not None else "N/A",
        ),
        "| Water Rate Mean (BWPD) | {:,.2f} | {:,.2f} | MAE={:,.2f} (`{:.2f}%`), r={} |".format(
            st["obs_water_mean_stbd"], st["sim_water_mean_stbd"], st["water_mae_stbd"], st["water_rel_mae_pct"],
            "{:.4f}".format(st["water_pearson_r"]) if st["water_pearson_r"] is not None else "N/A",
        ),
        "| Water Cut Start -> End (%) | {:.2f}% -> {:.2f}% | {:.2f}% -> {:.2f}% | MAE=`{:.2f} pp` |".format(
            st["obs_wct_start_pct"], st["obs_wct_end_pct"], st["sim_wct_start_pct"], st["sim_wct_end_pct"], st["wct_mae_pp"]
        ),
    ]
    if injector_totals:
        md_lines.append(
            "| Core 10 Injectors Mean (BWPD) | {:,.2f} | {:,.2f} | MAE={:,.2f} (`{:.2f}%`) |".format(
                injector_totals["obs_inj_mean_bwpd"], injector_totals["sim_inj_mean_bwpd"],
                injector_totals["inj_mae_bwpd"], injector_totals["inj_rel_mae_pct"],
            )
        )

    md_lines.extend([
        "",
        "## 2. Outlier Producers Flagged (`Oil RelMAE > 20%` or `WCT MAE > 10 pp`)",
        "",
    ])
    if outlier_wells:
        for ow in outlier_wells:
            md_lines.append("- **{}**: Oil RelMAE `{:.2f}%`, WCT MAE `{:.2f} pp`".format(ow["well"], ow["oil_rel_mae_pct"], ow["wct_mae_pp"]))
    else:
        md_lines.append("- None (all core producers within 20% oil / 10 pp WCT).")

    md_lines.extend([
        "",
        "## 3. Per-Well Core Producers",
        "",
        "| Well | Obs Oil | Sim Oil | Oil RelMAE | Obs Water | Sim Water | WCT MAE (pp) | BHP MAE (psi) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in per_well:
        md_lines.append(
            "| {} | {:.1f} | {:.1f} | {:.2f}% | {:.1f} | {:.1f} | {:.2f} | {} |".format(
                r["well"], r["obs_oil_mean_stbd"], r["sim_oil_mean_stbd"], r["oil_rel_mae_pct"],
                r["obs_water_mean_stbd"], r["sim_water_mean_stbd"], r["wct_mae_pp"],
                "{:.1f}".format(r["bhp_mae_psi"]) if r["bhp_mae_psi"] is not None else "N/A",
            )
        )

    if per_well_injectors:
        md_lines.extend([
            "",
            "## 4. Per-Well Core Injectors",
            "",
            "| Well | Obs Inj (BWPD) | Sim Inj (BWPD) | Inj RelMAE | BHP MAE (psi) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ])
        for r in per_well_injectors:
            md_lines.append(
                "| {} | {:.1f} | {:.1f} | {:.2f}% | {} |".format(
                    r["well"], r["obs_inj_mean_bwpd"], r["sim_inj_mean_bwpd"], r["inj_rel_mae_pct"],
                    "{:.1f}".format(r["bhp_mae_psi"]) if r["bhp_mae_psi"] is not None else "N/A",
                )
            )

    rep_md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    rep_json_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def compare_cross_scenario(
    opt1_report: Dict[str, Any],
    base_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare BASE - OPT1 net oil/water/WCT delta between INTERSECT truth and OPM Flow 3D sector."""
    o1 = opt1_report["sector_totals"]
    bs = base_report["sector_totals"]
    obs_doil = round(bs["obs_oil_mean_stbd"] - o1["obs_oil_mean_stbd"], 2)
    sim_doil = round(bs["sim_oil_mean_stbd"] - o1["sim_oil_mean_stbd"], 2)
    obs_dwat = round(bs["obs_water_mean_stbd"] - o1["obs_water_mean_stbd"], 2)
    sim_dwat = round(bs["sim_water_mean_stbd"] - o1["sim_water_mean_stbd"], 2)
    obs_dwct = round(bs["obs_wct_end_pct"] - o1["obs_wct_end_pct"], 2)
    sim_dwct = round(bs["sim_wct_end_pct"] - o1["sim_wct_end_pct"], 2)

    return {
        "obs_delta_oil_stbd": obs_doil,
        "sim_delta_oil_stbd": sim_doil,
        "oil_direction_match": bool((obs_doil >= 0) == (sim_doil >= 0)),
        "obs_delta_water_stbd": obs_dwat,
        "sim_delta_water_stbd": sim_dwat,
        "water_direction_match": bool((obs_dwat >= 0) == (sim_dwat >= 0)),
        "obs_delta_end_wct_pp": obs_dwct,
        "sim_delta_end_wct_pp": sim_dwct,
    }


def calibrate_bhp_pi_multipliers(
    sector_dir: Union[str, Path],
    reconcile_report: Optional[Dict[str, Any]] = None,
    min_mult: float = 0.10,
    max_mult: float = 3.00,
    damping: float = 0.85,
) -> Dict[str, Any]:
    """Compute per-producer WPIMULT calibration factors from BHP reconciliation and write WELL_PI_CALIBRATION.INC.

    Uses liquid rate ratio `obs_liq / sim_liq` with gentle damping to compensate for coarse-grid
    Peaceman radius (ro) inflation and missing historical IXF PIMULT multipliers.
    """
    sdir = Path(sector_dir).resolve()
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    rep = reconcile_report
    if rep is None:
        rep = json.loads((sdir / "reconciliation_report.json").read_text(encoding="utf-8"))

    cal_p = Path(manifest.get("well_pi_calibration_inc") or (sdir / "include" / "WELL_PI_CALIBRATION.INC"))
    # Read any existing multipliers to compose multiplicatively on iterative calibration
    prev_mults: Dict[str, float] = {}
    cal_json_p = sdir / "include" / "well_pi_calibration.json"
    if cal_json_p.is_file():
        try:
            prev_mults = json.loads(cal_json_p.read_text(encoding="utf-8")).get("multipliers") or {}
        except Exception:
            prev_mults = {}

    new_mults: Dict[str, float] = dict(prev_mults)
    for row in rep.get("per_well") or []:
        w = row["well"]
        obs_l = float(row["obs_oil_mean_stbd"]) + float(row["obs_water_mean_stbd"])
        sim_l = float(row["sim_oil_mean_stbd"]) + float(row["sim_water_mean_stbd"])
        if obs_l > 5.0 and sim_l > 5.0:
            raw_ratio = obs_l / sim_l
            # Damped multiplicative update: m_new = m_prev * (ratio ** damping)
            step_fac = raw_ratio ** float(damping)
            m_prev = float(prev_mults.get(w, 1.0))
            m_val = max(float(min_mult), min(float(max_mult), m_prev * step_fac))
            new_mults[w] = round(m_val, 4)

    lines = [
        "-- Auto-calibrated Per-Well WPIMULT for Coarse-Grid BHP Reconciliation",
        "-- Generated: {} | damping={} | bounds=[{}, {}]".format(
            dt.datetime.now().isoformat(timespec="seconds"), damping, min_mult, max_mult
        ),
        "WPIMULT",
    ]
    for w, mv in sorted(new_mults.items()):
        lines.append("  '{}' {:.4f} /".format(w, mv))
    lines.append("/\n")
    cal_p.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "calibration_inc": str(cal_p),
        "prev_multipliers": prev_mults,
        "multipliers": new_mults,
    }
    cal_json_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconcile OPM Flow 3D sector outputs against INTERSECT truth")
    parser.add_argument("--sector-dir", required=True, help="Sector directory containing manifest.json")
    parser.add_argument("--opm-out", default=None, help="OPM Flow output dir")
    parser.add_argument("--plot", default=None, help="Optional PNG output path")
    args = parser.parse_args()

    res = reconcile_single_scenario(
        sector_dir=args.sector_dir,
        opm_out_dir=args.opm_out,
        plot_path=args.plot,
    )
    print(json.dumps(res["sector_totals"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
