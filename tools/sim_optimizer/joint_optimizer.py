#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dual-Loop Multi-Objective Joint Optimizer (Injection + Reperf + Water Shutoff) on 3D OPM Flow Sector.

Architecture (Makker Phase 3):
- Stage 0: Evaluates clean baseline (eval_000) on the 3D sector deck (or reuses cached opm_baseline).
- Stage 1 (Exploration): Stratified Latin Hypercube + discrete-measure screening on real OPM Flow.
- Stage 2 (Surrogate-Assisted Local Refinement): Fits a pure-NumPy Ridge/RBF surrogate on
  (continuous injection multipliers + binary discrete measures) -> (delta_oil, delta_water, wct),
  screens 1,500 feasible candidates under hard budget & slot constraints, and validates top diverse
  Pareto candidates (max-oil, knee/balanced, min-water) with real OPM Flow 3D runs.
- Outputs:
  - optimization_results.json (full evaluation table + Pareto front + Top-3 finalists)
  - top_candidates/ (ready-to-review MEASURE_PATCH.INC + injection_multipliers.json, pending Human Gate 2)
  - pareto_and_top3.png (Apple-minimalist warm-white + steel blue + amber chart, NO AI-green)
  - optimization_decision_report.html (3-step horizontal workflow decision dashboard)
"""

import argparse
import datetime as dt
import html as html_lib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

OPT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = OPT_DIR.parent
SECTOR_DIR = TOOLS_DIR / "sector_builder"
PARSER_DIR = TOOLS_DIR / "intersect_parser"

for _p in (str(PARSER_DIR), str(SECTOR_DIR), str(OPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ecl_common  # noqa: E402  (bootstraps Conda DLLs on Py3.7)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import measure_templates as mt  # noqa: E402
import opm_adapter as oa  # noqa: E402
from auto_heal import auto_heal_sector_run  # noqa: E402
from spec_and_solver import (  # noqa: E402
    OpmFlowAdapter,
    default_sector_demo_joint_spec,
    validate_optimization_spec,
)


# ---------------------------------------------------------------------------
# Lightweight Per-Evaluation Deck Materializer (Zero heavy file duplication!)
# ---------------------------------------------------------------------------

def _scale_wells_base_wconinje(
    wells_base_text: str,
    well_mult_map: Dict[str, float],
    eval_measure_patch_rel: str,
    base_bnd_inc_rel: str,
) -> str:
    """Rewrite WELLS_BASE.INC into a per-eval WELLS_EVAL.INC with scaled WCONINJE rates."""
    out_lines: List[str] = []
    in_wconinje = False
    for ln in wells_base_text.splitlines():
        s = ln.strip()
        # Re-point relative include paths from eval_XXX/ back to ../include/
        if "'include/BOUNDARY_PSEUDO_WELLS.INC'" in ln:
            out_lines.append("  '{}' /".format(base_bnd_inc_rel))
            continue
        if "'include/WELL_PI_CALIBRATION.INC'" in ln:
            out_lines.append("  '{}/WELL_PI_CALIBRATION.INC' /".format(base_bnd_inc_rel.rsplit("/", 1)[0]))
            continue
        if "'include/MEASURE_PATCH.INC'" in ln:
            out_lines.append("  '{}' /".format(eval_measure_patch_rel))
            continue
        if "'include/MEASURE_STEP_OVERRIDES.INC'" in ln:
            # Skip base step overrides in eval runs because WELLS_EVAL.INC directly scales WCONINJE
            out_lines.append("-- [eval_skip] " + ln.strip())
            continue

        if s == "WCONINJE":
            in_wconinje = True
            out_lines.append(ln)
            continue
        if in_wconinje:
            if s == "/":
                in_wconinje = False
                out_lines.append(ln)
                continue
            # Match: 'WELL' 'WATER' 'OPEN' 'RATE' 3456.789 1* 7200.00 /
            m = re.match(
                r"^(\s*'([^']+)'\s+'WATER'\s+'OPEN'\s+'RATE'\s+)([0-9.eE+-]+)(\s+.*)$",
                ln,
            )
            if m:
                wname = m.group(2)
                mult = well_mult_map.get(wname)
                if mult is not None and abs(mult - 1.0) > 1e-6:
                    old_rate = float(m.group(3))
                    new_rate = max(0.0, min(50000.0, old_rate * float(mult)))
                    out_lines.append("{}{:.3f}{}".format(m.group(1), new_rate, m.group(4)))
                    continue
        out_lines.append(ln)
    return "\n".join(out_lines) + "\n"


def _render_combined_measure_patch(
    manifest: Dict[str, Any],
    selected_measures: Sequence[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    """Combine 0..K discrete whitelist measures into one clean MEASURE_PATCH.INC."""
    blocks: List[str] = [
        "-- Whitelist 3D Measure Patch Slot (Phase 3 Joint Optimizer)",
        "-- BEGIN_SIM_MCP_PATCH:measure_ops",
    ]
    all_errors: List[str] = []
    if not selected_measures:
        blocks.append("-- (No discrete measure applied)")
    else:
        for m in selected_measures:
            body, errs, _warns = mt.render_measure_patch_block(manifest, m["type"], m["params"])
            if errs:
                all_errors.extend(["{}: {}".format(m["id"], e) for e in errs])
            else:
                blocks.append(body)
    blocks.append("-- END_SIM_MCP_PATCH:measure_ops")
    return "\n".join(blocks) + "\n", all_errors


def _prepare_eval_case(
    sector_dir: Path,
    manifest: Dict[str, Any],
    eval_dir: Path,
    well_mult_map: Dict[str, float],
    selected_measures: Sequence[Dict[str, Any]],
) -> Tuple[Path, Path, List[str]]:
    """Create lightweight isolated eval_XXX/ deck referencing parent ../include/* heavy files."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    base_data_p = Path(manifest["data_path"]).resolve()
    base_inc_dir = sector_dir / "include"

    # Relative path from eval_dir back to sector_dir/include (portable for WSL2!)
    # eval_dir is typically sector_dir / opt_runs / <run_id> / eval_XXX -> ../../../include
    rel_to_sector = Path("..")
    try:
        rel_parts = eval_dir.resolve().relative_to(sector_dir.resolve()).parts
        rel_prefix = "/".join([".."] * len(rel_parts))
    except Exception:
        rel_prefix = oa.win_to_wsl_path(sector_dir)
    parent_inc_rel = "{}/include".format(rel_prefix)

    # 1. Write MEASURE_PATCH.INC inside eval_dir
    patch_txt, errs = _render_combined_measure_patch(manifest, selected_measures)
    eval_patch_p = eval_dir / "MEASURE_PATCH.INC"
    eval_patch_p.write_text(patch_txt, encoding="utf-8")

    # 2. Write WELLS_EVAL.INC inside eval_dir
    wells_base_txt = (base_inc_dir / "WELLS_BASE.INC").read_text(encoding="utf-8")
    wells_eval_txt = _scale_wells_base_wconinje(
        wells_base_txt,
        well_mult_map=well_mult_map,
        eval_measure_patch_rel="MEASURE_PATCH.INC",
        base_bnd_inc_rel="{}/BOUNDARY_PSEUDO_WELLS.INC".format(parent_inc_rel),
    )
    (eval_dir / "WELLS_EVAL.INC").write_text(wells_eval_txt, encoding="utf-8")

    # 3. Write master EVAL.DATA inside eval_dir pointing static includes to parent_inc_rel
    base_data_txt = base_data_p.read_text(encoding="utf-8")
    eval_data_lines: List[str] = []
    for ln in base_data_txt.splitlines():
        if "'include/WELLS_BASE.INC'" in ln:
            eval_data_lines.append("  'WELLS_EVAL.INC' /")
        elif "'include/" in ln:
            eval_data_lines.append(ln.replace("'include/", "'{}/".format(parent_inc_rel)))
        else:
            eval_data_lines.append(ln)
    eval_data_p = eval_dir / "DEMO_EVAL.DATA"
    eval_data_p.write_text("\n".join(eval_data_lines) + "\n", encoding="utf-8")
    return eval_data_p, eval_patch_p, errs


# ---------------------------------------------------------------------------
# Summary KPI Extraction (30d / 90d / 365d Core 16 Producers + 10 Injectors)
# ---------------------------------------------------------------------------

def _extract_core_kpis(
    opm_out_dir: Path,
    case_stem: str,
    core_producers: Sequence[str],
    core_injectors: Sequence[str],
    windows_days: Sequence[int] = (30, 90, 365),
) -> Dict[str, Any]:
    """Compute trapezoidal-integrated mean oil/water/injection rates & WCT over 30/90/365d."""
    wanted_wells = list(core_producers) + list(core_injectors)
    df = oa.read_opm_summary_to_df(
        opm_out_dir,
        case_stem,
        wanted_keywords=["WOPR", "WWPR", "WWIR"],
        wanted_wells=wanted_wells,
    )
    if df.empty:
        raise ValueError("Empty OPM summary in {}".format(opm_out_dir))

    prd_set = set(core_producers)
    inj_set = set(core_injectors)

    df_prd = df[df["entity"].isin(prd_set)]
    df_inj = df[df["entity"].isin(inj_set)]

    oil_t = df_prd[df_prd["keyword"] == "WOPR"].groupby("time_days")["value"].sum().sort_index()
    wat_t = df_prd[df_prd["keyword"] == "WWPR"].groupby("time_days")["value"].sum().sort_index()
    inj_t = df_inj[df_inj["keyword"] == "WWIR"].groupby("time_days")["value"].sum().sort_index()

    t_max_avail = float(oil_t.index.max()) if len(oil_t) else 0.0
    kpis: Dict[str, Any] = {"max_time_days": round(t_max_avail, 1), "windows": {}}
    for wday in windows_days:
        w_eff = min(float(wday), t_max_avail) if t_max_avail > 0 else float(wday)
        ts = np.linspace(0.0, w_eff, max(2, int(round(w_eff)) + 1))
        o_mean = float(np.mean(np.interp(ts, oil_t.index.values, oil_t.values))) if len(oil_t) else 0.0
        w_mean = float(np.mean(np.interp(ts, wat_t.index.values, wat_t.values))) if len(wat_t) else 0.0
        i_mean = float(np.mean(np.interp(ts, inj_t.index.values, inj_t.values))) if len(inj_t) else 0.0
        wct_pct = 100.0 * w_mean / max(o_mean + w_mean, 1e-6)
        kpis["windows"]["d{}".format(int(wday))] = {
            "oil_bopd": round(o_mean, 2),
            "oil_cum_bbl": round(o_mean * w_eff, 1),
            "water_bwpd": round(w_mean, 2),
            "water_cum_bbl": round(w_mean * w_eff, 1),
            "inj_bwpd": round(i_mean, 2),
            "wct_pct": round(wct_pct, 3),
        }
    return kpis


# ---------------------------------------------------------------------------
# Pure-NumPy Surrogate Model (Ridge + Quadratic/Interaction Features)
# ---------------------------------------------------------------------------

def _encode_candidate(
    cand: Dict[str, Any],
    group_names: Sequence[str],
    measure_ids: Sequence[str],
) -> np.ndarray:
    x_cont = [float(cand["group_mults"][g]) for g in group_names]
    sel_set = set(cand["selected_measures"])
    x_bin = [1.0 if mid in sel_set else 0.0 for mid in measure_ids]
    return np.array(x_cont + x_bin, dtype=np.float64)


def _fit_ridge_surrogate(X: np.ndarray, y: np.ndarray, alpha: float = 0.25) -> Dict[str, Any]:
    """Fit Hybrid Gaussian-RBF + Linear Ridge surrogate (captures nonlinear interactions in pure NumPy)."""
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X - mu) / sd
    n, d = Xs.shape

    # Compute pairwise squared distances for Gaussian RBF centers at training points
    sq_dists = np.sum((Xs[:, None, :] - Xs[None, :, :]) ** 2, axis=2)
    pos_d = sq_dists[sq_dists > 1e-12]
    med_d2 = float(np.median(pos_d)) if pos_d.size else float(max(1, d))
    gamma = 1.0 / max(2.0 * med_d2, 1e-4)
    K = np.exp(-gamma * sq_dists)

    # Feature matrix Phi = [1, Xs (linear main effects), K (nonlinear RBF interactions)]
    Phi = np.hstack([np.ones((n, 1), dtype=np.float64), Xs, K])
    reg = np.eye(1 + d + n, dtype=np.float64) * float(alpha)
    reg[0, 0] = 1e-8
    # Stronger damping on RBF block to avoid overfitting tiny sample counts
    reg[1 + d :, 1 + d :] *= 2.5
    w = np.linalg.solve(Phi.T.dot(Phi) + reg, Phi.T.dot(y))
    pred = Phi.dot(w)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {
        "kind": "hybrid_linear_rbf",
        "mu": mu,
        "sd": sd,
        "centers": Xs,
        "gamma": gamma,
        "w": w,
        "train_r2": round(r2, 4),
    }


def _predict_ridge(model: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    Xs = (X - model["mu"]) / model["sd"]
    centers = model["centers"]
    sq_dists = np.sum((Xs[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    K = np.exp(-float(model["gamma"]) * sq_dists)
    Phi = np.hstack([np.ones((Xs.shape[0], 1), dtype=np.float64), Xs, K])
    return Phi.dot(model["w"])


# ---------------------------------------------------------------------------
# Pareto Front & Feasibility Utilities
# ---------------------------------------------------------------------------

def _is_pareto_nondominated(points: Sequence[Tuple[float, float]]) -> List[bool]:
    """Return True for non-dominated points under (maximize obj1=delta_oil, minimize obj2=delta_water)."""
    n = len(points)
    nd = [True] * n
    for i in range(n):
        oi, wi = points[i]
        for j in range(n):
            if i == j:
                continue
            oj, wj = points[j]
            if (oj >= oi - 1e-6) and (wj <= wi + 1e-6) and ((oj > oi + 1e-6) or (wj < wi - 1e-6)):
                nd[i] = False
                break
    return nd


def _normalize_group_mults_to_budget(
    mults: Dict[str, float],
    groups_cfg: Dict[str, Dict[str, Any]],
    min_total: float,
    max_total: float,
) -> Dict[str, float]:
    """Project continuous group multipliers onto per-group box + total well-weighted budget."""
    out = {g: max(float(groups_cfg[g]["min"]), min(float(groups_cfg[g]["max"]), float(v))) for g, v in mults.items()}
    weights = {g: float(max(1, len(groups_cfg[g]["wells"]))) for g in groups_cfg}
    wsum = sum(weights.values())
    avg_m = sum(out[g] * weights[g] for g in groups_cfg) / max(wsum, 1.0)
    if avg_m > max_total and avg_m > 1e-6:
        scale = max_total / avg_m
        out = {g: max(float(groups_cfg[g]["min"]), out[g] * scale) for g in groups_cfg}
    elif avg_m < min_total and avg_m > 1e-6:
        scale = min_total / avg_m
        out = {g: min(float(groups_cfg[g]["max"]), out[g] * scale) for g in groups_cfg}
    return {g: round(v, 4) for g, v in out.items()}


def _generate_initial_candidates(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate stratified LHS + physical corner candidates for Stage 1 exploration."""
    rng = np.random.RandomState(int((spec.get("budget") or {}).get("seed", 42)))
    n_init = int((spec.get("budget") or {}).get("n_init_samples", 8))
    groups_cfg = spec["continuous_injection_groups"]
    group_names = list(groups_cfg.keys())
    measures = spec["discrete_measures"]
    m_ids = [m["id"] for m in measures]
    cstr = spec["constraints"]
    max_slots = int(cstr.get("max_discrete_measures", 3))
    min_tot = float(cstr.get("min_total_inj_mult", 0.80))
    max_tot = float(cstr.get("max_total_inj_mult", 1.10))

    # Curated physical anchors first (guarantees strong coverage of pure-reperf, pure-shutoff, and combos)
    anchors: List[Tuple[Dict[str, float], List[str], str]] = [
        # 1. Pure dry-oil reperf bundle + balanced baseline injection
        ({g: 1.0 for g in group_names}, [m_ids[0], m_ids[1]] if len(m_ids) >= 2 else m_ids[:1], "anchor_reperf_bundle"),
        # 2. High-WCT PRD_06 toe shutoff + baseline injection
        ({g: 1.0 for g in group_names}, ["shutoff_PRD_06_wet"] if "shutoff_PRD_06_wet" in m_ids else m_ids[-1:], "anchor_shutoff_PRD_06"),
        # 3. Combined reperf + PRD_06 shutoff + mild north-boost/south-trim injection reallocation
        (
            {group_names[i]: [1.18, 1.05, 0.80][i % 3] for i in range(len(group_names))},
            ([m_ids[0], m_ids[1], "shutoff_PRD_06_wet"] if ("shutoff_PRD_06_wet" in m_ids and len(m_ids) >= 2) else m_ids[:max_slots]),
            "anchor_joint_reperf_shutoff_inj",
        ),
        # 4. Injection reallocation only (boost oil-rich zones, trim wet zone, zero workovers)
        (
            {group_names[i]: [1.22, 1.08, 0.72][i % 3] for i in range(len(group_names))},
            [],
            "anchor_inj_realloc_only",
        ),
    ]

    cands: List[Dict[str, Any]] = []
    for mults, sel, tag in anchors[:n_init]:
        norm_m = _normalize_group_mults_to_budget(mults, groups_cfg, min_tot, max_tot)
        cands.append({"stage": "stage1_explore", "tag": tag, "group_mults": norm_m, "selected_measures": sel[:max_slots]})

    # Fill remaining Stage 1 slots with Latin Hypercube continuous + diverse discrete combinations
    rem = max(0, n_init - len(cands))
    if rem > 0:
        lhs = np.zeros((rem, len(group_names)), dtype=np.float64)
        for j, g in enumerate(group_names):
            perm = rng.permutation(rem)
            u = (perm + rng.rand(rem)) / float(rem)
            lo, hi = float(groups_cfg[g]["min"]), float(groups_cfg[g]["max"])
            lhs[:, j] = lo + u * (hi - lo)
        for i in range(rem):
            raw_m = {group_names[j]: float(lhs[i, j]) for j in range(len(group_names))}
            norm_m = _normalize_group_mults_to_budget(raw_m, groups_cfg, min_tot, max_tot)
            k_sel = int(rng.randint(1, min(max_slots, len(m_ids)) + 1)) if m_ids else 0
            sel = sorted(list(rng.choice(m_ids, size=k_sel, replace=False))) if k_sel > 0 else []
            cands.append(
                {
                    "stage": "stage1_explore",
                    "tag": "lhs_{:02d}".format(i + 1),
                    "group_mults": norm_m,
                    "selected_measures": sel,
                }
            )
    return cands


# ---------------------------------------------------------------------------
# Plotting & Apple-Minimalist HTML Decision Report
# ---------------------------------------------------------------------------

def render_pareto_plot(
    eval_records: Sequence[Dict[str, Any]],
    pareto_ids: Sequence[str],
    out_png: Path,
    primary_win: str = "d365",
) -> str:
    """Render Apple-minimalist (warm-white + steel blue + amber, NO AI-green) Pareto & Top-3 chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    BG = "#FAF8F5"
    CARD = "#FFFFFF"
    TEXT = "#2C3038"
    MUTED = "#6E7480"
    BLUE = "#1F4E79"
    BLUE_LT = "#6D9BC3"
    AMBER = "#C97A2B"
    GRID = "#E6E2DA"

    ok_recs = [r for r in eval_records if r.get("status") == "DONE"]
    p_set = set(pareto_ids)

    fig = plt.figure(figsize=(15.5, 5.8), dpi=220, facecolor=BG)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.25, left=0.07, right=0.96, top=0.81, bottom=0.14)

    fig.suptitle(
        "Phase 3 双环联合优化实测结果: SECTOR_DEMO 配注 + 补孔 + 堵水多目标 Pareto 前沿",
        fontsize=13.5, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.text(
        0.5, 0.89,
        "真实 OPM Flow 三维扇区评估 (总计 {} 轮, 含 Stage 1 探索 + Stage 2 代理辅助精优) · 窗口 {}".format(
            len(ok_recs), primary_win
        ),
        ha="center", fontsize=9.8, color=MUTED,
    )

    # Panel 1: Pareto scatter (X = Delta Water BWPD [lower better], Y = Delta Oil BOPD [higher better])
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(CARD)

    non_p = [r for r in ok_recs if r["eval_id"] not in p_set and r["eval_id"] != "eval_000"]
    par = sorted(
        [r for r in ok_recs if r["eval_id"] in p_set],
        key=lambda x: x["delta_water_bwpd"],
    )
    base_r = next((r for r in ok_recs if r["eval_id"] == "eval_000"), None)

    if non_p:
        ax1.scatter(
            [r["delta_water_bwpd"] for r in non_p],
            [r["delta_oil_bopd"] for r in non_p],
            s=58, color=BLUE_LT, alpha=0.65, edgecolors=BLUE, linewidths=0.7,
            label="已评估可行方案 (非前沿)", zorder=3,
        )
    if base_r is not None:
        ax1.scatter([0.0], [0.0], s=85, marker="s", color=TEXT, label="原始基准 (eval_000)", zorder=4)
    if par:
        px = [r["delta_water_bwpd"] for r in par]
        py = [r["delta_oil_bopd"] for r in par]
        ax1.plot(px, py, linestyle="--", color=AMBER, linewidth=1.6, zorder=4)
        ax1.scatter(px, py, s=110, color=AMBER, edgecolors=TEXT, linewidths=1.0, label="Pareto 非支配前沿", zorder=5)
        offsets = [(6, 12), (8, -16), (-118, 12), (-118, 10)]
        for idx, r in enumerate(par):
            dx_o, dy_o = offsets[idx % len(offsets)]
            ax1.annotate(
                "{} ({:+.0f}油/{:+.0f}水)".format(r["eval_id"], r["delta_oil_bopd"], r["delta_water_bwpd"]),
                xy=(r["delta_water_bwpd"], r["delta_oil_bopd"]),
                xytext=(dx_o, dy_o),
                textcoords="offset points",
                fontsize=7.8, fontweight="bold", color=TEXT,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=CARD, edgecolor="none", alpha=0.82),
            )
    ax1.set_ylim(top=max([r["delta_oil_bopd"] for r in ok_recs] + [500.0]) * 1.15)

    ax1.axhline(0.0, color=MUTED, linewidth=0.9, linestyle=":", zorder=2)
    ax1.axvline(0.0, color=MUTED, linewidth=0.9, linestyle=":", zorder=2)
    ax1.set_xlabel("相对基准日产水变化 Delta Water (BWPD，越左越控水)", fontsize=9.5, color=TEXT)
    ax1.set_ylabel("相对基准日产油变化 Delta Oil (BOPD，越上越增油)", fontsize=9.5, color=TEXT)
    ax1.set_title("1. 多目标 Pareto 前沿 (增油 vs 控水)", fontsize=11, fontweight="bold", color=TEXT, pad=10)
    ax1.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax1.legend(frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.3, loc="lower right")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Panel 2: Optimization trajectory & Top-3 comparison
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(CARD)

    scored = [r for r in ok_recs if r["eval_id"] != "eval_000"]
    xs = np.arange(1, len(scored) + 1)
    ys_oil = [r["delta_oil_bopd"] for r in scored]
    ys_wat = [r["delta_water_bwpd"] for r in scored]
    stages = [r.get("stage", "") for r in scored]

    bar_cols = [AMBER if s == "stage2_refine" else BLUE for s in stages]
    ax2.bar(xs - 0.18, ys_oil, width=0.35, color=bar_cols, label="Delta Oil (深蓝=探索 / 琥珀=代理精优)", zorder=3)
    ax2.bar(xs + 0.18, ys_wat, width=0.35, color="#C5D5E4", edgecolor=BLUE_LT, linewidth=0.6, label="Delta Water (BWPD)", zorder=3)
    ax2.axhline(0.0, color=TEXT, linewidth=0.9, zorder=4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([r["eval_id"].replace("eval_", "E") for r in scored], fontsize=8.0, color=TEXT)
    ax2.set_xlabel("迭代评估序号 (Stage 1 探索 -> Stage 2 代理辅助精优)", fontsize=9.5, color=TEXT)
    ax2.set_ylabel("相对基准日产变化量 (STB/D 或 BWPD)", fontsize=9.5, color=TEXT)
    ax2.set_title("2. 双环迭代收敛轨迹 (每轮实跑 3D OPM Flow)", fontsize=11, fontweight="bold", color=TEXT, pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax2.legend(frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.0, loc="best")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=220, facecolor=BG)
    plt.close(fig)
    return str(out_png)


def render_decision_html_report(result: Dict[str, Any], out_html: Path) -> str:
    """Export Apple-minimalist 3-step horizontal workflow HTML decision report (Human Gate 2)."""
    top3 = result.get("top3_finalists") or []
    spec = result.get("spec") or {}
    base_k = (result.get("baseline_kpis") or {}).get("windows", {}).get("d365", {})
    png_name = Path(result["pareto_png"]).name if result.get("pareto_png") else ""

    rows_html: List[str] = []
    for idx, r in enumerate(top3, 1):
        mult_str = ", ".join("{}={:.2f}".format(k.replace("_mult", ""), v) for k, v in (r.get("group_mults") or {}).items())
        meas_str = ", ".join(r.get("selected_measures") or ["无（纯配注）"])
        rows_html.append(
            "<tr>"
            "<td><strong>#{} ({})</strong><br><span class='muted'>{}</span></td>"
            "<td><strong>{:+.1f} bopd</strong><br><span class='muted'>365d 累增 {:+,.0f} bbl</span></td>"
            "<td>{:+.1f} bwpd</td>"
            "<td>{:.2f}%</td>"
            "<td><code>{}</code></td>"
            "<td>{}</td>"
            "</tr>".format(
                idx,
                html_lib.escape(r["eval_id"]),
                html_lib.escape(r.get("role_tag", r.get("stage", ""))),
                r["delta_oil_bopd"],
                r["delta_oil_cum_bbl"],
                r["delta_water_bwpd"],
                r["sector_wct_pct"],
                html_lib.escape(mult_str),
                html_lib.escape(meas_str),
            )
        )

    doc = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>Phase 3 SECTOR_DEMO 三维双环优化决策报告</title>
<style>
  body {{ margin:0; padding:28px; background:#FAF8F5; color:#2C3038; font-family:-apple-system,BlinkMacSystemFont,"Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width:1280px; margin:0 auto; }}
  .stepper {{ display:flex; gap:12px; margin-bottom:22px; }}
  .step {{ flex:1; background:#FFFFFF; border:1px solid #E6E2DA; border-radius:10px; padding:12px 16px; }}
  .step.active {{ border-color:#1F4E79; background:#EEF4FA; }}
  .step-num {{ font-size:12px; color:#6E7480; font-weight:600; }}
  .step-title {{ font-size:15px; font-weight:700; margin-top:2px; color:#1F4E79; }}
  .card {{ background:#FFFFFF; border:1px solid #E6E2DA; border-radius:12px; padding:20px 24px; margin-bottom:18px; }}
  h1 {{ margin:0 0 6px 0; font-size:22px; }}
  h2 {{ margin:0 0 12px 0; font-size:16px; color:#1F4E79; }}
  .muted {{ color:#6E7480; font-size:12.5px; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-top:12px; }}
  .kpi {{ background:#FAF8F5; border:1px solid #E6E2DA; border-radius:8px; padding:12px 14px; }}
  .kpi .val {{ font-size:20px; font-weight:700; color:#1F4E79; margin-top:4px; }}
  .gate {{ background:#FDF6EC; border:1px solid #E8C99B; border-radius:10px; padding:14px 18px; color:#7A4B14; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:10px 12px; border-bottom:1px solid #EAE6DF; vertical-align:top; }}
  th {{ background:#FAF8F5; color:#4A5568; font-weight:600; }}
  img {{ width:100%; border-radius:8px; border:1px solid #E6E2DA; }}
  code {{ background:#F3F1EC; padding:2px 6px; border-radius:4px; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>SECTOR_DEMO 三维扇区双环联合优化决策报告（Phase 3）</h1>
    <div class="muted">作业编号：{run_id} · 生成时间：{created_at} · 求解器：OPM Flow WSL2 三维黑油扇区</div>
    <div class="kpi-row">
      <div class="kpi"><div class="muted">基准 365 天核心 16 井产油</div><div class="val">{base_oil:,.1f} bopd</div></div>
      <div class="kpi"><div class="muted">基准 365 天核心 16 井产水</div><div class="val">{base_wat:,.1f} bwpd</div></div>
      <div class="kpi"><div class="muted">实跑三维评估轮次</div><div class="val">{n_evals} 轮</div></div>
      <div class="kpi"><div class="muted">最优方案 365 天增油</div><div class="val">{best_doil:+.1f} bopd</div></div>
    </div>
  </div>

  <div class="stepper">
    <div class="step"><div class="step-num">STEP 1 · 已锁定</div><div class="step-title">目标与硬约束核对</div><div class="muted">总注水 80%-110% · 含水上限 {wct_cap}% · 最多 {max_m} 项措施</div></div>
    <div class="step active"><div class="step-num">STEP 2 · 当前视图</div><div class="step-title">Pareto 前沿与 Top 3 比选</div><div class="muted">Stage 1 探索 + Stage 2 代理辅助精优</div></div>
    <div class="step"><div class="step-num">STEP 3 · 人工闸门</div><div class="step-title">工程师终审导出 INTERSECT 补丁</div><div class="muted">确认前绝不自动修改生产主算例</div></div>
  </div>

  <div class="card">
    <h2>1. 多目标 Pareto 前沿与迭代轨迹</h2>
    <img src="{png_name}" alt="Pareto Front" />
  </div>

  <div class="card">
    <h2>2. Top 3 终审候选方案对比（365 天主窗口）</h2>
    <table>
      <thead><tr><th>排名 / 编号</th><th>日增油 / 年累增油</th><th>日产水变化</th><th>核心 16 井含水</th><th>三区配注乘数</th><th>离散三维措施组合</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>

  <div class="gate">
    <strong>【人工闸门 2 · 待工程师确认】</strong>：Top 3 候选方案的白名单补丁文件已导出至 <code>top_candidates/</code>（含 <code>MEASURE_PATCH.INC</code> 与 <code>injection_multipliers.json</code>）。请工程师核对单井增油持续性与配注能力后，再决定是否将终审方案转译至 INTERSECT 全油田模型复算。
  </div>
</div>
</body>
</html>
""".format(
        run_id=html_lib.escape(str(result.get("run_id", ""))),
        created_at=html_lib.escape(str(result.get("created_at", ""))),
        base_oil=float(base_k.get("oil_bopd", 0.0)),
        base_wat=float(base_k.get("water_bwpd", 0.0)),
        n_evals=len(result.get("evaluations") or []),
        best_doil=max([r.get("delta_oil_bopd", 0.0) for r in top3] or [0.0]),
        wct_cap=spec.get("constraints", {}).get("max_sector_wct_pct", 25.0),
        max_m=spec.get("constraints", {}).get("max_discrete_measures", 3),
        png_name=html_lib.escape(png_name),
        rows_html="\n".join(rows_html),
    )
    out_html.write_text(doc, encoding="utf-8")
    return str(out_html)


# ---------------------------------------------------------------------------
# Main Dual-Loop Optimizer Driver
# ---------------------------------------------------------------------------

def run_joint_optimization(
    spec: Dict[str, Any],
    out_dir: Optional[Union[str, Path]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Run complete dual-loop (Stage 1 exploration + Stage 2 surrogate refinement) 3D optimization."""
    ok_spec, spec_errs = validate_optimization_spec(spec)
    if not ok_spec:
        raise ValueError("Invalid OptimizationSpec: {}".format(spec_errs))

    t0 = time.time()
    sdir = Path(spec["sector_dir"]).resolve()
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    run_id = "opt_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir = Path(out_dir).resolve() if out_dir else (sdir / "opt_runs" / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    solver_cfg = spec.get("solver_config") or {}
    adapter = OpmFlowAdapter()
    core_prds = spec["core_producers"]
    core_injs = spec["core_injectors"]
    groups_cfg = spec["continuous_injection_groups"]
    group_names = list(groups_cfg.keys())
    measures_by_id = {m["id"]: m for m in spec["discrete_measures"]}
    measure_ids = [m["id"] for m in spec["discrete_measures"]]
    cstr = spec["constraints"]
    win_days = spec.get("eval_windows_days") or [30, 90, 365]
    p_win = "d{}".format(int(spec.get("primary_window_days", 365)))

    # Dynamic multi-objective weights from spec["objectives"]
    w_oil = 1.0
    w_wat = 0.35
    for obj in (spec.get("objectives") or []):
        oname = str(obj.get("name", "")).lower()
        if "oil" in oname:
            w_oil = float(obj.get("weight", 1.0))
        elif "water" in oname:
            w_wat = float(obj.get("weight", 0.35))

    n_init = int(spec["budget"]["n_init_samples"])
    n_ref = int(spec["budget"]["n_refine_samples"])
    total_planned = 1 + n_init + n_ref

    def _notify(done: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(done, total_planned, msg)

    # Stage 0: Baseline KPIs (reuse existing opm_baseline if present and valid!)
    _notify(0, "Evaluating or loading clean 3D baseline")
    base_out = sdir / "opm_baseline"
    base_stem = Path(manifest["data_path"]).stem
    if (base_out / "{}.UNSMRY".format(base_stem)).is_file() and (base_out / "{}.SMSPEC".format(base_stem)).is_file():
        base_kpis = _extract_core_kpis(base_out, base_stem, core_prds, core_injs, win_days)
        base_sim_sec = 0.0
    else:
        eval0_dir = run_dir / "eval_000"
        d0, _p0, _e0 = _prepare_eval_case(sdir, manifest, eval0_dir, {}, [])
        r0 = adapter.run_sync(d0, config={**solver_cfg, "output_dir": str(eval0_dir / "opm_out")})
        if r0["status"] != "DONE":
            raise RuntimeError("Baseline OPM Flow run failed: {}".format(r0))
        base_kpis = _extract_core_kpis(eval0_dir / "opm_out", d0.stem, core_prds, core_injs, win_days)
        base_sim_sec = float((r0.get("diagnostics") or {}).get("simulation_time_sec") or 0.0)

    b_win = base_kpis["windows"][p_win]
    eval_records: List[Dict[str, Any]] = [
        {
            "eval_id": "eval_000",
            "stage": "baseline",
            "tag": "baseline",
            "status": "DONE",
            "feasible": True,
            "sim_sec": base_sim_sec,
            "group_mults": {g: 1.0 for g in group_names},
            "selected_measures": [],
            "kpis": base_kpis,
            "delta_oil_bopd": 0.0,
            "delta_oil_cum_bbl": 0.0,
            "delta_water_bwpd": 0.0,
            "delta_inj_bwpd": 0.0,
            "sector_wct_pct": b_win["wct_pct"],
            "score": 0.0,
            "auto_healed": False,
        }
    ]
    _notify(1, "Baseline ready (oil={:.1f} bopd, water={:.1f} bwpd)".format(b_win["oil_bopd"], b_win["water_bwpd"]))

    def _eval_one(idx: int, cand: Dict[str, Any]) -> Dict[str, Any]:
        eid = "eval_{:03d}".format(idx)
        edir = run_dir / eid
        well_mult_map: Dict[str, float] = {}
        for gname, gcfg in groups_cfg.items():
            mv = float(cand["group_mults"][gname])
            for w in gcfg["wells"]:
                well_mult_map[w] = mv
        sel_objs = [measures_by_id[mid] for mid in cand["selected_measures"] if mid in measures_by_id]

        eval_data_p, eval_patch_p, prep_errs = _prepare_eval_case(sdir, manifest, edir, well_mult_map, sel_objs)
        if prep_errs:
            return {
                "eval_id": eid, "stage": cand["stage"], "tag": cand["tag"],
                "status": "FAILED", "feasible": False, "error": str(prep_errs),
                "group_mults": cand["group_mults"], "selected_measures": cand["selected_measures"],
            }

        opm_dir = edir / "opm_out"
        res = adapter.run_sync(eval_data_p, config={**solver_cfg, "output_dir": str(opm_dir)})
        auto_healed = False
        if res["status"] != "DONE":
            # Automatic self-healing attempt on failure!
            heal = auto_heal_sector_run(
                sector_dir=sdir,
                failed_run_result=res,
                patch_path=eval_patch_p,
                dry_run=False,
                rerun_after_heal=True,
                n_procs=int(solver_cfg.get("n_procs", 8)),
                threads_per_process=int(solver_cfg.get("threads_per_process", 2)),
            )
            if heal.get("healed") and heal.get("rerun_result"):
                res = heal["rerun_result"]
                opm_dir = Path(res["output_dir"])
                auto_healed = True

        if res["status"] != "DONE":
            return {
                "eval_id": eid, "stage": cand["stage"], "tag": cand["tag"],
                "status": "FAILED", "feasible": False,
                "error": str((res.get("diagnostics") or {}).get("errors_sample")),
                "group_mults": cand["group_mults"], "selected_measures": cand["selected_measures"],
                "auto_healed": False,
            }

        kpis = _extract_core_kpis(opm_dir, eval_data_p.stem, core_prds, core_injs, win_days)
        c_win = kpis["windows"][p_win]
        d_oil = round(c_win["oil_bopd"] - b_win["oil_bopd"], 2)
        d_oil_cum = round(c_win["oil_cum_bbl"] - b_win["oil_cum_bbl"], 1)
        d_wat = round(c_win["water_bwpd"] - b_win["water_bwpd"], 2)
        d_inj = round(c_win["inj_bwpd"] - b_win["inj_bwpd"], 2)
        wct = float(c_win["wct_pct"])
        feasible = (wct <= float(cstr.get("max_sector_wct_pct", 25.0)))
        # Multi-objective scalarized merit using spec["objectives"] weights
        score = round(w_oil * d_oil - w_wat * d_wat, 2)
        return {
            "eval_id": eid,
            "stage": cand["stage"],
            "tag": cand["tag"],
            "status": "DONE",
            "feasible": feasible,
            "sim_sec": float((res.get("diagnostics") or {}).get("simulation_time_sec") or 0.0),
            "group_mults": cand["group_mults"],
            "selected_measures": cand["selected_measures"],
            "kpis": kpis,
            "delta_oil_bopd": d_oil,
            "delta_oil_cum_bbl": d_oil_cum,
            "delta_water_bwpd": d_wat,
            "delta_inj_bwpd": d_inj,
            "sector_wct_pct": round(wct, 3),
            "score": score,
            "auto_healed": auto_healed,
            "patch_path": str(eval_patch_p),
        }

    # Stage 1: Space-filling exploration
    init_cands = _generate_initial_candidates(spec)
    eval_counter = 0
    for cand in init_cands:
        eval_counter += 1
        rec = _eval_one(eval_counter, cand)
        eval_records.append(rec)
        _notify(
            1 + eval_counter,
            "[Stage 1 {}/{}] {} -> dOil={:+.1f} bopd, dWat={:+.1f} bwpd ({:.1f}s)".format(
                eval_counter, n_init, rec["eval_id"],
                rec.get("delta_oil_bopd", 0.0), rec.get("delta_water_bwpd", 0.0), rec.get("sim_sec", 0.0),
            ),
        )

    # Stage 2: Surrogate-Assisted Multi-Objective Refinement
    surrogate_meta: Dict[str, Any] = {}
    ok_s1 = [r for r in eval_records if r.get("status") == "DONE"]
    if n_ref > 0 and len(ok_s1) >= 4:
        X_train = np.vstack([_encode_candidate(r, group_names, measure_ids) for r in ok_s1])
        y_oil = np.array([r["delta_oil_bopd"] for r in ok_s1], dtype=np.float64)
        y_wat = np.array([r["delta_water_bwpd"] for r in ok_s1], dtype=np.float64)
        m_oil = _fit_ridge_surrogate(X_train, y_oil, alpha=0.35)
        m_wat = _fit_ridge_surrogate(X_train, y_wat, alpha=0.35)
        surrogate_meta = {
            "n_train": len(ok_s1),
            "oil_train_r2": m_oil["train_r2"],
            "water_train_r2": m_wat["train_r2"],
        }

        rng2 = np.random.RandomState(int(spec["budget"].get("seed", 42)) + 1001)
        pool: List[Dict[str, Any]] = []
        max_slots = int(cstr.get("max_discrete_measures", 3))
        min_tot = float(cstr.get("min_total_inj_mult", 0.80))
        max_tot = float(cstr.get("max_total_inj_mult", 1.10))
        for _ in range(1500):
            rm = {g: float(rng2.uniform(groups_cfg[g]["min"], groups_cfg[g]["max"])) for g in group_names}
            nm = _normalize_group_mults_to_budget(rm, groups_cfg, min_tot, max_tot)
            k_sel = int(rng2.randint(0, min(max_slots, len(measure_ids)) + 1)) if measure_ids else 0
            sel = sorted(list(rng2.choice(measure_ids, size=k_sel, replace=False))) if k_sel > 0 else []
            pool.append({"group_mults": nm, "selected_measures": sel})

        X_pool = np.vstack([_encode_candidate(c, group_names, measure_ids) for c in pool])
        p_oil = _predict_ridge(m_oil, X_pool)
        p_wat = _predict_ridge(m_wat, X_pool)

        # Pick diverse Stage-2 targets: (1) max predicted oil, (2) best balanced score (oil - 0.35*water),
        # (3) best water-saving positive-oil candidate (oil - 1.0*water), (4) high-oil low-water variant
        strategies = [
            ("surr_max_oil", p_oil),
            ("surr_balanced_knee", w_oil * p_oil - w_wat * p_wat),
            ("surr_water_saver", w_oil * p_oil - max(1.0, w_wat * 2.8) * p_wat),
            ("surr_aggressive_oil_control", w_oil * p_oil - max(0.6, w_wat * 1.8) * p_wat),
        ]
        chosen_vecs: List[np.ndarray] = [x for x in X_train]
        refine_cands: List[Dict[str, Any]] = []
        for st_idx in range(n_ref):
            tag, scores = strategies[st_idx % len(strategies)]
            order = np.argsort(-scores)
            picked_i = None
            for idx_p in order:
                xv = X_pool[idx_p]
                # Enforce minimum diversity distance from previously evaluated & chosen points
                min_dist = min(float(np.linalg.norm(xv - prev)) for prev in chosen_vecs)
                if min_dist > 0.18:
                    picked_i = int(idx_p)
                    break
            if picked_i is None:
                picked_i = int(order[0])
            chosen_vecs.append(X_pool[picked_i])
            c_pick = dict(pool[picked_i])
            c_pick["stage"] = "stage2_refine"
            c_pick["tag"] = tag
            refine_cands.append(c_pick)

        for rc in refine_cands:
            eval_counter += 1
            rec = _eval_one(eval_counter, rc)
            eval_records.append(rec)
            _notify(
                1 + eval_counter,
                "[Stage 2 {}/{}] {} ({}) -> dOil={:+.1f} bopd, dWat={:+.1f} bwpd ({:.1f}s)".format(
                    eval_counter - n_init, n_ref, rec["eval_id"], rc["tag"],
                    rec.get("delta_oil_bopd", 0.0), rec.get("delta_water_bwpd", 0.0), rec.get("sim_sec", 0.0),
                ),
            )

    # Extract Feasible Pareto Front & Top 3 Finalists
    feas_recs = [r for r in eval_records if r.get("status") == "DONE" and r.get("feasible", False)]
    pts = [(float(r["delta_oil_bopd"]), float(r["delta_water_bwpd"])) for r in feas_recs]
    nd_flags = _is_pareto_nondominated(pts) if pts else []
    pareto_recs = [r for r, flag in zip(feas_recs, nd_flags) if flag]
    pareto_recs.sort(key=lambda r: -r["delta_oil_bopd"])
    pareto_ids = [r["eval_id"] for r in pareto_recs]

    # Pick Top-3 distinct finalists for Human Gate 2: Max-Oil, Best Balanced Knee, Best Water-Saver
    non_base_feas = [r for r in feas_recs if r["eval_id"] != "eval_000"]
    top3: List[Dict[str, Any]] = []
    seen_ids = set()
    if non_base_feas:
        picks = [
            ("最大增油推荐", max(non_base_feas, key=lambda r: r["delta_oil_bopd"])),
            ("综合均衡膝点", max(non_base_feas, key=lambda r: r["score"])),
            ("控水稳油推荐", max(non_base_feas, key=lambda r: r["delta_oil_bopd"] - 1.0 * r["delta_water_bwpd"])),
        ]
        for role_tag, r_obj in picks:
            if r_obj["eval_id"] not in seen_ids:
                item = dict(r_obj)
                item["role_tag"] = role_tag
                top3.append(item)
                seen_ids.add(r_obj["eval_id"])
        # Pad to 3 with next highest balanced score if any duplicates collided
        for r_obj in sorted(non_base_feas, key=lambda r: -r["score"]):
            if len(top3) >= 3:
                break
            if r_obj["eval_id"] not in seen_ids:
                item = dict(r_obj)
                item["role_tag"] = "备选优胜方案"
                top3.append(item)
                seen_ids.add(r_obj["eval_id"])

    # Export Top-3 reviewable patch bundles (Human Gate 2: NEVER mutates INTERSECT!)
    top_dir = run_dir / "top_candidates"
    top_dir.mkdir(parents=True, exist_ok=True)
    exported_bundles: List[Dict[str, Any]] = []
    for rank, fin in enumerate(top3, 1):
        prefix = "rank{}_{}".format(rank, fin["eval_id"])
        sel_objs = [measures_by_id[mid] for mid in fin["selected_measures"] if mid in measures_by_id]
        ptxt, _ = _render_combined_measure_patch(manifest, sel_objs)
        p_out = top_dir / "{}_MEASURE_PATCH.INC".format(prefix)
        p_out.write_text(ptxt, encoding="utf-8")
        well_mults = {}
        for gname, gcfg in groups_cfg.items():
            for w in gcfg["wells"]:
                well_mults[w] = fin["group_mults"][gname]
        m_out = top_dir / "{}_injection_multipliers.json".format(prefix)
        m_out.write_text(
            json.dumps(
                {
                    "eval_id": fin["eval_id"],
                    "role_tag": fin.get("role_tag"),
                    "group_mults": fin["group_mults"],
                    "per_well_multipliers": well_mults,
                    "selected_measures": fin["selected_measures"],
                    "human_gate_status": "PENDING_ENGINEER_APPROVAL",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        exported_bundles.append({"rank": rank, "eval_id": fin["eval_id"], "patch_inc": str(p_out), "inj_json": str(m_out)})

    pareto_png_p = run_dir / "pareto_and_top3.png"
    render_pareto_plot(eval_records, pareto_ids, pareto_png_p, primary_win=p_win)

    result = {
        "run_id": run_id,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "wall_elapsed_sec": round(time.time() - t0, 2),
        "run_dir": str(run_dir),
        "spec": spec,
        "baseline_kpis": base_kpis,
        "surrogate_meta": surrogate_meta,
        "n_evaluations": len(eval_records),
        "n_done": sum(1 for r in eval_records if r.get("status") == "DONE"),
        "n_feasible": len(feas_recs),
        "pareto_eval_ids": pareto_ids,
        "top3_finalists": top3,
        "exported_top_bundles": exported_bundles,
        "pareto_png": str(pareto_png_p),
        "evaluations": eval_records,
    }
    html_p = run_dir / "optimization_decision_report.html"
    render_decision_html_report(result, html_p)
    result["decision_html"] = str(html_p)

    res_json_p = run_dir / "optimization_results.json"
    res_json_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["results_json"] = str(res_json_p)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 Dual-Loop Joint Optimizer on SECTOR_DEMO 3D OPM Flow Sector")
    parser.add_argument(
        "--sector-dir",
        default=r"./tools\sector_builder\runs\sector_demo_opt1_bhp_1y",
        help="Path to Phase 2 BHP-controlled sector directory",
    )
    parser.add_argument("--spec-json", default=None, help="Optional custom OptimizationSpec JSON path (overrides defaults)")
    parser.add_argument("--out-dir", default=None, help="Output directory for optimization run")
    parser.add_argument("--n-init", type=int, default=8, help="Stage 1 exploration evaluations")
    parser.add_argument("--n-refine", type=int, default=4, help="Stage 2 surrogate-assisted evaluations")
    parser.add_argument("--np", type=int, default=8, help="OPM Flow MPI processes")
    parser.add_argument("--threads", type=int, default=2, help="Threads per MPI rank")
    args = parser.parse_args()

    if args.spec_json:
        spec = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
        if args.sector_dir and not spec.get("sector_dir"):
            spec["sector_dir"] = args.sector_dir
    else:
        spec = default_sector_demo_joint_spec(
            sector_dir=args.sector_dir,
            n_init_samples=args.n_init,
            n_refine_samples=args.n_refine,
            n_procs=args.np,
            threads_per_process=args.threads,
        )

    def _log_prog(done: int, total: int, msg: str) -> None:
        print("[{}/{}] {}".format(done, total, msg), flush=True)

    res = run_joint_optimization(spec, out_dir=args.out_dir, progress_cb=_log_prog)
    summary = {
        "run_id": res["run_id"],
        "wall_elapsed_sec": res["wall_elapsed_sec"],
        "n_done": res["n_done"],
        "n_feasible": res["n_feasible"],
        "surrogate_meta": res["surrogate_meta"],
        "pareto_eval_ids": res["pareto_eval_ids"],
        "top3_summary": [
            {
                "eval_id": r["eval_id"],
                "role_tag": r.get("role_tag"),
                "stage": r.get("stage"),
                "delta_oil_bopd": r["delta_oil_bopd"],
                "delta_oil_cum_bbl": r["delta_oil_cum_bbl"],
                "delta_water_bwpd": r["delta_water_bwpd"],
                "sector_wct_pct": r["sector_wct_pct"],
                "group_mults": r["group_mults"],
                "selected_measures": r["selected_measures"],
            }
            for r in res["top3_finalists"]
        ],
        "pareto_png": res["pareto_png"],
        "decision_html": res["decision_html"],
        "results_json": res["results_json"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
