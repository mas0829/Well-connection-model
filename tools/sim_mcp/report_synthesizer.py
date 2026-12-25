#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0-4 Grounded AI Engineering Report Synthesizer (Activates llm_profiles.yaml `reporter` role).

Reads verified JSON/JSONL artifacts (`trace.jsonl`, `reconciliation_report.json`,
`optimization_results.json`, `auto_heal_report.json`), compiles a SHA-256-anchored Verified Facts
Bundle (including per-well outlier flags and human_gate audit status), and synthesizes an
engineering or leadership report via:
- `ModelGateway.chat(role="reporter")` when an API key / local LLM server is configured
  (`synthesis_mode = "llm_reporter"`), OR
- Strictly grounded deterministic engineering template when offline
  (`synthesis_mode = "deterministic_grounded_fallback"`, explicitly disclosing why LLM was skipped).
"""

import datetime as dt
import hashlib
import html as html_lib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

SIM_MCP_DIR = Path(__file__).resolve().parent
if str(SIM_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_MCP_DIR))

from llm_gateway import ModelGateway  # noqa: E402


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_verified_facts_bundle(
    sector_dir: Optional[Union[str, Path]] = None,
    reconcile_json: Optional[Union[str, Path]] = None,
    opt_results_json: Optional[Union[str, Path]] = None,
    auto_heal_json: Optional[Union[str, Path]] = None,
    trace_jsonl: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load real on-disk artifacts with SHA-256 provenance and extract grounded KPIs + risk flags."""
    sources: List[Dict[str, str]] = []
    facts: Dict[str, Any] = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "sources": sources,
        "reconciliation": None,
        "optimization": None,
        "auto_heal": None,
        "trace_audit": None,
        "risk_flags": [],
    }

    sdir = Path(sector_dir).resolve() if sector_dir else None

    # 1. Reconciliation report
    rec_p = Path(reconcile_json).resolve() if reconcile_json else (sdir / "reconciliation_report.json" if sdir else None)
    if rec_p is not None and rec_p.is_file():
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        sources.append({"kind": "reconciliation", "path": str(rec_p), "sha256_16": _file_sha256(rec_p)})
        st = rec.get("sector_totals") or {}
        outliers = rec.get("outlier_wells") or []
        facts["reconciliation"] = {
            "scenario_label": rec.get("scenario_label"),
            "prod_control": rec.get("prod_control"),
            "sector_dimens": rec.get("sector_dimens"),
            "n_active": rec.get("n_active"),
            "eval_window": rec.get("eval_window"),
            "sector_totals": st,
            "injector_totals": rec.get("injector_totals"),
            "outlier_count": len(outliers),
            "outlier_wells": outliers[:10],
        }
        if float(st.get("oil_rel_mae_pct") or 0.0) > 15.0:
            facts["risk_flags"].append(
                "对账风险：{} ({}) 产油相对 MAE 为 {:.2f}%（>15%），单措施绝对值仅作相对增量对比参考，需结合 WPIMULT 标定或 INTERSECT 复核。".format(
                    rec.get("scenario_label"), rec.get("prod_control"), float(st.get("oil_rel_mae_pct"))
                )
            )
        if outliers:
            top_o = ", ".join("{}({:.1f}%)".format(o["well"], o["oil_rel_mae_pct"]) for o in outliers[:5])
            facts["risk_flags"].append("单井偏差提示：共 {} 口核心井超出 20% 油误差或 10pp 含水阈值（前 5 口：{}）。".format(len(outliers), top_o))

    # 2. Optimization results
    opt_p = Path(opt_results_json).resolve() if opt_results_json else None
    if opt_p is None and sdir is not None:
        cands = sorted((sdir / "opt_runs").glob("*/optimization_results.json"), key=lambda x: x.stat().st_mtime, reverse=True)
        if cands:
            opt_p = cands[0]
    if opt_p is not None and opt_p.is_file():
        orr = json.loads(opt_p.read_text(encoding="utf-8"))
        sources.append({"kind": "optimization", "path": str(opt_p), "sha256_16": _file_sha256(opt_p)})
        top3 = orr.get("top3_finalists") or []
        facts["optimization"] = {
            "run_id": orr.get("run_id"),
            "wall_elapsed_sec": orr.get("wall_elapsed_sec"),
            "n_done": orr.get("n_done"),
            "n_feasible": orr.get("n_feasible"),
            "surrogate_meta": orr.get("surrogate_meta"),
            "pareto_eval_ids": orr.get("pareto_eval_ids"),
            "human_gate": (orr.get("spec") or {}).get("human_gate"),
            "top3": [
                {
                    "eval_id": r["eval_id"],
                    "role_tag": r.get("role_tag"),
                    "stage": r.get("stage"),
                    "delta_oil_bopd": r["delta_oil_bopd"],
                    "delta_oil_cum_bbl": r["delta_oil_cum_bbl"],
                    "delta_water_bwpd": r["delta_water_bwpd"],
                    "sector_wct_pct": r["sector_wct_pct"],
                    "group_mults": r.get("group_mults"),
                    "selected_measures": r.get("selected_measures"),
                }
                for r in top3
            ],
        }
        hg = (orr.get("spec") or {}).get("human_gate") or {}
        if hg.get("status") != "APPROVED":
            facts["risk_flags"].append(
                "人工闸门待确认：Top 3 候选补丁当前状态为 {}，未经工程师签认不可写入生产全区 INTERSECT。".format(
                    hg.get("status", "PENDING_ENGINEER_APPROVAL")
                )
            )

    # 3. Auto-heal report
    ah_p = Path(auto_heal_json).resolve() if auto_heal_json else None
    if ah_p is None and sdir is not None:
        cand_ah = sdir / "opt_runs" / "auto_heal_live" / "auto_heal_report.json"
        if cand_ah.is_file():
            ah_p = cand_ah
    if ah_p is not None and ah_p.is_file():
        ah = json.loads(ah_p.read_text(encoding="utf-8"))
        sources.append({"kind": "auto_heal", "path": str(ah_p), "sha256_16": _file_sha256(ah_p)})
        facts["auto_heal"] = {
            k: {
                "initial_status": v.get("initial_status"),
                "diagnosis_category": v.get("diagnosis_category"),
                "healed": v.get("healed"),
                "actions_count": len(v.get("actions_taken") or []),
            }
            for k, v in ah.items()
        }

    # 4. Trace JSONL ledger
    tr_p = Path(trace_jsonl).resolve() if trace_jsonl else None
    if tr_p is not None and tr_p.is_file():
        sources.append({"kind": "trace_jsonl", "path": str(tr_p), "sha256_16": _file_sha256(tr_p)})
        evs = []
        for ln in tr_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    evs.append(json.loads(ln))
                except Exception:
                    continue
        hg_evs = [e for e in evs if e.get("human_gate")]
        facts["trace_audit"] = {
            "total_steps": len(evs),
            "errors": sum(1 for e in evs if e.get("status") == "ERROR"),
            "cache_hits": sum(1 for e in evs if e.get("cache_hit") is True),
            "human_gate_records": len(hg_evs),
        }

    return facts


def _render_deterministic_markdown(facts: Dict[str, Any], audience: str = "engineer") -> str:
    """Render a strictly grounded Markdown engineering/leader report from Verified Facts Bundle."""
    title = "油藏三维扇区数模优化工程评估报告" if audience == "engineer" else "SECTOR_DEMO 三维措施寻优与验证决策简报（管理口径）"
    lines: List[str] = [
        "# {}".format(title),
        "",
        "- **生成时间**：`{}`".format(facts["generated_at"]),
        "- **口径对象**：`{}`".format(audience),
        "- **证据锚定**：共关联 `{}` 份实算产物（含 SHA-256 指纹，无任何预测占位数据）".format(len(facts["sources"])),
        "",
    ]

    if facts.get("reconciliation"):
        rc = facts["reconciliation"]
        st = rc["sector_totals"]
        lines.extend([
            "## 一、三维扇区基线对账可信度（vs INTERSECT 真值）",
            "",
            "- **工况与控制**：`{}`（`prod_control={}`，网格 `{}`，`{:,}` 有效网格，评估窗口 `{} -> {}`）".format(
                rc["scenario_label"], rc["prod_control"],
                "x".join(str(x) for x in (rc.get("sector_dimens") or [])),
                int(rc.get("n_active") or 0),
                (rc.get("eval_window") or ["?", "?"])[0],
                (rc.get("eval_window") or ["?", "?"])[1],
            ),
            "- **产油对账**：INTERSECT 均值 `{:,.1f} STB/D` vs OPM 三维扇区 `{:,.1f} STB/D`（Rel MAE **`{:.2f}%`**）".format(
                st.get("obs_oil_mean_stbd", 0.0), st.get("sim_oil_mean_stbd", 0.0), st.get("oil_rel_mae_pct", 0.0)
            ),
            "- **含水对账**：MAE **`{:.2f} pp`**（起点 `{:.2f}% -> {:.2f}%` vs OPM `{:.2f}% -> {:.2f}%`）".format(
                st.get("wct_mae_pp", 0.0), st.get("obs_wct_start_pct", 0.0), st.get("obs_wct_end_pct", 0.0),
                st.get("sim_wct_start_pct", 0.0), st.get("sim_wct_end_pct", 0.0),
            ),
        ])
        if rc.get("injector_totals"):
            it = rc["injector_totals"]
            lines.append(
                "- **注水对账**：核心 10 口注水井均值 `{:,.1f}` vs `{:,.1f} BWPD`（Rel MAE `{:.2f}%`）".format(
                    it.get("obs_inj_mean_bwpd", 0.0), it.get("sim_inj_mean_bwpd", 0.0), it.get("inj_rel_mae_pct", 0.0)
                )
            )
        lines.append("")

    if facts.get("optimization"):
        op = facts["optimization"]
        sm = op.get("surrogate_meta") or {}
        lines.extend([
            "## 二、三维双环联合优化成果（Pareto Top 3）",
            "",
            "- **优化作业**：`{}`｜总耗时 `{:.1f} s`｜完成 `{}` 轮实跑（可行 `{}` 轮，Pareto 前沿 `{}` 个解）｜代理拟合 $R^2_{{\\text{{oil}}}}={}$, $R^2_{{\\text{{wat}}}}={}$".format(
                op.get("run_id"), float(op.get("wall_elapsed_sec") or 0.0),
                op.get("n_done"), op.get("n_feasible"), len(op.get("pareto_eval_ids") or []),
                sm.get("oil_train_r2", "N/A"), sm.get("water_train_r2", "N/A"),
            ),
            "",
            "| 编号 | 推荐定位 | 365 天日增油 (bopd) | 年累增油 (bbl) | 日产水变化 (bwpd) | 含水率 | 措施组合 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ])
        for r in op.get("top3") or []:
            lines.append(
                "| `{}` | {} | **{:+.1f}** | {:+,.0f} | {:+.1f} | {:.2f}% | {} |".format(
                    r["eval_id"], r.get("role_tag", ""), r["delta_oil_bopd"], r["delta_oil_cum_bbl"],
                    r["delta_water_bwpd"], r["sector_wct_pct"], ", ".join(r.get("selected_measures") or ["纯配注"]),
                )
            )
        lines.append("")

    if facts.get("auto_heal"):
        lines.extend(["## 三、故障自愈排障验证记录", ""])
        for k, v in facts["auto_heal"].items():
            lines.append(
                "- **{}**：初始状态 `{}` -> 识别类型 `{}` -> 执行 `{}` 项最小化修复 -> 复跑恢复：`{}`".format(
                    k, v["initial_status"], v["diagnosis_category"], v["actions_count"], "PASS" if v["healed"] else "FAIL"
                )
            )
        lines.append("")

    lines.extend(["## 四、风险提示、人工闸门与证据溯源", ""])
    if facts.get("risk_flags"):
        for rf in facts["risk_flags"]:
            lines.append("- ⚠️ {}".format(rf))
    else:
        lines.append("- 无显著风险告警。")
    lines.append("")
    for s in facts["sources"]:
        lines.append("- 溯源文件 `[{}]`：`{}` (`sha256:{}...`)".format(s["kind"], s["path"], s["sha256_16"]))
    return "\n".join(lines) + "\n"


def synthesize_engineering_report(
    out_dir: Union[str, Path],
    sector_dir: Optional[Union[str, Path]] = None,
    reconcile_json: Optional[Union[str, Path]] = None,
    opt_results_json: Optional[Union[str, Path]] = None,
    auto_heal_json: Optional[Union[str, Path]] = None,
    trace_jsonl: Optional[Union[str, Path]] = None,
    audience: str = "engineer",
    gateway: Optional[ModelGateway] = None,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Synthesize Markdown + Apple-minimalist HTML report using `reporter` LLM role or honest deterministic fallback."""
    facts = _load_verified_facts_bundle(
        sector_dir=sector_dir,
        reconcile_json=reconcile_json,
        opt_results_json=opt_results_json,
        auto_heal_json=auto_heal_json,
        trace_jsonl=trace_jsonl,
    )
    gw = gateway or ModelGateway()
    gw_stat = gw.status(profile)

    synthesis_mode = "deterministic_grounded_fallback"
    model_used: Optional[str] = None
    fallback_reason: Optional[str] = None
    md_text = _render_deterministic_markdown(facts, audience=audience)

    if gw_stat.get("api_key_present") and not str(gw_stat.get("api_key_env", "")).startswith("OLLAMA"):
        try:
            sys_prompt = (
                "你是资深油藏工程数模总师，请严格基于下方 Verified Facts Bundle JSON 用中文撰写一份"
                + ("给油藏工程师审阅的技术分析报告" if audience == "engineer" else "给管理层的决策简报")
                + "。严禁编造任何未在 JSON 中出现的数字；必须突出单井/基线误差风险与人工闸门状态。"
            )
            resp = gw.chat(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps(facts, indent=2, ensure_ascii=False)},
                ],
                role="reporter",
                profile=profile,
                temperature=0.2,
            )
            if (resp.get("content") or "").strip():
                md_text = resp["content"].strip() + "\n"
                synthesis_mode = "llm_reporter"
                model_used = resp.get("model")
        except Exception as exc:
            fallback_reason = "LLM reporter call failed ({}); used grounded deterministic template".format(exc)
    else:
        fallback_reason = "{} not set in environment; used strictly grounded deterministic template".format(
            gw_stat.get("api_key_env")
        )

    out_d = Path(out_dir).resolve()
    out_d.mkdir(parents=True, exist_ok=True)
    ts_tag = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    md_p = out_d / "synthesized_report_{}_{}.md".format(audience, ts_tag)
    html_p = out_d / "synthesized_report_{}_{}.html".format(audience, ts_tag)
    facts_p = out_d / "verified_facts_bundle_{}.json".format(ts_tag)

    md_p.write_text(md_text, encoding="utf-8")
    facts_p.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")

    # Apple-minimalist warm-white HTML wrapper
    html_doc = (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'/>"
        "<title>油藏数模工程综合报告</title>"
        "<style>body{margin:0;padding:28px;background:#FAF8F5;color:#2C3038;font-family:-apple-system,'Microsoft YaHei',sans-serif;}"
        ".card{max-width:1080px;margin:0 auto;background:#FFF;border:1px solid #E6E2DA;border-radius:12px;padding:26px 32px;}"
        ".badge{display:inline-block;padding:4px 10px;border-radius:6px;font-size:12px;font-weight:600;background:#EEF4FA;color:#1F4E79;margin-bottom:14px;}"
        "pre{white-space:pre-wrap;font-family:'Microsoft YaHei',sans-serif;font-size:14px;line-height:1.7;}</style></head>"
        "<body><div class='card'><div class='badge'>Mode: "
        + html_lib.escape(synthesis_mode)
        + (" | Model: " + html_lib.escape(str(model_used)) if model_used else "")
        + "</div><pre>"
        + html_lib.escape(md_text)
        + "</pre></div></body></html>"
    )
    html_p.write_text(html_doc, encoding="utf-8")

    return {
        "synthesis_mode": synthesis_mode,
        "model_used": model_used,
        "fallback_reason": fallback_reason,
        "audience": audience,
        "sources_count": len(facts["sources"]),
        "risk_flags_count": len(facts["risk_flags"]),
        "risk_flags": facts["risk_flags"],
        "report_md": str(md_p),
        "report_html": str(html_p),
        "facts_json": str(facts_p),
    }
