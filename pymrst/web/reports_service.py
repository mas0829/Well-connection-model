# -*- coding: utf-8 -*-
"""Read-only report browser, guide loader, CSV/plot serving, and comparison service."""
from __future__ import absolute_import

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pymrst.web.safety import (
    PROJECT_ROOT,
    InputValidationError,
    PathSafetyError,
    safe_resolve_under,
    sanitize_json_value,
)

GUIDE_REL_PATH = "docs/GPSNet_项目全景与进展通俗指南.md"
REPORTS_ROOT = PROJECT_ROOT / "reports"


class ReportNotFoundError(Exception):
    """Raised when a requested report ID or report asset does not exist."""


class BadReportRequestError(Exception):
    """Raised when a report request has invalid filename or query parameters (HTTP 400)."""


REPORT_SPECS = [
    {
        "id": "egg_gpsnet_123",
        "phase": "phase1",
        "title": "第1期基线：Egg 模型 GPSNet 拟合适配与 200x 加速",
        "summary": "15 边 GPSNet 降阶网络在 Egg 油藏基准上的全物理对比：相比全三维 AD 仿真提速约 214 倍，且 FOPR/FWPR/FWCT 拟合精度优秀。",
        "is_protected": True,
        "highlights": [
            "10 个核心 AD/GPSNet 文件 + 15 个基线报告产物纳入 SHA-256 不可变基线校验",
            "GPSNet 校准前向求解耗时约 0.36 s，相对全三维基线加速超 200 倍",
            "核心开发阶段验证了井间通道表征与端到端伴随梯度可行性",
        ],
    },
    {
        "id": "egg_npv_opt_123",
        "phase": "phase1",
        "title": "第1期优化：NPV 与早强含水率约束联合注采优化",
        "summary": "基于 FastOilWaterAdapter 伴随梯度，对比均匀注采、反应关井、纯 NPV、KS/ALM 含水约束与梯级平滑优化（case6_combined），并识别强窜流边。",
        "is_protected": False,
        "highlights": [
            "case6_combined 折现净现值达 $47.34M，且将早期最大含水率约束在 0.740",
            "基于边流率自动识别 INJ3->PROD2 等强窜流主导通道",
            "包含 3D Egg 模型迁移复核（validation_3d）",
        ],
    },
    {
        "id": "egg_gpsnet_robust_relperm_123",
        "phase": "phase1",
        "title": "第1期联合反演：Tikhonov 鲁棒拟合 + 相渗端点/Corey 协同校准",
        "summary": "在孔隙体积 PV、井指数 WI 与传导率 T 联合反演中引入 SWOF 端点缩放 / Corey 相渗参数，提升跨流态外推稳定性。",
        "is_protected": False,
        "highlights": [
            "边参数与相渗曲线联合伴随求导校准（joint_robust_relperm）",
            "引入 Tikhonov 正则化先验防止多解过拟合",
            "显著降低未知注采制度下的含水率预测偏差",
        ],
    },
    {
        "id": "egg_gpsnet_phase2",
        "phase": "phase2",
        "title": "第2期拓扑：无死端 32 边网络、L1 稀疏剪枝与解析水体耦合",
        "summary": "构建含多通道边与无死端内部节点的 32 边 GPSNet 拓扑，通过 L1 稀疏正则与两轮剪枝自动剔除冗余边，并耦合解析水体（AquiferSpec）。",
        "is_protected": False,
        "highlights": [
            "全连接 32 边网络经稀疏剪枝后在保留精度的同时大幅精简有效拓扑",
            "消除死端盲区对体积守恒与滞留流体的影响",
            "支持双通道慢/快渗流边与水体能量补给联合校准",
        ],
    },
    {
        "id": "dual_channel_aquifer",
        "phase": "phase2",
        "title": "第2期诊断：双通道分流劈分因子（Split Factors）与水体追踪",
        "summary": "对双通道 + 水体网络进行分阶段注水劈分与产出水源追踪，定量拆分快通道窜流贡献、慢通道驱替贡献与水体入侵比例。",
        "is_protected": False,
        "highlights": [
            "精确追踪每口采油井来自各注水井、各渗流通道及水体的水量劈分",
            "分早期/中期/晚期三阶段刻画窜流演替规律",
            "严格满足全网分流体积守恒校验",
        ],
    },
    {
        "id": "egg_phase2_interventions_123",
        "phase": "phase2",
        "title": "第2期措施：时变调堵/酸化/井型转换协同优化与 CAPEX 权衡",
        "summary": "将分阶段传导率调堵（Gel）、酸化增产（Acid）、注采配产与采油井转注水井（Conversion）统一纳入伴随可微优化框架。",
        "is_protected": False,
        "highlights": [
            "full_integrated 综合方案净现值（扣减 CAPEX 后）达 $51.49M",
            "统一评估调堵成本、酸化成本与转注工程投资回报率",
            "包含 3D 细网格策略迁移验证",
        ],
    },
    {
        "id": "egg_robust_opt_123",
        "phase": "phase3",
        "title": "第3期鲁棒：多地质实现集合与 CVaR 尾部风险联合优化",
        "summary": "在 40 个扰动 GPSNet 地质实现上对比确定性方案、EnOpt 与伴随 CVaR 鲁棒优化，并在 3D Egg PERM40/71/100 实现上盲测。",
        "is_protected": False,
        "highlights": [
            "16 训练实现 + 24 盲测实现：CVaR 鲁棒优化大幅抬升 P10 最坏情景收益",
            "早期最大含水率违约概率降至 0%，有效控制高渗窜流风险",
            "同时支持精确多实现伴随梯度与 EnOpt 集合梯度对比",
        ],
    },
    {
        "id": "egg_clrm_123",
        "phase": "phase3",
        "title": "第3期闭环：ESMDA+RTPS 同化与多周期滚动预测控制（CLRM MPC）",
        "summary": "将真实三维油藏（PERM71_ECL）观测数据通过 ESMDA+RTPS 在线同化进地质实现集合，并在每个生产周期重优化未来注入制度。",
        "is_protected": False,
        "highlights": [
            "闭环 MPC 动态纠偏显著优于固定开环策略，折现 NPV 达 $44.86M",
            "同化周期内集合参数离散度收敛，前向预测误差逐周期下降",
            "全周期早期含水率均控制在 0.85 红线以内",
        ],
    },
    {
        "id": "egg_hybrid_phase3_123",
        "phase": "hybrid",
        "title": "第3期②：Hybrid Physics+MLP 残差代理模型与诊断助手",
        "summary": "用光滑 tanh-MLP 残差集成修正 GPSNet 物理模型井级流量/压力偏差，支持端到端伴随注采优化，并生成结构化异常诊断简报。",
        "is_protected": False,
        "highlights": [
            "保留物理骨架并学习局部非线性残差，在盲测制度下物理违背数为 0",
            "导出纯 NumPy/tanh `.npz` 权重，无 PyTorch 环境仍可精确前向与伴随优化",
            "Hybrid 伴随优化在 Egg 算例中进一步提升净现值并严守含水约束",
        ],
    },
]

_REPORT_SPEC_MAP = {spec["id"]: spec for spec in REPORT_SPECS}

COMPARE_COLUMNS = [
    "report_id",
    "title",
    "phase",
    "primary_npv_musd",
    "fopr_rmse_m3d",
    "fwpr_rmse_m3d",
    "fwct_rmse",
    "max_fwct_early",
    "wall_time_s",
    "speedup",
    "core_hashes_ok",
    "is_protected",
]


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    cleaned = sanitize_json_value(num)
    return cleaned if isinstance(cleaned, (int, float)) else None


def _safe_bool(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    return None


def _nested_get(obj: Any, *keys: str) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _to_musd(val: Any) -> Optional[float]:
    num = _safe_float(val)
    if num is None:
        return None
    if abs(num) > 10000.0:
        return round(num / 1.0e6, 4)
    return round(num, 4)


def _round_opt(val: Any, digits: int = 4) -> Optional[float]:
    num = _safe_float(val)
    if num is None:
        return None
    return round(num, digits)


def extract_normalized_kpis(report_id: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize heterogeneous metrics.json structures into a unified KPI dictionary."""
    kpis = {
        "primary_npv_musd": None,
        "fopr_rmse_m3d": None,
        "fwpr_rmse_m3d": None,
        "fwct_rmse": None,
        "max_fwct_early": None,
        "wall_time_s": None,
        "speedup": None,
        "core_hashes_ok": None,
    }
    if not isinstance(metrics, dict):
        return kpis

    if report_id == "egg_gpsnet_123":
        kpis["wall_time_s"] = _round_opt(_nested_get(metrics, "runtime", "t_gps_cal_fwd_s"), 3)
        kpis["speedup"] = _round_opt(_nested_get(metrics, "runtime", "speedup_cal"), 1)
        kpis["fopr_rmse_m3d"] = _round_opt(_nested_get(metrics, "accuracy", "cal", "field", "FOPR", "rmse"), 3)
        kpis["fwpr_rmse_m3d"] = _round_opt(_nested_get(metrics, "accuracy", "cal", "field", "FWPR", "rmse"), 3)
        kpis["fwct_rmse"] = _round_opt(_nested_get(metrics, "accuracy", "cal", "field", "FWCT", "rmse"), 4)
        kpis["core_hashes_ok"] = _safe_bool(_nested_get(metrics, "core_solver_verification", "all_match"))

    elif report_id == "egg_npv_opt_123":
        kpis["wall_time_s"] = _round_opt(_nested_get(metrics, "meta", "t_fast_gpsnet_s"), 3)
        kpis["speedup"] = _round_opt(_nested_get(metrics, "meta", "speedup_vs_3d"), 1)
        val3d = _nested_get(metrics, "validation_3d", "case6_combined", "d3") or {}
        case6 = _nested_get(metrics, "gpsnet_cases", "case6_combined") or {}
        npv_usd = val3d.get("npv_disc_usd")
        if npv_usd is None:
            npv_usd = case6.get("npv_disc_usd")
        kpis["primary_npv_musd"] = _to_musd(npv_usd)
        wct_early = val3d.get("max_fwct_early")
        if wct_early is None:
            wct_early = case6.get("max_fwct_early")
        kpis["max_fwct_early"] = _round_opt(wct_early, 4)
        kpis["core_hashes_ok"] = _safe_bool(_nested_get(metrics, "meta", "core_hashes_all_match"))

    elif report_id == "egg_gpsnet_robust_relperm_123":
        kpis["wall_time_s"] = _round_opt(_nested_get(metrics, "runtime", "total_benchmark_s"), 2)
        kpis["fopr_rmse_m3d"] = _round_opt(
            _nested_get(metrics, "accuracy", "joint_robust_relperm", "field", "FOPR", "rmse"), 3
        )
        kpis["fwpr_rmse_m3d"] = _round_opt(
            _nested_get(metrics, "accuracy", "joint_robust_relperm", "field", "FWPR", "rmse"), 3
        )
        kpis["fwct_rmse"] = _round_opt(
            _nested_get(metrics, "accuracy", "joint_robust_relperm", "field", "FWCT", "rmse"), 4
        )
        kpis["core_hashes_ok"] = _safe_bool(_nested_get(metrics, "core_solver_verification", "all_match"))

    elif report_id == "egg_gpsnet_phase2":
        kpis["wall_time_s"] = _round_opt(_nested_get(metrics, "meta", "total_benchmark_s"), 2)
        kpis["fopr_rmse_m3d"] = _round_opt(
            _nested_get(metrics, "accuracy", "full_32_sparse_pruned", "field", "FOPR", "rmse"), 3
        )
        kpis["fwpr_rmse_m3d"] = _round_opt(
            _nested_get(metrics, "accuracy", "full_32_sparse_pruned", "field", "FWPR", "rmse"), 3
        )
        kpis["fwct_rmse"] = _round_opt(
            _nested_get(metrics, "accuracy", "full_32_sparse_pruned", "field", "FWCT", "rmse"), 4
        )
        kpis["core_hashes_ok"] = _safe_bool(_nested_get(metrics, "locked_files_verification", "all_match"))

    elif report_id == "dual_channel_aquifer":
        kpis["wall_time_s"] = _round_opt(_nested_get(metrics, "meta", "total_benchmark_s"), 2)
        acc = _nested_get(metrics, "accuracy", "dual_channel_with_aquifer") or {}
        field_acc = acc.get("field") if isinstance(acc.get("field"), dict) else acc
        kpis["fopr_rmse_m3d"] = _round_opt(_nested_get(field_acc, "FOPR", "rmse"), 3)
        kpis["fwpr_rmse_m3d"] = _round_opt(_nested_get(field_acc, "FWPR", "rmse"), 3)
        kpis["fwct_rmse"] = _round_opt(_nested_get(field_acc, "FWCT", "rmse"), 4)

    elif report_id == "egg_phase2_interventions_123":
        kpis["wall_time_s"] = _round_opt(_nested_get(metrics, "meta", "total_wall_s"), 2)
        kpis["core_hashes_ok"] = _safe_bool(_nested_get(metrics, "meta", "core_sha256_all_match"))
        policies = metrics.get("policies")
        if isinstance(policies, list):
            chosen = None
            for item in policies:
                if isinstance(item, dict) and item.get("policy") == "full_integrated":
                    chosen = item
                    break
            if chosen is None and policies:
                chosen = policies[-1] if isinstance(policies[-1], dict) else None
            if isinstance(chosen, dict):
                kpis["primary_npv_musd"] = _to_musd(chosen.get("net_npv_musd"))
                kpis["max_fwct_early"] = _round_opt(chosen.get("max_fwct_early"), 4)

    elif report_id == "egg_robust_opt_123":
        kpis["wall_time_s"] = _round_opt(
            _nested_get(metrics, "optimization", "robust_adjoint_cvar", "wall_time_s"), 2
        )
        rob = _nested_get(metrics, "heldout_summary", "robust_adjoint_cvar") or {}
        kpis["primary_npv_musd"] = _to_musd(rob.get("cvar_npv"))
        kpis["max_fwct_early"] = _round_opt(rob.get("mean_max_fwct_early"), 4)
        kpis["core_hashes_ok"] = _safe_bool(_nested_get(metrics, "meta", "core_hashes_all_match"))

    elif report_id == "egg_clrm_123":
        kpis["wall_time_s"] = _round_opt(_nested_get(metrics, "meta", "wall_time_s"), 2)
        mpc = _nested_get(metrics, "policies", "clrm_mpc") or {}
        kpis["primary_npv_musd"] = _to_musd(mpc.get("npv_disc_usd"))
        kpis["max_fwct_early"] = _round_opt(mpc.get("max_fwct_early"), 4)
        kpis["core_hashes_ok"] = _safe_bool(_nested_get(metrics, "meta", "core_hashes_all_match"))

    elif report_id == "egg_hybrid_phase3_123":
        kpis["wall_time_s"] = _round_opt(_nested_get(metrics, "meta", "total_wall_s"), 2)
        kpis["core_hashes_ok"] = _safe_bool(_nested_get(metrics, "meta", "core_sha256_all_match"))
        opt_sec = metrics.get("egg_adjoint_optimization") or {}
        kpis["primary_npv_musd"] = _to_musd(opt_sec.get("hybrid_opt_npv_musd"))
        kpis["max_fwct_early"] = _round_opt(opt_sec.get("hybrid_opt_max_fwct_early"), 4)
        rows = metrics.get("blind_test_rows")
        if isinstance(rows, list):
            hyb_blind = [
                r for r in rows
                if isinstance(r, dict)
                and r.get("model") == "hybrid_gpsnet"
                and r.get("split") == "blind_test"
            ]
            if not hyb_blind:
                hyb_blind = [
                    r for r in rows
                    if isinstance(r, dict) and r.get("model") == "hybrid_gpsnet"
                ]
            if hyb_blind:
                fopr_vals = [_safe_float(r.get("fopr_rmse")) for r in hyb_blind]
                fwpr_vals = [_safe_float(r.get("fwpr_rmse")) for r in hyb_blind]
                fwct_vals = [_safe_float(r.get("fwct_rmse")) for r in hyb_blind]
                fopr_vals = [v for v in fopr_vals if v is not None]
                fwpr_vals = [v for v in fwpr_vals if v is not None]
                fwct_vals = [v for v in fwct_vals if v is not None]
                if fopr_vals:
                    kpis["fopr_rmse_m3d"] = round(sum(fopr_vals) / len(fopr_vals), 3)
                if fwpr_vals:
                    kpis["fwpr_rmse_m3d"] = round(sum(fwpr_vals) / len(fwpr_vals), 3)
                if fwct_vals:
                    kpis["fwct_rmse"] = round(sum(fwct_vals) / len(fwct_vals), 4)

    return sanitize_json_value(kpis)


def _read_metrics_json(report_dir: Path) -> Dict[str, Any]:
    metrics_path = report_dir / "metrics.json"
    if not metrics_path.is_file():
        return {}
    raw_text = metrics_path.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    return sanitize_json_value(parsed)


def _list_report_files(
    report_dir: Path,
) -> Tuple[List[str], List[Dict[str, Any]], List[str], List[Dict[str, Any]]]:
    md_files = []  # type: List[str]
    csv_files = []  # type: List[Dict[str, Any]]
    json_files = []  # type: List[str]
    plot_files = []  # type: List[Dict[str, Any]]
    if report_dir.is_dir():
        for p in sorted(report_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf == ".md":
                md_files.append(p.name)
            elif suf == ".csv":
                csv_files.append({"name": p.name, "size_bytes": int(p.stat().st_size)})
            elif suf == ".json":
                json_files.append(p.name)
        plots_dir = report_dir / "plots"
        if plots_dir.is_dir():
            for p in sorted(plots_dir.iterdir(), key=lambda x: x.name):
                if p.is_file() and p.suffix.lower() == ".png":
                    plot_files.append({"name": p.name, "size_bytes": int(p.stat().st_size)})
    return md_files, csv_files, json_files, plot_files


def _build_report_summary(spec: Dict[str, Any]) -> Dict[str, Any]:
    rid = spec["id"]
    report_dir = REPORTS_ROOT / rid
    metrics = _read_metrics_json(report_dir)
    kpis = extract_normalized_kpis(rid, metrics)
    md_files, csv_files, json_files, plot_files = _list_report_files(report_dir)
    plot_objs = [
        {"name": p["name"], "url": "/api/reports/{}/plots/{}".format(rid, p["name"])}
        for p in plot_files
    ]
    return sanitize_json_value({
        "id": rid,
        "report_id": rid,
        "phase": spec["phase"],
        "title": spec["title"],
        "summary": spec["summary"],
        "is_protected": bool(spec["is_protected"]),
        "highlights": list(spec.get("highlights") or []),
        "kpis": kpis,
        "normalized_kpis": kpis,
        "has_report_md": (report_dir / "REPORT.md").is_file(),
        "has_metrics_json": (report_dir / "metrics.json").is_file(),
        "files": {
            "markdown": md_files,
            "csv": [c["name"] for c in csv_files],
            "json": json_files,
            "plots": [p["name"] for p in plot_files],
        },
        "plots": plot_objs,
        "csv_files": csv_files,
    })


def _parse_markdown_toc_and_sections(markdown_text: str) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    title = "GPSNet 项目全景与进展通俗指南"
    toc = []  # type: List[Dict[str, Any]]
    sections = []  # type: List[Dict[str, Any]]
    in_fence = False
    cur_section = None  # type: Optional[Dict[str, Any]]
    heading_idx = 0

    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            if cur_section is not None:
                cur_section["lines"].append(line)
            continue

        if not in_fence:
            m = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
            if m:
                level = len(m.group(1))
                text = m.group(2).strip()
                if level == 1 and title == "GPSNet 项目全景与进展通俗指南":
                    title = text
                anchor = "guide-sec-{}".format(heading_idx)
                heading_idx += 1
                if level >= 2:
                    toc.append({"level": level, "text": text, "anchor": anchor})
                if cur_section is not None:
                    sections.append({
                        "anchor": cur_section["anchor"],
                        "level": cur_section["level"],
                        "title": cur_section["title"],
                        "content": "\n".join(cur_section["lines"]).strip(),
                    })
                cur_section = {"anchor": anchor, "level": level, "title": text, "lines": []}
                continue

        if cur_section is not None:
            cur_section["lines"].append(line)

    if cur_section is not None:
        sections.append({
            "anchor": cur_section["anchor"],
            "level": cur_section["level"],
            "title": cur_section["title"],
            "content": "\n".join(cur_section["lines"]).strip(),
        })

    return title, toc, sections


def get_guide_document() -> Dict[str, Any]:
    """Load docs/GPSNet_项目全景与进展通俗指南.md and parse TOC/sections."""
    guide_path = safe_resolve_under(PROJECT_ROOT, GUIDE_REL_PATH)
    if not guide_path.is_file():
        raise ReportNotFoundError("Guide document not found: {}".format(GUIDE_REL_PATH))
    markdown_text = guide_path.read_text(encoding="utf-8")
    title, toc, sections = _parse_markdown_toc_and_sections(markdown_text)
    return sanitize_json_value({
        "ok": True,
        "path": GUIDE_REL_PATH,
        "title": title,
        "size_bytes": int(guide_path.stat().st_size),
        "markdown": markdown_text,
        "toc": toc,
        "sections": sections,
    })


def list_reports() -> Dict[str, Any]:
    """Return metadata and normalized KPIs for all 9 reports."""
    reports = [_build_report_summary(spec) for spec in REPORT_SPECS]
    return sanitize_json_value({
        "ok": True,
        "count": len(reports),
        "reports": reports,
    })


def get_report_detail(report_id: str) -> Dict[str, Any]:
    """Return full report detail including REPORT.md, sanitized metrics.json, CSVs, and PNG list."""
    spec = _REPORT_SPEC_MAP.get(report_id)
    if spec is None:
        raise ReportNotFoundError("Unknown report_id: {}".format(report_id))

    report_dir = safe_resolve_under(REPORTS_ROOT, report_id)
    if not report_dir.is_dir():
        raise ReportNotFoundError("Report directory missing: {}".format(report_id))

    summary_obj = _build_report_summary(spec)
    md_path = report_dir / "REPORT.md"
    report_md = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    metrics = _read_metrics_json(report_dir)

    brief_md = None
    brief_path = report_dir / "FIELD_ADVISOR_BRIEF.md"
    if brief_path.is_file():
        brief_md = brief_path.read_text(encoding="utf-8")

    diagnosis_packet = None
    diag_path = report_dir / "diagnosis_packet.json"
    if diag_path.is_file():
        diagnosis_packet = sanitize_json_value(
            json.loads(diag_path.read_text(encoding="utf-8"))
        )

    if isinstance(metrics, dict):
        if brief_md is None:
            if isinstance(metrics.get("llm_advisor_brief"), str):
                brief_md = metrics.get("llm_advisor_brief")
            elif isinstance(_nested_get(metrics, "llm_advisor", "brief_md"), str):
                brief_md = _nested_get(metrics, "llm_advisor", "brief_md")
        if diagnosis_packet is None and isinstance(metrics.get("diagnosis_packet"), dict):
            diagnosis_packet = metrics.get("diagnosis_packet")

    detail = dict(summary_obj)
    detail["report_md"] = report_md
    detail["metrics"] = metrics
    detail["brief_md"] = brief_md
    detail["diagnosis_packet"] = diagnosis_packet

    return sanitize_json_value({
        "ok": True,
        "report": detail,
    })


def get_report_csv(report_id: str, filename: str, limit: Any = 500) -> Dict[str, Any]:
    """Safely read and return rows from a report CSV file."""
    spec = _REPORT_SPEC_MAP.get(report_id)
    if spec is None:
        raise ReportNotFoundError("Unknown report_id: {}".format(report_id))

    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise BadReportRequestError("Invalid CSV filename: {}".format(filename))
    if not filename.lower().endswith(".csv"):
        raise BadReportRequestError("Filename must have .csv extension: {}".format(filename))

    try:
        limit_int = int(limit) if limit is not None else 500
    except (TypeError, ValueError):
        raise BadReportRequestError("Invalid limit parameter: {}".format(limit))
    if isinstance(limit, bool) or limit_int < 1 or limit_int > 2000:
        raise BadReportRequestError("limit must be an integer between 1 and 2000")

    report_dir = safe_resolve_under(REPORTS_ROOT, report_id)
    try:
        csv_path = safe_resolve_under(report_dir, filename)
    except PathSafetyError as exc:
        raise BadReportRequestError(str(exc))

    if not csv_path.is_file():
        raise ReportNotFoundError("CSV file not found: {}/{}".format(report_id, filename))

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        columns = next(reader, [])
        rows = []  # type: List[List[str]]
        total_rows = 0
        for row in reader:
            total_rows += 1
            if len(rows) < limit_int:
                rows.append(row)

    return sanitize_json_value({
        "ok": True,
        "report_id": report_id,
        "filename": filename,
        "columns": columns,
        "rows": rows,
        "total_rows": total_rows,
        "truncated": total_rows > len(rows),
        "limit": limit_int,
    })


def resolve_report_plot(report_id: str, filename: str) -> Path:
    """Safely resolve a PNG plot path under reports/<report_id>/plots/."""
    spec = _REPORT_SPEC_MAP.get(report_id)
    if spec is None:
        raise ReportNotFoundError("Unknown report_id: {}".format(report_id))

    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise BadReportRequestError("Invalid plot filename: {}".format(filename))
    if not filename.lower().endswith(".png"):
        raise BadReportRequestError("Plot filename must end with .png: {}".format(filename))

    plots_dir = safe_resolve_under(REPORTS_ROOT, "{}/plots".format(report_id))
    try:
        plot_path = safe_resolve_under(plots_dir, filename)
    except PathSafetyError as exc:
        raise BadReportRequestError(str(exc))

    if not plot_path.is_file():
        raise ReportNotFoundError("Plot file not found: {}/plots/{}".format(report_id, filename))
    return plot_path


def compare_reports(report_ids: Any) -> Dict[str, Any]:
    """Compare selected reports side-by-side with deduplication and KPI matrix."""
    if not isinstance(report_ids, list) or len(report_ids) == 0:
        raise InputValidationError("report_ids must be a non-empty list of report IDs")

    deduped = []  # type: List[str]
    seen = set()
    for raw_id in report_ids:
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise InputValidationError("Each entry in report_ids must be a non-empty string")
        rid = raw_id.strip()
        if rid not in seen:
            seen.add(rid)
            deduped.append(rid)

    for rid in deduped:
        if rid not in _REPORT_SPEC_MAP:
            raise ReportNotFoundError("Unknown report_id in compare: {}".format(rid))

    if len(deduped) < 2:
        raise InputValidationError(
            "At least 2 unique valid report_ids are required for comparison"
        )

    items = []  # type: List[Dict[str, Any]]
    matrix_rows = []  # type: List[List[Any]]
    for rid in deduped:
        summary_obj = _build_report_summary(_REPORT_SPEC_MAP[rid])
        kpis = summary_obj["normalized_kpis"]
        items.append({
            "id": summary_obj["id"],
            "title": summary_obj["title"],
            "phase": summary_obj["phase"],
            "is_protected": summary_obj["is_protected"],
            "normalized_kpis": kpis,
            "highlights": summary_obj["highlights"],
            "plots": summary_obj["plots"],
        })
        matrix_rows.append([
            summary_obj["id"],
            summary_obj["title"],
            summary_obj["phase"],
            kpis.get("primary_npv_musd"),
            kpis.get("fopr_rmse_m3d"),
            kpis.get("fwpr_rmse_m3d"),
            kpis.get("fwct_rmse"),
            kpis.get("max_fwct_early"),
            kpis.get("wall_time_s"),
            kpis.get("speedup"),
            kpis.get("core_hashes_ok"),
            summary_obj["is_protected"],
        ])

    return sanitize_json_value({
        "ok": True,
        "report_ids": deduped,
        "items": items,
        "reports": items,
        "kpi_matrix": {
            "columns": list(COMPARE_COLUMNS),
            "rows": matrix_rows,
        },
    })
