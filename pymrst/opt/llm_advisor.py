"""Residual anomaly detection radar and 3-tier LLM waterflood advisor.

Implements Phase 3 item (2) field intelligence & LLM integration:
1. ``detect_residual_anomalies``: Standardized residual & epistemic-uncertainty
   anomaly detector identifying sustained water channeling breakthroughs,
   wellbore skin damage/plugging, or unmodeled production surges.
2. ``ReservoirDiagnosisPacket`` & ``build_diagnosis_packet``: Structured JSON
   evidence packet combining physics metrics, channeling/split factors, Hybrid
   accuracy/uncertainty, anomaly alerts, and control recommendations.
3. ``build_llm_prompt``, ``generate_offline_chinese_brief``, & ``query_llm_advisor``:
   3-tier decoupled LLM interface supporting deterministic zero-hallucination
   Chinese offline briefing, custom callable ``llm_fn``, or OpenAI/Volcengine
   Ark-compatible HTTP endpoints via stdlib ``urllib.request``.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymrst.opt.hybrid_residual import WellTrajectoryData
from pymrst.units import barsa, day

ArrayLike = Any


def _contiguous_runs(mask: np.ndarray, min_len: int) -> List[Tuple[int, int]]:
    """Find contiguous ``True`` intervals ``(start, end_inclusive)`` of length >= ``min_len``."""
    runs: List[Tuple[int, int]] = []
    n = int(mask.size)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if (j - i + 1) >= int(min_len):
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def _classify_severity(peak_abs_z: float) -> str:
    if peak_abs_z >= 5.0:
        return "HIGH"
    if peak_abs_z >= 3.5:
        return "MEDIUM"
    return "LOW"


def detect_residual_anomalies(
    obs_data: WellTrajectoryData,
    hybrid_pred: Dict[str, Any],
    *,
    z_threshold: float = 3.0,
    min_consecutive: int = 2,
    rolling_window: int = 1,
    noise_floor_qo: float = 8.0,
    noise_floor_qw: float = 10.0,
    noise_floor_bhp: float = 2.5,
    noise_floor_wct: float = 0.05,
) -> Dict[str, Any]:
    """Detect sustained residual anomalies per well using epistemic + noise scaling."""
    t_days = np.asarray(hybrid_pred["t_days"], dtype=np.float64).ravel()
    n_steps = int(t_days.size)
    prod = obs_data.prod_indices
    inj = obs_data.inj_indices
    n_prod = int(prod.size)
    n_inj = int(inj.size)

    p_stat = obs_data.status[:, prod]
    i_stat = obs_data.status[:, inj]

    qo_obs = -obs_data.qOs[:, prod] * day
    qw_obs = -obs_data.qWs[:, prod] * day
    bhp_obs = obs_data.bhp[:, inj] / barsa

    qo_hat = np.asarray(hybrid_pred["qO_prod_m3d"], dtype=np.float64)
    qw_hat = np.asarray(hybrid_pred["qW_prod_m3d"], dtype=np.float64)
    bhp_hat = np.asarray(hybrid_pred["bhp_inj_bar"], dtype=np.float64)

    qo_std = np.asarray(hybrid_pred.get("qO_std", np.zeros_like(qo_hat)), dtype=np.float64)
    qw_std = np.asarray(hybrid_pred.get("qW_std", np.zeros_like(qw_hat)), dtype=np.float64)
    bhp_std = np.asarray(hybrid_pred.get("bhp_std", np.zeros_like(bhp_hat)), dtype=np.float64)

    res_qo = qo_obs - qo_hat
    res_qw = qw_obs - qw_hat
    res_bhp = bhp_obs - bhp_hat

    sig_qo = np.sqrt(float(noise_floor_qo) ** 2 + qo_std ** 2)
    sig_qw = np.sqrt(float(noise_floor_qw) ** 2 + qw_std ** 2)
    sig_bhp = np.sqrt(float(noise_floor_bhp) ** 2 + bhp_std ** 2)

    z_qo = np.where(p_stat & np.isfinite(res_qo), res_qo / sig_qo, 0.0)
    z_qw = np.where(p_stat & np.isfinite(res_qw), res_qw / sig_qw, 0.0)
    z_bhp = np.where(i_stat & np.isfinite(res_bhp), res_bhp / sig_bhp, 0.0)

    # Producer water-cut residual z-score
    liq_obs = np.maximum(qo_obs, 0.0) + np.maximum(qw_obs, 0.0)
    liq_hat = np.maximum(qo_hat, 0.0) + np.maximum(qw_hat, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        wct_obs = np.where(liq_obs > 1.0, np.maximum(qw_obs, 0.0) / liq_obs, 0.0)
        wct_hat = np.where(liq_hat > 1.0, np.maximum(qw_hat, 0.0) / liq_hat, 0.0)
    valid_wct = p_stat & np.isfinite(wct_obs) & (liq_obs > 5.0)
    z_wct = np.where(valid_wct, (wct_obs - wct_hat) / float(noise_floor_wct), 0.0)

    rw = max(1, int(rolling_window))
    if rw > 1:
        kernel = np.ones(rw, dtype=np.float64) / float(rw)
        for j in range(n_prod):
            z_qo[:, j] = np.convolve(z_qo[:, j], kernel, mode="same")
            z_qw[:, j] = np.convolve(z_qw[:, j], kernel, mode="same")
            z_wct[:, j] = np.convolve(z_wct[:, j], kernel, mode="same")
        for k in range(n_inj):
            z_bhp[:, k] = np.convolve(z_bhp[:, k], kernel, mode="same")

    alerts: List[Dict[str, Any]] = []
    thr = float(z_threshold)

    for loc_p, w_idx in enumerate(prod):
        wname = obs_data.well_names[int(w_idx)]
        comb_z = np.maximum.reduce(
            [np.abs(z_qo[:, loc_p]), np.abs(z_qw[:, loc_p]), np.abs(z_wct[:, loc_p])]
        )
        mask = comb_z >= thr
        for s0, s1 in _contiguous_runs(mask, min_consecutive):
            sl = slice(s0, s1 + 1)
            mean_z_qw = float(np.mean(z_qw[sl, loc_p]))
            mean_z_qo = float(np.mean(z_qo[sl, loc_p]))
            mean_z_wct = float(np.mean(z_wct[sl, loc_p]))
            peak_z = float(np.max(comb_z[sl]))

            if mean_z_qw >= 2.0 or mean_z_wct >= 2.0:
                cause = "water_channeling_breakthrough"
                channel = "qW / WCT"
                signed_res = float(np.mean(res_qw[sl, loc_p]))
                unit = "m3/d"
            elif mean_z_qo <= -2.0 or mean_z_qw <= -2.0:
                cause = "wellbore_skin_damage_or_plugging"
                channel = "qO / qW"
                signed_res = float(np.mean(res_qo[sl, loc_p]))
                unit = "m3/d"
            elif mean_z_qo >= 2.0:
                cause = "production_surge_or_stimulation"
                channel = "qO"
                signed_res = float(np.mean(res_qo[sl, loc_p]))
                unit = "m3/d"
            else:
                cause = "unmodeled_reservoir_drift"
                channel = "qO / qW"
                signed_res = float(np.mean(res_qo[sl, loc_p]))
                unit = "m3/d"

            alerts.append(
                {
                    "well": wname,
                    "well_role": "producer",
                    "channel": channel,
                    "start_step": int(s0),
                    "end_step": int(s1),
                    "start_day": float(t_days[s0]),
                    "end_day": float(t_days[s1]),
                    "peak_abs_z": peak_z,
                    "mean_residual": signed_res,
                    "unit": unit,
                    "root_cause": cause,
                    "severity": _classify_severity(peak_z),
                }
            )

    for loc_i, w_idx in enumerate(inj):
        wname = obs_data.well_names[int(w_idx)]
        abs_zb = np.abs(z_bhp[:, loc_i])
        mask = abs_zb >= thr
        for s0, s1 in _contiguous_runs(mask, min_consecutive):
            sl = slice(s0, s1 + 1)
            mean_zb = float(np.mean(z_bhp[sl, loc_i]))
            peak_z = float(np.max(abs_zb[sl]))
            cause = (
                "wellbore_skin_damage_or_plugging"
                if mean_zb > 0.0
                else "injectivity_enhancement_or_fracture"
            )
            alerts.append(
                {
                    "well": wname,
                    "well_role": "injector",
                    "channel": "BHP",
                    "start_step": int(s0),
                    "end_step": int(s1),
                    "start_day": float(t_days[s0]),
                    "end_day": float(t_days[s1]),
                    "peak_abs_z": peak_z,
                    "mean_residual": float(np.mean(res_bhp[sl, loc_i])),
                    "unit": "bar",
                    "root_cause": cause,
                    "severity": _classify_severity(peak_z),
                }
            )

    alerts.sort(key=lambda a: (-float(a["peak_abs_z"]), int(a["start_step"]), str(a["well"])))
    flagged_wells = sorted(set(str(a["well"]) for a in alerts))
    high_cnt = sum(1 for a in alerts if a["severity"] == "HIGH")

    return {
        "alerts": alerts,
        "z_scores": {
            "qO_prod": z_qo,
            "qW_prod": z_qw,
            "wct_prod": z_wct,
            "bhp_inj": z_bhp,
        },
        "residuals": {
            "qO_prod_m3d": res_qo,
            "qW_prod_m3d": res_qw,
            "bhp_inj_bar": res_bhp,
        },
        "summary": {
            "n_steps": n_steps,
            "n_alerts": len(alerts),
            "high_severity_count": int(high_cnt),
            "flagged_wells": flagged_wells,
        },
    }


@dataclass
class ReservoirDiagnosisPacket:
    """Structured evidence packet for deterministic briefing and LLM advisory."""

    field_name: str
    horizon_days: float
    field_metrics: Dict[str, Any] = field(default_factory=dict)
    hybrid_accuracy: Dict[str, Any] = field(default_factory=dict)
    channeling_highlights: List[Dict[str, Any]] = field(default_factory=list)
    anomaly_report: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        alerts = list(self.anomaly_report.get("alerts", []))
        anom_summary = dict(self.anomaly_report.get("summary", {}))
        return {
            "field_name": str(self.field_name),
            "horizon_days": float(self.horizon_days),
            "field_metrics": dict(self.field_metrics),
            "hybrid_accuracy": dict(self.hybrid_accuracy),
            "channeling_highlights": list(self.channeling_highlights),
            "anomaly_summary": anom_summary,
            "anomaly_alerts": alerts,
            "recommendations": list(self.recommendations),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=int(indent), ensure_ascii=False)


def build_diagnosis_packet(
    *,
    field_name: str = "Egg Model",
    horizon_days: float = 3600.0,
    field_metrics: Optional[Dict[str, Any]] = None,
    hybrid_accuracy: Optional[Dict[str, Any]] = None,
    channeling_highlights: Optional[Sequence[Dict[str, Any]]] = None,
    anomaly_report: Optional[Dict[str, Any]] = None,
    recommendations: Optional[Sequence[str]] = None,
) -> ReservoirDiagnosisPacket:
    """Assemble a sanitized, JSON-serializable :class:`ReservoirDiagnosisPacket`."""
    anom_clean = {} if anomaly_report is None else {
        "summary": dict(anomaly_report.get("summary", {})),
        "alerts": list(anomaly_report.get("alerts", [])),
    }
    return ReservoirDiagnosisPacket(
        field_name=str(field_name),
        horizon_days=float(horizon_days),
        field_metrics={} if field_metrics is None else dict(field_metrics),
        hybrid_accuracy={} if hybrid_accuracy is None else dict(hybrid_accuracy),
        channeling_highlights=[] if channeling_highlights is None else list(channeling_highlights),
        anomaly_report=anom_clean,
        recommendations=[] if recommendations is None else [str(r) for r in recommendations],
    )


def build_llm_prompt(
    packet: ReservoirDiagnosisPacket,
    *,
    focus: str = "综合注水诊断、水窜风险评估与配注/措施建议",
) -> Tuple[str, str]:
    """Generate grounded ``(system_prompt, user_prompt)`` for LLM consumption."""
    system_prompt = (
        "你是一位资深油藏工程与智能注水开发专家。"
        "请严格基于用户提供的 JSON 结构化证据包进行诊断与决策建议，"
        "严禁编造 JSON 中未出现的数据、井名、通道编号或数值结果。"
        "输出使用清晰简洁的中文分条呈现，突出水窜诊断、残差异常根因与可落地的注采调整措施。"
    )
    user_prompt = (
        f"分析重点：{focus}\n\n"
        "以下为经物理-AI 混合代理（Hybrid GPSNet + 神经残差）与伴随诊断生成的结构化现场证据包：\n"
        f"```json\n{packet.to_json(indent=2)}\n```\n"
        "请输出：1) 全场开发与代理可信度结论；2) 重点异常井段诊断与物理成因；3) 优先可执行的配注/调剖/酸化/转注建议。"
    )
    return system_prompt, user_prompt


_ROOT_CAUSE_ZH = {
    "water_channeling_breakthrough": "高渗通道突发水窜 / 含水激增",
    "wellbore_skin_damage_or_plugging": "井筒堵塞 / 近井表皮污染伤害",
    "production_surge_or_stimulation": "产油异常抬升 / 储层导流改善",
    "injectivity_enhancement_or_fracture": "注入压力骤降 / 疑似微裂缝开启",
    "unmodeled_reservoir_drift": "非物理模型假设漂移异常",
}


def generate_offline_chinese_brief(packet: ReservoirDiagnosisPacket) -> str:
    """Deterministically generate a zero-hallucination Chinese engineering brief."""
    d = packet.to_dict()
    fm = d["field_metrics"]
    ha = d["hybrid_accuracy"]
    ch = d["channeling_highlights"]
    alerts = d["anomaly_alerts"]
    recs = d["recommendations"]

    lines: List[str] = [
        f"# {d['field_name']} 矿场注水智能诊断与配注建议简报（{d['horizon_days']:.0f} 天）",
        "",
        "## 一、全场开发现状与混合代理可信度",
    ]
    if fm:
        parts = [f"`{k}` = **{v}**" for k, v in fm.items()]
        lines.append("- **核心生产与效益指标**：" + "，".join(parts))
    if ha:
        parts_h = [f"`{k}` = **{v}**" for k, v in ha.items()]
        lines.append("- **Hybrid GPSNet 代理盲测精度**：" + "，".join(parts_h))

    lines.extend(["", "## 二、主力连通与水窜通道诊断"])
    if ch:
        for item in ch:
            desc = "，".join(f"{k}={v}" for k, v in item.items())
            lines.append(f"- {desc}")
    else:
        lines.append("- 当前证据包未附带独立通道排序明细。")

    lines.extend(["", "## 三、残差异常雷达实时告警"])
    if alerts:
        lines.append(
            f"共检测到 **{len(alerts)}** 段持续性物理残差异常（其中高危 `{d['anomaly_summary'].get('high_severity_count', 0)}` 段）："
        )
        for a in alerts:
            cause_zh = _ROOT_CAUSE_ZH.get(str(a["root_cause"]), str(a["root_cause"]))
            lines.append(
                f"- **[{a['severity']}] {a['well']}**（{a['well_role']}，通道 `{a['channel']}`，"
                f"`{a['start_day']:.0f}–{a['end_day']:.0f} 天`）：峰值标准化残差 `|z| = {a['peak_abs_z']:.2f}`，"
                f"平均偏差 `{a['mean_residual']:+.2f} {a['unit']}` -> 判定成因：**{cause_zh}**。"
            )
    else:
        lines.append("- 全周期所有监控井实际运行轨迹与 Hybrid GPSNet 物理预测一致，**未触发持续异常告警**。")

    lines.extend(["", "## 四、可执行配注与措施建议"])
    if recs:
        for idx_r, r_txt in enumerate(recs, start=1):
            lines.append(f"{idx_r}. {r_txt}")
    else:
        if alerts:
            lines.append("1. 针对上述水窜告警井，优先压减强连通注水井配注并评估凝胶封堵调剖；")
            lines.append("2. 针对疑似表皮污染/注入压升告警井，建议实施酸化解堵恢复 `WI` 并重校 GPSNet 参数。")
        else:
            lines.append("1. 维持当前 Hybrid 伴随优化推荐配注格局，按既定周期开展在线监测。")

    return "\n".join(lines) + "\n"


def query_llm_advisor(
    packet: ReservoirDiagnosisPacket,
    *,
    llm_fn: Optional[Callable[[str, str], str]] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    focus: str = "综合注水诊断、水窜风险评估与配注/措施建议",
    timeout_s: float = 30.0,
    offline_only: bool = False,
) -> Dict[str, Any]:
    """Query LLM advisor via 3-tier fallback: custom callable -> OpenAI HTTP -> offline brief."""
    sys_prompt, usr_prompt = build_llm_prompt(packet, focus=focus)
    offline_brief = generate_offline_chinese_brief(packet)

    if offline_only:
        return {
            "mode": "offline_deterministic",
            "report_md": offline_brief,
            "system_prompt": sys_prompt,
            "user_prompt": usr_prompt,
            "error": None,
        }

    if llm_fn is not None:
        try:
            reply = str(llm_fn(sys_prompt, usr_prompt))
            return {
                "mode": "custom_callable",
                "report_md": reply,
                "system_prompt": sys_prompt,
                "user_prompt": usr_prompt,
                "error": None,
            }
        except Exception as exc:
            return {
                "mode": "offline_fallback",
                "report_md": offline_brief,
                "system_prompt": sys_prompt,
                "user_prompt": usr_prompt,
                "error": f"custom_callable_failed: {exc}",
            }

    if api_url and api_key and model:
        endpoint = str(api_url).rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = endpoint + "/chat/completions"
        payload = json.dumps(
            {
                "model": str(model),
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": usr_prompt},
                ],
                "temperature": 0.2,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str(body["choices"][0]["message"]["content"])
            return {
                "mode": "openai_compatible_http",
                "report_md": content,
                "system_prompt": sys_prompt,
                "user_prompt": usr_prompt,
                "error": None,
            }
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError, socket.timeout, OSError) as exc:
            return {
                "mode": "offline_fallback",
                "report_md": offline_brief,
                "system_prompt": sys_prompt,
                "user_prompt": usr_prompt,
                "error": f"http_request_failed: {exc}",
            }

    return {
        "mode": "offline_deterministic",
        "report_md": offline_brief,
        "system_prompt": sys_prompt,
        "user_prompt": usr_prompt,
        "error": None,
    }


__all__ = [
    "detect_residual_anomalies",
    "ReservoirDiagnosisPacket",
    "build_diagnosis_packet",
    "build_llm_prompt",
    "generate_offline_chinese_brief",
    "query_llm_advisor",
]
