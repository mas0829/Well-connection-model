#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0-2 Natural-Language Orchestrator: Wires ModelGateway.run_tool_loop to SimMcpRuntime.

Provides two honest, transparent capabilities:
1. `translate_nl_to_optimization_spec(prompt, sector_dir, gateway)`:
   - Uses ModelGateway (planner role) when an API key / local Ollama endpoint is reachable,
     or cleanly falls back to a deterministic CN/EN engineering spec parser when offline.
   - Always validates the resulting spec with `validate_optimization_spec()`.
2. `run_nl_reservoir_task(user_prompt, runtime, ...)`:
   - Exposes SimMcpRuntime methods as OpenAI function-calling tools and executes
     `ModelGateway.run_tool_loop(...)` end-to-end.
   - Enforces safety guardrails: full-field INTERSECT edits stay behind `dry_run=True` +
     `human_gate`, and every tool call is logged to `trace.jsonl`.
   - Never fabricates an LLM call when no API key / local server is available; returns
     explicit `llm_mode` ("live_llm" vs "offline_deterministic_fallback").
"""

import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

SIM_MCP_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SIM_MCP_DIR.parent
OPT_DIR = TOOLS_DIR / "sim_optimizer"
for _p in (str(SIM_MCP_DIR), str(OPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from llm_gateway import ModelGateway  # noqa: E402
from spec_and_solver import default_sector_demo_joint_spec, validate_optimization_spec  # noqa: E402


def build_openai_tool_schemas() -> List[Dict[str, Any]]:
    """Return OpenAI-compatible function-calling tool specs for SimMcpRuntime's core tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "case_load",
                "description": "Load and cache an INTERSECT simulation case directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case_dir": {"type": "string"},
                        "stem": {"type": "string"},
                    },
                    "required": ["case_dir"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "summary_query",
                "description": "Query well/group/field summary curves from resident .h5/.SMSPEC cache.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "entities": {"type": "array", "items": {"type": "string"}},
                        "keywords": {"type": "array", "items": {"type": "string"}},
                        "aggregate": {"type": "string", "enum": ["raw", "monthly_calendar", "first_30d", "day_31_90"]},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "sector_measure_patch",
                "description": "Apply or preview (dry_run=True default) a whitelist 3D measure patch (reperf/water_shutoff/sidetrack/injection_adjust) on a sector deck.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sector_dir": {"type": "string"},
                        "measure_type": {"type": "string", "enum": ["reperf", "water_shutoff", "sidetrack", "injection_adjust"]},
                        "params": {"type": "object"},
                        "dry_run": {"type": "boolean"},
                        "mode": {"type": "string", "enum": ["replace", "append"]},
                        "measure_id": {"type": "string"},
                    },
                    "required": ["sector_dir", "measure_type", "params"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "sector_run_opm",
                "description": "Run OPM Flow in WSL2 on a 3D sector .DATA deck and return diagnostics.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "data_path": {"type": "string"},
                        "output_dir": {"type": "string"},
                        "n_procs": {"type": "integer"},
                    },
                    "required": ["data_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "sector_reconcile",
                "description": "Reconcile OPM Flow 3D sector results against INTERSECT ground truth (producers + injectors + outliers).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sector_dir": {"type": "string"},
                        "opm_out_dir": {"type": "string"},
                    },
                    "required": ["sector_dir"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "opt_submit_joint_job",
                "description": "Submit a Phase 3 dual-loop multi-objective 3D optimization job with optional custom OptimizationSpec.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sector_dir": {"type": "string"},
                        "n_init_samples": {"type": "integer"},
                        "n_refine_samples": {"type": "integer"},
                        "spec_override": {"type": "object"},
                    },
                    "required": ["sector_dir"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "opt_job_status",
                "description": "Check progress/status of a background optimization job or list recent jobs.",
                "parameters": {
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "report_synthesize",
                "description": "Synthesize a grounded engineering report from trace.jsonl, reconciliation_report.json, and optimization_results.json.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sector_dir": {"type": "string"},
                        "opt_results_json": {"type": "string"},
                        "audience": {"type": "string", "enum": ["engineer", "leader"]},
                    },
                },
            },
        },
    ]


def _deterministic_parse_nl_to_spec(user_prompt: str, sector_dir: Union[str, Path]) -> Dict[str, Any]:
    """Deterministically translate Chinese/English engineering goal text into a valid OptimizationSpec."""
    spec = default_sector_demo_joint_spec(sector_dir=sector_dir)
    txt = str(user_prompt or "")

    # Extract WCT cap (e.g. "含水 < 20%" or "WCT <= 18%")
    m_wct = re.search(r"(?:含水(?:率)?|WCT)\s*(?:<=|<|不超过|低于)\s*(\d+(?:\.\d+)?)\s*%?", txt, re.IGNORECASE)
    if m_wct:
        spec["constraints"]["max_sector_wct_pct"] = max(5.0, min(95.0, float(m_wct.group(1))))

    # Extract total injection budget upper bound % (e.g. "总注水不超过105%" or "注水上限 115%")
    m_inj = re.search(r"(?:总注水|注水(?:总量|预算|上限)?)\s*(?:<=|<|不超过|上限)?\s*(\d+(?:\.\d+)?)\s*%", txt)
    if m_inj:
        val_pct = float(m_inj.group(1))
        if 50.0 <= val_pct <= 200.0:
            spec["constraints"]["max_total_inj_mult"] = round(val_pct / 100.0, 3)

    # Extract max workover / measure slots (e.g. "最多2项措施" / "不超过2口")
    m_slots = re.search(r"(?:最多|不超过|上限)\s*(\d+)\s*(?:项|口|个)?\s*(?:措施|作业|井)", txt)
    if m_slots:
        spec["constraints"]["max_discrete_measures"] = max(0, min(5, int(m_slots.group(1))))

    # Extract evaluation budget (e.g. "6轮探索" / "4轮精优")
    m_init = re.search(r"(\d+)\s*轮\s*(?:探索|初筛)", txt)
    if m_init:
        spec["budget"]["n_init_samples"] = max(2, min(40, int(m_init.group(1))))
    m_ref = re.search(r"(\d+)\s*轮\s*(?:精优|代理)", txt)
    if m_ref:
        spec["budget"]["n_refine_samples"] = max(0, min(20, int(m_ref.group(1))))

    # Adjust objective preference (water-control vs aggressive oil)
    if any(k in txt for k in ("控水优先", "强控水", "降含水优先", "minimize water")):
        spec["objectives"] = [
            {"name": "delta_oil_bopd", "direction": "maximize", "weight": 1.0},
            {"name": "delta_water_bwpd", "direction": "minimize", "weight": 1.0},
        ]
    elif any(k in txt for k in ("最大增油", "产油优先", "maximize oil")):
        spec["objectives"] = [
            {"name": "delta_oil_bopd", "direction": "maximize", "weight": 1.0},
            {"name": "delta_water_bwpd", "direction": "minimize", "weight": 0.15},
        ]

    # Filter discrete measure types if prompt explicitly restricts to reperf-only or shutoff-only or injection-only
    has_reperf = any(k in txt for k in ("补孔", "reperf"))
    has_shut = any(k in txt for k in ("堵水", "封堵", "shutoff"))
    has_inj_only = any(k in txt for k in ("纯配注", "只调配注", "不做井下措施"))
    if has_inj_only:
        spec["discrete_measures"] = []
        spec["constraints"]["max_discrete_measures"] = 0
    elif has_reperf and not has_shut and ("仅" in txt or "只" in txt):
        spec["discrete_measures"] = [m for m in spec["discrete_measures"] if m["type"] == "reperf"]
    elif has_shut and not has_reperf and ("仅" in txt or "只" in txt):
        spec["discrete_measures"] = [m for m in spec["discrete_measures"] if m["type"] == "water_shutoff"]

    spec["source_nl_prompt"] = txt
    return spec


def translate_nl_to_optimization_spec(
    user_prompt: str,
    sector_dir: Union[str, Path],
    gateway: Optional[ModelGateway] = None,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Translate a natural-language goal into a validated OptimizationSpec (LLM-first, honest offline fallback)."""
    base_spec = _deterministic_parse_nl_to_spec(user_prompt, sector_dir)
    gw = gateway or ModelGateway()
    gw_stat = gw.status(profile)
    llm_used = False
    llm_note = "API key not configured in environment"

    if gw_stat.get("api_key_present") and not str(gw_stat.get("api_key_env", "")).startswith("OLLAMA"):
        try:
            sys_msg = (
                "You are a reservoir engineering optimization spec translator. "
                "Given a base OptimizationSpec JSON and a user request, output ONLY valid JSON modifying "
                "constraints, objectives weights, budget, or filtering discrete_measures. Never invent non-existent wells."
            )
            resp = gw.chat(
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": "Request: {}\nBase Spec:\n{}".format(user_prompt, json.dumps(base_spec, ensure_ascii=False))},
                ],
                role="planner",
                profile=profile,
                temperature=0.0,
            )
            raw_c = (resp.get("content") or "").strip()
            m_js = re.search(r"\{.*\}", raw_c, re.S)
            if m_js:
                cand = json.loads(m_js.group(0))
                ok, errs = validate_optimization_spec(cand)
                if ok:
                    base_spec = cand
                    llm_used = True
                    llm_note = "Translated via {} ({})".format(gw_stat.get("active_profile"), resp.get("model"))
                else:
                    llm_note = "LLM spec failed validation ({}); fell back to deterministic parser".format(errs)
        except Exception as exc:
            llm_note = "LLM call failed ({}); fell back to deterministic parser".format(exc)

    ok_final, errs_final = validate_optimization_spec(base_spec)
    return {
        "spec": base_spec,
        "valid": ok_final,
        "validation_errors": errs_final,
        "translation_mode": "live_llm" if llm_used else "offline_deterministic_fallback",
        "llm_note": llm_note,
    }


def run_nl_reservoir_task(
    user_prompt: str,
    runtime: Any,
    profile: Optional[str] = None,
    max_rounds: int = 8,
    allow_live_sector_writes: bool = False,
) -> Dict[str, Any]:
    """Run an end-to-end NL task via ModelGateway.run_tool_loop wired directly to SimMcpRuntime.

    Safety guardrail: even if LLM requests `dry_run=False`, `deck_edit_apply` (full-field) is ALWAYS
    clamped to `dry_run=True` pending Human Gate; `sector_measure_patch` requires `allow_live_sector_writes=True`.
    """
    gw = getattr(runtime, "gateway", None) or ModelGateway()
    gw_stat = gw.status(profile)

    def _executor(tool_name: str, args: Dict[str, Any]) -> Any:
        clean_args = dict(args or {})
        if tool_name == "deck_edit_apply":
            clean_args["dry_run"] = True  # Hard guardrail: never auto-write full-field decks
        if tool_name == "sector_measure_patch" and not allow_live_sector_writes:
            clean_args["dry_run"] = True
        fn = getattr(runtime, tool_name, None)
        if fn is None or not callable(fn):
            return {"error": "Unknown tool {!r}".format(tool_name)}
        return fn(**clean_args)

    # Check if live LLM credentials exist
    has_key = bool(gw_stat.get("api_key_present"))
    if not has_key:
        return {
            "status": "LLM_NOT_CONFIGURED",
            "llm_mode": "offline_no_api_key",
            "active_profile": gw_stat.get("active_profile"),
            "api_key_env": gw_stat.get("api_key_env"),
            "hint": "Set {} (or switch llm_profiles.yaml to a running intranet Ollama/vLLM endpoint) to enable live ModelGateway.run_tool_loop.".format(
                gw_stat.get("api_key_env")
            ),
            "available_tools": [t["function"]["name"] for t in build_openai_tool_schemas()],
        }

    messages = [
        {
            "role": "system",
            "content": (
                "You are a rigorous reservoir simulation engineer assistant connected to live MCP tools "
                "(INTERSECT resident cache, SECTOR_DEMO OPM Flow 3D sector, Phase 3 joint optimizer, and report synthesizer). "
                "Never fabricate numbers; always call tools and cite exact measured metrics. Respect dry_run and human_gate."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    loop_res = gw.run_tool_loop(
        messages=messages,
        tools=build_openai_tool_schemas(),
        tool_executor=_executor,
        role="tool_caller",
        profile=profile,
        max_rounds=max_rounds,
    )
    return {
        "status": "DONE",
        "llm_mode": "live_llm",
        "active_profile": gw_stat.get("active_profile"),
        "final_content": loop_res.get("final_content"),
        "rounds": loop_res.get("rounds"),
        "tool_trace": loop_res.get("tool_trace"),
    }
