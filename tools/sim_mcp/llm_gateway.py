#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified OpenAI-Compatible Model Gateway (DeepSeek API / Ollama / vLLM).

Never stores API keys on disk or logs secrets. Reads endpoints & role models
from llm_profiles.yaml and supports role-based model routing (planner, tool_caller,
reporter) plus OpenAI tool-calling loops against local tool registries or MCP tools.
"""

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

try:
    from openai import OpenAI  # type: ignore
except ImportError:
    OpenAI = None


DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "llm_profiles.yaml"

PROFILE_ALIASES = {
    "deepseek": "deepseek_api",
    "deepseek_api": "deepseek_api",
    "ollama": "intranet_ollama",
    "intranet_ollama": "intranet_ollama",
    "vllm": "intranet_vllm",
    "intranet_vllm": "intranet_vllm",
    "openai": "custom_openai",
    "custom_openai": "custom_openai",
}


def load_local_dotenv(override: bool = False) -> List[str]:
    """Safely load KEY=VALUE pairs from tools/sim_mcp/.env (and tools/.env) without logging secrets."""
    sim_dir = Path(__file__).resolve().parent
    candidates = [sim_dir / ".env", sim_dir.parent / ".env"]
    loaded_files: List[str] = []
    for fp in candidates:
        if not fp.is_file():
            continue
        try:
            text = fp.read_text(encoding="utf-8")
        except Exception:
            continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if not k:
                continue
            if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
                v = v[1:-1]
            if not v or v.startswith("sk-your-") or v == "YOUR_API_KEY":
                continue
            if override or not os.environ.get(k):
                os.environ[k] = v
        loaded_files.append(str(fp))
    return loaded_files


class ModelGateway:
    """OpenAI-compatible LLM client router supporting DeepSeek and intranet models."""

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        active_profile: Optional[str] = None,
    ) -> None:
        load_local_dotenv(override=False)
        self.config_path = Path(config_path) if config_path else DEFAULT_PROFILES_PATH
        self.config = self._load_config(self.config_path)
        raw_p = active_profile or os.environ.get("SIM_MCP_LLM_PROFILE") or self.config.get("default_profile", "deepseek_api")
        self.active_profile = PROFILE_ALIASES.get(str(raw_p).strip().lower(), raw_p)

    @staticmethod
    def _load_config(path: Path) -> Dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError("LLM profiles YAML not found: {}".format(path))
        text = path.read_text(encoding="utf-8")
        if yaml is not None:
            return yaml.safe_load(text) or {}
        # Minimal fallback JSON if PyYAML is absent in a restricted env
        return json.loads(text)

    def list_profiles(self) -> List[str]:
        return sorted((self.config.get("profiles") or {}).keys())

    def resolve_profile(self, profile: Optional[str] = None) -> Dict[str, Any]:
        raw_p = profile or self.active_profile
        pname = PROFILE_ALIASES.get(str(raw_p).strip().lower(), raw_p)
        profiles = self.config.get("profiles") or {}
        if pname not in profiles:
            raise KeyError("Unknown LLM profile {!r}; available={}".format(pname, sorted(profiles.keys())))
        cfg = dict(profiles[pname])
        base_url = cfg.get("base_url")
        if cfg.get("base_url_env") and os.environ.get(cfg["base_url_env"]):
            base_url = os.environ[cfg["base_url_env"]]
        api_key_env = cfg.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.environ.get(api_key_env) or cfg.get("dummy_api_key")
        return {
            "profile": pname,
            "provider": cfg.get("provider", "openai_compatible"),
            "base_url": base_url,
            "api_key_env": api_key_env,
            "api_key_configured": bool(os.environ.get(api_key_env)),
            "has_usable_key": bool(api_key),
            "timeout_sec": float(cfg.get("timeout_sec", 120)),
            "models": dict(cfg.get("models") or {}),
            "_api_key": api_key,
        }

    def status(self, profile: Optional[str] = None) -> Dict[str, Any]:
        profiles_out: Dict[str, Any] = {}
        for pname in self.list_profiles():
            r = self.resolve_profile(pname)
            profiles_out[pname] = {
                "base_url": r["base_url"],
                "api_key_env": r["api_key_env"],
                "api_key_configured": r["api_key_configured"],
                "has_usable_key": r["has_usable_key"],
                "models": r["models"],
            }
        active = profile or self.active_profile
        return {
            "active_profile": active,
            "openai_sdk_available": OpenAI is not None,
            "config_path": str(self.config_path),
            "profiles": profiles_out,
        }

    def build_client(self, profile: Optional[str] = None) -> Any:
        if OpenAI is None:
            raise RuntimeError("openai package is not installed in the current Python environment")
        res = self.resolve_profile(profile)
        api_key = res["_api_key"]
        if not api_key:
            raise RuntimeError(
                "Missing API key environment variable {!r} for profile {!r}".format(
                    res["api_key_env"], res["profile"]
                )
            )
        return OpenAI(api_key=api_key, base_url=res["base_url"], timeout=res["timeout_sec"])

    def model_for_role(self, role: str = "tool_caller", profile: Optional[str] = None) -> str:
        res = self.resolve_profile(profile)
        models = res["models"]
        return models.get(role) or models.get("tool_caller") or next(iter(models.values()))

    def chat(
        self,
        messages: List[Dict[str, Any]],
        role: str = "tool_caller",
        profile: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
        client_override: Optional[Any] = None,
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        client = client_override or self.build_client(profile)
        model = str(model_override).strip() if model_override else self.model_for_role(role=role, profile=profile)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        tool_calls_out = []
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tool_calls_out.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                )
        return {
            "profile": profile or self.active_profile,
            "model": model,
            "content": msg.content or "",
            "tool_calls": tool_calls_out,
            "usage": resp.usage.model_dump() if getattr(resp, "usage", None) and hasattr(resp.usage, "model_dump") else None,
        }

    def run_tool_loop(
        self,
        user_prompt: str,
        tool_schemas: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Any],
        system_prompt: Optional[str] = None,
        role: str = "tool_caller",
        profile: Optional[str] = None,
        max_rounds: int = 8,
        client_override: Optional[Any] = None,
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a bounded multi-turn OpenAI/DeepSeek tool-calling loop."""
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        trace_steps: List[Dict[str, Any]] = []
        final_content = ""
        model_used = str(model_override).strip() if model_override else self.model_for_role(role=role, profile=profile)

        for rnd in range(1, max_rounds + 1):
            reply = self.chat(
                messages=messages,
                role=role,
                profile=profile,
                tools=tool_schemas,
                client_override=client_override,
                model_override=model_override,
            )
            model_used = reply["model"]
            tcs = reply["tool_calls"]
            if not tcs:
                final_content = reply["content"]
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": reply["content"] or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]},
                        }
                        for tc in tcs
                    ],
                }
            )
            for tc in tcs:
                args = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
                res = tool_executor(tc["name"], args)
                trace_steps.append({"round": rnd, "tool": tc["name"], "args": args})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(res, ensure_ascii=False, default=str),
                    }
                )
        else:
            final_content = "[Reached max_rounds={} before final answer]".format(max_rounds)

        return {
            "profile": profile or self.active_profile,
            "model": model_used,
            "rounds": len(trace_steps),
            "tool_calls_executed": trace_steps,
            "answer": final_content,
        }
