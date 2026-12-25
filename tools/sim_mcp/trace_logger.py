#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structured Trace Ledger + Apple-Minimalist HTML/Markdown Audit Report Generator.

Cross-compatible with Python 3.7+ and 3.11+ (stdlib only).
Logs every MCP tool call, cache hit/miss, deck edit diff, and physics guardrail
check into `traces/<run_id>/trace.jsonl` and exports warm-white Apple-minimalist
HTML & Markdown audit reports.
"""

import datetime as dt
import hashlib
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


DEFAULT_TRACES_DIR = Path(__file__).resolve().parent / "traces"


def _hash_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]


class TraceLogger:
    """Append-only structured JSONL audit ledger for simulation & optimization runs."""

    def __init__(self, traces_dir: Optional[Union[str, Path]] = None, run_id: Optional[str] = None) -> None:
        self.traces_root = Path(traces_dir) if traces_dir else DEFAULT_TRACES_DIR
        self.traces_root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or "tr_{}".format(dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.run_dir = self.traces_root / self.run_id
        self.diffs_dir = self.run_dir / "diffs"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.diffs_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "trace.jsonl"
        self._step_counter = self._count_existing_steps()

    def _count_existing_steps(self) -> int:
        if not self.jsonl_path.is_file():
            return 0
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())

    def log_event(
        self,
        actor: str,
        params: Optional[Dict[str, Any]] = None,
        status: str = "OK",
        duration_ms: Optional[float] = None,
        cache_hit: Optional[bool] = None,
        diff_path: Optional[str] = None,
        physics_guardrail: Optional[Dict[str, Any]] = None,
        human_gate: Optional[Dict[str, Any]] = None,
        artifacts: Optional[List[str]] = None,
        model_used: Optional[str] = None,
        summary: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._step_counter += 1
        rec: Dict[str, Any] = {
            "trace_id": self.run_id,
            "step": self._step_counter,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "actor": actor,
            "status": status,
            "duration_ms": duration_ms,
            "cache_hit": cache_hit,
            "model_used": model_used,
            "inputs_hash": _hash_obj(params or {}),
            "params": params or {},
            "diff_path": diff_path,
            "physics_guardrail": physics_guardrail,
            "human_gate": human_gate,
            "artifacts": [a for a in (artifacts or []) if a],
            "summary": summary or "",
            "error": error,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec

    def record_human_gate(
        self,
        action: str,
        required: bool = True,
        status: str = "PENDING_ENGINEER_APPROVAL",
        approved_by: Optional[str] = None,
        note: Optional[str] = None,
        artifacts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Explicitly log a Human Gate checkpoint (Makker L3 §5.1 audit compliance)."""
        gate = {
            "required": bool(required),
            "status": status,
            "approved_by": approved_by,
            "approved_at": dt.datetime.now().isoformat(timespec="seconds") if approved_by else None,
            "note": note or "",
        }
        return self.log_event(
            actor="human_gate:{}".format(action),
            params={"action": action, "status": status},
            status="OK",
            human_gate=gate,
            artifacts=artifacts,
            summary="Human Gate [{}]: status={} by={}".format(action, status, approved_by or "PENDING"),
        )

    def read_events(self, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        target_dir = self.traces_root / run_id if run_id else self.run_dir
        jpath = target_dir / "trace.jsonl"
        if not jpath.is_file():
            return []
        events: List[Dict[str, Any]] = []
        with jpath.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if s:
                    events.append(json.loads(s))
        return events

    def status_summary(self, run_id: Optional[str] = None) -> Dict[str, Any]:
        rid = run_id or self.run_id
        events = self.read_events(rid)
        hits = sum(1 for e in events if e.get("cache_hit") is True)
        misses = sum(1 for e in events if e.get("cache_hit") is False)
        edits = sum(1 for e in events if "deck_edit" in str(e.get("actor", "")))
        errs = sum(1 for e in events if e.get("status") != "OK")
        phys_pass = 0
        phys_fail = 0
        hg_total = 0
        hg_pending = 0
        for e in events:
            pg = e.get("physics_guardrail")
            if isinstance(pg, dict) and "passed" in pg:
                if pg["passed"]:
                    phys_pass += 1
                else:
                    phys_fail += 1
            hg = e.get("human_gate")
            if isinstance(hg, dict) and hg:
                hg_total += 1
                if str(hg.get("status", "")).upper().startswith("PENDING"):
                    hg_pending += 1
        return {
            "run_id": rid,
            "trace_jsonl": str((self.traces_root / rid / "trace.jsonl").resolve()),
            "total_steps": len(events),
            "cache_hits": hits,
            "cache_misses": misses,
            "deck_edits": edits,
            "errors": errs,
            "physics_passed": phys_pass,
            "physics_failed": phys_fail,
            "human_gates_total": hg_total,
            "human_gates_pending": hg_pending,
            "recent_steps": [
                {
                    "step": e["step"],
                    "timestamp": e["timestamp"],
                    "actor": e["actor"],
                    "status": e["status"],
                    "duration_ms": e.get("duration_ms"),
                    "cache_hit": e.get("cache_hit"),
                    "summary": e.get("summary"),
                }
                for e in events[-15:]
            ],
        }

    def export_report(self, run_id: Optional[str] = None) -> Dict[str, Any]:
        rid = run_id or self.run_id
        events = self.read_events(rid)
        st = self.status_summary(rid)
        out_dir = self.traces_root / rid
        out_dir.mkdir(parents=True, exist_ok=True)
        md_path = out_dir / "trace_report.md"
        html_path = out_dir / "trace_report.html"

        # Markdown report
        md_lines = [
            "# Simulation MCP Trace Audit Report (`{}`)".format(rid),
            "",
            "- Generated: `{}`".format(dt.datetime.now().isoformat(timespec="seconds")),
            "- Total Steps: `{}` | Cache Hits: `{}` | Cache Misses: `{}` | Errors: `{}`".format(
                st["total_steps"], st["cache_hits"], st["cache_misses"], st["errors"]
            ),
            "- Physics Guardrails: `PASS={}` / `FAIL={}` | Deck Edits: `{}`".format(
                st["physics_passed"], st["physics_failed"], st["deck_edits"]
            ),
            "",
            "| Step | Timestamp | Actor | Status | Cache Hit | Time (ms) | Summary |",
            "| ---: | :--- | :--- | :---: | :---: | ---: | :--- |",
        ]
        for e in events:
            md_lines.append(
                "| {} | `{}` | `{}` | **{}** | {} | {} | {} |".format(
                    e["step"],
                    e["timestamp"],
                    e["actor"],
                    e["status"],
                    "HIT" if e.get("cache_hit") is True else ("MISS" if e.get("cache_hit") is False else "-"),
                    e.get("duration_ms") if e.get("duration_ms") is not None else "-",
                    str(e.get("summary") or e.get("error") or "").replace("\n", " ")[:120],
                )
            )
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        # Apple-minimalist warm-white HTML report (NO green palettes)
        rows_html = []
        for e in events:
            st_cls = "badge-ok" if e["status"] == "OK" else "badge-err"
            hit_str = "HIT" if e.get("cache_hit") is True else ("MISS" if e.get("cache_hit") is False else "-")
            hit_cls = "badge-blue" if hit_str == "HIT" else ("badge-amber" if hit_str == "MISS" else "badge-muted")
            art_str = "<br>".join(html.escape(str(a)) for a in (e.get("artifacts") or []))
            if e.get("diff_path"):
                art_str = (art_str + "<br>" if art_str else "") + "diff: " + html.escape(str(e["diff_path"]))
            rows_html.append(
                "<tr>"
                "<td>{}</td>"
                "<td><code>{}</code></td>"
                "<td><code>{}</code></td>"
                "<td><span class='badge {}'>{}</span></td>"
                "<td><span class='badge {}'>{}</span></td>"
                "<td>{}</td>"
                "<td>{}</td>"
                "<td class='small'>{}</td>"
                "</tr>".format(
                    e["step"],
                    html.escape(str(e["timestamp"])),
                    html.escape(str(e["actor"])),
                    st_cls,
                    html.escape(str(e["status"])),
                    hit_cls,
                    hit_str,
                    html.escape(str(e.get("duration_ms") if e.get("duration_ms") is not None else "-")),
                    html.escape(str(e.get("summary") or e.get("error") or "")[:180]),
                    art_str or "-",
                )
            )

        html_doc = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>Trace Audit Report - {rid}</title>
  <style>
    :root {{
      --bg: #FAF8F5; --card: #FFFFFF; --border: #E4DFD5; --text: #2C3038;
      --muted: #5E6570; --blue: #1F4E79; --blue-bg: #EDF3F9;
      --amber: #9A5718; --amber-bg: #FBF2E4; --terra: #B85042; --terra-bg: #FBECE9;
    }}
    body {{ margin:0; padding:28px; background:var(--bg); color:var(--text);
            font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; }}
    .wrap {{ max-width:1320px; margin:0 auto; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px;
             padding:22px 26px; margin-bottom:20px; box-shadow:0 4px 16px rgba(31,41,55,0.04); }}
    h1 {{ margin:0 0 6px; font-size:21px; }}
    .sub {{ color:var(--muted); font-size:13.5px; margin:0 0 16px; }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }}
    .kpi {{ background:var(--bg); border:1px solid var(--border); border-radius:10px; padding:12px 15px; }}
    .kpi .lbl {{ font-size:12px; color:var(--muted); font-weight:700; }}
    .kpi .val {{ font-size:20px; font-weight:800; color:var(--blue); margin-top:3px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); vertical-align:top; }}
    th {{ background:#F4F1EA; font-weight:700; }}
    .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11.5px; font-weight:700; }}
    .badge-ok, .badge-blue {{ background:var(--blue-bg); color:var(--blue); }}
    .badge-amber {{ background:var(--amber-bg); color:var(--amber); }}
    .badge-err {{ background:var(--terra-bg); color:var(--terra); }}
    .badge-muted {{ background:#F1F3F6; color:var(--muted); }}
    .small {{ font-size:12px; color:var(--muted); word-break:break-all; }}
    code {{ font-family:Consolas,monospace; font-size:12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Simulation MCP Trace Audit Ledger · <code>{rid}</code></h1>
      <p class="sub">Generated {ts} · Source: <code>{jsonl}</code></p>
      <div class="kpis">
        <div class="kpi"><div class="lbl">Total Steps</div><div class="val">{total}</div></div>
        <div class="kpi"><div class="lbl">Cache Hits / Misses</div><div class="val">{hits} / {misses}</div></div>
        <div class="kpi"><div class="lbl">Whitelist Deck Edits</div><div class="val">{edits}</div></div>
        <div class="kpi"><div class="lbl">Physics Guardrails</div><div class="val">{ppass} PASS / {pfail} FAIL</div></div>
        <div class="kpi"><div class="lbl">Human Gates</div><div class="val">{hgtot} ({hgp} pending)</div></div>
      </div>
    </div>
    <div class="card">
      <table>
        <thead>
          <tr><th>#</th><th>Time</th><th>Actor</th><th>Status</th><th>Cache</th><th>ms</th><th>Summary</th><th>Artifacts</th></tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
""".format(
            rid=html.escape(rid),
            ts=html.escape(dt.datetime.now().isoformat(timespec="seconds")),
            jsonl=html.escape(st["trace_jsonl"]),
            total=st["total_steps"],
            hits=st["cache_hits"],
            misses=st["cache_misses"],
            edits=st["deck_edits"],
            ppass=st["physics_passed"],
            pfail=st["physics_failed"],
            hgtot=st["human_gates_total"],
            hgp=st["human_gates_pending"],
            rows="\n".join(rows_html),
        )
        html_path.write_text(html_doc, encoding="utf-8")

        return {
            "run_id": rid,
            "trace_jsonl": st["trace_jsonl"],
            "report_md": str(md_path.resolve()),
            "report_html": str(html_path.resolve()),
            "status": st,
        }
