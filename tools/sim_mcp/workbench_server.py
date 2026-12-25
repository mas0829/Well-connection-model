#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-3 Standalone Apple-Minimalist 3-Step Optimization & Human-Gate Web Workbench.

Runs on FastAPI (Python 3.11+, default port 8027) WITHOUT modifying frozen `workover-import-pilot/`.
Follows GEMINI.md visual guidelines:
- Warm-white (#FAF8F5) canvas + pure white (#FFFFFF) cards + graphite (#2C3038) typography
- Low-saturation steel blue (#1F4E79) active step & primary actions + warm amber (#C97A2B) review gates
- NO AI-feeling green palettes
- 3-step horizontal workflow bar:
  1. 目标与约束设定 -> 2. 三维联合优化与 Pareto 比选 -> 3. 人工闸门终审与 INTERSECT 导出
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

SIM_MCP_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SIM_MCP_DIR.parent
OPT_DIR = TOOLS_DIR / "sim_optimizer"
SECTOR_DIR = TOOLS_DIR / "sector_builder"
for _p in (str(SIM_MCP_DIR), str(OPT_DIR), str(SECTOR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nl_agent import translate_nl_to_optimization_spec  # noqa: E402
from intersect_exporter import approve_and_export_intersect_bundle  # noqa: E402
from spec_and_solver import BackgroundJobManager, default_sector_demo_joint_spec  # noqa: E402
from trace_logger import TraceLogger  # noqa: E402

import os
DEFAULT_SECTOR_DIR = Path(os.environ.get("RES_SIM_SECTOR_DIR", str(SECTOR_DIR / "runs" / "sector_demo_opt1_bhp_1y")))
DEFAULT_OPT_JSON = DEFAULT_SECTOR_DIR / "opt_runs" / "sector_demo_phase3" / "optimization_results.json"
DEFAULT_WORKER_PY = os.environ.get("SIM_MCP_WORKER_PYTHON", sys.executable)

app = FastAPI(title="SECTOR_DEMO 3D Optimization & Human-Gate Workbench (Phase 3 / P1)")
_job_mgr = BackgroundJobManager(SIM_MCP_DIR / "runtime" / "opt_jobs")
_trace = TraceLogger(run_id="workbench_live")


class TranslateSpecReq(BaseModel):
    nl_prompt: str
    sector_dir: str = str(DEFAULT_SECTOR_DIR)


class SubmitJobReq(BaseModel):
    sector_dir: str = str(DEFAULT_SECTOR_DIR)
    nl_prompt: Optional[str] = None
    n_init_samples: int = 8
    n_refine_samples: int = 4
    n_procs: int = 8


class HumanGateReq(BaseModel):
    opt_results_json: str = str(DEFAULT_OPT_JSON)
    eval_id: str
    action: str = "preview"  # preview | approve | reject
    approved_by: Optional[str] = None
    note: str = ""
    dry_run: bool = True


WORKBENCH_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>油藏三维扇区优化与人工闸门工作台</title>
<style>
  :root {
    --bg:#FAF8F5; --card:#FFFFFF; --border:#E4DFD5; --text:#2C3038; --muted:#5E6570;
    --blue:#1F4E79; --blue-soft:#EDF3F9; --amber:#9A5718; --amber-soft:#FBF2E4; --amber-bd:#E8C99B;
  }
  * { box-sizing:border-box; }
  body { margin:0; padding:24px; background:var(--bg); color:var(--text);
         font-family:-apple-system,BlinkMacSystemFont,"Microsoft YaHei",sans-serif; }
  .wrap { max-width:1280px; margin:0 auto; }
  .header { display:flex; justify-content:space-between; align-items:flex-end; margin-bottom:18px; }
  h1 { margin:0; font-size:21px; }
  .sub { color:var(--muted); font-size:13px; margin-top:4px; }
  .stepper { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-bottom:18px; }
  .step { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 16px; cursor:pointer; }
  .step.active { border-color:var(--blue); background:var(--blue-soft); }
  .step .k { font-size:11.5px; color:var(--muted); font-weight:700; }
  .step .t { font-size:14.5px; font-weight:700; color:var(--blue); margin-top:3px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px 24px; margin-bottom:16px; }
  h2 { margin:0 0 12px; font-size:16px; color:var(--blue); }
  textarea, input { width:100%; padding:10px 12px; border:1px solid var(--border); border-radius:8px; font-size:13.5px; background:#FFFEFC; }
  .row { display:flex; gap:10px; margin-top:12px; align-items:center; flex-wrap:wrap; }
  .btn { padding:9px 16px; border-radius:8px; border:1px solid var(--blue); background:var(--blue); color:#FFF; font-weight:600; cursor:pointer; font-size:13.5px; }
  .btn.sec { background:#FFF; color:var(--blue); }
  .btn.amber { background:var(--amber-soft); color:var(--amber); border-color:var(--amber-bd); }
  .gate-box { background:var(--amber-soft); border:1px solid var(--amber-bd); border-radius:10px; padding:14px 16px; color:var(--amber); font-size:13px; }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }
  th, td { text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); }
  th { background:#F5F2EB; font-weight:600; }
  pre { background:#F6F4EE; border:1px solid var(--border); border-radius:8px; padding:12px; font-size:12px; overflow:auto; max-height:300px; }
  .hidden { display:none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>SECTOR_DEMO 三维扇区联合优化与人工闸门工作台</h1>
      <div class="sub">暖白极简三步顺序流 · 独立分离作业进程 · 经工程师确认后方导出全区 INTERSECT 补丁</div>
    </div>
    <div id="statusPill" class="sub">加载中...</div>
  </div>

  <div class="stepper">
    <div id="st1" class="step active" onclick="showStep(1)"><div class="k">STEP 1</div><div class="t">目标与约束配置</div></div>
    <div id="st2" class="step" onclick="showStep(2)"><div class="k">STEP 2</div><div class="t">后台优化与 Pareto 比选</div></div>
    <div id="st3" class="step" onclick="showStep(3)"><div class="k">STEP 3 · 人工闸门</div><div class="t">终审确认与 INTERSECT 导出</div></div>
  </div>

  <div id="pane1" class="card">
    <h2>1. 自然语言需求转译与硬约束核对</h2>
    <textarea id="nlInput" rows="3">控水优先，要求核心井含水不超过18%，总注水不超过105%，最多2项措施，6轮探索3轮精优</textarea>
    <div class="row">
      <button class="btn sec" onclick="translateSpec()">转译为 OptimizationSpec</button>
      <button class="btn" onclick="submitJob()">解锁并启动后台独立优化作业</button>
    </div>
    <pre id="specOut">点击“转译为 OptimizationSpec”查看结构化约束与变量边界...</pre>
  </div>

  <div id="pane2" class="card hidden">
    <h2>2. 最新三维优化 Pareto Top 3 与后台作业队列</h2>
    <div id="recSummary" class="sub"></div>
    <table>
      <thead><tr><th>编号</th><th>定位</th><th>365d 日增油</th><th>365d 产水变化</th><th>含水</th><th>措施组合</th><th>操作</th></tr></thead>
      <tbody id="top3Body"></tbody>
    </table>
    <h2 style="margin-top:18px;">后台分离作业队列</h2>
    <pre id="jobsOut">[]</pre>
  </div>

  <div id="pane3" class="card hidden">
    <h2>3. 人工闸门终审与 INTERSECT 全区补丁导出</h2>
    <div class="gate-box">
      <strong>安全护栏</strong>：默认仅预览全区 <code>my_injection_rates_*.csv</code> 与 <code>MEASURE_*_IX.ixf</code> 映射片段，绝不直接覆写生产原文件。请填写审签人并核对 Diff 后再点击正式签认导出。
    </div>
    <div class="row">
      <input id="evalIdIn" placeholder="候选方案编号（如 eval_009）" style="max-width:220px;" value="eval_009" />
      <input id="approverIn" placeholder="审签工程师姓名" style="max-width:220px;" />
      <input id="noteIn" placeholder="审签意见（选填）" style="flex:1;" />
    </div>
    <div class="row">
      <button class="btn sec" onclick="runGate('preview', true)">1. 预览 Diff 与全局坐标映射 (dry_run)</button>
      <button class="btn amber" onclick="runGate('approve', false)">2. 签认通过并导出 INTERSECT 复核包</button>
    </div>
    <pre id="gateOut">等待预览或签认...</pre>
  </div>
</div>
<script>
function showStep(n) {
  [1,2,3].forEach(i => {
    document.getElementById('pane'+i).classList.toggle('hidden', i!==n);
    document.getElementById('st'+i).classList.toggle('active', i===n);
  });
  if (n===2) loadStatus();
}
async function loadStatus() {
  const r = await fetch('/api/status'); const d = await r.json();
  document.getElementById('statusPill').textContent = 'BHP对账误差: ' + (d.bhp_oil_rel_mae_pct ?? 'N/A') + '% · 作业数: ' + d.jobs.length;
  document.getElementById('jobsOut').textContent = JSON.stringify(d.jobs, null, 2);
  const tb = document.getElementById('top3Body'); tb.innerHTML = '';
  (d.top3 || []).forEach(x => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><b>${x.eval_id}</b></td><td>${x.role_tag||''}</td><td><b>${x.delta_oil_bopd>=0?'+':''}${x.delta_oil_bopd} bopd</b></td><td>${x.delta_water_bwpd>=0?'+':''}${x.delta_water_bwpd} bwpd</td><td>${x.sector_wct_pct}%</td><td>${(x.selected_measures||[]).join(', ')}</td><td><button class="btn sec" onclick="pickEval('${x.eval_id}')">送入终审</button></td>`;
    tb.appendChild(tr);
  });
}
function pickEval(eid) { document.getElementById('evalIdIn').value = eid; showStep(3); }
async function translateSpec() {
  const r = await fetch('/api/translate-spec', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({nl_prompt: document.getElementById('nlInput').value})});
  document.getElementById('specOut').textContent = JSON.stringify(await r.json(), null, 2);
}
async function submitJob() {
  const r = await fetch('/api/jobs/submit', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({nl_prompt: document.getElementById('nlInput').value})});
  alert('后台优化作业已提交: ' + JSON.stringify(await r.json()));
  showStep(2);
}
async function runGate(action, dryRun) {
  const body = {eval_id: document.getElementById('evalIdIn').value, action, approved_by: document.getElementById('approverIn').value || null, note: document.getElementById('noteIn').value, dry_run: dryRun};
  const r = await fetch('/api/human-gate/export', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  document.getElementById('gateOut').textContent = JSON.stringify(await r.json(), null, 2);
}
loadStatus();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return WORKBENCH_HTML


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    top3 = []
    if DEFAULT_OPT_JSON.is_file():
        d = json.loads(DEFAULT_OPT_JSON.read_text(encoding="utf-8"))
        top3 = d.get("top3_finalists") or []
    bhp_mae = None
    rec_p = DEFAULT_SECTOR_DIR / "reconciliation_report.json"
    if rec_p.is_file():
        bhp_mae = (json.loads(rec_p.read_text(encoding="utf-8")).get("sector_totals") or {}).get("oil_rel_mae_pct")
    return {"bhp_oil_rel_mae_pct": bhp_mae, "top3": top3, "jobs": _job_mgr.list_jobs()}


@app.post("/api/translate-spec")
def api_translate_spec(req: TranslateSpecReq) -> Dict[str, Any]:
    return translate_nl_to_optimization_spec(req.nl_prompt, sector_dir=req.sector_dir)


@app.post("/api/jobs/submit")
def api_submit_job(req: SubmitJobReq) -> Dict[str, Any]:
    if req.nl_prompt:
        spec = translate_nl_to_optimization_spec(req.nl_prompt, sector_dir=req.sector_dir)["spec"]
    else:
        spec = default_sector_demo_joint_spec(req.sector_dir, req.n_init_samples, req.n_refine_samples, req.n_procs)
    specs_d = SIM_MCP_DIR / "runtime" / "opt_specs"
    specs_d.mkdir(parents=True, exist_ok=True)
    spec_p = specs_d / "wb_spec.json"
    spec_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    out_d = Path(req.sector_dir) / "opt_runs" / "wb_detached_latest"
    cmd = [DEFAULT_WORKER_PY, "-B", str(OPT_DIR / "joint_optimizer.py"), "--sector-dir", req.sector_dir, "--spec-json", str(spec_p), "--out-dir", str(out_d)]
    jid = _job_mgr.submit_command("joint_3d_optimization", cmd=cmd, result_file=out_d / "optimization_results.json")
    return {"job_id": jid, "status": "RUNNING", "execution_mode": "detached_process"}


@app.get("/api/jobs/{job_id}")
def api_poll_job(job_id: str) -> Dict[str, Any]:
    try:
        return _job_mgr.poll_status(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> Dict[str, Any]:
    try:
        return _job_mgr.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/human-gate/export")
def api_human_gate_export(req: HumanGateReq) -> Dict[str, Any]:
    try:
        return approve_and_export_intersect_bundle(
            opt_results_json=req.opt_results_json,
            eval_id=req.eval_id,
            action=req.action,
            approved_by=req.approved_by,
            note=req.note,
            dry_run=req.dry_run,
            trace_logger=_trace,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
