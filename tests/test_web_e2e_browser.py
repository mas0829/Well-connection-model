"""Headless browser end-to-end tests for pymrst.web via Edge/Chrome CDP + Node.js."""

import json
import os
import shutil
import subprocess
import threading
from typing import Optional

import pytest
from werkzeug.serving import make_server

from pymrst.web import create_app


NODE_CANDIDATES = [
    shutil.which("node"),
    r"C:\Users\34168\AppData\Local\hermes\node\node.exe",
]

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    shutil.which("msedge"),
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    shutil.which("chrome"),
]


def _find_executable(candidates):
    # type: (list) -> Optional[str]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


NODE_CDP_DRIVER_JS = r"""
const { spawn } = require('child_process');

const baseUrl = process.argv[2];
const browserExe = process.argv[3];
const userDataDir = process.argv[4];

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const p = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) p.reject(new Error(JSON.stringify(msg.error)));
        else p.resolve(msg.result);
      } else if (msg.method) {
        const list = this.listeners.get(msg.method) || [];
        for (const fn of list) fn(msg.params || {});
      }
    });
  }

  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(fn);
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error('JS Eval Exception: ' + JSON.stringify(res.exceptionDetails));
    }
    return res.result ? res.result.value : undefined;
  }

  close() {
    try { this.ws.close(); } catch (e) {}
  }
}

async function waitFor(fn, timeoutMs = 20000, intervalMs = 150, label = 'condition') {
  const deadline = Date.now() + timeoutMs;
  let lastVal = null;
  while (Date.now() < deadline) {
    lastVal = await fn();
    if (lastVal) return lastVal;
    await sleep(intervalMs);
  }
  throw new Error('Timed out waiting for ' + label + ' (last=' + JSON.stringify(lastVal) + ')');
}

async function launchBrowser() {
  const proc = spawn(browserExe, [
    '--headless=new',
    '--disable-gpu',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-networking',
    '--window-size=1440,960',
    '--remote-debugging-port=0',
    '--user-data-dir=' + userDataDir,
    baseUrl,
  ], { stdio: ['ignore', 'pipe', 'pipe'] });

  let stderr = '';
  const wsBrowserUrl = await new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error('Browser launch timeout: ' + stderr)), 15000);
    proc.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
      const m = stderr.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:(\d+)\/[^\s]+)/);
      if (m) {
        clearTimeout(t);
        resolve({ wsUrl: m[1], port: m[2] });
      }
    });
    proc.on('exit', (code) => {
      clearTimeout(t);
      reject(new Error('Browser exited early with code ' + code + ': ' + stderr));
    });
  });

  const targetsResp = await fetch('http://127.0.0.1:' + wsBrowserUrl.port + '/json/list');
  const targets = await targetsResp.json();
  const pageTarget = targets.find((t) => t.type === 'page') || targets[0];
  if (!pageTarget || !pageTarget.webSocketDebuggerUrl) {
    throw new Error('No page target found: ' + JSON.stringify(targets));
  }
  return { proc, pageWsUrl: pageTarget.webSocketDebuggerUrl };
}

async function main() {
  const { proc, pageWsUrl } = await launchBrowser();
  const cdp = new CDPClient(pageWsUrl);
  const consoleErrors = [];
  const pageErrors = [];
  const externalRequests = [];
  const httpFailures = [];
  const seenResponses = [];

  try {
    await cdp.connect();
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Network.enable');
    await cdp.send('Log.enable');

    cdp.on('Runtime.consoleAPICalled', (params) => {
      if (params.type === 'error') {
        consoleErrors.push(JSON.stringify(params.args || []));
      }
    });
    cdp.on('Runtime.exceptionThrown', (params) => {
      pageErrors.push(JSON.stringify(params.exceptionDetails || params));
    });
    cdp.on('Network.requestWillBeSent', (params) => {
      const url = (params.request && params.request.url) || '';
      const allowed = (
        url.startsWith(baseUrl) ||
        url.startsWith('data:') ||
        url.startsWith('blob:') ||
        url.startsWith('about:')
      );
      if (!allowed) externalRequests.push(url);
    });
    cdp.on('Network.responseReceived', (params) => {
      const url = (params.response && params.response.url) || '';
      const status = params.response ? params.response.status : 0;
      seenResponses.push({ url, status });
      if (url.startsWith(baseUrl) && !url.endsWith('/favicon.ico') && status >= 400) {
        httpFailures.push({ url, status });
      }
    });

    // Wait for target page URL and document + initial scripts to finish loading before injecting helpers
    await waitFor(async () => {
      return await cdp.eval(`window.location.href.startsWith(${JSON.stringify(baseUrl)}) && document.readyState === 'complete'`);
    }, 15000, 100, 'target page readyState === complete');

    // Helper functions injected into browser context
    await cdp.eval(`(() => {
      window.__e2e = {
        clickTab(tabKey, keywords) {
          const els = Array.from(document.querySelectorAll('button, [role="tab"], a, .tab-btn, .nav-btn'));
          for (const el of els) {
            const dt = (el.getAttribute('data-tab') || el.getAttribute('data-view') || el.id || '').toLowerCase();
            if (dt === tabKey || dt.includes(tabKey)) { el.click(); return true; }
          }
          for (const el of els) {
            const txt = (el.textContent || '').trim();
            if (keywords.some((k) => txt.includes(k))) { el.click(); return true; }
          }
          return false;
        },
        clickSubTab(keywords) {
          const els = Array.from(document.querySelectorAll('button, [role="tab"], .subtab-btn, .tab-btn'));
          for (const el of els) {
            if (el.offsetParent === null) continue;
            const dt = (el.getAttribute('data-subtab') || el.getAttribute('data-tab') || '').toLowerCase();
            const txt = (el.textContent || '').trim();
            if (keywords.some((k) => dt.includes(k.toLowerCase()) || txt.includes(k))) {
              el.click();
              return true;
            }
          }
          return false;
        },
        clickReport(reportId) {
          const exact = document.querySelector('[data-report-id="' + reportId + '"], [data-id="' + reportId + '"]');
          if (exact) { exact.click(); return true; }
          const els = Array.from(document.querySelectorAll('button, .report-card, .report-item, li, div'));
          for (const el of els) {
            const txt = (el.textContent || '');
            if (txt.includes(reportId) && el.children.length <= 6) {
              el.click();
              return true;
            }
          }
          return false;
        },
        selectModule(moduleId) {
          const sel = document.querySelector('select[name="module_id"], select#module-select, select[data-role="module-select"], select');
          if (sel) {
            const opt = Array.from(sel.options).find((o) => o.value === moduleId);
            if (opt) {
              sel.value = moduleId;
              sel.dispatchEvent(new Event('change', { bubbles: true }));
              return true;
            }
          }
          const btn = document.querySelector('[data-module-id="' + moduleId + '"], [data-module="' + moduleId + '"]');
          if (btn) { btn.click(); return true; }
          const allBtns = Array.from(document.querySelectorAll('button, .module-card, .module-item'));
          for (const b of allBtns) {
            if ((b.textContent || '').includes(moduleId)) { b.click(); return true; }
          }
          return false;
        },
        selectPreset(presetId) {
          const selects = Array.from(document.querySelectorAll('select'));
          for (const sel of selects) {
            const opt = Array.from(sel.options).find((o) => o.value === presetId);
            if (opt) {
              sel.value = presetId;
              sel.dispatchEvent(new Event('change', { bubbles: true }));
              return true;
            }
          }
          const btn = document.querySelector('[data-preset-id="' + presetId + '"], [data-preset="' + presetId + '"]');
          if (btn) { btn.click(); return true; }
          return false;
        },
        setField(name, value) {
          const el = document.querySelector('[name="' + name + '"], [data-field="' + name + '"], [data-name="' + name + '"], #field-' + name);
          if (!el) return false;
          if (el.type === 'checkbox') {
            el.checked = Boolean(value);
            el.dispatchEvent(new Event('change', { bubbles: true }));
            return true;
          }
          el.value = String(value);
          el.dispatchEvent(new Event('input', { bubbles: true }));
          el.dispatchEvent(new Event('change', { bubbles: true }));
          return true;
        },
        getField(name) {
          const el = document.querySelector('[name="' + name + '"], [data-field="' + name + '"], [data-name="' + name + '"], #field-' + name);
          if (!el) return null;
          return el.type === 'checkbox' ? el.checked : el.value;
        },
        clickRun(preferAsync = false) {
          const btns = Array.from(document.querySelectorAll('button')).filter((b) => b.offsetParent !== null && !b.disabled);
          const re = preferAsync ? /后台|异步|async|job/i : /立即运行|同步运行|开始运行|运行|Run/i;
          const avoid = preferAsync ? null : /后台|异步|async/i;
          for (const b of btns) {
            const txt = (b.textContent || '').trim();
            if (re.test(txt) && (!avoid || !avoid.test(txt))) {
              b.click();
              return txt;
            }
          }
          return null;
        }
      };
      return true;
    })()`);

    // 1. Verify Guide & System Health loaded
    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const body = document.body ? document.body.innerText : '';
        return body.includes('GPSNet') && (body.includes('3.7.0') || body.includes('25'));
      })()`);
    }, 15000, 150, 'initial guide and health render');

    // 2. Switch to Reports Center and inspect all 9 reports
    const switchedReports = await cdp.eval(`window.__e2e.clickTab('reports', ['报告浏览', '报告中心'])`);
    if (!switchedReports) throw new Error('Failed to click reports tab');

    const reportIds = [
      'egg_gpsnet_123',
      'egg_npv_opt_123',
      'egg_gpsnet_robust_relperm_123',
      'egg_gpsnet_phase2',
      'dual_channel_aquifer',
      'egg_phase2_interventions_123',
      'egg_robust_opt_123',
      'egg_clrm_123',
      'egg_hybrid_phase3_123',
    ];

    await waitFor(async () => {
      return await cdp.eval(`document.body.innerText.includes('egg_gpsnet_123') && document.body.innerText.includes('egg_hybrid_phase3_123')`);
    }, 10000, 150, '9 reports list');

    for (const rid of reportIds) {
      const prevIdx = seenResponses.length;
      const clicked = await cdp.eval(`window.__e2e.clickReport(${JSON.stringify(rid)})`);
      if (!clicked) throw new Error('Failed to click report ' + rid);
      await waitFor(async () => {
        return seenResponses.slice(prevIdx).some((r) => r.url.endsWith('/api/reports/' + rid) && r.status === 200);
      }, 10000, 100, 'API response for report ' + rid);
    }

    // Inspect CSV & Plots on protected baseline egg_gpsnet_123
    const prevBaseIdx = seenResponses.length;
    await cdp.eval(`window.__e2e.clickReport('egg_gpsnet_123')`);
    await waitFor(async () => {
      return seenResponses.slice(prevBaseIdx).some((r) => r.url.endsWith('/api/reports/egg_gpsnet_123') && r.status === 200);
    }, 10000, 100, 'egg_gpsnet_123 reload');
    await sleep(150);

    await cdp.eval(`window.__e2e.clickSubTab(['CSV', '数据表'])`);
    await waitFor(async () => {
      return await cdp.eval(`document.querySelectorAll('table tr').length >= 2`);
    }, 10000, 150, 'CSV table render');

    await cdp.eval(`window.__e2e.clickSubTab(['图表', 'PNG', '成果图'])`);
    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const imgs = Array.from(document.querySelectorAll('img')).filter((i) => i.offsetParent !== null);
        return imgs.length > 0 && imgs.every((i) => i.complete && i.naturalWidth > 0);
      })()`);
    }, 15000, 150, 'report PNG images loaded');

    // Inspect AI Diagnosis Brief on egg_hybrid_phase3_123
    const prevHybIdx = seenResponses.length;
    await cdp.eval(`window.__e2e.clickReport('egg_hybrid_phase3_123')`);
    await waitFor(async () => {
      return seenResponses.slice(prevHybIdx).some((r) => r.url.endsWith('/api/reports/egg_hybrid_phase3_123') && r.status === 200);
    }, 10000, 100, 'egg_hybrid_phase3_123 reload');
    await sleep(150);

    await cdp.eval(`window.__e2e.clickSubTab(['诊断简报', '简报', 'Brief'])`);
    await waitFor(async () => {
      return await cdp.eval(`document.body.innerText.includes('Hybrid') || document.body.innerText.includes('水窜') || document.body.innerText.includes('诊断')`);
    }, 10000, 150, 'egg_hybrid_phase3_123 brief render');

    // 3. Multi-report comparison
    const switchedCompare = await cdp.eval(`window.__e2e.clickTab('compare', ['横向对比', '多报告'])`);
    if (!switchedCompare) throw new Error('Failed to click compare tab');
    await sleep(250);

    const prevCompareIdx = seenResponses.length;
    const compareChecked = await cdp.eval(`(() => {
      const targetIds = ['egg_gpsnet_123', 'egg_npv_opt_123', 'egg_hybrid_phase3_123'];
      const boxes = Array.from(document.querySelectorAll('input[type="checkbox"]'));
      let count = 0;
      for (const b of boxes) {
        const val = b.value || b.getAttribute('data-report-id') || (b.parentElement ? b.parentElement.textContent : '');
        const match = targetIds.some((id) => val.includes(id));
        if (match && !b.checked) { b.click(); }
        if (match && b.checked) count++;
      }
      if (count < 2 && boxes.length >= 2) {
        for (let i = 0; i < 2; i++) { if (!boxes[i].checked) boxes[i].click(); }
        count = 2;
      }
      const explicitBtn = document.querySelector('#btn-run-compare, [data-testid="btn-compare"]');
      if (explicitBtn && !explicitBtn.disabled) { explicitBtn.click(); return count; }
      const panel = document.querySelector('#panel-compare, [data-testid="panel-compare"]') || document;
      const btns = Array.from(panel.querySelectorAll('button')).filter((x) => x.offsetParent !== null);
      for (const btn of btns) {
        if (/开始横向对比|开始对比|Compare/i.test(btn.textContent || '')) { btn.click(); return count; }
      }
      return 0;
    })()`);
    if (compareChecked < 2) throw new Error('Failed to trigger report comparison');

    await waitFor(async () => {
      const gotResp = seenResponses.slice(prevCompareIdx).some((r) => r.url.endsWith('/api/reports/compare') && r.status === 200);
      if (!gotResp) return false;
      return await cdp.eval(`(() => {
        const rows = document.querySelectorAll('table tr').length;
        const canvases = document.querySelectorAll('canvas, svg').length;
        return rows >= 2 && canvases >= 1;
      })()`);
    }, 15000, 150, 'compare matrix and chart render');

    // 4. Interactive Workbench across Phase 1-3 & Hybrid
    const switchedWb = await cdp.eval(`window.__e2e.clickTab('workbench', ['计算工坊', '交互计算', '工坊'])`);
    if (!switchedWb) throw new Error('Failed to click workbench tab');
    await sleep(300);

    // Preset coupling test on phase1_npv_opt
    const selNpv = await cdp.eval(`window.__e2e.selectModule('phase1_npv_opt')`);
    if (!selNpv) throw new Error('Failed to select phase1_npv_opt');
    await sleep(200);
    await cdp.eval(`window.__e2e.selectPreset('egg_15edge_npv')`);
    await sleep(200);
    const earlyEgg = await cdp.eval(`window.__e2e.getField('early_days')`);
    if (Number(earlyEgg) !== 1800) {
      throw new Error('Expected early_days=1800 after switching to egg_15edge_npv, got ' + earlyEgg);
    }
    await cdp.eval(`window.__e2e.selectPreset('synthetic_waterflood')`);
    await sleep(200);
    const earlySynth = await cdp.eval(`window.__e2e.getField('early_days')`);
    if (Number(earlySynth) !== 240) {
      throw new Error('Expected early_days=240 after switching to synthetic_waterflood, got ' + earlySynth);
    }

    const runs = [
      {
        moduleId: 'phase1_history_relperm',
        preset: 'synthetic_dirty_twin',
        fields: { maxiter: 4 },
        asyncMode: false,
      },
      {
        moduleId: 'phase1_npv_opt',
        preset: 'synthetic_waterflood',
        fields: { max_it: 4 },
        asyncMode: false,
      },
      {
        moduleId: 'phase2_topology_split',
        preset: 'all_to_all_pruning',
        fields: { maxiter: 4 },
        asyncMode: false,
      },
      {
        moduleId: 'phase2_interventions',
        preset: 'synthetic_interventions',
        fields: { max_iter: 3 },
        asyncMode: false,
      },
      {
        moduleId: 'phase3_robust',
        preset: 'synthetic_perturbed_ensemble',
        fields: { n_members: 4, max_it: 3, n_perturb: 4 },
        asyncMode: false,
      },
      {
        moduleId: 'phase3_clrm',
        preset: 'synthetic_clrm_twin',
        fields: { n_members: 4, mpc_max_it: 3 },
        asyncMode: false,
      },
      {
        moduleId: 'phase3_hybrid_llm',
        preset: 'egg_cached_anomaly_advisor',
        fields: { z_threshold: 2.5, min_consecutive: 1 },
        asyncMode: false,
        expectBrief: true,
      },
      {
        moduleId: 'phase1_forward_diag',
        preset: 'synthetic_4edge',
        fields: { n_steps: 5 },
        asyncMode: true,
      },
    ];

    const completedModules = [];
    for (const r of runs) {
      const okMod = await cdp.eval(`window.__e2e.selectModule(${JSON.stringify(r.moduleId)})`);
      if (!okMod) throw new Error('Could not select module ' + r.moduleId);
      await sleep(150);
      await cdp.eval(`window.__e2e.selectPreset(${JSON.stringify(r.preset)})`);
      await sleep(150);

      for (const [k, v] of Object.entries(r.fields)) {
        await cdp.eval(`window.__e2e.setField(${JSON.stringify(k)}, ${JSON.stringify(v)})`);
      }

      const prevRunIdx = seenResponses.length;
      let btnText = await cdp.eval(`window.__e2e.clickRun(${Boolean(r.asyncMode)})`);
      let usedAsync = Boolean(r.asyncMode && btnText);
      if (!btnText && r.asyncMode) {
        btnText = await cdp.eval(`window.__e2e.clickRun(false)`);
        usedAsync = false;
      }
      if (!btnText) throw new Error('Run button not found for ' + r.moduleId);

      // Wait for fresh API completion + DOM render
      await waitFor(async () => {
        const recent = seenResponses.slice(prevRunIdx);
        const apiDone = usedAsync
          ? recent.some((x) => x.url.includes('/api/jobs/') && x.status === 200)
          : recent.some((x) => x.url.endsWith('/api/modules/' + r.moduleId + '/run') && x.status === 200);
        if (!apiDone) return false;
        return await cdp.eval(`(() => {
          const text = document.body.innerText;
          const isRunning = /运行中|排队中|queued|running\\.\\.\\./i.test(text);
          if (isRunning) return false;
          const canvases = Array.from(document.querySelectorAll('canvas')).filter((c) => c.offsetParent !== null && c.width > 0 && c.height > 0);
          const svgs = Array.from(document.querySelectorAll('svg')).filter((s) => s.offsetParent !== null);
          const tables = Array.from(document.querySelectorAll('table')).filter((t) => t.offsetParent !== null && t.querySelectorAll('tr').length >= 2);
          const hasCharts = canvases.length > 0 || svgs.length > 0;
          if (!hasCharts || tables.length === 0) return false;
          if (${Boolean(r.expectBrief)}) {
            if (!text.includes('诊断') && !text.includes('水窜') && !text.includes('Hybrid')) return false;
          }
          return true;
        })()`);
      }, 45000, 200, 'workbench run result for ' + r.moduleId);

      completedModules.push(r.moduleId);
    }

    const summary = {
      ok: true,
      reportCountChecked: reportIds.length,
      compareChecked,
      completedModules,
      consoleErrors,
      pageErrors,
      externalRequests,
      httpFailures,
    };
    console.log('E2E_SUMMARY_JSON=' + JSON.stringify(summary));
  } finally {
    cdp.close();
    try { proc.kill(); } catch (e) {}
    await sleep(300);
  }
}

main().catch((err) => {
  console.error('E2E_FAILURE:', err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""


@pytest.fixture(scope="module")
def live_server_url():
    app = create_app()
    server = make_server("127.0.0.1", 0, app, threaded=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % (port,)
    finally:
        server.shutdown()
        thread.join(timeout=5.0)


def test_headless_browser_end_to_end(live_server_url, tmpdir):
    node_exe = _find_executable(NODE_CANDIDATES)
    browser_exe = _find_executable(BROWSER_CANDIDATES)
    assert node_exe is not None, "Node.js executable not found in candidates: %s" % (NODE_CANDIDATES,)
    assert browser_exe is not None, "Edge/Chrome executable not found in candidates: %s" % (BROWSER_CANDIDATES,)

    driver_path = tmpdir.join("cdp_e2e_driver.js")
    driver_path.write(NODE_CDP_DRIVER_JS, ensure=True)
    profile_dir = tmpdir.mkdir("browser_profile")

    proc = subprocess.run(
        [node_exe, str(driver_path), live_server_url, browser_exe, str(profile_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=180,
    )
    assert proc.returncode == 0, "E2E driver failed (rc=%d)\nSTDOUT:\n%s\nSTDERR:\n%s" % (
        proc.returncode,
        proc.stdout,
        proc.stderr,
    )

    summary = None
    for line in proc.stdout.splitlines():
        if line.startswith("E2E_SUMMARY_JSON="):
            summary = json.loads(line[len("E2E_SUMMARY_JSON="):])
            break
    assert summary is not None, "Missing E2E_SUMMARY_JSON in stdout:\n%s" % (proc.stdout,)
    assert summary["ok"] is True
    assert summary["consoleErrors"] == [], "Console errors: %s" % (summary["consoleErrors"],)
    assert summary["pageErrors"] == [], "Page errors: %s" % (summary["pageErrors"],)
    assert summary["externalRequests"] == [], "External requests: %s" % (summary["externalRequests"],)
    assert summary["httpFailures"] == [], "HTTP >= 400 responses: %s" % (summary["httpFailures"],)
    assert summary["reportCountChecked"] == 9
    assert len(summary["completedModules"]) == 8
