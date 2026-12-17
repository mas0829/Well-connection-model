"""Headless browser end-to-end tests for pymrst.web Studio Mode (Stage 0 -> Stage 4) + Presets transition."""

import json
import os
from pathlib import Path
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


NODE_STUDIO_CDP_DRIVER_JS = r"""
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

async function waitFor(fn, timeoutMs = 30000, intervalMs = 150, label = 'condition') {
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

    await waitFor(async () => {
      return await cdp.eval(`window.location.href.startsWith(${JSON.stringify(baseUrl)}) && document.readyState === 'complete'`);
    }, 15000, 100, 'target page readyState === complete');

    // 1. Default boot must be Presets mode & WorkbenchStore initialized
    await waitFor(async () => {
      return await cdp.eval(`Boolean(window.WorkbenchStore && window.WorkbenchStore.getState().wbMode === 'presets')`);
    }, 10000, 100, 'default boot wbMode === presets');

    // 2. Open New Project modal, create synthetic_demo project -> Studio Stage 0
    await cdp.eval(`(() => {
      document.getElementById('btn-new-project-modal').click();
      return true;
    })()`);
    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const m = document.getElementById('project-modal');
        return Boolean(m && !m.classList.contains('hidden'));
      })()`);
    }, 5000, 100, 'project modal open');

    await cdp.eval(`(() => {
      const n = document.getElementById('studio-new-project-name');
      const t = document.getElementById('studio-new-project-template');
      n.value = 'e2e_studio_demo';
      n.dispatchEvent(new Event('input', { bubbles: true }));
      t.value = 'synthetic_demo';
      t.dispatchEvent(new Event('change', { bubbles: true }));
      document.getElementById('btn-submit-create-project').click();
      return true;
    })()`);

    await waitFor(async () => {
      return await cdp.eval(`(() => {
        return Boolean(
          window.WorkbenchStore.getState().wbMode === 'studio' &&
          document.getElementById('studio-btn-import-demo-deck')
        );
      })()`);
    }, 15000, 100, 'Studio Stage 0 mounted');

    // 3. Stage 0: Import demo deck + verify SWOF canvas & WELSPECS
    await cdp.eval(`document.getElementById('studio-btn-import-demo-deck').click()`);
    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const cv = document.getElementById('studio-stage0-swof-canvas');
        const nextBtn = document.getElementById('studio-btn-goto-stage1');
        return Boolean(cv && cv.width > 0 && nextBtn && document.body.innerText.includes('PROD1'));
      })()`);
    }, 30000, 150, 'Stage 0 demo deck import render');

    // Go to Stage 1
    await cdp.eval(`document.getElementById('studio-btn-goto-stage1').click()`);
    await waitFor(async () => {
      return await cdp.eval(`Boolean(document.getElementById('studio-btn-import-dirty-obs'))`);
    }, 5000, 100, 'Stage 1 mounted');

    // 4. Stage 1: Import dirty CSV -> Mask outliers -> Run sync calibration
    await cdp.eval(`document.getElementById('studio-btn-import-dirty-obs').click()`);
    await waitFor(async () => {
      return await cdp.eval(`Boolean(document.getElementById('studio-btn-mask-outliers'))`);
    }, 15000, 100, 'Stage 1 dirty CSV imported');

    const prevMaskIdx = seenResponses.length;
    await cdp.eval(`document.getElementById('studio-btn-mask-outliers').click()`);
    await waitFor(async () => {
      return seenResponses.slice(prevMaskIdx).some((r) => r.url.includes('/masks') && r.status === 200);
    }, 15000, 100, 'Stage 1 outlier mask patched');

    await cdp.eval(`(() => {
      const mi = document.getElementById('studio-s1-maxiter');
      mi.value = '4';
      mi.dispatchEvent(new Event('change', { bubbles: true }));
      document.getElementById('studio-btn-stage1-run-sync').click();
      return true;
    })()`);

    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const c1 = document.getElementById('studio-s1-conv-canvas');
        const c2 = document.getElementById('studio-s1-field-canvas');
        const c3 = document.getElementById('studio-s1-rp-canvas');
        const mw = document.getElementById('studio-s1-multiwell');
        const go2 = document.getElementById('studio-btn-goto-stage2');
        return Boolean(
          c1 && c1.width > 0 &&
          c2 && c2.width > 0 &&
          c3 && c3.width > 0 &&
          mw && mw.querySelectorAll('canvas').length >= 4 &&
          go2
        );
      })()`);
    }, 45000, 200, 'Stage 1 sync calibration charts render');

    // Go to Stage 2
    await cdp.eval(`document.getElementById('studio-btn-goto-stage2').click()`);
    await waitFor(async () => {
      return await cdp.eval(`Boolean(document.getElementById('studio-s2-topo-editor') && document.getElementById('studio-s2-topo-editor').querySelector('svg'))`);
    }, 5000, 100, 'Stage 2 interactive SVG topology editor');

    // 5. Stage 2: Toggle layout, build topology, compute split factors
    await cdp.eval(`document.getElementById('studio-btn-topo-layout-toggle').click()`);
    await waitFor(async () => {
      return await cdp.eval(`(document.getElementById('studio-btn-topo-layout-toggle').textContent || '').includes('二分')`);
    }, 5000, 100, 'Stage 2 layout toggled to bipartite');

    const prevTopoIdx = seenResponses.length;
    await cdp.eval(`document.getElementById('studio-btn-build-topology').click()`);
    await waitFor(async () => {
      return seenResponses.slice(prevTopoIdx).some((r) => r.url.includes('/stage2/topology/build') && r.status === 200) &&
        await cdp.eval(`document.body.innerText.includes('0 死端通过')`);
    }, 20000, 150, 'Stage 2 topology built & validated');

    await cdp.eval(`document.getElementById('studio-btn-run-split').click()`);
    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const cv = document.getElementById('studio-s2-split-canvas');
        const links = Array.from(document.querySelectorAll('#studio-stage-host a[href*="/download?file="]'));
        const go3 = document.getElementById('studio-btn-goto-stage3');
        return Boolean(cv && cv.width > 0 && links.length >= 4 && go3);
      })()`);
    }, 30000, 150, 'Stage 2 split factors chart & 4 CSV download links');

    // Go to Stage 3
    await cdp.eval(`document.getElementById('studio-btn-goto-stage3').click()`);
    await waitFor(async () => {
      return await cdp.eval(`Boolean(document.getElementById('studio-btn-s3-opt'))`);
    }, 5000, 100, 'Stage 3 mounted');

    // 6. Stage 3: Optimize controls, Pin run, Optimize interventions
    await cdp.eval(`(() => {
      const mi = document.getElementById('studio-s3-maxit');
      mi.value = '2';
      mi.dispatchEvent(new Event('change', { bubbles: true }));
      document.getElementById('studio-btn-s3-opt').click();
      return true;
    })()`);

    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const c1 = document.getElementById('studio-s3-fopr-canvas');
        const c2 = document.getElementById('studio-s3-fwct-canvas');
        const pin = document.getElementById('studio-btn-s3-pin');
        return Boolean(c1 && c1.width > 0 && c2 && c2.width > 0 && pin);
      })()`);
    }, 45000, 200, 'Stage 3 control optimization charts');

    await cdp.eval(`document.getElementById('studio-btn-s3-pin').click()`);
    await sleep(150);

    const prevIntvIdx = seenResponses.length;
    await cdp.eval(`document.getElementById('studio-btn-s3-intv').click()`);
    await waitFor(async () => {
      return seenResponses.slice(prevIntvIdx).some((r) => r.url.includes('/stage3/optimize-interventions') && r.status === 200) &&
        await cdp.eval(`document.body.innerText.includes('净现值 Net NPV')`);
    }, 45000, 200, 'Stage 3B interventions completed');

    // Go to Stage 4
    await cdp.eval(`document.getElementById('studio-btn-goto-stage4').click()`);
    await waitFor(async () => {
      return await cdp.eval(`Boolean(document.getElementById('studio-btn-s4-build-ens'))`);
    }, 5000, 100, 'Stage 4 mounted');

    // 7. Stage 4: Build ensemble -> Robust opt fan chart -> Hybrid .npz -> LLM anomaly radar
    const prevEnsIdx = seenResponses.length;
    await cdp.eval(`document.getElementById('studio-btn-s4-build-ens').click()`);
    await waitFor(async () => {
      return seenResponses.slice(prevEnsIdx).some((r) => r.url.includes('/stage4/ensemble/build') && r.status === 200) &&
        await cdp.eval(`document.body.innerText.includes('当前集合')`);
    }, 30000, 150, 'Stage 4 ensemble built');

    await cdp.eval(`document.getElementById('studio-btn-s4-robust').click()`);
    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const fc = document.getElementById('studio-s4-fan-canvas');
        return Boolean(fc && fc.width > 0);
      })()`);
    }, 45000, 200, 'Stage 4 robust optimization fan chart');

    const prevHybIdx = seenResponses.length;
    await cdp.eval(`(() => {
      const m = document.getElementById('studio-s4-hyb-mem');
      const it = document.getElementById('studio-s4-hyb-it');
      if (m) m.value = '2';
      if (it) it.value = '20';
      document.getElementById('studio-btn-s4-hybrid').click();
      return true;
    })()`);
    await waitFor(async () => {
      return seenResponses.slice(prevHybIdx).some((r) => r.url.includes('/stage4/hybrid/train-and-opt') && r.status === 200) &&
        await cdp.eval(`document.body.innerText.includes('无 PyTorch')`);
    }, 45000, 200, 'Stage 4C Hybrid MLP trained');

    const prevLlmIdx = seenResponses.length;
    await cdp.eval(`document.getElementById('studio-btn-s4-llm').click()`);
    await waitFor(async () => {
      return seenResponses.slice(prevLlmIdx).some((r) => r.url.includes('/stage4/llm-diagnose') && r.status === 200) &&
        await cdp.eval(`document.body.innerText.includes('检出异常窗口')`);
    }, 30000, 150, 'Stage 4C LLM anomaly radar rendered');

    // 8. Toggle Job Drawer & Compare Dock (verify pinned run)
    await cdp.eval(`document.getElementById('btn-toggle-job-drawer').click()`);
    await waitFor(async () => {
      return await cdp.eval(`!document.getElementById('job-drawer').classList.contains('hidden')`);
    }, 5000, 100, 'job drawer visible');
    await cdp.eval(`document.getElementById('btn-close-job-drawer').click()`);

    await cdp.eval(`(() => {
      const dock = document.getElementById('run-compare-dock');
      if (dock && dock.classList.contains('hidden')) {
        document.getElementById('btn-toggle-compare-dock').click();
      }
      return true;
    })()`);
    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const dock = document.getElementById('run-compare-dock');
        return Boolean(dock && !dock.classList.contains('hidden') && dock.innerText.includes('Stage 3'));
      })()`);
    }, 5000, 100, 'compare dock shows pinned Stage 3 run');
    await cdp.eval(`(() => {
      const closeDock = document.getElementById('btn-close-compare-dock');
      if (closeDock) closeDock.click();
      return true;
    })()`);

    // 9. Switch cleanly back to Presets mode via preset module button
    await cdp.eval(`(() => {
      const mBtn = document.getElementById('module-btn-phase1_forward_diag');
      if (mBtn) mBtn.click();
      return Boolean(mBtn);
    })()`);
    await waitFor(async () => {
      return await cdp.eval(`(() => {
        const wf = document.getElementById('workbench-form');
        return Boolean(
          window.WorkbenchStore.getState().wbMode === 'presets' &&
          wf && !wf.classList.contains('hidden')
        );
      })()`);
    }, 5000, 100, 'switched back cleanly to Presets mode');

    const summary = {
      ok: true,
      consoleErrors,
      pageErrors,
      externalRequests,
      httpFailures,
    };
    console.log('STUDIO_E2E_JSON=' + JSON.stringify(summary));
  } finally {
    cdp.close();
    try { proc.kill(); } catch (e) {}
    await sleep(300);
  }
}

main().catch((err) => {
  console.error('STUDIO_E2E_FAILURE:', err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""


@pytest.fixture(scope="module")
def studio_server_url(tmpdir_factory):
    ws_dir = Path(str(tmpdir_factory.mktemp("studio_e2e_ws")))
    app = create_app(workspaces_root=ws_dir)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % (port,)
    finally:
        server.shutdown()
        thread.join(timeout=5.0)


def test_studio_headless_browser_full_workflow(studio_server_url, tmpdir):
    node_exe = _find_executable(NODE_CANDIDATES)
    browser_exe = _find_executable(BROWSER_CANDIDATES)
    assert node_exe is not None, "Node.js executable not found in candidates: %s" % (NODE_CANDIDATES,)
    assert browser_exe is not None, "Edge/Chrome executable not found in candidates: %s" % (BROWSER_CANDIDATES,)

    driver_path = tmpdir.join("cdp_studio_e2e_driver.js")
    driver_path.write(NODE_STUDIO_CDP_DRIVER_JS, ensure=True)
    profile_dir = tmpdir.mkdir("studio_browser_profile")

    proc = subprocess.run(
        [node_exe, str(driver_path), studio_server_url, browser_exe, str(profile_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=240,
    )
    assert proc.returncode == 0, "Studio E2E driver failed (rc=%d)\nSTDOUT:\n%s\nSTDERR:\n%s" % (
        proc.returncode,
        proc.stdout,
        proc.stderr,
    )

    summary = None
    for line in proc.stdout.splitlines():
        if line.startswith("STUDIO_E2E_JSON="):
            summary = json.loads(line[len("STUDIO_E2E_JSON="):])
            break
    assert summary is not None, "Missing STUDIO_E2E_JSON in stdout:\n%s" % (proc.stdout,)
    assert summary["ok"] is True
    assert summary["consoleErrors"] == [], "Console errors: %s" % (summary["consoleErrors"],)
    assert summary["pageErrors"] == [], "Page errors: %s" % (summary["pageErrors"],)
    assert summary["externalRequests"] == [], "External requests: %s" % (summary["externalRequests"],)
    assert summary["httpFailures"] == [], "HTTP >= 400 responses: %s" % (summary["httpFailures"],)
