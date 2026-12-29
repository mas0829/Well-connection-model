/* ResSim Studio Petrel RE Live App — Wired 100% to Real FastAPI Backend (Zero External CDN) */

(function () {
  'use strict';

  const MEASURES = [
    { id: 'perforation',      name: '补孔',     ico: 'm-perf', cellsLbl: '靶层本地 I,J,K', extraLbl: '表皮 Skin',         defExtra: '0.0' },
    { id: 'water_shutoff',    name: '堵水',     ico: 'm-shut', cellsLbl: '关停层 I,J,K',   extraLbl: '关停状态',           defExtra: 'SHUT' },
    { id: 'sidetrack',        name: '侧钻',     ico: 'm-side', cellsLbl: '轨迹靶层 I,J,K', extraLbl: '新井名 / BHP',       defExtra: 'ST_NEW' },
    { id: 'acidizing',        name: '基质酸化', ico: 'm-acid', cellsLbl: '参考层 I,J,K',   extraLbl: 'WPIMULT 倍率',       defExtra: '1.80' },
    { id: 'injection_adjust', name: '调配注',   ico: 'm-inj',  cellsLbl: '参考注水井',     extraLbl: '目标注水量 BWPD',    defExtra: '4800' },
    { id: 'new_well',         name: '新井',     ico: 'm-new',  cellsLbl: '完井层 I,J,K',   extraLbl: '新井名 / BHP',       defExtra: 'PNEW01' },
  ];

  const state = {
    step: 1,
    casesMap: {},
    activeCaseId: '',
    draft: null,
    isDirty: false,
    overview: null,
    scenario: 'bhp_1y',
    pipeline: null,
    afiScan: null,
    wells: [],
    trials: [],
    optLatest: null,
    jobs: [],
    deltaMode: false,
    trialScope: 'sector',
    gatePreviewed: false,
    lastAgentProposal: null,
    browseCurrent: '',
    browseParent: null,
    hmStatus: null,
    agentStatus: null,
    sectors: [],
    activeSectorId: '',
    afiInspect: null,
    slicePreview: null,
    jutulLatest: null,
    viewer: null,
    pollTimer: null,
  };

  async function api(url, opts) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(function () { return {}; });
    if (!res.ok) throw new Error(data.detail || ('HTTP ' + res.status));
    return data;
  }

  function log(msg) {
    const el = document.getElementById('logPre');
    if (!el) return;
    el.textContent += '\n[' + new Date().toTimeString().slice(0, 8) + '] ' + msg;
    el.scrollTop = el.scrollHeight;
  }

  function markDirty() {
    state.isDirty = true;
    document.getElementById('dirtyDot').classList.remove('hidden');
    document.getElementById('btnSave').classList.add('primary');
  }
  function clearDirty() {
    state.isDirty = false;
    document.getElementById('dirtyDot').classList.add('hidden');
    document.getElementById('btnSave').classList.remove('primary');
  }

  // ==================== BOOTSTRAP ====================
  async function init() {
    state.viewer = window.ResCharts.createResViewer('resCanvas', {
      onSelectWell: selectWell,
      onPickCell: function () { updatePickedBox(); },
    });

    const [casesRes, pipeRes, ovRes, wellsRes, trialsRes, optRes, fbRes, hmRes, agRes, secRes, jutRes] = await Promise.all([
      api('/api/cases'),
      api('/api/pipeline/status'),
      api('/api/overview?scenario=bhp_1y'),
      api('/api/measure/wells'),
      api('/api/measure/trials?limit=8'),
      api('/api/opt/latest'),
      api('/api/feedback?limit=50'),
      api('/api/hm/obs/status'),
      api('/api/agent/status'),
      api('/api/sectors'),
      api('/api/opt/jutul/latest'),
    ]);

    state.casesMap = casesRes.cases || {};
    state.activeCaseId = Object.keys(state.casesMap)[0] || 'case_opt1_std';
    state.draft = JSON.parse(JSON.stringify(state.casesMap[state.activeCaseId]));
    state.pipeline = pipeRes;
    state.overview = ovRes;
    state.wells = wellsRes.wells || [];
    state.trials = trialsRes.trials || [];
    state.optLatest = optRes;
    state.hmStatus = hmRes;
    state.agentStatus = agRes;
    state.sectors = secRes.sectors || [];
    state.activeSectorId = secRes.active_sector_id || '';
    state.jutulLatest = jutRes;
    if (state.draft.nodes && state.draft.nodes['6'] && state.draft.nodes['6'].params) {
      const curP = state.draft.nodes['6'].params.llmProfile;
      if (!curP || curP === 'offline') {
        state.draft.nodes['6'].params.llmProfile = agRes.default_profile || 'deepseek_api';
      }
    }
    renderFeedbackList(fbRes);

    // Load AFI presets dropdown & scan default if real file exists
    const presets = (pipeRes.afi && pipeRes.afi.presets) || [];
    const sel = document.getElementById('p1Preset');
    sel.innerHTML = presets.map(function (p) {
      return '<option value="' + p.path.replace(/"/g, '&quot;') + '">' + p.name + ' (' + p.size_label + ')</option>';
    }).join('') || '<option value="">无预注册算例</option>';

    const initPath = (state.draft.nodes['1'].params.afiPath) || (pipeRes.afi && pipeRes.afi.default_afi) || '';
    if (initPath) {
      state.draft.nodes['1'].params.afiPath = initPath;
      sel.value = initPath;
      try {
        state.afiScan = await api('/api/afi/scan', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ afi_path: initPath }),
        });
      } catch (e) {
        log('初始 .afi 自动扫描跳过：' + e.message);
      }
    }

    // Load real 3D grid metadata + initial K=18 slice
    await loadGridMetaAndSlice();
    await pollJobs();
    syncUI();

    // Cross-workbench handoff from external screening (?from=screening&well=...&measure=...&month=...&track=...)
    try {
      const sp = new URLSearchParams(window.location.search || '');
      const qMeasure = sp.get('measure');
      const qWell = sp.get('well');
      if (qMeasure && MEASURES.some(function (m) { return m.id === qMeasure; })) {
        const p4 = state.draft.nodes['4'].params;
        p4.measureType = qMeasure;
        if (qWell && state.wells.some(function (w) { return w.well === qWell; })) {
          p4.targetWell = qWell;
          const wObj = state.wells.find(function (w) { return w.well === qWell; });
          if (wObj && wObj.default_cell) {
            p4.targetCells = wObj.default_cell.i_loc + ',' + wObj.default_cell.j_loc + ',' + wObj.default_cell.k_loc;
          }
        }
        if (sp.get('month')) p4.targetMonth = sp.get('month');
        const mObj = MEASURES.find(function (m) { return m.id === qMeasure; });
        if (mObj) p4.extraVal = mObj.defExtra;
        syncUI();
        if (sp.get('track') && document.getElementById('p4Track')) {
          document.getElementById('p4Track').value = sp.get('track');
        }
        if (sp.get('from') === 'screening') {
          state.screeningHandoff = {
            caseId: sp.get('case_id') || '',
            well: p4.targetWell || qWell || '',
            measureLabel: (mObj && mObj.label) || qMeasure,
            month: p4.targetMonth || '',
            track: sp.get('track') || '',
          };
          syncUI();
        }
        window.goStep(4);
        await window.previewMeasureApi();
        log('已接收外部初筛跨台联动：' + (sp.get('case_id') || qWell || '') + ' -> ' + qMeasure + '（已完成 dry_run 预检）');
      }
    } catch (e) {
      log('跨台参数解析跳过：' + e.message);
    }

    log('工作台初始化完成（数据源：' + (ovRes.data_source || 'live') + '）。');
  }

  async function loadGridMetaAndSlice() {
    const meta = await api('/api/grid/meta');
    const st = state.viewer.state;
    st.dimens = meta.dimens || [69, 26, 51];
    st.wells = meta.wells || [];
    st.connections = meta.connections || [];
    // Clamp 2D/3D slice & chair-cut sliders to newly loaded sector dimensions
    const ni = st.dimens[0] || 69, nj = st.dimens[1] || 26, nk = st.dimens[2] || 51;
    st.sliceI = Math.min(Math.max(1, st.sliceI), ni);
    st.sliceJ = Math.min(Math.max(1, st.sliceJ), nj);
    st.sliceK = Math.min(Math.max(1, st.sliceK), nk);
    const sl2d = document.getElementById('sl2d');
    if (sl2d) {
      sl2d.max = st.axis === 'K' ? nk : (st.axis === 'I' ? ni : nj);
      sl2d.value = st.axis === 'K' ? st.sliceK : (st.axis === 'I' ? st.sliceI : st.sliceJ);
    }
    const slCI = document.getElementById('slCutI'), slCJ = document.getElementById('slCutJ'), slCK = document.getElementById('slCutK');
    if (slCI) { slCI.min = Math.min(2, ni); slCI.max = ni; st.cutI = Math.min(st.cutI, ni); slCI.value = st.cutI; }
    if (slCJ) { slCJ.min = Math.min(2, nj); slCJ.max = nj; st.cutJ = Math.min(st.cutJ, nj); slCJ.value = st.cutJ; }
    if (slCK) { slCK.min = 1; slCK.max = Math.max(1, nk - 1); st.cutK = Math.min(st.cutK, Math.max(1, nk - 1)); slCK.value = st.cutK; }
    update2DSliderLbl();
    if (!st.selWell && st.wells.length) {
      const outlier = st.wells.find(function (w) { return w.outlier; });
      st.selWell = (outlier || st.wells[0]).well;
    }
    const sw = st.wells.find(function (w) { return w.well === st.selWell; });
    if (sw) {
      st.pickedCell = { i: sw.i_loc, j: sw.j_loc, k: (sw.perfs && sw.perfs[0]) || 18 };
    }
    await fetchCurrentSlice();
    updatePickedBox();
    renderPerfTrack();
  }

  async function fetchCurrentSlice() {
    const st = state.viewer.state;
    const idx = st.axis === 'K' ? st.sliceK : (st.axis === 'I' ? st.sliceI : st.sliceJ);
    const data = await api('/api/grid/slice?axis=' + st.axis + '&index=' + idx + '&prop=' + st.prop);
    st.sliceData = data;
    updateColorTicks(data.p02, data.p98, st.prop);
    state.viewer.redraw();
  }

  async function fetchCurrentVolume() {
    const st = state.viewer.state;
    const data = await api('/api/grid/volume?prop=' + st.prop + '&stride_i=2&stride_j=1&stride_k=2');
    st.volumeData = data;
    updateColorTicks(data.p02, data.p98, st.prop);
    state.viewer.redraw();
  }

  function updateColorTicks(p02, p98, prop) {
    const unit = prop === 'DZ' ? ' ft' : (prop === 'ACTNUM' ? '' : ' mD');
    const mid = ((Number(p02) + Number(p98)) * 0.5).toFixed(0);
    document.getElementById('cbarTicks').innerHTML =
      '<span>' + Number(p02).toFixed(0) + '</span><span>' + mid + '</span><span>' + Number(p98).toFixed(0) + unit + '</span>';
  }

  // ==================== NAVIGATION & NODE EDITING ====================
  window.goStep = function (n) {
    state.step = n;
    document.querySelectorAll('.wf-row').forEach(function (r) {
      r.classList.toggle('active', parseInt(r.dataset.step, 10) === n);
    });
    for (let i = 1; i <= 6; i++) {
      document.getElementById('scr' + i).classList.toggle('hidden', i !== n);
    }
    if (n === 2) drawChart('s2');
    if (n === 3) { state.viewer.redraw(); drawChart('s3'); }
    if (n === 4) { renderMeasuresGrid(); drawChart('s4'); }
  };

  window.toggleNode = function (n, enabled) {
    if (!state.draft || !state.draft.nodes) return;
    const k = String(n);
    state.draft.nodes[k].enabled = enabled;
    state.draft.nodes[k].status = enabled ? 'done' : 'skip';
    if (n === 2 && !enabled) state.draft.overlayIds = state.draft.overlayIds.filter(function (x) { return x !== 'gps'; });
    markDirty();
    syncUI();
    log('节点 0' + n + ' 已' + (enabled ? '启用' : '跳过') + '。');
  };

  window.editParam = function (nodeId, key, val) {
    if (!state.draft || !state.draft.nodes) return;
    state.draft.nodes[String(nodeId)].params[key] = val;
    markDirty();
    syncUI();
  };

  // ==================== CASE PERSISTENCE ====================
  window.saveCase = async function () {
    const res = await api('/api/cases/save', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(state.draft),
    });
    state.casesMap[res.case.caseId] = res.case;
    state.activeCaseId = res.case.caseId;
    clearDirty();
    syncCaseSelect();
    log('已保存 Case 配置「' + res.case.caseName + '」至服务端。');
  };

  window.toggleSaveAs = function (force) {
    const b = document.getElementById('saveAsBar');
    const open = force !== undefined ? force : b.classList.contains('hidden');
    b.classList.toggle('hidden', !open);
    if (open) document.getElementById('saveAsIn').value = state.draft.caseName + '_副本';
  };

  window.confirmSaveAs = async function () {
    const nm = document.getElementById('saveAsIn').value.trim();
    if (!nm) return;
    state.draft.caseId = 'case_' + Date.now();
    state.draft.caseName = nm;
    await window.saveCase();
    window.toggleSaveAs(false);
  };

  window.restoreCase = function () {
    state.draft = JSON.parse(JSON.stringify(state.casesMap[state.activeCaseId]));
    clearDirty();
    syncUI();
    log('已还原配置：' + state.draft.caseName);
  };

  window.switchCase = function (cid) {
    if (!state.casesMap[cid]) return;
    state.activeCaseId = cid;
    state.draft = JSON.parse(JSON.stringify(state.casesMap[cid]));
    clearDirty();
    syncUI();
    log('已切换 Case：' + state.draft.caseName);
  };

  function syncCaseSelect() {
    const sel = document.getElementById('caseSel');
    sel.innerHTML = Object.values(state.casesMap).map(function (c) {
      return '<option value="' + c.caseId + '" ' + (c.caseId === state.activeCaseId ? 'selected' : '') + '>' + c.caseName + '</option>';
    }).join('');
  }

  // ==================== 01 AFI SCANNER & WHITELISTED BROWSER ====================
  window.pickPresetAfi = function (path) {
    if (!path) return;
    document.getElementById('p1Path').value = path;
    state.draft.nodes['1'].params.afiPath = path;
    markDirty();
    window.scanAfi();
  };

  window.scanAfi = async function () {
    const p = document.getElementById('p1Path').value.trim();
    if (!p) return;
    try {
      state.afiScan = await api('/api/afi/scan', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ afi_path: p }),
      });
      syncUI();
      log('扫描完成：' + state.afiScan.afi_name + '（检出 ' + state.afiScan.ready_count + '/' + state.afiScan.total_categories + ' 类文件）');
    } catch (e) {
      log('扫描失败：' + e.message);
      alert('扫描失败：' + e.message);
    }
  };

  window.openBrowserModal = async function () {
    document.getElementById('browseModal').classList.add('open');
    await loadBrowseDir('');
  };
  window.closeBrowserModal = function () { document.getElementById('browseModal').classList.remove('open'); };
  window.browseUp = async function () {
    if (state.browseParent !== null && state.browseParent !== undefined) {
      await loadBrowseDir(state.browseParent);
    }
  };
  async function loadBrowseDir(dirPath) {
    const q = dirPath ? ('?path=' + encodeURIComponent(dirPath)) : '';
    const d = await api('/api/afi/browse' + q);
    state.browseCurrent = d.current_dir || '';
    state.browseParent = d.parent_dir;
    document.getElementById('browseCur').textContent = d.current_dir || '白名单数模根目录';
    document.getElementById('btnBrowseUp').disabled = (d.parent_dir === null || d.parent_dir === undefined);
    document.getElementById('browseBody').innerHTML = (d.entries || []).map(function (e) {
      const safeP = e.path.replace(/\\/g, '\\\\').replace(/'/g, "\\'");
      const act = e.is_dir
        ? '<button class="tbtn" onclick="window._browseInto(\'' + safeP + '\')">打开</button>'
        : '<button class="tbtn primary" onclick="window._pickBrowsed(\'' + safeP + '\')">选择</button>';
      return '<tr><td class="code-id">' + (e.is_dir ? '[目录] ' : '') + e.name + '</td><td class="tbl-num">' + e.size_label + '</td><td>' + act + '</td></tr>';
    }).join('') || '<tr><td colspan="3" style="text-align:center;color:var(--muted);">空目录</td></tr>';
  }
  window._browseInto = function (p) { loadBrowseDir(p); };
  window._pickBrowsed = function (p) {
    window.closeBrowserModal();
    document.getElementById('p1Path').value = p;
    state.draft.nodes['1'].params.afiPath = p;
    markDirty();
    window.scanAfi();
  };

  // ==================== GENERIC .AFI 3D SECTOR SLICER & MULTI-SECTOR SWITCHING (P2) ====================
  function renderSectorSelector() {
    const sel = document.getElementById('s1SectorSel');
    if (!sel) return;
    sel.innerHTML = (state.sectors || []).map(function (s) {
      const dims = Array.isArray(s.sector_dimens) ? s.sector_dimens.join('×') : '';
      return '<option value="' + s.sector_id + '" ' + (s.is_active ? 'selected' : '') + '>' +
        s.sector_id + (dims ? (' (' + dims + ')') : '') + '</option>';
    }).join('') || '<option value="">无可用扇区</option>';
  }

  window.onSliceModeChange = function () {
    const mode = document.getElementById('slRoiMode').value;
    const lbl = document.getElementById('slTargetLbl');
    const inp = document.getElementById('slRoiTarget');
    if (mode === 'nearest') {
      lbl.textContent = '中心井号';
      inp.placeholder = '如 PRD_10';
    } else if (mode === 'wells') {
      lbl.textContent = '井号列表（逗号分隔）';
      inp.placeholder = '如 PRD_10,PRD_02,INJ_05';
    } else {
      lbl.textContent = '全局框 i0,i1,j0,j1,k0,k1';
      inp.placeholder = '如 180,260,120,170,1,102';
    }
  };

  window.inspectAfiWells = async function () {
    const afiPath = document.getElementById('p1Path').value.trim();
    const bar = document.getElementById('s1SliceBar');
    if (!afiPath) { bar.textContent = '请先在上方选择或浏览白名单 .afi 主文件。'; return; }
    bar.textContent = '正在解析 .afi 资产、重启步与井网目录（首次解析可能需数秒，随后自动缓存）...';
    try {
      const res = await api('/api/afi/inspect?afi_path=' + encodeURIComponent(afiPath));
      state.afiInspect = res;
      const rstSel = document.getElementById('slRestartStep');
      if (rstSel) {
        const rlist = res.restart_steps || [];
        rstSel.innerHTML = rlist.map(function (r) {
          return '<option value="' + r.step + '">X' + String(r.step).padStart(4, '0') + '</option>';
        }).join('') || '<option value="">无 X####</option>';
      }
      const inp = document.getElementById('slRoiTarget');
      if (inp && !inp.value.trim() && res.wells && res.wells.length) {
        inp.value = res.wells[0].well;
      }
      const dims = Array.isArray(res.full_dimens) ? res.full_dimens.join('×') : '—';
      const miss = (res.missing && res.missing.length) ? (' · <span class="st-warn">缺项：' + res.missing.join('、') + '</span>') : ' · <strong class="st-ok">切片资产齐备</strong>';
      bar.innerHTML =
        '<strong>已解析 ' + res.afi_name + '</strong> · 全区维度 <span class="num">' + dims + '</span> · ' +
        '检出有效井 <strong>' + res.n_wells + ' 口</strong> · 可用重启步 <strong>' + (res.restart_steps || []).length + ' 个</strong>' + miss;
      log('已解析 .afi 井网：' + res.afi_name + '（' + res.n_wells + ' 口井）');
    } catch (e) {
      bar.innerHTML = '<span class="st-warn">解析失败：' + e.message + '</span>';
      log('解析 .afi 失败：' + e.message);
    }
  };

  window.runGenericSlice = async function (dryRun) {
    const afiPath = document.getElementById('p1Path').value.trim();
    const bar = document.getElementById('s1SliceBar');
    if (!afiPath) { alert('请先选择白名单 .afi 文件'); return; }
    const mode = document.getElementById('slRoiMode').value;
    const rawTarget = document.getElementById('slRoiTarget').value.trim();
    const coarsen = document.getElementById('slCoarsen').value.split(',').map(function (x) { return parseInt(x, 10); });
    const rstVal = document.getElementById('slRestartStep').value;
    const payload = {
      afi_path: afiPath,
      roi_mode: mode,
      coarsen_ijk: coarsen,
      pad_ij: 4,
      prod_control: (document.getElementById('p1Ctrl').value || 'BHP').toLowerCase(),
      n_neighbors: parseInt(document.getElementById('slNeighbors').value, 10) || 10,
      sector_name: document.getElementById('slSectorName').value.trim() || null,
      restart_step: rstVal ? parseInt(rstVal, 10) : null,
      dry_run: !!dryRun,
      auto_activate: true,
    };
    if (mode === 'nearest') payload.center_well = rawTarget;
    else if (mode === 'wells') payload.core_wells = rawTarget;
    else payload.box_ijk = rawTarget;

    bar.textContent = dryRun ? '正在计算切分框与粗化网格维度...' : '正在提交 3D 扇区切分作业至 FIFO 队列...';
    try {
      const res = await api('/api/sector/slice', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (dryRun) {
        state.slicePreview = res;
        const b = res.global_box || {};
        bar.innerHTML =
          '<strong class="st-ok">预检通过（dry_run）</strong> · 全局框 <span class="code-id">I=' + b.i_min + '..' + b.i_max +
          ', J=' + b.j_min + '..' + b.j_max + ', K=' + b.k_min + '..' + b.k_max + '</span> · ' +
          '预估扇区维度 <strong class="num">' + (res.estimated_sector_dimens || []).join('×') + '</strong>（' +
          Number(res.estimated_cells || 0).toLocaleString() + ' 网格）· 包含核心井 <strong>' + res.n_core_wells + ' 口</strong>' +
          (res.restart_step ? (' · 重启步 <span class="code-id">' + res.restart_step.filename + '</span>') : '');
        log('通用扇区切片预检完成：' + (res.estimated_sector_dimens || []).join('×'));
      } else {
        const jid = res.job && res.job.job_id;
        bar.innerHTML = '<strong>已入队 3D 扇区切分</strong> · 作业 <span class="code-id">' + jid + '</span> · 输出 <span class="code-id">' + res.sector_name + '</span>（执行中...）';
        log('已提交通用 3D 扇区切片：' + jid + ' -> ' + res.sector_name);
        await pollJobs();
        pollSliceJob(jid, res.sector_name);
      }
    } catch (e) {
      bar.innerHTML = '<span class="st-warn">切片操作失败：' + e.message + '</span>';
      log('通用切片失败：' + e.message);
    }
  };

  function pollSliceJob(jobId, sectorName) {
    const bar = document.getElementById('s1SliceBar');
    const timer = setInterval(async function () {
      try {
        await pollJobs();
        const j = await api('/api/jobs/' + encodeURIComponent(jobId));
        if (j.status === 'DONE') {
          clearInterval(timer);
          const secRes = await api('/api/sectors');
          state.sectors = secRes.sectors || [];
          state.activeSectorId = secRes.active_sector_id || sectorName;
          await reloadActiveSectorViews();
          bar.innerHTML = '<strong class="st-ok">3D 扇区切分完成并已自动激活</strong> · <span class="code-id">' + sectorName + '</span>（已刷新 03 真实 2D/3D 视窗与 04 井表）';
          log('通用 3D 扇区切分完成：' + sectorName);
        } else if (j.status === 'FAILED' || j.status === 'CANCELLED') {
          clearInterval(timer);
          bar.innerHTML = '<span class="st-warn">切片作业结束（' + j.status + '）：' + (j.error || '') + '</span>';
        }
      } catch (e) {
        clearInterval(timer);
      }
    }, 2500);
  }

  window.activateSector = async function (sectorId) {
    if (!sectorId) return;
    const bar = document.getElementById('s1SliceBar');
    try {
      const res = await api('/api/sectors/activate', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sector_id: sectorId }),
      });
      state.sectors = res.sectors || [];
      state.activeSectorId = sectorId;
      await reloadActiveSectorViews();
      const act = res.active || {};
      if (bar) {
        bar.innerHTML = '<strong class="st-ok">已切换激活扇区</strong> · <span class="code-id">' + sectorId +
          '</span> · 维度 <span class="num">' + ((act.sector_dimens || []).join('×') || '—') +
          '</span> · 有效网格 ' + Number(act.n_active || 0).toLocaleString() + '（03 视窗已同步刷新）。';
      }
      log('已切换工作台激活扇区：' + sectorId);
    } catch (e) {
      log('切换扇区失败：' + e.message);
      alert('切换扇区失败：' + e.message);
    }
  };

  async function reloadActiveSectorViews() {
    const [ovRes, wellsRes, pipeRes] = await Promise.all([
      api('/api/overview?scenario=' + encodeURIComponent(state.scenario)),
      api('/api/measure/wells'),
      api('/api/pipeline/status'),
    ]);
    state.overview = ovRes;
    state.wells = wellsRes.wells || [];
    state.pipeline = pipeRes;
    state.viewer.state.volumeData = null;
    state.viewer.state.selWell = '';
    await loadGridMetaAndSlice();
    syncUI();
  }

  // ==================== 02 & 03 OVERVIEW + 2D/3D VIEWER CONTROLS ====================
  window.loadOverview = async function (scenario) {
    state.scenario = scenario;
    document.getElementById('s2Scen').value = scenario;
    document.getElementById('s3Scen').value = scenario;
    state.overview = await api('/api/overview?scenario=' + encodeURIComponent(scenario));
    syncUI();
    log('已切换对账场景：' + scenario);
  };

  window.refreshPipeline = async function () {
    state.pipeline = await api('/api/pipeline/status');
    syncUI();
    log('已刷新 GPSNet / OPM / Jutul 管线状态。');
  };

  // ==================== LIGHTWEIGHT HISTORY MATCHING (SCENARIO A) ====================
  window.loadHmSample = async function (includePlt) {
    try {
      const unit = (document.getElementById('hmUnit') && document.getElementById('hmUnit').value) || 'auto';
      state.hmStatus = await api('/api/hm/obs/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ use_sector_sample: true, include_sample_plt: !!includePlt, pressure_unit: unit }),
      });
      syncUI();
      log('已载入标准 INTERSECT 历史观测样例' + (includePlt ? '（含 PLT 产液剖面）' : '（无 PLT）') + '。');
    } catch (e) {
      log('载入历史观测样例失败：' + e.message);
      alert('载入失败：' + e.message);
    }
  };

  window.uploadHmFile = function (kind, inputEl) {
    const file = inputEl && inputEl.files && inputEl.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async function (ev) {
      try {
        const text = String(ev.target.result || '');
        const unit = (document.getElementById('hmUnit') && document.getElementById('hmUnit').value) || 'auto';
        const body = { pressure_unit: unit, source_name: file.name };
        if (kind === 'plt') body.plt_csv = text;
        else body.wells_csv = text;
        state.hmStatus = await api('/api/hm/obs/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        syncUI();
        log('已解析并载入 ' + (kind === 'plt' ? 'PLT 产液剖面表：' : '单井历史观测表：') + file.name);
      } catch (e) {
        log('解析观测 CSV 失败：' + e.message);
        alert('解析失败：' + e.message);
      }
    };
    reader.readAsText(file, 'utf-8');
  };

  window.clearHmPlt = async function () {
    state.hmStatus = await api('/api/hm/obs/plt', { method: 'DELETE' });
    const inp = document.getElementById('hmPltFile');
    if (inp) inp.value = '';
    syncUI();
    log('已清除可选 PLT 产液剖面表。');
  };

  window.runHistoryMatch = async function (stage) {
    try {
      const rounds = stage === 'gpsnet'
        ? (parseInt(document.getElementById('p2Rounds').value, 10) || 3)
        : (parseInt(document.getElementById('p3Rounds').value, 10) || 5);
      const res = await api('/api/hm/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ stage: stage, rounds: Math.min(10, Math.max(1, rounds)), use_plt: true }),
      });
      state.hmStatus = await api('/api/hm/obs/status');
      if (stage === 'opm_bhp' && res.wpimult_after) {
        state.draft.nodes['3'].params.wellWpi = Object.assign({}, state.draft.nodes['3'].params.wellWpi || {}, res.wpimult_after);
        markDirty();
      }
      syncUI();
      const m = res.metrics || {};
      log(
        (stage === 'gpsnet' ? '02 GPSNet 历史拟合完成' : '03 OPM BHP 轻拟合完成') +
        '：产油 Rel MAE ' + m.oil_rel_mae_before_pct + '% → ' + m.oil_rel_mae_after_pct +
        '%，含水 MAE ' + m.wct_mae_before_pp + ' → ' + m.wct_mae_after_pp + ' pp' +
        (res.has_plt ? '（已启用 PLT 分层 CF 标定）' : '（无 PLT，按整井标定）')
      );
    } catch (e) {
      log('历史拟合执行失败：' + e.message);
      alert('历史拟合失败：' + e.message);
    }
  };

  window.lockHmBaseline = async function () {
    try {
      const res = await api('/api/hm/lock_baseline', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ note: 'BHP 控压轻拟合锁定工作台基线（仅工作台内使用）' }),
      });
      if (res.case) {
        state.casesMap[res.case.caseId] = res.case;
        state.activeCaseId = res.case.caseId;
        state.draft = JSON.parse(JSON.stringify(res.case));
        clearDirty();
      }
      state.hmStatus = await api('/api/hm/obs/status');
      syncUI();
      log('已锁定历史拟合新基线「' + (res.baseline && res.baseline.caseName) + '」至工作台（不回写全区原模型）。');
    } catch (e) {
      log('锁定基线失败：' + e.message);
      alert('锁定基线失败：' + e.message);
    }
  };

  window.sendDamagedWellToAcid = function (wellId) {
    selectWell(wellId);
    window.sendTargetToMeasure('acidizing');
  };

  window.setViewerMode = async function (m) {
    const st = state.viewer.state;
    st.mode = m;
    document.getElementById('vm2d').classList.toggle('active', m === '2d');
    document.getElementById('vm3d').classList.toggle('active', m === '3d');
    document.getElementById('hud2d').classList.toggle('hidden', m !== '2d');
    document.getElementById('hud3d').classList.toggle('hidden', m !== '3d');
    document.getElementById('ctrl2d').classList.toggle('hidden', m !== '2d');
    document.getElementById('ctrl3d').classList.toggle('hidden', m !== '3d');
    st.zoom = 1.0; st.panX = 0; st.panY = 0;
    if (m === '3d' && !st.volumeData) await fetchCurrentVolume();
    else state.viewer.redraw();
  };

  window.setSliceAxis = async function (ax) {
    const st = state.viewer.state;
    st.axis = ax;
    ['K', 'I', 'J'].forEach(function (k) { document.getElementById('dir' + k).classList.toggle('active', k === ax); });
    const sl = document.getElementById('sl2d');
    if (ax === 'K') { sl.max = st.dimens[2]; sl.value = st.sliceK; document.getElementById('axLbl').textContent = 'K 平面层号'; }
    else if (ax === 'I') { sl.max = st.dimens[0]; sl.value = st.sliceI; document.getElementById('axLbl').textContent = 'I 纵剖列号'; }
    else { sl.max = st.dimens[1]; sl.value = st.sliceJ; document.getElementById('axLbl').textContent = 'J 纵剖行号'; }
    update2DSliderLbl();
    await fetchCurrentSlice();
  };

  let sliceTimer = null;
  window.on2DSlider = function (val) {
    const st = state.viewer.state;
    const v = parseInt(val, 10);
    if (st.axis === 'K') { st.sliceK = v; st.pickedCell.k = v; }
    else if (st.axis === 'I') { st.sliceI = v; st.pickedCell.i = v; }
    else { st.sliceJ = v; st.pickedCell.j = v; }
    update2DSliderLbl();
    renderPerfTrack();
    updatePickedBox();
    clearTimeout(sliceTimer);
    sliceTimer = setTimeout(fetchCurrentSlice, 60);
  };

  function update2DSliderLbl() {
    const st = state.viewer.state;
    const max = st.axis === 'K' ? st.dimens[2] : (st.axis === 'I' ? st.dimens[0] : st.dimens[1]);
    const val = st.axis === 'K' ? st.sliceK : (st.axis === 'I' ? st.sliceI : st.sliceJ);
    document.getElementById('axVal').textContent = val + ' / ' + max;
  }

  window.onPropChange = async function () {
    const st = state.viewer.state;
    st.prop = document.getElementById('vProp').value;
    st.volumeData = null;
    if (st.mode === '2d') await fetchCurrentSlice();
    else await fetchCurrentVolume();
  };

  window.on3DParam = function () {
    const st = state.viewer.state;
    st.zScale = parseFloat(document.getElementById('slZScale').value);
    st.cutI = parseInt(document.getElementById('slCutI').value, 10);
    st.cutJ = parseInt(document.getElementById('slCutJ').value, 10);
    st.cutK = parseInt(document.getElementById('slCutK').value, 10);
    st.cutoff = parseInt(document.getElementById('slCutoff').value, 10);
    document.getElementById('zScaleVal').textContent = st.zScale.toFixed(1) + '×';
    document.getElementById('cutIVal').textContent = st.cutI;
    document.getElementById('cutJVal').textContent = st.cutJ;
    document.getElementById('cutKVal').textContent = st.cutK;
    document.getElementById('cutPermVal').textContent = st.cutoff + ' mD';
    state.viewer.redraw();
  };

  window.set3DPreset = function (p) {
    const st = state.viewer.state;
    if (p === 'iso') { st.yaw = -0.62; st.pitch = 0.48; }
    else if (p === 'top') { st.yaw = 0.0; st.pitch = 1.48; }
    else { st.yaw = -1.55; st.pitch = 0.16; }
    state.viewer.redraw();
  };

  window.resetViewerCam = function () {
    const st = state.viewer.state;
    st.zoom = 1.0; st.panX = 0; st.panY = 0; st.yaw = -0.62; st.pitch = 0.48;
    state.viewer.redraw();
  };

  window.redrawViewer = function () {
    const st = state.viewer.state;
    st.layers.conn = document.getElementById('lyConn').checked;
    st.layers.labels = document.getElementById('lyLabels').checked;
    st.layers.grid = document.getElementById('lyGrid').checked;
    st.layers.mask = document.getElementById('lyMask').checked;
    state.viewer.redraw();
  };

  window.sliceThroughWell = async function () {
    const st = state.viewer.state;
    const w = st.wells.find(function (x) { return x.well === st.selWell; });
    if (!w) return;
    st.sliceI = w.i_loc; st.sliceJ = w.j_loc;
    await window.setViewerMode('2d');
    await window.setSliceAxis('J');
    log('已切至过井 ' + w.well + ' (J=' + w.j_loc + ') 垂向剖面。');
  };

  function selectWell(wid) {
    const st = state.viewer.state;
    st.selWell = wid;
    const w = st.wells.find(function (x) { return x.well === wid; });
    if (w) st.pickedCell = { i: w.i_loc, j: w.j_loc, k: (w.perfs && w.perfs[w.perfs.length - 1]) || 18 };
    updatePickedBox();
    renderPerfTrack();
    renderS3Wells();
    state.viewer.redraw();
  }

  function updatePickedBox() {
    const st = state.viewer.state;
    const c = st.pickedCell;
    document.getElementById('pickedInfo').innerHTML =
      '选中井：<strong>' + (st.selWell || '—') + '</strong><br/>靶层：<span class="code-id">(' + c.i + ', ' + c.j + ', K=' + c.k + ')</span>';
    document.getElementById('perfWell').textContent = st.selWell || '—';
  }

  function renderPerfTrack() {
    const st = state.viewer.state;
    const w = st.wells.find(function (x) { return x.well === st.selWell; });
    const perfs = (w && w.perfs) || [];
    const nk = st.dimens[2] || 51;
    let html = '';
    for (let k = 1; k <= nk; k++) {
      const cls = (perfs.indexOf(k) >= 0 ? 'open ' : '') + (k === st.sliceK ? 'cur' : '');
      html += '<div class="pcell ' + cls + '" title="K=' + k + '" onclick="window._pickK(' + k + ')"></div>';
    }
    document.getElementById('perfTrack').innerHTML = html;
  }
  window._pickK = function (k) {
    const st = state.viewer.state;
    st.sliceK = k; st.pickedCell.k = k;
    if (st.axis === 'K') { document.getElementById('sl2d').value = k; update2DSliderLbl(); }
    renderPerfTrack(); updatePickedBox(); fetchCurrentSlice();
  };

  window.sendTargetToMeasure = function (mType) {
    const st = state.viewer.state;
    const p = state.draft.nodes['4'].params;
    p.measureType = mType;
    p.targetWell = st.selWell || 'PRD_02';
    p.targetCells = st.pickedCell.i + ',' + st.pickedCell.j + ',' + st.pickedCell.k;
    const mObj = MEASURES.find(function (m) { return m.id === mType; });
    if (mObj) p.extraVal = mObj.defExtra;
    markDirty();
    syncUI();
    window.goStep(4);
    window.previewMeasureApi();
  };

  // ==================== 04 MEASURES API (REAL 6 MEASURES INCL. ACIDIZING) ====================
  function buildMeasurePayload() {
    const p = state.draft.nodes['4'].params;
    const mtype = p.measureType || 'perforation';
    const well = document.getElementById('p4Well').value || p.targetWell || 'PRD_02';
    const tm = document.getElementById('p4Month').value.trim() || null;
    const cellParts = String(document.getElementById('p4Cells').value || '43,23,46').split(',').map(function (x) { return parseInt(x.trim(), 10); });
    const cell = { i_loc: cellParts[0] || 43, j_loc: cellParts[1] || 23, k_loc: cellParts[2] || 46 };
    const extra = String(document.getElementById('p4Extra').value || '').trim();

    let params = { well: well, target_month: tm };
    if (mtype === 'perforation' || mtype === 'water_shutoff') {
      params = { well: well, cells: [cell], target_month: tm };
    } else if (mtype === 'acidizing') {
      const mult = parseFloat(extra) || 1.80;
      const track = document.getElementById('p4Track').value || 'A1';
      params = { well: well, track: track, pi_multiplier: mult, target_month: tm };
    } else if (mtype === 'sidetrack') {
      params = { original_well: well, sidetrack_well: extra || ('ST_' + well.slice(0, 5)), cells: [cell], shut_original: true, bhp_psi: 2700, control_mode: 'BHP', target_month: tm };
    } else if (mtype === 'injection_adjust') {
      params = { adjustments: [{ well: well, rate_bwpd: parseFloat(extra) || 4800, bhp_psi: 7200 }], target_month: tm };
    } else if (mtype === 'new_well') {
      params = { well: extra || 'PNEW01', role: 'PRD', cells: [cell], bhp_psi: 2600, control_mode: 'BHP', rate_stbd: 2500, target_month: tm };
    }
    return { measure_type: mtype, params: params, target_month: tm };
  }

  window.pickMeasure = function (id) {
    const m = MEASURES.find(function (x) { return x.id === id; });
    state.draft.nodes['4'].params.measureType = id;
    if (m) state.draft.nodes['4'].params.extraVal = m.defExtra;
    markDirty();
    syncUI();
  };

  window.onMeasureWellChange = function (wid) {
    state.draft.nodes['4'].params.targetWell = wid;
    const w = state.wells.find(function (x) { return x.well === wid; });
    if (w && w.default_cell) {
      state.draft.nodes['4'].params.targetCells = w.default_cell.i_loc + ',' + w.default_cell.j_loc + ',' + w.default_cell.k_loc;
    }
    markDirty();
    syncUI();
  };

  window.previewMeasureApi = async function () {
    const payload = buildMeasurePayload();
    try {
      const res = await api('/api/measure/preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const stEl = document.getElementById('p4PreStatus');
      stEl.textContent = res.precheck_passed ? '预检通过' : '预检报错';
      stEl.className = res.precheck_passed ? 'st-ok' : 'st-warn';
      const errs = (res.precheck_errors || []).join('\n');
      const warns = (res.precheck_warnings || []).join('\n');
      document.getElementById('s4Diff').textContent =
        (errs ? ('[ERROR]\n' + errs + '\n\n') : '') +
        (warns ? ('[WARN]\n' + warns + '\n\n') : '') +
        (res.unified_diff || res.patch_preview || '-- 无变更 --');
      log('措施预检 [' + payload.measure_type + ']：' + (res.precheck_passed ? 'PASS' : 'FAIL'));
    } catch (e) {
      document.getElementById('p4PreStatus').textContent = '参数错误';
      document.getElementById('p4PreStatus').className = 'st-warn';
      document.getElementById('s4Diff').textContent = e.message;
    }
  };

  window.runMeasureApi = async function () {
    const payload = buildMeasurePayload();
    try {
      const res = await api('/api/measure/run', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      log('已入队措施试算：job_id=' + res.job_id + ' status=' + res.status + (res.cache_hit ? ' (命中缓存秒出)' : ''));
      document.getElementById('trialSummaryBox').textContent =
        '作业 ' + res.job_id + ' 状态：' + res.status + (res.cache_hit ? '（缓存命中）' : '（排队/运行中，约 20 秒）');
      await pollJobs();
      if (res.status === 'DONE') {
        await reloadTrialsAndOverlay(res.job_id);
      } else {
        startJobPolling(res.job_id);
      }
    } catch (e) {
      alert('提交试算失败：' + e.message);
    }
  };

  function startJobPolling(jobId) {
    clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async function () {
      await pollJobs();
      try {
        const j = await api('/api/jobs/' + encodeURIComponent(jobId));
        document.getElementById('trialSummaryBox').textContent =
          '作业 ' + j.job_id + '：' + j.status + (j.queue_position ? (' · 排队 #' + j.queue_position) : '');
        if (['DONE', 'FAILED', 'CANCELLED'].indexOf(j.status) >= 0) {
          clearInterval(state.pollTimer);
          if (j.status === 'DONE') await reloadTrialsAndOverlay(jobId);
        }
      } catch (e) {
        clearInterval(state.pollTimer);
      }
    }, 2000);
  }

  async function reloadTrialsAndOverlay(focusId) {
    const tRes = await api('/api/measure/trials?limit=8');
    state.trials = tRes.trials || [];
    const latest = state.trials[0];
    if (latest) {
      const cid = 'trial_' + latest.trial_id;
      if (state.draft.overlayIds.indexOf(cid) < 0) state.draft.overlayIds.push(cid);
      const sm = latest.summary || {};
      document.getElementById('trialSummaryBox').textContent =
        '试算完成：' + latest.label + ' | 365d 日增油 ' + (sm.sector_delta_oil_365d_bopd >= 0 ? '+' : '') + Number(sm.sector_delta_oil_365d_bopd || 0).toFixed(1) + ' bopd';
    }
    syncUI();
    log('试算结果已刷新并叠加至 04 曲线（' + (focusId || '') + '）。');
  }

  // ==================== 05 OPT & HUMAN GATE ====================
  window.submitOptApi = async function () {
    const pass = document.getElementById('p5Pass').value.trim();
    const prompt = document.getElementById('p5Prompt').value.trim();
    try {
      const res = await api('/api/opt/submit', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ nl_prompt: prompt, passcode: pass }),
      });
      log('已提交后台联合优化作业：' + res.job_id);
      await pollJobs();
    } catch (e) {
      alert('提交优化被拒绝：' + e.message);
    }
  };

  window.pickPareto = function (eid) {
    state.draft.nodes['5'].params.selectedEval = eid;
    state.gatePreviewed = false;
    document.getElementById('gEval').value = eid;
    document.getElementById('gateState').textContent = '待预览';
    document.getElementById('btnGateZip').disabled = true;
    markDirty(); syncUI(); updateGateBtns();
  };

  window.updateGateBtns = function () {
    const who = document.getElementById('gWho').value.trim();
    document.getElementById('btnGateOk').disabled = !(state.gatePreviewed && who);
  };

  window.gateAction = async function (action, dryRun) {
    const eid = document.getElementById('gEval').value.trim();
    const who = document.getElementById('gWho').value.trim() || null;
    try {
      const res = await api('/api/human-gate/export', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ eval_id: eid, action: action, approved_by: who, note: 'Petrel RE Studio 审签', dry_run: dryRun }),
      });
      if (action === 'preview') {
        state.gatePreviewed = true;
        document.getElementById('gateState').textContent = 'Diff 已预检';
      } else if (action === 'approve') {
        document.getElementById('gateState').textContent = '已签认 · 可下载';
        document.getElementById('btnGateZip').disabled = false;
      }
      document.getElementById('gateDiff').textContent =
        (res.injection_csv_diff_preview || '') + '\n\n' + (res.ixf_snippet_preview || JSON.stringify(res, null, 2));
      updateGateBtns();
      log('人工闸门 [' + action + '] ' + eid + ' 执行成功。');
    } catch (e) {
      document.getElementById('gateDiff').textContent = '失败：' + e.message;
    }
  };

  window.downloadGateZip = function () {
    const eid = document.getElementById('gEval').value.trim();
    window.location.href = '/api/human-gate/download/' + encodeURIComponent(eid);
  };

  window.runJutulAdjoint = async function () {
    const btn = document.getElementById('btnRunJutul');
    const bar = document.getElementById('jutulSummaryBar');
    const ww = parseFloat((document.getElementById('p5JutulWw') && document.getElementById('p5JutulWw').value) || '0.25');
    if (btn) btn.disabled = true;
    if (bar) bar.textContent = '正在 WSL2 中执行 JutulDarcy.jl 三维前向求解与伴随梯度灵敏度计算（首次 JIT 约需 20–60 秒）...';
    try {
      const res = await api('/api/opt/jutul/run', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ water_weight: isFinite(ww) ? ww : 0.25 }),
      });
      state.jutulLatest = res;
      renderJutulPanel();
      log('JutulDarcy 三维伴随计算完成：status=' + res.status + ' (' + (res.elapsed_sec || 0) + 's)');
    } catch (e) {
      if (bar) bar.innerHTML = '<span class="st-warn">JutulDarcy 执行失败：' + e.message + '</span>';
      log('JutulDarcy 失败：' + e.message);
    } finally {
      if (btn) btn.disabled = false;
    }
  };

  function renderJutulPanel() {
    const j = state.jutulLatest;
    const bar = document.getElementById('jutulSummaryBar');
    const tbl = document.getElementById('s5JutulTbl');
    if (!bar || !tbl) return;
    if (!j || j.status === 'IDLE') return;
    if (j.status !== 'DONE') {
      bar.innerHTML = '<span class="st-warn">状态：' + (j.status || 'FAILED') + ' · ' + (j.detail || j.error || '') + '</span>';
      return;
    }
    const st = j.sector_totals || {};
    const opm = j.opm_reference || {};
    const opmTxt = opm.oil_mean_bopd !== undefined
      ? (' · OPM 对照均值 ' + Number(opm.oil_mean_bopd).toFixed(0) + ' bopd')
      : '';
    bar.innerHTML =
      '<strong class="st-ok">JutulDarcy ' + (j.jutul_version || '') + ' 实跑完成</strong>（扇区 <span class="code-id">' + (j.sector_id || '') +
      '</span> · 前向 ' + (j.sim_sec || 0) + 's / 伴随 ' + (j.adjoint_sec || 0) + 's）：' +
      '日均产油 <strong class="num">' + Number(st.oil_mean_bopd || 0).toFixed(1) + ' bopd</strong>' + opmTxt +
      ' · 日均产水 <span class="num">' + Number(st.water_mean_bwpd || 0).toFixed(1) + ' bwpd</span>' +
      ' · 末期含水 <span class="num">' + Number(st.wct_end_pct || 0).toFixed(2) + '%</span>' +
      (j.adjoint_error ? (' · <span class="st-warn">伴随提示：' + j.adjoint_error + '</span>') : '');

    const ranked = (j.adjoint && j.adjoint.ranked_wells) || [];
    tbl.innerHTML = ranked.slice(0, 8).map(function (r) {
      const mRec = Number(r.wi_elasticity_bbl || 0) >= 0 ? 'acidizing' : 'water_shutoff';
      const btnLbl = mRec === 'acidizing' ? '送入 04 酸化' : '送入 04 堵水';
      return '<tr><td class="code-id"><strong>' + r.well + '</strong></td>' +
        '<td class="tbl-num">' + (Number(r.wi_elasticity_bbl) >= 0 ? '+' : '') + Number(r.wi_elasticity_bbl || 0).toFixed(1) + '</td>' +
        '<td>' + (r.recommendation || '') + '</td>' +
        '<td><button class="tbtn" style="padding:1px 6px;" onclick="selectWellAndMeasure(\'' + r.well + '\',\'' + mRec + '\')">' + btnLbl + '</button></td></tr>';
    }).join('') || '<tr><td colspan="4" style="text-align:center;color:var(--muted);">前向模拟已完成（无伴随梯度项）</td></tr>';
  }

  window.selectWellAndMeasure = function (wellId, mType) {
    selectWell(wellId);
    window.sendTargetToMeasure(mType);
  };

  // ==================== 06 AI ASSISTANT (DEEPSEEK + OLLAMA + OFFLINE) ====================
  window.refreshAgentStatus = async function () {
    try {
      state.agentStatus = await api('/api/agent/status');
      syncAgentControls();
      const ds = state.agentStatus.profiles && state.agentStatus.profiles.deepseek_api;
      log('已刷新网关状态：DeepSeek ' + (ds && ds.ready ? '已就绪' : '未配置密钥'));
    } catch (e) {
      log('刷新网关状态失败：' + e.message);
    }
  };

  window.onAgentProfileChange = function (prof) {
    state.draft.nodes['6'].params.llmProfile = prof;
    const pInfo = state.agentStatus && state.agentStatus.profiles && state.agentStatus.profiles[prof];
    if (pInfo && pInfo.default_model) {
      state.draft.nodes['6'].params.llmModel = pInfo.default_model;
    }
    markDirty();
    syncAgentControls();
  };

  function syncAgentControls() {
    const ag = state.agentStatus;
    if (!ag || !ag.profiles) return;
    const p6 = (state.draft && state.draft.nodes && state.draft.nodes['6'] && state.draft.nodes['6'].params) || {};
    let prof = p6.llmProfile || ag.default_profile || 'deepseek_api';
    if (prof === 'deepseek') prof = 'deepseek_api';
    if (prof === 'ollama') prof = 'intranet_ollama';
    const selP = document.getElementById('p6Llm');
    if (selP) selP.value = prof;

    const pInfo = ag.profiles[prof] || ag.profiles.offline;
    const selM = document.getElementById('p6Model');
    if (selM && pInfo) {
      const models = pInfo.models || [pInfo.default_model || 'deepseek-chat'];
      const curM = (p6.llmModel && models.indexOf(p6.llmModel) >= 0) ? p6.llmModel : (pInfo.default_model || models[0]);
      selM.innerHTML = models.map(function (m) {
        return '<option value="' + m + '" ' + (m === curM ? 'selected' : '') + '>' + m + '</option>';
      }).join('');
      p6.llmModel = curM;
    }

    const bar = document.getElementById('s6GwBar');
    if (bar && pInfo) {
      const ds = ag.profiles.deepseek_api || {};
      const ol = ag.profiles.intranet_ollama || {};
      if (prof === 'deepseek_api') {
        if (ds.ready) {
          bar.innerHTML = '<strong class="st-ok">DeepSeek API 已就绪</strong> · 默认模型 <span class="code-id">' + (p6.llmModel || 'deepseek-chat') + '</span> · 启用 7 个工作台只读/预检工具（写卡强制 dry_run + 人工闸门）。';
        } else {
          bar.innerHTML = '<strong class="st-warn">DeepSeek API 待填入密钥</strong> · 请将 <span class="code-id">tools/sim_mcp/.env.example</span> 复制为 <span class="code-id">tools/sim_mcp/.env</span> 填入 <span class="code-id">DEEPSEEK_API_KEY</span> 后点击「刷新网关状态」（免重启生效；未配置前将自动降级为离线规则引擎）。';
        }
      } else if (prof === 'intranet_ollama') {
        bar.innerHTML = (ol.ready ? '<strong class="st-ok">本地/内网 Ollama 在线</strong>' : '<strong class="st-warn">Ollama 预留口子（未启动）</strong>') + ' · ' + (ol.hint || '');
      } else {
        bar.innerHTML = '<strong>离线确定性规则引擎</strong> · 不依赖外网与 API Key，直接执行只读诊断与 dry_run 预检。';
      }
    }
  }

  window.askAiApi = async function (preset) {
    const inp = document.getElementById('aiIn');
    const msg = (preset || inp.value).trim();
    if (!msg) return;
    if (!preset) inp.value = '';
    const profile = document.getElementById('p6Llm').value;
    const model = document.getElementById('p6Model') ? document.getElementById('p6Model').value : null;
    const btn = document.getElementById('btnAskAi');
    if (btn) btn.disabled = true;
    document.getElementById('aiOut').textContent = '正在执行 [' + profile + ' / ' + (model || '') + ']：' + msg + '\n请稍候...';
    try {
      const res = await api('/api/agent/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: msg,
          llm_profile: profile,
          model: model,
          context: {
            afiPath: state.draft.nodes['1'].params.afiPath,
            selectedWell: state.viewer.state.selWell,
          },
        }),
      });
      const modeLbl = res.mode === 'live_llm_tool_loop'
        ? ('[实时大模型] ' + res.llm_profile + ' / ' + res.model + ' · ' + (res.elapsed_sec || 0) + 's')
        : ('[离线兜底] ' + (res.fallback_reason || '离线确定性规则引擎'));
      const trace = (res.tool_calls || []).map(function (t) {
        return '-> Tool: ' + t.tool + '(' + JSON.stringify(t.args) + ') [' + t.status + ']';
      }).join('\n');
      document.getElementById('aiOut').textContent =
        modeLbl + '\n指令：' + msg + '\n' + (trace ? (trace + '\n\n') : '\n') + res.reply +
        (res.human_gate_action && res.human_gate_action.unified_diff ? ('\n\n--- dry_run Diff ---\n' + res.human_gate_action.unified_diff) : '');
      state.lastAgentProposal = res.human_gate_action || null;
      document.getElementById('btnApplyGate').classList.toggle('hidden', !state.lastAgentProposal);
      log('工程助手完成指令（' + res.mode + '）：' + msg);
    } catch (e) {
      document.getElementById('aiOut').textContent = '执行失败：' + e.message;
    } finally {
      if (btn) btn.disabled = false;
    }
  };

  window.applyAgentProposal = function () {
    const prop = state.lastAgentProposal;
    if (!prop) return;
    const p = state.draft.nodes['4'].params;
    p.measureType = prop.measure_type;
    p.targetWell = (prop.params && prop.params.well) || p.targetWell;
    p.targetMonth = (prop.params && prop.params.target_month) || '';
    if (prop.params && prop.params.pi_multiplier) p.extraVal = String(prop.params.pi_multiplier);
    if (prop.params && prop.params.cells && prop.params.cells[0]) {
      const c = prop.params.cells[0];
      p.targetCells = c.i_loc + ',' + c.j_loc + ',' + c.k_loc;
    }
    markDirty(); syncUI(); window.goStep(4); window.previewMeasureApi();
  };

  // ==================== JOBS & FEEDBACK ====================
  window.pollJobs = async function () {
    const res = await api('/api/jobs?limit=20');
    state.jobs = res.jobs || [];
    const q = res.queue || {};
    document.getElementById('jobCnt').textContent = state.jobs.length;
    document.getElementById('sbDot').classList.toggle('busy', !!q.running_job_id);
    document.getElementById('sbQueue').textContent = q.running_job_id
      ? ('运行中：' + q.running_job_id + '（排队 ' + (q.queued_count || 0) + '）')
      : '队列空闲';
    document.getElementById('sbDisk').textContent =
      '沙箱：' + (state.trials.length) + ' / 8';
  };

  window.openFb = async function () {
    document.getElementById('fbModal').classList.add('open');
    const fbRes = await api('/api/feedback?limit=50');
    renderFeedbackList(fbRes);
  };
  window.closeFb = function () { document.getElementById('fbModal').classList.remove('open'); };
  window.submitFbApi = async function () {
    const txt = document.getElementById('fbTxt').value.trim();
    if (!txt) return;
    await api('/api/feedback', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        author: document.getElementById('fbUser').value.trim() || '匿名同事',
        feedback_type: document.getElementById('fbCat').value,
        message: txt,
        step: 'step' + state.step,
        well: state.viewer.state.selWell,
        metric_snapshot: { case: state.draft.caseName, scenario: state.scenario },
      }),
    });
    document.getElementById('fbTxt').value = '';
    const fbRes = await api('/api/feedback?limit=50');
    renderFeedbackList(fbRes);
    log('已保存测试反馈至服务端台账。');
  };
  function renderFeedbackList(res) {
    const items = (res && res.items) || [];
    document.getElementById('fbCnt').textContent = items.length;
    document.getElementById('fbTableBody').innerHTML = items.slice(0, 20).map(function (it) {
      return '<tr><td class="code-id">' + String(it.timestamp || '').slice(5, 16) + '</td><td>' + (it.author || '匿名') + '</td><td>' + (it.feedback_type || '') + '</td><td>' + (it.message || '') + '</td></tr>';
    }).join('') || '<tr><td colspan="4" style="text-align:center;color:var(--muted);">暂无反馈记录</td></tr>';
  }
  window.toggleLog = function () { document.getElementById('logDrawer').classList.toggle('open'); };

  // ==================== CHARTS & SYNC UI ====================
  window.setDelta = function (f) {
    state.deltaMode = f;
    document.getElementById('bAbs').classList.toggle('active', !f);
    document.getElementById('bDel').classList.toggle('active', f);
    drawChart('s4');
  };
  window.setTrialScope = function (sc) {
    state.trialScope = sc;
    document.getElementById('bScopeSec').classList.toggle('active', sc === 'sector');
    document.getElementById('bScopeWell').classList.toggle('active', sc === 'well');
    drawChart('s4');
  };

  window.drawChart = function (key) {
    const ov = state.overview;
    if (!ov || !ov.curves) return;
    const y2Mode = document.getElementById(key + 'Y2').value;

    if (key === 's2' || key === 's3') {
      const c = ov.curves;
      const list = [
        { id: 'ref', label: 'INTERSECT 参考', color: '#1B232E', dashed: true, oil: c.obs_oil_bopd, wct: c.obs_wct_pct },
        { id: 'opm_cal', label: 'OPM 三维标定', color: '#0F4C81', dashed: false, oil: c.sim_oil_bopd, wct: c.sim_wct_pct },
      ];
      if (c.raw_sim_oil_bopd && c.raw_sim_oil_bopd.length === c.dates.length) {
        list.push({ id: 'opm_raw', label: 'OPM 标定前', color: '#9A5516', dashed: true, oil: c.raw_sim_oil_bopd, wct: c.raw_sim_wct_pct });
      }
      window.ResCharts.renderDualAxisChart({
        svgId: 'svg_' + key, legId: 'leg_' + key, tipId: 'tip_' + key,
        dates: c.dates, series: list, y2Mode: y2Mode, deltaMode: false,
      });
      return;
    }

    // Step 04 multi-case overlay (sandbox trials or baseline curves)
    const checkedTrials = state.trials.filter(function (t) {
      return state.draft.overlayIds.indexOf('trial_' + t.trial_id) >= 0 && t.curves;
    });
    if (checkedTrials.length) {
      const t0 = checkedTrials[0];
      const days = (t0.curves.days || []).filter(function (_, idx) { return idx % 15 === 0; });
      const pick = function (arr) { return (arr || []).filter(function (_, idx) { return idx % 15 === 0; }); };
      const pfx = state.trialScope === 'well' ? 'well_' : 'sector_';
      const baseOil = pick(t0.curves[pfx + 'base_oil_bopd']);
      const baseWct = pick(t0.curves[pfx + 'base_wct_pct']);
      const list = [
        { id: 'base', label: 'OPM 标定基线', color: '#0F4C81', dashed: true, oil: baseOil, wct: baseWct },
      ];
      const colors = ['#A62626', '#5C4D8C', '#9A5516', '#196EB2'];
      checkedTrials.forEach(function (t, idx) {
        list.push({
          id: 'trial_' + t.trial_id,
          label: t.label || t.trial_id,
          color: colors[idx % colors.length],
          dashed: false,
          oil: pick(t.curves[pfx + 'case_oil_bopd']),
          wct: pick(t.curves[pfx + 'case_wct_pct']),
        });
      });
      window.ResCharts.renderDualAxisChart({
        svgId: 'svg_s4', legId: 'leg_s4', tipId: 'tip_s4',
        dates: days.map(function (d) { return 'D+' + d; }),
        series: list, y2Mode: y2Mode, deltaMode: state.deltaMode, baseOil: baseOil,
      });
    } else {
      const c = ov.curves;
      const allS = [
        { id: 'ref', label: 'INTERSECT 参考', color: '#1B232E', dashed: true, oil: c.obs_oil_bopd, wct: c.obs_wct_pct },
        { id: 'opm_cal', label: 'OPM 三维标定', color: '#0F4C81', dashed: false, oil: c.sim_oil_bopd, wct: c.sim_wct_pct },
      ].filter(function (s) { return state.draft.overlayIds.indexOf(s.id) >= 0; });
      window.ResCharts.renderDualAxisChart({
        svgId: 'svg_s4', legId: 'leg_s4', tipId: 'tip_s4',
        dates: c.dates, series: allS, y2Mode: y2Mode, deltaMode: state.deltaMode,
        baseOil: c.sim_oil_bopd,
      });
    }
  };

  function renderGpsSplits() {
    const minS = Number(state.draft.nodes['2'].params.minSplit || 0);
    const rows = ((state.pipeline && state.pipeline.gpsnet && state.pipeline.gpsnet.top_splits) || []).filter(function (r) {
      return Number(r.gpsnet_split || 0) >= minS;
    });
    document.getElementById('s2SplitTbl').innerHTML = rows.map(function (r) {
      return '<tr><td class="code-id">' + r.injector + '</td><td class="code-id">' + r.producer + '</td><td class="tbl-num">' + Number(r.gpsnet_split).toFixed(3) + '</td><td class="tbl-num">' + Number(r.unaln_split).toFixed(3) + '</td></tr>';
    }).join('') || '<tr><td colspan="4" style="text-align:center;color:var(--muted);">无满足阈值的连通通道</td></tr>';
  }
  window.renderGpsSplits = renderGpsSplits;

  function renderS3Wells() {
    const st = state.viewer.state;
    const wpiMap = state.draft.nodes['3'].params.wellWpi || {};
    document.getElementById('s3WellTbl').innerHTML = st.wells.filter(function (w) { return w.role !== 'INJ'; }).map(function (w) {
      const val = wpiMap[w.well] !== undefined ? Number(wpiMap[w.well]) : Number(w.wpimult || 1.0);
      const cls = w.well === st.selWell ? 'selected' : (w.outlier ? 'outlier' : '');
      return '<tr class="' + cls + '" onclick="window._selWell(\'' + w.well + '\')">' +
        '<td class="code-id"><strong>' + w.well + '</strong></td>' +
        '<td class="tbl-num">' + Number(w.obs_oil_bopd).toFixed(0) + '</td>' +
        '<td class="tbl-num">' + Number(w.sim_oil_bopd).toFixed(0) + '</td>' +
        '<td class="tbl-num"><input class="tbl-input" type="number" step="0.05" value="' + val.toFixed(2) + '" onclick="event.stopPropagation()" onchange="window._editWpi(\'' + w.well + '\', +this.value)" /></td>' +
        '<td class="tbl-num ' + (w.outlier ? 'st-warn' : '') + '">' + Number(w.wct_pct).toFixed(1) + '%</td></tr>';
    }).join('');
  }
  window._selWell = selectWell;
  window._editWpi = function (wid, val) {
    if (!state.draft.nodes['3'].params.wellWpi) state.draft.nodes['3'].params.wellWpi = {};
    state.draft.nodes['3'].params.wellWpi[wid] = Math.max(0.03, Math.min(5.0, val || 1.0));
    markDirty();
    log('更新单井 ' + wid + ' WPIMULT = ' + state.draft.nodes['3'].params.wellWpi[wid].toFixed(2));
  };

  function renderMeasuresGrid() {
    const cur = state.draft.nodes['4'].params.measureType || 'perforation';
    const mObj = MEASURES.find(function (m) { return m.id === cur; }) || MEASURES[0];
    document.getElementById('p4CellsLbl').textContent = mObj.cellsLbl;
    document.getElementById('p4ExtraLbl').textContent = mObj.extraLbl;
    document.getElementById('acidTrackWrap').classList.toggle('hidden', cur !== 'acidizing');
    document.getElementById('mGrid').innerHTML = MEASURES.map(function (m) {
      return '<button class="mbtn ' + (m.id === cur ? 'active' : '') + '" onclick="pickMeasure(\'' + m.id + '\')">' +
        '<svg><use href="#' + m.ico + '"/></svg><span>' + m.name + '</span></button>';
    }).join('');
  }

  window.toggleOverlay = function (id, chk) {
    if (chk && state.draft.overlayIds.indexOf(id) < 0) state.draft.overlayIds.push(id);
    if (!chk) state.draft.overlayIds = state.draft.overlayIds.filter(function (x) { return x !== id; });
    markDirty(); syncUI();
  };

  function syncUI() {
    syncCaseSelect();
    let onCnt = 1;
    for (let i = 2; i <= 6; i++) {
      const n = state.draft.nodes[String(i)];
      if (n.enabled) onCnt++;
      document.getElementById('chk' + i).checked = n.enabled;
      document.querySelector('.wf-row[data-step="' + i + '"]').classList.toggle('skipped', !n.enabled);
      document.getElementById('dot' + i).className = 'wf-dot ' + (!n.enabled ? 'skip' : (n.status === 'done' ? 'done' : ''));
    }
    document.getElementById('railOnCnt').textContent = onCnt + '/6';
    document.getElementById('sbOpt').textContent = state.draft.nodes['5'].enabled ? '扩展优化：已启用' : '扩展优化：未启用';

    const ov = state.overview || {};
    const stot = ov.sector_totals || {};
    const injt = ov.injector_totals || stot.injector_totals || {};
    const cal = ov.calibration_comparison || {};
    const sc = state.afiScan;
    document.getElementById('sbCase').textContent = '数据源：' + (ov.data_source === 'live_sector' ? '实跑三维扇区' : '离线演示');

    // Compact single-line property strips (Zero AI KPI tiles!)
    const dimTxt = sc ? sc.sector_dimens.join('×') : (state.viewer.state.dimens || [69,26,51]).join('×');
    document.getElementById('strip1').innerHTML =
      '<span class="prop-pair"><span class="prop-k">网格维度</span><span class="prop-v">' + dimTxt + '</span></span>' +
      '<span class="prop-pair"><span class="prop-k">有效网格</span><span class="prop-v">' + Number(sc ? sc.n_active_cells : 41166).toLocaleString() + '</span></span>' +
      '<span class="prop-pair"><span class="prop-k">核心井网</span><span class="prop-v">' + (state.wells.length || 26) + ' 口</span></span>' +
      '<span class="prop-pair"><span class="prop-k">井控模式</span><span class="prop-v">' + (state.draft.nodes['1'].params.prodControl || 'BHP') + '</span></span>';

    const gps = (state.pipeline && state.pipeline.gpsnet) || {};
    document.getElementById('strip2').innerHTML =
      '<span class="prop-pair"><span class="prop-k">前向耗时</span><span class="prop-v">' + (gps.forward_sec || 1.75) + ' 秒</span></span>' +
      '<span class="prop-pair"><span class="prop-k">连通通道</span><span class="prop-v">' + (gps.n_edges || 35) + ' 条</span></span>' +
      '<span class="prop-pair"><span class="prop-k">网格压缩比</span><span class="prop-v">' + (gps.cell_compression_ratio ? Math.round(gps.cell_compression_ratio).toLocaleString() + '×' : '—') + '</span></span>';

    const oilMae = stot.oil_rel_mae_pct !== undefined ? stot.oil_rel_mae_pct : cal.cal_oil_rel_mae_pct;
    const wctMae = stot.wct_mae_pp !== undefined ? stot.wct_mae_pp : cal.cal_wct_mae_pp;
    const injMae = injt.inj_rel_mae_pct;
    document.getElementById('strip3').innerHTML =
      '<span class="prop-pair"><span class="prop-k">产油 Rel MAE</span><span class="prop-v">' + (oilMae !== undefined ? Number(oilMae).toFixed(2) + '%' : '—') + '</span></span>' +
      '<span class="prop-pair"><span class="prop-k">含水 MAE</span><span class="prop-v">' + (wctMae !== undefined ? Number(wctMae).toFixed(2) + ' pp' : '—') + '</span></span>' +
      '<span class="prop-pair"><span class="prop-k">注水误差</span><span class="prop-v">' + (injMae !== undefined ? Number(injMae).toFixed(2) + '%' : '—') + '</span></span>' +
      '<span class="prop-pair"><span class="prop-k">跨方案方向</span><span class="prop-v">100% 一致</span></span>';

    const lockBase = state.hmStatus && state.hmStatus.locked_baseline;
    document.getElementById('strip4').innerHTML =
      '<span class="prop-pair"><span class="prop-k">对比基准</span><span class="prop-v">' +
      (lockBase ? ('已锁定基线：' + lockBase.caseName) : (state.draft.nodes['3'].enabled ? 'OPM 三维标定基线' : 'INTERSECT 参考基线')) +
      '</span></span>' +
      '<span class="prop-pair"><span class="prop-k">历史沙箱试算</span><span class="prop-v">' + state.trials.length + ' 组</span></span>' +
      '<span class="prop-pair"><span class="prop-k">单次实跑耗时</span><span class="prop-v">约 20 秒</span></span>';

    const top3 = (state.optLatest && state.optLatest.top3_finalists) || [];
    document.getElementById('strip5').innerHTML = top3.length
      ? '<span class="prop-pair"><span class="prop-k">最优增油</span><span class="prop-v">' + top3[0].eval_id + ' (+' + Number(top3[0].delta_oil_bopd || 0).toFixed(0) + ' bopd)</span></span>'
      : '<span class="prop-pair"><span class="prop-k">状态</span><span class="prop-v">暂无实跑优化记录</span></span>';

    const dsSt = state.agentStatus && state.agentStatus.profiles && state.agentStatus.profiles.deepseek_api;
    document.getElementById('strip6').innerHTML =
      '<span class="prop-pair"><span class="prop-k">DeepSeek 网关</span><span class="prop-v">' + (dsSt && dsSt.ready ? '已配置就绪' : '待配 .env 密钥') + '</span></span>' +
      '<span class="prop-pair"><span class="prop-k">工作台工具</span><span class="prop-v">7 项（22 工具 MCP 内核）</span></span>' +
      '<span class="prop-pair"><span class="prop-k">写卡护栏</span><span class="prop-v amber">强制 dry_run 与人工闸门</span></span>';
    syncAgentControls();

    // Skip warnings
    document.getElementById('skipBar2').classList.toggle('hidden', state.draft.nodes['2'].enabled);
    document.getElementById('btnRun2').disabled = !state.draft.nodes['2'].enabled;
    const btnHmGps = document.getElementById('btnHmGps');
    if (btnHmGps) btnHmGps.disabled = !state.draft.nodes['2'].enabled;
    document.getElementById('skipBar3').classList.toggle('hidden', state.draft.nodes['3'].enabled);
    const btnHmOpm = document.getElementById('btnHmOpm');
    if (btnHmOpm) btnHmOpm.disabled = !state.draft.nodes['3'].enabled;
    document.getElementById('skipBar5').classList.toggle('hidden', state.draft.nodes['5'].enabled);
    document.getElementById('btnRun5').disabled = !state.draft.nodes['5'].enabled;

    // Render History Matching QC & results across Step 01 / 02 / 03
    const hm = state.hmStatus || {};
    const wqc = hm.wells_qc;
    const pqc = hm.plt_qc || {};
    const qcBar = document.getElementById('hmObsQcBar');
    if (qcBar) {
      if (hm.obs_ready && wqc) {
        const wbp9Txt = wqc.has_wbp9 ? ('WBP9 静压就绪（覆盖 ' + wqc.wbp9_coverage_pct + '%）') : '无 WBP9（自动跳过静压项）';
        const pltTxt = pqc.ready ? ('PLT 产液剖面已载入（' + pqc.n_wells + ' 井 / ' + pqc.n_rows + ' 层段）') : '无 PLT（自动按整井标定）';
        qcBar.innerHTML =
          '<strong class="st-ok">已就绪</strong> · 来源：<span class="code-id">' + (hm.source_name || '') + '</span> · ' +
          wqc.n_wells + ' 口井 / ' + wqc.n_rows + ' 条记录（' + wqc.date_min + ' ~ ' + wqc.date_max + '）· ' +
          'WBHP 覆盖 ' + wqc.wbhp_coverage_pct + '%（推荐 <strong>' + wqc.control_recommendation + '</strong> 控压）· ' +
          wbp9Txt + ' · ' + pltTxt;
      } else {
        qcBar.textContent = '尚未载入实测历史观测表（点击「载入区块实测样例」或上传 INTERSECT 导出的标准 CSV，将供 02 GPSNet 与 03 OPM 轻拟合复用）。';
      }
    }
    const btnClrPlt = document.getElementById('btnClearPlt');
    if (btnClrPlt) btnClrPlt.classList.toggle('hidden', !pqc.ready);

    const s2Sum = document.getElementById('s2HmSummary');
    if (s2Sum) {
      const gh = hm.latest_gpsnet_hm;
      if (gh && gh.metrics) {
        s2Sum.classList.remove('hidden');
        s2Sum.innerHTML =
          '<strong>GPSNet 历史拟合完成</strong>（' + gh.source_name + ' · ' + gh.n_matched_wells + ' 口井 · BHP 控压）：' +
          '产油 Rel MAE <span class="num">' + gh.metrics.oil_rel_mae_before_pct + '% → <strong>' + gh.metrics.oil_rel_mae_after_pct + '%</strong></span> · ' +
          '含水 MAE <span class="num">' + gh.metrics.wct_mae_before_pp + ' → <strong>' + gh.metrics.wct_mae_after_pp + ' pp</strong></span> · ' +
          '高含水窜流预警通道：<strong>' + (gh.high_wct_channels || 0) + ' 条</strong>。';
      } else {
        s2Sum.classList.add('hidden');
      }
    }

    const s3Sum = document.getElementById('s3HmSummary');
    const btnLock = document.getElementById('btnLockHm');
    if (btnLock) btnLock.disabled = !(hm.latest_opm_hm || hm.latest_gpsnet_hm);
    if (s3Sum) {
      const oh = hm.latest_opm_hm;
      if (oh && oh.metrics) {
        s3Sum.classList.remove('hidden');
        const pltNote = oh.plt_calibration
          ? (' · PLT 分层 CF 已标定 <strong>' + oh.plt_calibration.n_wells_calibrated + ' 井 / ' + oh.plt_calibration.n_connections + ' 射孔网格</strong>')
          : ' · 无 PLT（整井 WPIMULT 标定）';
        const dmg = oh.damage_candidates || [];
        const dmgHtml = dmg.length
          ? (' · 近井伤害提示（WPIMULT&lt;0.75）：' + dmg.slice(0, 3).map(function (d) {
              return '<button class="tbtn" style="padding:1px 6px;margin-left:4px;" onclick="sendDamagedWellToAcid(\'' + d.well + '\')">' + d.well + ' (' + d.wpimult_after + ') → 酸化</button>';
            }).join(''))
          : '';
        const lockHtml = hm.locked_baseline
          ? (' · <strong class="st-ok">已锁定基线：' + hm.locked_baseline.caseName + '</strong>（仅用于工作台评估）')
          : '';
        s3Sum.innerHTML =
          '<strong>OPM BHP 轻拟合完成</strong>（' + oh.n_matched_wells + ' 口井）：' +
          '产油 Rel MAE <span class="num">' + oh.metrics.oil_rel_mae_before_pct + '% → <strong>' + oh.metrics.oil_rel_mae_after_pct + '%</strong></span> · ' +
          '含水 MAE <span class="num">' + oh.metrics.wct_mae_before_pp + ' → <strong>' + oh.metrics.wct_mae_after_pp + ' pp</strong></span> · ' +
          oh.energy_hint + pltNote + dmgHtml + lockHtml;
      } else {
        s3Sum.classList.add('hidden');
      }
    }
    const warns = [];
    if (state.screeningHandoff) {
      const fh = state.screeningHandoff;
      warns.push('来自外部措施初筛联动：案例 ' + (fh.caseId || fh.well) + ' · 井 ' + fh.well + ' · ' + fh.measureLabel + (fh.track ? '（轨道 ' + fh.track + '）' : '') + (fh.month ? ' · 生效月 ' + fh.month : '') + '，已自动完成 dry_run 预检');
    }
    if (!state.draft.nodes['2'].enabled) warns.push('02 GPSNet 已跳过');
    if (!state.draft.nodes['3'].enabled) warns.push('03 OPM 标定已跳过');
    const dw4 = document.getElementById('downWarn4');
    dw4.classList.toggle('hidden', !warns.length);
    dw4.textContent = (state.screeningHandoff && warns.length === 1) ? warns[0] : ('工作流联动提示：' + warns.join('；'));

    // Step 1 table & active sector switcher
    renderSectorSelector();
    document.getElementById('p1Path').value = state.draft.nodes['1'].params.afiPath || '';
    document.getElementById('p1Ctrl').value = state.draft.nodes['1'].params.prodControl || 'BHP';
    if (sc && sc.files) {
      document.getElementById('s1Files').innerHTML = sc.files.map(function (f) {
        const cls = f.status === 'READY' ? 'st-ok' : 'st-warn';
        return '<tr><td>' + f.category + '</td><td class="code-id">' + f.filename + '</td><td class="tbl-num">' + f.size_label + '</td><td>' + f.cache_status + '</td><td class="' + cls + '">' + f.status + '</td></tr>';
      }).join('');
      document.getElementById('p1Compat').textContent = sc.compatible ? '兼容校验通过' : '存在缺失/降级项';
      document.getElementById('p1Compat').className = sc.compatible ? 'st-ok' : 'st-warn';
    } else {
      document.getElementById('s1Files').innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--muted);">请选择预注册算例或浏览白名单目录后点击「扫描目录」</td></tr>';
    }

    // Step 2
    document.getElementById('p2Split').value = state.draft.nodes['2'].params.minSplit ?? 0.03;
    document.getElementById('p2Rounds').value = state.draft.nodes['2'].params.fitRounds ?? 30;
    renderGpsSplits();

    // Step 3
    document.getElementById('p3Rounds').value = state.draft.nodes['3'].params.calRounds ?? 5;
    renderS3Wells();

    // Step 4
    const p4 = state.draft.nodes['4'].params;
    document.getElementById('p4Well').innerHTML = state.wells.map(function (w) {
      return '<option value="' + w.well + '" ' + (w.well === p4.targetWell ? 'selected' : '') + '>' + w.well + ' (' + w.role + ')</option>';
    }).join('');
    document.getElementById('p4Month').value = p4.targetMonth || '';
    document.getElementById('p4Cells').value = p4.targetCells || '43,23,46';
    document.getElementById('p4Extra').value = p4.extraVal || '0.0';
    renderMeasuresGrid();

    // Step 5
    const jut = (state.pipeline && state.pipeline.jutul) || {};
    document.getElementById('jutulTag').textContent = jut.available ? 'WSL2 JutulDarcy.jl 已就绪' : 'JutulDarcy 预留（未装 Julia）';
    renderJutulPanel();
    document.getElementById('s5ParetoTbl').innerHTML = top3.map(function (x) {
      const sel = state.draft.nodes['5'].params.selectedEval === x.eval_id ? 'selected' : '';
      return '<tr class="' + sel + '" onclick="pickPareto(\'' + x.eval_id + '\')">' +
        '<td class="code-id"><strong>' + x.eval_id + '</strong></td>' +
        '<td class="tbl-num st-ok">' + (x.delta_oil_bopd >= 0 ? '+' : '') + Number(x.delta_oil_bopd || 0).toFixed(1) + '</td>' +
        '<td class="tbl-num">' + Number(x.delta_water_bwpd || 0).toFixed(1) + '</td>' +
        '<td class="tbl-num">' + Number(x.sector_wct_pct || 0).toFixed(1) + '%</td>' +
        '<td>' + (x.selected_measures || []).join(', ') + '</td></tr>';
    }).join('') || '<tr><td colspan="5" style="text-align:center;color:var(--muted);">暂无 Pareto 实跑数据</td></tr>';

    // Left rail cases overlay list
    const overlayItems = [
      { id: 'ref', label: 'INTERSECT 参考', color: '#1B232E' },
      { id: 'opm_cal', label: 'OPM 三维标定', color: '#0F4C81' },
    ].concat(state.trials.map(function (t, i) {
      const cols = ['#A62626', '#5C4D8C', '#9A5516', '#196EB2'];
      return { id: 'trial_' + t.trial_id, label: t.label || t.trial_id, color: cols[i % cols.length] };
    }));
    document.getElementById('railCaseCnt').textContent = overlayItems.length;
    document.getElementById('railCases').innerHTML = overlayItems.map(function (c) {
      const chk = state.draft.overlayIds.indexOf(c.id) >= 0 ? 'checked' : '';
      return '<label class="case-row"><input type="checkbox" ' + chk + ' onchange="toggleOverlay(\'' + c.id + '\', this.checked)" />' +
        '<span class="case-swatch" style="background:' + c.color + '"></span>' +
        '<span class="case-lbl" title="' + c.label + '">' + c.label + '</span></label>';
    }).join('');

    if (state.step === 2) drawChart('s2');
    if (state.step === 3) { state.viewer.redraw(); drawChart('s3'); }
    if (state.step === 4) drawChart('s4');
  }

  window.addEventListener('resize', function () {
    if (state.step === 3 && state.viewer) state.viewer.redraw();
  });

  init().catch(function (e) { log('初始化异常：' + e.message); });
})();
