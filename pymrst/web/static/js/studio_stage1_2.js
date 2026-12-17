(function (global) {
  "use strict";

  function esc(v) {
    if (v === null || v === undefined) return "";
    return String(v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmt(v, d) {
    if (v === null || v === undefined || v === "") return "—";
    const n = Number(v);
    if (!Number.isFinite(n)) return esc(String(v));
    if (typeof d === "number") return n.toFixed(d);
    if (Math.abs(n) < 0.001 && n !== 0) return n.toExponential(2);
    return Number(n.toFixed(4)).toString();
  }

  async function refreshProjectArtifacts(store, pid) {
    const data = await global.WorkbenchApi.apiFetch("/api/projects/" + encodeURIComponent(pid) + "/artifacts");
    store.setArtifacts(data.artifacts || []);
    return data.artifacts || [];
  }

  function showTelemetry(label, pct, logs) {
    const strip = document.getElementById("studio-telemetry-strip");
    const lblEl = document.getElementById("studio-telemetry-label");
    const fill = document.getElementById("studio-progress-fill");
    const logEl = document.getElementById("studio-telemetry-log");
    if (!strip) return;
    strip.classList.remove("hidden");
    if (lblEl) lblEl.textContent = label || "计算中...";
    if (fill) fill.style.width = Math.max(0, Math.min(100, Number(pct) || 0)) + "%";
    if (logEl && Array.isArray(logs)) logEl.textContent = logs.join("\n");
  }

  function hideTelemetry() {
    const strip = document.getElementById("studio-telemetry-strip");
    if (strip) strip.classList.add("hidden");
  }

  /* ==================== STAGE 0: Deck Import & Auditor ==================== */
  function renderStage0(host, store) {
    const st = store.getState();
    const proj = st.activeProject;
    if (!proj) {
      host.innerHTML =
        '<div class="card"><div class="card-header"><div><h3>Stage 0 · 真实油藏模型与观测数据接入</h3>' +
        '<p class="muted-text">请先创建或选择一个工程项目，再导入 ECLIPSE `.DATA`/`.INC`/`.GRDECL` 模型。</p></div>' +
        '<button type="button" class="btn btn-primary" id="studio-btn-open-new-project">+ 新建真实模型项目</button></div></div>';
      return;
    }

    const deckOut = st.stageOutputs.stage0_deck || null;
    const deckArt = store.getLatestArtifact("deck_model");
    const wells = (deckOut && deckOut.schedule_summary && deckOut.schedule_summary.wells) ||
      (deckArt && deckArt.summary_meta && deckArt.summary_meta.schedule_summary && deckArt.summary_meta.schedule_summary.wells) || [];
    const warnings = (deckOut && deckOut.audit_warnings) ||
      (deckArt && deckArt.summary_meta && deckArt.summary_meta.audit_warnings) || [];
    const gs = (deckOut && deckOut.grid_summary) ||
      (deckArt && deckArt.summary_meta && deckArt.summary_meta.grid_summary) || null;

    host.innerHTML =
      '<div class="studio-stage-grid">' +
        '<div class="card">' +
          '<div class="card-header">' +
            '<div><h3>Stage 0 · ECLIPSE 模型导入与体检 (`pymrst/io/`)</h3>' +
            '<p class="muted-text">项目: <code>' + esc(proj.project_id) + '</code> · 解析前自动递归执行 `INCLUDE` 路径穿越安全扫描</p></div>' +
            '<div class="run-buttons">' +
              '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-import-demo-deck" data-testid="studio-btn-import-demo-deck">导入示范 .DATA + PERM.INC</button>' +
              '<button type="button" class="btn btn-secondary btn-sm" id="studio-btn-import-egg-deck">尝试导入 Egg 3D</button>' +
            "</div>" +
          "</div>" +
          '<div class="params-grid">' +
            '<div class="form-field"><label class="field-label">上传 .DATA / .INC / .GRDECL 文件组</label>' +
              '<input type="file" id="studio-deck-files" name="studio_deck_files" multiple class="form-control" accept=".data,.DATA,.inc,.INC,.grdecl,.GRDECL,.txt" /></div>' +
            '<div class="form-field"><label class="field-label">主入口文件名 (`entry_filename`)</label>' +
              '<input type="text" id="studio-deck-entry" name="studio_deck_entry" class="form-control" placeholder="例如 REAL_MINI.DATA" /></div>' +
            '<div class="form-field"><label class="field-label">截断时间步数 (`step_limit`, 可选)</label>' +
              '<input type="number" id="studio-deck-step-limit" name="studio_deck_step_limit" class="form-control" min="1" placeholder="全周期留空" /></div>' +
            '<div class="form-field"><label class="field-label">本地 `uploads/` 相对路径 (可选)</label>' +
              '<input type="text" id="studio-deck-rel-path" name="studio_deck_rel_path" class="form-control" placeholder="例如 REAL_MINI.DATA" /></div>' +
          "</div>" +
          '<div class="run-buttons" style="margin-top:12px;">' +
            '<button type="button" class="btn btn-secondary" id="studio-btn-upload-deck">解析上传模型并审计</button>' +
            (deckArt ? '<button type="button" class="btn btn-primary" id="studio-btn-goto-stage1">下一步：导入观测数据 &amp; 拟合 (Stage 1) →</button>' : "") +
          "</div>" +
          '<div class="inline-alert hidden" id="studio-stage0-error" role="alert" style="margin-top:10px;"></div>' +
        "</div>" +
        (deckArt ? (
          '<div class="studio-two-col">' +
            '<div class="card">' +
              '<div class="card-header"><h3>Deck 体检警告与就绪度 (`audit_warnings`)</h3><span class="badge badge-ok">' + esc(deckArt.artifact_id) + "</span></div>" +
              (gs ? '<div class="kpi-cards-grid" style="margin-bottom:10px;">' +
                '<div class="kpi-card"><div class="kpi-label">有效网格数</div><div class="kpi-value">' + esc(gs.n_active_cells) + " / " + esc(gs.n_total_cells) + "</div></div>" +
                '<div class="kpi-card"><div class="kpi-label">维数</div><div class="kpi-value">' + esc((gs.cart_dims || []).join("×")) + "</div></div>" +
                '<div class="kpi-card"><div class="kpi-label">渗透率范围 [mD]</div><div class="kpi-value">' + fmt(gs.permx_min_md, 1) + "~" + fmt(gs.permx_max_md, 1) + "</div></div>" +
                '<div class="kpi-card"><div class="kpi-label">平均孔隙度</div><div class="kpi-value">' + fmt(gs.poro_mean, 3) + "</div></div>" +
              "</div>" : "") +
              (warnings.length === 0
                ? '<div class="badge badge-ok">未触发限制性关键字警告</div>'
                : warnings.map(function (w) {
                    return '<div class="inline-alert" style="margin-bottom:6px;"><strong>[' + esc(w.code) + "]</strong> " + esc(w.message) + "</div>";
                  }).join("")) +
            "</div>" +
            '<div class="card">' +
              '<div class="card-header"><h3>SWOF 相渗初值与井表 (`WELSPECS`)</h3></div>' +
              '<div class="chart-canvas-wrap" style="height:190px;"><canvas id="studio-stage0-swof-canvas"></canvas></div>' +
              '<div class="table-scroll" style="margin-top:10px;max-height:170px;"><table class="data-table"><thead><tr><th>井名</th><th>角色</th><th>射孔网格数</th><th>X [m]</th><th>Y [m]</th></tr></thead><tbody>' +
              wells.map(function (w) {
                return "<tr><td><strong>" + esc(w.name) + "</strong></td><td>" + esc(w.role) + "</td><td>" + esc(w.n_cells) + "</td><td>" + fmt(w.x, 1) + "</td><td>" + fmt(w.y, 1) + "</td></tr>";
              }).join("") +
              "</tbody></table></div>" +
            "</div>" +
          "</div>"
        ) : "") +
      "</div>";

    if (deckOut && deckOut.fluid_summary && deckOut.fluid_summary.swof_preview && deckOut.fluid_summary.swof_preview.sw.length > 0 && global.EngineeringCharts) {
      const sp = deckOut.fluid_summary.swof_preview;
      global.EngineeringCharts.drawRelPermChart(
        document.getElementById("studio-stage0-swof-canvas"),
        { sw: sp.sw, krw_base: sp.krw, kro_base: sp.kro }
      );
    }

    async function doImportDeck(opts) {
      const errBox = document.getElementById("studio-stage0-error");
      if (errBox) errBox.classList.add("hidden");
      try {
        let data;
        if (opts.formData) {
          data = await global.WorkbenchApi.uploadMultipart(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/io/import-deck",
            opts.formData
          );
        } else {
          data = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/io/import-deck",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(opts.jsonBody || {})
            }
          );
        }
        store.setStageOutput("stage0_deck", data);
        await refreshProjectArtifacts(store, proj.project_id);
        renderStage0(host, store);
      } catch (err) {
        if (errBox) {
          errBox.textContent = "模型导入失败: " + err.message;
          errBox.classList.remove("hidden");
        }
      }
    }

    const demoBtn = document.getElementById("studio-btn-import-demo-deck");
    if (demoBtn) {
      demoBtn.addEventListener("click", function () {
        doImportDeck({ jsonBody: { use_synthetic_demo: true } });
      });
    }
    const eggBtn = document.getElementById("studio-btn-import-egg-deck");
    if (eggBtn) {
      eggBtn.addEventListener("click", function () {
        doImportDeck({ jsonBody: { use_egg_deck: true, step_limit: 24 } });
      });
    }
    const upBtn = document.getElementById("studio-btn-upload-deck");
    if (upBtn) {
      upBtn.addEventListener("click", function () {
        const filesEl = document.getElementById("studio-deck-files");
        const entryVal = document.getElementById("studio-deck-entry").value.trim();
        const relVal = document.getElementById("studio-deck-rel-path").value.trim();
        const stepLim = document.getElementById("studio-deck-step-limit").value.trim();
        if (filesEl && filesEl.files && filesEl.files.length > 0) {
          const fd = new FormData();
          for (let i = 0; i < filesEl.files.length; i += 1) {
            fd.append("deck_files", filesEl.files[i]);
          }
          fd.append("entry_filename", entryVal || filesEl.files[0].name);
          if (stepLim) fd.append("step_limit", stepLim);
          doImportDeck({ formData: fd });
        } else {
          doImportDeck({
            jsonBody: {
              deck_rel_path: relVal,
              step_limit: stepLim ? Number(stepLim) : null
            }
          });
        }
      });
    }
    const nextBtn = document.getElementById("studio-btn-goto-stage1");
    if (nextBtn) {
      nextBtn.addEventListener("click", function () {
        store.setActiveStage(1);
        if (global.__pymrstStudioRefresh) global.__pymrstStudioRefresh();
      });
    }
  }

  /* ==================== STAGE 1: Dirty CSV QC + Joint HM & RelPerm ==================== */
  function renderStage1(host, store) {
    const st = store.getState();
    const proj = st.activeProject;
    const deckArt = store.getLatestArtifact("deck_model");
    const obsArt = store.getLatestArtifact("obs_dataset");
    const obsOut = st.stageOutputs.stage1_obs || null;
    const calOut = st.stageOutputs.stage1_cal || null;

    if (!proj || !deckArt) {
      host.innerHTML =
        '<div class="card"><h3>Stage 1 · 脏数据清洗与联合历史拟合 / 相渗反演</h3>' +
        '<p class="muted-text">请先在 Stage 0 导入一个油藏模型 (`deck_model`)。</p></div>';
      return;
    }

    const previewRows = (obsOut && obsOut.preview_rows) || [];
    const qc = (obsOut && obsOut.qc_summary) || (obsArt && obsArt.summary_meta && obsArt.summary_meta.qc_summary) || null;

    host.innerHTML =
      '<div class="studio-stage-grid">' +
        '<div class="card">' +
          '<div class="card-header"><div><h3>1B · 矿场脏数据观测导入与 QC 掩码 (`history_matching.py`)</h3>' +
          '<p class="muted-text">支持 CSV 单位换算、采油井正负号统一、`NaN` 识别、关井冲突及 MAD 野值自动标红与手工勾选屏蔽</p></div>' +
          '<div class="run-buttons">' +
            '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-import-dirty-obs" data-testid="studio-btn-import-dirty-obs">载入示范脏观测 CSV</button>' +
            '<button type="button" class="btn btn-secondary btn-sm" id="studio-btn-import-wconhist">提取模型 WCONHIST</button>' +
          "</div></div>" +
          '<div class="params-grid">' +
            '<div class="form-field"><label class="field-label">上传 CSV 观测文件</label><input type="file" id="studio-obs-csv-file" name="studio_obs_csv_file" class="form-control" accept=".csv,.txt" /></div>' +
            '<div class="form-field"><label class="field-label">流量单位</label><select id="studio-obs-rate-unit" name="studio_obs_rate_unit" class="form-control"><option value="m3/d">m3/d</option><option value="stb/d">stb/d</option></select></div>' +
            '<div class="form-field"><label class="field-label">采油速率符号口径</label><select id="studio-obs-sign-conv" name="studio_obs_sign_conv" class="form-control"><option value="positive_surface">正值产油/产水 (常规矿场)</option><option value="mrst_negative">负值 (MRST 内部口径)</option></select></div>' +
            '<div class="form-field"><label class="field-label">野值 Z 阈值 (MAD)</label><input type="number" id="studio-obs-z-thresh" name="studio_obs_z_thresh" class="form-control" value="4.0" step="0.5" /></div>' +
          "</div>" +
          '<div class="run-buttons" style="margin-top:10px;">' +
            '<button type="button" class="btn btn-secondary btn-sm" id="studio-btn-upload-obs-csv">导入上传的 CSV</button>' +
            (obsArt ? '<button type="button" class="btn btn-danger-soft btn-sm" id="studio-btn-mask-outliers" data-testid="studio-btn-mask-outliers">一键掩码全部检测野值</button>' : "") +
            (obsArt ? '<button type="button" class="btn btn-ghost btn-sm" id="studio-btn-mask-shutin">一键掩码关井异常项</button>' : "") +
          "</div>" +
          (qc ? '<div class="muted-text" style="margin-top:8px;">匹配行数: <strong>' + esc(qc.matched_rows) + "</strong> · 缺失率: " + esc(JSON.stringify(qc.missing_pct_by_channel)) + " · 检出野值: <strong>" + esc(qc.n_outliers) + "</strong></div>" : "") +
          (previewRows.length > 0 ? (
            '<div class="matrix-table-wrap" style="margin-top:10px;max-height:220px;"><table class="matrix-table"><thead><tr><th>Step/Day</th><th>井名</th><th>状态</th><th>qO [m3/d]</th><th>qW [m3/d]</th><th>BHP [bar]</th></tr></thead><tbody>' +
            previewRows.slice(0, 48).map(function (r) {
              function cell(ch, val) {
                let cls = "";
                if (val === null || val === undefined) cls += " qc-cell-nan";
                if (r.outlier && r.outlier[ch]) cls += " qc-cell-outlier";
                if (r.masked && r.masked[ch]) cls += " qc-cell-masked";
                return '<td class="' + cls + '" data-qc-well="' + esc(r.well) + '" data-qc-step="' + esc(r.step) + '" data-qc-ch="' + ch + '" data-qc-masked="' + (r.masked && r.masked[ch] ? "1" : "0") + '" style="cursor:pointer" title="点击切换屏蔽状态">' + fmt(val, 2) + "</td>";
              }
              return "<tr><td>#" + esc(r.step) + " (" + fmt(r.day, 0) + "d)</td><td>" + esc(r.well) + "</td><td class='" + (r.shutin_conflict ? "qc-cell-shutin" : "") + "'>" + (r.open ? "OPEN" : "SHUT*") + "</td>" + cell("qOs", r.qOs) + cell("qWs", r.qWs) + cell("bhp", r.bhp) + "</tr>";
            }).join("") +
            "</tbody></table></div>"
          ) : "") +
          '<div class="inline-alert hidden" id="studio-stage1-obs-error" role="alert" style="margin-top:8px;"></div>' +
        "</div>" +
        '<div class="card">' +
          '<div class="card-header"><div><h3>1C · 联合历史拟合与相渗端点反演 (`GPSNetCalibrator` + `RelPermSpec`)</h3></div>' +
          '<div class="run-buttons">' +
            '<button type="button" class="btn btn-primary" id="studio-btn-stage1-run-sync" data-testid="studio-btn-stage1-run-sync">运行联合拟合 (同步)</button>' +
            '<button type="button" class="btn btn-secondary" id="studio-btn-stage1-run-async">后台标定 (实时进度)</button>' +
          "</div></div>" +
          '<div class="params-grid" id="studio-stage1-form">' +
            '<div class="form-field"><label class="field-label">初始拓扑连边模式</label><select id="studio-s1-topo-mode" name="studio_s1_topo_mode" class="form-control"><option value="all_to_all">全连通注采配对 (all_to_all)</option><option value="k_nearest_xy">XY 近邻连接 (k_nearest_xy)</option></select></div>' +
            '<div class="form-field"><label class="field-label">每条边内部分段数</label><input type="number" id="studio-s1-nc" name="studio_s1_nc" class="form-control" value="5" min="2" max="20" /></div>' +
            '<div class="form-field"><label class="field-label">鲁棒损失函数</label><select id="studio-s1-loss" name="studio_s1_loss" class="form-control"><option value="huber">Huber 抗野值</option><option value="l2">传统 L2</option></select></div>' +
            '<div class="form-field"><label class="field-label">Huber 阈值</label><input type="number" id="studio-s1-huber" name="studio_s1_huber" class="form-control" value="1.5" step="0.1" /></div>' +
            '<div class="form-field"><label class="field-label">含水率 fw 权重</label><input type="number" id="studio-s1-fw-w" name="studio_s1_fw_w" class="form-control" value="1.0" step="0.1" /></div>' +
            '<div class="form-field"><label class="field-label">相渗反演模式</label><select id="studio-s1-rp-mode" name="studio_s1_rp_mode" class="form-control"><option value="swof">SWOF 端点缩放</option><option value="corey">Corey 解析相渗</option><option value="none">不反演相渗</option></select></div>' +
            '<div class="form-field"><label class="field-label">最大 L-BFGS-B 迭代</label><input type="number" id="studio-s1-maxiter" name="studio_s1_maxiter" class="form-control" value="12" min="2" max="200" /></div>' +
            '<div class="form-field"><label class="field-label">Tikhonov 先验正则</label><input type="number" id="studio-s1-prior" name="studio_s1_prior" class="form-control" value="0.0001" step="0.0001" /></div>' +
          "</div>" +
          '<div class="inline-alert hidden" id="studio-stage1-cal-error" role="alert" style="margin-top:8px;"></div>' +
        "</div>" +
        (calOut ? (
          '<div class="card">' +
            '<div class="card-header"><div><h3>Stage 1 标定诊断结果</h3></div>' +
            '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-goto-stage2">推进至 Stage 2：拓扑编辑与稀疏劈分 →</button></div>' +
            '<div class="kpi-cards-grid">' +
              (calOut.summary_cards || []).map(function (c) {
                return '<div class="kpi-card"><div class="kpi-label">' + esc(c.label) + '</div><div class="kpi-value">' + fmt(c.value) + " " + esc(c.unit || "") + '</div><div class="muted-text">' + esc(c.delta || "") + "</div></div>";
              }).join("") +
            "</div>" +
            '<div class="charts-grid" style="margin-top:12px;">' +
              '<div class="chart-card"><div class="chart-card-header"><h4>L-BFGS-B 收敛曲线</h4></div><div class="chart-canvas-wrap"><canvas id="studio-s1-conv-canvas"></canvas><div class="chart-tooltip hidden" id="studio-s1-conv-tip"></div></div></div>' +
              '<div class="chart-card"><div class="chart-card-header"><h4>全油田产油拟合与观测对拍</h4></div><div class="chart-canvas-wrap"><canvas id="studio-s1-field-canvas"></canvas><div class="chart-tooltip hidden" id="studio-s1-field-tip"></div></div></div>' +
              '<div class="chart-card"><div class="chart-card-header"><h4>相渗曲线反演前后对比 (`RelPerm`)</h4></div><div class="chart-canvas-wrap"><canvas id="studio-s1-rp-canvas"></canvas><div class="chart-tooltip hidden" id="studio-s1-rp-tip"></div></div></div>' +
            "</div>" +
            '<div class="card" style="margin-top:12px;"><div class="card-header"><h4>分井轨迹下钻 (`drawMultiWellGridChart`)</h4></div><div id="studio-s1-multiwell"></div></div>' +
          "</div>"
        ) : "") +
      "</div>";

    if (calOut && global.EngineeringCharts) {
      global.EngineeringCharts.drawFanLineChart(document.getElementById("studio-s1-conv-canvas"), calOut.convergence, document.getElementById("studio-s1-conv-tip"));
      global.EngineeringCharts.drawFanLineChart(document.getElementById("studio-s1-field-canvas"), calOut.field_series, document.getElementById("studio-s1-field-tip"));
      global.EngineeringCharts.drawRelPermChart(document.getElementById("studio-s1-rp-canvas"), calOut.relperm_curves, document.getElementById("studio-s1-rp-tip"));
      global.EngineeringCharts.drawMultiWellGridChart(document.getElementById("studio-s1-multiwell"), calOut.per_well);
    }

    async function doObsImport(sourceMode, fileObj) {
      const errBox = document.getElementById("studio-stage1-obs-error");
      if (errBox) errBox.classList.add("hidden");
      try {
        let data;
        if (fileObj) {
          const fd = new FormData();
          fd.append("csv_file", fileObj);
          fd.append("deck_artifact_id", deckArt.artifact_id);
          fd.append("rate_unit", document.getElementById("studio-obs-rate-unit").value);
          fd.append("producer_sign_convention", document.getElementById("studio-obs-sign-conv").value);
          fd.append("outlier_z_thresh", document.getElementById("studio-obs-z-thresh").value);
          data = await global.WorkbenchApi.uploadMultipart(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/observations/import",
            fd
          );
        } else {
          data = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/observations/import",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                deck_artifact_id: deckArt.artifact_id,
                source: sourceMode,
                rate_unit: document.getElementById("studio-obs-rate-unit").value,
                producer_sign_convention: document.getElementById("studio-obs-sign-conv").value,
                outlier_z_thresh: Number(document.getElementById("studio-obs-z-thresh").value) || 4.0
              })
            }
          );
        }
        store.setStageOutput("stage1_obs", data);
        await refreshProjectArtifacts(store, proj.project_id);
        renderStage1(host, store);
      } catch (err) {
        if (errBox) { errBox.textContent = "观测导入失败: " + err.message; errBox.classList.remove("hidden"); }
      }
    }

    async function doPatchMasks(payload) {
      if (!obsArt) return;
      const data = await global.WorkbenchApi.apiFetch(
        "/api/projects/" + encodeURIComponent(proj.project_id) + "/observations/" + encodeURIComponent(obsArt.artifact_id) + "/masks",
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }
      );
      store.setStageOutput("stage1_obs", Object.assign({}, obsOut || {}, data));
      await refreshProjectArtifacts(store, proj.project_id);
      renderStage1(host, store);
    }

    const bDirty = document.getElementById("studio-btn-import-dirty-obs");
    if (bDirty) bDirty.addEventListener("click", function () { doObsImport("synthetic_dirty"); });
    const bWcon = document.getElementById("studio-btn-import-wconhist");
    if (bWcon) bWcon.addEventListener("click", function () { doObsImport("wconhist"); });
    const bUpCsv = document.getElementById("studio-btn-upload-obs-csv");
    if (bUpCsv) {
      bUpCsv.addEventListener("click", function () {
        const f = document.getElementById("studio-obs-csv-file");
        if (f && f.files && f.files[0]) doObsImport("csv_upload", f.files[0]);
        else doObsImport("synthetic_dirty");
      });
    }
    const bMaskOut = document.getElementById("studio-btn-mask-outliers");
    if (bMaskOut) bMaskOut.addEventListener("click", function () { doPatchMasks({ mask_outliers: true }); });
    const bMaskShut = document.getElementById("studio-btn-mask-shutin");
    if (bMaskShut) bMaskShut.addEventListener("click", function () { doPatchMasks({ mask_shutin_bhp: true }); });

    host.querySelectorAll("[data-qc-well]").forEach(function (td) {
      td.addEventListener("click", function () {
        const curMasked = td.getAttribute("data-qc-masked") === "1";
        doPatchMasks({
          updates: [{
            well: td.getAttribute("data-qc-well"),
            step: Number(td.getAttribute("data-qc-step")),
            channel: td.getAttribute("data-qc-ch"),
            masked: !curMasked
          }]
        });
      });
    });

    async function doCalibrate(isAsync) {
      const errBox = document.getElementById("studio-stage1-cal-error");
      if (errBox) errBox.classList.add("hidden");
      const curObs = store.getLatestArtifact("obs_dataset");
      if (!curObs) {
        if (errBox) { errBox.textContent = "请先在上方 1B 导入观测数据"; errBox.classList.remove("hidden"); }
        return;
      }
      const payload = {
        deck_artifact_id: deckArt.artifact_id,
        obs_artifact_id: curObs.artifact_id,
        topology_init: {
          mode: document.getElementById("studio-s1-topo-mode").value,
          nc_per_edge: Number(document.getElementById("studio-s1-nc").value)
        },
        calibrator: {
          maxiter: Number(document.getElementById("studio-s1-maxiter").value),
          prior_weights: Number(document.getElementById("studio-s1-prior").value)
        },
        objective: {
          loss_type: document.getElementById("studio-s1-loss").value,
          huber_delta: Number(document.getElementById("studio-s1-huber").value),
          fw_weight: Number(document.getElementById("studio-s1-fw-w").value)
        },
        relperm: {
          mode: document.getElementById("studio-s1-rp-mode").value,
          active_params: ["swcr", "sowcr", "krw", "kro"]
        },
        async: Boolean(isAsync)
      };
      try {
        const resp = await global.WorkbenchApi.apiFetch(
          "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage1/calibrate",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
          }
        );
        if (isAsync && resp.job) {
          showTelemetry("Stage 1 后台联合标定已启动...", 5, []);
          global.WorkbenchApi.monitorJob(resp.job.job_id, {
            onProgress: function (j) {
              const p = j.progress || {};
              showTelemetry("Stage 1: " + (p.stage || j.status) + " (misfit=" + fmt(p.current_metric_val) + ")", p.pct || 20, p.log_tail);
            },
            onComplete: async function (j) {
              hideTelemetry();
              if (j.status === "succeeded") {
                store.setStageOutput("stage1_cal", j.result);
                await refreshProjectArtifacts(store, proj.project_id);
                renderStage1(host, store);
              } else if (errBox) {
                errBox.textContent = "标定失败: " + (j.error || j.status);
                errBox.classList.remove("hidden");
              }
            }
          });
        } else {
          store.setStageOutput("stage1_cal", resp);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage1(host, store);
        }
      } catch (err) {
        global.WorkbenchApi.applyFieldErrors(document.getElementById("studio-stage1-form"), err.errorFields);
        if (errBox) { errBox.textContent = "标定参数错误: " + err.message; errBox.classList.remove("hidden"); }
      }
    }

    const s1Sync = document.getElementById("studio-btn-stage1-run-sync");
    if (s1Sync) s1Sync.addEventListener("click", function () { doCalibrate(false); });
    const s1Async = document.getElementById("studio-btn-stage1-run-async");
    if (s1Async) s1Async.addEventListener("click", function () { doCalibrate(true); });
    const goS2 = document.getElementById("studio-btn-goto-stage2");
    if (goS2) {
      goS2.addEventListener("click", function () {
        store.setActiveStage(2);
        if (global.__pymrstStudioRefresh) global.__pymrstStudioRefresh();
      });
    }
  }

  /* ==================== STAGE 2: Interactive Topology, Pruning & Split Factors ==================== */
  function renderStage2(host, store) {
    const st = store.getState();
    const proj = st.activeProject;
    const deckArt = store.getLatestArtifact("deck_model");
    if (!proj || !deckArt) {
      host.innerHTML =
        '<div class="card"><h3>Stage 2 · 拓扑编辑器、稀疏剪枝与劈分系数</h3>' +
        '<p class="muted-text">请先在 Stage 0 导入油藏模型。</p></div>';
      return;
    }

    const wells = (deckArt.summary_meta && deckArt.summary_meta.schedule_summary && deckArt.summary_meta.schedule_summary.wells) || [];
    const injs = wells.filter(function (w) { return w.sign > 0; });
    const prods = wells.filter(function (w) { return w.sign < 0; });
    if (!st.stageOutputs.stage2_draft_edges) {
      const initEdges = [];
      injs.forEach(function (wi) {
        prods.forEach(function (wp) {
          initEdges.push({ u: wi.well_idx, v: wp.well_idx, source: wi.name, target: wp.name, n_channels: 1 });
        });
      });
      st.stageOutputs.stage2_draft_edges = initEdges;
    }
    const draftEdges = st.stageOutputs.stage2_draft_edges;
    const layoutMode = st.stageOutputs.stage2_layout || "spatial_xy";
    const topoOut = st.stageOutputs.stage2_topo || null;
    const pruneOut = st.stageOutputs.stage2_prune || null;
    const splitOut = st.stageOutputs.stage2_split || null;
    const activeNetArt = store.getLatestArtifact("pruned_net") || store.getLatestArtifact("topology_net") || store.getLatestArtifact("calibrated_net");

    host.innerHTML =
      '<div class="studio-stage-grid">' +
        '<div class="card">' +
          '<div class="card-header"><div><h3>2A · 交互式无死端拓扑 + 双通道与虚拟水体编辑器 (`network_topology.py`)</h3></div>' +
          '<div class="run-buttons">' +
            '<button type="button" class="btn btn-ghost btn-sm" id="studio-btn-topo-layout-toggle">切换布局: ' + (layoutMode === "spatial_xy" ? "真实井位 (X,Y)" : "二分流网图") + "</button>" +
            '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-build-topology" data-testid="studio-btn-build-topology">构建并校验无死端拓扑</button>' +
          "</div></div>" +
          '<div class="split-editor-pane">' +
            '<div class="chart-svg-wrap" id="studio-s2-topo-editor" style="min-height:360px;"></div>' +
            '<div>' +
              '<div class="form-field"><label class="field-label">新增井间边 (注 → 采)</label>' +
              '<div class="run-buttons"><select id="studio-s2-add-u" class="form-control form-control-sm">' +
                injs.map(function (w) { return '<option value="' + w.well_idx + '">' + esc(w.name) + "</option>"; }).join("") +
              '</select><select id="studio-s2-add-v" class="form-control form-control-sm">' +
                prods.map(function (w) { return '<option value="' + w.well_idx + '">' + esc(w.name) + "</option>"; }).join("") +
              '</select><button type="button" class="btn btn-secondary btn-sm" id="studio-btn-add-edge">+ 加边</button></div></div>' +
              '<div class="table-scroll" style="margin-top:8px;max-height:170px;"><table class="data-table"><thead><tr><th>注→采边</th><th>通道数 (1/2)</th><th>操作</th></tr></thead><tbody>' +
              draftEdges.map(function (e, i) {
                return "<tr><td>" + esc(e.source) + " → " + esc(e.target) + '</td><td><button type="button" class="btn btn-ghost btn-sm studio-btn-toggle-ch" data-edge-i="' + i + '">' + (e.n_channels === 2 ? "2 (快/慢双通道)" : "1 (单通道)") + '</button></td><td><button type="button" class="btn btn-danger-soft btn-sm studio-btn-del-edge" data-edge-i="' + i + '">删</button></td></tr>';
              }).join("") +
              "</tbody></table></div>" +
              '<div class="card" style="margin-top:10px;padding:10px;">' +
                '<label class="checkbox-inline"><input type="checkbox" id="studio-s2-aq-en" /> 挂载物理虚拟水体节点 (`AquiferSpec`)</label>' +
                '<div class="params-grid" style="margin-top:6px;">' +
                  '<div class="form-field"><label class="field-label">水体孔隙体积 [m³]</label><input type="number" id="studio-s2-aq-pv" class="form-control form-control-sm" value="50000" /></div>' +
                  '<div class="form-field"><label class="field-label">水体传导率 T_aq</label><input type="number" id="studio-s2-aq-t" class="form-control form-control-sm" value="1e-11" step="1e-12" /></div>' +
                "</div>" +
              "</div>" +
              (topoOut && topoOut.validation ? '<div class="badge badge-ok" style="margin-top:8px;">死端检查: n_deg0=' + esc(topoOut.validation.n_deg0_non_well) + ", n_deg1=" + esc(topoOut.validation.n_deg1_non_well) + " (0 死端通过)</div>" : "") +
            "</div>" +
          "</div>" +
          '<div class="inline-alert hidden" id="studio-stage2-error" role="alert" style="margin-top:8px;"></div>' +
        "</div>" +
        '<div class="studio-two-col">' +
          '<div class="card">' +
            '<div class="card-header"><div><h3>2B · L1 稀疏剪枝与重拟合漏斗 (`sparse_calibration.py`)</h3></div>' +
            '<button type="button" class="btn btn-secondary btn-sm" id="studio-btn-run-prune" data-testid="studio-btn-run-prune">运行多轮稀疏剪枝</button></div>' +
            '<div class="params-grid">' +
              '<div class="form-field"><label class="field-label">稀疏模式</label><select id="studio-s2-sparse-mode" class="form-control form-control-sm"><option value="reweighted_l1">reweighted_l1 (IRLS)</option><option value="smooth_l1">smooth_l1</option><option value="scaled_l1">scaled_l1</option></select></div>' +
              '<div class="form-field"><label class="field-label">剪枝轮数</label><input type="number" id="studio-s2-prune-rounds" class="form-control form-control-sm" value="2" min="1" max="5" /></div>' +
              '<div class="form-field"><label class="field-label">相对传导率阈值</label><input type="number" id="studio-s2-rel-t" class="form-control form-control-sm" value="0.05" step="0.01" /></div>' +
              '<div class="form-field"><label class="field-label">稀疏惩罚权重</label><input type="number" id="studio-s2-sparse-w" class="form-control form-control-sm" value="0.02" step="0.01" /></div>' +
            "</div>" +
            (pruneOut ? (
              '<div style="margin-top:10px;"><div class="badge badge-ok">边数收敛: ' + esc(pruneOut.initial_n_edges) + " → " + esc(pruneOut.final_n_edges) + '</div>' +
              '<div class="table-scroll" style="margin-top:8px;"><table class="data-table"><thead><tr><th>轮次</th><th>前边数</th><th>后边数</th><th>数据失配</th></tr></thead><tbody>' +
              (pruneOut.round_history || []).map(function (r) {
                return "<tr><td>#" + esc(r.round) + "</td><td>" + esc(r.n_edges_before) + "</td><td>" + esc(r.n_edges_after) + "</td><td>" + fmt(r.data_misfit_opt, 4) + "</td></tr>";
              }).join("") +
              "</tbody></table></div></div>"
            ) : "") +
          "</div>" +
          '<div class="card">' +
            '<div class="card-header"><div><h3>2C · 分阶段注水劈分系数与质量守恒 (`split_factors.py`)</h3></div>' +
            '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-run-split" data-testid="studio-btn-run-split">计算劈分系数 &amp; 导出 CSV</button></div>' +
            '<div class="params-grid">' +
              '<div class="form-field"><label class="field-label">相态口径</label><select id="studio-s2-sf-phase" class="form-control form-control-sm"><option value="water">水相 (water)</option><option value="liquid">液相 (liquid)</option></select></div>' +
              '<div class="form-field"><label class="field-label">分阶段数</label><input type="number" id="studio-s2-sf-stages" class="form-control form-control-sm" value="3" min="1" max="6" /></div>' +
            "</div>" +
            (splitOut ? (
              '<div style="margin-top:10px;">' +
                '<div class="badge badge-ok">守恒最大残差: ' + fmt(splitOut.conservation_checks && splitOut.conservation_checks.max_well_node_water_residual) + "</div>" +
                (splitOut.role_change_warning ? '<div class="inline-alert" style="margin-top:6px;">' + esc(splitOut.role_change_warning) + "</div>" : "") +
                '<div class="run-buttons" style="margin-top:8px;">' +
                  Object.keys(splitOut.csv_download_urls || {}).map(function (fn) {
                    return '<a class="btn btn-ghost btn-sm" href="' + esc(splitOut.csv_download_urls[fn]) + '">' + esc(fn) + "</a>";
                  }).join("") +
                "</div>" +
                '<div id="studio-s2-split-heatmap-wrap" class="chart-canvas-wrap" style="margin-top:8px;height:210px;"><canvas id="studio-s2-split-canvas"></canvas><div class="chart-tooltip hidden" id="studio-s2-split-tip"></div></div>' +
              "</div>"
            ) : "") +
            '<div style="margin-top:12px;"><button type="button" class="btn btn-primary btn-sm" id="studio-btn-goto-stage3">推进至 Stage 3：NPV 与措施优化 →</button></div>' +
          "</div>" +
        "</div>" +
      "</div>";

    const graphSpec = (pruneOut && pruneOut.graph_view) || (topoOut && topoOut.graph_view) || {
      nodes: wells.map(function (w) {
        return { id: w.name, label: w.name, role: w.sign > 0 ? "injector" : "producer", x: w.x, y: w.y };
      }),
      edges: draftEdges.map(function (e, i) {
        return { edge_idx: i, source: e.source, target: e.target, channel: e.n_channels === 2 ? "fast" : "main", label: e.n_channels === 2 ? "2ch" : "1ch", status: "active" };
      })
    };
    graphSpec.layout = layoutMode;
    if (global.EngineeringCharts) {
      global.EngineeringCharts.renderInteractiveNetworkEditor(
        document.getElementById("studio-s2-topo-editor"),
        graphSpec,
        {}
      );
    }

    if (splitOut && splitOut.regimes && global.EngineeringCharts) {
      const fullReg = splitOut.regimes.full_cycle || splitOut.regimes.static_trans;
      const mat = fullReg && fullReg.inj_to_prod;
      if (mat && Array.isArray(mat.matrix) && document.getElementById("studio-s2-split-canvas")) {
        const ctxEl = document.getElementById("studio-s2-split-canvas");
        const traces = (mat.matrix || []).map(function (row, idx) {
          return { name: (mat.row_labels && mat.row_labels[idx]) || ("INJ" + idx), y: row };
        });
        global.EngineeringCharts.drawFanLineChart(ctxEl, {
          x: (mat.col_labels || []).map(function (_v, i) { return i + 1; }),
          traces: traces,
          x_label: "Producer Index (" + (mat.col_labels || []).join(", ") + ")"
        }, document.getElementById("studio-s2-split-tip"));
      }
    }

    const layoutBtn = document.getElementById("studio-btn-topo-layout-toggle");
    if (layoutBtn) {
      layoutBtn.addEventListener("click", function () {
        st.stageOutputs.stage2_layout = layoutMode === "spatial_xy" ? "bipartite" : "spatial_xy";
        renderStage2(host, store);
      });
    }
    const addEdgeBtn = document.getElementById("studio-btn-add-edge");
    if (addEdgeBtn) {
      addEdgeBtn.addEventListener("click", function () {
        const u = Number(document.getElementById("studio-s2-add-u").value);
        const v = Number(document.getElementById("studio-s2-add-v").value);
        const wu = wells.find(function (x) { return x.well_idx === u; });
        const wv = wells.find(function (x) { return x.well_idx === v; });
        if (wu && wv) {
          draftEdges.push({ u: u, v: v, source: wu.name, target: wv.name, n_channels: 1 });
          renderStage2(host, store);
        }
      });
    }
    host.querySelectorAll(".studio-btn-toggle-ch").forEach(function (b) {
      b.addEventListener("click", function () {
        const i = Number(b.getAttribute("data-edge-i"));
        if (draftEdges[i]) {
          draftEdges[i].n_channels = draftEdges[i].n_channels === 2 ? 1 : 2;
          renderStage2(host, store);
        }
      });
    });
    host.querySelectorAll(".studio-btn-del-edge").forEach(function (b) {
      b.addEventListener("click", function () {
        const i = Number(b.getAttribute("data-edge-i"));
        if (draftEdges.length > 1) {
          draftEdges.splice(i, 1);
          renderStage2(host, store);
        }
      });
    });

    const buildTopoBtn = document.getElementById("studio-btn-build-topology");
    if (buildTopoBtn) {
      buildTopoBtn.addEventListener("click", async function () {
        const errBox = document.getElementById("studio-stage2-error");
        if (errBox) errBox.classList.add("hidden");
        try {
          const aqEn = document.getElementById("studio-s2-aq-en").checked;
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage2/topology/build",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                deck_artifact_id: deckArt.artifact_id,
                edges: draftEdges.map(function (e) { return { u: e.u, v: e.v, n_channels: e.n_channels }; }),
                n_interior: 5,
                aquifer: {
                  enabled: aqEn,
                  pv_aq: Number(document.getElementById("studio-s2-aq-pv").value) || 50000,
                  T_aq: Number(document.getElementById("studio-s2-aq-t").value) || 1e-11,
                  targets: "producers"
                }
              })
            }
          );
          store.setStageOutput("stage2_topo", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage2(host, store);
        } catch (err) {
          if (errBox) { errBox.textContent = "构建拓扑失败: " + err.message; errBox.classList.remove("hidden"); }
        }
      });
    }

    const pruneBtn = document.getElementById("studio-btn-run-prune");
    if (pruneBtn) {
      pruneBtn.addEventListener("click", async function () {
        const errBox = document.getElementById("studio-stage2-error");
        if (errBox) errBox.classList.add("hidden");
        const obsArt = store.getLatestArtifact("obs_dataset");
        if (!activeNetArt || !obsArt) {
          if (errBox) { errBox.textContent = "需要已构建的拓扑网产物与观测数据产物"; errBox.classList.remove("hidden"); }
          return;
        }
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage2/prune-refit",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                net_artifact_id: activeNetArt.artifact_id,
                obs_artifact_id: obsArt.artifact_id,
                pruning_config: {
                  sparse_mode: document.getElementById("studio-s2-sparse-mode").value,
                  n_prune_rounds: Number(document.getElementById("studio-s2-prune-rounds").value),
                  rel_T_thresh: Number(document.getElementById("studio-s2-rel-t").value),
                  sparse_weight_T: Number(document.getElementById("studio-s2-sparse-w").value),
                  sparse_maxiter: 8,
                  refit_maxiter: 8
                },
                async: false
              })
            }
          );
          store.setStageOutput("stage2_prune", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage2(host, store);
        } catch (err) {
          if (errBox) { errBox.textContent = "稀疏剪枝失败: " + err.message; errBox.classList.remove("hidden"); }
        }
      });
    }

    const splitBtn = document.getElementById("studio-btn-run-split");
    if (splitBtn) {
      splitBtn.addEventListener("click", async function () {
        const errBox = document.getElementById("studio-stage2-error");
        if (errBox) errBox.classList.add("hidden");
        if (!activeNetArt) {
          if (errBox) { errBox.textContent = "请先在 2A 构建无死端拓扑或完成 Stage 1 标定"; errBox.classList.remove("hidden"); }
          return;
        }
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage2/split-factors",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                net_artifact_id: activeNetArt.artifact_id,
                phase: document.getElementById("studio-s2-sf-phase").value,
                n_stages: Number(document.getElementById("studio-s2-sf-stages").value),
                include_aquifer: true
              })
            }
          );
          store.setStageOutput("stage2_split", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage2(host, store);
        } catch (err) {
          if (errBox) { errBox.textContent = "计算劈分系数失败: " + err.message; errBox.classList.remove("hidden"); }
        }
      });
    }

    const goS3 = document.getElementById("studio-btn-goto-stage3");
    if (goS3) {
      goS3.addEventListener("click", function () {
        store.setActiveStage(3);
        if (global.__pymrstStudioRefresh) global.__pymrstStudioRefresh();
      });
    }
  }

  global.StudioStage12 = {
    renderStage0: renderStage0,
    renderStage1: renderStage1,
    renderStage2: renderStage2
  };
})(window);
