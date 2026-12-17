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

  function renderStage3(host, store) {
    const st = store.getState();
    const proj = st.activeProject;
    const deckArt = store.getLatestArtifact("deck_model");
    const activeNetArt =
      store.getLatestArtifact("pruned_net") ||
      store.getLatestArtifact("topology_net") ||
      store.getLatestArtifact("calibrated_net");

    if (!proj || !activeNetArt) {
      host.innerHTML =
        '<div class="card"><h3>Stage 3 · NPV 优化、含水红线与时变措施 / 采转注</h3>' +
        '<p class="muted-text">请先在 Stage 1 或 Stage 2 生成一个标定或拓扑网络产物（`calibrated_net` / `topology_net` / `pruned_net`）。</p></div>';
      return;
    }

    const wells = (deckArt && deckArt.summary_meta && deckArt.summary_meta.schedule_summary && deckArt.summary_meta.schedule_summary.wells) || [];
    const injs = wells.filter(function (w) { return w.sign > 0; });
    const prods = wells.filter(function (w) { return w.sign < 0; });
    const nCtrl = Number(st.stageOutputs.stage3_n_ctrl || 4);
    const optOut = st.stageOutputs.stage3_opt || null;
    const intvOut = st.stageOutputs.stage3_intv || null;

    host.innerHTML =
      '<div class="studio-stage-grid">' +
        '<div class="card">' +
          '<div class="card-header"><div><h3>3A · 经济口径、分井配注矩阵与含水红线优化 (`objectives.py` + `controls.py` + `optimizers.py`)</h3>' +
          '<p class="muted-text">输入网模型: <code>' + esc(activeNetArt.artifact_id) + '</code></p></div>' +
          '<div class="run-buttons">' +
            '<button type="button" class="btn btn-primary" id="studio-btn-s3-opt" data-testid="studio-btn-s3-opt">运行配注优化与对比</button>' +
            (optOut ? '<button type="button" class="btn btn-secondary btn-sm" id="studio-btn-s3-pin">固定至 A/B 对比</button>' : "") +
          "</div></div>" +
          '<div class="params-grid" id="studio-s3-form">' +
            '<div class="form-field"><label class="field-label">油价 [$/m³]</label><input type="number" id="studio-s3-oil-p" name="studio_s3_oil_p" class="form-control form-control-sm" value="126" /></div>' +
            '<div class="form-field"><label class="field-label">产水成本 [$/m³]</label><input type="number" id="studio-s3-wp-c" name="studio_s3_wp_c" class="form-control form-control-sm" value="19" /></div>' +
            '<div class="form-field"><label class="field-label">注水成本 [$/m³]</label><input type="number" id="studio-s3-wi-c" name="studio_s3_wi_c" class="form-control form-control-sm" value="6" /></div>' +
            '<div class="form-field"><label class="field-label">年折现率</label><input type="number" id="studio-s3-disc" name="studio_s3_disc" class="form-control form-control-sm" value="0.10" step="0.01" /></div>' +
            '<div class="form-field"><label class="field-label">含水红线 (`wcut_max`)</label><input type="number" id="studio-s3-wcut" name="studio_s3_wcut" class="form-control form-control-sm" value="0.85" step="0.01" /></div>' +
            '<div class="form-field"><label class="field-label">控制阶段数 (`n_ctrl_periods`)</label><input type="number" id="studio-s3-nctrl" name="studio_s3_nctrl" class="form-control form-control-sm" value="' + nCtrl + '" min="1" max="12" /></div>' +
            '<div class="form-field"><label class="field-label">优化算法策略</label><select id="studio-s3-method" name="studio_s3_method" class="form-control form-control-sm"><option value="compare_policies">全部策略对比 (compare_policies)</option><option value="ks_slsqp">KS-SLSQP 约束伴随</option><option value="alm_bfgs">ALM + L-BFGS</option><option value="reactive_shutin">高含水反应关井</option></select></div>' +
            '<div class="form-field"><label class="field-label">最大迭代次数 (`max_it`)</label><input type="number" id="studio-s3-maxit" name="studio_s3_maxit" class="form-control form-control-sm" value="5" min="1" max="60" /></div>' +
          "</div>" +
          '<div style="margin-top:8px;"><label class="checkbox-inline"><input type="checkbox" id="studio-s3-val3d" /> 开启精细/3D 网格回传验真 (`apply_to_3d_schedule`)</label></div>' +
          (injs.length > 0 ? (
            '<div style="margin-top:10px;"><div class="field-label">分井上下限与初始配注矩阵 [m³/d] (注水井 × 阶段)</div>' +
            '<div class="matrix-table-wrap"><table class="matrix-table" id="studio-s3-rate-matrix"><thead><tr><th>注水井</th><th>q_min</th><th>q_max</th>' +
            Array.from({ length: nCtrl }, function (_x, p) { return "<th>P" + (p + 1) + "</th>"; }).join("") +
            "</tr></thead><tbody>" +
            injs.map(function (wi, rIdx) {
              return "<tr data-inj-row='" + rIdx + "'><td>" + esc(wi.name) + '</td><td><input type="number" class="form-control form-control-sm studio-inj-lo" value="0" style="width:70px"/></td><td><input type="number" class="form-control form-control-sm studio-inj-hi" value="180" style="width:70px"/></td>' +
                Array.from({ length: nCtrl }, function (_x, p) {
                  return '<td><input type="number" class="form-control form-control-sm studio-inj-p" data-p="' + p + '" value="95" style="width:70px"/></td>';
                }).join("") +
              "</tr>";
            }).join("") +
            "</tbody></table></div></div>"
          ) : "") +
          '<div class="inline-alert hidden" id="studio-stage3-error" role="alert" style="margin-top:8px;"></div>' +
          (optOut ? (
            '<div style="margin-top:12px;">' +
              '<div class="badge badge-ok">优胜策略: ' + esc(optOut.best_policy) + " · 产物 " + esc(optOut.opt_sched_artifact_id) + "</div>" +
              (optOut.validation_3d ? '<div class="badge badge-phase2" style="margin-left:8px;">精细实测 NPV: $' + fmt(optOut.validation_3d.npv_3d_musd, 3) + "M (Gap $" + fmt(optOut.validation_3d.gap_musd, 3) + "M)</div>" : "") +
              '<div class="table-scroll" style="margin-top:8px;"><table class="data-table"><thead><tr><th>策略</th><th>NPV [$M]</th><th>累产油 [m³]</th><th>累产水 [m³]</th><th>早期 Max 含水</th><th>可行</th></tr></thead><tbody>' +
              (optOut.policy_comparison_table || []).map(function (r) {
                return "<tr><td><strong>" + esc(r.policy) + "</strong></td><td>$" + fmt(r.npv_musd, 3) + "M</td><td>" + fmt(r.cum_oil_m3, 1) + "</td><td>" + fmt(r.cum_water_m3, 1) + "</td><td>" + fmt(r.max_fwct_early, 4) + "</td><td>" + (r.feasible ? "是" : "否") + "</td></tr>";
              }).join("") +
              "</tbody></table></div>" +
              '<div class="charts-grid" style="margin-top:10px;">' +
                '<div class="chart-card"><div class="chart-card-header"><h4>各策略产油对比 (FOPR)</h4></div><div class="chart-canvas-wrap"><canvas id="studio-s3-fopr-canvas"></canvas><div class="chart-tooltip hidden" id="studio-s3-fopr-tip"></div></div></div>' +
                '<div class="chart-card"><div class="chart-card-header"><h4>综合含水与红线约束 (FWCT)</h4></div><div class="chart-canvas-wrap"><canvas id="studio-s3-fwct-canvas"></canvas><div class="chart-tooltip hidden" id="studio-s3-fwct-tip"></div></div></div>' +
              "</div>" +
            "</div>"
          ) : "") +
        "</div>" +
        '<div class="card">' +
          '<div class="card-header"><div><h3>3B · 时变堵水 `T(t)` / 酸化 `WI(t)` 与采转注联合优化 (`interventions.py`)</h3></div>' +
          '<div class="run-buttons">' +
            '<button type="button" class="btn btn-secondary" id="studio-btn-s3-intv" data-testid="studio-btn-s3-intv">运行措施 + 转注联合优化</button>' +
            '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-goto-stage4">推进至 Stage 4：多实现鲁棒/闭环与 AI →</button>' +
          "</div></div>" +
          '<div class="params-grid">' +
            '<div class="form-field"><label class="field-label">措施组合</label><div class="run-buttons"><label class="checkbox-inline"><input type="checkbox" id="studio-s3-en-T" checked /> 调剖 T(t)</label><label class="checkbox-inline"><input type="checkbox" id="studio-s3-en-WI" checked /> 酸化 WI(t)</label></div></div>' +
            '<div class="form-field"><label class="field-label">采转注模式 (`conversion.mode`)</label><select id="studio-s3-conv-mode" class="form-control form-control-sm"><option value="none">不转注 (none)</option><option value="screen_candidates">自动比选最优转注井 (screen_candidates)</option><option value="explicit">指定采油井转注 (explicit)</option><option value="wct_reactive">高含水触发自动转注 (wct_reactive)</option></select></div>' +
            '<div class="form-field"><label class="field-label">转注目标采油井 (`explicit`)</label><select id="studio-s3-conv-well" class="form-control form-control-sm">' +
              prods.map(function (wp) { return '<option value="' + wp.well_idx + '">' + esc(wp.name) + "</option>"; }).join("") +
            "</select></div>" +
            '<div class="form-field"><label class="field-label">调剖/酸化/转注 CAPEX ($)</label><input type="number" id="studio-s3-gel-capex" class="form-control form-control-sm" value="250000" /></div>' +
          "</div>" +
          (intvOut ? (
            '<div style="margin-top:10px;">' +
              '<div class="kpi-cards-grid">' +
                '<div class="kpi-card"><div class="kpi-label">毛收益 Gross NPV</div><div class="kpi-value">$' + fmt(intvOut.capex_breakdown.gross_npv_musd, 3) + "M</div></div>" +
                '<div class="kpi-card"><div class="kpi-label">措施 CAPEX</div><div class="kpi-value">$' + fmt(intvOut.capex_breakdown.total_capex_musd, 3) + "M</div></div>" +
                '<div class="kpi-card"><div class="kpi-label">净现值 Net NPV</div><div class="kpi-value">$' + fmt(intvOut.capex_breakdown.net_npv_musd, 3) + "M</div></div>" +
                '<div class="kpi-card"><div class="kpi-label">纯控注基准 Net NPV</div><div class="kpi-value">$' + fmt(intvOut.capex_breakdown.base_net_npv_musd, 3) + "M</div></div>" +
              "</div>" +
            "</div>"
          ) : "") +
        "</div>" +
      "</div>";

    if (optOut && optOut.charts && global.EngineeringCharts) {
      global.EngineeringCharts.drawFanLineChart(document.getElementById("studio-s3-fopr-canvas"), optOut.charts.fopr, document.getElementById("studio-s3-fopr-tip"));
      global.EngineeringCharts.drawFanLineChart(document.getElementById("studio-s3-fwct-canvas"), optOut.charts.fwct, document.getElementById("studio-s3-fwct-tip"));
    }

    const optBtn = document.getElementById("studio-btn-s3-opt");
    if (optBtn) {
      optBtn.addEventListener("click", async function () {
        const errBox = document.getElementById("studio-stage3-error");
        if (errBox) errBox.classList.add("hidden");
        const boundsPerInj = [];
        const rateMat = [];
        host.querySelectorAll("[data-inj-row]").forEach(function (tr) {
          const lo = Number(tr.querySelector(".studio-inj-lo").value);
          const hi = Number(tr.querySelector(".studio-inj-hi").value);
          boundsPerInj.push([lo, hi]);
          const rowVals = [];
          tr.querySelectorAll(".studio-inj-p").forEach(function (inp) { rowVals.push(Number(inp.value)); });
          rateMat.push(rowVals);
        });
        // Transpose (n_inj, n_ctrl) -> (n_ctrl, n_inj)
        const nC = rateMat.length > 0 ? rateMat[0].length : nCtrl;
        const matT = [];
        for (let c = 0; c < nC; c += 1) {
          matT.push(rateMat.map(function (r) { return r[c]; }));
        }
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage3/optimize-controls",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                net_artifact_id: activeNetArt.artifact_id,
                economics: {
                  oil_price: Number(document.getElementById("studio-s3-oil-p").value),
                  water_prod_cost: Number(document.getElementById("studio-s3-wp-c").value),
                  water_inj_cost: Number(document.getElementById("studio-s3-wi-c").value),
                  discount_factor: Number(document.getElementById("studio-s3-disc").value)
                },
                control_spec: {
                  n_ctrl_periods: Number(document.getElementById("studio-s3-nctrl").value),
                  rate_bounds_per_inj: boundsPerInj.length ? boundsPerInj : null
                },
                rate_matrix_m3d: matT.length ? matT : null,
                wcut: { wcut_max: Number(document.getElementById("studio-s3-wcut").value) },
                solver: {
                  method: document.getElementById("studio-s3-method").value,
                  max_it: Number(document.getElementById("studio-s3-maxit").value)
                },
                validate_on_3d: document.getElementById("studio-s3-val3d").checked,
                async: false
              })
            }
          );
          store.setStageOutput("stage3_opt", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage3(host, store);
        } catch (err) {
          if (errBox) { errBox.textContent = "Stage 3 优化失败: " + err.message; errBox.classList.remove("hidden"); }
        }
      });
    }

    const pinBtn = document.getElementById("studio-btn-s3-pin");
    if (pinBtn && optOut && global.__pymrstPinResult) {
      pinBtn.addEventListener("click", function () {
        const top = (optOut.policy_comparison_table || [])[optOut.policy_comparison_table.length - 1] || {};
        global.__pymrstPinResult({
          module_id: "studio_stage3",
          preset: optOut.best_policy,
          title: "Stage 3 · " + optOut.best_policy,
          elapsed_s: 0,
          summary_cards: [
            { label: "主要折现 NPV ($M)", value: top.npv_musd, unit: "$M" },
            { label: "早期最大含水率", value: top.max_fwct_early, unit: "" },
            { label: "累产油 (m3)", value: top.cum_oil_m3, unit: "m3" }
          ]
        });
      });
    }

    const intvBtn = document.getElementById("studio-btn-s3-intv");
    if (intvBtn) {
      intvBtn.addEventListener("click", async function () {
        const errBox = document.getElementById("studio-stage3-error");
        if (errBox) errBox.classList.add("hidden");
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage3/optimize-interventions",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                net_artifact_id: activeNetArt.artifact_id,
                economics: { gel_cost_per_edge: Number(document.getElementById("studio-s3-gel-capex").value) },
                spec: {
                  optimize_rates: true,
                  optimize_T: document.getElementById("studio-s3-en-T").checked,
                  optimize_WI: document.getElementById("studio-s3-en-WI").checked
                },
                conversion: {
                  mode: document.getElementById("studio-s3-conv-mode").value,
                  convert_well_idx: Number(document.getElementById("studio-s3-conv-well").value)
                },
                wcut_max: Number(document.getElementById("studio-s3-wcut").value),
                max_iter: 4,
                async: false
              })
            }
          );
          store.setStageOutput("stage3_intv", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage3(host, store);
        } catch (err) {
          if (errBox) { errBox.textContent = "措施联合优化失败: " + err.message; errBox.classList.remove("hidden"); }
        }
      });
    }

    const goS4 = document.getElementById("studio-btn-goto-stage4");
    if (goS4) {
      goS4.addEventListener("click", function () {
        store.setActiveStage(4);
        if (global.__pymrstStudioRefresh) global.__pymrstStudioRefresh();
      });
    }
  }

  /* ==================== STAGE 4: Robust, CLRM MPC & Hybrid + LLM ==================== */
  function renderStage4(host, store) {
    const st = store.getState();
    const proj = st.activeProject;
    const activeNetArt =
      store.getLatestArtifact("pruned_net") ||
      store.getLatestArtifact("topology_net") ||
      store.getLatestArtifact("calibrated_net");

    if (!proj || !activeNetArt) {
      host.innerHTML =
        '<div class="card"><h3>Stage 4 · 多实现鲁棒、在线闭环 CLRM 与 Hybrid / LLM 诊断</h3>' +
        '<p class="muted-text">请先完成 Stage 1 或 Stage 2 建模以提供底层物理网模型。</p></div>';
      return;
    }

    const ensArt = store.getLatestArtifact("ensemble_set");
    const hybArt = store.getLatestArtifact("hybrid_surrogate");
    const ensOut = st.stageOutputs.stage4_ens || null;
    const robOut = st.stageOutputs.stage4_rob || null;
    const clrmOut = st.stageOutputs.stage4_clrm || null;
    const hybOut = st.stageOutputs.stage4_hyb || null;
    const llmOut = st.stageOutputs.stage4_llm || null;

    host.innerHTML =
      '<div class="studio-stage-grid">' +
        '<div class="card">' +
          '<div class="card-header"><div><h3>4A · 多地质实现集合 (`ensemble.py`) 与 CVaR / EnOpt 鲁棒优化</h3></div>' +
          '<div class="run-buttons">' +
            '<button type="button" class="btn btn-secondary btn-sm" id="studio-btn-s4-build-ens" data-testid="studio-btn-s4-build-ens">生成多实现集合</button>' +
            '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-s4-robust" data-testid="studio-btn-s4-robust">运行 CVaR vs EnOpt 鲁棒优化</button>' +
          "</div></div>" +
          '<div class="params-grid">' +
            '<div class="form-field"><label class="field-label">实现来源 (`mode`)</label><select id="studio-s4-ens-mode" class="form-control form-control-sm"><option value="perturbed">对数正态扰动集合 (perturbed)</option><option value="real_3d_perm">真实 3D PERM*.INC (禁止静默回退)</option></select></div>' +
            '<div class="form-field"><label class="field-label">训练/盲测数</label><div class="run-buttons"><input type="number" id="studio-s4-ntrain" class="form-control form-control-sm" value="4" min="2" style="width:72px"/><input type="number" id="studio-s4-ntest" class="form-control form-control-sm" value="2" min="1" style="width:72px"/></div></div>' +
            '<div class="form-field"><label class="field-label">CVaR α / 风险厌恶 λ</label><div class="run-buttons"><input type="number" id="studio-s4-alpha" class="form-control form-control-sm" value="0.25" step="0.05" style="width:72px"/><input type="number" id="studio-s4-lambda" class="form-control form-control-sm" value="0.7" step="0.1" style="width:72px"/></div></div>' +
            '<div class="form-field"><label class="field-label">鲁棒方法</label><select id="studio-s4-rob-method" class="form-control form-control-sm"><option value="compare">伴随 CVaR vs EnOpt 对比</option><option value="adjoint_ks">仅集成伴随 CVaR</option><option value="enopt">仅无梯度 EnOpt</option></select></div>' +
          "</div>" +
          (ensArt ? '<div class="badge badge-ok" style="margin-top:8px;">当前集合: ' + esc(ensArt.artifact_id) + " (来源: " + esc(ensArt.summary_meta && ensArt.summary_meta.source) + ")</div>" : "") +
          (robOut ? (
            '<div style="margin-top:10px;">' +
              '<div class="table-scroll"><table class="data-table"><thead><tr><th>策略</th><th>Mean NPV</th><th>CVaR NPV</th><th>P10 / P50 / P90 ($M)</th><th>含水违约率</th></tr></thead><tbody>' +
              (robOut.summary_table || []).map(function (r) {
                return "<tr><td><strong>" + esc(r.policy) + "</strong></td><td>$" + fmt(r.mean_npv_musd, 3) + "M</td><td>$" + fmt(r.cvar_npv_musd, 3) + "M</td><td>" + fmt(r.p10_npv_musd, 2) + " / " + fmt(r.p50_npv_musd, 2) + " / " + fmt(r.p90_npv_musd, 2) + "</td><td>" + fmt(r.wct_viol_prob_pct, 1) + "%</td></tr>";
              }).join("") +
              "</tbody></table></div>" +
              '<div class="chart-card" style="margin-top:10px;"><div class="chart-card-header"><h4>集合 P10–P90 产油不确定性扇形包络 (`drawFanLineChart`)</h4></div><div class="chart-canvas-wrap"><canvas id="studio-s4-fan-canvas"></canvas><div class="chart-tooltip hidden" id="studio-s4-fan-tip"></div></div></div>' +
            "</div>"
          ) : "") +
          '<div class="inline-alert hidden" id="studio-stage4-error" role="alert" style="margin-top:8px;"></div>' +
        "</div>" +
        '<div class="studio-two-col">' +
          '<div class="card">' +
            '<div class="card-header"><div><h3>4B · ES-MDA + RTPS + MPC 在线闭环 (`clrm.py`)</h3></div>' +
            '<button type="button" class="btn btn-secondary btn-sm" id="studio-btn-s4-clrm" data-testid="studio-btn-s4-clrm">运行在线闭环同化与 MPC</button></div>' +
            '<div class="params-grid">' +
              '<div class="form-field"><label class="field-label">ES-MDA 迭代轮数</label><input type="number" id="studio-s4-nmda" class="form-control form-control-sm" value="2" min="1" max="6" /></div>' +
              '<div class="form-field"><label class="field-label">RTPS 防坍塌膨胀 α</label><input type="number" id="studio-s4-rtps" class="form-control form-control-sm" value="0.5" step="0.1" min="0" max="1" /></div>' +
            "</div>" +
            (clrmOut ? (
              '<div style="margin-top:8px;">' +
                '<div class="badge badge-ok">Open-Loop: $' + fmt(clrmOut.metrics_true.open_npv_musd, 3) + "M → CLRM MPC: $" + fmt(clrmOut.metrics_true.clrm_npv_musd, 3) + "M</div>" +
                '<div class="table-scroll" style="margin-top:8px;"><table class="data-table"><thead><tr><th>周期</th><th>同化</th><th>先验失配</th><th>后验失配</th><th>先验预测误差</th></tr></thead><tbody>' +
                (clrmOut.cycles || []).map(function (c) {
                  return "<tr><td>C" + esc(c.cycle) + "</td><td>" + (c.assimilated ? "是" : "否") + "</td><td>" + fmt(c.misfit_prior, 3) + "</td><td>" + fmt(c.misfit_post, 3) + "</td><td>" + fmt(c.pred_err, 3) + "</td></tr>";
                }).join("") +
                "</tbody></table></div>" +
              "</div>"
            ) : "") +
          "</div>" +
          '<div class="card">' +
            '<div class="card-header"><div><h3>4C · Hybrid 神经残差与 PyTorch `.npz` 桥接</h3></div>' +
            '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-s4-hybrid" data-testid="studio-btn-s4-hybrid">训练 Hybrid 残差并校验 `.npz` 对拍</button></div>' +
            '<div class="params-grid">' +
              '<div class="form-field"><label class="field-label">MLP 集成成员数</label><input type="number" id="studio-s4-hyb-mem" class="form-control form-control-sm" value="3" min="1" max="8" /></div>' +
              '<div class="form-field"><label class="field-label">L-BFGS-B 训练步数</label><input type="number" id="studio-s4-hyb-it" class="form-control form-control-sm" value="30" min="5" max="200" /></div>' +
            "</div>" +
            (hybOut ? (
              '<div style="margin-top:8px;">' +
                '<div class="badge badge-ok">无 PyTorch `.npz` 往返误差: ' + fmt(hybOut.bridge_parity.npz_parity_max_diff) + " · 物理违约: " + esc(hybOut.bridge_parity.physics_violations) + "</div>" +
                ' <a class="btn btn-ghost btn-sm" href="' + esc(hybOut.bridge_parity.npz_download_url) + '">下载 hybrid_weights.npz</a>' +
                '<div class="table-scroll" style="margin-top:8px;"><table class="data-table"><thead><tr><th>代理模型</th><th>盲测 FOPR RMSE [m³/d]</th></tr></thead><tbody>' +
                (hybOut.accuracy_table || []).map(function (r) {
                  return "<tr><td><strong>" + esc(r.model) + "</strong></td><td>" + fmt(r.blind_fopr_rmse, 3) + "</td></tr>";
                }).join("") +
                "</tbody></table></div>" +
              "</div>"
            ) : "") +
          "</div>" +
        "</div>" +
        '<div class="card">' +
          '<div class="card-header"><div><h3>4C-2 · 残差异常雷达 (`|z|`) 与 3 层大模型工程诊断简报 (`llm_advisor.py`)</h3></div>' +
          '<button type="button" class="btn btn-primary btn-sm" id="studio-btn-s4-llm" data-testid="studio-btn-s4-llm">运行残差异常检测 &amp; 生成诊断简报</button></div>' +
          '<div class="params-grid">' +
            '<div class="form-field"><label class="field-label">Z 分数告警阈值 (`z_threshold`)</label><input type="number" id="studio-s4-z" class="form-control form-control-sm" value="2.5" step="0.5" /></div>' +
            '<div class="form-field"><label class="field-label">仅本地零幻觉确定简报 (`offline_only`)</label><select id="studio-s4-offline" class="form-control form-control-sm"><option value="true">是 (纯本地确定性简报)</option><option value="false">否 (尝试外接 OpenAI/Ark)</option></select></div>' +
            '<div class="form-field"><label class="field-label">可选 API URL</label><input type="text" id="studio-s4-url" class="form-control form-control-sm" placeholder="https://..." /></div>' +
            '<div class="form-field"><label class="field-label">API Key (仅透传不落盘)</label><input type="password" id="studio-s4-key" class="form-control form-control-sm" placeholder="sk-..." /></div>' +
          "</div>" +
          (llmOut ? (
            '<div style="margin-top:10px;">' +
              '<div class="badge badge-phase2">模式: ' + esc(llmOut.advisor_mode) + " · 检出异常窗口: " + esc((llmOut.anomaly_alerts || []).length) + "</div>" +
              '<div class="table-scroll" style="margin-top:8px;"><table class="data-table"><thead><tr><th>井名</th><th>通道</th><th>时段 [d]</th><th>峰值 |z|</th><th>严重度</th><th>成因判定</th></tr></thead><tbody>' +
              (llmOut.anomaly_alerts || []).slice(0, 10).map(function (a) {
                return "<tr><td><strong>" + esc(a.well) + "</strong></td><td>" + esc(a.channel) + "</td><td>" + fmt(a.start_day, 0) + "~" + fmt(a.end_day, 0) + "</td><td>" + fmt(a.peak_abs_z, 2) + "</td><td>" + esc(a.severity) + "</td><td>" + esc(a.root_cause) + "</td></tr>";
              }).join("") +
              "</tbody></table></div>" +
              '<pre class="code-block" style="margin-top:8px;white-space:pre-wrap;">' + esc(llmOut.report_md || "") + "</pre>" +
            "</div>"
          ) : "") +
        "</div>" +
      "</div>";

    if (robOut && robOut.fan_charts && robOut.fan_charts.fopr && global.EngineeringCharts) {
      global.EngineeringCharts.drawFanLineChart(
        document.getElementById("studio-s4-fan-canvas"),
        robOut.fan_charts.fopr,
        document.getElementById("studio-s4-fan-tip")
      );
    }

    function setErr(msg) {
      const box = document.getElementById("studio-stage4-error");
      if (box) { box.textContent = msg; box.classList.remove("hidden"); }
    }

    const bEns = document.getElementById("studio-btn-s4-build-ens");
    if (bEns) {
      bEns.addEventListener("click", async function () {
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage4/ensemble/build",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                net_artifact_id: activeNetArt.artifact_id,
                mode: document.getElementById("studio-s4-ens-mode").value,
                n_train: Number(document.getElementById("studio-s4-ntrain").value),
                n_test: Number(document.getElementById("studio-s4-ntest").value)
              })
            }
          );
          store.setStageOutput("stage4_ens", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage4(host, store);
        } catch (err) { setErr("构建地质集合失败: " + err.message); }
      });
    }

    const bRob = document.getElementById("studio-btn-s4-robust");
    if (bRob) {
      bRob.addEventListener("click", async function () {
        const curEns = store.getLatestArtifact("ensemble_set");
        if (!curEns) { setErr("请先点击“生成多实现集合”"); return; }
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage4/robust-opt",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                ens_artifact_id: curEns.artifact_id,
                method: document.getElementById("studio-s4-rob-method").value,
                risk: {
                  alpha: Number(document.getElementById("studio-s4-alpha").value),
                  risk_aversion: Number(document.getElementById("studio-s4-lambda").value)
                },
                max_it: 3,
                async: false
              })
            }
          );
          store.setStageOutput("stage4_rob", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage4(host, store);
        } catch (err) { setErr("鲁棒优化失败: " + err.message); }
      });
    }

    const bClrm = document.getElementById("studio-btn-s4-clrm");
    if (bClrm) {
      bClrm.addEventListener("click", async function () {
        const curEns = store.getLatestArtifact("ensemble_set");
        if (!curEns) { setErr("请先点击“生成多实现集合”"); return; }
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage4/clrm/run",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                ens_artifact_id: curEns.artifact_id,
                clrm_cfg: {
                  n_mda: Number(document.getElementById("studio-s4-nmda").value),
                  rtps_alpha: Number(document.getElementById("studio-s4-rtps").value),
                  mpc_max_it: 2
                },
                async: false
              })
            }
          );
          store.setStageOutput("stage4_clrm", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage4(host, store);
        } catch (err) { setErr("CLRM 运行失败: " + err.message); }
      });
    }

    const bHyb = document.getElementById("studio-btn-s4-hybrid");
    if (bHyb) {
      bHyb.addEventListener("click", async function () {
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage4/hybrid/train-and-opt",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                net_artifact_id: activeNetArt.artifact_id,
                mode: "train",
                mlp_cfg: {
                  n_members: Number(document.getElementById("studio-s4-hyb-mem").value),
                  max_iter: Number(document.getElementById("studio-s4-hyb-it").value)
                },
                run_opt: true,
                async: false
              })
            }
          );
          store.setStageOutput("stage4_hyb", res);
          await refreshProjectArtifacts(store, proj.project_id);
          renderStage4(host, store);
        } catch (err) { setErr("Hybrid 训练失败: " + err.message); }
      });
    }

    const bLlm = document.getElementById("studio-btn-s4-llm");
    if (bLlm) {
      bLlm.addEventListener("click", async function () {
        const curHyb = store.getLatestArtifact("hybrid_surrogate");
        if (!curHyb) { setErr("请先运行 4C 训练生成 Hybrid 模型"); return; }
        try {
          const res = await global.WorkbenchApi.apiFetch(
            "/api/projects/" + encodeURIComponent(proj.project_id) + "/stage4/llm-diagnose",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                hybrid_artifact_id: curHyb.artifact_id,
                anomaly_cfg: {
                  z_threshold: Number(document.getElementById("studio-s4-z").value),
                  min_consecutive: 1,
                  inject_demo_anomaly: true
                },
                advisor_cfg: {
                  offline_only: document.getElementById("studio-s4-offline").value === "true",
                  api_url: document.getElementById("studio-s4-url").value.trim(),
                  api_key: document.getElementById("studio-s4-key").value
                }
              })
            }
          );
          store.setStageOutput("stage4_llm", res);
          renderStage4(host, store);
        } catch (err) { setErr("异常雷达/LLM 诊断失败: " + err.message); }
      });
    }
  }

  global.StudioStage34 = {
    renderStage3: renderStage3,
    renderStage4: renderStage4
  };
})(window);
