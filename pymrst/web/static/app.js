(function () {
  "use strict";

  /* ==================== State ==================== */
  const state = {
    activeTab: "guide",
    health: null,
    guide: null,
    reports: [],
    currentReport: null,
    currentSubtab: "md",
    csvData: null,
    csvSortCol: -1,
    csvSortAsc: true,
    compareResult: null,
    modules: [],
    currentModule: null,
    activeJobId: null,
    stopJobMonitor: null,
    lastResult: null,
    activeJobTimer: null,
    isRunning: false,
    lightboxPlots: [],
    lightboxIndex: 0,
    chartInstances: []
  };

  const PALETTE = [
    "#0284c7",
    "#0d9488",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#2563eb",
    "#059669",
    "#db2777"
  ];

  const PHASE_META = {
    phase1: { label: "第 1 期 · 单模型拟合与优化", badge: "badge-phase1" },
    phase2: { label: "第 2 期 · 拓扑构图、劈分与措施", badge: "badge-phase2" },
    phase3: { label: "第 3 期 · 多实现鲁棒与在线闭环", badge: "badge-phase3" },
    hybrid: { label: "第 3 期 ② · Hybrid AI 与诊断助手", badge: "badge-hybrid" }
  };

  const KPI_LABELS = {
    primary_npv_musd: "主要折现 NPV ($M)",
    fopr_rmse_m3d: "FOPR RMSE (m³/d)",
    fwpr_rmse_m3d: "FWPR RMSE (m³/d)",
    fwct_rmse: "FWCT RMSE",
    max_fwct_early: "早期最大含水率",
    wall_time_s: "计算耗时 (s)",
    speedup: "加速倍数 (x)",
    core_hashes_ok: "基线指纹校验"
  };

  /* ==================== Utilities ==================== */
  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatNumber(val, digits) {
    if (val === null || val === undefined || val === "") return "—";
    if (typeof val === "boolean") return val ? "是" : "否";
    const num = Number(val);
    if (!Number.isFinite(num)) return escapeHtml(String(val));
    if (Math.abs(num) >= 10000) return num.toLocaleString("en-US", { maximumFractionDigits: 2 });
    if (typeof digits === "number") return num.toFixed(digits);
    if (Number.isInteger(num)) return String(num);
    if (Math.abs(num) < 0.001 && num !== 0) return num.toExponential(2);
    return Number(num.toFixed(4)).toString();
  }

  function formatCell(val) {
    if (val === null || val === undefined) return "—";
    if (typeof val === "boolean") return val ? "true" : "false";
    if (typeof val === "number") return formatNumber(val);
    return escapeHtml(String(val));
  }

  function showGlobalError(title, message) {
    const banner = $("global-error-banner");
    if (!banner) return;
    $("global-error-title").textContent = title || "请求异常";
    $("global-error-msg").textContent = message || "未知错误";
    banner.classList.remove("hidden");
  }

  function hideGlobalError() {
    const banner = $("global-error-banner");
    if (banner) banner.classList.add("hidden");
  }

  async function apiFetch(url, options) {
    let resp;
    try {
      resp = await fetch(url, options || {});
    } catch (err) {
      const msg = "网络连接失败: " + (err && err.message ? err.message : String(err));
      showGlobalError("网络异常", msg);
      throw new Error(msg);
    }

    const contentType = resp.headers.get("content-type") || "";
    let payload = null;
    if (contentType.indexOf("application/json") !== -1) {
      try {
        payload = await resp.json();
      } catch (parseErr) {
        const msg = "服务器返回了无法解析的 JSON (HTTP " + resp.status + ")";
        showGlobalError("响应格式错误", msg);
        throw new Error(msg);
      }
    } else {
      const text = await resp.text();
      if (!resp.ok) {
        const msg = "HTTP " + resp.status + ": " + text.slice(0, 200);
        showGlobalError("请求失败", msg);
        throw new Error(msg);
      }
      return text;
    }

    if (!resp.ok || (payload && payload.ok === false)) {
      const errMsg =
        (payload && (payload.message || payload.error)) ||
        "HTTP " + resp.status + " 请求失败";
      const err = new Error(errMsg);
      err.status = resp.status;
      err.payload = payload;
      throw err;
    }

    return payload;
  }

  function getPhaseBadgeClass(phaseText) {
    const p = String(phaseText || "").toLowerCase();
    if (p.indexOf("hybrid") !== -1) return "badge-hybrid";
    if (p.indexOf("3") !== -1 || p.indexOf("phase3") !== -1) return "badge-phase3";
    if (p.indexOf("2") !== -1 || p.indexOf("phase2") !== -1) return "badge-phase2";
    return "badge-phase1";
  }

  /* ==================== Safe Markdown Renderer ==================== */
  function renderInlineMarkdown(escapedText) {
    const codeSlots = [];
    let s = escapedText.replace(/`([^`]+)`/g, function (_m, code) {
      const idx = codeSlots.length;
      codeSlots.push('<code class="inline-code">' + code + "</code>");
      return "\u0000CODE" + idx + "\u0000";
    });

    // Safe relative/hash links only (no http/https/javascript)
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, function (_m, label, href) {
      const trimmed = href.trim();
      if (trimmed.charAt(0) === "#") {
        return '<a href="' + trimmed + '">' + label + "</a>";
      }
      return label + " (" + trimmed + ")";
    });

    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    s = s.replace(/\u0000CODE(\d+)\u0000/g, function (_m, idx) {
      return codeSlots[Number(idx)] || "";
    });
    return s;
  }

  function parseTableRow(line) {
    let trimmed = line.trim();
    if (trimmed.charAt(0) === "|") trimmed = trimmed.slice(1);
    if (trimmed.charAt(trimmed.length - 1) === "|") trimmed = trimmed.slice(0, -1);
    return trimmed.split("|").map(function (c) {
      return c.trim();
    });
  }

  function isTableSeparator(line) {
    const t = line.trim();
    return /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$/.test(t);
  }

  function renderMarkdown(rawMd, tocEntries) {
    const text = String(rawMd || "").replace(/\r\n/g, "\n");
    const codeBlocks = [];

    // Extract fenced code blocks first
    const withoutCode = text.replace(/```([a-zA-Z0-9_ -]*)\n([\s\S]*?)```/g, function (_m, lang, body) {
      const idx = codeBlocks.length;
      const escapedBody = escapeHtml(body.replace(/\n$/, ""));
      const cleanLang = (lang || "").trim().toLowerCase();
      if (cleanLang === "mermaid") {
        codeBlocks.push(
          '<div class="mermaid-card">' +
            '<div class="mermaid-card-header">' +
              "<span>Mermaid 架构 / 流程图源码</span>" +
              '<button type="button" class="btn btn-ghost btn-sm btn-copy-mermaid">复制源码</button>' +
            "</div>" +
            "<pre>" + escapedBody + "</pre>" +
          "</div>"
        );
      } else {
        codeBlocks.push('<pre class="md-code-block"><code>' + escapedBody + "</code></pre>");
      }
      return "\n\u0000BLOCK" + idx + "\u0000\n";
    });

    const lines = withoutCode.split("\n");
    const out = [];
    let i = 0;
    let tocCursor = 0;

    function resolveHeadingId(level, plainText) {
      if (Array.isArray(tocEntries)) {
        for (let k = tocCursor; k < tocEntries.length; k++) {
          if (tocEntries[k].text === plainText || tocEntries[k].level === level) {
            if (tocEntries[k].text === plainText) {
              tocCursor = k + 1;
              return tocEntries[k].anchor;
            }
          }
        }
        for (let k = 0; k < tocEntries.length; k++) {
          if (tocEntries[k].text === plainText) {
            return tocEntries[k].anchor;
          }
        }
      }
      return "sec-" + out.length + "-" + plainText.replace(/[^\w\u4e00-\u9fa5]+/g, "-").replace(/^-|-$/g, "");
    }

    while (i < lines.length) {
      const rawLine = lines[i];
      const trimmed = rawLine.trim();

      if (!trimmed) {
        i++;
        continue;
      }

      // Code block placeholder
      const blockMatch = trimmed.match(/^\u0000BLOCK(\d+)\u0000$/);
      if (blockMatch) {
        out.push(codeBlocks[Number(blockMatch[1])] || "");
        i++;
        continue;
      }

      // Horizontal rule
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
        out.push("<hr />");
        i++;
        continue;
      }

      // Heading
      const headingMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        const hText = headingMatch[2].trim();
        const hid = resolveHeadingId(level, hText);
        out.push(
          "<h" + level + ' id="' + escapeHtml(hid) + '">' +
            renderInlineMarkdown(escapeHtml(hText)) +
          "</h" + level + ">"
        );
        i++;
        continue;
      }

      // Blockquote
      if (trimmed.indexOf(">") === 0) {
        const quoteLines = [];
        while (i < lines.length && lines[i].trim().indexOf(">") === 0) {
          quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i++;
        }
        out.push("<blockquote>" + renderInlineMarkdown(escapeHtml(quoteLines.join(" "))) + "</blockquote>");
        continue;
      }

      // Markdown table
      if (trimmed.indexOf("|") !== -1 && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        const headers = parseTableRow(trimmed);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().indexOf("|") !== -1 && lines[i].trim() !== "") {
          rows.push(parseTableRow(lines[i]));
          i++;
        }
        let html = "<table><thead><tr>";
        headers.forEach(function (h) {
          html += "<th>" + renderInlineMarkdown(escapeHtml(h)) + "</th>";
        });
        html += "</tr></thead><tbody>";
        rows.forEach(function (row) {
          html += "<tr>";
          for (let c = 0; c < headers.length; c++) {
            const cell = row[c] !== undefined ? row[c] : "";
            // Preserve <br/> inside markdown table cells safely
            const parts = cell.split(/<br\s*\/?>/i).map(function (p) {
              return renderInlineMarkdown(escapeHtml(p));
            });
            html += "<td>" + parts.join("<br />") + "</td>";
          }
          html += "</tr>";
        });
        html += "</tbody></table>";
        out.push(html);
        continue;
      }

      // Unordered list
      if (/^[-*+]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*+]\s+/, ""));
          i++;
        }
        out.push(
          "<ul>" +
            items.map(function (it) { return "<li>" + renderInlineMarkdown(escapeHtml(it)) + "</li>"; }).join("") +
          "</ul>"
        );
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
          i++;
        }
        out.push(
          "<ol>" +
            items.map(function (it) { return "<li>" + renderInlineMarkdown(escapeHtml(it)) + "</li>"; }).join("") +
          "</ol>"
        );
        continue;
      }

      // Paragraph
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !/^(#{1,6})\s+/.test(lines[i].trim()) &&
        lines[i].trim().indexOf(">") !== 0 &&
        !/^(-{3,}|\*{3,})$/.test(lines[i].trim()) &&
        !/^\s*[-*+]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !/^\u0000BLOCK\d+\u0000$/.test(lines[i].trim())
      ) {
        if (lines[i].trim().indexOf("|") !== -1 && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
          break;
        }
        pLines.push(lines[i].trim());
        i++;
      }
      if (pLines.length > 0) {
        out.push("<p>" + renderInlineMarkdown(escapeHtml(pLines.join(" "))) + "</p>");
      } else {
        i++;
      }
    }

    return out.join("\n");
  }

  /* ==================== Tab Switching ==================== */
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach(function (btn) {
      const isActive = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach(function (panel) {
      panel.classList.toggle("active", panel.id === "panel-" + tabName);
    });
    if (tabName === "compare" && state.compareResult) {
      renderCompareChart();
    }
    if (tabName === "workbench") {
      redrawActiveCharts();
    }
  }

  /* ==================== Health & Integrity ==================== */
  async function loadHealth() {
    try {
      const data = await apiFetch("/api/health");
      state.health = data;

      const pyEl = $("badge-python");
      pyEl.textContent = "Python " + (data.python_version || "3.7.0");
      pyEl.className = "status-pill status-info";

      const torchEl = $("badge-torch");
      if (data.torch_available) {
        torchEl.textContent = "PyTorch: 已就绪";
        torchEl.className = "status-pill status-ok";
      } else {
        torchEl.textContent = "TORCH_AVAILABLE: false (NumPy/.npz 桥接)";
        torchEl.className = "status-pill status-warn";
      }

      const intEl = $("badge-integrity");
      const summary = data.protected_summary || {};
      const matched = summary.matched !== undefined ? summary.matched : 25;
      const total = summary.total !== undefined ? summary.total : 25;
      if (data.protected_files_intact) {
        intEl.textContent = "SHA-256 锁定保护: " + matched + "/" + total + " 通过";
        intEl.className = "status-pill status-button status-ok";
      } else {
        intEl.textContent = "SHA-256 校验异常: " + matched + "/" + total;
        intEl.className = "status-pill status-button status-error";
      }

      if ($("ov-reports-count")) $("ov-reports-count").textContent = String(data.reports_count || 9);
      if ($("ov-modules-count")) $("ov-modules-count").textContent = String(data.modules_count || 8);
      if ($("ov-protected-count")) $("ov-protected-count").textContent = matched + " / " + total;
      if ($("nav-reports-count")) $("nav-reports-count").textContent = String(data.reports_count || 9);
      if ($("nav-modules-count")) $("nav-modules-count").textContent = String(data.modules_count || 8);
    } catch (err) {
      $("badge-integrity").textContent = "健康检测失败";
      $("badge-integrity").className = "status-pill status-button status-error";
    }
  }

  async function openIntegrityModal() {
    const modal = $("integrity-modal");
    modal.classList.remove("hidden");
    $("integrity-summary-bar").innerHTML = '<span class="muted-text">正在校验 25 个锁定文件 SHA-256...</span>';
    $("integrity-table-body").innerHTML = "";

    try {
      const data = await apiFetch("/api/integrity");
      const coreBadge = data.core_all_match
        ? '<span class="badge badge-ok">10 个核心 AD/GPSNet 文件全部匹配</span>'
        : '<span class="badge badge-danger">核心文件校验不一致</span>';
      const baseBadge = data.baseline_report_all_match
        ? '<span class="badge badge-ok">15 个基线报告文件全部匹配</span>'
        : '<span class="badge badge-danger">基线报告校验不一致</span>';
      $("integrity-summary-bar").innerHTML = coreBadge + " " + baseBadge;

      const files = Array.isArray(data.files) ? data.files : [];
      $("integrity-table-body").innerHTML = files
        .map(function (f) {
          const groupLabel = f.group === "core" ? "核心底座" : "基线报告";
          const statusBadge = f.match
            ? '<span class="badge badge-ok">MATCH</span>'
            : '<span class="badge badge-danger">MISMATCH</span>';
          return (
            "<tr>" +
              "<td>" + escapeHtml(groupLabel) + "</td>" +
              '<td class="mono-cell">' + escapeHtml(f.path) + "</td>" +
              '<td class="mono-cell">' + escapeHtml((f.expected || "").slice(0, 16)) + "…</td>" +
              '<td class="mono-cell">' + escapeHtml((f.actual || "").slice(0, 16)) + "…</td>" +
              "<td>" + statusBadge + "</td>" +
            "</tr>"
          );
        })
        .join("");
    } catch (err) {
      $("integrity-summary-bar").innerHTML =
        '<span class="badge badge-danger">校验加载失败: ' + escapeHtml(err.message) + "</span>";
    }
  }

  /* ==================== Tab 1: Panoramic Guide ==================== */
  async function loadGuide() {
    try {
      const data = await apiFetch("/api/guide");
      state.guide = data;
      $("guide-doc-title").textContent = data.title || "GPSNet 项目全景与进展通俗指南";
      const kb = data.size_bytes ? (data.size_bytes / 1024).toFixed(1) + " KB" : "";
      $("guide-file-meta").textContent = kb ? (data.path + " · " + kb) : (data.path || "");

      const toc = Array.isArray(data.toc) ? data.toc : [];
      $("guide-markdown").innerHTML = renderMarkdown(data.markdown || "", toc);

      // Attach copy buttons on Mermaid source blocks
      $("guide-markdown").querySelectorAll(".btn-copy-mermaid").forEach(function (btn) {
        btn.addEventListener("click", function () {
          const pre = btn.closest(".mermaid-card").querySelector("pre");
          if (pre && navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(pre.textContent || "").then(function () {
              btn.textContent = "已复制";
              setTimeout(function () { btn.textContent = "复制源码"; }, 1500);
            }).catch(function () {});
          }
        });
      });

      renderGuideToc(toc);
    } catch (err) {
      $("guide-markdown").innerHTML =
        '<div class="inline-alert">无法加载全景指南文档: ' + escapeHtml(err.message) + "</div>";
    }
  }

  function renderGuideToc(toc) {
    const tocEl = $("guide-toc");
    if (!toc || toc.length === 0) {
      tocEl.innerHTML = '<div class="muted-text">暂无目录</div>';
      return;
    }
    tocEl.innerHTML = toc
      .map(function (item, idx) {
        const cls = "toc-link toc-level-" + (item.level || 2) + (idx === 0 ? " active" : "");
        return (
          '<a href="#' + escapeHtml(item.anchor) + '" class="' + cls + '" data-anchor="' + escapeHtml(item.anchor) + '">' +
            escapeHtml(item.text) +
          "</a>"
        );
      })
      .join("");

    tocEl.querySelectorAll(".toc-link").forEach(function (link) {
      link.addEventListener("click", function (ev) {
        ev.preventDefault();
        const anchor = link.getAttribute("data-anchor");
        tocEl.querySelectorAll(".toc-link").forEach(function (a) { a.classList.remove("active"); });
        link.classList.add("active");
        const target = document.getElementById(anchor);
        if (target) {
          target.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    });
  }

  /* ==================== Tab 2: Reports Center ==================== */
  async function loadReports() {
    try {
      const data = await apiFetch("/api/reports");
      state.reports = Array.isArray(data.reports) ? data.reports : [];
      renderReportsGrid();
      renderCompareCheckboxes();
      if (state.reports.length > 0 && !state.currentReport) {
        selectReport(state.reports[0].id);
      }
    } catch (err) {
      $("reports-grid").innerHTML =
        '<div class="inline-alert">加载报告列表失败: ' + escapeHtml(err.message) + "</div>";
    }
  }

  function matchesPhaseFilter(reportPhase, filterVal) {
    if (filterVal === "all") return true;
    const p = String(reportPhase || "").toLowerCase();
    if (filterVal === "phase1") return p.indexOf("1") !== -1 || p.indexOf("phase 1") !== -1;
    if (filterVal === "phase2") return p.indexOf("2") !== -1 || p.indexOf("phase 2") !== -1;
    if (filterVal === "phase3") return p.indexOf("3") !== -1 || p.indexOf("hybrid") !== -1;
    return true;
  }

  function renderReportsGrid() {
    const grid = $("reports-grid");
    const filterVal = $("reports-phase-filter").value || "all";
    const filtered = state.reports.filter(function (r) {
      return matchesPhaseFilter(r.phase, filterVal);
    });

    if (filtered.length === 0) {
      grid.innerHTML = '<div class="empty-state">当前筛选条件下无报告</div>';
      return;
    }

    const activeId = state.currentReport ? state.currentReport.id : "";
    grid.innerHTML = filtered
      .map(function (r) {
        const kpis = r.kpis || {};
        const chips = [];
        if (kpis.primary_npv_musd !== null && kpis.primary_npv_musd !== undefined) {
          chips.push("NPV $" + formatNumber(kpis.primary_npv_musd, 2) + "M");
        }
        if (kpis.fopr_rmse_m3d !== null && kpis.fopr_rmse_m3d !== undefined) {
          chips.push("FOPR RMSE " + formatNumber(kpis.fopr_rmse_m3d, 2));
        }
        if (kpis.max_fwct_early !== null && kpis.max_fwct_early !== undefined) {
          chips.push("早期WCT " + formatNumber(kpis.max_fwct_early, 3));
        }
        if (kpis.speedup !== null && kpis.speedup !== undefined) {
          chips.push("提速 " + formatNumber(kpis.speedup, 1) + "x");
        }

        const plotsCount = (r.files && Array.isArray(r.files.plots)) ? r.files.plots.length : 0;
        const csvCount = (r.files && Array.isArray(r.files.csv)) ? r.files.csv.length : 0;
        const selectedCls = r.id === activeId ? " selected" : "";
        const protectedBadge = r.is_protected
          ? '<span class="badge badge-protected">只读受保护</span>'
          : "";

        return (
          '<article class="report-card' + selectedCls + '" id="report-card-' + escapeHtml(r.id) + '" data-testid="report-card-' + escapeHtml(r.id) + '" data-report-id="' + escapeHtml(r.id) + '" tabindex="0">' +
            '<div class="badge-row">' +
              '<span class="badge ' + getPhaseBadgeClass(r.phase) + '">' + escapeHtml(r.phase || "Report") + "</span>" +
              protectedBadge +
            "</div>" +
            '<div>' +
              '<h3 class="report-card-title">' + escapeHtml(r.title) + "</h3>" +
              '<div class="report-card-id">' + escapeHtml(r.id) + "</div>" +
            "</div>" +
            '<p class="report-card-summary">' + escapeHtml(r.summary || "") + "</p>" +
            '<div class="report-card-kpis">' +
              chips.map(function (c) { return '<span class="mini-kpi-chip">' + escapeHtml(c) + "</span>"; }).join("") +
            "</div>" +
            '<div class="report-card-footer">' +
              "<span>" + plotsCount + " 张图表 · " + csvCount + " 份 CSV</span>" +
              "<span>查看详情 →</span>" +
            "</div>" +
          "</article>"
        );
      })
      .join("");

    grid.querySelectorAll(".report-card").forEach(function (card) {
      card.addEventListener("click", function () {
        selectReport(card.getAttribute("data-report-id"), true);
      });
      card.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectReport(card.getAttribute("data-report-id"), true);
        }
      });
    });
  }

  async function selectReport(reportId, scrollToDetail) {
    try {
      const data = await apiFetch("/api/reports/" + encodeURIComponent(reportId));
      const report = data.report;
      state.currentReport = report;
      renderReportsGrid();
      renderReportDetail(report);
      if (scrollToDetail) {
        $("report-detail").scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    } catch (err) {
      showGlobalError("加载报告失败", err.message);
    }
  }

  function switchReportSubtab(subtab) {
    state.currentSubtab = subtab;
    document.querySelectorAll(".subtab").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-subtab") === subtab);
    });
    document.querySelectorAll(".subtab-panel").forEach(function (panel) {
      panel.classList.toggle("active", panel.id === "subpanel-" + subtab);
    });
  }

  function renderReportDetail(report) {
    const detail = $("report-detail");
    detail.classList.remove("hidden");

    const badges = [
      '<span class="badge ' + getPhaseBadgeClass(report.phase) + '">' + escapeHtml(report.phase) + "</span>",
      '<span class="badge badge-neutral">' + escapeHtml(report.id) + "</span>"
    ];
    if (report.is_protected) {
      badges.push('<span class="badge badge-protected">只读受保护 (15 个基线文件 SHA-256 锁定)</span>');
    }
    $("report-detail-badges").innerHTML = badges.join(" ");
    $("report-detail-title").textContent = report.title || report.id;
    $("report-detail-summary").textContent = report.summary || "";

    // 1. REPORT.md
    $("report-md-body").innerHTML = report.report_md
      ? renderMarkdown(report.report_md)
      : '<div class="empty-state">该报告目录未包含 REPORT.md</div>';

    // 2. KPIs & metrics.json
    renderReportKpis(report);

    // 3. CSV selector
    const csvSelect = $("csv-file-select");
    const csvFiles = Array.isArray(report.csv_files) ? report.csv_files : [];
    if (csvFiles.length === 0) {
      csvSelect.innerHTML = '<option value="">无 CSV 文件</option>';
      $("csv-table-wrap").innerHTML = '<div class="empty-state">该报告暂无 CSV 数据表</div>';
      $("csv-row-info").textContent = "";
    } else {
      csvSelect.innerHTML = csvFiles
        .map(function (f) {
          const kb = f.size_bytes ? " (" + (f.size_bytes / 1024).toFixed(1) + " KB)" : "";
          return '<option value="' + escapeHtml(f.name) + '">' + escapeHtml(f.name + kb) + "</option>";
        })
        .join("");
      loadReportCsv(report.id, csvFiles[0].name);
    }

    // 4. Plots
    renderReportPlots(report.plots || []);

    // 5. AI Diagnosis Brief
    const hasBrief = Boolean(report.brief_md || report.diagnosis_packet);
    const briefBtn = $("subtab-btn-brief");
    briefBtn.classList.toggle("hidden", !hasBrief);
    if (hasBrief) {
      renderReportBrief(report);
    } else if (state.currentSubtab === "brief") {
      switchReportSubtab("md");
    }
  }

  function flattenObject(obj, prefix, out) {
    if (!obj || typeof obj !== "object") return;
    Object.keys(obj).forEach(function (k) {
      const val = obj[k];
      const fullKey = prefix ? prefix + "." + k : k;
      if (val !== null && typeof val === "object" && !Array.isArray(val)) {
        flattenObject(val, fullKey, out);
      } else {
        out.push({ key: fullKey, value: val });
      }
    });
  }

  function renderReportKpis(report) {
    const kpis = report.normalized_kpis || {};
    const cardsHtml = Object.keys(KPI_LABELS)
      .map(function (k) {
        const v = kpis[k];
        if (v === undefined) return "";
        return (
          '<div class="kpi-card">' +
            '<div class="kpi-label">' + escapeHtml(KPI_LABELS[k]) + "</div>" +
            '<div class="kpi-value-row"><span class="kpi-value">' + formatCell(v) + "</span></div>" +
          "</div>"
        );
      })
      .join("");
    $("report-kpi-cards").innerHTML = cardsHtml || '<div class="empty-state">无归一化 KPI</div>';

    const metrics = report.metrics || {};
    const flat = [];
    flattenObject(metrics, "", flat);
    $("report-metrics-structured").innerHTML = flat.slice(0, 60).map(function (item) {
      const displayVal = Array.isArray(item.value)
        ? "[" + item.value.slice(0, 6).map(formatCell).join(", ") + (item.value.length > 6 ? ", …" : "") + "]"
        : formatCell(item.value);
      return (
        '<div class="metric-kv-item">' +
          '<div class="metric-kv-key">' + escapeHtml(item.key) + "</div>" +
          '<div class="metric-kv-val">' + displayVal + "</div>" +
        "</div>"
      );
    }).join("");

    $("report-metrics-raw").textContent = JSON.stringify(metrics, null, 2);
  }

  async function loadReportCsv(reportId, filename) {
    if (!filename) return;
    $("csv-table-wrap").innerHTML = '<div class="loading-placeholder">正在读取 ' + escapeHtml(filename) + "...</div>";
    state.csvSortCol = -1;
    state.csvSortAsc = true;
    try {
      const data = await apiFetch(
        "/api/reports/" + encodeURIComponent(reportId) + "/csv/" + encodeURIComponent(filename) + "?limit=500"
      );
      state.csvData = data;
      renderCsvTable();
    } catch (err) {
      $("csv-table-wrap").innerHTML =
        '<div class="inline-alert">读取 CSV 失败: ' + escapeHtml(err.message) + "</div>";
    }
  }

  function renderCsvTable() {
    const data = state.csvData;
    if (!data || !Array.isArray(data.columns)) {
      $("csv-table-wrap").innerHTML = '<div class="empty-state">无表格数据</div>';
      return;
    }

    const query = ($("csv-search-input").value || "").trim().toLowerCase();
    let rows = Array.isArray(data.rows) ? data.rows.slice() : [];

    if (query) {
      rows = rows.filter(function (row) {
        return row.some(function (cell) {
          return String(cell === null || cell === undefined ? "" : cell).toLowerCase().indexOf(query) !== -1;
        });
      });
    }

    if (state.csvSortCol >= 0) {
      const colIdx = state.csvSortCol;
      const asc = state.csvSortAsc ? 1 : -1;
      rows.sort(function (a, b) {
        const va = a[colIdx];
        const vb = b[colIdx];
        const na = Number(va);
        const nb = Number(vb);
        if (va !== "" && vb !== "" && Number.isFinite(na) && Number.isFinite(nb)) {
          return (na - nb) * asc;
        }
        return String(va || "").localeCompare(String(vb || "")) * asc;
      });
    }

    const truncNote = data.truncated ? "（已截断前 " + data.rows.length + " 行 / 共 " + data.total_rows + " 行）" : "";
    $("csv-row-info").textContent = "显示 " + rows.length + " 行" + truncNote;

    let html = '<table class="data-table"><thead><tr>';
    data.columns.forEach(function (col, idx) {
      const arrow = state.csvSortCol === idx ? (state.csvSortAsc ? " ▲" : " ▼") : "";
      html += '<th class="sortable" data-col-idx="' + idx + '">' + escapeHtml(col) + arrow + "</th>";
    });
    html += "</tr></thead><tbody>";
    rows.forEach(function (row) {
      html += "<tr>";
      for (let c = 0; c < data.columns.length; c++) {
        html += "<td>" + formatCell(row[c]) + "</td>";
      }
      html += "</tr>";
    });
    html += "</tbody></table>";
    $("csv-table-wrap").innerHTML = html;

    $("csv-table-wrap").querySelectorAll("th.sortable").forEach(function (th) {
      th.addEventListener("click", function () {
        const idx = Number(th.getAttribute("data-col-idx"));
        if (state.csvSortCol === idx) {
          state.csvSortAsc = !state.csvSortAsc;
        } else {
          state.csvSortCol = idx;
          state.csvSortAsc = true;
        }
        renderCsvTable();
      });
    });
  }

  function renderReportPlots(plots) {
    const grid = $("report-plots-grid");
    if (!plots || plots.length === 0) {
      grid.innerHTML = '<div class="empty-state">该报告暂无 PNG 图表</div>';
      return;
    }

    grid.innerHTML = plots
      .map(function (p, idx) {
        return (
          '<div class="plot-thumb-card" data-plot-idx="' + idx + '">' +
            '<div class="plot-thumb-img-wrap">' +
              '<img src="' + escapeHtml(p.url) + '" alt="' + escapeHtml(p.name) + '" loading="lazy" />' +
            "</div>" +
            '<div class="plot-thumb-caption" title="' + escapeHtml(p.name) + '">' + escapeHtml(p.name) + "</div>" +
          "</div>"
        );
      })
      .join("");

    grid.querySelectorAll(".plot-thumb-card").forEach(function (card) {
      card.addEventListener("click", function () {
        openLightbox(plots, Number(card.getAttribute("data-plot-idx")));
      });
    });
  }

  function renderReportBrief(report) {
    const diagArea = $("report-brief-diagnosis");
    const pkt = report.diagnosis_packet;
    let html = "";

    if (pkt && typeof pkt === "object") {
      const anom = pkt.anomaly_summary || {};
      html += '<div class="kpi-cards-grid">';
      if (anom.n_steps !== undefined) {
        html += '<div class="kpi-card"><div class="kpi-label">监测时间步</div><div class="kpi-value">' + formatCell(anom.n_steps) + "</div></div>";
      }
      if (anom.n_alerts !== undefined) {
        html += '<div class="kpi-card"><div class="kpi-label">检测到异常段</div><div class="kpi-value">' + formatCell(anom.n_alerts) + "</div></div>";
      }
      if (anom.high_severity_count !== undefined) {
        html += '<div class="kpi-card"><div class="kpi-label">高危告警数量</div><div class="kpi-value" style="color:#dc2626">' + formatCell(anom.high_severity_count) + "</div></div>";
      }
      if (Array.isArray(anom.flagged_wells)) {
        html += '<div class="kpi-card"><div class="kpi-label">受影响井</div><div class="kpi-value" style="font-size:14px">' + escapeHtml(anom.flagged_wells.join(", ")) + "</div></div>";
      }
      html += "</div>";

      if (Array.isArray(pkt.anomaly_alerts) && pkt.anomaly_alerts.length > 0) {
        html += '<h4 style="margin:10px 0 6px">残差异常雷达明细</h4><div class="table-scroll" style="margin-bottom:14px"><table class="data-table"><thead><tr>' +
          "<th>井名</th><th>角色</th><th>通道</th><th>起止天数</th><th>峰值 |z|</th><th>判定成因</th><th>级别</th>" +
          "</tr></thead><tbody>";
        pkt.anomaly_alerts.forEach(function (a) {
          const sevBadge = a.severity === "HIGH" ? '<span class="badge badge-danger">HIGH</span>' : '<span class="badge badge-protected">' + escapeHtml(a.severity) + "</span>";
          html += "<tr>" +
            "<td><strong>" + escapeHtml(a.well) + "</strong></td>" +
            "<td>" + escapeHtml(a.well_role) + "</td>" +
            "<td>" + escapeHtml(a.channel) + "</td>" +
            "<td>" + formatNumber(a.start_day, 0) + " – " + formatNumber(a.end_day, 0) + " d</td>" +
            "<td>" + formatNumber(a.peak_abs_z, 2) + "</td>" +
            "<td>" + escapeHtml(a.root_cause) + "</td>" +
            "<td>" + sevBadge + "</td>" +
          "</tr>";
        });
        html += "</tbody></table></div>";
      }
    }

    diagArea.innerHTML = html;
    $("report-brief-md").innerHTML = report.brief_md ? renderMarkdown(report.brief_md) : "";
  }

  /* ==================== Lightbox ==================== */
  function openLightbox(plots, index) {
    if (!plots || plots.length === 0) return;
    state.lightboxPlots = plots;
    state.lightboxIndex = Math.max(0, Math.min(index, plots.length - 1));
    updateLightboxView();
    $("plot-lightbox").classList.remove("hidden");
  }

  function updateLightboxView() {
    const item = state.lightboxPlots[state.lightboxIndex];
    if (!item) return;
    $("lightbox-title").textContent = item.name + " (" + (state.lightboxIndex + 1) + "/" + state.lightboxPlots.length + ")";
    $("lightbox-img").src = item.url;
  }

  /* ==================== Tab 3: Multi-Report Compare ==================== */
  function renderCompareCheckboxes() {
    const container = $("compare-checkboxes");
    if (!state.reports || state.reports.length === 0) {
      container.innerHTML = '<div class="empty-state">暂无报告</div>';
      return;
    }

    const defaultCheckedIds = new Set(["egg_gpsnet_123", "egg_npv_opt_123", "egg_hybrid_phase3_123"]);
    container.innerHTML = state.reports
      .map(function (r, idx) {
        const checked = defaultCheckedIds.has(r.id) || (defaultCheckedIds.size === 0 && idx < 2);
        return (
          '<label class="compare-check-item" for="compare-check-' + escapeHtml(r.id) + '">' +
            '<input type="checkbox" class="compare-checkbox" id="compare-check-' + escapeHtml(r.id) + '" data-testid="compare-check-' + escapeHtml(r.id) + '" value="' + escapeHtml(r.id) + '"' + (checked ? " checked" : "") + " />" +
            "<div>" +
              '<div style="font-weight:700;font-size:13px">' + escapeHtml(r.title) + "</div>" +
              '<div class="badge-row" style="margin-top:4px">' +
                '<span class="badge ' + getPhaseBadgeClass(r.phase) + '">' + escapeHtml(r.phase) + "</span>" +
                (r.is_protected ? '<span class="badge badge-protected">只读受保护</span>' : "") +
              "</div>" +
            "</div>" +
          "</label>"
        );
      })
      .join("");
  }

  function getSelectedCompareIds() {
    const ids = [];
    document.querySelectorAll(".compare-checkbox:checked").forEach(function (cb) {
      ids.push(cb.value);
    });
    return ids;
  }

  async function runCompare() {
    const msgEl = $("compare-validation-msg");
    msgEl.classList.add("hidden");
    const selected = getSelectedCompareIds();

    if (selected.length < 2 || selected.length > 9) {
      msgEl.textContent = "请选择 2 至 9 套报告进行横向对比（当前已选 " + selected.length + " 套）。";
      msgEl.classList.remove("hidden");
      return;
    }

    const btn = $("btn-run-compare");
    btn.disabled = true;
    btn.textContent = "对比分析中...";
    try {
      const data = await apiFetch("/api/reports/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ report_ids: selected })
      });
      state.compareResult = data;
      renderCompareResult(data);
    } catch (err) {
      msgEl.textContent = "对比失败: " + err.message;
      msgEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "开始横向对比";
    }
  }

  function renderCompareResult(data) {
    $("compare-results").classList.remove("hidden");
    const items = Array.isArray(data.items) ? data.items : [];
    $("compare-count-badge").textContent = "已对比 " + items.length + " 套报告";

    // Render KPI Matrix Table
    const matrix = data.kpi_matrix || {};
    const cols = Array.isArray(matrix.columns) ? matrix.columns : [];
    const rows = Array.isArray(matrix.rows) ? matrix.rows : [];

    let tableHtml = '<table class="data-table"><thead><tr>';
    cols.forEach(function (col) {
      tableHtml += "<th>" + escapeHtml(KPI_LABELS[col] || col) + "</th>";
    });
    tableHtml += "</tr></thead><tbody>";
    rows.forEach(function (row) {
      tableHtml += "<tr>";
      if (Array.isArray(row)) {
        row.forEach(function (val, idx) {
          const colName = cols[idx];
          if (colName === "core_hashes_ok" || colName === "is_protected") {
            tableHtml += "<td>" + (val ? '<span class="badge badge-ok">true</span>' : '<span class="badge badge-neutral">false</span>') + "</td>";
          } else {
            tableHtml += "<td>" + formatCell(val) + "</td>";
          }
        });
      } else if (row && typeof row === "object") {
        cols.forEach(function (col) {
          tableHtml += "<td>" + formatCell(row[col]) + "</td>";
        });
      }
      tableHtml += "</tr>";
    });
    tableHtml += "</tbody></table>";
    $("compare-kpi-table").innerHTML = tableHtml;

    // Render Bar Chart
    renderCompareChart();

    // Render Side-by-Side Plots
    $("compare-plots-grid").innerHTML = items
      .map(function (item) {
        const plots = (Array.isArray(item.plots) ? item.plots : []).slice(0, 4);
        const highlights = Array.isArray(item.highlights) ? item.highlights : [];
        return (
          '<div class="compare-report-col">' +
            "<h4>" + escapeHtml(item.title) + "</h4>" +
            '<div class="badge-row" style="margin-bottom:8px">' +
              '<span class="badge ' + getPhaseBadgeClass(item.phase) + '">' + escapeHtml(item.phase) + "</span>" +
              (item.is_protected ? '<span class="badge badge-protected">只读受保护</span>' : "") +
            "</div>" +
            (highlights.length > 0
              ? '<ul style="margin:6px 0;padding-left:18px;font-size:12px;color:#475569">' +
                  highlights.slice(0, 3).map(function (h) { return "<li>" + escapeHtml(h) + "</li>"; }).join("") +
                "</ul>"
              : "") +
            '<div class="compare-thumbs-stack">' +
              plots.map(function (p, idx) {
                return (
                  '<div class="plot-thumb-card compare-thumb" data-report-id="' + escapeHtml(item.id) + '" data-plot-idx="' + idx + '">' +
                    '<div class="plot-thumb-img-wrap" style="height:120px">' +
                      '<img src="' + escapeHtml(p.url) + '" alt="' + escapeHtml(p.name) + '" loading="lazy" />' +
                    "</div>" +
                    '<div class="plot-thumb-caption">' + escapeHtml(p.name) + "</div>" +
                  "</div>"
                );
              }).join("") +
            "</div>" +
          "</div>"
        );
      })
      .join("");

    $("compare-plots-grid").querySelectorAll(".compare-thumb").forEach(function (card) {
      card.addEventListener("click", function () {
        const rid = card.getAttribute("data-report-id");
        const pIdx = Number(card.getAttribute("data-plot-idx"));
        const found = items.find(function (it) { return it.id === rid; });
        if (found && Array.isArray(found.plots)) {
          openLightbox(found.plots, pIdx);
        }
      });
    });
  }

  function renderCompareChart() {
    if (!state.compareResult || !Array.isArray(state.compareResult.items)) return;
    const metricKey = $("compare-metric-select").value || "primary_npv_musd";
    const items = state.compareResult.items;
    const labels = items.map(function (it) { return it.id; });
    const vals = items.map(function (it) {
      const v = it.normalized_kpis ? it.normalized_kpis[metricKey] : null;
      return v === null || v === undefined ? 0 : Number(v);
    });
    const chartSpec = {
      type: "bar",
      title: KPI_LABELS[metricKey] || metricKey,
      x_label: "报告 ID",
      y_label: KPI_LABELS[metricKey] || metricKey,
      labels: labels,
      series: [{ name: KPI_LABELS[metricKey] || metricKey, y: vals }]
    };
    drawBarChart($("compare-chart-canvas"), $("compare-chart-tooltip"), chartSpec);
  }

  /* ==================== Tab 4: Interactive Workbench ==================== */
  async function loadModules() {
    try {
      const data = await apiFetch("/api/modules");
      state.modules = Array.isArray(data.modules) ? data.modules : [];
      renderModuleSelector();
      if (state.modules.length > 0 && !state.currentModule) {
        selectModule(state.modules[0].id);
      }
    } catch (err) {
      $("module-selector").innerHTML =
        '<div class="inline-alert">加载计算模块失败: ' + escapeHtml(err.message) + "</div>";
    }
  }

  function renderModuleSelector() {
    const container = $("module-selector");
    const groups = { phase1: [], phase2: [], phase3: [], hybrid: [] };
    state.modules.forEach(function (m) {
      const grpKey = m.group || m.phase;
      const p = groups[grpKey] ? grpKey : "phase1";
      groups[p].push(m);
    });

    const activeId = state.currentModule ? state.currentModule.id : "";
    let html = "";
    ["phase1", "phase2", "phase3", "hybrid"].forEach(function (phaseKey) {
      const list = groups[phaseKey];
      if (!list || list.length === 0) return;
      const meta = PHASE_META[phaseKey];
      html += '<div class="module-phase-group">';
      html += '<div class="module-phase-title">' + escapeHtml(meta.label) + "</div>";
      list.forEach(function (m) {
        const cls = "module-btn" + (m.id === activeId ? " active" : "");
        html += (
          '<button type="button" class="' + cls + '" id="module-btn-' + escapeHtml(m.id) + '" data-testid="module-btn-' + escapeHtml(m.id) + '" data-module-id="' + escapeHtml(m.id) + '">' +
            '<span class="module-btn-title">' + escapeHtml(m.title) + "</span>" +
            '<span class="module-btn-id">' + escapeHtml(m.id) + "</span>" +
          "</button>"
        );
      });
      html += "</div>";
    });
    container.innerHTML = html;

    container.querySelectorAll(".module-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        selectModule(btn.getAttribute("data-module-id"));
      });
    });
  }

  function selectModule(moduleId) {
    const mod = state.modules.find(function (m) { return m.id === moduleId; });
    if (!mod) return;
    switchWbMode("presets");
    state.currentModule = mod;
    renderModuleSelector();

    $("wb-form-error").classList.add("hidden");
    const meta = PHASE_META[mod.group || mod.phase] || PHASE_META.phase1;
    $("wb-module-badges").innerHTML =
      '<span class="badge ' + meta.badge + '">' + escapeHtml(meta.label) + "</span>" +
      '<span class="badge badge-neutral">' + escapeHtml(mod.id) + "</span>";
    $("wb-module-title").textContent = mod.title;
    $("wb-module-desc").textContent = mod.description || mod.summary || "";
    $("wb-underlying-tags").innerHTML = (mod.underlying_modules || [])
      .map(function (u) { return '<span class="underlying-tag">' + escapeHtml(u) + "</span>"; })
      .join("");

    // Render Presets
    const presetSelect = $("param-preset");
    const presets = Array.isArray(mod.presets) ? mod.presets : [];
    presetSelect.innerHTML = presets
      .map(function (p) {
        return '<option value="' + escapeHtml(p.id) + '">' + escapeHtml(p.label || p.id) + "</option>";
      })
      .join("");

    renderModuleFields(mod);
    if (presets.length > 0) {
      applyPresetDefaults(presets[0].id);
    }
  }

  function renderModuleFields(mod) {
    const grid = $("wb-params-grid");
    const fields = Array.isArray(mod.fields) ? mod.fields : [];
    const renderable = fields.filter(function (f) { return f.name !== "preset"; });

    grid.innerHTML = renderable
      .map(function (f) {
        const inputId = "param-" + f.name;
        const testId = "param-" + f.name;
        const boundsText =
          f.min !== undefined && f.max !== undefined
            ? "[" + f.min + ", " + f.max + "]"
            : "";

        let controlHtml = "";
        if (f.type === "bool") {
          controlHtml =
            '<label class="checkbox-row" for="' + escapeHtml(inputId) + '">' +
              '<input type="checkbox" id="' + escapeHtml(inputId) + '" data-testid="' + escapeHtml(testId) + '" name="' + escapeHtml(f.name) + '"' + (f.default ? " checked" : "") + " />" +
              "<span>启用 (" + escapeHtml(f.name) + ")</span>" +
            "</label>";
        } else if (f.type === "select" || Array.isArray(f.options)) {
          const opts = (f.options || []).map(function (opt) {
            const val = typeof opt === "object" ? opt.value : opt;
            const lbl = typeof opt === "object" ? (opt.label || opt.value) : opt;
            const selected = String(val) === String(f.default) ? " selected" : "";
            return '<option value="' + escapeHtml(val) + '"' + selected + ">" + escapeHtml(lbl) + "</option>";
          });
          controlHtml =
            '<select class="form-control" id="' + escapeHtml(inputId) + '" data-testid="' + escapeHtml(testId) + '" name="' + escapeHtml(f.name) + '">' +
              opts.join("") +
            "</select>";
        } else if (f.type === "int" || f.type === "float") {
          const stepAttr = f.step !== undefined ? String(f.step) : (f.type === "int" ? "1" : "any");
          const minAttr = f.min !== undefined ? ' min="' + escapeHtml(f.min) + '"' : "";
          const maxAttr = f.max !== undefined ? ' max="' + escapeHtml(f.max) + '"' : "";
          controlHtml =
            '<input type="number" class="form-control" id="' + escapeHtml(inputId) + '" data-testid="' + escapeHtml(testId) + '" name="' + escapeHtml(f.name) + '" value="' + escapeHtml(f.default !== undefined ? f.default : "") + '" step="' + escapeHtml(stepAttr) + '"' + minAttr + maxAttr + " />";
        } else {
          const isSecret = Boolean(f.sensitive) || f.name === "api_key";
          const inputType = isSecret ? "password" : "text";
          const autoAttr = isSecret ? ' autocomplete="new-password" placeholder="可选 (仅当次透传，绝不留存)"' : "";
          controlHtml =
            '<input type="' + inputType + '" class="form-control" id="' + escapeHtml(inputId) + '" data-testid="' + escapeHtml(testId) + '" name="' + escapeHtml(f.name) + '" value="' + escapeHtml(f.default !== undefined && f.default !== null ? f.default : "") + '"' + autoAttr + " />";
        }

        return (
          '<div class="param-field" id="field-wrap-' + escapeHtml(f.name) + '">' +
            '<div class="field-label-row">' +
              '<label class="field-label" for="' + escapeHtml(inputId) + '">' + escapeHtml(f.label || f.name) + "</label>" +
              (boundsText ? '<span class="field-bounds">' + escapeHtml(boundsText) + "</span>" : "") +
            "</div>" +
            controlHtml +
            (f.description ? '<div class="field-desc">' + escapeHtml(f.description) + "</div>" : "") +
          "</div>"
        );
      })
      .join("");
  }

  function applyPresetDefaults(presetId) {
    const mod = state.currentModule;
    if (!mod) return;
    const presets = Array.isArray(mod.presets) ? mod.presets : [];
    const presetObj = presets.find(function (p) { return p.id === presetId; }) || presets[0];
    if (!presetObj) return;

    $("param-preset").value = presetObj.id;
    $("wb-preset-desc").textContent = presetObj.description || "";

    const defaults = presetObj.defaults || {};
    const fields = Array.isArray(mod.fields) ? mod.fields : [];

    // First reset every field to schema default, then apply preset.defaults override
    fields.forEach(function (f) {
      if (f.name === "preset") return;
      const el = $("param-" + f.name);
      if (!el) return;
      const val = Object.prototype.hasOwnProperty.call(defaults, f.name) ? defaults[f.name] : f.default;
      if (f.type === "bool") {
        el.checked = Boolean(val);
      } else {
        el.value = val !== undefined && val !== null ? String(val) : "";
      }
      const wrap = $("field-wrap-" + f.name);
      if (wrap) wrap.classList.remove("field-invalid");
    });
  }

  function collectParams() {
    const mod = state.currentModule;
    if (!mod) return null;

    const params = {
      preset: $("param-preset").value
    };
    const errors = [];
    const fields = Array.isArray(mod.fields) ? mod.fields : [];

    fields.forEach(function (f) {
      if (f.name === "preset") return;
      const el = $("param-" + f.name);
      const wrap = $("field-wrap-" + f.name);
      if (wrap) wrap.classList.remove("field-invalid");
      if (!el) return;

      if (f.type === "bool") {
        params[f.name] = Boolean(el.checked);
      } else if (f.type === "int") {
        const raw = el.value.trim();
        const num = Number(raw);
        if (raw === "" || !Number.isFinite(num) || !Number.isInteger(num)) {
          errors.push((f.label || f.name) + " 必须为整数");
          if (wrap) wrap.classList.add("field-invalid");
          return;
        }
        if (f.min !== undefined && num < f.min) {
          errors.push((f.label || f.name) + " 不能小于 " + f.min);
          if (wrap) wrap.classList.add("field-invalid");
          return;
        }
        if (f.max !== undefined && num > f.max) {
          errors.push((f.label || f.name) + " 不能大于 " + f.max);
          if (wrap) wrap.classList.add("field-invalid");
          return;
        }
        params[f.name] = num;
      } else if (f.type === "float") {
        const raw = el.value.trim();
        const num = Number(raw);
        if (raw === "" || !Number.isFinite(num)) {
          errors.push((f.label || f.name) + " 必须为有效数值");
          if (wrap) wrap.classList.add("field-invalid");
          return;
        }
        if (f.min !== undefined && num < f.min) {
          errors.push((f.label || f.name) + " 不能小于 " + f.min);
          if (wrap) wrap.classList.add("field-invalid");
          return;
        }
        if (f.max !== undefined && num > f.max) {
          errors.push((f.label || f.name) + " 不能大于 " + f.max);
          if (wrap) wrap.classList.add("field-invalid");
          return;
        }
        params[f.name] = num;
      } else {
        params[f.name] = el.value;
      }
    });

    if (errors.length > 0) {
      $("wb-form-error").textContent = "参数校验未通过: " + errors.join("；");
      $("wb-form-error").classList.remove("hidden");
      return null;
    }

    $("wb-form-error").classList.add("hidden");
    return params;
  }

  function setRunningState(running, statusText) {
    state.isRunning = running;
    $("btn-run-sync").disabled = running;
    $("btn-run-async").disabled = running;
    const cancelBtn = $("btn-cancel-active-job");
    if (cancelBtn) {
      if (running && state.activeJobId) cancelBtn.classList.remove("hidden");
      else cancelBtn.classList.add("hidden");
    }
    const bar = $("job-status-bar");
    if (running) {
      bar.classList.remove("hidden");
      $("job-spinner").classList.remove("hidden");
      $("job-status-text").textContent = statusText || "计算运行中...";
    } else if (statusText) {
      bar.classList.remove("hidden");
      $("job-spinner").classList.add("hidden");
      $("job-status-text").textContent = statusText;
    } else {
      bar.classList.add("hidden");
    }
  }

  async function runModuleSync() {
    if (!state.currentModule || state.isRunning) return;
    const params = collectParams();
    if (!params) return;

    const t0 = performance.now();
    state.activeJobId = null;
    setRunningState(true, "同步求解中 (" + state.currentModule.id + ")...");
    try {
      const data = await apiFetch("/api/modules/" + encodeURIComponent(state.currentModule.id) + "/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params)
      });
      const dt = ((performance.now() - t0) / 1000).toFixed(2);
      setRunningState(false, "同步执行完成 · 耗时 " + dt + "s");
      renderModuleResult(data.result);
    } catch (err) {
      setRunningState(false, "");
      if (window.WorkbenchApi && err && err.payload && err.payload.error_fields) {
        window.WorkbenchApi.applyFieldErrors($("wb-params-grid"), err.payload.error_fields);
      }
      $("wb-form-error").textContent = "执行失败: " + err.message;
      $("wb-form-error").classList.remove("hidden");
    }
  }

  async function runModuleAsync() {
    if (!state.currentModule || state.isRunning) return;
    const params = collectParams();
    if (!params) return;

    if (state.stopJobMonitor) {
      state.stopJobMonitor();
      state.stopJobMonitor = null;
    }
    if (state.activeJobTimer) {
      clearTimeout(state.activeJobTimer);
      state.activeJobTimer = null;
    }

    setRunningState(true, "正在提交后台任务...");
    try {
      const submitData = await apiFetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          module_id: state.currentModule.id,
          params: params
        })
      });

      const job = submitData.job || {};
      const jobId = job.job_id;
      if (!jobId) throw new Error("未返回有效 job_id");

      state.activeJobId = jobId;
      if (window.WorkbenchStore) window.WorkbenchStore.upsertJob(job);
      refreshJobBadgeAndDrawer();
      setRunningState(true, "后台任务已入队 (" + jobId.slice(0, 8) + ")...");

      if (window.WorkbenchApi && typeof window.WorkbenchApi.monitorJob === "function") {
        state.stopJobMonitor = window.WorkbenchApi.monitorJob(jobId, {
          onProgress: function (j) {
            refreshJobBadgeAndDrawer();
            if (j.status === "queued" || j.status === "running") {
              const p = j.progress || {};
              const pctTxt = Number.isFinite(Number(p.pct)) ? (" " + Number(p.pct).toFixed(0) + "%") : "";
              setRunningState(true, "后台任务 " + j.status + pctTxt + " (" + jobId.slice(0, 8) + ")...");
            }
          },
          onComplete: function (j) {
            state.stopJobMonitor = null;
            state.activeJobId = null;
            refreshJobBadgeAndDrawer();
            if (j.status === "succeeded") {
              setRunningState(false, "后台任务完成 · 耗时 " + formatNumber(j.elapsed_s, 2) + "s");
              renderModuleResult(j.result);
            } else if (j.status === "cancelled") {
              setRunningState(false, "后台任务已取消");
            } else {
              setRunningState(false, "");
              $("wb-form-error").textContent = "后台任务失败: " + (j.error || "未知错误");
              $("wb-form-error").classList.remove("hidden");
            }
          },
          onError: function (pollErr) {
            state.stopJobMonitor = null;
            state.activeJobId = null;
            setRunningState(false, "");
            $("wb-form-error").textContent = "轮询任务状态失败: " + pollErr.message;
            $("wb-form-error").classList.remove("hidden");
          }
        });
        return;
      }
    } catch (err) {
      state.activeJobId = null;
      setRunningState(false, "");
      $("wb-form-error").textContent = "提交后台任务失败: " + err.message;
      $("wb-form-error").classList.remove("hidden");
    }
  }

  function renderModuleResult(result) {
    if (!result) return;
    state.lastResult = result;
    const panel = $("workbench-results");
    panel.classList.remove("hidden");
    state.chartInstances = [];

    $("result-title").textContent = "计算结果 · " + (result.module_id || "");
    $("result-elapsed").textContent = "耗时 " + formatNumber(result.elapsed_s, 2) + " s";

    const badges = [
      '<span class="badge badge-ok">状态: ' + escapeHtml(result.status || "ok") + "</span>",
      '<span class="badge badge-neutral">Preset: ' + escapeHtml(result.preset || "default") + "</span>"
    ];
    (result.underlying_modules || []).forEach(function (um) {
      badges.push('<span class="underlying-tag">' + escapeHtml(um) + "</span>");
    });
    $("result-meta-badges").innerHTML = badges.join(" ");

    // Summary Cards
    const cards = Array.isArray(result.summary_cards) ? result.summary_cards : [];
    $("result-summary-cards").innerHTML = cards
      .map(function (c) {
        const deltaStr = c.delta !== undefined && c.delta !== null && c.delta !== "" ? String(c.delta) : "";
        const deltaCls = deltaStr.indexOf("-") === 0 ? "negative" : "positive";
        return (
          '<div class="kpi-card">' +
            '<div class="kpi-label">' + escapeHtml(c.label) + "</div>" +
            '<div class="kpi-value-row">' +
              '<span class="kpi-value">' + formatCell(c.value) + "</span>" +
              (c.unit ? '<span class="kpi-unit">' + escapeHtml(c.unit) + "</span>" : "") +
            "</div>" +
            (deltaStr ? '<div class="kpi-delta ' + deltaCls + '">' + escapeHtml(deltaStr) + "</div>" : "") +
          "</div>"
        );
      })
      .join("");

    // Charts & Topology
    renderResultCharts(result.charts || []);

    // Markdown Brief
    const briefCard = $("result-brief-card");
    if (result.markdown_brief) {
      briefCard.classList.remove("hidden");
      $("result-markdown-brief").innerHTML = renderMarkdown(result.markdown_brief);
    } else {
      briefCard.classList.add("hidden");
      $("result-markdown-brief").innerHTML = "";
    }

    // Tables
    renderResultTables(result.tables || []);

    // Diagnostics
    $("result-diagnostics").textContent = JSON.stringify(result.diagnostics || {}, null, 2);
  }

  function renderResultTables(tables) {
    const container = $("result-tables");
    if (!tables || tables.length === 0) {
      container.innerHTML = "";
      return;
    }

    container.innerHTML = tables
      .map(function (tbl, tIdx) {
        const cols = Array.isArray(tbl.columns) ? tbl.columns : [];
        const rows = Array.isArray(tbl.rows) ? tbl.rows : [];
        let html =
          '<div class="card">' +
            '<div class="card-header"><h3>' + escapeHtml(tbl.title || tbl.id || "数据表") + '</h3>' +
            '<div class="chart-card-actions"><span class="muted-text">' + rows.length + " 行</span>" +
            '<button type="button" class="btn btn-ghost btn-sm btn-export-csv" data-table-idx="' + tIdx + '">导出 CSV</button></div></div>' +
            '<div class="table-scroll"><table class="data-table"><thead><tr>';
        cols.forEach(function (c) {
          html += "<th>" + escapeHtml(c) + "</th>";
        });
        html += "</tr></thead><tbody>";
        rows.forEach(function (r) {
          html += "<tr>";
          for (let i = 0; i < cols.length; i++) {
            html += "<td>" + formatCell(r[i]) + "</td>";
          }
          html += "</tr>";
        });
        html += "</tbody></table></div></div>";
        return html;
      })
      .join("");

    container.querySelectorAll(".btn-export-csv").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const idx = Number(btn.getAttribute("data-table-idx"));
        const tbl = tables[idx];
        if (!tbl || !window.EngineeringCharts) return;
        const fname = (tbl.id || tbl.title || "table") + ".csv";
        window.EngineeringCharts.exportTableCsv(tbl.columns || [], tbl.rows || [], fname);
      });
    });
  }

  /* ==================== Charting & SVG Topology Engine ==================== */
  function renderResultCharts(charts) {
    const grid = $("result-charts-grid");
    if (!charts || charts.length === 0) {
      grid.innerHTML = "";
      return;
    }

    grid.innerHTML = charts
      .map(function (ch, idx) {
        const isWide = ch.type === "network" || ch.type === "heatmap" || charts.length === 1;
        const cardCls = "chart-card" + (isWide ? " chart-card-wide" : "");

        let legendHtml = "";
        if (ch.type === "line" || ch.type === "bar") {
          const series = Array.isArray(ch.series) ? ch.series : [];
          legendHtml = '<div class="chart-legend">' +
            series.map(function (s, sIdx) {
              const color = PALETTE[sIdx % PALETTE.length];
              const swCls = "legend-swatch" + (s.dashed ? " dashed" : "");
              return (
                '<span class="legend-item">' +
                  '<span class="' + swCls + '" style="background:' + color + ";color:" + color + '"></span>' +
                  "<span>" + escapeHtml(s.name) + "</span>" +
                "</span>"
              );
            }).join("") +
            (ch.threshold
              ? '<span class="legend-item"><span class="legend-swatch dashed" style="color:#dc2626"></span><span>' + escapeHtml(ch.threshold.label || "阈值") + "</span></span>"
              : "") +
          "</div>";
        }

        const bodyHtml = ch.type === "network"
          ? '<div class="chart-svg-wrap" id="chart-wrap-' + idx + '"></div>'
          : '<div class="chart-canvas-wrap"><canvas id="chart-canvas-' + idx + '"></canvas><div class="chart-tooltip hidden" id="chart-tooltip-' + idx + '"></div></div>';

        return (
          '<div class="' + cardCls + '" data-chart-id="' + escapeHtml(ch.id || String(idx)) + '">' +
            '<div class="chart-card-header"><div><h4>' + escapeHtml(ch.title || "图表") + "</h4>" + legendHtml + '</div><button type="button" class="btn btn-ghost btn-sm btn-export-png" data-chart-idx="' + idx + '">导出 PNG</button></div>' +
            bodyHtml +
          "</div>"
        );
      })
      .join("");

    charts.forEach(function (ch, idx) {
      if (ch.type === "network") {
        renderNetworkSvg($("chart-wrap-" + idx), ch);
      } else {
        const canvas = $("chart-canvas-" + idx);
        const tooltip = $("chart-tooltip-" + idx);
        state.chartInstances.push({ canvas: canvas, tooltip: tooltip, chart: ch });
        drawChartByType(canvas, tooltip, ch);
      }
    });

    grid.querySelectorAll(".btn-export-png").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const idx = Number(btn.getAttribute("data-chart-idx"));
        const ch = charts[idx];
        if (!ch || !window.EngineeringCharts) return;
        const fname = (ch.id || ch.title || "chart") + ".png";
        if (ch.type === "network") {
          const wrap = $("chart-wrap-" + idx);
          const svg = wrap ? wrap.querySelector("svg") : null;
          if (svg) window.EngineeringCharts.exportSvgPng(svg, fname);
        } else {
          const cvs = $("chart-canvas-" + idx);
          if (cvs) window.EngineeringCharts.exportCanvasPng(cvs, fname);
        }
      });
    });
  }

  function redrawActiveCharts() {
    state.chartInstances.forEach(function (inst) {
      drawChartByType(inst.canvas, inst.tooltip, inst.chart);
    });
    if (state.activeTab === "compare" && state.compareResult) {
      renderCompareChart();
    }
  }

  function drawChartByType(canvas, tooltip, ch) {
    if (!canvas) return;
    if (ch.type === "line") {
      drawLineChart(canvas, tooltip, ch);
    } else if (ch.type === "bar") {
      drawBarChart(canvas, tooltip, ch);
    } else if (ch.type === "heatmap") {
      drawHeatmapChart(canvas, tooltip, ch);
    }
  }

  function setupHiDpiCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width));
    const h = Math.max(240, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  function computeNiceBounds(minVal, maxVal) {
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return { min: 0, max: 1 };
    if (minVal === maxVal) {
      const pad = Math.abs(minVal) * 0.1 || 1;
      return { min: minVal - pad, max: maxVal + pad };
    }
    const span = maxVal - minVal;
    return { min: minVal - span * 0.06, max: maxVal + span * 0.08 };
  }

  function formatAxisNum(val) {
    if (!Number.isFinite(val)) return "";
    const abs = Math.abs(val);
    if (abs >= 1e5 || (abs > 0 && abs < 1e-3)) return val.toExponential(1);
    if (abs >= 100) return val.toFixed(0);
    if (abs >= 10) return val.toFixed(1);
    return val.toFixed(2);
  }

  function drawLineChart(canvas, tooltip, ch) {
    const setup = setupHiDpiCanvas(canvas);
    const ctx = setup.ctx;
    const w = setup.w;
    const h = setup.h;
    const pad = { top: 18, right: 20, bottom: 42, left: 58 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const xRaw = Array.isArray(ch.x) ? ch.x : [];
    const series = Array.isArray(ch.series) ? ch.series : [];
    if (series.length === 0) return;

    const nPts = xRaw.length > 0 ? xRaw.length : (series[0].y ? series[0].y.length : 0);
    if (nPts === 0) return;

    const xNums = [];
    for (let i = 0; i < nPts; i++) {
      const v = xRaw[i] !== undefined ? Number(xRaw[i]) : i;
      xNums.push(Number.isFinite(v) ? v : i);
    }

    let xMin = Math.min.apply(null, xNums);
    let xMax = Math.max.apply(null, xNums);
    if (xMin === xMax) { xMin -= 1; xMax += 1; }

    let yMin = Infinity;
    let yMax = -Infinity;
    series.forEach(function (s) {
      (s.y || []).forEach(function (v) {
        if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
          const n = Number(v);
          if (n < yMin) yMin = n;
          if (n > yMax) yMax = n;
        }
      });
    });
    if (ch.threshold && Number.isFinite(Number(ch.threshold.value))) {
      const tv = Number(ch.threshold.value);
      if (tv < yMin) yMin = tv;
      if (tv > yMax) yMax = tv;
    }
    if (!Number.isFinite(yMin)) { yMin = 0; yMax = 1; }
    const yb = computeNiceBounds(yMin, yMax);
    yMin = yb.min;
    yMax = yb.max;

    function xToPx(xv) { return pad.left + ((xv - xMin) / (xMax - xMin)) * pw; }
    function yToPx(yv) { return pad.top + ph - ((yv - yMin) / (yMax - yMin)) * ph; }

    // Grid & Axes
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "11px Consolas, monospace";
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    const yTicks = 5;
    for (let t = 0; t <= yTicks; t++) {
      const val = yMin + ((yMax - yMin) * t) / yTicks;
      const py = yToPx(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + pw, py);
      ctx.stroke();
      ctx.fillText(formatAxisNum(val), pad.left - 7, py);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xTicks = Math.min(5, Math.max(2, nPts - 1));
    for (let t = 0; t <= xTicks; t++) {
      const val = xMin + ((xMax - xMin) * t) / xTicks;
      const px = xToPx(val);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + ph);
      ctx.stroke();
      ctx.fillText(formatAxisNum(val), px, pad.top + ph + 6);
    }

    // Axis border & labels
    ctx.strokeStyle = "#94a3b8";
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top + ph);
    ctx.stroke();

    ctx.fillStyle = "#475569";
    ctx.font = "11.5px Microsoft YaHei, sans-serif";
    if (ch.x_label) {
      ctx.textAlign = "center";
      ctx.fillText(ch.x_label, pad.left + pw / 2, h - 16);
    }
    if (ch.y_label) {
      ctx.save();
      ctx.translate(14, pad.top + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.fillText(ch.y_label, 0, 0);
      ctx.restore();
    }

    // Threshold line
    if (ch.threshold && Number.isFinite(Number(ch.threshold.value))) {
      const ty = yToPx(Number(ch.threshold.value));
      ctx.save();
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, ty);
      ctx.lineTo(pad.left + pw, ty);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#dc2626";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(ch.threshold.label || String(ch.threshold.value), pad.left + pw - 4, ty - 3);
      ctx.restore();
    }

    // Draw series
    series.forEach(function (s, sIdx) {
      const ys = Array.isArray(s.y) ? s.y : [];
      ctx.save();
      ctx.strokeStyle = PALETTE[sIdx % PALETTE.length];
      ctx.lineWidth = 2.1;
      if (s.dashed) ctx.setLineDash([5, 4]);

      let penDown = false;
      ctx.beginPath();
      for (let i = 0; i < nPts && i < ys.length; i++) {
        const yv = ys[i];
        if (yv === null || yv === undefined || !Number.isFinite(Number(yv))) {
          penDown = false;
          continue;
        }
        const px = xToPx(xNums[i]);
        const py = yToPx(Number(yv));
        if (!penDown) {
          ctx.moveTo(px, py);
          penDown = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      ctx.restore();
    });

    // Hover Tooltip
    canvas.onmousemove = function (ev) {
      if (!tooltip) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      if (mx < pad.left || mx > pad.left + pw || my < pad.top || my > pad.top + ph) {
        tooltip.classList.add("hidden");
        return;
      }
      const targetX = xMin + ((mx - pad.left) / pw) * (xMax - xMin);
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < nPts; i++) {
        const d = Math.abs(xNums[i] - targetX);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }

      let html = "<div><strong>" + escapeHtml(ch.x_label || "x") + ": " + formatNumber(xNums[bestIdx]) + "</strong></div>";
      series.forEach(function (s, sIdx) {
        const val = s.y && s.y[bestIdx] !== undefined ? s.y[bestIdx] : null;
        const color = PALETTE[sIdx % PALETTE.length];
        html += '<div><span style="color:' + color + '">●</span> ' + escapeHtml(s.name) + ": <strong>" + formatNumber(val) + "</strong></div>";
      });
      tooltip.innerHTML = html;
      tooltip.classList.remove("hidden");
      tooltip.style.left = Math.min(w - 200, Math.max(8, mx + 12)) + "px";
      tooltip.style.top = Math.max(8, my - 20) + "px";
    };
    canvas.onmouseleave = function () {
      if (tooltip) tooltip.classList.add("hidden");
    };
  }

  function drawBarChart(canvas, tooltip, ch) {
    const setup = setupHiDpiCanvas(canvas);
    const ctx = setup.ctx;
    const w = setup.w;
    const h = setup.h;
    const labels = Array.isArray(ch.labels) && ch.labels.length > 0 ? ch.labels : (Array.isArray(ch.x) ? ch.x : []);
    const series = Array.isArray(ch.series) ? ch.series : [];
    const nCats = labels.length;
    if (nCats === 0 || series.length === 0) return;

    const pad = { top: 18, right: 18, bottom: nCats > 6 ? 72 : 48, left: 58 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    let yMin = 0;
    let yMax = 0;
    series.forEach(function (s) {
      (s.y || []).forEach(function (v) {
        const n = Number(v);
        if (Number.isFinite(n)) {
          if (n < yMin) yMin = n;
          if (n > yMax) yMax = n;
        }
      });
    });
    if (ch.threshold && Number.isFinite(Number(ch.threshold.value))) {
      const tv = Number(ch.threshold.value);
      if (tv < yMin) yMin = tv;
      if (tv > yMax) yMax = tv;
    }
    if (yMin === 0 && yMax === 0) yMax = 1;
    const span = yMax - yMin;
    if (yMin < 0) yMin -= span * 0.08;
    if (yMax > 0) yMax += span * 0.08;

    function yToPx(yv) { return pad.top + ph - ((yv - yMin) / (yMax - yMin)) * ph; }
    const zeroY = yToPx(0);

    // Grid
    ctx.strokeStyle = "#e2e8f0";
    ctx.font = "11px Consolas, monospace";
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let t = 0; t <= 4; t++) {
      const val = yMin + ((yMax - yMin) * t) / 4;
      const py = yToPx(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + pw, py);
      ctx.stroke();
      ctx.fillText(formatAxisNum(val), pad.left - 7, py);
    }

    // Zero baseline
    ctx.strokeStyle = "#64748b";
    ctx.beginPath();
    ctx.moveTo(pad.left, zeroY);
    ctx.lineTo(pad.left + pw, zeroY);
    ctx.stroke();

    if (ch.threshold && Number.isFinite(Number(ch.threshold.value))) {
      const ty = yToPx(Number(ch.threshold.value));
      ctx.save();
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, ty);
      ctx.lineTo(pad.left + pw, ty);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#dc2626";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(ch.threshold.label || String(ch.threshold.value), pad.left + pw - 4, ty - 3);
      ctx.restore();
    }

    const groupW = pw / nCats;
    const innerPad = Math.max(4, groupW * 0.16);
    const barW = Math.max(4, (groupW - innerPad * 2) / series.length);
    const hitBoxes = [];

    for (let c = 0; c < nCats; c++) {
      const gx = pad.left + c * groupW;
      for (let sIdx = 0; sIdx < series.length; sIdx++) {
        const rawVal = series[sIdx].y ? series[sIdx].y[c] : 0;
        const val = Number(rawVal);
        if (!Number.isFinite(val)) continue;
        const bx = gx + innerPad + sIdx * barW;
        const by = yToPx(val);
        const top = Math.min(by, zeroY);
        const height = Math.max(2, Math.abs(zeroY - by));

        let color = PALETTE[sIdx % PALETTE.length];
        if (series.length === 1 && yMin < 0) {
          color = val < 0 ? "#dc2626" : "#0d9488";
        }
        ctx.fillStyle = color;
        ctx.fillRect(bx, top, Math.max(2, barW - 2), height);
        hitBoxes.push({
          x: bx,
          y: top,
          w: Math.max(4, barW - 2),
          h: Math.max(10, height),
          label: String(labels[c]),
          seriesName: series[sIdx].name,
          value: val
        });
      }

      // X Label
      ctx.save();
      ctx.fillStyle = "#475569";
      ctx.font = "11px Microsoft YaHei, sans-serif";
      const cx = gx + groupW / 2;
      const lbl = String(labels[c]);
      const shortLbl = lbl.length > 14 ? lbl.slice(0, 12) + "…" : lbl;
      if (nCats > 6) {
        ctx.translate(cx, pad.top + ph + 8);
        ctx.rotate(-0.38);
        ctx.textAlign = "right";
        ctx.fillText(shortLbl, 0, 0);
      } else {
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(shortLbl, cx, pad.top + ph + 8);
      }
      ctx.restore();
    }

    canvas.onmousemove = function (ev) {
      if (!tooltip) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const hit = hitBoxes.find(function (b) {
        return mx >= b.x && mx <= b.x + b.w && my >= pad.top && my <= pad.top + ph;
      });
      if (!hit) {
        tooltip.classList.add("hidden");
        return;
      }
      tooltip.innerHTML =
        "<div><strong>" + escapeHtml(hit.label) + "</strong></div>" +
        "<div>" + escapeHtml(hit.seriesName) + ": <strong>" + formatNumber(hit.value) + "</strong></div>";
      tooltip.classList.remove("hidden");
      tooltip.style.left = Math.min(w - 190, Math.max(8, mx + 12)) + "px";
      tooltip.style.top = Math.max(8, my - 24) + "px";
    };
    canvas.onmouseleave = function () {
      if (tooltip) tooltip.classList.add("hidden");
    };
  }

  function heatColor(t) {
    // Clean reservoir white -> sky -> deep ocean blue
    const c = Math.max(0, Math.min(1, t));
    const r = Math.round(240 - c * 226);
    const g = Math.round(249 - c * 133);
    const b = Math.round(255 - c * 62);
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function drawHeatmapChart(canvas, tooltip, ch) {
    const setup = setupHiDpiCanvas(canvas);
    const ctx = setup.ctx;
    const w = setup.w;
    const h = setup.h;

    const xLabels = Array.isArray(ch.x_labels) ? ch.x_labels : [];
    const yLabels = Array.isArray(ch.y_labels) ? ch.y_labels : [];
    const matrix = Array.isArray(ch.values) ? ch.values : [];
    const nRows = yLabels.length || matrix.length;
    const nCols = xLabels.length || (matrix[0] ? matrix[0].length : 0);
    if (nRows === 0 || nCols === 0) return;

    const pad = { top: 20, right: 64, bottom: 48, left: 86 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const cw = pw / nCols;
    const chCell = ph / nRows;

    let minV = Infinity;
    let maxV = -Infinity;
    for (let r = 0; r < nRows; r++) {
      for (let c = 0; c < nCols; c++) {
        const v = Number(matrix[r] && matrix[r][c]);
        if (Number.isFinite(v)) {
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
      }
    }
    if (!Number.isFinite(minV)) { minV = 0; maxV = 1; }
    if (minV === maxV) maxV = minV + 1;

    for (let r = 0; r < nRows; r++) {
      for (let c = 0; c < nCols; c++) {
        const raw = matrix[r] && matrix[r][c];
        const v = Number(raw);
        const norm = Number.isFinite(v) ? (v - minV) / (maxV - minV) : 0;
        const x0 = pad.left + c * cw;
        const y0 = pad.top + r * chCell;
        ctx.fillStyle = heatColor(norm);
        ctx.fillRect(x0, y0, cw, chCell);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.strokeRect(x0, y0, cw, chCell);

        if (nRows <= 12 && nCols <= 12 && Number.isFinite(v)) {
          ctx.fillStyle = norm > 0.55 ? "#ffffff" : "#0f172a";
          ctx.font = "11px Consolas, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(formatNumber(v, 3), x0 + cw / 2, y0 + chCell / 2);
        }
      }
    }

    // Labels
    ctx.fillStyle = "#334155";
    ctx.font = "11px Microsoft YaHei, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let r = 0; r < nRows; r++) {
      ctx.fillText(String(yLabels[r] || r), pad.left - 8, pad.top + (r + 0.5) * chCell);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let c = 0; c < nCols; c++) {
      ctx.fillText(String(xLabels[c] || c), pad.left + (c + 0.5) * cw, pad.top + ph + 8);
    }

    // Colorbar
    const barX = pad.left + pw + 14;
    const barW = 14;
    for (let i = 0; i < ph; i++) {
      ctx.fillStyle = heatColor(1 - i / ph);
      ctx.fillRect(barX, pad.top + i, barW, 1.5);
    }
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(barX, pad.top, barW, ph);
    ctx.fillStyle = "#475569";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(formatNumber(maxV, 2), barX + barW + 4, pad.top);
    ctx.textBaseline = "bottom";
    ctx.fillText(formatNumber(minV, 2), barX + barW + 4, pad.top + ph);

    canvas.onmousemove = function (ev) {
      if (!tooltip) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const col = Math.floor((mx - pad.left) / cw);
      const row = Math.floor((my - pad.top) / chCell);
      if (col < 0 || col >= nCols || row < 0 || row >= nRows) {
        tooltip.classList.add("hidden");
        return;
      }
      const val = matrix[row] ? matrix[row][col] : null;
      tooltip.innerHTML =
        "<div><strong>" + escapeHtml(yLabels[row] || row) + " → " + escapeHtml(xLabels[col] || col) + "</strong></div>" +
        "<div>数值: <strong>" + formatNumber(val, 4) + "</strong></div>";
      tooltip.classList.remove("hidden");
      tooltip.style.left = Math.min(w - 190, Math.max(8, mx + 12)) + "px";
      tooltip.style.top = Math.max(8, my - 22) + "px";
    };
    canvas.onmouseleave = function () {
      if (tooltip) tooltip.classList.add("hidden");
    };
  }

  function renderNetworkSvg(container, ch) {
    if (!container) return;
    const nodes = Array.isArray(ch.nodes) ? ch.nodes : [];
    const edges = Array.isArray(ch.edges) ? ch.edges : [];
    if (nodes.length === 0) {
      container.innerHTML = '<div class="empty-state">无网络拓扑节点</div>';
      return;
    }

    const vw = 760;
    const vh = 360;
    const padX = 76;
    const padY = 48;

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    nodes.forEach(function (n) {
      const nx = Number(n.x);
      const ny = Number(n.y);
      if (Number.isFinite(nx)) { minX = Math.min(minX, nx); maxX = Math.max(maxX, nx); }
      if (Number.isFinite(ny)) { minY = Math.min(minY, ny); maxY = Math.max(maxY, ny); }
    });
    if (!Number.isFinite(minX) || minX === maxX) { minX = 0; maxX = 1; }
    if (!Number.isFinite(minY) || minY === maxY) { minY = 0; maxY = 1; }

    const nodePos = {};
    nodes.forEach(function (n, idx) {
      const nx = Number.isFinite(Number(n.x)) ? Number(n.x) : (idx % 4) / 3;
      const ny = Number.isFinite(Number(n.y)) ? Number(n.y) : Math.floor(idx / 4) / 2;
      const sx = padX + ((nx - minX) / (maxX - minX)) * (vw - padX * 2);
      const sy = padY + ((ny - minY) / (maxY - minY)) * (vh - padY * 2);
      nodePos[n.id] = { x: sx, y: sy, node: n };
    });

    let maxW = 0;
    edges.forEach(function (e) {
      const ew = Math.abs(Number(e.weight || 0));
      if (ew > maxW) maxW = ew;
    });
    if (maxW <= 0) maxW = 1;

    let svg = '<svg viewBox="0 0 ' + vw + " " + vh + '">';
    svg += '<defs><marker id="net-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" /></marker></defs>';

    // Count parallel edges between same node pair for subtle curve offset
    const pairCounts = {};
    edges.forEach(function (e) {
      const key = [e.source, e.target].sort().join("--");
      pairCounts[key] = (pairCounts[key] || 0) + 1;
    });
    const pairSeen = {};

    edges.forEach(function (e, idx) {
      const p1 = nodePos[e.source];
      const p2 = nodePos[e.target];
      if (!p1 || !p2) return;

      const key = [e.source, e.target].sort().join("--");
      const totalSame = pairCounts[key] || 1;
      const seenIdx = pairSeen[key] || 0;
      pairSeen[key] = seenIdx + 1;

      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const len = Math.hypot(dx, dy) || 1;
      const offsetScale = totalSame > 1 ? (seenIdx - (totalSame - 1) / 2) * 28 : 0;
      const cx = (p1.x + p2.x) / 2 - (dy / len) * offsetScale;
      const cy = (p1.y + p2.y) / 2 + (dx / len) * offsetScale;

      const roleText = String(e.role || e.channel || "").toLowerCase();
      let stroke = "#0284c7";
      if (roleText.indexOf("fast") !== -1 || roleText.indexOf("thief") !== -1) stroke = "#dc2626";
      else if (roleText.indexOf("slow") !== -1) stroke = "#d97706";
      else if (roleText.indexOf("aquifer") !== -1) stroke = "#0891b2";

      const weight = Number(e.weight || 0);
      const sw = 1.6 + (Math.abs(weight) / maxW) * 4.8;
      const dPath = "M " + p1.x.toFixed(1) + " " + p1.y.toFixed(1) + " Q " + cx.toFixed(1) + " " + cy.toFixed(1) + " " + p2.x.toFixed(1) + " " + p2.y.toFixed(1);

      svg +=
        '<path class="net-edge" data-edge-idx="' + idx + '" d="' + dPath + '" fill="none" stroke="' + stroke + '" stroke-width="' + sw.toFixed(2) + '" stroke-opacity="0.78" marker-end="url(#net-arrow)" style="cursor:pointer" />';
      if (offsetScale !== 0 || edges.length <= 16) {
        const lx = 0.25 * p1.x + 0.5 * cx + 0.25 * p2.x;
        const ly = 0.25 * p1.y + 0.5 * cy + 0.25 * p2.y;
        svg += '<text x="' + lx.toFixed(1) + '" y="' + (ly - 4).toFixed(1) + '" text-anchor="middle" font-size="10" fill="#334155" font-family="Consolas,monospace">' + formatNumber(weight, 2) + "</text>";
      }
    });

    nodes.forEach(function (n, idx) {
      const pos = nodePos[n.id];
      const role = String(n.role || "").toUpperCase();
      let fill = "#0284c7";
      if (role === "PROD") fill = "#0d9488";
      else if (role === "AQUIFER") fill = "#0891b2";

      svg += '<g class="net-node" data-node-idx="' + idx + '" style="cursor:pointer">';
      if (role === "AQUIFER") {
        svg += '<rect x="' + (pos.x - 16) + '" y="' + (pos.y - 16) + '" width="32" height="32" rx="6" fill="' + fill + '" stroke="#ffffff" stroke-width="2.5" />';
      } else {
        svg += '<circle cx="' + pos.x.toFixed(1) + '" cy="' + pos.y.toFixed(1) + '" r="15" fill="' + fill + '" stroke="#ffffff" stroke-width="2.5" />';
      }
      svg += '<text x="' + pos.x.toFixed(1) + '" y="' + (pos.y + 4).toFixed(1) + '" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">' + escapeHtml(role.slice(0, 3)) + "</text>";
      svg += '<text x="' + pos.x.toFixed(1) + '" y="' + (pos.y + 28).toFixed(1) + '" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">' + escapeHtml(n.label || n.id) + "</text>";
      svg += "</g>";
    });

    svg += "</svg>";
    svg += '<div class="chart-tooltip hidden" id="net-tooltip-' + escapeHtml(ch.id || "0") + '"></div>';
    container.innerHTML = svg;

    const tip = container.querySelector(".chart-tooltip");
    container.querySelectorAll(".net-edge").forEach(function (el) {
      el.addEventListener("mousemove", function (ev) {
        const e = edges[Number(el.getAttribute("data-edge-idx"))];
        if (!e || !tip) return;
        const rect = container.getBoundingClientRect();
        tip.innerHTML =
          "<div><strong>" + escapeHtml(e.source) + " → " + escapeHtml(e.target) + "</strong></div>" +
          "<div>通道/角色: " + escapeHtml((e.channel || "") + " " + (e.role || "")) + "</div>" +
          "<div>传导率/权重: <strong>" + formatNumber(e.weight, 4) + "</strong></div>";
        tip.classList.remove("hidden");
        tip.style.left = Math.min(rect.width - 200, Math.max(8, ev.clientX - rect.left + 12)) + "px";
        tip.style.top = Math.max(8, ev.clientY - rect.top - 24) + "px";
      });
      el.addEventListener("mouseleave", function () { if (tip) tip.classList.add("hidden"); });
    });

    container.querySelectorAll(".net-node").forEach(function (el) {
      el.addEventListener("mousemove", function (ev) {
        const n = nodes[Number(el.getAttribute("data-node-idx"))];
        if (!n || !tip) return;
        const rect = container.getBoundingClientRect();
        tip.innerHTML =
          "<div><strong>" + escapeHtml(n.label || n.id) + "</strong> (" + escapeHtml(n.role) + ")</div>" +
          "<div>ID: " + escapeHtml(n.id) + "</div>";
        tip.classList.remove("hidden");
        tip.style.left = Math.min(rect.width - 200, Math.max(8, ev.clientX - rect.left + 12)) + "px";
        tip.style.top = Math.max(8, ev.clientY - rect.top - 24) + "px";
      });
      el.addEventListener("mouseleave", function () { if (tip) tip.classList.add("hidden"); });
    });
  }

  /* ==================== Studio Mode, Job Drawer & Pinned A/B Compare ==================== */
  const STUDIO_STAGES = [
    { idx: 0, label: "Stage 0 · 模型与数据接入" },
    { idx: 1, label: "Stage 1 · 拟合与相渗反演" },
    { idx: 2, label: "Stage 2 · 拓扑剪枝与劈分" },
    { idx: 3, label: "Stage 3 · 方案与措施优化" },
    { idx: 4, label: "Stage 4 · 鲁棒闭环与 AI" }
  ];

  function switchWbMode(mode) {
    const next = mode === "studio" ? "studio" : "presets";
    if (window.WorkbenchStore) window.WorkbenchStore.setWbMode(next);
    const btnP = $("btn-mode-presets");
    const btnS = $("btn-mode-studio");
    const pw = $("preset-workspace");
    const sw = $("studio-workspace");
    const sp = $("studio-sidebar-panel");
    if (btnP) btnP.classList.toggle("active", next === "presets");
    if (btnS) btnS.classList.toggle("active", next === "studio");
    if (pw) pw.classList.toggle("hidden", next !== "presets");
    if (sw) sw.classList.toggle("hidden", next !== "studio");
    if (sp) sp.classList.toggle("hidden", next !== "studio");
    if (next === "studio") {
      renderStudioShell();
    }
  }

  function renderStudioShell() {
    if (!window.WorkbenchStore) return;
    const st = window.WorkbenchStore.getState();
    const stepper = $("studio-stage-stepper");
    const nav = $("studio-stage-nav");
    const tree = $("studio-artifacts-tree");

    if (stepper) {
      stepper.innerHTML = STUDIO_STAGES.map(function (s) {
        const cls = "stage-pill" + (s.idx === st.activeStage ? " active" : "");
        return '<button type="button" class="' + cls + '" data-studio-stage="' + s.idx + '">' + escapeHtml(s.label) + "</button>";
      }).join("");
      stepper.querySelectorAll("[data-studio-stage]").forEach(function (b) {
        b.addEventListener("click", function () {
          window.WorkbenchStore.setActiveStage(Number(b.getAttribute("data-studio-stage")));
          renderStudioShell();
        });
      });
    }

    if (nav) {
      nav.innerHTML = STUDIO_STAGES.map(function (s) {
        const cls = "studio-stage-btn" + (s.idx === st.activeStage ? " active" : "");
        return '<button type="button" class="' + cls + '" data-studio-nav-stage="' + s.idx + '"><span>' + escapeHtml(s.label) + "</span></button>";
      }).join("");
      nav.querySelectorAll("[data-studio-nav-stage]").forEach(function (b) {
        b.addEventListener("click", function () {
          window.WorkbenchStore.setActiveStage(Number(b.getAttribute("data-studio-nav-stage")));
          renderStudioShell();
        });
      });
    }

    if (tree) {
      if (!st.activeProject) {
        tree.innerHTML = '<div class="muted-text">尚未选择工程项目</div>';
      } else if (st.artifacts.length === 0) {
        tree.innerHTML = '<div class="muted-text">项目 `' + escapeHtml(st.activeProject.project_id) + "` 暂无产物</div>";
      } else {
        tree.innerHTML = st.artifacts.map(function (a) {
          return (
            '<div class="artifact-chip">' +
              "<strong>" + escapeHtml(a.kind) + " · " + escapeHtml(a.artifact_id) + "</strong>" +
              '<span class="muted-text">Stage ' + escapeHtml(a.stage) + "</span>" +
            "</div>"
          );
        }).join("");
      }
    }

    const host = $("studio-stage-host");
    if (host) {
      if (st.activeStage === 0 && window.StudioStage12) {
        window.StudioStage12.renderStage0(host, window.WorkbenchStore);
        const ob = $("studio-btn-open-new-project");
        if (ob) {
          ob.addEventListener("click", function () {
            $("project-modal").classList.remove("hidden");
          });
        }
      } else if (st.activeStage === 1 && window.StudioStage12) {
        window.StudioStage12.renderStage1(host, window.WorkbenchStore);
      } else if (st.activeStage === 2 && window.StudioStage12) {
        window.StudioStage12.renderStage2(host, window.WorkbenchStore);
      } else if (st.activeStage === 3 && window.StudioStage34) {
        window.StudioStage34.renderStage3(host, window.WorkbenchStore);
      } else if (st.activeStage === 4 && window.StudioStage34) {
        window.StudioStage34.renderStage4(host, window.WorkbenchStore);
      }
    }
  }

  function pinCurrentResult(customResult) {
    const res = customResult || state.lastResult;
    if (!res || !window.WorkbenchStore) return;
    const key = (res.module_id || "run") + "::" + (res.preset || "") + "::" + Date.now();
    window.WorkbenchStore.pinRun({
      run_key: key,
      title: (res.title || res.module_id || "运行结果") + " (" + (res.preset || "custom") + ")",
      module_id: res.module_id || "",
      elapsed_s: res.elapsed_s,
      summary_cards: Array.isArray(res.summary_cards) ? res.summary_cards : [],
      result: res
    });
    renderPinnedCompareDock();
    $("run-compare-dock").classList.remove("hidden");
  }

  function renderPinnedCompareDock() {
    if (!window.WorkbenchStore) return;
    const runs = window.WorkbenchStore.getState().pinnedRuns || [];
    const cnt = $("pinned-runs-count");
    if (cnt) cnt.textContent = String(runs.length);
    const body = $("run-compare-body");
    if (!body) return;
    if (runs.length === 0) {
      body.innerHTML = '<div class="empty-state">尚无固定对比的运行结果，可在计算完成后点击“固定对比 (Pin)”加入。</div>';
      return;
    }
    const labelsSet = [];
    runs.forEach(function (r) {
      (r.summary_cards || []).forEach(function (c) {
        if (c && c.label && labelsSet.indexOf(c.label) === -1) labelsSet.push(c.label);
      });
    });
    let html = '<div class="table-scroll"><table class="data-table"><thead><tr><th>指标</th>';
    runs.forEach(function (r, idx) {
      html += "<th>" + escapeHtml(r.title) + ' <button type="button" class="btn btn-ghost btn-sm btn-unpin-run" data-run-key="' + escapeHtml(r.run_key) + '">×</button></th>';
    });
    html += "</tr></thead><tbody>";
    labelsSet.forEach(function (lbl) {
      html += "<tr><td><strong>" + escapeHtml(lbl) + "</strong></td>";
      runs.forEach(function (r) {
        const hit = (r.summary_cards || []).find(function (c) { return c.label === lbl; });
        html += "<td>" + (hit ? (formatCell(hit.value) + (hit.unit ? (" " + escapeHtml(hit.unit)) : "")) : "—") + "</td>";
      });
      html += "</tr>";
    });
    html += "<tr><td><strong>运行耗时</strong></td>";
    runs.forEach(function (r) {
      html += "<td>" + formatNumber(r.elapsed_s, 2) + " s</td>";
    });
    html += "</tr></tbody></table></div>";
    body.innerHTML = html;

    body.querySelectorAll(".btn-unpin-run").forEach(function (btn) {
      btn.addEventListener("click", function () {
        window.WorkbenchStore.unpinRun(btn.getAttribute("data-run-key"));
        renderPinnedCompareDock();
      });
    });
  }

  async function refreshJobBadgeAndDrawer() {
    if (!window.WorkbenchApi) return;
    const jobs = await window.WorkbenchApi.refreshJobsList();
    const activeCnt = jobs.filter(function (j) {
      return j.status === "queued" || j.status === "running";
    }).length;
    const badge = $("job-queue-badge");
    if (badge) badge.textContent = String(activeCnt);

    const listEl = $("job-drawer-list");
    if (!listEl) return;
    if (jobs.length === 0) {
      listEl.innerHTML = '<div class="empty-state">暂无后台任务记录</div>';
      return;
    }
    listEl.innerHTML = jobs.slice(0, 20).map(function (j) {
      const p = j.progress || {};
      const pct = Number.isFinite(Number(p.pct)) ? Number(p.pct) : (j.status === "succeeded" ? 100 : 0);
      const canCancel = j.status === "queued" || j.status === "running";
      return (
        '<div class="job-drawer-card">' +
          '<div class="job-drawer-head">' +
            "<strong>" + escapeHtml(j.module_id) + "</strong>" +
            '<span class="badge ' + (j.status === "succeeded" ? "badge-ok" : (j.status === "failed" ? "badge-phase3" : "badge-neutral")) + '">' + escapeHtml(j.status) + "</span>" +
          "</div>" +
          '<div class="muted-text">ID: ' + escapeHtml((j.job_id || "").slice(0, 8)) + " · 耗时: " + formatNumber(j.elapsed_s, 2) + "s</div>" +
          '<div class="progress-bar-track" style="margin-top:6px;"><div class="progress-bar-fill" style="width:' + pct + '%"></div></div>' +
          (j.error ? '<div class="field-error-note">' + escapeHtml(j.error) + "</div>" : "") +
          '<div class="job-drawer-actions">' +
            (canCancel ? '<button type="button" class="btn btn-danger-soft btn-sm btn-drawer-cancel" data-job-id="' + escapeHtml(j.job_id) + '">取消作业</button>' : "") +
            (j.status === "succeeded" && j.result ? '<button type="button" class="btn btn-secondary btn-sm btn-drawer-load" data-job-id="' + escapeHtml(j.job_id) + '">加载/对比结果</button>' : "") +
          "</div>" +
        "</div>"
      );
    }).join("");

    listEl.querySelectorAll(".btn-drawer-cancel").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        try {
          await window.WorkbenchApi.cancelJob(btn.getAttribute("data-job-id"));
          refreshJobBadgeAndDrawer();
        } catch (err) {
          showGlobalError("取消失败", err.message);
        }
      });
    });
    listEl.querySelectorAll(".btn-drawer-load").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const jid = btn.getAttribute("data-job-id");
        const found = jobs.find(function (x) { return x.job_id === jid; });
        if (found && found.result) {
          switchTab("workbench");
          switchWbMode("presets");
          renderModuleResult(found.result);
          pinCurrentResult(found.result);
        }
      });
    });
  }

  async function loadProjectsSoft() {
    if (!window.WorkbenchStore) return;
    try {
      const resp = await fetch("/api/projects");
      if (!resp.ok) return;
      const data = await resp.json();
      if (data && data.ok && Array.isArray(data.projects)) {
        window.WorkbenchStore.setProjects(data.projects);
        const sel = $("active-project-select");
        if (sel) {
          const curVal = sel.value;
          sel.innerHTML = '<option value="">-- 仅浏览 / 预设模式 --</option>' +
            data.projects.map(function (p) {
              return '<option value="' + escapeHtml(p.project_id) + '">' + escapeHtml(p.name || p.project_id) + "</option>";
            }).join("");
          if (curVal) sel.value = curVal;
        }
      }
    } catch (e) {
      // Projects routes load in Phase B; soft-fail safely during Phase A
    }
  }

  /* ==================== Event Wiring & Initialization ==================== */
  function bindEvents() {
    $("btn-dismiss-error").addEventListener("click", hideGlobalError);

    document.querySelectorAll(".nav-tab").forEach(function (btn) {
      btn.addEventListener("click", function () {
        switchTab(btn.getAttribute("data-tab"));
      });
    });

    document.querySelectorAll("[data-jump-tab]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        switchTab(btn.getAttribute("data-jump-tab"));
      });
    });

    $("badge-integrity").addEventListener("click", openIntegrityModal);
    $("btn-close-integrity").addEventListener("click", function () {
      $("integrity-modal").classList.add("hidden");
    });
    $("integrity-modal").addEventListener("click", function (ev) {
      if (ev.target === $("integrity-modal")) $("integrity-modal").classList.add("hidden");
    });

    $("btn-reload-guide").addEventListener("click", loadGuide);

    $("reports-phase-filter").addEventListener("change", renderReportsGrid);

    document.querySelectorAll(".subtab").forEach(function (btn) {
      btn.addEventListener("click", function () {
        switchReportSubtab(btn.getAttribute("data-subtab"));
      });
    });

    $("btn-toggle-raw-metrics").addEventListener("click", function () {
      $("report-metrics-raw").classList.toggle("hidden");
    });

    $("csv-file-select").addEventListener("change", function () {
      if (state.currentReport) {
        loadReportCsv(state.currentReport.id, $("csv-file-select").value);
      }
    });

    $("csv-search-input").addEventListener("input", renderCsvTable);

    $("btn-add-to-compare").addEventListener("click", function () {
      if (!state.currentReport) return;
      const cb = $("compare-check-" + state.currentReport.id);
      if (cb) cb.checked = true;
      switchTab("compare");
    });

    // Lightbox events
    $("btn-close-lightbox").addEventListener("click", function () {
      $("plot-lightbox").classList.add("hidden");
    });
    $("plot-lightbox").addEventListener("click", function (ev) {
      if (ev.target === $("plot-lightbox")) $("plot-lightbox").classList.add("hidden");
    });
    $("btn-lightbox-prev").addEventListener("click", function () {
      if (state.lightboxPlots.length === 0) return;
      state.lightboxIndex = (state.lightboxIndex - 1 + state.lightboxPlots.length) % state.lightboxPlots.length;
      updateLightboxView();
    });
    $("btn-lightbox-next").addEventListener("click", function () {
      if (state.lightboxPlots.length === 0) return;
      state.lightboxIndex = (state.lightboxIndex + 1) % state.lightboxPlots.length;
      updateLightboxView();
    });

    // Compare events
    $("btn-compare-select-all").addEventListener("click", function () {
      document.querySelectorAll(".compare-checkbox").forEach(function (cb) { cb.checked = true; });
    });
    $("btn-compare-clear").addEventListener("click", function () {
      document.querySelectorAll(".compare-checkbox").forEach(function (cb) { cb.checked = false; });
    });
    $("btn-run-compare").addEventListener("click", runCompare);
    $("compare-metric-select").addEventListener("change", renderCompareChart);

    // Workbench events
    $("param-preset").addEventListener("change", function () {
      applyPresetDefaults($("param-preset").value);
    });
    $("btn-reset-preset-defaults").addEventListener("click", function () {
      applyPresetDefaults($("param-preset").value);
    });
    $("workbench-form").addEventListener("submit", function (ev) {
      ev.preventDefault();
      runModuleSync();
    });
    $("btn-run-async").addEventListener("click", runModuleAsync);
    if ($("btn-cancel-active-job")) {
      $("btn-cancel-active-job").addEventListener("click", async function () {
        if (!state.activeJobId || !window.WorkbenchApi) return;
        try {
          await window.WorkbenchApi.cancelJob(state.activeJobId);
          refreshJobBadgeAndDrawer();
        } catch (err) {
          showGlobalError("取消任务失败", err.message);
        }
      });
    }

    if ($("btn-mode-presets")) {
      $("btn-mode-presets").addEventListener("click", function () { switchWbMode("presets"); });
    }
    if ($("btn-mode-studio")) {
      $("btn-mode-studio").addEventListener("click", function () { switchWbMode("studio"); });
    }
    if ($("btn-pin-current-run")) {
      $("btn-pin-current-run").addEventListener("click", function () { pinCurrentResult(); });
    }
    if ($("btn-toggle-compare-dock")) {
      $("btn-toggle-compare-dock").addEventListener("click", function () {
        $("run-compare-dock").classList.toggle("hidden");
        renderPinnedCompareDock();
      });
    }
    if ($("btn-close-compare-dock")) {
      $("btn-close-compare-dock").addEventListener("click", function () {
        $("run-compare-dock").classList.add("hidden");
      });
    }
    if ($("btn-toggle-job-drawer")) {
      $("btn-toggle-job-drawer").addEventListener("click", function () {
        $("job-drawer").classList.toggle("hidden");
        refreshJobBadgeAndDrawer();
      });
    }
    if ($("btn-close-job-drawer")) {
      $("btn-close-job-drawer").addEventListener("click", function () {
        $("job-drawer").classList.add("hidden");
      });
    }
    if ($("btn-refresh-jobs-drawer")) {
      $("btn-refresh-jobs-drawer").addEventListener("click", refreshJobBadgeAndDrawer);
    }
    if ($("btn-new-project-modal")) {
      $("btn-new-project-modal").addEventListener("click", function () {
        $("project-modal").classList.remove("hidden");
      });
    }
    if ($("btn-close-project-modal")) {
      $("btn-close-project-modal").addEventListener("click", function () {
        $("project-modal").classList.add("hidden");
      });
    }
    if ($("btn-cancel-project-modal")) {
      $("btn-cancel-project-modal").addEventListener("click", function () {
        $("project-modal").classList.add("hidden");
      });
    }
    if ($("project-create-form")) {
      $("project-create-form").addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const errBox = $("project-modal-error");
        errBox.classList.add("hidden");
        const name = $("studio-new-project-name").value.trim();
        const tpl = $("studio-new-project-template").value;
        try {
          const data = await apiFetch("/api/projects", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: name, template: tpl })
          });
          $("project-modal").classList.add("hidden");
          await loadProjectsSoft();
          if (data.project && window.WorkbenchStore) {
            window.WorkbenchStore.setActiveProject(data.project);
            window.WorkbenchStore.setArtifacts(data.artifacts || []);
            const sel = $("active-project-select");
            if (sel) sel.value = data.project.project_id;
            switchTab("workbench");
            switchWbMode("studio");
          }
        } catch (err) {
          errBox.textContent = err.message;
          errBox.classList.remove("hidden");
        }
      });
    }
    if ($("active-project-select")) {
      $("active-project-select").addEventListener("change", async function () {
        const pid = $("active-project-select").value;
        if (!pid) {
          if (window.WorkbenchStore) {
            window.WorkbenchStore.setActiveProject(null);
            window.WorkbenchStore.setArtifacts([]);
          }
          renderStudioShell();
          return;
        }
        try {
          const data = await apiFetch("/api/projects/" + encodeURIComponent(pid) + "/artifacts");
          const proj = (window.WorkbenchStore.getState().projects || []).find(function (p) { return p.project_id === pid; }) || { project_id: pid, name: pid };
          window.WorkbenchStore.setActiveProject(proj);
          window.WorkbenchStore.setArtifacts(data.artifacts || []);
          switchTab("workbench");
          switchWbMode("studio");
        } catch (err) {
          showGlobalError("加载项目失败", err.message);
        }
      });
    }

    window.addEventListener("resize", function () {
      redrawActiveCharts();
    });
  }

  function init() {
    window.__pymrstStudioRefresh = renderStudioShell;
    window.__pymrstLoadProjects = loadProjectsSoft;
    window.__pymrstPinResult = pinCurrentResult;
    if (window.WorkbenchStore) {
      window.WorkbenchStore.subscribe("artifacts", function () {
        if (window.WorkbenchStore.getState().wbMode === "studio") {
          renderStudioShell();
        }
      });
    }
    bindEvents();
    loadHealth();
    loadGuide();
    loadReports();
    loadModules();
    loadProjectsSoft();
    refreshJobBadgeAndDrawer();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
