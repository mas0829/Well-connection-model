(function (global) {
  "use strict";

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

  function esc(v) {
    if (v === null || v === undefined) return "";
    return String(v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmt(val, digits) {
    if (val === null || val === undefined || val === "") return "—";
    const n = Number(val);
    if (!Number.isFinite(n)) return String(val);
    if (typeof digits === "number") return n.toFixed(digits);
    if (Math.abs(n) >= 10000) return n.toLocaleString("en-US", { maximumFractionDigits: 2 });
    if (Number.isInteger(n)) return String(n);
    if (Math.abs(n) < 0.001 && n !== 0) return n.toExponential(2);
    return Number(n.toFixed(4)).toString();
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename || "export.dat";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () {
      URL.revokeObjectURL(url);
    }, 500);
  }

  function exportCanvasPng(canvas, filename) {
    if (!canvas || typeof canvas.toDataURL !== "function") return;
    const off = document.createElement("canvas");
    off.width = canvas.width;
    off.height = canvas.height;
    const octx = off.getContext("2d");
    octx.fillStyle = "#ffffff";
    octx.fillRect(0, 0, off.width, off.height);
    octx.drawImage(canvas, 0, 0);
    if (typeof off.toBlob === "function") {
      off.toBlob(function (blob) {
        if (blob) triggerDownload(blob, filename || "chart.png");
      }, "image/png");
    } else {
      const a = document.createElement("a");
      a.href = off.toDataURL("image/png");
      a.download = filename || "chart.png";
      a.click();
    }
  }

  function exportSvgPng(svgEl, filename) {
    if (!svgEl) return;
    const xml = new XMLSerializer().serializeToString(svgEl);
    const svgBlob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(svgBlob);
    const img = new Image();
    img.onload = function () {
      const box = svgEl.viewBox && svgEl.viewBox.baseVal ? svgEl.viewBox.baseVal : { width: 800, height: 420 };
      const c = document.createElement("canvas");
      c.width = (box.width || 800) * 2;
      c.height = (box.height || 420) * 2;
      const ctx = c.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, c.width, c.height);
      ctx.drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      if (typeof c.toBlob === "function") {
        c.toBlob(function (b) {
          if (b) triggerDownload(b, filename || "topology.png");
        }, "image/png");
      }
    };
    img.src = url;
  }

  function exportTableCsv(columns, rows, filename) {
    const cols = Array.isArray(columns) ? columns : [];
    const rws = Array.isArray(rows) ? rows : [];
    function csvCell(v) {
      if (v === null || v === undefined) return "";
      const s = String(v);
      if (s.indexOf(",") >= 0 || s.indexOf('"') >= 0 || s.indexOf("\n") >= 0) {
        return '"' + s.replace(/"/g, '""') + '"';
      }
      return s;
    }
    const lines = [cols.map(csvCell).join(",")];
    rws.forEach(function (row) {
      if (Array.isArray(row)) {
        lines.push(row.map(csvCell).join(","));
      } else if (row && typeof row === "object") {
        lines.push(cols.map(function (c) { return csvCell(row[c]); }).join(","));
      }
    });
    const bom = "\uFEFF";
    const blob = new Blob([bom + lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
    triggerDownload(blob, filename || "table.csv");
  }

  function prepCanvas(canvas) {
    const parent = canvas.parentElement;
    const width = Math.max(320, (parent ? parent.clientWidth : 640));
    const height = Math.max(220, (parent ? parent.clientHeight : 320));
    const dpr = global.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, width: width, height: height };
  }

  function drawFanLineChart(canvas, spec, tooltipEl) {
    if (!canvas || !spec) return;
    const geom = prepCanvas(canvas);
    const ctx = geom.ctx;
    const W = geom.width;
    const H = geom.height;
    ctx.clearRect(0, 0, W, H);

    const x = Array.isArray(spec.x) ? spec.x.map(Number) : [];
    const p10 = Array.isArray(spec.p10) ? spec.p10.map(Number) : [];
    const p50 = Array.isArray(spec.p50) ? spec.p50.map(Number) : [];
    const p90 = Array.isArray(spec.p90) ? spec.p90.map(Number) : [];
    const extraTraces = Array.isArray(spec.traces) ? spec.traces : [];
    const obs = Array.isArray(spec.obs) ? spec.obs : [];
    const thres = spec.threshold !== undefined && spec.threshold !== null ? Number(spec.threshold) : null;

    const allY = [];
    p10.forEach(function (v) { if (Number.isFinite(v)) allY.push(v); });
    p50.forEach(function (v) { if (Number.isFinite(v)) allY.push(v); });
    p90.forEach(function (v) { if (Number.isFinite(v)) allY.push(v); });
    extraTraces.forEach(function (t) {
      (t.y || []).forEach(function (v) {
        const n = Number(v);
        if (Number.isFinite(n)) allY.push(n);
      });
    });
    obs.forEach(function (v) {
      const n = Number(v);
      if (Number.isFinite(n)) allY.push(n);
    });
    if (Number.isFinite(thres)) allY.push(thres);

    if (x.length === 0 || allY.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px sans-serif";
      ctx.fillText("暂无分位数轨迹数据", 24, 38);
      return;
    }

    const xMin = Math.min.apply(null, x);
    const xMax = Math.max.apply(null, x) > Math.min.apply(null, x) ? Math.max.apply(null, x) : xMin + 1;
    let yMin = Math.min.apply(null, allY);
    let yMax = Math.max.apply(null, allY);
    if (yMax <= yMin) {
      yMax = yMin + 1;
      yMin = yMin - 1;
    }
    const pad = (yMax - yMin) * 0.08;
    yMin -= pad;
    yMax += pad;

    const ml = 62, mr = 20, mt = 32, mb = 44;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    function sx(xv) { return ml + ((xv - xMin) / (xMax - xMin)) * pw; }
    function sy(yv) { return mt + (1 - (yv - yMin) / (yMax - yMin)) * ph; }

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#64748b";
    for (let i = 0; i <= 5; i += 1) {
      const f = i / 5;
      const yv = yMin + (1 - f) * (yMax - yMin);
      const py = mt + f * ph;
      ctx.beginPath();
      ctx.moveTo(ml, py);
      ctx.lineTo(ml + pw, py);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(fmt(yv), ml - 8, py + 4);
    }

    for (let j = 0; j <= 5; j += 1) {
      const fx = j / 5;
      const xv = xMin + fx * (xMax - xMin);
      const px = ml + fx * pw;
      ctx.textAlign = "center";
      ctx.fillText(fmt(xv, 0), px, mt + ph + 18);
    }

    ctx.textAlign = "center";
    ctx.fillStyle = "#475569";
    ctx.fillText(spec.x_label || "Time [d]", ml + pw / 2, H - 8);

    // P10-P90 Shaded Uncertainty Band
    if (p10.length === x.length && p90.length === x.length) {
      ctx.save();
      ctx.fillStyle = spec.band_color || "rgba(2, 132, 199, 0.16)";
      ctx.beginPath();
      for (let i = 0; i < x.length; i += 1) {
        const px = sx(x[i]);
        const py = sy(p90[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let i = x.length - 1; i >= 0; i -= 1) {
        ctx.lineTo(sx(x[i]), sy(p10[i]));
      }
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // Individual member / policy traces
    extraTraces.forEach(function (tr, idx) {
      const ty = Array.isArray(tr.y) ? tr.y : [];
      ctx.save();
      ctx.strokeStyle = tr.color || PALETTE[(idx + 1) % PALETTE.length];
      ctx.lineWidth = tr.width || 1.6;
      if (tr.dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < Math.min(x.length, ty.length); i += 1) {
        const v = Number(ty[i]);
        if (!Number.isFinite(v)) continue;
        if (!started) {
          ctx.moveTo(sx(x[i]), sy(v));
          started = true;
        } else {
          ctx.lineTo(sx(x[i]), sy(v));
        }
      }
      ctx.stroke();
      ctx.restore();
    });

    // P50 median line
    if (p50.length === x.length) {
      ctx.save();
      ctx.strokeStyle = spec.median_color || "#0284c7";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < x.length; i += 1) {
        if (!Number.isFinite(p50[i])) continue;
        if (!started) {
          ctx.moveTo(sx(x[i]), sy(p50[i]));
          started = true;
        } else {
          ctx.lineTo(sx(x[i]), sy(p50[i]));
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    // Threshold redline
    if (Number.isFinite(thres)) {
      const py = sy(thres);
      ctx.save();
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(ml, py);
      ctx.lineTo(ml + pw, py);
      ctx.stroke();
      ctx.fillStyle = "#dc2626";
      ctx.textAlign = "left";
      ctx.fillText("Redline " + fmt(thres), ml + 6, Math.max(mt + 12, py - 5));
      ctx.restore();
    }

    // Observed scatter markers
    if (obs.length > 0) {
      ctx.save();
      ctx.fillStyle = "#0f172a";
      for (let i = 0; i < Math.min(x.length, obs.length); i += 1) {
        const v = Number(obs[i]);
        if (!Number.isFinite(v)) continue;
        ctx.beginPath();
        ctx.arc(sx(x[i]), sy(v), 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Legend row
    ctx.textAlign = "left";
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#0284c7";
    ctx.fillText("P50 / P10-P90", ml, 18);
    let lx = ml + 100;
    extraTraces.slice(0, 4).forEach(function (tr, idx) {
      ctx.fillStyle = tr.color || PALETTE[(idx + 1) % PALETTE.length];
      ctx.fillText("— " + (tr.name || ("Series " + (idx + 1))), lx, 18);
      lx += 110;
    });

    if (tooltipEl) {
      canvas.onmousemove = function (ev) {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        if (mx < ml || mx > ml + pw) {
          tooltipEl.classList.add("hidden");
          return;
        }
        const frac = (mx - ml) / pw;
        const idx = Math.max(0, Math.min(x.length - 1, Math.round(frac * (x.length - 1))));
        const lines = ["<strong>t = " + fmt(x[idx], 1) + "</strong>"];
        if (Number.isFinite(p50[idx])) lines.push("P50: " + fmt(p50[idx]));
        if (Number.isFinite(p10[idx]) && Number.isFinite(p90[idx])) {
          lines.push("P10..P90: " + fmt(p10[idx]) + " .. " + fmt(p90[idx]));
        }
        extraTraces.slice(0, 4).forEach(function (tr) {
          if (tr.y && Number.isFinite(Number(tr.y[idx]))) {
            lines.push(esc(tr.name || "Trace") + ": " + fmt(tr.y[idx]));
          }
        });
        tooltipEl.innerHTML = lines.join("<br/>");
        tooltipEl.classList.remove("hidden");
        tooltipEl.style.left = Math.min(W - 190, Math.max(8, mx + 12)) + "px";
        tooltipEl.style.top = "12px";
      };
      canvas.onmouseleave = function () {
        tooltipEl.classList.add("hidden");
      };
    }
  }

  function drawRelPermChart(canvas, spec, tooltipEl) {
    if (!canvas || !spec) return;
    const sw = Array.isArray(spec.sw) ? spec.sw.map(Number) : [];
    const traces = [];
    if (Array.isArray(spec.krw_base)) {
      traces.push({ name: "krW (Base)", y: spec.krw_base, color: "#94a3b8", dashed: true, width: 1.8 });
    }
    if (Array.isArray(spec.kro_base)) {
      traces.push({ name: "krO (Base)", y: spec.kro_base, color: "#64748b", dashed: true, width: 1.8 });
    }
    if (Array.isArray(spec.krw_cal)) {
      traces.push({ name: "krW (Calibrated)", y: spec.krw_cal, color: "#0284c7", width: 2.6 });
    }
    if (Array.isArray(spec.kro_cal)) {
      traces.push({ name: "krO (Calibrated)", y: spec.kro_cal, color: "#059669", width: 2.6 });
    }
    drawFanLineChart(
      canvas,
      {
        x: sw,
        traces: traces,
        x_label: "Water Saturation Sw [-]",
        p10: [],
        p50: [],
        p90: []
      },
      tooltipEl
    );
  }

  function drawParityScatterChart(canvas, spec, tooltipEl) {
    if (!canvas || !spec) return;
    const geom = prepCanvas(canvas);
    const ctx = geom.ctx;
    const W = geom.width;
    const H = geom.height;
    ctx.clearRect(0, 0, W, H);

    const pts = Array.isArray(spec.points) ? spec.points : [];
    const obsArr = Array.isArray(spec.observed) ? spec.observed : pts.map(function (p) { return p.obs; });
    const predArr = Array.isArray(spec.predicted) ? spec.predicted : pts.map(function (p) { return p.pred; });
    const pairs = [];
    for (let i = 0; i < Math.min(obsArr.length, predArr.length); i += 1) {
      const xo = Number(obsArr[i]);
      const yp = Number(predArr[i]);
      if (Number.isFinite(xo) && Number.isFinite(yp)) {
        pairs.push({ obs: xo, pred: yp, label: pts[i] && pts[i].label ? pts[i].label : ("#" + (i + 1)) });
      }
    }
    if (pairs.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px sans-serif";
      ctx.fillText("暂无散点对拍数据", 24, 38);
      return;
    }

    const vals = [];
    pairs.forEach(function (p) { vals.push(p.obs, p.pred); });
    let vMin = Math.min.apply(null, vals);
    let vMax = Math.max.apply(null, vals);
    if (vMax <= vMin) { vMax = vMin + 1; }
    const pad = (vMax - vMin) * 0.08;
    vMin -= pad;
    vMax += pad;

    const ml = 58, mr = 20, mt = 28, mb = 44;
    const size = Math.min(W - ml - mr, H - mt - mb);
    const ox = ml + (W - ml - mr - size) / 2;
    const oy = mt;
    function sx(v) { return ox + ((v - vMin) / (vMax - vMin)) * size; }
    function sy(v) { return oy + (1 - (v - vMin) / (vMax - vMin)) * size; }

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox, oy, size, size);

    // 45-degree parity line
    ctx.save();
    ctx.strokeStyle = "#dc2626";
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(ox, oy + size);
    ctx.lineTo(ox + size, oy);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "rgba(2, 132, 199, 0.72)";
    pairs.forEach(function (p) {
      ctx.beginPath();
      ctx.arc(sx(p.obs), sy(p.pred), 3.6, 0, Math.PI * 2);
      ctx.fill();
    });

    ctx.fillStyle = "#475569";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(spec.x_label || "Observed", ox + size / 2, oy + size + 24);
    ctx.textAlign = "right";
    ctx.fillText(fmt(vMax), ox - 6, oy + 10);
    ctx.fillText(fmt(vMin), ox - 6, oy + size);

    if (tooltipEl) {
      canvas.onmousemove = function (ev) {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        let best = null;
        let bestD = 18;
        pairs.forEach(function (p) {
          const d = Math.hypot(sx(p.obs) - mx, sy(p.pred) - my);
          if (d < bestD) { bestD = d; best = p; }
        });
        if (!best) {
          tooltipEl.classList.add("hidden");
          return;
        }
        tooltipEl.innerHTML =
          "<strong>" + esc(best.label) + "</strong><br/>Obs: " + fmt(best.obs) + "<br/>Pred: " + fmt(best.pred);
        tooltipEl.classList.remove("hidden");
        tooltipEl.style.left = Math.min(W - 180, Math.max(8, mx + 12)) + "px";
        tooltipEl.style.top = Math.max(8, my - 24) + "px";
      };
      canvas.onmouseleave = function () { tooltipEl.classList.add("hidden"); };
    }
  }

  function drawMultiWellGridChart(container, spec) {
    if (!container || !spec) return;
    const wells = Array.isArray(spec.wells) ? spec.wells : [];
    container.innerHTML = "";
    if (wells.length === 0) {
      container.innerHTML = '<div class="empty-state">暂无分井明细曲线</div>';
      return;
    }

    const toolbar = document.createElement("div");
    toolbar.className = "multiwell-toolbar";
    const filterInput = document.createElement("input");
    filterInput.type = "search";
    filterInput.className = "form-control form-control-sm";
    filterInput.placeholder = "筛选井名 (如 PROD1, INJECT)...";
    toolbar.appendChild(filterInput);

    const grid = document.createElement("div");
    grid.className = "multiwell-grid";
    container.appendChild(toolbar);
    container.appendChild(grid);

    function renderFiltered(q) {
      const term = (q || "").trim().toLowerCase();
      grid.innerHTML = "";
      const list = wells.filter(function (w) {
        return !term || String(w.name || "").toLowerCase().indexOf(term) >= 0;
      });
      list.slice(0, 12).forEach(function (w) {
        const card = document.createElement("div");
        card.className = "multiwell-cell";
        const head = document.createElement("div");
        head.className = "multiwell-cell-head";
        head.innerHTML =
          "<strong>" + esc(w.name) + "</strong>" +
          '<span class="muted-text">' + esc(w.metric || spec.metric || "") + "</span>";
        const cWrap = document.createElement("div");
        cWrap.className = "multiwell-canvas-wrap";
        const cvs = document.createElement("canvas");
        cWrap.appendChild(cvs);
        card.appendChild(head);
        card.appendChild(cWrap);
        grid.appendChild(card);

        drawFanLineChart(cvs, {
          x: spec.t_days || w.t_days || [],
          p10: w.p10 || [],
          p50: w.cal || w.pred || [],
          p90: w.p90 || [],
          traces: w.init ? [{ name: "Initial", y: w.init, color: "#94a3b8", dashed: true, width: 1.5 }] : [],
          obs: w.obs || [],
          x_label: "Day"
        });
      });
    }

    filterInput.addEventListener("input", function () {
      renderFiltered(filterInput.value);
    });
    renderFiltered("");
  }

  function renderInteractiveNetworkEditor(container, spec, callbacks) {
    if (!container || !spec) return;
    callbacks = callbacks || {};
    const nodes = Array.isArray(spec.nodes) ? spec.nodes : [];
    const edges = Array.isArray(spec.edges) ? spec.edges : [];
    const layoutMode = spec.layout === "spatial_xy" ? "spatial_xy" : "bipartite";
    const zoom = Number(spec.zoom) || 1.0;

    const W = 820;
    const H = 430;
    const pos = {};
    const injs = nodes.filter(function (n) { return n.role === "injector"; });
    const prods = nodes.filter(function (n) { return n.role === "producer"; });
    const aqs = nodes.filter(function (n) { return n.role === "aquifer"; });

    let hasXY = false;
    if (layoutMode === "spatial_xy") {
      const xyNodes = nodes.filter(function (n) {
        return Number.isFinite(Number(n.x)) && Number.isFinite(Number(n.y));
      });
      if (xyNodes.length >= 2) {
        hasXY = true;
        const xs = xyNodes.map(function (n) { return Number(n.x); });
        const ys = xyNodes.map(function (n) { return Number(n.y); });
        const minX = Math.min.apply(null, xs);
        const maxX = Math.max.apply(null, xs) > minX ? Math.max.apply(null, xs) : minX + 1;
        const minY = Math.min.apply(null, ys);
        const maxY = Math.max.apply(null, ys) > minY ? Math.max.apply(null, ys) : minY + 1;
        xyNodes.forEach(function (n) {
          pos[n.id] = {
            x: 110 + ((Number(n.x) - minX) / (maxX - minX)) * (W - 220),
            y: 60 + (1 - (Number(n.y) - minY) / (maxY - minY)) * (H - 120)
          };
        });
        aqs.forEach(function (n, i) {
          if (!pos[n.id]) pos[n.id] = { x: W * 0.5, y: H - 36 - i * 32 };
        });
      }
    }
    if (!hasXY) {
      injs.forEach(function (n, i) {
        pos[n.id] = { x: 140, y: ((i + 1) / (injs.length + 1)) * (H - 50) + 25 };
      });
      prods.forEach(function (n, i) {
        pos[n.id] = { x: W - 140, y: ((i + 1) / (prods.length + 1)) * (H - 50) + 25 };
      });
      aqs.forEach(function (n, i) {
        pos[n.id] = { x: W * 0.5, y: H - 38 - i * 36 };
      });
    }

    const pairBuckets = {};
    edges.forEach(function (e, idx) {
      const k = e.source < e.target ? (e.source + "__" + e.target) : (e.target + "__" + e.source);
      if (!pairBuckets[k]) pairBuckets[k] = [];
      pairBuckets[k].push(idx);
    });

    const vw = W / zoom;
    const vh = H / zoom;
    const vx = (W - vw) / 2;
    const vy = (H - vh) / 2;

    const svgParts = [
      '<svg class="topology-svg" viewBox="' + vx.toFixed(1) + " " + vy.toFixed(1) + " " + vw.toFixed(1) + " " + vh.toFixed(1) + '" xmlns="http://www.w3.org/2000/svg">'
    ];
    svgParts.push(
      '<defs><marker id="eng-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3.5" orient="auto">' +
      '<polygon points="0 0, 8 3.5, 0 7" fill="#64748b" /></marker></defs>'
    );

    edges.forEach(function (e, idx) {
      const p1 = pos[e.source];
      const p2 = pos[e.target];
      if (!p1 || !p2) return;
      const key = e.source < e.target ? (e.source + "__" + e.target) : (e.target + "__" + e.source);
      const bucket = pairBuckets[key] || [idx];
      const posInBucket = bucket.indexOf(idx);
      const curveOffset = (posInBucket - (bucket.length - 1) / 2) * 32;

      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.max(1, Math.hypot(dx, dy));
      const mx = (p1.x + p2.x) / 2 - (dy / dist) * curveOffset;
      const my = (p1.y + p2.y) / 2 + (dx / dist) * curveOffset;

      let stroke = "#0284c7";
      let dash = "";
      let sw = 2.4;
      if (e.status === "pruned") {
        stroke = "#94a3b8";
        dash = ' stroke-dasharray="5,5"';
        sw = 1.6;
      } else if (e.status === "thief" || e.channel === "fast") {
        stroke = "#dc2626";
        sw = 3.2;
      } else if (e.channel === "slow") {
        stroke = "#d97706";
        sw = 2.6;
      } else if (e.channel === "aquifer") {
        stroke = "#0d9488";
        sw = 2.8;
      }
      if (spec.selectedEdgeIdx === idx) {
        sw += 2.0;
      }

      svgParts.push(
        '<path class="topo-edge" data-edge-idx="' + idx + '" d="M ' + p1.x.toFixed(1) + " " + p1.y.toFixed(1) +
        " Q " + mx.toFixed(1) + " " + my.toFixed(1) + " " + p2.x.toFixed(1) + " " + p2.y.toFixed(1) +
        '" fill="none" stroke="' + stroke + '" stroke-width="' + sw + '"' + dash +
        ' marker-end="url(#eng-arrow)" style="cursor:pointer" />'
      );
      if (e.label) {
        svgParts.push(
          '<text x="' + mx.toFixed(1) + '" y="' + (my - 5).toFixed(1) +
          '" text-anchor="middle" font-size="10" fill="#334155">' + esc(e.label) + "</text>"
        );
      }
    });

    nodes.forEach(function (n, idx) {
      const p = pos[n.id];
      if (!p) return;
      let fill = "#0284c7";
      let r = 14;
      if (n.role === "producer") fill = "#059669";
      if (n.role === "aquifer") { fill = "#0d9488"; r = 17; }
      const ring = spec.selectedNodeId === n.id ? ' stroke="#f59e0b" stroke-width="4"' : ' stroke="#ffffff" stroke-width="2.5"';
      svgParts.push(
        '<g class="topo-node" data-node-id="' + esc(n.id) + '" data-node-idx="' + idx + '" style="cursor:pointer">' +
          '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="' + r + '" fill="' + fill + '"' + ring + " />" +
          '<text x="' + p.x.toFixed(1) + '" y="' + (p.y + r + 14).toFixed(1) + '" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">' +
            esc(n.label || n.id) +
          "</text>" +
        "</g>"
      );
    });
    svgParts.push("</svg>");
    container.innerHTML = svgParts.join("");

    container.querySelectorAll(".topo-edge").forEach(function (el) {
      el.addEventListener("click", function () {
        const idx = Number(el.getAttribute("data-edge-idx"));
        if (typeof callbacks.onSelectEdge === "function") {
          callbacks.onSelectEdge(idx, edges[idx]);
        }
      });
    });
    container.querySelectorAll(".topo-node").forEach(function (el) {
      el.addEventListener("click", function () {
        const nid = el.getAttribute("data-node-id");
        if (typeof callbacks.onSelectNode === "function") {
          callbacks.onSelectNode(nid);
        }
      });
    });
  }

  global.EngineeringCharts = {
    exportCanvasPng: exportCanvasPng,
    exportSvgPng: exportSvgPng,
    exportTableCsv: exportTableCsv,
    drawFanLineChart: drawFanLineChart,
    drawRelPermChart: drawRelPermChart,
    drawParityScatterChart: drawParityScatterChart,
    drawMultiWellGridChart: drawMultiWellGridChart,
    renderInteractiveNetworkEditor: renderInteractiveNetworkEditor
  };
})(window);
