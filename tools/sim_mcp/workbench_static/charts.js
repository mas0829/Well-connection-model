/* Real-Data Petrel RE 2D Tri-Axis + 3D Interactive Chair-Cut Viewer & Industry-Color Dual-Axis SVG Charts */
/* Zero external CDN, strictly zero-balanced warm-amber/steel-blue scientific palette */

(function (global) {
  'use strict';

  function rampColor(t) {
    const stops = [
      [0.00, [15,  76, 129]],
      [0.28, [109,158, 199]],
      [0.50, [244,248, 252]],
      [0.76, [223,155,  79]],
      [1.00, [166, 38,  38]],
    ];
    const x = Math.max(0, Math.min(1, t));
    for (let s = 0; s < stops.length - 1; s++) {
      const t0 = stops[s][0], c0 = stops[s][1];
      const t1 = stops[s + 1][0], c1 = stops[s + 1][1];
      if (x <= t1) {
        const f = (x - t0) / (t1 - t0);
        const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
        const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
        const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
        return 'rgb(' + r + ',' + g + ',' + b + ')';
      }
    }
    return 'rgb(166,38,38)';
  }

  function normVal(val, prop, p02, p98) {
    if (val === null || val === undefined || val < 0) return -1;
    if (prop === 'ACTNUM') return val > 0 ? 0.24 : -1;
    if (prop === 'PERMX' || prop === 'PERMY') {
      const lo = Math.log10(Math.max(0.5, p02 || 1));
      const hi = Math.log10(Math.max(10, p98 || 500));
      return (Math.log10(Math.max(0.5, val)) - lo) / Math.max(0.5, hi - lo);
    }
    return (val - p02) / Math.max(0.5, p98 - p02);
  }

  function renderDualAxisChart(opts) {
    const svg = document.getElementById(opts.svgId);
    const leg = document.getElementById(opts.legId);
    const tip = document.getElementById(opts.tipId);
    if (!svg || !leg) return;

    const dates = opts.dates || [];
    const series = opts.series || [];
    const y2Mode = opts.y2Mode || 'wct';
    const useDelta = !!opts.deltaMode;
    const baseOil = opts.baseOil || (series[0] ? series[0].oil : []);
    const y1Label = opts.y1Label || (useDelta ? 'Δ Oil (bopd)' : 'Oil Rate (bopd)');

    leg.innerHTML = series.map(function (s) {
      const sw = s.dashed ? ('border-top:2px dashed ' + s.color) : ('background:' + s.color);
      return '<span class="leg-item"><span class="leg-sw" style="' + sw + '"></span>' + s.label + '</span>';
    }).join('') + (y2Mode !== 'none'
      ? '<span class="leg-item" style="margin-left:auto;color:#196EB2;font-weight:600;">点划线副轴：WCT (%)</span>'
      : '');

    if (!series.length || !dates.length) {
      svg.innerHTML = '<text x="340" y="135" text-anchor="middle" font-size="13" fill="#5A6778">暂无可展示曲线</text>';
      return;
    }

    const W = 680, H = 265, pL = 58, pR = y2Mode === 'none' ? 18 : 52, pT = 22, pB = 26;
    const cw = W - pL - pR, ch = H - pT - pB;

    const y1List = series.map(function (s) {
      const vals = (s.oil || []).map(function (v, idx) {
        const num = Number(v || 0);
        return useDelta ? num - Number(baseOil[idx] || 0) : num;
      });
      return { s: s, vals: vals };
    });

    let min1 = Infinity, max1 = -Infinity;
    y1List.forEach(function (item) {
      item.vals.forEach(function (v) { if (v < min1) min1 = v; if (v > max1) max1 = v; });
    });
    if (!isFinite(min1) || !isFinite(max1)) { min1 = 0; max1 = 100; }
    if (min1 === max1) { min1 -= 10; max1 += 10; }
    const pad1 = (max1 - min1) * 0.14;
    min1 -= pad1; max1 += pad1;

    let min2 = 0, max2 = 30;
    if (y2Mode === 'wct') {
      let mx2 = 15;
      series.forEach(function (s) {
        (s.wct || []).forEach(function (v) { if (Number(v) > mx2) mx2 = Number(v); });
      });
      max2 = Math.min(100, Math.ceil(mx2 / 10) * 10 + 5);
    }

    const nPts = Math.max(2, dates.length);
    const sx = function (i) { return pL + (i / (nPts - 1)) * cw; };
    const sy1 = function (v) { return pT + (1 - (v - min1) / (max1 - min1)) * ch; };
    const sy2 = function (v) { return pT + (1 - (v - min2) / (max2 - min2)) * ch; };

    let out = '<text x="' + (pL + 4) + '" y="14" font-size="11" fill="#5A6778">' + y1Label + '</text>';
    if (y2Mode !== 'none') {
      out += '<text x="' + (W - pR - 4) + '" y="14" text-anchor="end" font-size="11" fill="#196EB2">WCT (%)</text>';
    }

    for (let t = 0; t <= 4; t++) {
      const v1 = min1 + (t / 4) * (max1 - min1);
      const y = sy1(v1);
      out += '<line x1="' + pL + '" y1="' + y.toFixed(1) + '" x2="' + (W - pR) + '" y2="' + y.toFixed(1) + '" stroke="#E7EDF4"/>';
      const lbl1 = Math.abs(v1) >= 10000 ? (v1 / 1000).toFixed(1) + 'k' : v1.toFixed(0);
      out += '<text x="' + (pL - 6) + '" y="' + (y + 3.5).toFixed(1) + '" text-anchor="end" font-size="11" fill="#5A6778">' + lbl1 + '</text>';
      if (y2Mode !== 'none') {
        const v2 = min2 + (t / 4) * (max2 - min2);
        out += '<text x="' + (W - pR + 6) + '" y="' + (y + 3.5).toFixed(1) + '" font-size="11" fill="#196EB2">' + v2.toFixed(1) + '</text>';
      }
    }
    if (useDelta) {
      const y0 = sy1(0);
      if (y0 >= pT && y0 <= H - pB) {
        out += '<line x1="' + pL + '" y1="' + y0.toFixed(1) + '" x2="' + (W - pR) + '" y2="' + y0.toFixed(1) + '" stroke="#9A5516" stroke-dasharray="3,3" stroke-width="1.2"/>';
      }
    }

    const tickCount = Math.min(5, dates.length);
    for (let k = 0; k < tickCount; k++) {
      const idx = Math.round(k * (dates.length - 1) / Math.max(1, tickCount - 1));
      const dLbl = String(dates[idx]).slice(0, 7);
      out += '<text x="' + sx(idx).toFixed(1) + '" y="' + (H - 7) + '" text-anchor="middle" font-size="11" fill="#5A6778">' + dLbl + '</text>';
    }

    y1List.forEach(function (item) {
      const d = item.vals.map(function (v, i) { return (i ? 'L' : 'M') + sx(i).toFixed(1) + ',' + sy1(v).toFixed(1); }).join(' ');
      out += '<path d="' + d + '" fill="none" stroke="' + item.s.color + '" stroke-width="' + (item.s.dashed ? 1.8 : 2.3) + '" ' + (item.s.dashed ? 'stroke-dasharray="5,4"' : '') + '/>';
      if (y2Mode === 'wct' && item.s.wct && item.s.wct.length === dates.length) {
        const d2 = item.s.wct.map(function (v, i) { return (i ? 'L' : 'M') + sx(i).toFixed(1) + ',' + sy2(Number(v || 0)).toFixed(1); }).join(' ');
        out += '<path d="' + d2 + '" fill="none" stroke="#196EB2" stroke-width="1.35" stroke-dasharray="2,3" opacity="0.78"/>';
      }
    });

    out += '<line id="cl_' + opts.svgId + '" x1="0" y1="' + pT + '" x2="0" y2="' + (H - pB) + '" stroke="#0F4C81" stroke-width="1" stroke-dasharray="2,2" visibility="hidden"/>';
    svg.innerHTML = out;

    svg.onmousemove = function (e) {
      const rect = svg.getBoundingClientRect();
      const rx = (e.clientX - rect.left) / rect.width * W;
      const idx = Math.max(0, Math.min(dates.length - 1, Math.round((rx - pL) / cw * (dates.length - 1))));
      const cx = sx(idx);
      const cl = document.getElementById('cl_' + opts.svgId);
      if (cl) { cl.setAttribute('x1', cx); cl.setAttribute('x2', cx); cl.setAttribute('visibility', 'visible'); }
      if (tip) {
        tip.style.display = 'block';
        tip.style.left = Math.min(rect.width - 190, Math.max(8, (cx / W) * rect.width + 12)) + 'px';
        tip.style.top = '10px';
        tip.innerHTML = '<strong>' + dates[idx] + '</strong><br/>' + y1List.map(function (it) {
          const wctStr = (y2Mode === 'wct' && it.s.wct && it.s.wct[idx] !== undefined) ? (' | WCT ' + Number(it.s.wct[idx]).toFixed(1) + '%') : '';
          return '<span style="color:' + it.s.color + '">●</span> ' + it.s.label + ': <strong>' + it.vals[idx].toFixed(1) + '</strong>' + wctStr;
        }).join('<br/>');
      }
    };
    svg.onmouseleave = function () {
      const cl = document.getElementById('cl_' + opts.svgId);
      if (cl) cl.setAttribute('visibility', 'hidden');
      if (tip) tip.style.display = 'none';
    };
  }

  function createResViewer(canvasId, callbacks) {
    const cv = document.getElementById(canvasId);
    const st = {
      mode: '2d',
      axis: 'K',
      prop: 'PERMX',
      dimens: [69, 26, 51],
      sliceK: 18, sliceI: 34, sliceJ: 7,
      sliceData: null,
      volumeData: null,
      wells: [],
      connections: [],
      selWell: null,
      pickedCell: { i: 34, j: 7, k: 18 },
      zoom: 1.0, panX: 0, panY: 0,
      yaw: -0.62, pitch: 0.48, zScale: 4.0,
      cutI: 54, cutJ: 18, cutK: 12, cutoff: 0,
      layers: { conn: true, labels: true, grid: false, mask: true },
      dragging: false, moved: false, lastX: 0, lastY: 0,
      wellPts: [], gridMeta: null,
    };

    function project3D(i, j, k, W, H) {
      const NI = st.dimens[0], NJ = st.dimens[1], NK = st.dimens[2];
      const x = (i - NI / 2) / NI * 2.2;
      const y = (j - NJ / 2) / NI * 2.2;
      const z = -(k - NK / 2) / NK * 0.24 * st.zScale;
      const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw);
      const cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
      const x1 = x * cy - y * sy;
      const y1 = x * sy + y * cy;
      const y2 = y1 * cp - z * sp;
      const z2 = y1 * sp + z * cp;
      const scale = Math.min(W, H) * 0.44 * st.zoom;
      const persp = 4.6 / (4.6 - z2 * 0.55);
      return { sx: W * 0.5 + st.panX + x1 * scale * persp, sy: H * 0.52 + st.panY - y2 * scale * persp, depth: z2 };
    }

    function volVal(i1, j1, k1) {
      const vd = st.volumeData;
      if (!vd || !vd.flat) return null;
      const si = vd.strides[0], sj = vd.strides[1], sk = vd.strides[2];
      const snI = vd.shape[0], snJ = vd.shape[1], snK = vd.shape[2];
      const ii = Math.max(0, Math.min(snI - 1, Math.floor((i1 - 1) / si)));
      const jj = Math.max(0, Math.min(snJ - 1, Math.floor((j1 - 1) / sj)));
      const kk = Math.max(0, Math.min(snK - 1, Math.floor((k1 - 1) / sk)));
      const v = vd.flat[(ii * snJ + jj) * snK + kk];
      return v < 0 ? null : v;
    }

    function draw2D(ctx, W, H) {
      const sd = st.sliceData;
      if (!sd || !sd.values) {
        ctx.fillStyle = '#5A6778'; ctx.font = '13px sans-serif';
        ctx.fillText('正在加载真实三维网格切片...', 24, 60);
        return;
      }
      const padL = 44, padR = 18, padT = 38, padB = 26;
      const baseW = (W - padL - padR) * st.zoom;
      const baseH = (H - padT - padB) * st.zoom;
      const ox = padL + (W - padL - padR - baseW) * 0.5 + st.panX;
      const oy = padT + (H - padT - padB - baseH) * 0.5 + st.panY;
      const nx = sd.u_len, ny = sd.v_len;
      const cw = baseW / nx, ch = baseH / ny;
      st.gridMeta = { ox: ox, oy: oy, baseW: baseW, baseH: baseH, nx: nx, ny: ny, cw: cw, ch: ch };

      for (let u = 0; u < nx; u++) {
        const col = sd.values[u];
        for (let v = 0; v < ny; v++) {
          const val = col[v];
          const px = ox + u * cw;
          const py = st.axis === 'K' ? (oy + (ny - 1 - v) * ch) : (oy + v * ch);
          if (val === null || val === undefined) {
            ctx.fillStyle = st.layers.mask ? '#E5EBF2' : '#FFFFFF';
          } else {
            ctx.fillStyle = rampColor(normVal(val, st.prop, sd.p02, sd.p98));
          }
          ctx.fillRect(px, py, cw + 0.5, ch + 0.5);
          if (st.layers.grid && cw >= 5 && ch >= 4) {
            ctx.strokeStyle = 'rgba(15,76,129,0.12)'; ctx.lineWidth = 0.5;
            ctx.strokeRect(px, py, cw, ch);
          }
        }
      }
      ctx.strokeStyle = '#9FB0C4'; ctx.lineWidth = 1; ctx.strokeRect(ox, oy, baseW, baseH);

      // Highlight picked cell
      const pc = st.pickedCell;
      let hx = null, hy = null;
      if (st.axis === 'K') { hx = ox + (pc.i - 1) * cw; hy = oy + (ny - pc.j) * ch; }
      else if (st.axis === 'I' && pc.i === st.sliceI) { hx = ox + (pc.j - 1) * cw; hy = oy + (pc.k - 1) * ch; }
      else if (st.axis === 'J' && pc.j === st.sliceJ) { hx = ox + (pc.i - 1) * cw; hy = oy + (pc.k - 1) * ch; }
      if (hx !== null) { ctx.strokeStyle = '#9A5516'; ctx.lineWidth = 2; ctx.strokeRect(hx, hy, cw, ch); }

      ctx.fillStyle = '#5A6778'; ctx.font = '11px "Microsoft YaHei UI"';
      const xName = st.axis === 'I' ? 'J' : 'I';
      const yName = st.axis === 'K' ? 'J' : 'K (深度)';
      ctx.fillText(xName + '=1', ox, oy + baseH + 14);
      ctx.fillText(xName + '=' + nx, ox + baseW - 28, oy + baseH + 14);
      ctx.fillText(yName, 6, oy + 12);

      st.wellPts = [];
      if (st.axis === 'K') {
        if (st.layers.conn) {
          st.connections.slice(0, 18).forEach(function (c) {
            const w1 = st.wells.find(function (w) { return w.well === c.injector; });
            const w2 = st.wells.find(function (w) { return w.well === c.producer; });
            if (!w1 || !w2) return;
            const x1 = ox + (w1.i_loc - 0.5) * cw, y1 = oy + (ny - w1.j_loc + 0.5) * ch;
            const x2 = ox + (w2.i_loc - 0.5) * cw, y2 = oy + (ny - w2.j_loc + 0.5) * ch;
            ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
            ctx.strokeStyle = 'rgba(15,76,129,0.45)'; ctx.lineWidth = 1.0 + (c.gpsnet_split || 0.2) * 3.8;
            ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
          });
        }
        const placed = [];
        st.wells.forEach(function (w) {
          const x = ox + (w.i_loc - 0.5) * cw, y = oy + (ny - w.j_loc + 0.5) * ch;
          const sel = w.well === st.selWell;
          st.wellPts.push({ w: w, x: x, y: y });
          if (sel) {
            ctx.beginPath(); ctx.arc(x, y, 10.5, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(154,85,22,0.18)'; ctx.fill();
            ctx.strokeStyle = '#9A5516'; ctx.lineWidth = 2; ctx.stroke();
          }
          if (w.role === 'INJ') {
            ctx.save(); ctx.translate(x, y); ctx.rotate(Math.PI / 4);
            ctx.fillStyle = '#196EB2'; ctx.strokeStyle = '#FFFFFF'; ctx.lineWidth = 1.4;
            ctx.fillRect(-4, -4, 8, 8); ctx.strokeRect(-4, -4, 8, 8); ctx.restore();
          } else {
            ctx.beginPath(); ctx.arc(x, y, 4.6, 0, Math.PI * 2);
            ctx.fillStyle = w.outlier ? '#9A5516' : '#0F4C81';
            ctx.fill(); ctx.strokeStyle = '#FFFFFF'; ctx.lineWidth = 1.4; ctx.stroke();
          }
          if (st.layers.labels) {
            ctx.font = (sel ? 'bold ' : '') + '10.5px Consolas';
            const tw = ctx.measureText(w.well).width + 6;
            const cands = [[x + 7, y - 9], [x - tw - 7, y - 9], [x + 7, y + 11], [x - tw - 7, y + 11]];
            let lx = x + 7, ly = y - 9;
            for (let k = 0; k < cands.length; k++) {
              const cx = Math.max(4, Math.min(W - tw - 4, cands[k][0]));
              const cy = Math.max(14, Math.min(H - 6, cands[k][1]));
              const hit = placed.some(function (b) { return !(cx + tw < b.x || cx > b.x + b.w || cy < b.y - 13 || cy - 13 > b.y); });
              if (!hit) { lx = cx; ly = cy; break; }
            }
            placed.push({ x: lx, y: ly, w: tw });
            ctx.fillStyle = sel ? '#0F4C81' : 'rgba(255,255,255,0.88)';
            ctx.fillRect(lx, ly - 10, tw, 13);
            ctx.fillStyle = sel ? '#FFFFFF' : '#1B232E';
            ctx.fillText(w.well, lx + 3, ly);
          }
        });
      } else {
        st.wells.forEach(function (w) {
          const dist = st.axis === 'I' ? Math.abs(w.i_loc - st.sliceI) : Math.abs(w.j_loc - st.sliceJ);
          if (dist > 2) return;
          const u = st.axis === 'I' ? w.j_loc : w.i_loc;
          const x = ox + (u - 0.5) * cw;
          const sel = w.well === st.selWell;
          ctx.beginPath(); ctx.moveTo(x, oy - 6); ctx.lineTo(x, oy + baseH);
          ctx.strokeStyle = sel ? '#9A5516' : '#1B232E'; ctx.lineWidth = sel ? 2.4 : 1.5; ctx.stroke();
          (w.perfs || []).forEach(function (pk) {
            const py = oy + (pk - 0.5) * ch;
            ctx.fillStyle = '#A62626'; ctx.fillRect(x - 4, py - ch * 0.45, 8, Math.max(3, ch * 0.9));
          });
          st.wellPts.push({ w: w, x: x, y: oy + 10 });
          if (st.layers.labels) {
            ctx.font = 'bold 10.5px Consolas';
            ctx.fillStyle = sel ? '#0F4C81' : '#1B232E';
            ctx.fillText(w.well, Math.max(4, Math.min(W - 64, x - 24)), oy - 9);
          }
        });
      }
    }

    function draw3D(ctx, W, H) {
      const vd = st.volumeData;
      if (!vd || !vd.flat) {
        ctx.fillStyle = '#5A6778'; ctx.font = '13px sans-serif';
        ctx.fillText('正在加载真实三维体数据...', 24, 60);
        return;
      }
      const NI = st.dimens[0], NJ = st.dimens[1], NK = st.dimens[2];
      const cI = st.cutI, cJ = st.cutJ, cK = st.cutK, cutoff = st.cutoff;
      const stepI = vd.strides[0], stepJ = vd.strides[1], stepK = vd.strides[2];
      const quads = [];

      function pushQ(pts, col, shade) {
        const p = pts.map(function (pt) { return project3D(pt[0], pt[1], pt[2], W, H); });
        const depth = (p[0].depth + p[1].depth + p[2].depth + p[3].depth) * 0.25;
        quads.push({ p: p, col: col, shade: shade, depth: depth });
      }

      if (cutoff > 0 && (st.prop === 'PERMX' || st.prop === 'PERMY')) {
        for (let i = 1; i <= NI; i += stepI * 2) {
          for (let j = 1; j <= NJ; j += stepJ * 2) {
            for (let k = cK; k <= NK; k += stepK * 2) {
              if (i > cI && j < cJ && k < NK - 6) continue;
              const v = volVal(i, j, k);
              if (v !== null && v >= cutoff) {
                const col = rampColor(normVal(v, st.prop, vd.p02, vd.p98));
                pushQ([[i, j, k], [i + stepI * 2, j, k], [i + stepI * 2, j + stepJ * 2, k], [i, j + stepJ * 2, k]], col, 1.0);
                pushQ([[i, j, k], [i + stepI * 2, j, k], [i + stepI * 2, j, k + stepK * 2], [i, j, k + stepK * 2]], col, 0.84);
              }
            }
          }
        }
      } else {
        for (let i = 1; i < NI; i += stepI) {
          for (let j = 1; j < NJ; j += stepJ) {
            const isCut = (i >= cI && j <= cJ);
            const kTop = isCut ? Math.min(NK, cK + 18) : cK;
            const v = volVal(i, j, kTop);
            if (v !== null) pushQ([[i, j, kTop], [i + stepI, j, kTop], [i + stepI, j + stepJ, kTop], [i, j + stepJ, kTop]], rampColor(normVal(v, st.prop, vd.p02, vd.p98)), 1.0);
          }
        }
        for (let i = 1; i < NI; i += stepI) {
          for (let k = cK; k < NK; k += stepK) {
            const jFace = i >= cI ? cJ : 1;
            if (i >= cI && k > cK + 18) continue;
            const v = volVal(i, jFace, k);
            if (v !== null) pushQ([[i, jFace, k], [i + stepI, jFace, k], [i + stepI, jFace, k + stepK], [i, jFace, k + stepK]], rampColor(normVal(v, st.prop, vd.p02, vd.p98)), 0.85);
          }
        }
        for (let j = 1; j < NJ; j += stepJ) {
          for (let k = cK; k < NK; k += stepK) {
            const iFace = j <= cJ ? cI : NI;
            if (j <= cJ && k > cK + 18) continue;
            const v = volVal(iFace, j, k);
            if (v !== null) pushQ([[iFace, j, k], [iFace, j + stepJ, k], [iFace, j + stepJ, k + stepK], [iFace, j, k + stepK]], rampColor(normVal(v, st.prop, vd.p02, vd.p98)), 0.76);
          }
        }
      }

      quads.sort(function (a, b) { return a.depth - b.depth; });
      quads.forEach(function (q) {
        ctx.beginPath();
        ctx.moveTo(q.p[0].sx, q.p[0].sy); ctx.lineTo(q.p[1].sx, q.p[1].sy);
        ctx.lineTo(q.p[2].sx, q.p[2].sy); ctx.lineTo(q.p[3].sx, q.p[3].sy);
        ctx.closePath();
        ctx.fillStyle = q.col; ctx.fill();
        if (q.shade < 0.99) { ctx.fillStyle = 'rgba(15,35,58,' + ((1 - q.shade) * 0.45).toFixed(2) + ')'; ctx.fill(); }
      });

      // Outer wireframe
      const cs = [[1,1,1],[NI,1,1],[NI,NJ,1],[1,NJ,1],[1,1,NK],[NI,1,NK],[NI,NJ,NK],[1,NJ,NK]].map(function (c) { return project3D(c[0], c[1], c[2], W, H); });
      [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(function (e) {
        ctx.beginPath(); ctx.moveTo(cs[e[0]].sx, cs[e[0]].sy); ctx.lineTo(cs[e[1]].sx, cs[e[1]].sy);
        ctx.strokeStyle = 'rgba(15,76,129,0.34)'; ctx.lineWidth = 1; ctx.stroke();
      });

      if (st.layers.conn) {
        st.connections.slice(0, 12).forEach(function (c) {
          const w1 = st.wells.find(function (w) { return w.well === c.injector; });
          const w2 = st.wells.find(function (w) { return w.well === c.producer; });
          if (!w1 || !w2) return;
          const p1 = project3D(w1.i_loc, w1.j_loc, cK, W, H), p2 = project3D(w2.i_loc, w2.j_loc, cK, W, H);
          ctx.beginPath(); ctx.moveTo(p1.sx, p1.sy); ctx.lineTo(p2.sx, p2.sy);
          ctx.strokeStyle = 'rgba(15,76,129,0.58)'; ctx.lineWidth = 1.2 + (c.gpsnet_split || 0.2) * 3;
          ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
        });
      }

      st.wellPts = [];
      st.wells.forEach(function (w) {
        const maxK = (w.perfs && w.perfs.length) ? Math.max.apply(null, w.perfs) : Math.min(NK, 30);
        const top = project3D(w.i_loc, w.j_loc, -4, W, H);
        const bot = project3D(w.i_loc, w.j_loc, maxK, W, H);
        const sel = w.well === st.selWell;
        ctx.beginPath(); ctx.moveTo(top.sx, top.sy); ctx.lineTo(bot.sx, bot.sy);
        ctx.strokeStyle = sel ? '#9A5516' : (w.role === 'INJ' ? '#196EB2' : '#1B232E');
        ctx.lineWidth = sel ? 2.5 : 1.5; ctx.stroke();
        (w.perfs || []).slice(0, 8).forEach(function (pk) {
          const pp = project3D(w.i_loc, w.j_loc, pk, W, H);
          ctx.beginPath(); ctx.arc(pp.sx, pp.sy, sel ? 3.2 : 2.1, 0, Math.PI * 2);
          ctx.fillStyle = '#A62626'; ctx.fill();
        });
        ctx.beginPath(); ctx.arc(top.sx, top.sy, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = sel ? '#9A5516' : '#0F4C81'; ctx.fill();
        st.wellPts.push({ w: w, x: top.sx, y: top.sy });
        if (st.layers.labels && (sel || w.outlier || w.role === 'INJ')) {
          ctx.font = (sel ? 'bold ' : '') + '10.5px Consolas';
          const tw = ctx.measureText(w.well).width + 6;
          ctx.fillStyle = sel ? '#0F4C81' : 'rgba(255,255,255,0.88)';
          ctx.fillRect(top.sx + 5, top.sy - 10, tw, 13);
          ctx.fillStyle = sel ? '#FFFFFF' : '#1B232E';
          ctx.fillText(w.well, top.sx + 8, top.sy);
        }
      });
    }

    function redraw() {
      if (!cv || cv.offsetParent === null) return;
      const r = cv.parentElement.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      cv.width = Math.max(320, Math.floor(r.width * dpr));
      cv.height = Math.max(260, Math.floor((r.height - 26) * dpr));
      const ctx = cv.getContext('2d');
      ctx.scale(dpr, dpr);
      const W = r.width, H = r.height - 26;
      ctx.fillStyle = '#F8FAFC'; ctx.fillRect(0, 0, W, H);
      if (st.mode === '2d') draw2D(ctx, W, H);
      else draw3D(ctx, W, H);
      const zEl = document.getElementById('zoomTxt');
      if (zEl) zEl.textContent = Math.round(st.zoom * 100) + '%';
    }

    if (cv) {
      cv.addEventListener('wheel', function (e) {
        e.preventDefault();
        st.zoom = Math.max(0.6, Math.min(4.5, st.zoom * (e.deltaY < 0 ? 1.12 : 0.89)));
        redraw();
      }, { passive: false });
      cv.addEventListener('mousedown', function (e) {
        st.dragging = true; st.moved = false; st.lastX = e.clientX; st.lastY = e.clientY;
      });
      window.addEventListener('mouseup', function () { st.dragging = false; });
      cv.addEventListener('mousemove', function (e) {
        const rect = cv.getBoundingClientRect();
        const mx = e.clientX - rect.left, my = e.clientY - rect.top;
        if (st.dragging) {
          const dx = e.clientX - st.lastX, dy = e.clientY - st.lastY;
          if (Math.abs(dx) + Math.abs(dy) > 2) st.moved = true;
          st.lastX = e.clientX; st.lastY = e.clientY;
          if (st.mode === '3d') {
            st.yaw += dx * 0.009;
            st.pitch = Math.max(0.08, Math.min(1.52, st.pitch + dy * 0.008));
          } else {
            st.panX += dx; st.panY += dy;
          }
          redraw();
          return;
        }
        if (st.mode === '2d' && st.gridMeta && st.sliceData) {
          const g = st.gridMeta;
          const u = Math.floor((mx - g.ox) / g.cw);
          const vRaw = Math.floor((my - g.oy) / g.ch);
          if (u >= 0 && u < g.nx && vRaw >= 0 && vRaw < g.ny) {
            const vIdx = st.axis === 'K' ? (g.ny - 1 - vRaw) : vRaw;
            const val = st.sliceData.values[u][vIdx];
            let i, j, k;
            if (st.axis === 'K') { i = u + 1; j = vIdx + 1; k = st.sliceK; }
            else if (st.axis === 'I') { i = st.sliceI; j = u + 1; k = vIdx + 1; }
            else { i = u + 1; j = st.sliceJ; k = vIdx + 1; }
            const probe = document.getElementById('probeTxt');
            if (probe) {
              probe.textContent = (val === null || val === undefined)
                ? ('网格 (' + i + ', ' + j + ', ' + k + ') · 无效/尖灭网格 (ACTNUM=0)')
                : ('网格 (' + i + ', ' + j + ', ' + k + ') · ' + st.prop + ' = ' + Number(val).toFixed(2));
            }
          }
        }
      });
      cv.addEventListener('click', function (e) {
        if (st.moved) return;
        const rect = cv.getBoundingClientRect();
        const mx = e.clientX - rect.left, my = e.clientY - rect.top;
        const hitW = st.wellPts.find(function (p) { return Math.hypot(p.x - mx, p.y - my) < 14; });
        if (hitW && callbacks && callbacks.onSelectWell) {
          callbacks.onSelectWell(hitW.w.well);
          return;
        }
        if (st.mode === '2d' && st.gridMeta) {
          const g = st.gridMeta;
          const u = Math.floor((mx - g.ox) / g.cw) + 1;
          const vRaw = Math.floor((my - g.oy) / g.ch) + 1;
          if (u >= 1 && u <= g.nx && vRaw >= 1 && vRaw <= g.ny) {
            if (st.axis === 'K') st.pickedCell = { i: u, j: g.ny - vRaw + 1, k: st.sliceK };
            else if (st.axis === 'I') st.pickedCell = { i: st.sliceI, j: u, k: vRaw };
            else st.pickedCell = { i: u, j: st.sliceJ, k: vRaw };
            if (callbacks && callbacks.onPickCell) callbacks.onPickCell(st.pickedCell);
            redraw();
          }
        }
      });
    }

    return { state: st, redraw: redraw };
  }

  global.ResCharts = {
    renderDualAxisChart: renderDualAxisChart,
    createResViewer: createResViewer,
  };
})(window);
