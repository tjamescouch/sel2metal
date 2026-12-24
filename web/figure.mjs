// Draws what figure-script.mjs reads: panels of layers (curve, fill, path,
// points, bars, image, lines, arrows), each panel one canvas with its
// title, axes and a legend for the layers that carry a name.
import { INK, INK2, GRID, AXIS, SURFACE, SERIES, fmt } from "./plots.mjs";

const hex = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
function ramp(stops) {
  const rgb = stops.map(hex), out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i += 1) {
    const t = (i / 255) * (rgb.length - 1), a = Math.min(rgb.length - 2, Math.floor(t)), f = t - a;
    for (let c = 0; c < 3; c += 1) out[3 * i + c] = Math.round(rgb[a][c] + f * (rgb[a + 1][c] - rgb[a][c]));
  }
  return out;
}
// the maps the scripts name; anything else gets the page's own ramps
const MAPS = {
  viridis: ["#440154", "#482878", "#3e4a89", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"],
  magma: ["#000004", "#180f3d", "#440f76", "#721f81", "#9e2f7f", "#cd4071", "#f1605d", "#fd9668", "#feca8d", "#fcfdbf"],
  inferno: ["#000004", "#1b0c41", "#4a0c6b", "#781c6d", "#a52c60", "#cf4446", "#ed6925", "#fb9b06", "#f7d13d", "#fcffa4"],
  plasma: ["#0d0887", "#46039f", "#7201a8", "#9c179e", "#bd3786", "#d8576b", "#ed7953", "#fb9f3a", "#fdca26", "#f0f921"],
  coolwarm: ["#3b4cc0", "#6788ee", "#9abbff", "#c9d7f0", "#dddcdc", "#f2cbb7", "#f7a889", "#e26952", "#b40426"],
  RdBu: ["#b2182b", "#d6604d", "#f4a582", "#fddbc7", "#f7f7f7", "#d1e5f0", "#92c5de", "#4393c3", "#2166ac"],
  cividis: ["#00224e", "#123570", "#3b496c", "#575d6d", "#707173", "#8a8678", "#a59c74", "#c3b369", "#e1cc55", "#fee838"],
  cool: ["#00ffff", "#40bfff", "#8080ff", "#bf40ff", "#ff00ff"],
  gray: ["#000000", "#ffffff"],
  seq: ["#0f2f5c", "#1757ac", "#1b64be", "#2370cd", "#338ced", "#519ced", "#6aabf1", "#84b9f3", "#b6d5f8", "#e6f1fe"],
  div: ["#338ced", "#2f6fb5", "#2e5683", "#334456", "#383838", "#5f4636", "#8d5230", "#bb5c2a", "#e76624"],
};
const luts = {};
function lut(name, signed) {
  let key = name || (signed ? "div" : "seq"), back = false;
  if (key.endsWith("_r")) { key = key.slice(0, -2); back = true; }
  if (key === "grey" || key === "Greys" || key === "binary") key = "gray";
  if (!MAPS[key]) key = signed ? "div" : "seq";
  const id = key + (back ? "_r" : "");
  if (!luts[id]) luts[id] = ramp(back ? [...MAPS[key]].reverse() : MAPS[key]);
  return luts[id];
}

// colours the scripts name, as they should read on this dark page
const NAMED = { gray: INK2, grey: INK2, black: INK, white: "#ffffff", k: INK, w: "#ffffff" };
const colour = (c, fallback) => (!c ? fallback : NAMED[c] || c);

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function bounds(arrays) {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrays) for (let i = 0; i < a.length; i += 1) { const v = a[i]; if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } }
  if (lo === Infinity) return [0, 1];
  if (lo === hi) return [lo - 0.5, hi + 0.5];
  return [lo, hi];
}

function ticks(lo, hi, n = 5) {
  const span = hi - lo, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw)), r = raw / mag;
  const step = (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * mag, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

// the segments where z crosses `level`, over a w by h grid
function contour(z, w, h, level, line) {
  const at = (a, b, va, vb) => a + (b - a) * (level - va) / (vb - va);
  for (let j = 0; j < h - 1; j += 1) {
    for (let i = 0; i < w - 1; i += 1) {
      const a = z[j * w + i], b = z[j * w + i + 1], c = z[(j + 1) * w + i + 1], d = z[(j + 1) * w + i];
      const p = [];
      if ((a < level) !== (b < level)) p.push([at(i, i + 1, a, b), j]);
      if ((b < level) !== (c < level)) p.push([i + 1, at(j, j + 1, b, c)]);
      if ((d < level) !== (c < level)) p.push([at(i, i + 1, d, c), j + 1]);
      if ((a < level) !== (d < level)) p.push([i, at(j, j + 1, a, d)]);
      if (p.length >= 2) line(p[0], p[1]);
      if (p.length === 4) line(p[2], p[3]);
    }
  }
}

const SOLID = new Set(["surface", "floor", "path3", "points3"]);

// A panel with depth: surfaces as shaded facets, paths and points in space,
// drawn far to near; drag turns it. view=elevation/azimuth in degrees, as
// sellab's, and zoom.
function drawSolid(box, panel) {
  const o = panel.opts, layers = panel.layers;
  // the box everything sits in
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const reach = (a, v) => { if (Number.isFinite(v)) { if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; } };
  for (const L of layers) {
    for (let k = 0; k < L.x.length; k += 1) { reach(0, L.x[k]); reach(1, L.y[k]); if (L.z && L.kind !== "floor") reach(2, L.z[k]); }
  }
  for (let a = 0; a < 3; a += 1) { if (lo[a] === Infinity) { lo[a] = 0; hi[a] = 1; } if (hi[a] === lo[a]) { lo[a] -= 0.5; hi[a] += 0.5; } }
  const mid = [0, 1, 2].map((a) => (lo[a] + hi[a]) / 2), half = [0, 1, 2].map((a) => (hi[a] - lo[a]) / 2);
  const all = Math.max(...half);
  // equal: one scale for the three axes; otherwise each fills the box, the height a little less
  const unit = (a, v) => (o.equal ? (v - mid[a]) / all : (v - mid[a]) / half[a] * (a === 2 ? 0.62 : 1));
  const floorZ = o.equal ? -half[2] / all : -0.62;
  // what to draw, in the box's own units
  const prims = [];
  let turn = 0;
  const legend = [];
  for (const L of layers) {
    const lo2 = L.opts || {};
    if (L.kind === "surface" || L.kind === "floor") {
      const step = Math.max(1, Math.ceil(Math.max(L.w, L.h) / 64));
      const [zl, zh] = bounds([L.z]);
      const table = lo2.color ? null : lut(lo2.cmap || "viridis", false);
      const flat = lo2.color ? hex(/^#[0-9a-f]{6}$/i.test(colour(lo2.color, "")) ? colour(lo2.color) : "#d2a106") : null;
      for (let j = 0; j + step < L.h; j += step) {
        for (let i = 0; i + step < L.w; i += step) {
          const ks = [j * L.w + i, j * L.w + i + step, (j + step) * L.w + i + step, (j + step) * L.w + i];
          if (ks.some((k) => !Number.isFinite(L.z[k]) || !Number.isFinite(L.x[k]) || !Number.isFinite(L.y[k]))) continue;
          const pts = ks.map((k) => [unit(0, L.x[k]), unit(1, L.y[k]), L.kind === "floor" ? floorZ : unit(2, L.z[k])]);
          const zm = (L.z[ks[0]] + L.z[ks[1]] + L.z[ks[2]] + L.z[ks[3]]) / 4;
          const t = Math.max(0, Math.min(255, Math.round((zm - zl) / (zh - zl || 1) * 255)));
          const rgb = flat || [table[3 * t], table[3 * t + 1], table[3 * t + 2]];
          prims.push({ kind: "quad", pts, rgb, lit: L.kind === "surface" });
        }
      }
      continue;
    }
    const col = colour(lo2.color, null) || SERIES[turn++ % SERIES.length];
    if (L.label) legend.push({ name: L.label, col, dot: L.kind === "points3", dashed: false });
    const zOf = (k) => (L.z ? unit(2, L.z[k]) : floorZ);
    if (L.kind === "path3" || L.kind === "path" || L.kind === "curve") {
      for (let k = 0; k + 1 < L.x.length; k += 1) {
        const a = [unit(0, L.x[k]), unit(1, L.y[k]), zOf(k)], b = [unit(0, L.x[k + 1]), unit(1, L.y[k + 1]), zOf(k + 1)];
        if ([...a, ...b].every(Number.isFinite)) prims.push({ kind: "seg", pts: [a, b], col, width: lo2.width ? Math.max(0.8, lo2.width * 1.2) : 2 });
      }
    } else {
      let table = null, cl = 0, ch = 1;
      const tint = L.c || (lo2.cmap && L.z);
      if (tint) { [cl, ch] = bounds([tint]); table = lut(lo2.cmap, false); }
      const r = Math.max(1, Math.sqrt(lo2.size || 20) * 0.62);
      for (let k = 0; k < L.x.length; k += 1) {
        const p = [unit(0, L.x[k]), unit(1, L.y[k]), zOf(k)];
        if (!p.every(Number.isFinite)) continue;
        let c = col;
        if (table) { const t = Math.max(0, Math.min(255, Math.round((tint[k] - cl) / (ch - cl || 1) * 255))); c = `rgb(${table[3 * t]},${table[3 * t + 1]},${table[3 * t + 2]})`; }
        prims.push({ kind: "dot", pts: [p], col: c, r });
      }
    }
  }
  const W = 380, H = 320, dpr = window.devicePixelRatio || 1;
  const c = el("canvas");
  c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
  c.style.width = `${W}px`; c.style.height = `${H}px`; c.style.cursor = "grab";
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  const view = /^\s*(-?[\d.]+)\s*\/\s*(-?[\d.]+)/.exec(o.view || "");
  let elev = view ? Number(view[1]) : 30, azim = view ? Number(view[2]) : -60;
  const scale = Math.min(W, H) * 0.36 * (o.zoom || 1);
  const draw = () => {
    const az = azim * Math.PI / 180, e = elev * Math.PI / 180;
    const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(e), se = Math.sin(e);
    // toward the eye, to its right, and up
    const put = ([x, y, z]) => {
      const fwd = x * ca + y * sa;
      return [W / 2 + (-x * sa + y * ca) * scale, H / 2 - (z * ce - fwd * se) * scale, fwd * ce + z * se];
    };
    const eye = [ca * ce, sa * ce, se];
    const list = prims.map((p) => {
      const q = p.pts.map(put);
      return { p, q, depth: q.reduce((a, v) => a + v[2], 0) / q.length };
    }).sort((a, b) => a.depth - b.depth);
    g.fillStyle = SURFACE; g.fillRect(0, 0, W, H);
    for (const { p, q } of list) {
      if (p.kind === "quad") {
        let shade = 1;
        if (p.lit) {
          const [a, b, , d] = p.pts, u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
          const nx = u[1] * v[2] - u[2] * v[1], ny = u[2] * v[0] - u[0] * v[2], nz = u[0] * v[1] - u[1] * v[0];
          const len = Math.hypot(nx, ny, nz) || 1;
          shade = 0.62 + 0.38 * Math.abs((nx * eye[0] + ny * eye[1] + nz * eye[2]) / len);
        }
        const fill = `rgb(${Math.round(p.rgb[0] * shade)},${Math.round(p.rgb[1] * shade)},${Math.round(p.rgb[2] * shade)})`;
        g.beginPath(); g.moveTo(q[0][0], q[0][1]);
        for (let k = 1; k < 4; k += 1) g.lineTo(q[k][0], q[k][1]);
        g.closePath(); g.fillStyle = fill; g.fill();
        g.strokeStyle = fill; g.lineWidth = 0.7; g.stroke();      // closes the seams between facets
      } else if (p.kind === "seg") {
        g.strokeStyle = p.col; g.lineWidth = p.width; g.lineCap = "round";
        g.beginPath(); g.moveTo(q[0][0], q[0][1]); g.lineTo(q[1][0], q[1][1]); g.stroke();
      } else {
        g.fillStyle = p.col; g.beginPath(); g.arc(q[0][0], q[0][1], p.r, 0, 2 * Math.PI); g.fill();
      }
    }
  };
  draw();
  let from = null;
  c.addEventListener("pointerdown", (e) => { from = [e.clientX, e.clientY, elev, azim]; c.setPointerCapture(e.pointerId); c.style.cursor = "grabbing"; });
  c.addEventListener("pointermove", (e) => {
    if (!from) return;
    azim = from[3] - (e.clientX - from[0]) * 0.5;
    elev = Math.max(-89, Math.min(89, from[2] + (e.clientY - from[1]) * 0.5));
    draw();
  });
  const end = () => { from = null; c.style.cursor = "grab"; };
  c.addEventListener("pointerup", end); c.addEventListener("pointercancel", end);
  box.append(c, el("div", "pread", "drag to turn it"));
  return legend;
}

function legendOf(box, legend) {
  if (!legend.length) return;
  const lg = el("div", "plegend");
  for (const it of legend) {
    const row = el("span", "pkey"), sw = el("i");
    sw.style.background = it.dot ? it.col : "none";
    sw.style.borderTop = it.dot ? "none" : `2px ${it.dashed ? "dashed" : "solid"} ${it.col}`;
    if (it.dot) { sw.style.height = "8px"; sw.style.width = "8px"; sw.style.borderRadius = "50%"; }
    row.append(sw, document.createTextNode(it.name));
    lg.append(row);
  }
  box.append(lg);
}

function drawPanel(parent, panel) {
  const box = el("div", "panel");
  if (panel.title) box.append(el("div", "ptitle", panel.title));
  if (panel.layers.some((L) => SOLID.has(L.kind))) {
    legendOf(box, drawSolid(box, panel));
    parent.append(box);
    return;
  }
  const o = panel.opts, layers = panel.layers;
  const tx = (v) => (o.logx ? Math.log10(v) : v), ty = (v) => (o.logy ? Math.log10(v) : v);
  // what the axes must hold
  const xs = [], ys = [];
  let onlyImages = true;
  for (const L of layers) {
    if (L.kind === "image" || L.kind === "lines" || L.kind === "arrows") {
      const e = L.extent || [0, L.w, 0, L.h];
      xs.push([e[0], e[1]]); ys.push([e[2], e[3]]);
      if (L.kind !== "image") onlyImages = onlyImages && layers.some((q) => q.kind === "image");
    } else if (L.kind === "bars") {
      xs.push([-0.6, L.y.length - 0.4]); ys.push(L.y, [0]); onlyImages = false;
    } else {
      xs.push(Array.from(L.x, tx)); ys.push(Array.from(L.y, ty)); onlyImages = false;
      if (L.kind === "fill") ys.push([ty(o.logy ? 1 : (L.opts.base || 0))]);
    }
  }
  let [x0, x1] = o.xlim ? o.xlim.map(tx) : bounds(xs), [y0, y1] = o.ylim ? o.ylim.map(ty) : bounds(ys);
  // an array drawn as it is written has its first row on top: rows count downward
  const down = layers.some((L) => L.kind === "image" && !L.extent && L.opts.origin !== "lower");
  const tight = layers.some((L) => L.kind === "image" || L.kind === "lines" || L.kind === "arrows");
  if (!o.xlim && !tight) { const p = (x1 - x0) * 0.03; x0 -= p; x1 += p; }
  if (!o.ylim && !tight) { const p = (y1 - y0) * 0.06; y0 -= p; y1 += p; }
  // the plot's shape: square pixels when asked for, or for a picture
  const bare = !!o.bare, m = bare ? { l: 4, r: 4, t: 4, b: 4 } : { l: 52, r: 12, t: 8, b: panel.xlabel ? 38 : 24 };
  let pw = 330, ph = 240;
  const square = o.equal || layers.some((L) => L.kind === "image" && !L.extent);
  if (square || tight) {
    const ratio = square ? (y1 - y0) / (x1 - x0) : 1;
    ph = Math.round(Math.max(110, Math.min(360, pw * ratio)));
    if (ph === 360 && ratio > 360 / pw) pw = Math.round(Math.max(110, 360 / ratio));
  }
  const W = pw + m.l + m.r, H = ph + m.t + m.b, dpr = window.devicePixelRatio || 1;
  const c = el("canvas");
  c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
  c.style.width = `${W}px`; c.style.height = `${H}px`;
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  g.fillStyle = SURFACE; g.fillRect(0, 0, W, H);
  const X = (v) => m.l + (tx(v) - x0) / (x1 - x0) * pw, Y = (v) => m.t + ph - (ty(v) - y0) / (y1 - y0) * ph;
  // grid and ticks
  g.font = "11px system-ui, sans-serif";
  if (!bare) {
    g.strokeStyle = GRID; g.lineWidth = 1; g.fillStyle = INK2;
    const label = (v, log) => (log ? fmt(10 ** v) : fmt(v));
    g.textAlign = "center"; g.textBaseline = "top";
    for (const v of ticks(x0, x1, pw > 250 ? 6 : 4)) {
      const px = m.l + (v - x0) / (x1 - x0) * pw;
      if (!onlyImages) { g.beginPath(); g.moveTo(px, m.t); g.lineTo(px, m.t + ph); g.stroke(); }
      g.fillText(label(v, o.logx), px, m.t + ph + 5);
    }
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const v of ticks(y0, y1, ph > 200 ? 5 : 3)) {
      const py = m.t + ph - (v - y0) / (y1 - y0) * ph;
      if (!onlyImages) { g.beginPath(); g.moveTo(m.l, py); g.lineTo(m.l + pw, py); g.stroke(); }
      g.fillText(label(down ? y0 + y1 - v : v, o.logy), m.l - 6, py);
    }
    g.fillStyle = INK2; g.textAlign = "center";
    if (panel.xlabel) { g.textBaseline = "bottom"; g.fillText(panel.xlabel, m.l + pw / 2, H - 4); }
    if (panel.ylabel) { g.save(); g.translate(11, m.t + ph / 2); g.rotate(-Math.PI / 2); g.textBaseline = "middle"; g.fillText(panel.ylabel, 0, 0); g.restore(); }
  }
  g.save();
  g.beginPath(); g.rect(m.l, m.t, pw, ph); g.clip();
  const legend = [];
  let bar = null, turn = 0, lastCol = null;
  const next = () => SERIES[turn++ % SERIES.length];
  for (const L of layers) {
    const lo = L.opts;
    if (L.kind === "image") {
      const e = L.extent || [0, L.w, 0, L.h];
      const [zl, zh] = lo.range || bounds([L.z]);
      const table = lut(lo.cmap, !lo.range && zl < 0 && zh > 0 && Math.min(-zl, zh) > 0.25 * Math.max(-zl, zh));
      let a = zl, b = zh;
      if (!lo.cmap && !lo.range && table === luts.div) { const mx = Math.max(-zl, zh); a = -mx; b = mx; }
      const img = new ImageData(L.w, L.h);
      // a sampled field has its first row at the least y; an array as given has its first row on top
      const flip = L.extent ? true : lo.origin === "lower";
      for (let j = 0; j < L.h; j += 1) {
        const row = flip ? L.h - 1 - j : j;
        for (let i = 0; i < L.w; i += 1) {
          const v = L.z[row * L.w + i], k = 4 * (j * L.w + i);
          const t = Number.isFinite(v) ? Math.max(0, Math.min(255, Math.round((v - a) / (b - a || 1) * 255))) : 0;
          img.data[k] = table[3 * t]; img.data[k + 1] = table[3 * t + 1]; img.data[k + 2] = table[3 * t + 2];
          img.data[k + 3] = Number.isFinite(v) ? 255 : 0;
        }
      }
      const off = el("canvas"); off.width = L.w; off.height = L.h;
      off.getContext("2d").putImageData(img, 0, 0);
      g.imageSmoothingEnabled = L.w > 64 || !!lo.smooth;
      const px0 = X(o.logx ? 10 ** e[0] : e[0]), px1 = X(o.logx ? 10 ** e[1] : e[1]);
      const py0 = Y(o.logy ? 10 ** e[3] : e[3]), py1 = Y(o.logy ? 10 ** e[2] : e[2]);
      g.drawImage(off, px0, py0, px1 - px0, py1 - py0);
      if (lo.bar) bar = { a, b, table };
      continue;
    }
    if (L.kind === "lines") {
      const e = L.extent || [0, L.w, 0, L.h], [zl, zh] = bounds([L.z]), n = lo.levels || 12;
      g.strokeStyle = colour(lo.color, "rgba(239,239,239,0.55)"); g.lineWidth = lo.width || 0.8;
      const px = (i) => X(e[0] + (e[1] - e[0]) * i / (L.w - 1));
      const py = (j) => Y(L.extent ? e[2] + (e[3] - e[2]) * j / (L.h - 1) : e[3] - (e[3] - e[2]) * j / (L.h - 1));
      g.beginPath();
      for (let k = 1; k <= n; k += 1) {
        contour(L.z, L.w, L.h, zl + (zh - zl) * k / (n + 1), (p, q) => { g.moveTo(px(p[0]), py(p[1])); g.lineTo(px(q[0]), py(q[1])); });
      }
      g.stroke();
      continue;
    }
    if (L.kind === "arrows") {
      const e = L.extent, n = L.w;
      let top = 0;
      for (let k = 0; k < n * n; k += 1) top = Math.max(top, Math.hypot(L.u[k], L.v[k]) || 0);
      const cell = Math.min(pw, ph) / n, table = lut(lo.cmap || "seq", false);
      g.lineWidth = 1.2;
      for (let j = 0; j < n; j += 1) {
        for (let i = 0; i < n; i += 1) {
          const u = L.u[j * n + i], v = L.v[j * n + i], s = Math.hypot(u, v);
          if (!(s > 0) || !top) continue;
          const cx = X(e[0] + (e[1] - e[0]) * i / (n - 1)), cy = Y(e[2] + (e[3] - e[2]) * j / (n - 1));
          const len = cell * 0.85 * Math.sqrt(s / top), ux = u / s, uy = -v / s;
          const t = Math.round(60 + 195 * (s / top));
          g.strokeStyle = `rgb(${table[3 * t]},${table[3 * t + 1]},${table[3 * t + 2]})`;
          const hx = cx + ux * len / 2, hy = cy + uy * len / 2, a = Math.max(2.5, len * 0.3);
          g.beginPath();
          g.moveTo(cx - ux * len / 2, cy - uy * len / 2); g.lineTo(hx, hy);
          g.moveTo(hx - a * (ux * 0.87 - uy * 0.5), hy - a * (uy * 0.87 + ux * 0.5)); g.lineTo(hx, hy);
          g.lineTo(hx - a * (ux * 0.87 + uy * 0.5), hy - a * (uy * 0.87 - ux * 0.5));
          g.stroke();
        }
      }
      continue;
    }
    // a layer marked `again` wears the colour of the one before it
    const col = colour(lo.color, null) || (lo.again && lastCol) || next();
    lastCol = col;
    if (L.label) legend.push({ name: L.label, col, dot: L.kind === "points", dashed: !!lo.dashed });
    if (L.kind === "bars") {
      g.fillStyle = col;
      const bw = Math.max(2, pw / L.y.length * 0.62);
      L.y.forEach((v, k) => { const a = Y(0), b = Y(v); g.fillRect(X(k) - bw / 2, Math.min(a, b), bw, Math.abs(a - b)); });
      continue;
    }
    if (L.kind === "points") {
      const r = Math.max(1.5, Math.sqrt(lo.size || 20) * 0.62);
      let table = null, cl = 0, ch = 1;
      if (L.c) { [cl, ch] = bounds([L.c]); table = lut(lo.cmap, cl < 0 && ch > 0); if (lo.bar) bar = { a: cl, b: ch, table }; }
      for (let k = 0; k < L.x.length; k += 1) {
        if (!Number.isFinite(L.x[k]) || !Number.isFinite(L.y[k])) continue;
        if (table) { const t = Math.round((L.c[k] - cl) / (ch - cl || 1) * 255); g.fillStyle = `rgb(${table[3 * t]},${table[3 * t + 1]},${table[3 * t + 2]})`; }
        else g.fillStyle = col;
        g.beginPath(); g.arc(X(L.x[k]), Y(L.y[k]), r, 0, 2 * Math.PI); g.fill();
        g.strokeStyle = SURFACE; g.lineWidth = 1; g.stroke();
      }
      continue;
    }
    // curve, fill, path: a line through the finite points
    g.strokeStyle = col; g.lineWidth = lo.width ? Math.max(0.8, lo.width * 1.2) : 2; g.lineJoin = "round";
    g.setLineDash(lo.dashed ? [5, 4] : []);
    g.beginPath();
    let pen = false, first = -1, last = -1;
    for (let k = 0; k < L.x.length; k += 1) {
      const ok = Number.isFinite(L.x[k]) && Number.isFinite(L.y[k]) && (!o.logx || L.x[k] > 0) && (!o.logy || L.y[k] > 0);
      if (!ok) { pen = false; continue; }
      if (pen) g.lineTo(X(L.x[k]), Y(L.y[k])); else g.moveTo(X(L.x[k]), Y(L.y[k]));
      pen = true; if (first < 0) first = k; last = k;
    }
    g.stroke();
    g.setLineDash([]);
    if (L.kind === "fill" && first >= 0) {
      const base = Y(o.logy ? 10 ** y0 : (lo.base || 0));
      g.lineTo(X(L.x[last]), base); g.lineTo(X(L.x[first]), base); g.closePath();
      g.globalAlpha = 0.22; g.fillStyle = col; g.fill(); g.globalAlpha = 1;
    }
  }
  g.restore();
  if (!bare) { g.strokeStyle = AXIS; g.lineWidth = 1; g.strokeRect(m.l + 0.5, m.t + 0.5, pw - 1, ph - 1); }
  box.append(c);
  // where the pointer is, in the panel's own units
  const read = el("div", "pread", "\u00a0");
  c.addEventListener("mousemove", (e) => {
    const r = c.getBoundingClientRect(), px = e.clientX - r.left - m.l, py = e.clientY - r.top - m.t;
    if (px < 0 || py < 0 || px > pw || py > ph) { read.textContent = "\u00a0"; return; }
    const vx = x0 + px / pw * (x1 - x0), vy = down ? y0 + py / ph * (y1 - y0) : y0 + (1 - py / ph) * (y1 - y0);
    read.textContent = `${panel.xlabel || "x"} = ${fmt(o.logx ? 10 ** vx : vx)},  ${panel.ylabel || "y"} = ${fmt(o.logy ? 10 ** vy : vy)}`;
  });
  c.addEventListener("mouseleave", () => { read.textContent = "\u00a0"; });
  if (bar) {
    const row = el("div", "pbar"), strip = el("canvas");
    strip.width = 256; strip.height = 1; strip.style.width = "120px"; strip.style.height = "8px";
    const s = strip.getContext("2d"), img = new ImageData(256, 1);
    for (let i = 0; i < 256; i += 1) { img.data.set([bar.table[3 * i], bar.table[3 * i + 1], bar.table[3 * i + 2], 255], 4 * i); }
    s.putImageData(img, 0, 0);
    row.append(el("span", "", fmt(bar.a)), strip, el("span", "", fmt(bar.b)));
    box.append(row);
  }
  if (legend.length) {
    const lg = el("div", "plegend");
    for (const it of legend) {
      const row = el("span", "pkey"), sw = el("i");
      sw.style.background = it.dot ? it.col : "none";
      sw.style.borderTop = it.dot ? "none" : `2px ${it.dashed ? "dashed" : "solid"} ${it.col}`;
      if (it.dot) { sw.style.height = "8px"; sw.style.width = "8px"; sw.style.borderRadius = "50%"; }
      row.append(sw, document.createTextNode(it.name));
      lg.append(row);
    }
    box.append(lg);
  }
  if (!bare) box.append(read);
  parent.append(box);
}

// {panels, missing, skipped} from Figure.finish()
export function drawFigure(parent, fig) {
  const wrap = el("div", "figure");
  for (const p of fig.panels) drawPanel(wrap, p);
  parent.append(wrap);
  const notes = [];
  if (fig.skipped.length) notes.push(`Not drawn in the browser yet: ${fig.skipped.join(", ")} layers.`);
  if (fig.missing.length) notes.push(`Could not be sampled: ${fig.missing.join("; ")}.`);
  if (notes.length) parent.append(el("div", "note", notes.join(" ")));
}
