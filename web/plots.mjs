// The REPL's figures: each function takes a parent element and numbers, and
// draws with the 2D canvas. No library. Colours are chosen for the dark
// surface: one hue for magnitude, two hues around a neutral grey for signed
// data, a fixed order of hues for series.

export const INK = "#efefef", INK2 = "#9c9c9c", GRID = "#303030", AXIS = "#474747";
export const SURFACE = "#191919";
export const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
const SEQ = ["#0f2f5c", "#1757ac", "#1b64be", "#2370cd", "#338ced", "#519ced", "#6aabf1", "#84b9f3", "#b6d5f8", "#e6f1fe"];
const DIV = ["#338ced", "#2f6fb5", "#2e5683", "#334456", "#383838", "#5f4636", "#8d5230", "#bb5c2a", "#e76624"];
const GRAY = ["#000000", "#ffffff"];

function hex(c) {
  return [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)];
}
function table(stops) {
  const rgb = stops.map(hex), out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i += 1) {
    const t = (i / 255) * (rgb.length - 1), k = Math.min(rgb.length - 2, Math.floor(t)), f = t - k;
    for (let c = 0; c < 3; c += 1) out[3 * i + c] = Math.round(rgb[k][c] + f * (rgb[k + 1][c] - rgb[k][c]));
  }
  return out;
}
const LUT = { seq: table(SEQ), div: table(DIV), gray: table(GRAY) };

export function fmt(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "nan";
  if (!Number.isFinite(v)) return v > 0 ? "inf" : "-inf";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(3);
  return String(+v.toPrecision(5));
}

export function range(data) {
  let lo = Infinity, hi = -Infinity, bad = 0;
  for (let i = 0; i < data.length; i += 1) {
    const v = data[i];
    if (!Number.isFinite(v)) { bad += 1; continue; }
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (lo > hi) { lo = 0; hi = 1; }
  return { lo, hi, bad };
}

function ticks(lo, hi, n = 5) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => (hi - lo) / s <= n + 1) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function canvas(parent, w, h) {
  const c = el("canvas");
  const dpr = window.devicePixelRatio || 1;
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  c.style.width = `${w}px`;
  c.style.height = `${h}px`;
  parent.append(c);
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  g.font = "11px system-ui, sans-serif";
  return { c, g };
}

// A figure: a positioned box, so the tooltip can sit over the canvas.
function figure(parent) {
  const f = el("div", "fig");
  parent.append(f);
  const tip = el("div", "tip");
  tip.hidden = true;
  f.append(tip);
  return { f, tip };
}

function showTip(tip, f, x, y, lines) {
  tip.replaceChildren(...lines.map((l) => {
    const d = el("div");
    if (l.color) {
      const sw = el("span", "sw");
      sw.style.background = l.color;
      d.append(sw);
    }
    d.append(document.createTextNode(l.text));
    return d;
  }));
  tip.hidden = false;
  const fw = f.clientWidth, tw = tip.offsetWidth;
  tip.style.left = `${Math.max(0, Math.min(fw - tw, x + 12))}px`;
  tip.style.top = `${Math.max(0, y - tip.offsetHeight - 8)}px`;
}

function legend(parent, names) {
  const l = el("div", "legend");
  names.forEach((n, i) => {
    const item = el("span", "key");
    const sw = el("span", "sw");
    sw.style.background = SERIES[i % SERIES.length];
    item.append(sw, document.createTextNode(n));
    l.append(item);
  });
  parent.append(l);
}

// Lines: series = [{name, y}], all against one x. x = {lo, hi, label} or
// nothing for the index. At most eight series are drawn.
export function lineChart(parent, series, opts = {}) {
  const shown = series.slice(0, SERIES.length);
  const { f, tip } = figure(parent);
  if (shown.length > 1) legend(f, shown.map((s) => s.name));
  const W = opts.width || 560, H = opts.height || 260, L = 56, R = 14, T = 10, B = 34;
  const { c, g } = canvas(f, W, H);
  const n = Math.max(...shown.map((s) => s.y.length));
  let lo = Infinity, hi = -Infinity;
  for (const s of shown) {
    const r = range(s.y);
    lo = Math.min(lo, r.lo);
    hi = Math.max(hi, r.hi);
  }
  if (!(hi > lo)) { hi = lo + 1; lo -= 1; }
  const pad = 0.05 * (hi - lo);
  lo -= pad; hi += pad;
  const x0 = opts.x ? opts.x.lo : 0, x1 = opts.x ? opts.x.hi : Math.max(1, n - 1);
  const px = (i, len) => L + (W - L - R) * (len > 1 ? i / (len - 1) : 0.5);
  const py = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));

  function draw(mark) {
    g.clearRect(0, 0, W, H);
    g.fillStyle = SURFACE;
    g.fillRect(0, 0, W, H);
    g.strokeStyle = GRID;
    g.fillStyle = INK2;
    g.lineWidth = 1;
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (const t of ticks(lo, hi)) {
      const y = Math.round(py(t)) + 0.5;
      g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke();
      g.fillText(fmt(t), L - 6, y);
    }
    g.textAlign = "center";
    g.textBaseline = "top";
    for (const t of ticks(x0, x1, 6)) {
      const x = L + (W - L - R) * (t - x0) / (x1 - x0);
      g.fillText(fmt(t), x, H - B + 6);
    }
    g.fillText(opts.x && opts.x.label ? opts.x.label : "index", (L + W - R) / 2, H - 14);
    g.strokeStyle = AXIS;
    g.beginPath(); g.moveTo(L, H - B + 0.5); g.lineTo(W - R, H - B + 0.5); g.stroke();
    shown.forEach((s, k) => {
      g.strokeStyle = SERIES[k];
      g.lineWidth = 2;
      g.lineJoin = "round";
      g.beginPath();
      let pen = false;
      const stride = Math.max(1, Math.floor(s.y.length / (4 * W)));
      for (let i = 0; i < s.y.length; i += stride) {
        const v = s.y[i];
        if (!Number.isFinite(v)) { pen = false; continue; }
        const x = px(i, s.y.length), y = py(v);
        if (pen) g.lineTo(x, y); else g.moveTo(x, y);
        pen = true;
      }
      g.stroke();
      if (s.y.length <= 40) {
        g.fillStyle = SERIES[k];
        for (let i = 0; i < s.y.length; i += 1) {
          if (!Number.isFinite(s.y[i])) continue;
          g.beginPath(); g.arc(px(i, s.y.length), py(s.y[i]), 3, 0, 2 * Math.PI); g.fill();
        }
      }
    });
    if (mark !== undefined) {
      g.strokeStyle = AXIS;
      g.lineWidth = 1;
      const x = Math.round(L + (W - L - R) * mark) + 0.5;
      g.beginPath(); g.moveTo(x, T); g.lineTo(x, H - B); g.stroke();
      shown.forEach((s, k) => {
        const i = Math.round(mark * (s.y.length - 1));
        if (!Number.isFinite(s.y[i])) return;
        g.fillStyle = SERIES[k];
        g.strokeStyle = SURFACE;
        g.lineWidth = 2;
        g.beginPath(); g.arc(px(i, s.y.length), py(s.y[i]), 4, 0, 2 * Math.PI); g.fill(); g.stroke();
      });
    }
  }
  draw();
  c.addEventListener("mousemove", (e) => {
    const b = c.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - b.left - L) / (W - L - R)));
    draw(frac);
    const xv = x0 + frac * (x1 - x0);
    const lines = [{ text: `${opts.x && opts.x.label ? opts.x.label : "index"} ${opts.x ? fmt(xv) : Math.round(xv)}` }];
    shown.forEach((s, k) => {
      const i = Math.round(frac * (s.y.length - 1));
      lines.push({ color: SERIES[k], text: `${shown.length > 1 ? s.name + " " : ""}${fmt(s.y[i])}` });
    });
    showTip(tip, f, e.clientX - b.left, e.clientY - b.top + c.offsetTop, lines);
  });
  c.addEventListener("mouseleave", () => { tip.hidden = true; draw(); });
  if (series.length > shown.length) {
    f.append(el("div", "note", `${series.length - shown.length} more series not drawn; the table has them`));
  }
  return f;
}

function paint(ctx, data, offset, w, h, lo, hi, lut) {
  const img = ctx.createImageData(w, h), span = hi > lo ? hi - lo : 1;
  for (let i = 0; i < w * h; i += 1) {
    const v = data[offset + i];
    if (!Number.isFinite(v)) {
      img.data[4 * i] = 110; img.data[4 * i + 1] = 30; img.data[4 * i + 2] = 30; img.data[4 * i + 3] = 255;
      continue;
    }
    const k = 3 * Math.max(0, Math.min(255, Math.round(255 * (v - lo) / span)));
    img.data[4 * i] = lut[k]; img.data[4 * i + 1] = lut[k + 1]; img.data[4 * i + 2] = lut[k + 2];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function scaleFor(w, h, most = 420) {
  const s = Math.min(most / w, most / h);
  return s >= 1 ? Math.max(1, Math.floor(s)) : s;
}

function colourBar(parent, lo, hi, lut) {
  const bar = el("div", "bar");
  const strip = el("canvas");
  strip.width = 256; strip.height = 1;
  const g = strip.getContext("2d"), img = g.createImageData(256, 1);
  for (let i = 0; i < 256; i += 1) {
    img.data[4 * i] = lut[3 * i]; img.data[4 * i + 1] = lut[3 * i + 1]; img.data[4 * i + 2] = lut[3 * i + 2];
    img.data[4 * i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  bar.append(el("span", "", fmt(lo)), strip, el("span", "", fmt(hi)));
  parent.append(bar);
}

// One 2-D array as a picture. Signed data gets two hues about zero.
// opts.x / opts.y = {name, lo, hi} name the axes of a sampled field.
export function heatmap(parent, data, h, w, opts = {}) {
  const { f, tip } = figure(parent);
  const r = range(data);
  // two hues only when both signs carry weight: a picture in 0..1 with a
  // little undershoot is still a picture of magnitudes
  const signed = r.lo < 0 && r.hi > 0 &&
                 Math.min(-r.lo, r.hi) > 0.25 * Math.max(-r.lo, r.hi);
  let mode = opts.mode || (signed ? "div" : "seq");
  let lo = r.lo, hi = r.hi;
  if (mode === "div") { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
  const s = scaleFor(w, h), cw = Math.round(w * s), ch = Math.round(h * s);
  const c = el("canvas", "px");
  c.width = w; c.height = h;
  c.style.width = `${cw}px`; c.style.height = `${ch}px`;
  f.append(c);
  const g = c.getContext("2d");
  const holder = el("div");
  f.append(holder);
  function draw() {
    paint(g, data, 0, w, h, lo, hi, LUT[mode]);
    holder.replaceChildren();
    colourBar(holder, lo, hi, LUT[mode]);
  }
  draw();
  // the window: which values the darkest and the lightest colour stand for
  const win = el("div", "window");
  const slider = (label, at) => {
    const s = el("input");
    s.type = "range"; s.min = 0; s.max = 1000; s.value = at;
    s.setAttribute("aria-label", label);
    const out = el("span", "", "");
    win.append(el("span", "", label), s, out);
    return { s, out };
  };
  const low = slider("darkest at", 0), high = slider("lightest at", 1000);
  const rewindow = () => {
    const full = { lo: r.lo, hi: r.hi };
    if (mode === "div") { const m = Math.max(Math.abs(r.lo), Math.abs(r.hi)); full.lo = -m; full.hi = m; }
    const a = Number(low.s.value) / 1000, b = Math.max(Number(high.s.value) / 1000, a + 0.001);
    lo = full.lo + a * (full.hi - full.lo);
    hi = full.lo + b * (full.hi - full.lo);
    low.out.textContent = fmt(lo);
    high.out.textContent = fmt(hi);
    draw();
  };
  low.s.addEventListener("input", rewindow);
  high.s.addEventListener("input", rewindow);
  low.out.textContent = fmt(lo);
  high.out.textContent = fmt(hi);
  if (r.bad) f.append(el("div", "note", `${r.bad} values are not numbers (drawn dark red)`));
  const pick = el("div", "views");
  for (const [m, label] of [["seq", "one hue"], ["div", "signed"], ["gray", "grey"]]) {
    const b = el("button", m === mode ? "on" : "", label);
    b.addEventListener("click", () => {
      mode = m;
      for (const o of pick.children) o.className = o === b ? "on" : "";
      low.s.value = 0; high.s.value = 1000;
      rewindow();
    });
    pick.append(b);
  }
  f.append(pick, win);
  c.addEventListener("mousemove", (e) => {
    const b = c.getBoundingClientRect();
    const j = Math.min(w - 1, Math.max(0, Math.floor((e.clientX - b.left) / b.width * w)));
    const i = Math.min(h - 1, Math.max(0, Math.floor((e.clientY - b.top) / b.height * h)));
    let where = `[${i}, ${j}]`;
    if (opts.x && opts.y) {
      const xv = opts.x.lo + (opts.x.hi - opts.x.lo) * (w > 1 ? j / (w - 1) : 0);
      const yv = opts.y.hi - (opts.y.hi - opts.y.lo) * (h > 1 ? i / (h - 1) : 0);
      where = `${opts.x.name} ${fmt(xv)}, ${opts.y.name} ${fmt(yv)}`;
    }
    showTip(tip, f, e.clientX - b.left, e.clientY - b.top, [{ text: where }, { text: fmt(data[i * w + j]) }]);
  });
  c.addEventListener("mouseleave", () => { tip.hidden = true; });
  return f;
}

// Three arrays of one shape as red, green and blue, each clamped to 0..1.
export function rgbImage(parent, red, green, blue, h, w) {
  const { f, tip } = figure(parent);
  const s = scaleFor(w, h), c = el("canvas", s >= 1 ? "px" : "");
  c.width = w; c.height = h;
  c.style.width = `${Math.round(w * s)}px`; c.style.height = `${Math.round(h * s)}px`;
  f.append(c);
  const g = c.getContext("2d"), img = g.createImageData(w, h);
  const to8 = (v) => Math.max(0, Math.min(255, Math.round(255 * v)));
  for (let i = 0; i < w * h; i += 1) {
    img.data[4 * i] = to8(red[i]); img.data[4 * i + 1] = to8(green[i]); img.data[4 * i + 2] = to8(blue[i]);
    img.data[4 * i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  c.addEventListener("mousemove", (e) => {
    const b = c.getBoundingClientRect();
    const j = Math.min(w - 1, Math.max(0, Math.floor((e.clientX - b.left) / b.width * w)));
    const i = Math.min(h - 1, Math.max(0, Math.floor((e.clientY - b.top) / b.height * h)));
    const k = i * w + j;
    showTip(tip, f, e.clientX - b.left, e.clientY - b.top,
            [{ text: `[${i}, ${j}]` }, { text: `r ${fmt(red[k])}  g ${fmt(green[k])}  b ${fmt(blue[k])}` }]);
  });
  c.addEventListener("mouseleave", () => { tip.hidden = true; });
  return f;
}

// A 3-D array as three cuts through it, one slider each.
export function cuts(parent, data, shape) {
  const [a, b, c3] = shape;
  const { f } = figure(parent);
  const r = range(data), signed = r.lo < 0 && r.hi > 0;
  let lo = r.lo, hi = r.hi;
  if (signed) { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
  const lut = signed ? LUT.div : LUT.seq;
  const row = el("div", "cuts");
  f.append(row);
  const at = (i, j, k) => data[(i * b + j) * c3 + k];
  const planes = [
    { name: "first index", n: a, h: b, w: c3, get: (p, y, x) => at(p, y, x) },
    { name: "second index", n: b, h: a, w: c3, get: (p, y, x) => at(y, p, x) },
    { name: "third index", n: c3, h: a, w: b, get: (p, y, x) => at(y, x, p) },
  ];
  for (const pl of planes) {
    const box = el("figure");
    const s = scaleFor(pl.w, pl.h, 240), cv = el("canvas", "px");
    cv.width = pl.w; cv.height = pl.h;
    cv.style.width = `${Math.round(pl.w * s)}px`; cv.style.height = `${Math.round(pl.h * s)}px`;
    const g = cv.getContext("2d"), buf = new Float64Array(pl.w * pl.h);
    const cap = el("figcaption");
    const slider = el("input");
    slider.type = "range"; slider.min = 0; slider.max = pl.n - 1; slider.value = Math.floor(pl.n / 2);
    slider.setAttribute("aria-label", `${pl.name}: which cut`);
    const draw = () => {
      const p = Number(slider.value);
      for (let y = 0; y < pl.h; y += 1) for (let x = 0; x < pl.w; x += 1) buf[y * pl.w + x] = pl.get(p, y, x);
      paint(g, buf, 0, pl.w, pl.h, lo, hi, lut);
      cap.textContent = `${pl.name} = ${p} of 0..${pl.n - 1}`;
    };
    slider.addEventListener("input", draw);
    draw();
    box.append(cv, slider, cap);
    row.append(box);
  }
  colourBar(f, lo, hi, lut);
  return f;
}

// How the numbers are spread: 30 bins.
export function histogram(parent, data) {
  const { f, tip } = figure(parent);
  const W = 560, H = 220, L = 56, R = 14, T = 10, B = 30, bins = 30;
  const { c, g } = canvas(f, W, H);
  const r = range(data), counts = new Array(bins).fill(0), span = r.hi > r.lo ? r.hi - r.lo : 1;
  for (let i = 0; i < data.length; i += 1) {
    if (!Number.isFinite(data[i])) continue;
    counts[Math.min(bins - 1, Math.floor((data[i] - r.lo) / span * bins))] += 1;
  }
  const top = Math.max(1, ...counts), bw = (W - L - R) / bins;
  function draw(hot) {
    g.fillStyle = SURFACE; g.fillRect(0, 0, W, H);
    g.strokeStyle = GRID; g.fillStyle = INK2; g.lineWidth = 1;
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const t of ticks(0, top, 4)) {
      const y = Math.round(T + (H - T - B) * (1 - t / top)) + 0.5;
      g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke();
      g.fillText(fmt(t), L - 6, y);
    }
    g.textAlign = "center"; g.textBaseline = "top";
    for (const t of ticks(r.lo, r.hi, 6)) g.fillText(fmt(t), L + (W - L - R) * (t - r.lo) / span, H - B + 6);
    counts.forEach((n, k) => {
      const hgt = (H - T - B) * n / top;
      g.fillStyle = k === hot ? "#6aabf1" : SERIES[0];
      g.beginPath();
      g.roundRect(L + k * bw + 1, H - B - hgt, bw - 2, hgt, [Math.min(4, hgt), Math.min(4, hgt), 0, 0]);
      g.fill();
    });
    g.strokeStyle = AXIS;
    g.beginPath(); g.moveTo(L, H - B + 0.5); g.lineTo(W - R, H - B + 0.5); g.stroke();
  }
  draw(-1);
  c.addEventListener("mousemove", (e) => {
    const b = c.getBoundingClientRect();
    const k = Math.max(0, Math.min(bins - 1, Math.floor((e.clientX - b.left - L) / bw)));
    draw(k);
    showTip(tip, f, e.clientX - b.left, e.clientY - b.top,
            [{ text: `${fmt(r.lo + k * span / bins)} to ${fmt(r.lo + (k + 1) * span / bins)}` },
             { text: `${counts[k]} of ${data.length}` }]);
  });
  c.addEventListener("mouseleave", () => { tip.hidden = true; draw(-1); });
  if (r.bad) f.append(el("div", "note", `${r.bad} values are not numbers and are left out`));
  return f;
}

// Points: y against x, equal lengths. opts.join draws them as a path.
export function scatter(parent, x, y, opts = {}) {
  const { f, tip } = figure(parent);
  const W = 420, H = 380, L = 56, R = 14, T = 10, B = 34;
  const { c, g } = canvas(f, W, H);
  const rx = range(x), ry = range(y), n = Math.min(x.length, y.length);
  const sx = rx.hi > rx.lo ? rx.hi - rx.lo : 1, sy = ry.hi > ry.lo ? ry.hi - ry.lo : 1;
  const px = (v) => L + (W - L - R) * (0.04 + 0.92 * (v - rx.lo) / sx);
  const py = (v) => T + (H - T - B) * (1 - (0.04 + 0.92 * (v - ry.lo) / sy));
  function draw(hot) {
    g.fillStyle = SURFACE; g.fillRect(0, 0, W, H);
    g.strokeStyle = GRID; g.fillStyle = INK2; g.lineWidth = 1;
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const t of ticks(ry.lo, ry.hi)) {
      const yy = Math.round(py(t)) + 0.5;
      g.beginPath(); g.moveTo(L, yy); g.lineTo(W - R, yy); g.stroke();
      g.fillText(fmt(t), L - 6, yy);
    }
    g.textAlign = "center"; g.textBaseline = "top";
    for (const t of ticks(rx.lo, rx.hi)) g.fillText(fmt(t), px(t), H - B + 6);
    g.fillText(`${opts.xlabel || "x"}  (across)   ${opts.ylabel || "y"}  (up)`, (L + W - R) / 2, H - 14);
    if (opts.join) {
      g.strokeStyle = SERIES[0]; g.lineWidth = 2; g.lineJoin = "round";
      g.beginPath();
      for (let i = 0; i < n; i += 1) { if (i) g.lineTo(px(x[i]), py(y[i])); else g.moveTo(px(x[i]), py(y[i])); }
      g.stroke();
    }
    const rad = n > 2000 ? 1.5 : n > 300 ? 2.5 : 4;
    g.fillStyle = SERIES[0];
    for (let i = 0; i < n; i += 1) {
      if (opts.join && n > 60) break;
      g.beginPath(); g.arc(px(x[i]), py(y[i]), rad, 0, 2 * Math.PI); g.fill();
    }
    if (hot >= 0) {
      g.strokeStyle = INK; g.lineWidth = 2;
      g.beginPath(); g.arc(px(x[hot]), py(y[hot]), rad + 3, 0, 2 * Math.PI); g.stroke();
    }
  }
  draw(-1);
  c.addEventListener("mousemove", (e) => {
    const b = c.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
    let best = -1, bd = 400;
    for (let i = 0; i < n; i += 1) {
      const d = (px(x[i]) - mx) ** 2 + (py(y[i]) - my) ** 2;
      if (d < bd) { bd = d; best = i; }
    }
    draw(best);
    if (best < 0) { tip.hidden = true; return; }
    showTip(tip, f, mx, my, [{ text: `point ${best}` }, { text: `${fmt(x[best])}, ${fmt(y[best])}` }]);
  });
  c.addEventListener("mouseleave", () => { tip.hidden = true; draw(-1); });
  return f;
}

// The numbers themselves: every view has this one beside it.
export function numbers(parent, data, shape) {
  const f = el("div", "fig");
  parent.append(f);
  const most = 400;
  const t = el("table", "nums");
  if (shape.length === 2 && shape[1] <= 12) {
    const [rows, cols] = shape;
    for (let i = 0; i < Math.min(rows, Math.floor(most / cols)); i += 1) {
      const tr = el("tr");
      tr.append(el("th", "", String(i)));
      for (let j = 0; j < cols; j += 1) tr.append(el("td", "", fmt(data[i * cols + j])));
      t.append(tr);
    }
  } else {
    const per = 8;
    for (let i = 0; i < Math.min(data.length, most); i += per) {
      const tr = el("tr");
      tr.append(el("th", "", String(i)));
      for (let j = i; j < Math.min(i + per, data.length, most); j += 1) tr.append(el("td", "", fmt(data[j])));
      t.append(tr);
    }
  }
  f.append(t);
  const r = range(data);
  f.append(el("div", "note",
              `${data.length} numbers${data.length > most ? `, the first ${most} shown` : ""}; least ${fmt(r.lo)}, greatest ${fmt(r.hi)}`));
  return f;
}

// The views a result of this shape can take, the first being the default.
export function viewsFor(shape, numel) {
  if (numel <= 1) return ["number"];
  const d = shape.filter((n) => n > 1);
  if (d.length === 1) return numel <= 6 ? ["numbers", "line"] : ["line", "histogram", "numbers"];
  if (d.length === 2) {
    const [rows, cols] = d;
    if (cols <= 4 && rows >= 6) return cols === 2 ? ["path", "lines", "numbers"] : ["lines", "numbers"];
    if (rows <= 4 && cols >= 6) return ["lines", "picture", "numbers"];
    if (rows >= 6 && cols >= 6) return ["picture", "histogram", "numbers"];
    return ["numbers", "picture"];
  }
  if (d.length === 3) {
    if (d[2] === 3 && d[0] >= 6 && d[1] >= 6) return ["colour picture", "cuts", "histogram", "numbers"];
    return ["cuts", "histogram", "numbers"];
  }
  return ["histogram", "numbers"];
}

// Draw `data` (of `shape`) into `parent` as the named view.
export function drawView(parent, view, data, shape, name, extra = {}) {
  const d = shape.filter((n) => n > 1);
  if (view === "number") {
    const f = el("div", "fig");
    f.append(el("div", "hero", fmt(data[0])));
    parent.append(f);
    return f;
  }
  if (view === "line") return lineChart(parent, [{ name, y: data }], extra);
  if (view === "histogram") return histogram(parent, data);
  if (view === "numbers") return numbers(parent, data, d.length === 2 ? d : [data.length]);
  if (view === "picture") return heatmap(parent, data, d[0], d[1], extra);
  if (view === "cuts") return cuts(parent, data, d);
  if (view === "lines") {
    // the short side is the series, the long side runs along x
    const [rows, cols] = d, byCol = cols <= rows;
    const k = byCol ? cols : rows, len = byCol ? rows : cols, series = [];
    for (let s = 0; s < k; s += 1) {
      const y = new Float64Array(len);
      for (let i = 0; i < len; i += 1) y[i] = byCol ? data[i * cols + s] : data[s * cols + i];
      series.push({ name: `${name}[${byCol ? ":, " : ""}${s}${byCol ? "" : ", :"}]`, y });
    }
    return lineChart(parent, series, extra);
  }
  if (view === "path") {
    const rows = d[0], x = new Float64Array(rows), y = new Float64Array(rows);
    for (let i = 0; i < rows; i += 1) { x[i] = data[2 * i]; y[i] = data[2 * i + 1]; }
    return scatter(parent, x, y, { join: true, xlabel: `${name}[:, 0]`, ylabel: `${name}[:, 1]` });
  }
  if (view === "colour picture") {
    const [h, w] = d, n = h * w, ch = [0, 1, 2].map(() => new Float64Array(n));
    for (let i = 0; i < n; i += 1) for (let c = 0; c < 3; c += 1) ch[c][i] = data[3 * i + c];
    return rgbImage(parent, ch[0], ch[1], ch[2], h, w);
  }
  return numbers(parent, data, [data.length]);
}
