// sellab's figure language, for the browser: a picture built a layer at a
// time.
//
//   :panel the harmonic well ; x ; energy ; ylim=0..4
//   :add curve Vh(x) ; x=-4..4 ; dashed
//   :add curve u0(x) + 0.5 ; x=-4..4 ; as ground state
//   :figure
//
// This file is the reading of it, with no drawing and no document: each
// layer becomes sel definitions to sample (the module evaluates them), and
// afterwards the numbers come back as layers for figure.mjs to draw.

export const KINDS = ["curve", "fill", "path", "points", "bars", "image", "lines", "stream", "arrows"];
// sellab draws these too; the page does not yet
export const LATER = ["surface", "floor", "zero", "levels", "fixed"];
const FLAGS = new Set(["dashed", "bar", "plain", "each", "logx", "logy", "equal", "bare", "down", "log", "path"]);
const NUMBERS = new Set(["size", "width", "density", "base", "zoom", "n", "levels"]);
const WORDS = new Set(["cmap", "color", "origin", "aspect", "smooth"]);
const RANGES = new Set(["xlim", "ylim", "range"]);
const NAME = "[A-Za-z_][A-Za-z0-9_]*";

// split at `sep` where no bracket is open
function outside(text, sep) {
  const out = [];
  let depth = 0, cur = "";
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if ("([{".includes(ch)) depth += 1;
    else if (")]}".includes(ch)) depth -= 1;
    if (depth === 0 && text.startsWith(sep, i)) { out.push(cur.trim()); cur = ""; i += sep.length - 1; }
    else cur += ch;
  }
  out.push(cur.trim());
  return out;
}

function range(text) {
  const ends = outside(text, "..");
  if (ends.length !== 2 || !ends[0] || !ends[1]) throw new Error(`'${text}' is not a range: write a..b`);
  return { lo: ends[0], hi: ends[1] };
}

// (domains, options, label) from the fields after the expression
function options(parts) {
  const doms = [], opts = {};
  let label = "";
  for (let part of parts) {
    const m = /(?:^|,)\s*as\s+(.+)$/.exec(part);      // a label runs to the end of its field
    if (m) { label = m[1].trim(); part = part.slice(0, m.index); }
    for (const bit of outside(part, ",")) {
      if (!bit) continue;
      const eq = bit.indexOf("=");
      const word = (eq < 0 ? bit : bit.slice(0, eq)).trim(), val = eq < 0 ? "" : bit.slice(eq + 1).trim();
      if (eq < 0) {
        if (!FLAGS.has(word)) throw new Error(`unknown option '${word}'`);
        opts[word] = true;
      } else if (RANGES.has(word)) opts[word] = range(val);
      else if (NUMBERS.has(word) && !val.includes("..")) opts[word] = Number(val);
      else if (WORDS.has(word)) opts[word] = val;
      else if (word === "view") opts.view = val;
      else doms.push({ name: word, ...range(val) });
    }
  }
  return { doms, opts, label };
}

// The unknowns of each selection in a program: Map name -> [unknown names]
export function unknownsOf(source) {
  const out = new Map();
  const head = new RegExp(`^(${NAME})(?:\\([^)]*\\))?\\s*=\\s*(?:@\\+?|argmin|argmax)\\s*\\[`, "u");
  for (const line of source.split("\n")) {
    const h = head.exec(line);
    if (!h) continue;
    const open = h[0].length - 1;
    let depth = 0, close = open;
    for (; close < line.length; close += 1) {
      if ("([".includes(line[close])) depth += 1;
      else if (")]".includes(line[close])) { depth -= 1; if (depth === 0) break; }
    }
    const inner = line.slice(open + 1, close);
    const names = outside(inner, ",").map((p) => new RegExp(`^(${NAME})\\s*:`, "u").exec(p)).filter(Boolean).map((m) => m[1]);
    if (names.length) out.set(h[1], names);
  }
  return out;
}

// The helpers a selection defines in its `where`: Map selection ->
// {names, lines}. sellab reads such a name from the solved selection's own
// scope; here its definitions are copied under the layer that uses it.
export function helpersOf(source) {
  const out = new Map(), lines = source.split("\n");
  const head = new RegExp(`^(${NAME})(?:\\([^)]*\\))?\\s*=\\s*(?:@\\+?|argmin|argmax)`, "u");
  for (let i = 0; i < lines.length; i += 1) {
    const h = head.exec(lines[i]);
    if (!h) continue;
    let j = i + 1, at = -1;
    const block = [];
    for (; j < lines.length && (/^\s/.test(lines[j]) || !lines[j].trim()); j += 1) {
      const w = /^(\s+)where(\s+|$)/.exec(lines[j]);
      if (at < 0 && w) {
        if (lines[j].trim() === "where") {      // the names start on the next line
          at = (lines[j + 1] || "").search(/\S/);
          if (at < 0) break;
        } else { at = w[0].length; block.push(" ".repeat(at) + lines[j].slice(at)); }
        continue;
      }
      if (at < 0 || !lines[j].trim()) continue;
      if (/^\s+st\s/.test(lines[j])) break;
      block.push(lines[j]);
    }
    if (at < 0) continue;
    const names = [];
    const text = block.map((l) => {
      const m = new RegExp(`^\\s{${at}}(${NAME})\\s*(?:\\([^)]*\\))?\\s*=`, "u").exec(l);
      if (m) names.push(m[1]);
      return l.slice(Math.min(at, l.search(/\S/))).replace(/,\s*$/, "");
    });
    if (names.length) out.set(h[1], { names, lines: text });
    i = j - 1;
  }
  return out;
}

// A figures file: "## name" and the lines that draw it. -> {name: text}
export function sections(text) {
  const out = {}, parts = text.split(/^## (\w+)[ \t]*$/m);
  for (let i = 1; i + 1 < parts.length; i += 2) out[parts[i]] = parts[i + 1].trim();
  return out;
}

// A script as entries: a directive is one line; sel takes its indented
// continuation lines with it.
export function entries(text) {
  const out = [];
  for (const line of text.replace(/\r/g, "").split("\n")) {
    if (!line.trim()) continue;
    if (/^\s/.test(line) && out.length && !out[out.length - 1].startsWith(":")) out[out.length - 1] += "\n" + line;
    else out.push(line.trimEnd());
  }
  return out;
}

export class Figure {
  // tag: a prefix no program uses, for the names of the sampled values
  constructor(tag) {
    this.tag = tag;
    this.panels = [];
    this.count = 0;
    this.defs = [];          // sel text not yet run
    this.targets = [];       // its names
    this.skipped = [];       // what the page could not draw
  }

  name() { this.count += 1; return `${this.tag}_${this.count}`; }

  define(text) {
    const n = this.name();
    this.defs.push(text(n));
    this.targets.push(n);
    return n;
  }

  // a scalar the picture needs: the end of a range
  number(expr) { return this.define((n) => `${n} = ${expr}`); }
  ends(r) { return { lo: this.number(r.lo), hi: this.number(r.hi) }; }

  // What to run for the layers added since the last call, or null.
  take() {
    if (this.targets.length === 0) return null;
    const out = { defs: this.defs, targets: this.targets };
    this.defs = [];
    this.targets = [];
    return out;
  }

  panel(arg) {
    const [title, xlabel = "", ylabel = "", ...rest] = outside(arg, ";");
    const { opts } = options(rest.filter(Boolean));
    for (const k of ["xlim", "ylim"]) if (opts[k]) opts[k] = this.ends(opts[k]);
    this.panels.push({ title, xlabel, ylabel, opts, layers: [] });
  }

  // `scope.qualify(expr, locals)` rewrites an unknown's name to the
  // selection it is read from, when two selections share the name.
  add(arg, scope = { qualify: (e) => e }) {
    const text = arg.trim(), sp = text.search(/\s/);
    const kind = sp < 0 ? text : text.slice(0, sp), rest = sp < 0 ? "" : text.slice(sp + 1);
    if (LATER.includes(kind)) {
      this.skipped.push(kind);
      return;
    }
    if (!KINDS.includes(kind)) throw new Error(`a layer is one of: ${[...KINDS, ...LATER].join(", ")}`);
    if (this.panels.length === 0) this.panel("");
    const [expr0, ...parts] = outside(rest, ";");
    const { doms, opts, label } = options(parts);
    const locals = new Set(doms.map((d) => d.name));
    const q = (e) => scope.qualify(e, locals);
    // the where of a sampled value: its own lines, then any helpers it reads
    const where = (own, e) => {
      const all = [...own, ...(scope.helpers ? scope.helpers(e, locals) : [])];
      return all.length ? `\n  where ${all.join("\n        ")}` : "";
    };
    if (opts.range) opts.range = this.ends(opts.range);
    const layer = { kind, label, opts, need: {} };
    const along = (d, index, n, log) => (log
      ? `${d.name} = (${d.lo}) * ((${d.hi}) / (${d.lo}))^(${index} / ${n - 1})`
      : `${d.name} = (${d.lo}) + ((${d.hi}) - (${d.lo})) ${index} / ${n - 1}`);
    const value = (e) => this.define((n) => `${n} = ${q(e)}${where([], e)}`);
    const line = (e, pair) => {
      const d = doms[0], n = Math.max(2, opts.n || 401);
      layer.need.x0 = this.number(d.lo);
      layer.need.x1 = this.number(d.hi);
      layer.log = !!opts.log;
      return this.define((nm) => (pair
        ? `${nm}[k_: 0..${n - 1}, d_: 0..1] = (${q(e)})[d_]${where([along(d, "k_", n, opts.log)], e)}`
        : `${nm}[k_: 0..${n - 1}] = (${q(e)})${where([along(d, "k_", n, opts.log)], e)}`));
    };
    const grid = (e, n, parts2) => {
      if (doms.length !== 2) throw new Error(`'${kind}' needs two ranges, e.g. x=0..1, y=0..1`);
      const [dx, dy] = doms;
      layer.need.x0 = this.number(dx.lo); layer.need.x1 = this.number(dx.hi);
      layer.need.y0 = this.number(dy.lo); layer.need.y1 = this.number(dy.hi);
      const own = [along(dx, "i_", n), along(dy, "j_", n)];
      return this.define((nm) => (parts2
        ? `${nm}[j_: 0..${n - 1}, i_: 0..${n - 1}, d_: 0..1] = (${q(e)})[d_]${where(own, e)}`
        : `${nm}[j_: 0..${n - 1}, i_: 0..${n - 1}] = (${q(e)})${where(own, e)}`));
    };

    if (kind === "curve" || kind === "fill") {
      if (doms.length) layer.need.y = line(expr0, false);
      else {
        const [e, at] = outside(expr0, " vs ");
        layer.need.y = value(e);
        if (at) layer.need.x = value(at);
      }
    } else if (kind === "path") {
      const vs = outside(expr0, " vs ");
      if (!doms.length && vs.length === 2) { layer.need.y = value(vs[0]); layer.need.x = value(vs[1]); }
      else layer.need.p = doms.length ? line(expr0, true) : value(expr0);
    } else if (kind === "points") {
      const [e1, keep] = outside(expr0, " where ");
      const [e2, col] = outside(e1, " colored ");
      const vs = outside(e2, " vs ");
      if (vs.length === 2) { layer.need.y = value(vs[0]); layer.need.x = value(vs[1]); }
      else layer.need.p = value(e2);
      if (col) layer.need.c = value(col);
      if (keep) layer.need.keep = value(keep);
    } else if (kind === "bars") {
      layer.need.y = value(expr0);
      if (label) { layer.names = outside(label, ","); layer.label = ""; }
    } else if (kind === "image" || kind === "lines") {
      if (doms.length) layer.need.z = grid(expr0, Math.max(2, opts.n || (kind === "lines" ? 81 : 121)), false);
      else layer.need.z = value(expr0);
    } else {                               // stream, arrows: a field of two components
      layer.kind = "arrows";
      layer.need.uv = grid(expr0, Math.max(2, opts.n || 18), true);
    }
    this.panels[this.panels.length - 1].layers.push(layer);
  }

  // layers whose numbers are already known (a sweep's), as finish() gives them
  ready(layers) {
    if (this.panels.length === 0) this.panel("");
    for (const L of layers) this.panels[this.panels.length - 1].layers.push({ ready: L });
  }

  // The panels with their numbers: `get(name)` gives {data, shape} for a
  // sampled value, or nothing if its run failed. Layers that cannot be
  // completed are dropped and named in `missing`.
  finish(get) {
    const missing = [];
    const num = (n) => { const g = n && get(n); return g && g.data.length ? g.data[0] : undefined; };
    const lim = (r) => (r && Number.isFinite(num(r.lo)) && Number.isFinite(num(r.hi)) ? [num(r.lo), num(r.hi)] : null);
    const pairs = (g) => {                 // (N, 2), or (2, N) with N > 3, as [[x...], [y...]] per path
      const { data, shape } = g;
      if (shape.length === 3 && shape[2] >= 2) {
        const out = [];
        for (let m = 0; m < shape[0]; m += 1) {
          const x = new Float64Array(shape[1]), y = new Float64Array(shape[1]);
          for (let k = 0; k < shape[1]; k += 1) { x[k] = data[(m * shape[1] + k) * shape[2]]; y[k] = data[(m * shape[1] + k) * shape[2] + 1]; }
          out.push([x, y]);
        }
        return out;
      }
      if (shape.length !== 2) return null;
      const [a, b] = shape;
      if (a === 2 && b > 3) return [[data.slice(0, b), data.slice(b, 2 * b)]];
      if (b < 2) return null;
      const x = new Float64Array(a), y = new Float64Array(a);
      for (let k = 0; k < a; k += 1) { x[k] = data[k * b]; y[k] = data[k * b + 1]; }
      return [[x, y]];
    };
    const panels = this.panels.map((p) => {
      const out = { title: p.title, xlabel: p.xlabel, ylabel: p.ylabel,
                    opts: { ...p.opts, xlim: lim(p.opts.xlim), ylim: lim(p.opts.ylim) }, layers: [] };
      for (const L of p.layers) {
        if (L.ready) { out.layers.push(L.ready); continue; }
        const got = {};
        let ok = true;
        for (const [k, n] of Object.entries(L.need)) { got[k] = get(n); if (!got[k]) ok = false; }
        if (!ok) { missing.push(L.kind + (L.label ? ` (${L.label})` : "")); continue; }
        const opts = { ...L.opts, range: lim(L.opts.range) };
        const base = { label: L.label, opts };
        const span = (n) => {
          const a = got.x0.data[0], b = got.x1.data[0];
          return Float64Array.from({ length: n }, (_, k) => (L.log ? a * (b / a) ** (k / (n - 1)) : a + (b - a) * k / (n - 1)));
        };
        if (L.kind === "curve" || L.kind === "fill") {
          const y = got.y, n = y.shape[0] || 1, cols = y.shape.length === 2 ? y.shape[1] : 1;
          const x = got.x0 ? span(n) : got.x ? got.x.data : Float64Array.from({ length: n }, (_, k) => k);
          const names = cols > 1 ? outside(L.label, ",") : [L.label];
          for (let c = 0; c < cols; c += 1) {
            out.layers.push({ ...base, kind: L.kind, x, label: names[c] || "",
                              y: cols === 1 ? y.data : Float64Array.from({ length: n }, (_, k) => y.data[k * cols + c]) });
          }
        } else if (L.kind === "path" || L.kind === "points") {
          let list = got.p ? pairs(got.p) : [[got.x.data, got.y.data]];
          if (!list) { missing.push(`${L.kind}: it needs (N, 2), [x, y], or y vs x`); continue; }
          if (L.kind === "points" && got.keep) {
            const keep = got.keep.data;
            list = list.map(([x, y]) => [x.filter((_, k) => keep[k] > 0), y.filter((_, k) => keep[k] > 0)]);
            if (got.c) got.c = { data: got.c.data.filter((_, k) => keep[k] > 0) };
          }
          list.forEach(([x, y], k) => out.layers.push({ ...base, kind: L.kind, x, y, label: k ? "" : L.label,
                                                         c: got.c ? got.c.data : null }));
        } else if (L.kind === "bars") {
          out.layers.push({ ...base, kind: "bars", y: got.y.data, names: L.names || [] });
        } else if (L.kind === "image" || L.kind === "lines") {
          const z = got.z;
          if (z.shape.length !== 2) { missing.push(`${L.kind}: it needs a matrix`); continue; }
          out.layers.push({ ...base, kind: L.kind, z: z.data, h: z.shape[0], w: z.shape[1],
                            extent: got.x0 ? [got.x0.data[0], got.x1.data[0], got.y0.data[0], got.y1.data[0]] : null });
        } else {
          const g = got.uv, n = g.shape[0];
          const u = new Float64Array(n * n), v = new Float64Array(n * n);
          for (let k = 0; k < n * n; k += 1) { u[k] = g.data[2 * k]; v[k] = g.data[2 * k + 1]; }
          out.layers.push({ ...base, kind: "arrows", u, v, h: n, w: n,
                            extent: [got.x0.data[0], got.x1.data[0], got.y0.data[0], got.y1.data[0]] });
        }
      }
      return out;
    }).filter((p) => p.layers.length);
    return { panels, missing, skipped: [...new Set(this.skipped)] };
  }
}

// Which selection an unknown's name is read from. sellab reads it from the
// answer as it stands: the selection solved last. Here a name shared by
// two selections is rewritten to the selection itself, which is its
// unknown's value when it has one unknown.
//   unknowns: Map selection -> [names];  recent: selections named in the
//   script so far, latest last
export function qualifier(unknowns, recent) {
  const owners = new Map();
  for (const [sel, names] of unknowns) for (const n of names) owners.set(n, [...(owners.get(n) || []), sel]);
  return (expr, locals = new Set()) => expr.replace(new RegExp(`(?<![A-Za-z0-9_.])${NAME}`, "gu"), (word) => {
    const who = owners.get(word);
    if (!who || who.length < 2 || locals.has(word)) return word;
    const latest = [...recent].reverse().find((s) => who.includes(s)) || who[who.length - 1];
    return unknowns.get(latest).length === 1 ? latest : word;
  });
}

// The scope a layer's expression is read in: `source` is the program as it
// stands, `recent` the selections the script has named, latest last.
export function scopeFor(source, recent) {
  const unknowns = unknownsOf(source), helpers = helpersOf(source);
  const globals = new Set();
  for (const line of source.split("\n")) {
    const m = new RegExp(`^(${NAME})\\s*(?:\\([^)]*\\)|\\[[^\\]]*\\])?\\s*=`, "u").exec(line);
    if (m) globals.add(m[1]);
  }
  const words = (e) => e.match(new RegExp(`(?<![A-Za-z0-9_.])${NAME}`, "gu")) || [];
  // an unknown's name inside one selection's helpers means that selection's
  const own = (sel, text) => {
    const mine = unknowns.get(sel) || [];
    if (mine.length !== 1) return text;
    const shared = [...unknowns].some(([s, names]) => s !== sel && names.includes(mine[0]));
    return shared ? text.replace(new RegExp(`(?<![A-Za-z0-9_.])${mine[0]}(?![A-Za-z0-9_])`, "gu"), sel) : text;
  };
  return {
    qualify: qualifier(unknowns, recent),
    helpers: (expr, locals = new Set()) => {
      const out = [], taken = new Set();
      for (const w of words(expr)) {
        if (locals.has(w) || globals.has(w)) continue;
        const owners = [...helpers].filter(([, h]) => h.names.includes(w)).map(([s]) => s);
        if (owners.length === 0) continue;
        const sel = [...recent].reverse().find((s) => owners.includes(s)) || owners[owners.length - 1];
        if (taken.has(sel)) continue;
        taken.add(sel);
        // a helper named like the layer's own variable would redefine it
        out.push(...helpers.get(sel).lines.filter((l) => !locals.has((new RegExp(`^\\s*(${NAME})\\s*=`, "u").exec(l) || [])[1]))
          .map((l) => own(sel, l)));
      }
      return out;
    },
  };
}

// Play a figure script against a session (session.mjs). The page and the
// tests differ only in `hooks`:
//   exec(source, targets) -> Promise<{ok, message, get(name) -> {data, shape}}>
//   figure({panels, missing, skipped})   a finished picture
//   note(text)                           something the reader should know
// A layer is sampled from the answer as it stands, so what has been added
// is run before a later line changes a definition; otherwise the layers of
// a figure are run together, and each selection is solved once.
export async function play(session, script, hooks, tag = "fig") {
  const got = new Map(), recent = [], wanted = new Set();
  let n = 0, fig = new Figure(`${tag}${n}`);
  const get = (name) => got.get(name);
  const flush = async () => {
    const batch = fig.take() || { defs: [], targets: [] };
    if (batch.targets.length === 0 && wanted.size === 0) return;
    const named = [...wanted];
    wanted.clear();
    const run = async (defs, targets) => {
      const r = await hooks.exec(session.source() + defs.join("\n") + "\n", [...named, ...targets]);
      if (r.ok) for (const t of targets) { const g = r.get(t); if (g) got.set(t, g); }
      return r;
    };
    const r = await run(batch.defs, batch.targets);
    if (r.ok || batch.targets.length < 2) {
      if (!r.ok) hooks.note(r.message);
      return;
    }
    // one layer in the batch is wrong: run them singly and keep the rest
    let said = false;
    for (let k = 0; k < batch.targets.length; k += 1) {
      const one = await run([batch.defs[k]], [batch.targets[k]]);
      if (!one.ok && !said) { hooks.note(one.message); said = true; }
    }
  };
  const done = async () => {
    await flush();
    const out = fig.finish(get);
    if (out.panels.length || out.missing.length || out.skipped.length) hooks.figure(out);
    n += 1;
    fig = new Figure(`${tag}${n}`);
  };
  // follow <selection> <constant> = a..b (n [log]) | [v, ...] [plot expr]:
  // the selection solved again at each value of the constant, which is left
  // at the last. Each solve starts where the program says, not from the one
  // before. Gives the values that solved and what was read at each.
  const sweep = async (head) => {
    const m = new RegExp(`^(${NAME})\\s+(${NAME})\\s*=\\s*(\\[.+?\\]|.+?\\(\\d+(?:\\s+log)?\\))(?:\\s+plot\\s+(.+))?$`, "su").exec(head.trim());
    if (!m) throw new Error("usage: follow fit a=0..4 (9) [plot expr]");
    const [, sel, name, spec, expr] = m;
    await flush();
    let vals;
    if (spec.startsWith("[")) vals = outside(spec.slice(1, -1), ",").map((v) => `(${v})`);
    else {
      const r = /^(.+?)\.\.(.+?)\s*\((\d+)(\s+log)?\)$/s.exec(spec), k = Math.max(2, Number(r[3]));
      vals = Array.from({ length: k }, (_, i) => (r[4]
        ? `(${r[1]}) * ((${r[2]}) / (${r[1]}))^(${i} / ${k - 1})`
        : `(${r[1]}) + ((${r[2]}) - (${r[1]})) * ${i} / ${k - 1}`));
    }
    recent.push(sel);
    const x = [], rows = [];
    let failed = 0, why = "";
    for (let i = 0; i < vals.length; i += 1) {
      if (hooks.stopped && hooks.stopped()) break;
      session.addProgram(`${name} = ${vals[i]}`);
      const source = session.source(), scope = scopeFor(source, recent);
      const at = `${tag}${n}_s${i}_at`, y = `${tag}${n}_s${i}_y`;
      const defs = `${at} = ${name}\n` + (expr ? `${y} = (${scope.qualify(expr)})\n` : "");
      const r = await hooks.exec(source + defs, expr ? [sel, at, y] : [sel, at]);
      const g = r.ok && r.get(sel);
      if (!r.ok || !g || g.status === "not converged") { failed += 1; why = why || r.message || `${sel} did not converge`; continue; }
      x.push(r.get(at).data[0]);
      rows.push(expr ? Array.from(r.get(y).data) : [g.objective]);
    }
    if (failed) hooks.note(`${failed} of the sweep's ${vals.length} points did not solve and are left out (${why}).`);
    return { x, rows };
  };
  for (const entry of entries(script)) {
    if (hooks.stopped && hooks.stopped()) return;
    try {
      if (entry.startsWith(":")) {
        const sp = entry.search(/\s/), cmd = sp < 0 ? entry : entry.slice(0, sp), arg = sp < 0 ? "" : entry.slice(sp + 1);
        if (cmd === ":panel") fig.panel(arg);
        else if (cmd === ":follow") await sweep(arg);
        else if (cmd === ":add" && /^follow\s/.test(arg)) {
          const [head, ...parts] = outside(arg.replace(/^follow\s+/, ""), ";");
          const { opts, label } = options(parts.filter(Boolean));
          const { x, rows } = await sweep(head);
          if (rows.length === 0) continue;
          const cols = rows[0].length, col = (c) => Float64Array.from(rows, (r) => r[c]);
          // path: the first number read against the others
          const xs = opts.path ? col(0) : Float64Array.from(x), from = opts.path ? 1 : 0;
          const names = cols - from === 1 ? [label] : outside(label, ",");
          const layers = [];
          for (let c = from; c < cols; c += 1) {
            layers.push({ kind: "curve", x: xs, y: col(c), label: names[c - from] || "", opts: { ...opts } },
                        { kind: "points", x: xs, y: col(c), c: null, label: "", opts: { ...opts, size: 18, again: true } });
          }
          fig.ready(layers);
        }
        else if (cmd === ":add") fig.add(arg, scopeFor(session.source(), recent));
        else if (cmd === ":figure") await done();
        else if (cmd !== ":dark" && cmd !== ":light") hooks.note(`${cmd} is not in the browser REPL yet: skipped.`);
      } else if (new RegExp(`^${NAME}$`, "u").test(entry.trim())) {
        // a name alone: sellab solves and shows it; here it is solved with the next layers
        recent.push(entry.trim());
        wanted.add(entry.trim());
      } else {
        await flush();
        session.addProgram(entry);
      }
    } catch (e) {
      hooks.note(`${entry.split("\n")[0]}: ${e.message}`);
    }
  }
  if (hooks.stopped && hooks.stopped()) return;
  if (fig.panels.some((p) => p.layers.length) || wanted.size) await done();
}
