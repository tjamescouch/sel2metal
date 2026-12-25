// A REPL session, with no page in it: what has been entered so far, and for
// a new entry the program to run and the names to show. Nothing here runs a
// program or touches a document, so Node can check it (web/check.mjs).
//
// An entry is sel text. Its definitions join the session; a name defined
// again replaces the entry that defined it before. A line that is only an
// expression is given a name, ans1, ans2, ... A line starting with a colon
// is a command for the page:
//
//   :plot u(x) ; x=0..1            a function along a line, 200 points
//   :plot f(x, y) ; x=-1..1, y=-1..1   a function over a square, 96 by 96
//   :plot a, b, c                  results already in the session, overlaid
//   :scatter xs, ys                one result against another
//   :hist a                        how a result's numbers are spread
//   :rgb r, g, b                   three arrays of one shape as a picture
//   :load name   :backend cpu|gpu   :show   :reset   :clear   :help

const NAME = "[\\p{L}_][\\p{L}\\p{N}_']*";
const VALUE_DEF = new RegExp(`^(${NAME})\\s*(\\[[^\\]]*\\])?\\s*=(?!=)`, "u");
const FUNCTION_DEF = new RegExp(`^(${NAME})\\s*\\(([^()]*)\\)\\s*=(?!=)`, "u");
const DIRECTIVE = new RegExp(`^(${NAME})\\s+(via|start|seeds|disc)\\b`, "u");

// What the top-level lines of `text` define: {values, functions}. A line
// that starts with a space belongs to the definition above it (a `where`).
export function definitions(text) {
  const values = [], functions = [];
  for (const line of text.split("\n")) {
    if (!line || /^\s/.test(line) || line.startsWith("--")) continue;
    const f = FUNCTION_DEF.exec(line);
    if (f) {
      if (!functions.includes(f[1])) functions.push(f[1]);
      continue;
    }
    const v = VALUE_DEF.exec(line);
    if (v && !values.includes(v[1])) values.push(v[1]);
  }
  return { values, functions };
}

// The selections of `text` whose one unknown is a function of one variable,
// with the range it is integrated over: what there is to draw of them.
// [{selection, unknown, variable, lo, hi}]. The module returns such an
// unknown as coefficients, so the page offers to sample it instead.
export function functionUnknowns(text) {
  const out = [];
  const head = new RegExp(`^(${NAME})\\s*=\\s*@[+-]?\\[\\s*(${NAME})\\s*:\\s*R\\s*->\\s*R\\s*\\]`, "u");
  const integral = new RegExp(`int\\[\\s*(${NAME})\\s*:\\s*([^\\]]+?)\\.\\.([^\\]]+?)\\s*\\]`, "u");
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i += 1) {
    const h = head.exec(lines[i]);
    if (!h) continue;
    let block = lines[i];
    for (let j = i + 1; j < lines.length && /^\s+\S/.test(lines[j]); j += 1) block += "\n" + lines[j];
    const m = integral.exec(block);
    if (m) out.push({ selection: h[1], unknown: h[2], variable: m[1], lo: m[2].trim(), hi: m[3].trim() });
  }
  return out;
}

// Is this one line an expression and nothing else?
function isBareExpression(text) {
  const t = text.trim();
  if (!t || t.includes("\n") || t.startsWith("--")) return false;
  return !VALUE_DEF.test(t) && !FUNCTION_DEF.test(t) && !DIRECTIVE.test(t);
}

function parseRange(s) {
  const m = new RegExp(`^\\s*(${NAME})\\s*=\\s*(.+?)\\.\\.(.+?)\\s*$`, "u").exec(s);
  if (!m) return null;
  return { name: m[1], lo: m[2].trim(), hi: m[3].trim() };
}

function splitList(s) {
  return s.split(",").map((x) => x.trim()).filter(Boolean);
}

export class Session {
  constructor() {
    this.entries = [];        // {id, text, values, functions}
    this.preamble = "";       // an example's data, as sel
    this.bound = [];          // the names it defines
    this.nextId = 1;
    this.nextAns = 1;
    this.nextPlot = 1;
  }

  // What the solver is given: the data bound for an example, then the entries.
  source() {
    if (!this.preamble) return this.listing();
    // a name an entry defines is the entry's: the bound one gives way to it
    const mine = new Set();
    for (const e of this.entries) for (const n of [...e.values, ...e.functions]) mine.add(n);
    const kept = this.preamble.split(/\n(?=\S)/).filter((d) => !mine.has((/^(\w+)\s*=/.exec(d) || [])[1]));
    return kept.join("\n").replace(/\n*$/, "\n") + this.listing();
  }
  // The entries alone, as they were typed.
  listing() {
    return this.entries.map((e) => e.text.replace(/\s+$/, "")).join("\n") + "\n";
  }
  // sel that stands before every entry and is not shown: an example's data
  bind(text, names) {
    this.preamble = text;
    this.bound = names;
  }

  names() {
    const out = [];
    for (const e of this.entries) for (const n of e.values) if (!out.includes(n)) out.push(n);
    return out;
  }

  reset() {
    this.preamble = "";
    this.bound = [];
    this.entries = [];
  }

  // Take `text` into the session. Returns what the page does next:
  //   {kind: "run", id, source, targets, replaced, view}
  //   {kind: "command", name, args}       for :load, :show, :reset, ...
  //   {kind: "error", message}
  // A run is provisional: call drop(id) if the program fails, so that a
  // broken entry does not poison every later one.
  enter(text) {
    const t = text.replace(/\r/g, "");
    if (!t.trim()) return { kind: "error", message: "nothing entered" };
    if (t.trim().startsWith(":")) return this.command(t.trim());
    let body = t;
    if (isBareExpression(t)) body = `ans${this.nextAns++} = ${t.trim()}`;
    const defs = definitions(body);
    if (defs.values.length === 0 && defs.functions.length === 0) {
      // a directive alone (f via newton): it re-runs the name it speaks of
      const d = DIRECTIVE.exec(body.trim());
      if (!d) return { kind: "error", message: "that is neither a definition nor an expression" };
      return this.add(body, { values: [], functions: [] }, [d[1]], null);
    }
    return this.add(body, defs, defs.values, null);
  }

  // `shown` is what the page echoes, when that is not the sel itself
  add(body, defs, targets, view, shown) {
    const mine = new Set([...defs.values, ...defs.functions]);
    const replaced = [];
    this.entries = this.entries.filter((e) => {
      const hit = [...e.values, ...e.functions].some((n) => mine.has(n));
      if (hit) replaced.push(e.id);
      return !hit;
    });
    const id = this.nextId++;
    this.entries.push({ id, text: body, values: defs.values, functions: defs.functions });
    return { kind: "run", id, source: this.source(), targets, replaced, view, text: shown || body };
  }

  // A whole program, one entry for each of its definitions, so that a
  // later line can rebind one constant and leave the rest standing.
  addProgram(text) {
    const chunks = [];
    for (const line of text.replace(/\r/g, "").split("\n")) {
      if (chunks.length && (!line.trim() || /^\s/.test(line))) chunks[chunks.length - 1] += "\n" + line;
      else chunks.push(line);
    }
    // the lines of a recurrence (its base case, its general equation) define
    // one name between them and stay together
    const merged = [];
    for (const c of chunks) {
      if (!c.trim()) continue;
      const d = definitions(c), names = [...d.values, ...d.functions];
      const home = names.length && merged.find((m) => names.every((n) => m.names.includes(n)));
      if (home) home.text += "\n" + c;
      else merged.push({ text: c, names });
    }
    return merged.map((m) => this.add(m.text, definitions(m.text), [], null).id);
  }

  drop(id) {
    this.entries = this.entries.filter((e) => e.id !== id);
  }

  command(line) {
    const m = /^:(\w+)\s*(.*)$/s.exec(line);
    if (!m) return { kind: "error", message: "a command is a colon and a word, like :help" };
    const [, name, rest] = m;
    if (name === "plot") return this.plot(rest);
    if (name === "scatter" || name === "hist" || name === "rgb") {
      const names = splitList(rest);
      const need = { scatter: 2, hist: 1, rgb: 3 }[name];
      if (names.length !== need) {
        return { kind: "error", message: `:${name} takes ${need} name${need > 1 ? "s" : ""}` };
      }
      const unknown = names.filter((n) => !this.names().includes(n));
      if (unknown.length) return { kind: "error", message: `not in the session: ${unknown.join(", ")}` };
      return { kind: "run", id: 0, source: this.source(), targets: names, replaced: [],
               view: { type: name, names }, text: line };
    }
    return { kind: "command", name, args: rest.trim() };
  }

  // :plot expr ; x=a..b [, y=c..d]   or   :plot name, name, ...
  plot(rest) {
    const [expr, ranges] = rest.split(";").map((x) => x.trim());
    if (!expr) return { kind: "error", message: ":plot what? For example  :plot sin(x) ; x=0..6.28" };
    if (!ranges) {
      const names = splitList(expr);
      const unknown = names.filter((n) => !this.names().includes(n));
      if (unknown.length) {
        return { kind: "error",
                 message: `not in the session: ${unknown.join(", ")}. To plot an expression give a range:  :plot ${expr} ; x=0..1` };
      }
      return { kind: "run", id: 0, source: this.source(), targets: names, replaced: [],
               view: { type: "overlay", names }, text: `:plot ${rest}` };
    }
    const rs = splitList(ranges).map(parseRange);
    if (rs.some((r) => !r) || rs.length < 1 || rs.length > 2) {
      return { kind: "error", message: "a range is  x=0..1  and there are one or two of them" };
    }
    const k = this.nextPlot++;
    const name = `plot${k}`;
    let body;
    if (rs.length === 1) {
      const [x] = rs;
      const n = 200;
      // the name of the range is bound to the sample point by a where
      // the ends of the range are values too, so the axis can show numbers
      body = `${name}[k_: 0..${n}] = (${expr})\n  where ${x.name} = (${x.lo}) + ((${x.hi}) - (${x.lo})) k_ / ${n}\n` +
             `${name}_from = ${x.lo}\n${name}_to = ${x.hi}`;
      const defs = { values: [name, `${name}_from`, `${name}_to`], functions: [] };
      return this.add(body, defs, [name, `${name}_from`, `${name}_to`],
                      { type: "curve", name, label: expr, x: { name: x.name, lo: x.lo, hi: x.hi, n } },
                      `:plot ${rest.trim()}`);
    }
    const [x, y] = rs;
    const n = 95;
    body = `${name}[j_: 0..${n}, i_: 0..${n}] = (${expr})\n` +
           `  where ${x.name} = (${x.lo}) + ((${x.hi}) - (${x.lo})) i_ / ${n}\n` +
           `        ${y.name} = (${y.lo}) + ((${y.hi}) - (${y.lo})) (${n} - j_) / ${n}`;
    return this.add(body, { values: [name], functions: [] }, [name],
                    { type: "field", name, label: expr, x: { name: x.name, lo: x.lo, hi: x.hi },
                      y: { name: y.name, lo: y.lo, hi: y.hi } }, `:plot ${rest.trim()}`);
  }
}

export const HELP = `Type sel and press Enter. Shift+Enter starts a new line.

  x = [1.0, 4.0, 9.0]              a value: it is shown, and stays in the session
  f = @[w: R] (w - 3)^2            a selection: it is solved here, in this tab
  sqrt(2.0)                        an expression alone gets a name, ans1

  :plot sin(3 x) / x ; x=0.1..10   a curve
  :plot sin(x) cos(y) ; x=-3..3, y=-3..3     a field
  :plot a, b                       results in the session, overlaid
  :scatter xs, ys      :hist a      :rgb r, g, b
  :load <example>      one of the examples in the menu
  :backend cpu | gpu   float64 in WebAssembly, or float32 on this GPU
  :show                the session's program so far
  :reset               forget every definition      :clear   clear the page

A picture, a layer at a time (sellab's figure language):
  :panel title ; x label ; y label ; xlim=0..4, equal
  :add curve f(x) ; x=0..1 ; dashed, as a name
  :add image g(x, y) ; x=-1..1, y=-1..1 ; cmap=magma, bar
  :add lines g(x, y) ; x=-1..1, y=-1..1 ; levels=12
  :add path [cos(s), sin(s)] ; s=0..2*pi     :add points P ; size=40
  :add fill, :add bars, :add stream [u, v] ; x=.., y=..
  :add surface h(x, y) ; x=-1..1, y=-1..1     a panel with depth: drag to turn it
  :add follow fit a=0..4 (9) plot expr    fit solved at each a, expr read at each
  :data W=fit.layer0.W        a solved unknown, as a name the layers can read
  :figure                     draw what has been added
`;
