// The REPL page: the only file of the REPL that touches the document.
// session.mjs decides what an entry means, worker.mjs runs it off this
// thread, plots.mjs draws.
import { Session, HELP, functionUnknowns } from "./session.mjs";
import { pretty, ascii, afterInsert } from "./pretty.mjs";
import { play, sections, defaultScript } from "./figure-script.mjs";
import { drawFigure } from "./figure.mjs";
import { bindings } from "./data.mjs";
import { drawView, viewsFor, lineChart, heatmap, histogram, scatter, rgbImage, fmt } from "./plots.mjs";

const $ = (id) => document.getElementById(id);
const log = $("log"), prompt = $("prompt"), go = $("go"), stop = $("stop");
const example = $("example"), backend = $("backend");
const hint = $("hint");
const unicodify = $("unicodify");
// sel as the page shows it: in the cheat sheet's symbols when the box is ticked
const show = (text) => (unicodify.checked ? pretty(text) : text);
const tensorList = $("tensors"), viewer = $("viewer"), viewing = $("viewing");

const session = new Session();
const tensors = new Map();      // key -> {key, name, origin, shape, data}
const history = [];
let historyAt = 0;
let examples = [];
let worker = null;
let running = null;             // the run in flight: {id, cell, ...}
let nextRun = 1;
let selected = "";
// in the box, the line between an example's program and the script that draws it
const MARK = "-- the picture, in sellab's figure language (:panel, :add, :figure)";
const figureFiles = new Map();  // url -> {name: script}
const figLines = [];            // :panel and :add lines typed since the last :figure
let sessionFiles = {};        // what the example in the session reads by name: {name: Uint8Array}
let preset = null;              // the example whose program is in the box, not yet run

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function seconds(ms) {
  const s = ms / 1000;
  return s < 10 ? `${s.toFixed(1)} s` : s < 90 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

function estimate(s) {
  if (s === undefined || s === null) return "";
  if (s < 1) return "under a second";
  if (s < 90) return `about ${Math.round(s)} s`;
  return `about ${Math.round(s / 60)} min`;
}

// The transcript keeps its last line in view, as a terminal does, unless
// the reader has scrolled up to look at something.
let following = true;
function scrollDown() {
  following = true;
  log.scrollTop = log.scrollHeight;
}
log.addEventListener("scroll", () => {
  following = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
});
const follow = () => { if (following) log.scrollTop = log.scrollHeight; };
new MutationObserver(follow).observe(log, { childList: true, subtree: true });
new ResizeObserver(follow).observe(log);

// ---- tensors: everything the session has computed, by name ----

function keep(t) {
  tensors.set(t.key, t);
  drawTensorList();
}

function drawTensorList() {
  tensorList.replaceChildren();
  if (tensors.size === 0) {
    tensorList.append(el("div", "none", "Nothing yet. Every value and every solved unknown is listed here; click one to look at it."));
    return;
  }
  for (const t of tensors.values()) {
    const b = el("button", "tensor mono" + (t.key === selected ? " on" : ""));
    b.append(el("span", "", t.key),
             el("span", "of", `${t.shape.length ? t.shape.join(" × ") : "scalar"}  ${t.origin}`));
    b.addEventListener("click", () => open(t.key));
    tensorList.append(b);
  }
}

function open(key) {
  const t = tensors.get(key);
  if (!t) return;
  selected = key;
  drawTensorList();
  viewing.textContent = `Viewer: ${t.key}`;
  viewer.replaceChildren();
  viewer.append(tensorCard(t, null));
}

// A tensor with its view switcher. `result` adds the status line of the
// selection or value it came from.
function tensorCard(t, result, preferred) {
  const card = el("div", "card");
  const h = el("h3");
  h.append(el("span", "mono", t.key),
           el("span", "of", `${t.shape.length ? t.shape.join(" × ") : "scalar"}  ${t.origin}`));
  if (result) h.append(badge(result.status));
  card.append(h);
  if (result && result.kind === "selection") {
    card.append(el("div", "facts",
      `objective ${fmt(result.objective)}, gradient ${fmt(result.grad_inf)}, ${result.iterations} iterations, ` +
      `${result.evals} evaluations, ${result.solver}, ${result.backend}`));
  }
  const views = viewsFor(t.shape, t.data.length);
  const holder = el("div");
  const pick = el("div", "views");
  const show = (v) => {
    holder.replaceChildren();
    drawView(holder, v, t.data, t.shape, t.key);
    for (const b of pick.children) b.className = b.textContent === v ? "on" : "";
  };
  if (views.length > 1) {
    for (const v of views) {
      const b = el("button", "", v);
      b.addEventListener("click", () => show(v));
      pick.append(b);
    }
    card.append(pick);
  }
  card.append(holder);
  show(preferred && views.includes(preferred) ? preferred : views[0]);
  return card;
}

const GOOD = new Set(["stationary", "eigen", "saddle", "root", "evaluated"]);
function badge(status) {
  const good = GOOD.has(status);
  const b = el("span", `badge ${good ? "good" : status === "not converged" ? "warn" : "bad"}`);
  b.textContent = `${good ? "✓" : "!"} ${status}`;
  return b;
}

// ---- running an entry ----

function startWorker() {
  worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
  worker.onmessage = onMessage;
  worker.onerror = (e) => {
    if (running) finish(running, { ok: false, refused: false, message: `the module failed: ${e.message || "see the console"}` }, [], 0);
  };
}

function setBusy(busy) {
  stop.disabled = !busy;
  // while it runs, the button under the hand is the way out
  go.classList.toggle("busy", busy);
  go.replaceChildren();
  if (busy) go.append(el("span", "spin"));
  go.append(document.createTextNode(busy ? "Stop" : "Run"));
  go.title = busy ? "End this solve (Esc)" : "";
  example.disabled = busy;
}

function run(action, opts = {}) {
  const cell = el("div", "cell");
  if (opts.title) {
    const d = el("details", "src");
    d.append(el("summary", "", opts.title), el("pre", "mono", show(action.text)));
    cell.append(d);
  } else {
    cell.append(el("pre", "src mono", show(action.text)));
  }
  if (action.replaced.length) {
    cell.append(el("div", "note", "This replaces an earlier entry that defined the same name."));
  }
  const status = el("div", "running");
  const trace = el("div");
  const results = el("div", "results");
  cell.append(status, trace, results);
  log.append(cell);
  running = { id: nextRun++, action, cell, status, trace, results, shown: new Set(), t0: performance.now(),
              expect: opts.seconds, ex: opts.ex, points: [], target: "", evals: 0, objective: null, lastTrace: 0 };
  running.timer = setInterval(() => tick(running), 200);
  tick(running);
  setBusy(true);
  worker.postMessage({ id: running.id, source: action.source, target: action.targets.join(", "),
                       backend: backend.value, files: sessionFiles });
  scrollDown();
}

function tick(r) {
  if (!r || r !== running) return;
  const parts = [];
  parts.push(r.target ? `Solving ${r.target}` : "Compiling and running");
  if (r.evals) parts.push(`${r.evals} evaluations, objective ${fmt(r.objective)}`);
  let time = seconds(performance.now() - r.t0);
  if (r.expect !== undefined) time += ` of ${estimate(r.expect)} (measured on an M3 Ultra, on the CPU)`;
  else if (r.ex && r.ex.atLeast) time += `; it took more than ${estimate(r.ex.atLeast).replace("about ", "")} when timed on an M3 Ultra`;
  if (r.expect === undefined || r.expect >= 5 || performance.now() - r.t0 > 5000) time += " · Stop or Esc ends it";
  // the spinner is made once, so that redrawing the line does not restart its turn
  if (!r.spin) { r.spin = el("span", "spin"); r.spin.setAttribute("aria-hidden", "true"); }
  r.status.replaceChildren(r.spin, el("b", "", parts.join(": ")), document.createTextNode(` · ${time}`));
}

function onMessage(e) {
  const r = running;
  if (!r || e.data.id !== r.id) return;
  if (e.data.progress) {
    const p = e.data.progress;
    if (p.done) {
      showResult(r, p.result, p.value, p.params);
      r.target = ""; r.evals = 0; r.points = [];
      r.trace.replaceChildren();
    } else {
      if (p.target !== r.target) { r.points = []; r.target = p.target; }
      r.evals = p.evals;
      r.objective = p.objective;
      if (Number.isFinite(p.objective)) r.points.push(p.objective);
      const now = performance.now();
      if (r.points.length >= 3 && now - r.lastTrace > 400) {
        r.lastTrace = now;
        r.trace.replaceChildren();
        lineChart(r.trace, [{ name: "objective", y: Float64Array.from(r.points) }],
                  { height: 140, x: { lo: 0, hi: r.evals, label: `evaluations of ${r.target}` } });
      }
    }
    tick(r);
    return;
  }
  finish(r, JSON.parse(e.data.json), e.data.arrays, e.data.ms);
}

// One finished target: a card for each of its tensors, kept for the viewer.
const SAMPLED = /^fig\d+_\w+$/;      // a figure layer's numbers: not a result to show
function showResult(r, result, value, params) {
  if (r.got) {
    r.got.set(result.name, { data: value, shape: result.shape, status: result.status, objective: result.objective, spectrum: result.spectrum,
                             params: (result.params || []).map((q, k) => ({ name: q.name, shape: q.shape, data: params[k] || new Float64Array(0) })) });
    if (SAMPLED.test(result.name)) return;
  }
  const wanted = r.action.targets.length === 0 || r.action.targets.includes(result.name);
  const made = [];
  if (result.kind === "selection" && result.params.length > 0) {
    result.params.forEach((p, k) => {
      made.push({ key: `${result.name}.${p.name}`, name: p.name, origin: `[solve ${result.name}]`,
                  shape: p.shape, data: params[k] });
    });
  } else {
    made.push({ key: result.name, name: result.name,
                origin: result.kind === "selection" ? `[solve ${result.name}]` : "[value]",
                shape: result.shape, data: value });
  }
  if (r.action.view && /^plot\d+_(from|to)$/.test(result.name)) return;   // a curve's axis ends
  for (const t of made) keep(t);
  if (!wanted || r.shown.has(result.name)) return;
  r.shown.add(result.name);
  if (r.action.view) return;              // a :plot draws its own figure at the end
  const fn = functionUnknowns(r.action.source).find((f) => f.selection === result.name);
  // in a script a selection may be solved again and again: its latest answer stands
  const mine = [];
  if (r.cards) { for (const old of r.cards.get(result.name) || []) old.remove(); r.cards.set(result.name, mine); }
  made.forEach((t, k) => {
    const card = tensorCard(t, k === 0 ? result : null);
    if (fn && result.params.length === 1) {
      // the numbers are the function's coefficients; this draws the function
      const cmd = `:plot ${fn.selection}(${fn.variable}) ; ${fn.variable}=${fn.lo}..${fn.hi}`;
      const b = el("button", "", `Draw ${fn.selection}(${fn.variable}) for ${fn.variable} from ${fn.lo} to ${fn.hi}`);
      b.addEventListener("click", () => {
        if (running) { b.textContent = "Wait for the run to finish, then press again"; return; }
        prompt.value = cmd;
        submit();
      });
      const note = el("div", "note", `${t.key} is a function: these are its coefficients. `);
      card.append(note, b);
    }
    r.results.append(card);
    mine.push(card);
  });
  if (result.kind === "selection" && result.params.length === 0) {
    const w = el("pre", "witness mono", result.witness.trim());
    r.results.append(w);
    mine.push(w);
  }
  scrollDown();
}

function finish(r, w, arrays, ms) {
  clearInterval(r.timer);
  running = null;
  setBusy(false);
  r.trace.replaceChildren();
  if (r.resolve) {
    // one run of a figure script: hand the numbers back to it
    if (!w.ok) {
      r.resolve({ ok: false, message: `${w.refused ? "Refused" : "Error"}: ${w.message}` });
      return;
    }
    w.results.forEach((res, i) => {
      if (!r.got.has(res.name)) showResult(r, res, arrays[i], res.params.map(() => new Float64Array(0)));
    });
    r.resolve({ ok: true, get: (n) => r.got.get(n) });
    return;
  }
  if (!w.ok) {
    r.status.replaceChildren();
    r.cell.append(el("div", "message", `${w.refused ? "Refused" : "Error"}: ${w.message}`));
    if (r.action.id) session.drop(r.action.id);
    if (r.ex && r.ex.data) exported(r.ex);
    scrollDown();
    prompt.focus();
    return;
  }
  // anything that did not arrive as it finished
  w.results.forEach((res, i) => {
    if (!r.shown.has(res.name)) showResult(r, res, arrays[i], res.params.map(() => new Float64Array(0)));
  });
  r.status.textContent = `Done in ${seconds(ms)} on ${w.backend}.`;
  if (r.action.view) special(r, w, arrays);
  else combine(r, w, arrays);
  scrollDown();
  prompt.focus();
}

function asNumber(text) {
  const v = Number(text);
  return Number.isFinite(v) ? v : null;
}

// The figure a :plot, :scatter, :hist or :rgb asked for.
function special(r, w, arrays) {
  const v = r.action.view, card = el("div", "card");
  const byName = (n) => arrays[w.results.findIndex((x) => x.name === n)];
  const res = (n) => w.results.find((x) => x.name === n);
  if (v.type === "curve") {
    const end = (n) => { const a = byName(n); return a && a.length === 1 && Number.isFinite(a[0]) ? a[0] : null; };
    const lo = end(`${v.name}_from`), hi = end(`${v.name}_to`);
    card.append(el("h3", "mono", v.label));
    lineChart(card, [{ name: v.label, y: byName(v.name) }],
              lo !== null && hi !== null ? { x: { lo, hi, label: v.x.name } }
                                         : { x: { lo: 0, hi: 1, label: `${v.x.name} from ${v.x.lo} to ${v.x.hi}, as a share of the way` } });
  } else if (v.type === "field") {
    const xl = asNumber(v.x.lo), xh = asNumber(v.x.hi), yl = asNumber(v.y.lo), yh = asNumber(v.y.hi);
    const [h, wd] = res(v.name).shape;
    card.append(el("h3", "mono", v.label));
    heatmap(card, byName(v.name), h, wd,
            [xl, xh, yl, yh].every((n) => n !== null)
              ? { x: { name: v.x.name, lo: xl, hi: xh }, y: { name: v.y.name, lo: yl, hi: yh } } : {});
    card.append(el("div", "note", `${v.x.name} runs left to right from ${v.x.lo} to ${v.x.hi}; ${v.y.name} runs bottom to top from ${v.y.lo} to ${v.y.hi}`));
  } else if (v.type === "overlay") {
    card.append(el("h3", "mono", v.names.join(", ")));
    lineChart(card, v.names.map((n) => ({ name: n, y: byName(n) })));
  } else if (v.type === "hist") {
    card.append(el("h3", "mono", `how ${v.names[0]} is spread`));
    histogram(card, byName(v.names[0]));
  } else if (v.type === "scatter") {
    const [a, b] = v.names;
    if (byName(a).length !== byName(b).length) {
      card.append(el("div", "message", `${a} has ${byName(a).length} numbers and ${b} has ${byName(b).length}`));
    } else {
      card.append(el("h3", "mono", `${b} against ${a}`));
      scatter(card, byName(a), byName(b), { xlabel: a, ylabel: b });
    }
  } else if (v.type === "rgb") {
    const shapes = v.names.map((n) => res(n).shape.join("x"));
    if (res(v.names[0]).shape.length !== 2 || shapes.some((s) => s !== shapes[0])) {
      card.append(el("div", "message", ":rgb wants three 2-D arrays of one shape"));
    } else {
      const [h, wd] = res(v.names[0]).shape;
      card.append(el("h3", "mono", v.names.join(", ")));
      rgbImage(card, ...v.names.map(byName), h, wd);
    }
  }
  r.results.append(card);
}

// Three 2-D results named red, green and blue are one picture.
function combine(r, w, arrays) {
  const at = ["red", "green", "blue"].map((n) => w.results.findIndex((x) => x.name === n));
  if (at.some((i) => i < 0)) return;
  const shape = w.results[at[0]].shape;
  if (shape.length !== 2 || at.some((i) => w.results[i].shape.join() !== shape.join())) return;
  const card = el("div", "card");
  card.append(el("h3", "mono", "red, green, blue as one picture"));
  rgbImage(card, ...at.map((i) => arrays[i]), shape[0], shape[1]);
  r.results.prepend(card);
}

function say(text, cls = "message plain") {
  const cell = el("div", "cell");
  cell.append(el("div", `${cls} mono`, text));
  log.append(cell);
  scrollDown();
}

// Choosing an example only fills the box. Nothing is printed and nothing
// runs until Run: the program is there to be read and changed first.
async function load(name) {
  const ex = examples.find((x) => x.name === name);
  if (!ex) {
    say(`No example called ${name}. The menu lists them.`, "message");
    return;
  }
  if (running) return;
  example.value = name;
  preset = null;
  hint.replaceChildren(el("span", "spin"), document.createTextNode(`Fetching ${name}…`));
  let text = "";
  const url = ex.program || (ex.seconds !== undefined ? `./programs/${name}.sel` : "");
  if (url) {
    const got = await fetch(url).catch(() => null);
    if (got && got.ok) text = (await got.text()).trimEnd();
    else if (ex.seconds !== undefined) {
      hint.textContent = "";
      say(`Could not fetch ${name}'s program.`, "message");
      return;
    }
  }
  if (text && ex.script) {
    if (!figureFiles.has(ex.script)) {
      const f = await fetch(ex.script).catch(() => null);
      figureFiles.set(ex.script, f && f.ok ? sections(await f.text()) : {});
    }
    const script = figureFiles.get(ex.script)[name];
    if (script) text = `${text}\n\n${MARK}\n${script}`;
  }
  if (text && !text.includes(MARK)) {
    // no script of its own: the program's `picture`, if it names one
    const script = defaultScript(text);
    if (script) text = `${text}\n\n${MARK}\n${script}`;
  }
  preset = { ex, text };
  prompt.value = show(text) || `${name}`;
  grow();
  prompt.focus();
  prompt.setSelectionRange(0, 0);
  prompt.scrollTop = 0;
  // nothing is held back: a long or doubtful one is run like any other, with a warning
  const ends = "Stop or Esc ends it at any time.";
  hint.replaceChildren();
  if (ex.seconds === undefined || ex.seconds >= 5) {
    hint.append(el("b", "warn", ex.seconds === undefined ? "Warning: " : "Long solve: "));
  }
  hint.append(document.createTextNode(
    ex.seconds === undefined ? `${name}. ${ex.warn || "It has no measured time here."} Press Run (or Ctrl+Enter) to try it; ${ends}`
    : ex.seconds >= 5 ? `${name} takes ${estimate(ex.seconds)} on an M3 Ultra as it stands. Press Run (or Ctrl+Enter); ${ends}`
    : `${name}: ${ex.about} Edit it if you like, then press Run (or Ctrl+Enter): ${estimate(ex.seconds)} as it stands.`));
  if (text.includes(MARK)) hint.append(document.createTextNode(" The lines after the program draw its picture."));
}

// Run the example in the box as a whole program, in a session of its own,
// so that what was there before is not solved again beside it.
async function runPreset(text) {
  const { ex, text: original } = preset;
  preset = null;
  hint.textContent = "";
  // an example runs on its own: say so when that empties something
  if (session.entries.length || tensors.size) {
    say(`The session was emptied to run ${ex.name} on its own: what was defined before is no longer in it.`);
  }
  session.reset();
  tensors.clear();
  selected = "";
  drawTensorList();
  viewing.textContent = "Viewer";
  viewer.replaceChildren(el("div", "none", "Pick a tensor above."));
  // the files it reads by name (a corpus, a table), given to the solver with each run
  sessionFiles = {};
  for (const url of ex.files || []) {
    hint.replaceChildren(el("span", "spin"), document.createTextNode(`Fetching ${url.split("/").pop()}…`));
    const got = await fetch(url).catch(() => null);
    if (got && got.ok) sessionFiles[url.split("/").pop()] = new Uint8Array(await got.arrayBuffer());
    else say(`${url.split("/").pop()} could not be fetched: ${ex.name} will be refused for want of it.`, "message");
    hint.textContent = "";
    if (running) return;
  }
  // what the example's driver supplied, where sellab exported it
  if (ex.data) {
    hint.replaceChildren(el("span", "spin"), document.createTextNode(`Fetching ${ex.name}'s data…`));
    try {
      const got = await fetch(`${ex.data}/index.json`);
      if (got.ok) {
        const cut0 = text.indexOf(MARK), d = definitionsOf(cut0 >= 0 ? text.slice(0, cut0) : text);
        const b = await bindings(await got.text(), [...d.values, ...d.functions],
                                 async (f) => (await fetch(`${ex.data}/${f}`)).arrayBuffer());
        session.bind(b.text, b.names);
        // names its figure script takes from the solve are announced there, if the export's are used
        const later = new Set([...text.matchAll(/^:data\s+(\w+)\s*=/gm)].map((m) => m[1]));
        const said = b.names.filter((n) => !later.has(n));
        if (said.length) {
          say(`${ex.name} reads ${said.join(", ")} from outside the program. They are bound here from the ` +
              "numbers sellab exported when it solved this example, which are in float32" +
              (b.left.length ? `; not bound: ${b.left.map((l) => `${l.name} (${l.why})`).join(", ")}.` : "."));
        }
      }
    } catch { /* it is run without them, and says what is missing */ }
    hint.textContent = "";
    if (running) return;
  }
  const changed = text.trim() !== ascii(original).trim();
  const time0 = ex.seconds === undefined ? "no measured time" : estimate(ex.seconds) + (changed ? " before your changes" : "");
  const cut = text.indexOf(MARK);
  if (cut >= 0) {
    // a program and the script that draws its picture
    const program = text.slice(0, cut).trimEnd(), script = text.slice(cut + MARK.length);
    session.addProgram(program);
    playScript(`${ex.name}${changed ? ", as you changed it" : ""}: ${time0}; click to read the program and its figure script`,
               `${program}\n\n${script.trim()}`, script, ex);
    return;
  }
  const action = session.add(text, definitionsOf(text), [], null);
  const time = ex.seconds === undefined ? "no measured time" : estimate(ex.seconds) + (changed ? " before your changes" : "");
  run(action, { title: `${ex.name}${changed ? ", as you changed it" : ""}: ${time}; click to read the program`,
                seconds: ex.seconds, ex });
}

// Play a figure script against the session: the layers are sampled by the
// solver, a few runs for a whole figure, and the panels are drawn below.
async function playScript(title, shown, script, ex) {
  const cell = el("div", "cell");
  const d = el("details", "src");
  d.append(el("summary", "", title), el("pre", "mono", show(shown)));
  // the picture first; what was solved for it is folded away beneath
  const status = el("div", "running"), trace = el("div"), figs = el("div"), results = el("div", "results");
  const solved = el("details", "solved");
  solved.append(el("summary", "", "What was solved for it"), results);
  solved.hidden = true;
  new MutationObserver(() => { solved.hidden = results.childElementCount === 0; }).observe(results, { childList: true });
  cell.append(d, status, trace, figs, solved);
  log.append(cell);
  const t0 = performance.now();
  let stopped = false, runs = 0, drew = 0;
  const cards = new Map();
  await play(session, script, {
    exec: (source, targets) => new Promise((resolve) => {
      running = { id: nextRun++, action: { id: 0, source, targets, view: null, replaced: [], text: "" },
                  cell, status, trace, results, shown: new Set(), t0: runs === 0 ? t0 : performance.now(),
                  expect: runs === 0 && ex ? ex.seconds : undefined, ex: runs === 0 ? ex : null,
                  points: [], target: "", evals: 0, objective: null, lastTrace: 0,
                  got: new Map(), cards, resolve, onStop: () => { stopped = true; } };
      runs += 1;
      running.timer = setInterval(() => tick(running), 200);
      tick(running);
      setBusy(true);
      worker.postMessage({ id: running.id, source, target: targets.join(", "), backend: backend.value, files: sessionFiles });
    }),
    figure: (f) => {
      const holder = el("div", "figures");
      drawFigure(holder, f);
      figs.append(holder);
      drew += f.panels.length;
      scrollDown();
    },
    note: (text) => { figs.append(el("div", "note", text)); },
    stopped: () => stopped,
  });
  if (stopped) return;
  status.textContent = `Done in ${seconds(performance.now() - t0)}${drew ? "" : ": the script drew nothing"}.`;
  scrollDown();
  prompt.focus();
}

// An example that did not finish here: the tensors a run elsewhere exported,
// read from `ex.data` (a folder with an index.json and one file a tensor),
// put in the list and drawn, with the reason it is not solved here.
async function exported(ex) {
  const cell = el("div", "cell");
  cell.append(el("div", "src", `${ex.name} was not solved here.`));
  log.append(cell);
  if (!ex.data) { scrollDown(); return; }
  const results = el("div", "results");
  cell.append(el("div", "note", "These are the tensors exported when it was solved by sel, in float32 (volumes in 8 bits)."), results);
  let index;
  try {
    index = await (await fetch(`${ex.data}/index.json`)).json();
  } catch {
    cell.append(el("div", "message", "Its exported tensors could not be fetched."));
    return;
  }
  const bin = async (file, dtype) => {
    const buf = await (await fetch(`${ex.data}/${file}`)).arrayBuffer();
    return dtype === "uint8" ? new Uint8Array(buf) : new Float32Array(buf);
  };
  for (const e of index.entries) {
    if (e.error) continue;
    let data;
    if ("value" in e) data = Float64Array.of(Number(e.value));
    else {
      const raw = await bin(e.file, e.dtype);
      data = e.dtype === "uint8" ? Float64Array.from(raw, (v) => e.lo + (v / 255) * (e.hi - e.lo))
                                 : Float64Array.from(raw);
    }
    const t = { key: e.key, name: e.key, origin: `[exported, ${e.origin || e.role}]`,
                shape: "value" in e ? [] : e.shape, data };
    keep(t);
    results.append(tensorCard(t, null));
  }
  scrollDown();
}

function definitionsOf(text) {
  // the session's own reading of a program's names
  const probe = new Session();
  const a = probe.enter(text);
  return a.kind === "run" ? { values: probe.entries[0].values, functions: probe.entries[0].functions }
                          : { values: [], functions: [] };
}

function submit() {
  if (!prompt.value.trim() || running) return;
  history.push(prompt.value);
  // the session keeps ASCII, whatever the box shows; both are the same tokens
  const text = ascii(prompt.value);
  swapped = null;
  historyAt = history.length;
  prompt.value = "";
  grow();
  if (preset) {
    runPreset(text);
    return;
  }
  const action = session.enter(text);
  if (action.kind === "error") {
    say(`sel> ${text.trim()}\n${action.message}`, "message");
    return;
  }
  if (action.kind === "run") {
    run(action);
    return;
  }
  const { name, args } = action;
  if (name === "panel" || name === "add") {
    // a figure is built a line at a time and drawn by :figure
    figLines.push(`:${name} ${args}`);
    say(`:${name} ${args}`);
    return;
  }
  if (name === "figure") {
    if (figLines.length === 0) { say("Nothing to draw yet: :add a layer first.", "message"); return; }
    const script = figLines.splice(0).join("\n") + "\n:figure";
    playScript("figure", script, script, null);
    return;
  }
  if (name === "help") say(HELP);
  else if (name === "show") say(session.entries.length
    ? (session.bound.length ? `-- bound from the example's data: ${session.bound.join(", ")}\n` : "") + session.listing()
    : "The session is empty.");
  else if (name === "clear") log.replaceChildren();
  else if (name === "reset") reset();
  else if (name === "load") load(args);
  else if (name === "backend") {
    const want = args === "gpu" || args === "webgpu-f32" ? "webgpu-f32" : args === "cpu" ? "cpu" : "";
    if (!want) say(":backend cpu  or  :backend gpu", "message");
    else { backend.value = want; say(`Backend: ${backend.selectedOptions[0].textContent}.`); }
  } else say(`No command :${name}. Try :help`, "message");
}

function reset() {
  session.reset();
  tensors.clear();
  selected = "";
  drawTensorList();
  viewing.textContent = "Viewer";
  viewer.replaceChildren(el("div", "none", "Pick a tensor above."));
  example.value = "";
  sessionFiles = {};
  say("The session is empty again.");
}

function grow() {
  prompt.style.height = "auto";
  prompt.style.height = `${Math.min(Math.max(220, Math.round(window.innerHeight * 0.55)), prompt.scrollHeight + 2)}px`;
}

// Put `text` over prompt[start, end) as if it had been typed, so that the
// browser's own undo still walks back through it.
function replaceRange(start, end, text, caret) {
  rewriting = true;
  prompt.setSelectionRange(start, end);
  if (!document.execCommand || !document.execCommand("insertText", false, text)) {
    prompt.setRangeText(text, start, end, "end");
  }
  prompt.setSelectionRange(caret, caret);
  rewriting = false;
}

let rewriting = false;          // the page is editing the box, not the user
let swapped = null;             // the last symbol put in: Backspace takes it back
prompt.addEventListener("input", (e) => {
  if (rewriting) return;
  if (!prompt.value.trim()) { preset = null; hint.textContent = ""; }   // emptied: a prompt again
  const typing = e.inputType === "insertText" || e.inputType === "insertLineBreak";
  const caret = prompt.selectionStart;
  if (unicodify.checked && !e.isComposing && caret === prompt.selectionEnd) {
    if (typing) {
      const r = afterInsert(prompt.value, caret);
      swapped = null;
      if (r) {
        const was = prompt.value.slice(r.start, r.end);
        replaceRange(r.start, r.end, r.with, r.caret);
        swapped = { start: r.start, with: r.with, was, caret: r.caret, value: prompt.value };
      }
    } else if (e.inputType && e.inputType.startsWith("insertFrom")) {
      // pasted or dropped text: all of it
      const whole = pretty(prompt.value);
      if (whole !== prompt.value) {
        const at = pretty(prompt.value.slice(0, caret)).length;
        replaceRange(0, prompt.value.length, whole, at);
      }
      swapped = null;
    } else swapped = null;
  }
  grow();
});
unicodify.addEventListener("change", () => {
  try { localStorage.setItem("sel-unicodify", unicodify.checked ? "1" : "0"); } catch { /* private mode */ }
  swapped = null;
  if (!prompt.value) return;
  const to = unicodify.checked ? pretty(prompt.value) : ascii(prompt.value);
  if (to !== prompt.value) replaceRange(0, prompt.value.length, to, to.length);
  grow();
  prompt.focus();
});
try { if (localStorage.getItem("sel-unicodify") === "0") unicodify.checked = false; } catch { /* private mode */ }
prompt.addEventListener("keydown", (e) => {
  // Backspace straight after a symbol was put in gives back what was typed
  if (e.key === "Backspace" && swapped && prompt.value === swapped.value &&
      prompt.selectionStart === swapped.caret && prompt.selectionEnd === swapped.caret) {
    e.preventDefault();
    const s = swapped;
    swapped = null;
    replaceRange(s.start, s.start + s.with.length, s.was, s.caret - s.with.length + s.was.length);
    grow();
    return;
  }
  if (e.key === "Enter" && !e.shiftKey && !(preset && !(e.metaKey || e.ctrlKey))) {
    e.preventDefault();
    submit();
  } else if (e.key === "ArrowUp" && !prompt.value.includes("\n") && historyAt > 0) {
    e.preventDefault();
    historyAt -= 1;
    prompt.value = history[historyAt];
    grow();
  } else if (e.key === "ArrowDown" && !prompt.value.includes("\n") && historyAt < history.length) {
    e.preventDefault();
    historyAt += 1;
    prompt.value = historyAt < history.length ? history[historyAt] : "";
    grow();
  }
});
go.addEventListener("click", () => (running ? stopRun() : submit()));
$("helpb").addEventListener("click", () => say(HELP));
$("reset").addEventListener("click", reset);
function stopRun() {
  const r = running;
  if (!r) return;
  worker.terminate();
  startWorker();
  clearInterval(r.timer);
  running = null;
  setBusy(false);
  r.trace.replaceChildren();
  r.status.textContent = `Stopped after ${seconds(performance.now() - r.t0)}. What had finished is shown; the entry is not kept.`;
  if (r.action.id) session.drop(r.action.id);
  if (r.onStop) r.onStop();
  if (r.resolve) r.resolve({ ok: false, message: "Stopped." });
  if (r.ex && r.ex.data) exported(r.ex);
  prompt.focus();
}
stop.addEventListener("click", stopRun);
// Esc, anywhere on the page, ends the solve
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && running) { e.preventDefault(); stopRun(); }
});
example.addEventListener("change", () => {
  // the menu keeps showing what is loaded
  if (example.value) load(example.value);
});

startWorker();
try {
  examples = await (await fetch("./examples.json")).json();
  // one list, by name; the time, or that it is not solved here, is in the label
  const byName = [...examples].sort((x, y) => x.name.localeCompare(y.name));
  example.options[0].textContent = "choose one…";
  example.disabled = false;
  for (const ex of byName) {
    const what = ex.seconds === undefined ? (ex.label || "no measured time")
               : ex.seconds >= 5 ? `long: ${estimate(ex.seconds)}` : estimate(ex.seconds);
    const o = el("option", "", `${ex.name}: ${what}`);
    o.value = ex.name;
    example.append(o);
  }
} catch {
  examples = [];
  example.options[0].textContent = "the examples could not be loaded";
}
say("sel, solved in this tab. Type a definition and press Enter, or pick an example. :help lists what else there is.\n" +
    "Times beside the examples were measured on one machine (an M3 Ultra, on the CPU); yours will differ.");
prompt.focus();
// ?ex=<name> opens that example
const asked = new URLSearchParams(location.search).get("ex");
if (asked) load(asked);
