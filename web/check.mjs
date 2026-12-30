// node web/check.mjs build-wasm/sel2metal.js
//
// The module a page imports must say what the command line says. Every
// program in examples/ is run both ways and the printed witnesses compared,
// character for character; then the refusals and the copied-out numbers.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { digest } from "./digest.mjs";
import { run, values, param, emit, setData, definitions } from "./sel2metal.mjs";
import os from "node:os";

const cli = process.argv[2];
if (!cli) {
  console.error("usage: node web/check.mjs build-wasm/sel2metal.js");
  process.exit(2);
}
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
let failed = 0;
function check(what, ok, detail = "") {
  console.log(`  ${ok ? "pass" : "FAIL"}  ${what}${ok ? "" : "\n" + detail}`);
  if (!ok) failed += 1;
}

const dir = path.join(root, "examples");
const programs = fs.readdirSync(dir).filter((f) => f.endsWith(".sel")).sort();
check("examples/ holds programs to compare", programs.length >= 5, `found ${programs.length}`);
for (const name of programs) {
  const file = path.join(dir, name);
  const want = execFileSync(process.execPath, [cli, "run", file, "--backend", "cpu"], {
    encoding: "utf8",
  });
  const got = JSON.parse(await run(fs.readFileSync(file, "utf8")));
  const text = got.ok ? got.results.map((r) => r.witness).join("") : `not ok: ${got.message}`;
  check(`${name}: the module prints what the command line prints`, text === want,
        `--- command line\n${want}--- module\n${text}`);
  check(`${name}: backend is cpu-wasm-f64`, got.ok && got.backend === "cpu-wasm-f64");
}

const quad = "f = @[x: [2]] (x[0] - 1)^2 + (x[1] + 2)^2 + x[0] * x[1]\nf via newton\n";
const w = JSON.parse(await run(quad, "f"));
const x = await values(0);
check("a quadratic's minimum is (8/3, -10/3)",
      w.ok && w.results[0].status === "stationary" && x.length === 2 &&
      Math.abs(x[0] - 8 / 3) < 1e-9 && Math.abs(x[1] + 10 / 3) < 1e-9, JSON.stringify([w, [...x]]));

const noFile = JSON.parse(await run('x = text("a.txt")\n'));
check("a program that reads a file is refused", !noFile.ok && noFile.refused === true,
      JSON.stringify(noFile));
const discrete = JSON.parse(await run("f = @[x: Z] x^2\n"));
check("a discrete unknown is refused by name",
      !discrete.ok && discrete.refused === true && discrete.message.includes("'Z'"),
      JSON.stringify(discrete));
const broken = JSON.parse(await run("f = = 1\n"));
check("a program that does not parse is an error, not a crash", !broken.ok,
      JSON.stringify(broken));
const after = JSON.parse(await run(quad, "f"));
check("the module still runs after an error", after.ok === true, JSON.stringify(after));

// emit: the WGSL and the plan a page gets from the module are what
// `emit --target wgsl --plan` writes, for every example the command line can
// emit (a program it refuses is left out, and counted).
{
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sel2metal-emit-"));
  let same = 0, emitted = 0;
  const differ = [];
  // two array programs as well (examples/ has few the command line emits):
  // a stencil step on a grid and a sum over an index
  const inline = {
    "heat.sel": "u[i: 0..63, j: 0..47] = sin(0.1 i) cos(0.13 j)\n" +
      "lap[i: 0..63, j: 0..47] = u[mod(i + 1, 64), j] + u[mod(i + 63, 64), j] + u[i, mod(j + 1, 48)] + u[i, mod(j + 47, 48)] - 4 u[i, j]\n" +
      "next[i: 0..63, j: 0..47] = u[i, j] + 0.2 lap[i, j]\n",
    "matmul.sel": "a[i: 0..31, k: 0..15] = sin(i + 2 k)\nb[k: 0..15, j: 0..23] = cos(k - j)\n" +
      "c[i: 0..31, j: 0..23] = +[k] (a[i, k] b[k, j])\nmass = +[i, j] c[i, j]^2\n",
  };
  for (const [name, text] of Object.entries(inline)) fs.writeFileSync(path.join(tmp, name), text);
  const files = [...programs.map((n) => path.join(dir, n)), ...Object.keys(inline).map((n) => path.join(tmp, n))];
  for (const file of files) {
    const name = path.basename(file);
    const wgsl = path.join(tmp, "out.wgsl"), plan = path.join(tmp, "out.json");
    try {
      execFileSync(process.execPath, [cli, "emit", file, "--target", "wgsl", "-o", wgsl, "--plan", plan],
                   { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
    } catch {
      continue;
    }
    emitted += 1;
    const got = await emit(fs.readFileSync(file, "utf8"));
    const ok = got.ok && got.wgsl === fs.readFileSync(wgsl, "utf8") &&
               JSON.stringify(got.plan) === JSON.stringify(JSON.parse(fs.readFileSync(plan, "utf8")));
    if (ok) same += 1; else differ.push(name);
  }
  fs.rmSync(tmp, { recursive: true, force: true });
  check(`emit gives the command line's WGSL and plan (${same} of ${emitted} programs the command line emits)`,
        emitted >= 3 && same === emitted, differ.join(", "));

  // data: setData is what --data gives, for run and for emit
  setData({ a: { shape: [3], values: [1, 2, 3] }, k: 10 });
  const scaled = JSON.parse(await run("y[i: 0..2] = k a[i]\n", "y"));
  const yv = await values(0);
  check("setData's names are the program's data in run()",
        scaled.ok && [...yv].join(",") === "10,20,30", JSON.stringify([scaled, [...yv]]));
  const e = await emit("y[i: 0..2] = k a[i]\n", "y");
  const inputs = e.ok ? e.plan.targets[0].buffers.filter((b) => b.input).map((b) => b.input).sort() : [];
  check("setData's names are the kernels' inputs in emit()", e.ok && inputs.join(",") === "a,k",
        JSON.stringify(e).slice(0, 400));
  setData({});
  const gone = JSON.parse(await run("y[i: 0..2] = k a[i]\n", "y"));
  check("setData({}) clears the data", !gone.ok, JSON.stringify(gone));
  const bad = await emit("y = = 1\n");
  check("emit of a program that does not parse is an error, not a crash", bad.ok === false, JSON.stringify(bad));

  // definitions: names, parameters and what each uses, without running
  const d = await definitions("n = 4\nx[i: 0..n-1] = i / n\nf(t) = sin(t) x[0]\ny = f(n)\n");
  check("definitions lists each definition, its parameters and the names it uses",
        d.ok && JSON.stringify(d.definitions) === JSON.stringify([
          { name: "n", function: false, params: [], uses: [] },
          { name: "x", function: false, params: [], uses: ["n"] },
          { name: "f", function: true, params: ["t"], uses: ["sin", "x"] },
          { name: "y", function: false, params: [], uses: ["f", "n"] },
        ]), JSON.stringify(d));
}

// The page's own programs: each must run, and its numbers' fingerprint goes
// to web/expected.json, which the page compares its own run against.
const pageRuns = [["thinfilm", "red, green, blue"], ["ols", ""], ["kmeans", ""]];
const expected = {};
for (const [name, target] of pageRuns) {
  const src = fs.readFileSync(path.join(root, "web", "programs", `${name}.sel`), "utf8");
  const got = JSON.parse(await run(src, target));
  check(`web/programs/${name}.sel runs`, got.ok === true, JSON.stringify(got).slice(0, 400));
  if (!got.ok) continue;
  const arrays = [];
  for (let i = 0; i < got.results.length; i += 1) arrays.push(await values(i));
  expected[`${name}|${target}`] = { source: src, digest: await digest(arrays) };
}
check("the thin film is three 512 by 512 pictures",
      JSON.stringify(JSON.parse(await run(
        fs.readFileSync(path.join(root, "web", "programs", "thinfilm.sel"), "utf8"),
        "red, green, blue")).results.map((r) => r.shape)) === "[[512,512],[512,512],[512,512]]");
// sel's own copy, when sel is beside us: the page's must be the same text
const selRepo = process.env.SEL_REPO;
if (selRepo) {
  const theirs = fs.readFileSync(
    path.join(selRepo, "examples", "files", "thinfilm", "thinfilm.sel"), "utf8");
  const ours = fs.readFileSync(path.join(root, "web", "programs", "thinfilm.sel"), "utf8");
  check("web/programs/thinfilm.sel is sel's program, unchanged", theirs === ours);
}
// what is published beside the module must say what is compiled into it
const notices = fs.readFileSync(path.join(root, "web", "THIRD-PARTY-NOTICES.md"), "utf8");
check("the notices file names Eigen, Emscripten, musl, LLVM and zlib",
      ["Eigen", "MPL-2.0", "Emscripten", "musl", "LLVM", "zlib"].every((w) => notices.includes(w)));
fs.writeFileSync(path.join(root, "web", "expected.json"), JSON.stringify(expected));

// The REPL's session (web/session.mjs): what an entry means.
{
  const { Session, definitions, functionUnknowns } = await import("./session.mjs");
  const s = new Session();
  const solve = async (text, opts = {}) => {
    const a = s.enter(text);
    if (a.kind !== "run") return { action: a };
    const events = [];
    const got = JSON.parse(await run(a.source, a.targets.join(", "), { onProgress: (e) => events.push(e) }));
    if (!got.ok && a.id) s.drop(a.id);
    return { action: a, got, events };
  };
  const d = definitions("n = 4\nlam[w: 0..3] = w\nnet(x) = n x\nf = @[w: R] (w - n)^2\n  where q = 1\nf via newton\n");
  check("definitions: values and functions are told apart, a where and a via are neither",
        d.values.join() === "n,lam,f" && d.functions.join() === "net", JSON.stringify(d));
  let r = await solve("v = [1.0, -2.0, 3.0]");
  check("REPL: a value is evaluated and shown", r.got.ok && r.got.results[0].name === "v" && r.got.results[0].numel === 3);
  r = await solve("sqrt(4.0) + v[0]");
  check("REPL: an expression alone is named ans1", r.got.ok && r.got.results[0].name === "ans1" &&
        Math.abs((await values(0))[0] - 3) < 1e-12);
  r = await solve("two = @[a: R, b: R] (a - 1)^2 + (b + 2)^2 + a b");
  const done = r.events.filter((e) => e.done);
  check("REPL: a selection's every unknown reaches the page as it finishes, by name",
        r.got.ok && done.length === 1 && done[0].result.params.map((p) => p.name).join() === "a,b" &&
        done[0].params.length === 2 && done[0].params.every((p) => p.length === 1),
        JSON.stringify(done.map((e) => e.result)).slice(0, 300));
  check("REPL: param(i, k) reads the same unknowns after the run",
        Math.abs((await (await import("./sel2metal.mjs")).param(0, 0))[0] - done[0].params[0][0]) < 1e-15);
  r = await solve("f = @[w: [3]] ||w - v||^2");
  check("REPL: an entry sees what earlier entries defined", r.got.ok && r.got.results[0].status === "stationary");
  r = await solve("v = [5.0, 6.0, 7.0]");
  check("REPL: a name defined again replaces the entry that defined it",
        r.got.ok && r.action.replaced.length === 1 && !s.source().includes("[1.0, -2.0, 3.0]"));
  r = await solve("broken = = 1");
  check("REPL: an entry that fails is not kept", !r.got.ok && !s.source().includes("broken"));
  r = await solve(":plot sin(3 x) / x ; x=0.5..2 pi");
  check("REPL: :plot samples an expression at 201 points and gives the ends of its range",
        r.got.ok && r.got.results[0].numel === 201 && r.action.view.type === "curve" &&
        Math.abs((await values(2))[0] - 2 * Math.PI) < 1e-12 &&
        Math.abs((await values(0))[0] - Math.sin(1.5) / 0.5) < 1e-12);
  r = await solve(":plot x + 10 y ; x=-3..3, y=-3..3");
  check("REPL: :plot with two ranges is a 96 by 96 field, y upward",
        r.got.ok && r.got.results[0].shape.join() === "96,96" &&
        Math.abs((await values(0))[0] - 27) < 1e-12);   // top left: x least, y greatest
  r = await solve(":plot v, nope");
  check("REPL: :plot of a name not in the session says so", r.action.kind === "error" && r.action.message.includes("nope"));
  check("REPL: a function unknown is found with the range it is integrated over",
        JSON.stringify(functionUnknowns("g = @[u: R -> R] int[x: 0..1] (u(x) - x^2)^2\n")) ===
        '[{"selection":"g","unknown":"u","variable":"x","lo":"0","hi":"1"}]');
  // a long solve tells the page what it is doing
  const slow = fs.readFileSync(path.join(root, "web", "programs", "overdrive.sel"), "utf8");
  const ticks = [];
  await run(slow, "", { onProgress: (e) => { if (!e.done) ticks.push(e); } });
  check("a long solve reports its objective as it goes, and the count of evaluations rises",
        ticks.length >= 3 && ticks.every((t) => t.target === "overdrive") &&
        ticks[ticks.length - 1].evals > ticks[0].evals, `${ticks.length} reports`);
}

// The cheat sheet's symbols (web/pretty.mjs): typed, they appear when a
// spelling is finished and not before; a program in symbols is the same
// program.
{
  const { pretty, ascii, afterInsert } = await import("./pretty.mjs");
  const type = (str) => {
    let text = "";
    for (const ch of str) {
      text += ch;
      const r = afterInsert(text, text.length);
      if (r) text = text.slice(0, r.start) + r.with + text.slice(r.end);
    }
    return text;
  };
  const typed = [
    ["f = @[w: R] (w - 3)^2 ", "f = argmin[w: ℝ] (w - 3)^2 "],
    ["h = @+[x: R] -x^2 ", "h = argmax[x: ℝ] -x^2 "],
    ["s = +[i: 0..3] x[i] ", "s = ∑[i: 0..3] x[i] "],
    ["y = a +[1, 2] ", "y = a +[1, 2] "],                       // plus, then a vector
    ["q = @[x: [3]] +[i] x[i]^2 ", "q = argmin[x: [3]] ∑[i] x[i]^2 "],
    ["pick = 2 pi ", "pick = 2 π "],                            // pi, but not the pi of pick
    ["g = @[u: R -> R] int[x: 0..1] u(x)^2 ", "g = argmin[u: ℝ → ℝ] ∫[x: 0..1] u(x)^2 "],
    ["s1 = @[us: (R, R, R) -> R] 1 ", "s1 = argmin[us: (ℝ, ℝ, ℝ) → ℝ] 1 "],
    ["R = [1.0, 2.0]; z = R[0] ", "R = [1.0, 2.0]; z = R[0] "],  // a value named R is not the reals
    ["n = ||x|| <= 1 ", "n = ‖x‖ ≤ 1 "],
    ['t = "a -> b" -- pi <= ', 't = "a -> b" -- pi <= '],        // strings and comments are left alone
    [":plot sin(pi x) ; x=0..pi ", ":plot sin(pi x) ; x=0..pi "],
  ];
  const wrong = typed.filter(([a, want]) => type(a) !== want || pretty(a) !== want)
    .map(([a]) => `${JSON.stringify(a)} -> ${JSON.stringify(type(a))} typed, ${JSON.stringify(pretty(a))} whole`);
  check("symbols appear as a spelling is finished, typed or pasted, and nowhere else", wrong.length === 0, wrong.join("; "));
  const dir = path.join(root, "web", "programs");
  let back = 0, ranSame = 0, tried = 0, bad = "";
  const times = Object.fromEntries(JSON.parse(fs.readFileSync(path.join(root, "web", "examples.json"), "utf8"))
    .map((e) => [e.name, e.seconds]));
  const files = fs.readdirSync(dir).filter((f) => f.endsWith(".sel"));
  for (const f of files) {
    const src = fs.readFileSync(path.join(dir, f), "utf8"), sym = pretty(src);
    if (ascii(sym) === src && sym !== src) back += 1; else bad += ` ${f} does not come back;`;
    if ((times[f.slice(0, -4)] ?? 9) <= 0.3) {
      tried += 1;
      const strip = (j) => JSON.stringify(JSON.parse(j).results.map((r) => [r.name, r.status, r.objective, r.shape]));
      const a = await run(src, ""), b = await run(sym, "");
      if (JSON.parse(a).ok && strip(a) === strip(b)) ranSame += 1; else bad += ` ${f} runs differently in symbols;`;
    }
  }
  check("every example, put in symbols, comes back to sel's own text", back === files.length, bad);
  check("the quick examples give the same answers written in symbols", tried >= 10 && ranSame === tried, `${ranSame} of ${tried};${bad}`);
}

// sellab's figure language (web/figure-script.mjs): layers become sel to
// sample, and the numbers come back as panels.
{
  const { Session } = await import("./session.mjs");
  const { play, unknownsOf, helpersOf } = await import("./figure-script.mjs");
  const program = [
    "c = 2.0",
    "a = @[u: [3]] ||u - [1.0, 2.0, 3.0]||^2",
    "b = @[u: [3]] ||u - [4.0, 5.0, 6.0]||^2",
    "g = @[v: R -> R] int[t: 0..1] (r(t) - t^2)^2",
    "  where r(t) = c v(t)",
    "g via newton disc v: cheb(6)",
    "k = 1.0",
    "h = @[z: R] (z - k)^2",
    "Hm = [[2.0, -1.0], [-1.0, 2.0]]",
    "eg = @[e: [2]] e . (Hm e) st e . e = 1",
    "eg via eigen",
    "x[0] = 1.0",
    "x[n: 0..4] = x[n - 1] / 2",
  ].join("\n");
  check("the unknowns and the where-helpers of each selection are found",
        JSON.stringify([...unknownsOf(program)]) === '[["a",["u"]],["b",["u"]],["g",["v"]],["h",["z"]],["eg",["e"]]]' &&
        JSON.stringify(helpersOf(program).get("g").names) === '["r"]' &&
        JSON.stringify(helpersOf("s = @[v: R -> R] int[t: 0..1] p(t)^2\n  st q(0) = 0\n  where\n    p(t) = v(t) - t\n    q(t) = 2 p(t)\ns via newton").get("s").names) === '["p","q"]');
  const { defaultScript } = await import("./figure-script.mjs");
  check("a program with no script gets one that draws its picture, after its selections",
        defaultScript(program + "\n-- xaxis: n\npicture[i: 0..4] = x[i]\n") === "a\nb\ng\nh\neg\n:panel picture ; n\n:add curve picture\n:figure" &&
        defaultScript("picture[i: 0..1, j: 0..1] = i + j\n").includes(":add image picture ; origin=upper") &&
        defaultScript(program) === "" && defaultScript("picture[i: 0..1, j: 0..1, c: 0..2] = i\n") === "");
  const draw = async (script) => {
    const session = new Session();
    session.addProgram(program);
    const figs = [], notes = [];
    let runs = 0;
    await play(session, script, {
      exec: async (source, targets) => {
        runs += 1;
        const got = JSON.parse(await run(source, targets.join(", ")));
        if (!got.ok) return { ok: false, message: got.message };
        const m = new Map();
        for (let i = 0; i < got.results.length; i += 1) {
          const res = got.results[i], ps = [];
          for (let k = 0; k < (res.params || []).length; k += 1) ps.push({ name: res.params[k].name, shape: res.params[k].shape, data: await param(i, k) });
          m.set(res.name, { data: await values(i), shape: res.shape, status: res.status, objective: res.objective, params: ps, spectrum: res.spectrum });
        }
        return { ok: true, get: (n) => m.get(n) };
      },
      figure: (f) => figs.push(f),
      note: (t) => notes.push(t),
    });
    return { figs, notes, runs };
  };
  let d = await draw([
    ":panel one ; t ; r ; ylim=0..1",
    ":add curve sin(pi t) ; t=0..1, n=11 ; dashed, as a sine",
    ":add curve r(t) ; t=0..1, n=11 ; as the helper",
    ":add path [cos(s), sin(s)] ; s=0..pi, n=5",
    ":add points [[0.5, 0.25]] ; size=40",
    ":panel two",
    ":add image t + 10 y ; t=0..1, y=0..2, n=3 ; cmap=magma, bar",
    ":add lines t + 10 y ; t=0..1, y=0..2, n=3",
    ":add curve x",
    ":add fixed a",
    ":figure",
  ].join("\n"));
  const f = d.figs[0], p1 = f && f.panels[0], p2 = f && f.panels[1];
  const near = (a, b) => Math.abs(a - b) < 1e-9;
  check("a figure's layers are sampled in one run of the solver", d.runs === 1 && d.figs.length === 1 && d.notes.length === 0,
        `${d.runs} runs; ${d.notes.join(" | ")}`);
  check("a curve is sampled along its range, with its label and its options",
        p1 && p1.layers[0].kind === "curve" && p1.layers[0].y.length === 11 && near(p1.layers[0].y[5], 1) &&
        near(p1.layers[0].x[10], 1) && p1.layers[0].label === "a sine" && p1.layers[0].opts.dashed === true &&
        JSON.stringify(p1.opts.ylim) === "[0,1]");
  check("a name from a selection's where is read from that selection, solved", p1 && near(p1.layers[1].y[5], 0.25) &&
        Math.abs(p1.layers[1].y[10] - 1) < 1e-6, p1 && String(Array.from(p1.layers[1].y)));
  check("a path is pairs, points are a matrix of them",
        p1 && p1.layers[2].kind === "path" && p1.layers[2].x.length === 5 && near(p1.layers[2].x[4], -1) &&
        near(p1.layers[2].y[2], 1) && p1.layers[3].kind === "points" && near(p1.layers[3].y[0], 0.25));
  check("an image is a field over its two ranges, its first row at the least y, and a recurrence is a curve",
        p2 && p2.layers[0].kind === "image" && p2.layers[0].w === 3 && near(p2.layers[0].z[0], 0) && near(p2.layers[0].z[8], 21) &&
        JSON.stringify(p2.layers[0].extent) === "[0,1,0,2]" && p2.layers[1].kind === "lines" &&
        p2.layers[2] && p2.layers[2].kind === "curve" && near(p2.layers[2].y[4], 1 / 16));
  check("a layer the page cannot draw yet is named, not dropped in silence", f && f.skipped.join() === "fixed");
  // sampled from the answer as it stands: the selection named last, and a constant as it is then
  d = await draw([
    "a", ":add curve u", "b", ":add curve u",
    "c = 4.0", ":add curve r(t) ; t=0..1, n=3", ":figure",
  ].join("\n"));
  const L = d.figs[0] && d.figs[0].panels[0].layers;
  check("an unknown shared by two selections is read from the one named last",
        L && near(L[0].y[0], 1) && near(L[1].y[0], 4), L && `${L[0].y[0]}, ${L[1].y[0]}`);
  check("layers added before a constant is rebound keep the answer they were added under",
        d.runs === 2 && L && Math.abs(L[2].y[2] - 1) < 1e-6, `${d.runs} runs`);
  d = await draw([":add follow h k=1..3 (3) plot [2 z, z^2] ; as twice, squared", ":add curve k ; as k", ":figure"].join("\n"));
  const F = d.figs[0] && d.figs[0].panels[0].layers;
  check("a follow layer solves the selection at each value of the constant, which is left at the last",
        d.runs === 4 && F && F.length === 5 && F[0].kind === "curve" && F[1].kind === "points" && F[0].label === "twice" &&
        String(Array.from(F[0].x)) === "1,2,3" && Math.abs(F[0].y[1] - 4) < 1e-6 && Math.abs(F[2].y[2] - 9) < 1e-6 &&
        F[2].label === "squared" && near(F[4].y[0], 3), `${d.runs} runs; ${d.notes.join(" | ")}`);
  d = await draw([
    ":panel solid ; ; ; view=20/-50, zoom=1.2",
    ":add surface t + 10 y ; t=0..1, y=0..2, n=3",
    ":add surface [t, y, t y] ; t=0..1, y=0..2, n=3 ; color=gold",
    ":add path [cos(s), sin(s), s] ; s=0..pi, n=5",
    ":add zero p - 0.25 + 0 q r ; p=0..1, q=0..1, r=0..1, n=3",
    ":figure",
  ].join("\n"));
  const G = d.figs[0] && d.figs[0].panels[0], g3 = G && G.layers;
  check("surfaces, a path in space and a zero set are sampled for a panel with depth",
        d.runs === 1 && g3 && g3.length === 4 && G.opts.view === "20/-50" && G.opts.zoom === 1.2 &&
        g3[0].kind === "surface" && g3[0].w === 3 && near(g3[0].z[8], 21) && near(g3[0].x[2], 1) && near(g3[0].y[8], 2) &&
        g3[1].kind === "surface" && near(g3[1].z[8], 2) && g3[1].opts.color === "gold" &&
        g3[2].kind === "path3" && g3[2].z.length === 5 && near(g3[2].z[4], Math.PI) &&
        g3[3].kind === "points3" && g3[3].x.length === 9 && g3[3].x.every((v) => near(v, 0.25)) &&
        d.figs[0].skipped.length === 0, `${d.runs} runs; ${d.notes.join(" | ")}; ${g3 && g3.map((l) => l.kind)}`);
  d = await draw([":data bu=b.u", "twice[i: 0..2] = 2 bu[i]", ":add curve twice", ":data none=b.nosuch", ":figure"].join("\n"));
  const D = d.figs[0] && d.figs[0].panels[0].layers;
  check(":data binds a solved unknown to a name the layers read, and says when there is no such unknown",
        D && D.length === 1 && Math.abs(D[0].y[2] - 12) < 1e-5 && d.notes.some((n) => n.includes("b has no unknown nosuch (it has u)")), d.notes.join(" | "));
  {
    // a name the export bound: the tab's own solve is used when there is one
    const { Session } = await import("./session.mjs");
    const { play } = await import("./figure-script.mjs");
    const use = async (prog) => {
      const ses = new Session();
      ses.bind("bu = [7.0, 7.0, 7.0]\n", ["bu"]);
      ses.addProgram(prog);
      const figs = [], notes = [];
      await play(ses, ":data bu=b.u\n:add curve bu\n:figure", {
        exec: async (source, targets) => {
          const got = JSON.parse(await run(source, targets.join(", ")));
          if (!got.ok) return { ok: false, message: got.message };
          const m = new Map();
          for (let i = 0; i < got.results.length; i += 1) {
            const res = got.results[i], ps = [];
            for (let k = 0; k < (res.params || []).length; k += 1) ps.push({ name: res.params[k].name, shape: res.params[k].shape, data: await param(i, k) });
            m.set(res.name, { data: await values(i), shape: res.shape, params: ps });
          }
          return { ok: true, get: (n) => m.get(n) };
        },
        figure: (f) => figs.push(f), note: (t) => notes.push(t),
      });
      return { y: figs[0] && figs[0].panels[0] && figs[0].panels[0].layers[0].y[0], notes };
    };
    const fresh = await use("b = @[u: [3]] ||u - [4.0, 5.0, 6.0]||^2");
    const stale = await use('C = text("not-here.txt")\nb = @[u: [3]] ||u - [4.0, 5.0, 6.0]||^2 + vocab(C)');
    check(":data prefers the tab's own solve to the export's copy, and falls back to the copy when the solve is refused",
          Math.abs(fresh.y - 4) < 1e-5 && fresh.notes.length === 0 && stale.y === 7 &&
          stale.notes.some((n) => n.startsWith("bu: read from the numbers exported")), `${fresh.y} ${stale.y} ${stale.notes.join(" | ")}`);
  }
  d = await draw([":add levels eg ; as levels", ":add levels a", ":figure"].join("\n"));
  const E = d.figs[0] && d.figs[0].panels[0].layers;
  check("a levels layer gives every level of a selection solved via eigen, and says when one was not",
        E && E.length === 1 && E[0].kind === "points" && E[0].y.length === 2 && Math.abs(E[0].y[0] - 1) < 1e-9 &&
        Math.abs(E[0].y[1] - 3) < 1e-9 && E[0].label === "levels" && d.notes.some((n) => n.includes("'a' was not solved via eigen")),
        d.notes.join(" | "));
  d = await draw([":panel c ; ; ; bare", ":add cloud p - 0.5 + 0 q r ; p=0..1, q=0..1, r=0..1, n=3", ":figure"].join("\n"));
  const C = d.figs[0] && d.figs[0].panels[0].layers[0];
  check("a cloud keeps the points where a function of three variables is large, with its sign",
        C && C.kind === "points3" && C.x.length === 18 && Array.from(C.c).filter((v) => v > 0).length === 9 &&
        Array.from(C.x).every((v, k) => (C.c[k] > 0 ? near(v, 1) : near(v, 0))), `${C && C.x.length}; ${d.notes.join(" | ")}`);
  d = await draw([":add curve nosuch(t) ; t=0..1, n=3", ":add curve t ; t=0..1, n=3", ":follow a c = 1..2", ":figure"].join("\n"));
  check("one layer that fails leaves the others drawn, and says why",
        d.figs[0] && d.figs[0].panels[0].layers.length === 1 && d.figs[0].missing.length === 1 &&
        d.notes.some((n) => n.includes("nosuch")) && d.notes.some((n) => n.includes(":follow")), d.notes.join(" | "));
}

// An example's driver data, bound as sel from sellab's export (web/data.mjs).
{
  const { bindings } = await import("./data.mjs");
  const index = JSON.stringify({ entries: [
    { key: "fit.w", shape: [2], file: "0.bin" },
    { key: "data.n", shape: [], value: 3.0 }, { key: "data.eps", shape: [], value: 0.25 },
    { key: "data.M", shape: [2, 3], dtype: "float32", file: "m.bin" },
    { key: "data.q", shape: [3], dtype: "uint8", lo: 1, hi: 3, file: "q.bin" },
    { key: "data.have", shape: [2], dtype: "float32", file: "m.bin" },
    { key: "data.gone", shape: [4], dtype: "float32" },
    { key: "data.half", shape: [2], of: [4], dtype: "float32", file: "m.bin" },
  ] }).replace('"value":3', '"value": 3.0');
  const files = { "m.bin": new Float32Array([1, 2.5, 3, 4, 5, 0.1]).buffer, "q.bin": new Uint8Array([0, 255, 51]).buffer };
  const b = await bindings(index, ["have"], async (f) => files[f]);
  check("an example's exported data becomes sel the program can read, a whole scalar as an integer",
        b.names.join() === "n,eps,M,q" && b.left.map((l) => l.name).join() === "gone,half" && b.left[1].why.includes("2 of 4") &&
        b.text.includes("n = 3\n") && b.text.includes("eps = 0.25\n") && b.text.includes("[4.0, 5.0, 0.1]") &&
        b.text.includes("q = [1.0, 3.0, 1.4]"), b.text);
  const { literal } = await import("./data.mjs");
  const back = (data) => literal(data, [data.length]).slice(1, -1).split(", ").map(Number);
  const wide = Float64Array.of(1 / 3, 0.1234567890123, -1e-300, 2, 123456789.123), single = Float32Array.of(1 / 3, 16777217 / 3, 1.17549435e-38, 0.1);
  check("a number bound as text reads back as the same number, in float64 and in float32",
        back(wide).every((v, k) => v === wide[k]) && back(single).every((v, k) => Math.fround(v) === single[k]),
        `${literal(wide, [5])} ${literal(single, [4])}`);
  const got = JSON.parse(await run(b.text + "t = (+[i: 0..n-1] q[i]) + M[1, 2] + eps\n", "t"));
  check("and the solver reads it", got.ok && Math.abs((await values(0))[0] - 5.75) < 1e-6, got.message);
  {
    const { Session } = await import("./session.mjs");
    const ses = new Session();
    ses.bind(b.text, b.names);
    ses.addProgram("eps = 0.5\nt = eps + n\n");
    const r2 = JSON.parse(await run(ses.source(), "t"));
    check("a bound name the session then defines gives way to the session's",
          r2.ok && Math.abs((await values(0))[0] - 3.5) < 1e-9 && ses.source().includes("M = [[") && !ses.source().includes("eps = 0.25"),
          r2.message);
  }
}

// A program that reads a file by name is given it through run()'s files.
{
  const src = 'C = text("check-letters.txt")\nv = vocab(C)\n';
  const without = JSON.parse(await run(src, "v"));
  const withIt = JSON.parse(await run(src, "v", { files: { "check-letters.txt": new TextEncoder().encode("abcabcabd") } }));
  check("a file a program names is refused when absent and read when given",
        !without.ok && without.message.includes("no such file: check-letters.txt") &&
        withIt.ok && (await values(0))[0] === 4, `${without.message} / ${withIt.message}`);
}

// The REPL's examples: each is sel's own program, each has a time beside
// it, and the quick ones run here.
{
  const list = JSON.parse(fs.readFileSync(path.join(root, "web", "examples.json"), "utf8"));
  check("the REPL offers at least 30 examples, each with a section, a line about it and a time",
        list.length >= 30 && list.every((e) => e.name && e.section && e.about && typeof e.seconds === "number"));
  let same = 0, ran = 0, bad = "";
  for (const e of list) {
    const file = path.join(root, "web", "programs", `${e.name}.sel`);
    const src = fs.readFileSync(file, "utf8");
    if (selRepo) {
      const theirs = fs.readFileSync(path.join(selRepo, "examples", "files", e.name, `${e.name}.sel`), "utf8");
      if (theirs === src) same += 1; else bad += ` ${e.name} differs from sel's;`;
    }
    if (e.seconds <= 1.5) {
      const got = JSON.parse(await run(src, ""));
      if (got.ok) ran += 1; else bad += ` ${e.name}: ${got.message.slice(0, 80)};`;
    }
  }
  if (selRepo) check("every REPL example is sel's program, unchanged", same === list.length, bad);
  check("every REPL example quoted at 1.5 s or less runs", ran === list.filter((e) => e.seconds <= 1.5).length, bad);
}

// webgpu-f32. Node has no WebGPU, so what can be checked here is that the
// backend is never quietly replaced by the CPU: the wrapper refuses and says
// what is missing, and an unknown backend is refused by name.
const noGpu = JSON.parse(await run(quad, "f", { backend: "webgpu-f32" }));
check("webgpu-f32 without WebGPU is refused, and says WebGPU is missing",
      noGpu.ok === false && noGpu.refused === true && /WebGPU/.test(noGpu.message),
      JSON.stringify(noGpu));
const unknown = JSON.parse(await run(quad, "f", { backend: "cuda-f64" }));
check("a backend the module does not have is refused by name",
      unknown.ok === false && unknown.refused === true && unknown.message.includes("cuda-f64"),
      JSON.stringify(unknown));
// The module with the WebGPU backend in it (make WASM=1 WEBGPU=1 web), when
// it has been built: it loads, its CPU path gives the CPU module's witness,
// and asked for the GPU where there is none it fails by name. That it gives
// the right numbers on a GPU is web/webgpu-check.html's to show, in a browser.
const gpuModule = path.join(root, "web", "sel2metal-webgpu.mjs");
if (fs.existsSync(gpuModule) && typeof WebAssembly.Suspending !== "function") {
  check("this Node has WebAssembly JSPI, which the WebGPU module needs to load", false,
        "run node with --experimental-wasm-jspi (make web-check does)");
} else if (fs.existsSync(gpuModule)) {
  const m = await (await import(gpuModule)).default();
  const types = ["string", "string", "number", "string"];
  const call = async (backend) => JSON.parse(m.UTF8ToString(await m.ccall(
    "sel2metal_run", "number", types, [quad, "f", 0, backend], { async: true })));
  const onCpu = await call("cpu");
  check("the WebGPU module's CPU path gives the CPU module's witness",
        onCpu.ok === true && onCpu.results[0].witness === w.results[0].witness,
        JSON.stringify(onCpu).slice(0, 300));
  const onGpu = await call("webgpu-f32");
  check("the WebGPU module, with no GPU, fails by name and does not fall back",
        onGpu.ok === false && /WebGPU is unavailable/.test(onGpu.message), JSON.stringify(onGpu));
  check("the notices file names the WebGPU bindings",
        ["Emdawnwebgpu", "WebGPU native", "BSD 3-Clause"].every((x) => notices.includes(x)));
} else if (process.env.REQUIRE_WEBGPU_MODULE) {
  check("web/sel2metal-webgpu.mjs is built", false, "make WASM=1 WEBGPU=1 web");
}

console.log(failed ? `web-check: ${failed} FAILED` : "web-check: PASS");
process.exit(failed ? 1 : 0);
