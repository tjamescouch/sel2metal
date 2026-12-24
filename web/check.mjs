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
import { run, values } from "./sel2metal.mjs";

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
