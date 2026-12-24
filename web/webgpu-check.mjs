// The check Node cannot make: it has no WebGPU. Open webgpu-check.html from a
// local server after `make WASM=1 web` and `make WASM=1 WEBGPU=1 web`. Every
// program runs on the float64 CPU module and on webgpu-f32, in this page, and
// the numbers are compared. The verdict is in #result, as text: PASS or FAIL.
import { run, values, webgpuMissing } from "./sel2metal.mjs";

const kRel = 1e-4;      // of the value's size, or of 1 for a value under 1

const inline = {
  "elementwise and reductions":
    "x = [0.5, -1.25, 2.0, 3.5, -0.75, 1e-6]\n" +
    "a = exp(x) + sin(x) * cos(x) - tanh(x)\n" +
    "b = (+[i] x[i]^2) + (+[i] log1p(x[i]^2))\n" +
    "c = softmax(x)\n",
  "a small network, and soft retrieval":
    "W1 = [[1.5, -2.0], [-1.0, 1.0], [0.5, 0.5]]\nb1 = [0.1, 0.0, -0.2]\nw2 = [1.0, -1.5, 2.0]\n" +
    "net(x) = w2 . relu(W1 x + b1)\ny = net([0.3, -0.7])\n" +
    "q = [0.2, -0.4]\nK = [[1.0, 0.5], [-0.5, 0.25], [0.3, 0.3]]\nV = [1.0, -2.0, 0.5]\n" +
    "out = E[j ~ softmax[j; 1 / 3] (K q)[j]] V[j]\n",
  "vectors and a matrix":
    "v = [1.0, -2.0, 3.0]\nw = [0.5, 0.25, -1.0]\nA = [[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]]\n" +
    "dot = v . w\nn2 = ||v||\nAv = A v\nrow = A[1]\nlin = 2 v - w\n",
  "recurrence, two steps back":
    "c = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.6, -0.1, 0.25, 0.05]\n" +
    "f = @[u: [10], a: [2]] ((+[t: 2..11] (x[t] - 1.0)^2) + 0.1 * (+[k: 0..9] u[k]^2)" +
    " + 0.5 * (a[0] - 0.6)^2 + 0.5 * (a[1] + 0.2)^2) where\n" +
    "  x[0] = 2.0\n  x[1] = 1.5\n" +
    "  x[t: 0..11] = a[0] * x[t - 1] + a[1] * x[t - 2] + u[t - 2] + c[t - 2]\n",
  "a quadratic":
    "c = [1.0, 2.0, -3.0]\nf = @[x: [3]] (+[i] (x[i] - c[i])^2) + 0.5 * (x . x)\n",
};
const files = { "ols.sel": "", "kmeans.sel": "", "thinfilm.sel": "red, green, blue" };
// k-means names its clusters in no particular order, and the two backends may
// settle on different orders of the same centres: compared as sorted numbers
const unordered = new Set(["kmeans.sel"]);

const rows = document.getElementById("rows");
const result = document.getElementById("result");

async function both(source, target) {
  const out = {};
  for (const backend of ["cpu", "webgpu-f32"]) {
    const t0 = performance.now();
    const w = JSON.parse(await run(source, target, { backend }));
    const arrays = [];
    if (w.ok) for (let i = 0; i < w.results.length; i += 1) arrays.push(await values(i));
    out[backend] = { w, arrays, ms: performance.now() - t0 };
  }
  return out;
}

function compare(cpu, gpu, sorted) {
  if (!cpu.w.ok) return { ok: false, why: "the CPU run failed: " + cpu.w.message };
  if (!gpu.w.ok) return { ok: false, why: "the GPU run failed: " + gpu.w.message };
  if (!gpu.w.backend.startsWith("webgpu-f32 (")) return { ok: false, why: "ran on " + gpu.w.backend };
  if (cpu.arrays.length !== gpu.arrays.length) return { ok: false, why: "a different number of results" };
  let worst = 0, n = 0;
  for (let k = 0; k < cpu.arrays.length; k += 1) {
    let a = cpu.arrays[k], b = gpu.arrays[k];
    if (sorted) { a = Float64Array.from(a).sort(); b = Float64Array.from(b).sort(); }
    if (a.length !== b.length) return { ok: false, why: `result ${k} has a different length` };
    for (let i = 0; i < a.length; i += 1) {
      const d = Math.abs(a[i] - b[i]) / Math.max(1, Math.abs(a[i]));
      if (!(d <= worst)) worst = Number.isNaN(d) ? Infinity : d;
      n += 1;
    }
  }
  // and the objective of each selection
  for (let k = 0; k < cpu.w.results.length; k += 1) {
    const a = cpu.w.results[k].objective, b = gpu.w.results[k].objective;
    if (typeof a !== "number") continue;
    const d = Math.abs(a - b) / Math.max(1, Math.abs(a));
    if (!(d <= worst)) worst = Number.isNaN(d) ? Infinity : d;
    n += 1;
  }
  if (n === 0) return { ok: false, why: "nothing to compare" };
  return { ok: worst <= kRel, worst, n, why: worst <= kRel ? "" : "numbers differ" };
}

function row(name, cpu, gpu, c) {
  const tr = document.createElement("tr");
  const cell = (text, cls) => { const td = document.createElement("td"); td.textContent = text; if (cls) td.className = cls; tr.append(td); };
  const brief = (r) => r.w.ok
    ? `${r.w.results.map((x) => x.status).join(", ")} (${(r.ms / 1000).toFixed(2)} s)` : "failed";
  cell(name); cell(brief(cpu)); cell(brief(gpu));
  cell(c.worst === undefined ? "" : `${c.worst.toExponential(2)} over ${c.n} numbers`);
  cell(c.ok ? "agree" : c.why, c.ok ? "good" : "bad");
  rows.append(tr);
}

const missing = webgpuMissing();
if (missing) {
  result.textContent = "NOT RUN: " + missing;
  result.className = "bad";
} else {
  let bad = 0, total = 0, numbers = 0, device = "";
  const programs = Object.entries(inline).map(([name, src]) => [name, src, ""]);
  for (const [file, target] of Object.entries(files)) {
    programs.push([file, await (await fetch(`./programs/${file}`)).text(), target]);
  }
  for (const [name, src, target] of programs) {
    const r = await both(src, target);
    const c = compare(r.cpu, r["webgpu-f32"], unordered.has(name));
    row(name, r.cpu, r["webgpu-f32"], c);
    total += 1;
    if (!c.ok) bad += 1;
    numbers += c.n || 0;
    if (r["webgpu-f32"].w.ok) device = r["webgpu-f32"].w.backend;
  }
  // and a refusal still reaches the page by name
  const refused = JSON.parse(await run("f = @[x: Z] x^2\n", "", { backend: "webgpu-f32" }));
  const refusedOk = !refused.ok && refused.refused;
  if (!refusedOk) bad += 1;
  result.textContent = (bad === 0 ? "PASS" : "FAIL") +
    `: ${total - bad + (refusedOk ? 0 : 1)} of ${total} programs agree to ${kRel}, ${numbers} numbers compared, ` +
    `a discrete unknown is ${refusedOk ? "refused by name" : "NOT refused"}; ${device}`;
  result.className = bad === 0 ? "good" : "bad";
}
