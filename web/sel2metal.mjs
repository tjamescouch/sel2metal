// sel2metal in a page or a script: the CPU reference in float64, compiled to
// WebAssembly (`make WASM=1 web` puts the module beside this file).
//
//   import { run, values } from "./sel2metal.mjs";
//   const witness = JSON.parse(await run(source, "red, green, blue"));
//   const onGpu = JSON.parse(await run(source, "", { backend: "webgpu-f32" }));
//   const red = await values(0);              // Float64Array, a copy
//
// run(source, target, options) -> the witness, a JSON string.
//   source   the sel program, as text
//   target   one name, several separated by commas, or "" for every target
//   options  { seed, backend, onProgress }
//     onProgress(event)  called while the program runs. Either
//              {done: false, target, evals, objective}, at most ten a second,
//              or {done: true, result, value, params}: a target has finished,
//              with its numbers, before the rest of the program has.
//     backend  "cpu" (the default): float64, in WebAssembly, in any browser
//              and in Node.
//              "webgpu-f32": float32 on the page's GPU. It needs WebGPU and
//              WebAssembly JSPI in the browser and the second module, from
//              `make WASM=1 WEBGPU=1 web`; without them the answer is a
//              refusal that says which is missing, never a silent CPU run.
// A program that reads files (text, csv, npz, images) is refused: a page has
// no disk. Nothing here touches the document.
const loading = {};
let last = null;      // the module the last run used: values() reads from it

function module(name) {
  if (!loading[name]) {
    loading[name] = import(`./sel2metal-${name}.mjs`).then((m) => m.default());
  }
  return loading[name];
}

function refusal(message) {
  return JSON.stringify({ ok: false, refused: true, message });
}

// Why webgpu-f32 cannot run here, or "" if it can be tried.
export function webgpuMissing() {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return "webgpu-f32: this browser has no WebGPU (navigator.gpu); use backend cpu";
  }
  if (typeof WebAssembly.Suspending !== "function") {
    return "webgpu-f32: this browser has no WebAssembly JSPI; use backend cpu";
  }
  return "";
}

// The files a program reads by name (a corpus, a table): {name: Uint8Array}.
// The module has no disk; they are put where it looks before each run.
function give(m, files) {
  for (const [name, bytes] of Object.entries(files || {})) m.FS.writeFile(name, bytes);
}

export async function run(source, target = "", options = {}) {
  const backend = options.backend || "cpu";
  const args = [String(source), String(target || ""), Number(options.seed || 0), backend];
  const types = ["string", "string", "number", "string"];
  if (backend !== "webgpu-f32") {
    const m = await module("wasm");
    last = m;
    give(m, options.files);
    watch(m, options.onProgress);
    try {
      return m.UTF8ToString(m.ccall("sel2metal_run", "number", types, args));
    } finally {
      m.onProgress = null;
    }
  }
  const missing = webgpuMissing();
  if (missing) return refusal(missing);
  let m;
  try {
    m = await module("webgpu");
  } catch (err) {
    loading.webgpu = null;
    return refusal("webgpu-f32: the WebGPU module is not here (make WASM=1 WEBGPU=1 web): " + err);
  }
  last = m;
  give(m, options.files);
  watch(m, options.onProgress);
  try {
    return m.UTF8ToString(await m.ccall("sel2metal_run", "number", types, args, { async: true }));
  } finally {
    m.onProgress = null;
  }
}

function copyOut(m, ptr, n) {
  if (!ptr || n <= 0) return new Float64Array(0);
  return m.HEAPF64.slice(ptr / 8, ptr / 8 + n);
}

// The module calls m.onProgress with JSON; a finished target's numbers are
// copied out here, while the module still holds them (as result -1).
function watch(m, onProgress) {
  if (!onProgress) {
    m.onProgress = null;
    return;
  }
  m.onProgress = (json) => {
    const e = JSON.parse(json);
    if (e.done) {
      e.value = copyOut(m, m._sel2metal_value(-1), m._sel2metal_value_len(-1));
      e.params = e.result.params.map(
        (_, k) => copyOut(m, m._sel2metal_param(-1, k), m._sel2metal_param_len(-1, k)));
    }
    onProgress(e);
  };
}

// The numbers of the k-th unknown of the i-th result of the last run (the
// witness's results[i].params[k] names it and gives its shape).
export async function param(i, k) {
  const m = last || await module("wasm");
  const n = m._sel2metal_param_len(i, k);
  const ptr = m._sel2metal_param(i, k);
  if (!ptr || n <= 0) return new Float64Array(0);
  return m.HEAPF64.slice(ptr / 8, ptr / 8 + n);
}

// The numbers of the i-th result of the last run, copied out of the module.
export async function values(i) {
  const m = last || await module("wasm");
  const n = m._sel2metal_value_len(i);
  const ptr = m._sel2metal_value(i);
  if (!ptr || n <= 0) return new Float64Array(0);
  return m.HEAPF64.slice(ptr / 8, ptr / 8 + n);
}
