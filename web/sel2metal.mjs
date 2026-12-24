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
//   options  { seed, backend }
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

export async function run(source, target = "", options = {}) {
  const backend = options.backend || "cpu";
  const args = [String(source), String(target || ""), Number(options.seed || 0), backend];
  const types = ["string", "string", "number", "string"];
  if (backend !== "webgpu-f32") {
    const m = await module("wasm");
    last = m;
    return m.UTF8ToString(m.ccall("sel2metal_run", "number", types, args));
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
  return m.UTF8ToString(await m.ccall("sel2metal_run", "number", types, args, { async: true }));
}

// The numbers of the i-th result of the last run, copied out of the module.
export async function values(i) {
  const m = last || await module("wasm");
  const n = m._sel2metal_value_len(i);
  const ptr = m._sel2metal_value(i);
  if (!ptr || n <= 0) return new Float64Array(0);
  return m.HEAPF64.slice(ptr / 8, ptr / 8 + n);
}
