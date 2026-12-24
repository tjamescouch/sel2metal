// sel2metal in a page or a script: the CPU reference in float64, compiled to
// WebAssembly (`make WASM=1 web` puts the module beside this file).
//
//   import { run, values } from "./sel2metal.mjs";
//   const witness = JSON.parse(await run(source, "red, green, blue"));
//   const red = await values(0);              // Float64Array, a copy
//
// run(source, target, options) -> the witness, a JSON string.
//   source   the sel program, as text
//   target   one name, several separated by commas, or "" for every target
//   options  { seed }
// A program that reads files (text, csv, npz, images) is refused: a page has
// no disk. Nothing here touches the document.
import createModule from "./sel2metal-wasm.mjs";

let loading = null;
function module() {
  if (!loading) loading = createModule();
  return loading;
}

export async function run(source, target = "", options = {}) {
  const m = await module();
  const ptr = m.ccall(
    "sel2metal_run", "number", ["string", "string", "number"],
    [String(source), String(target || ""), Number(options.seed || 0)]);
  return m.UTF8ToString(ptr);
}

// The numbers of the i-th result of the last run, copied out of the module.
export async function values(i) {
  const m = await module();
  const n = m._sel2metal_value_len(i);
  const ptr = m._sel2metal_value(i);
  if (!ptr || n <= 0) return new Float64Array(0);
  return m.HEAPF64.slice(ptr / 8, ptr / 8 + n);
}
