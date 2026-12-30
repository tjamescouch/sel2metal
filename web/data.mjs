// The numbers an example's driver supplied, as sel: sellab exports them
// beside the solved tensors (index.json, entries keyed "data.<name>"), and a
// name the program does not define itself is bound to a literal from there.
// They were exported in float32 (some in 8 bits), so they are that exact.

// A number is written with the fewest digits that read back as the same number,
// in float32 where that is all the data had (nine digits can be needed).
const num = (v, single) => {
  if (!Number.isFinite(v)) return "0";
  let s = String(v);
  if (single) {
    let digits = 6;
    while (digits < 9 && Math.fround(Number(v.toPrecision(digits))) !== v) digits += 1;
    s = String(Number(v.toPrecision(digits)));
  }
  return s.includes("e") || s.includes(".") ? s : `${s}.0`;
};

// one tensor as nested brackets, row-major
function nested(data, shape, at = 0, axis = 0) {
  const single = data instanceof Float32Array;
  if (axis === shape.length - 1) {
    const out = new Array(shape[axis]);
    for (let k = 0; k < shape[axis]; k += 1) out[k] = num(data[at + k], single);
    return `[${out.join(", ")}]`;
  }
  let stride = 1;
  for (let a = axis + 1; a < shape.length; a += 1) stride *= shape[a];
  const out = [];
  for (let k = 0; k < shape[axis]; k += 1) out.push(nested(data, shape, at + k * stride, axis + 1));
  return `[${out.join(",\n ")}]`;
}

// a tensor as a sel literal
export function literal(data, shape) {
  return shape.length === 0 ? num(data[0], data instanceof Float32Array) : nested(data, shape);
}

export const MOST = 400000;       // numbers in one bound tensor; more is not bound

// indexText: the text of index.json. defined: the names the program defines.
// bin(file) -> ArrayBuffer. Gives {text, names, left: [{name, why}]}.
export async function bindings(indexText, defined, bin) {
  // a scalar keeps the digits it was written with
  const index = JSON.parse(indexText.replace(/"value":\s*(-?[0-9][0-9.eE+-]*)/g, '"value": "$1"'));
  const lines = [], names = [], left = [];
  for (const e of index.entries || []) {
    if (!e.key || !e.key.startsWith("data.") || e.error) continue;
    const name = e.key.slice(5);
    if (defined.includes(name) || names.includes(name)) continue;
    if ("value" in e) {
      // the export writes every scalar as a real; a whole one is given as an
      // integer, since it may be a size or a subscript (n, T) and sel wants those whole
      const v = Number(e.value);
      lines.push(`${name} = ${Number.isInteger(v) && Math.abs(v) < 1e9 ? String(v) : e.value}`);
      names.push(name);
      continue;
    }
    const size = e.shape.reduce((a, b) => a * b, 1);
    if (!e.file || size === 0) { left.push({ name, why: "it was not exported" }); continue; }
    // every k-th entry of something larger is not the tensor the program wants
    if (e.of) { left.push({ name, why: `it was exported reduced, ${e.shape.join(" × ")} of ${e.of.join(" × ")}` }); continue; }
    if (size > MOST) { left.push({ name, why: `it has ${size} numbers` }); continue; }
    const buf = await bin(e.file);
    let data;
    if (e.dtype === "uint8") {
      const q = new Uint8Array(buf);
      data = Float32Array.from(q, (v) => e.lo + (e.hi - e.lo) * v / 255);
    } else data = new Float32Array(buf);
    lines.push(`${name} = ${nested(data, e.shape)}`);
    names.push(name);
  }
  return { text: lines.length ? lines.join("\n") + "\n" : "", names, left };
}
