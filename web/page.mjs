// The demo page: the only file here that touches the document.
import { digest } from "./digest.mjs";

const $ = (id) => document.getElementById(id);
const source = $("source"), target = $("target"), runButton = $("run"), example = $("example");
const backend = $("backend");
const status = $("status"), witness = $("witness"), picture = $("picture");

const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
let expected = {};
let nextId = 1;
let current = "";

function say(text, kind = "") {
  status.textContent = text;
  status.className = kind;
}

async function loadExample() {
  const opt = example.selectedOptions[0];
  current = opt.value;
  const r = await fetch(`./programs/${opt.value}.sel`);
  source.value = await r.text();
  target.value = opt.dataset.target;
}

function draw(shape, arrays) {
  const [h, w] = shape;
  picture.width = w;
  picture.height = h;
  const img = new ImageData(w, h);
  const [r, g, b] = arrays.length === 3 ? arrays : [arrays[0], arrays[0], arrays[0]];
  // one channel: stretch its own range to black..white
  let lo = 0, hi = 1;
  if (arrays.length === 1) {
    lo = Infinity; hi = -Infinity;
    for (const v of r) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (!(hi > lo)) hi = lo + 1;
  }
  const to8 = (v) => Math.max(0, Math.min(255, Math.round(255 * (v - lo) / (hi - lo))));
  for (let i = 0; i < w * h; i += 1) {
    img.data[4 * i] = to8(r[i]);
    img.data[4 * i + 1] = to8(g[i]);
    img.data[4 * i + 2] = to8(b[i]);
    img.data[4 * i + 3] = 255;
  }
  picture.getContext("2d").putImageData(img, 0, 0);
  picture.hidden = false;
}

worker.onmessage = async (e) => {
  if (e.data.progress) return;       // the demo page shows the end only
  const { json, arrays, ms } = e.data;
  runButton.disabled = false;
  const w = JSON.parse(json);
  picture.hidden = true;
  if (!w.ok) {
    witness.textContent = `${w.refused ? "refused" : "error"}: ${w.message}`;
    say(w.refused ? "Refused." : "Failed.", "bad");
    return;
  }
  witness.textContent = w.results.map((r) => r.witness).join("");
  const shapes = w.results.map((r) => r.shape.join("x"));
  const square = w.results[0].shape.length === 2 && shapes.every((s) => s === shapes[0]);
  if (square && (w.results.length === 3 || w.results.length === 1) && w.results[0].numel > 64) {
    draw(w.results[0].shape, arrays);
  }
  const mine = await digest(arrays);
  const key = `${current}|${target.value.trim()}`;
  // the fingerprint from Node is of the float64 reference: a float32 run on
  // the GPU is not expected to match it bit for bit, and is not compared
  const unchanged = expected[key] && expected[key].source === source.value &&
                    !w.backend.startsWith("webgpu");
  let line = `${w.backend}, ${(ms / 1000).toFixed(2)} s, fingerprint ${mine}.`;
  let kind = "good";
  if (unchanged) {
    const same = expected[key].digest === mine;
    line += same ? " The same numbers as Node, bit for bit." : ` Node gave ${expected[key].digest}: NOT the same.`;
    if (!same) kind = "bad";
  }
  say(line, kind);
};
worker.onerror = (e) => {
  runButton.disabled = false;
  say(`The module failed to load or crashed: ${e.message || "see the console"}`, "bad");
};

function run() {
  runButton.disabled = true;
  say("Running…");
  worker.postMessage({ id: nextId++, source: source.value, target: target.value,
                       backend: backend.value });
}

runButton.addEventListener("click", run);
example.addEventListener("change", async () => { await loadExample(); run(); });
backend.addEventListener("change", run);

try {
  expected = await (await fetch("./expected.json")).json();
} catch {
  expected = {};
}
await loadExample();
runButton.disabled = false;
run();
