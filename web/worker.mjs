// Runs sel2metal off the page's own thread, so the page stays live while a
// program solves. Message in: {id, source, target, backend, files}, files
// being {name: Uint8Array} for what the program reads by name. Messages out:
//   {id, progress: {done: false, target, evals, objective}}     while it runs
//   {id, progress: {done: true, result, value, params}}         a target finished
//   {id, json, arrays, ms}                                      the end
// where arrays holds each result's numbers.
import { run, values } from "./sel2metal.mjs";

self.onmessage = async (e) => {
  const { id, source, target, backend, files } = e.data;
  const t0 = performance.now();
  let json;
  const arrays = [];
  try {
    json = await run(source, target, {
      backend,
      files,
      onProgress: (progress) => {
        const move = progress.done ? [progress.value.buffer, ...progress.params.map((p) => p.buffer)] : [];
        self.postMessage({ id, progress, ms: performance.now() - t0 }, move);
      },
    });
    const w = JSON.parse(json);
    if (w.ok) {
      for (let i = 0; i < w.results.length; i += 1) arrays.push(await values(i));
    }
  } catch (err) {
    json = JSON.stringify({ ok: false, refused: false, message: String(err) });
  }
  self.postMessage({ id, json, arrays, ms: performance.now() - t0 },
                   arrays.map((a) => a.buffer));
};
