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

console.log(failed ? `web-check: ${failed} FAILED` : "web-check: PASS");
process.exit(failed ? 1 : 0);
