# Plan: Hair Trigger island coastline (handoff brief, for tjamescouch/hair-trigger; filed in sel2metal for the WGSL-emit dependency)

This brief is for the agent implementing it. Docs only. The SEL edit alone (NOT regenerated) is pushed as hair-trigger branch `feat/island-coastline` (no PR), for review. Read `AGENTS.md` first.

## Problem

The land fills the square terrain to its edges, so the map reads as a square, not an island.

* `terrain_seeded` in `src/sel/hair_trigger_ballistics.sel` already ends with an island falloff term. It is a
  domain-warped super-Gaussian with radii 1120 × 940 m, but it only sinks the edges by **42 m**.
* PR #53 lowered the regional sea level to `HT_SEA.baseLevel + minOffset = -8.5 - 32 = -40.5 m`. At that level
  almost the whole 2.8 km square is above water.

## SEL change (the only hand edit)

In `terrain_seeded`, replace the final falloff term. Everything before it is unchanged.

Old:

```math
\begin{aligned}
&{}+9.5-42.0\,\Big(1.0-e^{-(X^2+Z^2)^3}\Big) \\
X&=\frac{x+115.0\sin(0.0045\,z+1.31\,\mathrm{seed})+64.0\cos(0.009\,z-0.73\,\mathrm{seed})}{1120.0} \\
Z&=\frac{z+105.0\cos(0.0045\,x-1.17\,\mathrm{seed})+58.0\sin(0.0095\,x+0.89\,\mathrm{seed})}{940.0}
\end{aligned}
```

```
+ 9.5 - 42.0 * (1.0 - exp(-(((((x + 115.0 * sin(0.0045 * z + seed * 1.31) + 64.0 * cos(0.009 * z - seed * 0.73)) / 1120.0)^2) + (((z + 105.0 * cos(0.0045 * x - seed * 1.17) + 58.0 * sin(0.0095 * x + seed * 0.89)) / 940.0)^2))^3)))
```

New:

```math
\begin{aligned}
&{}+9.5-165.0\,\Big(1.0-e^{-(X^2+Z^2)^3}\Big) \\
X&=\frac{x+115.0\sin(0.0045\,z+1.31\,\mathrm{seed})+64.0\cos(0.009\,z-0.73\,\mathrm{seed})+170.0\sin(0.0019\,z+0.61\,\mathrm{seed})}{1120.0\,\big(1.0+0.10\sin(0.47\,\mathrm{seed})\big)} \\
Z&=\frac{z+105.0\cos(0.0045\,x-1.17\,\mathrm{seed})+58.0\sin(0.0095\,x+0.89\,\mathrm{seed})+150.0\cos(0.0021\,x-0.79\,\mathrm{seed})}{940.0\,\big(1.0+0.10\cos(0.53\,\mathrm{seed})\big)}
\end{aligned}
```

```
+ 9.5 - 165.0 * (1.0 - exp(-(((((x + 115.0 * sin(0.0045 * z + seed * 1.31) + 64.0 * cos(0.009 * z - seed * 0.73) + 170.0 * sin(0.0019 * z + seed * 0.61)) / (1120.0 * (1.0 + 0.10 * sin(seed * 0.47))))^2) + (((z + 105.0 * cos(0.0045 * x - seed * 1.17) + 58.0 * sin(0.0095 * x + seed * 0.89) + 150.0 * cos(0.0021 * x - seed * 0.79)) / (940.0 * (1.0 + 0.10 * cos(seed * 0.53))))^2))^3)))
```

What the new term does:

* The edges sink up to **165 m** below the island datum (was 42 m), so even the lowest sea level leaves a coastline.
* The island radii vary **±10% per seed** (from `seed`).
* Two large, low-frequency **warp lobes** (170 m and 150 m) bend the coast into bays and headlands, so the island
  is not a plain ellipse.

Suggested comment above `terrain_seeded`:

```
-- Island stencil: the last term is a seeded, domain-warped super-Gaussian falloff (radii 1120 x 940 m, +-10% per seed,
-- warp lobes up to ~350 m) that sinks the edges up to 165 m below the island datum (was 42 m), so even the lowest
-- regional sea level (HT_SEA) leaves an organic coastline instead of land filling the square terrain to its edges.
```

The analytic gradients (`terrain_grad_x/z`, written as `'[x]` / `'[z]` of `terrain_seeded`) follow automatically
through sel2metal autodiff.

## Do not commit the SEL edit without regenerating

The rules (`src/web/browser-arena.mjs`), the 3D view and the Python server never read the `.sel` file. They use
outputs **generated** from it. Editing the `.sel` alone would leave every consumer on the old terrain.

## Toolchain blocker and fix

* The script that regenerates everything is `src/scripts/compile_sel_to_webgl.py`. It needs
  `sel2metal emit … --target wgsl`.
* The local `~/dev/sel2metal` checkout (branch `perf-metal-arena-simdgroup`, `17c752f`) does not have that flag. It
  fails with `error: unknown flag '--target'`, and it fails on unmodified main too.
* WGSL emit is in sel2metal `bd94ea9` ("emit --target wgsl"), merged in `5614409` (PR #52) and `720e619` (PR #53,
  wgsl-emit-rest). `origin/main` contains `720e619`.
* **Handoff to the sel2metal agent:** hair-trigger needs a sel2metal binary whose `emit <file.sel> <name> --data <npz> --target wgsl`
  works, like `origin/main` at or after `720e619`. Please provide or confirm one; the hair-trigger side should not build sel2metal
  itself. For the record, on 2026-12-28 a throwaway build of sel2metal `origin/main` (`6827ea6`) ran the script cleanly. That
  worktree has since been removed, and `~/dev/sel2metal` was not touched.
* The script already honours `SEL2METAL_BIN` (`_discover_sel2metal_bin`), so the script itself does not need to
  change:

  ```bash
  cd src/scripts && SEL2METAL_BIN=/path/to/wgsl-capable/sel2metal python3 compile_sel_to_webgl.py
  ```

  The repo has a no-Python-edits rule: edit no `.py` file by hand. Generated `.py` files change only through this
  compiler.

## Generated outputs

These were checked on 2026-12-28 with that throwaway build. On unmodified main, a regeneration reproduces the
committed JS, GLSL, WGSL and `sel_ballistics_compiled.py` byte for byte. The only exception is
`hair_trigger_sel_program.py`; see below.

| file | content | read by | changes with this edit |
|---|---|---|---|
| `files/avatar/sel_ballistics_webgl.js` | JS (`sel_terrain_seeded_js`, gradients) + GLSL strings | rules, 3D view, tests, training scripts | yes |
| `files/web/sel_ballistics_webgl.js` | copy of the above | built page | yes, via `cd src && npm run build:web` |
| `src/python/textarena/sel_ballistics_compiled.py` | Python terrain/ballistics | `arena_daemon.py` (Python server path) | yes |
| `src/web/shaders/sel2metal-ballistics-wgsl.mjs` | WGSL | only `compile_sel_to_webgl.py` references it (no runtime import found) | no (byte-identical) |
| `src/python/textarena/hair_trigger_sel_program.py` | `sel.compiler` output | — | churns (−244/+63 lines) even on unmodified main, because the local `sel` Python version differs; **do not commit this churn** unless the user approves |

If the user holds back `sel_ballistics_compiled.py` because of the no-Python rule, the **Python server path keeps
the old square terrain** while the browser and rules use the island. Say so in the PR, or commit the generated file
with the user's approval.

## Verification

1. **Land fractions:** re-measure them. Measured locally with regenerated JS that was **not committed**: 20 seeds,
   20 m grid, a point counts as land when ground > sea + 3 m.

   | area | sea offset −32 | 0 | +16 |
   |---|---|---|---|
   | build area (\|x\|≤680, \|z\|≤400) | 0.91 / 0.97 / 1.00 | 0.65 / 0.75 / 0.86 | 0.38 / 0.48 / 0.65 |
   | whole terrain (\|x\|≤1400, \|z\|≤1200) | 0.28 / 0.35 / 0.39 | 0.17 / 0.23 / 0.27 | 0.10 / 0.15 / 0.19 |

   Each cell is min / mean / max. Before the change, the whole terrain was about 95%+ land at −32 m.

   Edge check at the lowest sea level (−40.5 m): 0% of points on the square's border were land, and the highest
   border point was −45.3 m. So the coastline closes inside the square.
2. **Bases and skyline:** run `test/tides-sealevel-spawns.test.ts`. On the 60 worlds measured, no base was
   underwater. Bases, skyline and unit spawns already reject wet ground.
3. **Seed-dependent tests:** run the full suite with `cd src && npm test`. Tests in
   `hair-trigger-behavioral.test.ts` that find a site by search may need the same robustness fixes as in #50/#53.
4. **SEL rules diff:** run `test/sel-rules-diff.test.ts`, which reads terrain through the same generated JS. With
   PR #54's float tolerance it should still show 0 differences.
5. **Visual check:** look in the browser (overview camera) to confirm the coast closes inside the square, and check
   that the ocean, beaches and the horizon mountains look right at the lowest and highest sea levels.
6. **Retraining:** the rules changed (terrain), so regenerate the training data and retrain (AGENTS.md §3).

## Full proposed diff (`src/sel/hair_trigger_ballistics.sel`, against hair-trigger origin/main 185df03; same as branch `feat/island-coastline`)

```diff
diff --git a/src/sel/hair_trigger_ballistics.sel b/src/sel/hair_trigger_ballistics.sel
index 4b8bd33..a395aab 100644
--- a/src/sel/hair_trigger_ballistics.sel
+++ b/src/sel/hair_trigger_ballistics.sel
@@ -11,7 +11,10 @@ max_grad_troop     = 1.15
 
 -- Seeded & Constant-Randomized 2,800m x 2,400m (2.8 km) Sub-Continental Volcanic Landmass & Outer Sea-Stacks terrain_seeded(x, z, seed, c0, c1, c2) -> R:
 --   West Fortress & Metropolis around x = -580m, East Fortress & Metropolis around x = +580m (1.16 km trans-continental ballistic range!)
-terrain_seeded(x, z, seed, c0, c1, c2) = (23.0 + 4.2 * sin(seed * 1.13)) * exp(-(((x + 580.0 + 22.0 * cos(seed * 0.71)) / 92.0)^2 + ((z + 24.0 * sin(seed * 0.53) - 0.5 * c2) / 195.0)^2)) + (23.5 + 4.2 * cos(seed * 1.37)) * exp(-(((x - 580.0 + 22.0 * sin(seed * 0.83)) / 92.0)^2 + ((z - 24.0 * cos(seed * 0.61) + 0.5 * c2) / 195.0)^2)) + c0 * (30.0 + 42.0 * sin(seed * 2.71)) * exp(-(((x + 135.0 * sin(seed * 1.73)) / (95.0 + 38.0 * cos(seed * 1.19)))^2 + ((z + 110.0 * cos(seed * 1.91) + c2) / (130.0 + 46.0 * sin(seed * 1.43)))^2)) + c0 * (26.0 + 28.0 * cos(seed * 3.17)) * exp(-(((x - 165.0 * cos(seed * 2.09)) / 108.0)^2 + ((z - 118.0 * sin(seed * 2.31) - c2) / 145.0)^2)) - (42.0 + 6.5 * cos(seed * 1.57)) * exp(-(((x + 315.0 + 32.0 * sin(seed * 1.29)) / 108.0)^2 + ((z - 165.0 - 24.0 * cos(seed * 0.97)) / 145.0)^2)) - (42.0 + 6.5 * sin(seed * 1.83)) * exp(-(((x - 315.0 - 32.0 * cos(seed * 1.47)) / 108.0)^2 + ((z + 165.0 + 24.0 * sin(seed * 1.07)) / 145.0)^2)) - (64.0 + 8.5 * sin(seed * 2.05)) * exp(-(((x - 85.0 * sin(seed * 1.11)) / 360.0)^2 + ((z - 540.0 - 35.0 * cos(seed * 1.39)) / 185.0)^2)) - (56.0 + 7.5 * cos(seed * 2.43)) * exp(-(((x + 85.0 * cos(seed * 1.23)) / 320.0)^2 + ((z + 235.0 + 28.0 * sin(seed * 1.63)) / 120.0)^2)) + c0 * (74.0 + 168.0 * (0.5 + 0.5 * sin(seed * 2.23))) * exp(-(((x + 560.0 + 240.0 * sin(seed * 1.61)) / (135.0 + 58.0 * cos(seed * 2.41)))^2 + ((z + 495.0 + 155.0 * cos(seed * 1.41)) / (128.0 + 48.0 * sin(seed * 1.89)))^2)) + c0 * (68.0 + 186.0 * (0.5 + 0.5 * cos(seed * 2.57))) * exp(-(((x + 275.0 * cos(seed * 1.97)) / (148.0 + 64.0 * sin(seed * 2.13)))^2 + ((z + 530.0 + 150.0 * sin(seed * 1.67)) / (138.0 + 54.0 * cos(seed * 2.29)))^2)) + c0 * (72.0 + 172.0 * (0.5 + 0.5 * sin(seed * 2.89 + 1.1))) * exp(-(((x - 560.0 + 240.0 * cos(seed * 2.81)) / (135.0 + 58.0 * sin(seed * 1.79)))^2 + ((z + 485.0 + 155.0 * sin(seed * 2.03)) / (128.0 + 48.0 * cos(seed * 1.53)))^2)) + c0 * (56.0 + 128.0 * (0.5 + 0.5 * cos(seed * 3.41))) * exp(-(((x + 785.0 + 95.0 * sin(seed * 2.63)) / 142.0)^2 + ((z + 145.0 * cos(seed * 1.33) + c2) / 195.0)^2)) + c0 * (56.0 + 132.0 * (0.5 + 0.5 * sin(seed * 3.67))) * exp(-(((x - 785.0 + 95.0 * cos(seed * 2.47)) / 142.0)^2 + ((z - 145.0 * sin(seed * 1.51) - c2) / 195.0)^2)) + c0 * (44.0 + 124.0 * (0.5 + 0.5 * sin(seed * 3.11))) * exp(-(((x + 280.0 + 185.0 * sin(seed * 2.37)) / 122.0)^2 + ((z + 345.0 + 125.0 * cos(seed * 2.73)) / 116.0)^2)) + c0 * (44.0 + 128.0 * (0.5 + 0.5 * cos(seed * 3.37))) * exp(-(((x - 280.0 + 185.0 * cos(seed * 2.53)) / 122.0)^2 + ((z + 335.0 + 125.0 * sin(seed * 2.91)) / 116.0)^2)) + c0 * (46.0 + 120.0 * (0.5 + 0.5 * cos(seed * 1.93))) * exp(-(((x + 375.0 + 205.0 * cos(seed * 1.69)) / 138.0)^2 + ((z - 445.0 + 125.0 * sin(seed * 2.17)) / 128.0)^2)) + c0 * (46.0 + 122.0 * (0.5 + 0.5 * sin(seed * 2.11))) * exp(-(((x - 375.0 + 205.0 * sin(seed * 1.87)) / 138.0)^2 + ((z - 435.0 + 125.0 * cos(seed * 2.33)) / 128.0)^2)) + c1 * 11.2 * sin(0.011 * c1 * (x * cos(seed * 0.77) - z * sin(seed * 0.77)) + seed * 1.7) * cos(0.014 * c1 * (x * sin(seed * 0.77) + z * cos(seed * 0.77)) - seed * 1.3) + c1 * 5.8 * sin(0.031 * c1 * x - 0.027 * c1 * z + seed * 2.3) + 2.4 * cos(0.078 * x + 0.072 * z - seed * 0.9) + 1.15 * sin(0.16 * x - 0.14 * z + seed * 1.4) + 9.5 - 42.0 * (1.0 - exp(-(((((x + 115.0 * sin(0.0045 * z + seed * 1.31) + 64.0 * cos(0.009 * z - seed * 0.73)) / 1120.0)^2) + (((z + 105.0 * cos(0.0045 * x - seed * 1.17) + 58.0 * sin(0.0095 * x + seed * 0.89)) / 940.0)^2))^3)))
+-- Island stencil: the last term is a seeded, domain-warped super-Gaussian falloff (radii 1120 x 940 m, +-10% per seed,
+-- warp lobes up to ~350 m) that sinks the edges up to 165 m below the island datum (was 42 m), so even the lowest
+-- regional sea level (HT_SEA) leaves an organic coastline instead of land filling the square terrain to its edges.
+terrain_seeded(x, z, seed, c0, c1, c2) = (23.0 + 4.2 * sin(seed * 1.13)) * exp(-(((x + 580.0 + 22.0 * cos(seed * 0.71)) / 92.0)^2 + ((z + 24.0 * sin(seed * 0.53) - 0.5 * c2) / 195.0)^2)) + (23.5 + 4.2 * cos(seed * 1.37)) * exp(-(((x - 580.0 + 22.0 * sin(seed * 0.83)) / 92.0)^2 + ((z - 24.0 * cos(seed * 0.61) + 0.5 * c2) / 195.0)^2)) + c0 * (30.0 + 42.0 * sin(seed * 2.71)) * exp(-(((x + 135.0 * sin(seed * 1.73)) / (95.0 + 38.0 * cos(seed * 1.19)))^2 + ((z + 110.0 * cos(seed * 1.91) + c2) / (130.0 + 46.0 * sin(seed * 1.43)))^2)) + c0 * (26.0 + 28.0 * cos(seed * 3.17)) * exp(-(((x - 165.0 * cos(seed * 2.09)) / 108.0)^2 + ((z - 118.0 * sin(seed * 2.31) - c2) / 145.0)^2)) - (42.0 + 6.5 * cos(seed * 1.57)) * exp(-(((x + 315.0 + 32.0 * sin(seed * 1.29)) / 108.0)^2 + ((z - 165.0 - 24.0 * cos(seed * 0.97)) / 145.0)^2)) - (42.0 + 6.5 * sin(seed * 1.83)) * exp(-(((x - 315.0 - 32.0 * cos(seed * 1.47)) / 108.0)^2 + ((z + 165.0 + 24.0 * sin(seed * 1.07)) / 145.0)^2)) - (64.0 + 8.5 * sin(seed * 2.05)) * exp(-(((x - 85.0 * sin(seed * 1.11)) / 360.0)^2 + ((z - 540.0 - 35.0 * cos(seed * 1.39)) / 185.0)^2)) - (56.0 + 7.5 * cos(seed * 2.43)) * exp(-(((x + 85.0 * cos(seed * 1.23)) / 320.0)^2 + ((z + 235.0 + 28.0 * sin(seed * 1.63)) / 120.0)^2)) + c0 * (74.0 + 168.0 * (0.5 + 0.5 * sin(seed * 2.23))) * exp(-(((x + 560.0 + 240.0 * sin(seed * 1.61)) / (135.0 + 58.0 * cos(seed * 2.41)))^2 + ((z + 495.0 + 155.0 * cos(seed * 1.41)) / (128.0 + 48.0 * sin(seed * 1.89)))^2)) + c0 * (68.0 + 186.0 * (0.5 + 0.5 * cos(seed * 2.57))) * exp(-(((x + 275.0 * cos(seed * 1.97)) / (148.0 + 64.0 * sin(seed * 2.13)))^2 + ((z + 530.0 + 150.0 * sin(seed * 1.67)) / (138.0 + 54.0 * cos(seed * 2.29)))^2)) + c0 * (72.0 + 172.0 * (0.5 + 0.5 * sin(seed * 2.89 + 1.1))) * exp(-(((x - 560.0 + 240.0 * cos(seed * 2.81)) / (135.0 + 58.0 * sin(seed * 1.79)))^2 + ((z + 485.0 + 155.0 * sin(seed * 2.03)) / (128.0 + 48.0 * cos(seed * 1.53)))^2)) + c0 * (56.0 + 128.0 * (0.5 + 0.5 * cos(seed * 3.41))) * exp(-(((x + 785.0 + 95.0 * sin(seed * 2.63)) / 142.0)^2 + ((z + 145.0 * cos(seed * 1.33) + c2) / 195.0)^2)) + c0 * (56.0 + 132.0 * (0.5 + 0.5 * sin(seed * 3.67))) * exp(-(((x - 785.0 + 95.0 * cos(seed * 2.47)) / 142.0)^2 + ((z - 145.0 * sin(seed * 1.51) - c2) / 195.0)^2)) + c0 * (44.0 + 124.0 * (0.5 + 0.5 * sin(seed * 3.11))) * exp(-(((x + 280.0 + 185.0 * sin(seed * 2.37)) / 122.0)^2 + ((z + 345.0 + 125.0 * cos(seed * 2.73)) / 116.0)^2)) + c0 * (44.0 + 128.0 * (0.5 + 0.5 * cos(seed * 3.37))) * exp(-(((x - 280.0 + 185.0 * cos(seed * 2.53)) / 122.0)^2 + ((z + 335.0 + 125.0 * sin(seed * 2.91)) / 116.0)^2)) + c0 * (46.0 + 120.0 * (0.5 + 0.5 * cos(seed * 1.93))) * exp(-(((x + 375.0 + 205.0 * cos(seed * 1.69)) / 138.0)^2 + ((z - 445.0 + 125.0 * sin(seed * 2.17)) / 128.0)^2)) + c0 * (46.0 + 122.0 * (0.5 + 0.5 * sin(seed * 2.11))) * exp(-(((x - 375.0 + 205.0 * sin(seed * 1.87)) / 138.0)^2 + ((z - 435.0 + 125.0 * cos(seed * 2.33)) / 128.0)^2)) + c1 * 11.2 * sin(0.011 * c1 * (x * cos(seed * 0.77) - z * sin(seed * 0.77)) + seed * 1.7) * cos(0.014 * c1 * (x * sin(seed * 0.77) + z * cos(seed * 0.77)) - seed * 1.3) + c1 * 5.8 * sin(0.031 * c1 * x - 0.027 * c1 * z + seed * 2.3) + 2.4 * cos(0.078 * x + 0.072 * z - seed * 0.9) + 1.15 * sin(0.16 * x - 0.14 * z + seed * 1.4) + 9.5 - 165.0 * (1.0 - exp(-(((((x + 115.0 * sin(0.0045 * z + seed * 1.31) + 64.0 * cos(0.009 * z - seed * 0.73) + 170.0 * sin(0.0019 * z + seed * 0.61)) / (1120.0 * (1.0 + 0.10 * sin(seed * 0.47))))^2) + (((z + 105.0 * cos(0.0045 * x - seed * 1.17) + 58.0 * sin(0.0095 * x + seed * 0.89) + 150.0 * cos(0.0021 * x - seed * 0.79)) / (940.0 * (1.0 + 0.10 * cos(seed * 0.53))))^2))^3)))
 
 terrain(x, z) = terrain_seeded(x, z, 0.0, 1.0, 1.0, 0.0)
 
```
