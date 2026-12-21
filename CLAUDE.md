# sel2metal — working agreements

## Non-negotiables

1. **Zero Python, zero JAX, zero MPSGraph.** `sel2metal` is a self-contained
   C++20 / Objective-C++ compiler linking only macOS system frameworks
   (`Foundation`, `Metal`, `Accelerate`) and `libz`. No Python subprocesses,
   no XLA, no `MPSGraph` black-box autodiff.
2. **One closed Metal emitter (`THESIS.md` T3).** Only `src/msl_codegen.cpp`
   emits Metal Shading Language (`kernel void`) source. Enforced on every build
   by `scripts/check_closed.sh`.
3. **Refuse unsupported constructs by name.** Never drop constraints, options,
   or unhandled AST nodes silently; throw `RefuseError` naming the construct.
4. **Three referees on every build (`THESIS.md` T4).**
   - Native parser round-trip (`parse(to_ascii(parse(src))) == parse(src)`) across
     `sel`'s 90-file examples corpus.
   - Analytical Tensor SSA reverse-mode AD (`VJP`) checked against central
     finite differences (`< 1e-8`).
   - Metal GPU execution (`f32` and `df64` double-float) held against the
     `Accelerate` `float64` reference and independent mathematical certificates
     (normal equations, KKT complementary slackness, exact softmax attention).
   - A missing GPU never passes silently when `SEL2METAL_REQUIRE_GPU=1`.
5. **Planted-bug falsifiability.** Every referee must turn red when a VJP sign,
   temperature, scan lag, or kernel constant is nudged.

## Commands

- `make` — build `build/sel2metal`
- `make test` — compile and run the full C++20 verification suite + `check-closed`
- `SEL2METAL_REQUIRE_GPU=1 make test` — enforce live Apple Silicon Metal GPU execution
- `./build/sel2metal emit examples/attn.sel` — emit standalone `.metal` shaders
- `./build/sel2metal run examples/ols.sel` — solve and print a certified witness
