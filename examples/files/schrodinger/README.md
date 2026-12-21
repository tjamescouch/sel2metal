# schrodinger

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/schrodinger/README.md) &middot; [`schrodinger/schrodinger.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/schrodinger/schrodinger.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/schrodinger/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/schrodinger/schrodinger.png" width="440" alt="schrodinger, drawn by sel"></a> | <img src="schrodinger.png" width="440" alt="schrodinger, drawn by sel2metal"> |

**schrodinger** — eigenstates as selections: argmin ⟨ψ|H|ψ⟩ st ‖ψ‖ = 1, excited states by one more constraint.

Check: harmonic well exact to 4e-12; the double-well tunnelling pair matches an independent eigensolver.

*argmin w1: objective 0.948253 via AL[newton(30)], stationary, ||grad||_inf 4.6e-14, violation 4.0e-15  (35.7 ms) · backend `cpu-accelerate-f64`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `double-well` | the two lowest levels of a quantum double well | **23.0 ms** | 5.95 s | **258.90x** | **12.7 ms** | 3.07 s (`242.30x`) | 2.9 ms | `PASS 9.6e-13 <= 1e-04` |

```math
\min_{u_0}\ \int_{-6}^{6}\Big(\tfrac12\,u_0'(x)^2 + \tfrac12 x^2\,u_0(x)^2\Big)\,dx\quad\text{s.t.}\quad \int_{-6}^{6} u_0^2 = 1
```

<img src="schrodinger.png" width="760" alt="schrodinger">

<details><summary>live-imported <code>schrodinger/schrodinger.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Vh(x) = 0.5 x^2
Vw(x) = (x^2 - 4)^2 / 8
dpsi(u) = \x. '[x] u(x)

gs(x)   = exp(-x^2 / 2)
sx(x)   = x gs(x)
sxx(x)  = (2 x^2 - 1) gs(x)
sw0(x)  = gs(x - 2) + gs(x + 2)
sw1(x)  = gs(x - 2) - gs(x + 2)

h0 = @[u0: R -> R]
  int[x: -6..6] (0.5 dpsi(u0)(x)^2 + Vh(x) u0(x)^2)
  st int[x: -6..6] u0(x)^2 = 1
h0 via newton disc u0: cheb(48) start u0: gs

h1 = @[u1: R -> R]
  int[x: -6..6] (0.5 dpsi(u1)(x)^2 + Vh(x) u1(x)^2)
  st int[x: -6..6] u1(x)^2 = 1,
     int[x: -6..6] u1(x) u0(x) = 0
h1 via newton disc u1: cheb(48) start u1: sx

h2 = @[u2: R -> R]
  int[x: -6..6] (0.5 dpsi(u2)(x)^2 + Vh(x) u2(x)^2)
  st int[x: -6..6] u2(x)^2 = 1,
     int[x: -6..6] u2(x) u0(x) = 0,
     int[x: -6..6] u2(x) u1(x) = 0
h2 via newton disc u2: cheb(48) start u2: sxx

w0 = @[v0: R -> R]
  int[x: -6..6] (0.5 dpsi(v0)(x)^2 + Vw(x) v0(x)^2)
  st int[x: -6..6] v0(x)^2 = 1
w0 via newton disc v0: cheb(48) start v0: sw0

w1 = @[v1: R -> R]
  int[x: -6..6] (0.5 dpsi(v1)(x)^2 + Vw(x) v1(x)^2)
  st int[x: -6..6] v1(x)^2 = 1,
     int[x: -6..6] v1(x) v0(x) = 0
w1 via newton disc v1: cheb(48) start v1: sw1
```

</details>
