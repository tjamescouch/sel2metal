# tline

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/tline/README.md) &middot; [`tline/line.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/tline/line.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/tline/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/tline/tline.png" width="440" alt="tline, drawn by sel"></a> | <img src="tline.png" width="440" alt="tline, drawn by sel2metal"> |

**tline** — the argmins hiding in the telegrapher's equations: the coax's Z0 as a ratio of two energy argmins (Dirichlet and its magnetostatic dual), the lossy line's steady state as one least-squares selection, single-stub matching walked on an actual Smith chart to its center, and broadband matching as a minimax selection pressed against Fano's integral limit.

Check: C and L on the log closed forms (2.2e-9 / 6.7e-11) with LC = mu eps; Z_in on the tanh transformation and the standing wave on the two-wave form (2.2e-16 / 4.2e-16); the stub argmin on the Smith chart's own solution at |Gamma| = 6e-32; the minimax equal to 60-start Nelder-Mead (3.4e-9), above Fano's floor, within the integral budget.

*argmin line: objective 1.16514e-28 via AL[lbfgs(2500) >> newton(30)], stationary, ||grad||_inf 1.4e-13, violation 5.5e-15  (4.06 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `fano` | broadband matching network: minimax gain over a band | **15.2 ms** | 1.38 s | **90.58x** | **6.0 ms** | 0.28 s (`47.50x`) | 0.89 s | `PASS 1.5e-09 <= 2e-04` |

```math
\min_{f}\ \int_a^b\pi\,r\,f'(r)^2\,dr\quad\text{s.t.}\quad f(a)=1,\ f(b)=0\qquad\text{(the coax potential; }C\text{ and }L\text{ fall out of the minimum)}
```

<img src="tline.png" width="760" alt="tline">

<details><summary>live-imported <code>tline/line.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
line = @[vr: R -> R, vi: R -> R, ir: R -> R, ii: R -> R]
  int[z: 0..l] (
      (('[z] vr(z)) + R * ir(z) - om * L * ii(z))^2
    + (('[z] vi(z)) + R * ii(z) + om * L * ir(z))^2
    + (('[z] ir(z)) + G * vr(z) - om * C * vi(z))^2
    + (('[z] ii(z)) + G * vi(z) + om * C * vr(z))^2)
  st vr(0) = 1, vi(0) = 0,
     vr(l) = Rl * ir(l) - Xl * ii(l),
     vi(l) = Rl * ii(l) + Xl * ir(l)
line via lbfgs >> newton disc vr: cheb(24) disc vi: cheb(24) disc ir: cheb(24) disc ii: cheb(24) quad 64
```

</details>
