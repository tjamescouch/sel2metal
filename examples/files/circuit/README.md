# circuit

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/circuit/README.md) &middot; [`circuit/rectifier.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/circuit/rectifier.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/circuit/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/circuit/circuit.png" width="440" alt="circuit, drawn by sel"></a> | <img src="circuit.png" width="440" alt="circuit, drawn by sel2metal"> |

**circuit** — four steps into SPICE territory, each one selection: Maxwell's minimum-heat theorem for a resistor ladder, a diode bridge solved as a convex co-content argmin, the rectifier's whole .TRAN as a single function unknown, and a tunnel diode marking where bistability ends the variational story.

Check: ladder == nodal solve == continued fraction (1e-10, heading for the golden-ratio conjugate); bridge |KCL| = 6e-11 with scipy's Newton pinned failing from a start the convex argmin shrugs off; rectifier vs stiff Radau 2.1e-3; both tunnel wells on the load line's roots.

*argmin tran: objective 0.00276425 via lbfgs(300) >> newton(30), stationary, ||grad||_inf 7.8e-12  (1.85 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `rectifier` | half-wave rectifier transient, 801 time points | **0.13 s** | 3.35 s | **25.92x** | **0.12 s** | 1.71 s (`14.32x`) | 0.17 s | `PASS 7.7e-14 <= 5e-03` |

```math
\min_{v}\ \tfrac12\sum_e g_e\,(B^{\mathrm r}v+s^{\mathrm r})_e^2+\sum_d\Big(I_sV_T\big(e^{u_d/V_T}-1\big)-I_s\,u_d\Big),\qquad u=B^{\mathrm d}v+s^{\mathrm d}\quad\text{(the co-content; its stationarity is KCL)}
```

<img src="circuit.png" width="760" alt="circuit">

<details><summary>live-imported <code>circuit/rectifier.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
tran = @[h: R -> R]
  int[t: 0.0..T] (C * vp(t) - isat * (exp((vs(t) - v(t)) / vt) - 1) + v(t) / R)^2
  where v(t)  = t * h(t)
        vp(t) = '[t] v(t)
        vs(t) = Vm * sin(2 * pi * t)

tran via lbfgs(1200) >> newton disc h: cheb(128) quad 300
```

</details>
