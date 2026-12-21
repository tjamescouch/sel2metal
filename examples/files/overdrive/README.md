# overdrive

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/overdrive/README.md) &middot; [`overdrive/overdrive.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/overdrive/overdrive.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/overdrive/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/overdrive/overdrive.png" width="440" alt="overdrive, drawn by sel"></a> | <img src="overdrive.png" width="440" alt="overdrive, drawn by sel2metal"> |

**overdrive** — a Tube Screamer-style op-amp diode clipper, the whole cycle as one KCL least-squares selection with a periodicity constraint, rendered to a playable note (<a href="files/overdrive/overdrive.wav">overdrive.wav</a>).

Check: the waveform matches scipy's integration of the same ODE to its periodic steady state (~2e-5), the clean gain lands on the RC closed form to 1%, THD climbs 9.4% → 17.9% with drive, and every even harmonic sits at the −100 dB floor.

*argmin overdrive: objective 1.44467e-12 via AL[lbfgs(250) >> newton(30)], stationary, ||grad||_inf 5.0e-14, violation 1.2e-14  (5.37 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `overdrive` | periodic steady state of a clipping op-amp circuit | **0.50 s** | 10.0 s | **20.12x** | **0.49 s** | 7.93 s (`16.27x`) | 68.1 ms | `PASS 1.6e-15 <= 2e-03` |

```math
\min_{u}\ \int_0^1\Big(\tfrac{v_{\mathrm{in}}-v_-}{R_{\mathrm{in}}}+\tfrac{v_{\mathrm{out}}-v_-}{R_f}+i_D(v_{\mathrm{out}}-v_-)+C_f\tfrac{d}{dt}(v_{\mathrm{out}}-v_-)\Big)^2dt\ \ \text{s.t.}\ u(0)=u(1),\qquad v_-=\tfrac{u}{A},\ v_{\mathrm{out}}=-V_{\mathrm{rail}}\tanh\tfrac{u}{V_{\mathrm{rail}}}
```

<img src="overdrive.png" width="760" alt="overdrive">

<details><summary>live-imported <code>overdrive/overdrive.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Vin   = 0.25
Rin   = 1.0
Rf    = 10.0
Cf    = 0.04
A     = 500.0
Vrail = 4.5
Is    = 1e-6
nVt   = 0.048

vin(t) = Vin * sin(2.0 * pi * t)
i_diode(vd) = 2.0 * Is * sinh(0.95 * tanh(vd / 0.95) / nVt)

overdrive = @[u: R -> R]
  int[t: 0.0..1.0] (
    (vin(t) - u(t) / A) / Rin
    + (vout(t) - u(t) / A) / Rf
    + i_diode(vout(t) - u(t) / A)
    + Cf * dvdf(t)
  )^2
  st u(0) = u(1)
  where vout(t) = -Vrail * tanh(u(t) / Vrail)
        vd(t)   = vout(t) - u(t) / A
        dvdf(t) = '[t] vd(t)

overdrive via lbfgs(600) >> newton disc u: cheb(128) quad 320
```

</details>
