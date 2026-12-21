# schmitt

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/schmitt/README.md) &middot; [`schmitt/schmitt.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/schmitt/schmitt.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/schmitt/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/schmitt/schmitt.png" width="440" alt="schmitt, drawn by sel"></a> | <img src="schmitt.png" width="440" alt="schmitt, drawn by sel2metal"> |

**schmitt** — a plain inverting gate and a Schmitt trigger on the same slow noisy ramp, both gate ODEs solved whole; the bistable trigger needs a staged solve, seeded with the memoryless gate's solution, to escape a wrong-switch-time local minimum.

Check: both waveforms match scipy's integration within 0.05 V, the plain gate's transitions carry >1.5 V of excess travel vs <0.05 V for the trigger, and the trigger switches exactly at its own VT+ = 2.01 V and VT− = 1.29 V.

*argmin schmitt: objective 0.0061398 via lbfgs(220), converged, ||grad||_inf 5.5e-04  (2.07 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `schmitt` | switching waveform of a comparator and a Schmitt trigger | **0.68 s** | 11.3 s | **16.55x** | **0.67 s** | 9.72 s (`14.58x`) | 79.3 ms | `PASS 4.4e-13 <= 5e-02` |

```math
\min_{v}\ \int_0^1\big(\tau\,\dot v+v-V_{dd}\,\sigma(G\,(v_+-v_{\mathrm{in}}))\big)^2\,dt,\qquad v_+=(1-\beta)V_{\mathrm{ref}}+\beta v,\quad\sigma(x)=\tfrac12(1+\tanh x)
```

<img src="schmitt.png" width="760" alt="schmitt">

<details><summary>live-imported <code>schmitt/schmitt.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Vdd    = 3.3
Vref   = 1.65
G      = 9.0
tau    = 0.014
beta_s = 0.22

ramp(t)  = 0.25 + 2.8 * (1.0 - sqrt((2.0 * t - 1.0)^2 + 0.004))
noise(t) = 0.14 * sin(2.0 * pi * 15.0 * t) + 0.09 * sin(2.0 * pi * 23.0 * t + 0.7)
vin(t)   = ramp(t) + noise(t)

gate_res(h, beta) =
  int[t: 0.0..1.0] (tau * vp(t) + v(t) - target(t))^2
  where v(t)      = Vdd + t * h(t)
        vp(t)     = '[t] v(t)
        vplus(t)  = (1.0 - beta) * Vref + beta * v(t)
        target(t) = Vdd * 0.5 * (1.0 + tanh(G * (vplus(t) - vin(t))))

plain   = @[h: R -> R] gate_res(h, 0.0)
schmitt = @[h: R -> R] gate_res(h, beta_s)

plain   via lbfgs(1500) >> newton disc h: cheb(256) quad 640
schmitt via lbfgs(1500) >> newton disc h: cheb(256) quad 640

-- xaxis: cycle t
picture[i: 0..600] = Vdd + i / 600 * plain(i / 600)
picture_x[i: 0..600] = i / 600
```

</details>
