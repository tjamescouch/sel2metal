# pendulum

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/pendulum/README.md) &middot; [`pendulum/pendulum.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/pendulum/pendulum.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/pendulum/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/pendulum/pendulum.png" width="440" alt="pendulum, drawn by sel"></a> | <img src="pendulum.png" width="440" alt="pendulum, drawn by sel2metal"> |

**pendulum** — an ODE as an argmin.

Check: RK45 dots on every curve.

*argmin swing: objective 1.47931e-07 via AL[newton(30)], stationary, ||grad||_inf 6.7e-13, violation 1.4e-14  (22.9 ms) · backend `cpu-accelerate-f64`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `pendulum` | a damped pendulum's swing from 2.4 rad over 20 s | **30.4 ms** | 6.16 s | **202.50x** | **20.2 ms** | 3.83 s (`189.70x`) | 7.5 ms | `PASS 2.2e-15 <= 1e-03` |

```math
\min_{\theta}\ \int_0^{20}\big(\theta''(t) + c\,\theta'(t) + \sin\theta(t)\big)^2\,dt,\qquad \theta(0)=\theta_0,\ \ \theta'(0)=0
```

<img src="pendulum.png" width="760" alt="pendulum">

<details><summary>live-imported <code>pendulum/pendulum.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
c   = 0.25
th0 = 2.4

swing = @[th: R -> R] int[t: 0..20] (th''(t) + c th'(t) + sin(th(t)))^2
          st  th(0) = th0,  th'(0) = 0
swing via lsq disc th: cheb(48)
```

</details>
