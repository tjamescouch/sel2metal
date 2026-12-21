# chirp

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/chirp/README.md) &middot; [`chirp/chirp.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/chirp/chirp.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/chirp/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/chirp/chirp.png" width="440" alt="chirp, drawn by sel"></a> | <img src="chirp.png" width="440" alt="chirp, drawn by sel2metal"> |

**chirp** — the residuals of a one-mode fit name the mode it is missing; the second fit leaves only the ripple.

Check: scipy's least squares to 1e-6, and a Fourier scan of what each fit leaves.

*argmin two: objective 0.127132 via lbfgs(2500) >> newton(30), stationary, ||grad||_inf 5.4e-13  (1.23 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `chirp` | nonlinear least squares, 160 samples, 8 parameters | **11.8 ms** | 1.43 s | **121.00x** | **2.1 ms** | 0.49 s (`228.60x`) | 2.2 ms | `PASS 5.7e-12 <= 1e-06` |

```math
\min_{a,b,d,\omega}\ \sum_i \Big(y_i - e^{-d\,t_i}\big(a\cos\omega t_i + b\sin\omega t_i\big)\Big)^2
```

<img src="chirp.png" width="760" alt="chirp">

<details><summary>live-imported <code>chirp/chirp.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
t = linspace(0.0, 12.0, 160)
y[i] = exp(-0.18 * t[i]) * cos(2.6 * t[i])
     + 0.42 * exp(-0.12 * t[i]) * sin(5.1 * t[i])
     + 0.04 * sin(17.0 * t[i])

mode(a, b, d, w)[i] = exp(-d * t[i]) * (a * cos(w * t[i]) + b * sin(w * t[i]))

one = @[a: R, b: R, d: R, w: R] +[i] (y[i] - mode(a, b, d, w)[i])^2
one via lbfgs >> newton start a: 1.0, b: 0.0, d: 0.15, w: 2.5

two = @[a: R, b: R, d: R, w: R, p: R, q: R, e: R, z: R]
        +[i] (y[i] - mode(a, b, d, w)[i] - mode(p, q, e, z)[i])^2
two via lbfgs >> newton start a: 1.0, b: 0.0, d: 0.15, w: 2.5, p: 0.0, q: 0.3, e: 0.15, z: 5.0

-- xaxis: t
picture[i: 0..159] = mode(a, b, d, w)[i]
picture_x[i: 0..159] = t[i]
```

</details>
