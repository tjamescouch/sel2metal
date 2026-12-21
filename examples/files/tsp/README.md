# tsp

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/tsp/README.md) &middot; [`tsp/tsp.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/tsp/tsp.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/tsp/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/tsp/tsp.png" width="440" alt="tsp, drawn by sel"></a> | <img src="tsp.png" width="440" alt="tsp, drawn by sel2metal"> |

**tsp** — the travelling salesman by annealed elastic net: a continuous relaxation of a combinatorial problem, warm-started through 25 shrinking temperatures.

Check: 0.4% from 2-opt's best of 20 on 40 cities; against brute force on ten 8-city instances it finds 4 exact optima and misses by up to 20% — the relaxation is not exact, and the captions say so.

*argmin net: objective -1.3594 via lbfgs(2500), stationary, ||grad||_inf 2.3e-09  (0.20 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `tsp` | travelling salesman, 40 cities: tour length | **0.45 s** | 9.98 s | **22.37x** | **0.43 s** | 8.79 s (`20.31x`) | 0.26 s | `DIFF 1.6e-01 <= 2e-02` |

```math
\min_{y}\ \beta\,\overline{\|y_{j+1}-y_j\|^2}-\alpha\,\overline{\mathrm{lse}_j\big(-\|C_i-y_j\|^2/2\kappa^2\big)}\qquad\text{(an elastic net pulled onto the cities)}
```

<img src="tsp.png" width="760" alt="tsp">

<details><summary>live-imported <code>tsp/tsp.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
n = 40
M = 100
k = 0.05
a = 1.0
b = 2.0
frac(s) = s - floor(s)
C[i: 0..n-1, j: 0..1] = frac(sin(12.9898 * i + 78.233 * j + 1.0) * 43758.5453)
cx = mean(C[:, 0])
cy = mean(C[:, 1])
y0[j: 0..M-1, d: 0..1] = select(d < 0.5, cx + 0.1 * cos(2 * pi * j / M),
                                cy + 0.1 * sin(2 * pi * j / M))

net = @[y: [M, 2]] b * mean(seg) - a * mean(att)
  where D[i: 0..n-1, j: 0..M-1] = (C[i, 0] - y[j, 0])^2 + (C[i, 1] - y[j, 1])^2
        att[i: 0..n-1] = logsumexp(-D[i, :] / (2 k^2))
        seg[j: 0..M-1] = (y[mod(j + 1, M), 0] - y[j, 0])^2 + (y[mod(j + 1, M), 1] - y[j, 1])^2
net via lbfgs start y: y0
```

</details>
