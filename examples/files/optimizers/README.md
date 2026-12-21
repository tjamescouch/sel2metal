# optimizers

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/optimizers/README.md) &middot; [`optimizers/optimizers.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/optimizers/optimizers.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/optimizers/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/optimizers/optimizers.png" width="440" alt="optimizers, drawn by sel"></a> | <img src="optimizers.png" width="440" alt="optimizers, drawn by sel2metal"> |

**optimizers** — optimizers written in SEL (<code>via rule(step)</code>), raced down the Rosenbrock valley.

Check: the SEL sgd rule reproduces <code>via sgd</code> exactly.

*argmin fit: objective 7.44071e-10 via rule(500), converged, ||grad||_inf 0.0011  (1.47 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `momentum` | 500 steps of heavy-ball momentum on the Rosenbrock function | **13.6 ms** | 0.97 s | **71.34x** | **1.2 ms** | 80.2 ms (`69.12x`) | 0.90 ms | `PASS 2.7e-15 <= 1e-12` |

```math
\min_{p}\ (1-p_1)^2+100\,(p_2-p_1^2)^2,\qquad x_{k+1}=x_k-\eta\,(\beta\,m_k+\nabla f(x_k)),\ \ m_{k+1}=\beta\,m_k+\nabla f(x_k)
```

<img src="optimizers.png" width="760" alt="optimizers">

<details><summary>live-imported <code>optimizers/optimizers.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
p0 = [-1.5, 1.8]

lo(p) = (1 - p[0])^2 + 100 (p[1] - p[0]^2)^2
g(p)  = '[p] lo(p)

gd(x, gr)     = x - 0.0015 gr
mom(x, gr, m) = (x - 0.0015 (0.95 m + gr), 0.95 m + gr)
sgn(x, gr, m) = (x - 0.01 sign(0.9 m + gr), 0.9 m + gr)

fit = @[p: [2]] lo(p)
fit via rule(mom) steps 500 start p: p0

xg[k: 0..500] = xg[k-1] - 0.0015 g(xg[k-1])
xg[0] = p0

xm[k: 0..500] = xm[k-1] - 0.0015 (0.95 mm[k-1] + g(xm[k-1]))
mm[k: 0..500] = 0.95 mm[k-1] + g(xm[k-1])
xm[0] = p0
mm[0] = [0.0, 0.0]

xs[k: 0..500] = xs[k-1] - 0.01 sign(0.9 ms[k-1] + g(xs[k-1]))
ms[k: 0..500] = 0.9 ms[k-1] + g(xs[k-1])
xs[0] = p0
ms[0] = [0.0, 0.0]

picture = xm
```

</details>
