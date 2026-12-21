# transport

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/transport/README.md) &middot; [`transport/transport.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/transport/transport.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/transport/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/transport/transport.png" width="440" alt="transport, drawn by sel"></a> | <img src="transport.png" width="440" alt="transport, drawn by sel2metal"> |

**transport** — entropic optimal transport by its concave dual: 4,000 duals against a 3.96-million-entry kernel in ~2 s.

Check: matches a log-domain Sinkhorn fixed point entrywise.

*argmax plan: objective 0.157408 via lbfgs(2500), stationary, ||grad||_inf 1.5e-10  (0.23 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `transport` | entropic optimal transport, 2200 x 1800 points | **16.6 s** | 2.82 s | **0.17x** | **16.3 s** | 0.99 s (`0.06x`) | 34.8 s | `PASS 2.3e-09 <= 1e-05` |

```math
\max_{f,\,g}\ f^{ \top}a+g^{ \top}b-\epsilon\sum_{i,j}a_i\,b_j\,e^{(f_i+g_j-c_{ij})/\epsilon},\qquad c_{ij}=\|X_i-Y_j\|^2\quad\text{(entropic optimal transport, dual)}
```

<img src="transport.png" width="760" alt="transport">

<details><summary>live-imported <code>transport/transport.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
cost[i, j] = ||X[i] - Y[j]||^2

plan = @+[f: [n], g: [m]] f . a + g . b
         - eps (+[i] +[j] a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps))
plan via lbfgs

P[i, j] = a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps)
ot      = +[i] +[j] P[i, j] cost[i, j]

halfway[i] = 0.5 X[i] + 0.5 (+[j] P[i, j] Y[j]) / (+[j] P[i, j])
picture[r: 0..80, c: 0..80] = +[i] a[i] exp(-((halfway[i, 0] - (c / 40 - 1))^2 + (halfway[i, 1] - (r / 40 - 1))^2) / 0.0008)
```

</details>
