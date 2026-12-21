# frontier

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/frontier/README.md) &middot; [`frontier/frontier.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/frontier/frontier.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/frontier/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/frontier/frontier.png" width="440" alt="frontier, drawn by sel"></a> | <img src="frontier.png" width="440" alt="frontier, drawn by sel2metal"> |

**frontier** — Markowitz portfolio selection: the frontier traced by one sweep of constrained argmins.

Check: every portfolio matches its closed form (KKT, two-fund, tangency), and the long-only mandate matches scipy.

*argmin long: objective 0.0167992 via AL[lbfgs(2500)], stationary, ||grad||_inf 1.9e-14, violation 3.4e-10  (94.4 ms) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `frontier` | long-only mean-variance frontier, 8 assets, 12 target returns | **31.3 ms** | 4.43 s | **141.40x** | **18.2 ms** | 2.06 s (`113.20x`) | 24.6 ms | `PASS 6.7e-09 <= 1e-04` |

```math
\min_{w}\ w^{ \top}\Sigma\,w\quad\text{s.t.}\quad\textstyle\sum_i w_i=1,\ \ w^{ \top}\mu=r_t\qquad\qquad\max_{w}\ \frac{w^{ \top}\mu-r_f}{\sqrt{w^{ \top}\Sigma\,w}}\quad\text{s.t.}\quad\textstyle\sum_i w_i=1
```

<img src="frontier.png" width="760" alt="frontier">

<details><summary>live-imported <code>frontier/frontier.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
port = @[w: [N]] w . (S w)
  st +[i] w[i] = 1, w . mu = rt
port via lbfgs

long = @[w: [N] >= 0] w . (S w)
  st +[i] w[i] = 1, w . mu = rt
long via lbfgs

sharpe = @+[w: [N]] (w . mu - rf) / sqrt(w . (S w))
  st +[i] w[i] = 1
sharpe via lbfgs
```

</details>
