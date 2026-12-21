# paths

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/paths/README.md) &middot; [`paths/paths.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/paths/paths.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/paths/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/paths/paths.png" width="440" alt="paths, drawn by sel"></a> | <img src="paths.png" width="440" alt="paths, drawn by sel2metal"> |

**paths** — pathfinding as a selection: the cost-to-goal field is one argmax (the LP dual of shortest path), and A*, Dijkstra and a Bellman recurrence are fast ways of reaching it.

Check: the recurrence, Dijkstra, scipy's LP solver and A* all agree to 0.0; the argmax lands 5e-5 away.

*argmax field: objective 62.0168 via AL[lbfgs(2500)], stationary, ||grad||_inf 7.1e-08, violation 5.0e-09  (3.32 s) · backend `cpu-accelerate-f64`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `paths-lp` | shortest-path field on a 32x32 grid, as a linear program | **3.43 s** | 5.69 s | **1.66x** | **3.39 s** | 4.62 s (`1.36x`) | 21.8 ms | `PASS 2.1e-07 <= 2e-03` |
| `paths-bellman` | the same field by value iteration, 96 sweeps | **19.2 ms** | 1.06 s | **55.24x** | **1.3 ms** | 51.9 ms (`40.24x`) | 1.3 ms | `PASS 0.0e+00 <= 1e-09` |

```math
V_k=\min\big(V_{k-1},\ c+\min_{\mathrm{nbrs}}V_{k-1}\big)\qquad\qquad\max_{v}\ \bar v\quad\text{s.t.}\quad v_i-v_j\le c\ \ (j\sim i)
```

<img src="paths.png" width="760" alt="paths">

<details><summary>live-imported <code>paths/paths.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
near(W)[i: 0..n-1, j: 0..n-1] =
  min(min(W[max(i - 1, 0), j], W[min(i + 1, n - 1), j]),
      min(W[i, max(j - 1, 0)], W[i, min(j + 1, n - 1)]))
V[k: 0..K] = min(V[k-1], c + near(V[k-1]))
V[0] = V0
bell = V[K]

up(W)[i: 0..n-1, j: 0..n-1] = W[max(i - 1, 0), j]
dn(W)[i: 0..n-1, j: 0..n-1] = W[min(i + 1, n - 1), j]
lf(W)[i: 0..n-1, j: 0..n-1] = W[i, max(j - 1, 0)]
rt(W)[i: 0..n-1, j: 0..n-1] = W[i, min(j + 1, n - 1)]
field = @+[u: [n, n]] mean(v)
  st v - up(v) <= c, v - dn(v) <= c, v - lf(v) <= c, v - rt(v) <= c
  where v = u * M

field via lbfgs
```

</details>
