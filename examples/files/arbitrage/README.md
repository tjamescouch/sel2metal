# arbitrage

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/arbitrage/README.md) &middot; [`arbitrage/arbitrage.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/arbitrage/arbitrage.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/arbitrage/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/arbitrage/arbitrage.png" width="440" alt="arbitrage, drawn by sel"></a> | <img src="arbitrage.png" width="440" alt="arbitrage, drawn by sel2metal"> |

**arbitrage** — free money in a table of currency quotes, or the fair prices that prove there is none.

Check: the two selections meet, scipy's linear program agrees, and every round trip is multiplied out in exact fractions.

*max trade: objective 0.00399736 via AL[lbfgs(2500)], stationary, ||grad||_inf 1.4e-13, violation 5.8e-11  (0.12 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `arbitrage` | currency arbitrage LP, 4 currencies (16 unknowns) | **12.0 ms** | 2.72 s | **226.70x** | **1.3 ms** | 0.30 s (`226.70x`) | 0.62 ms | `PASS 2.0e-13 <= 2e-07` |

```math
\max_{0\le x\le 1}\ \sum_{ij}(G_{ij}-1)\,x_{ij}\ \ \text{s.t.}\ \ \sum_i G_{ij}x_{ij}\ge\sum_i x_{ji}\qquad=\qquad\min_{p\ge 1}\ \sum_{ij}\big(G_{ij}\,p_j-p_i\big)_+
```

<img src="arbitrage.png" width="760" alt="arbitrage">

<details><summary>live-imported <code>arbitrage/arbitrage.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Q = [[1.0,        0.908909,   0.787165,  149.194],
     [1.09978,    1.0,        0.870037,  164.081],
     [1.26962,    1.14823,    1.0,       189.42],
     [0.00669732, 0.00608725, 0.0052719, 1.0]]

worth = [1, 1.10, 1.27, 0.0067]
G[i, j] = (1 - (i = j)) Q[i, j] worth[j] / worth[i]

o = [1, 1, 1, 1]
trade = ^[x: [4, 4]] +[i, j] (G[i, j] - 1) x[i, j]
  st o (G * x) - x o >= 0, x >= 0, x <= 1
trade via lbfgs

fair = @[p: [4], s: [4, 4]] +[i, j] s[i, j]
  st s >= gap, s >= 0, p >= 1
  where gap[i, j] = G[i, j] p[j] - p[i]
fair via lbfgs
```

</details>
