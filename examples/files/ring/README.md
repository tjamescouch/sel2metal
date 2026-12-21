# ring

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/ring/README.md) &middot; [`ring/ring.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/ring/ring.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/ring/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/ring/ring.png" width="440" alt="ring, drawn by sel"></a> | <img src="ring.png" width="440" alt="ring, drawn by sel2metal"> |

**ring** — sixteen coupled sites in a circle: the state of least energy, and every other level, from one eigen solve.

Check: the matrix written out by hand, and numpy's eigenvalues to 1e-12.

*argmin ground: objective -0.879142 via eigen, eigen, ||grad||_inf 1.3e-15, violation 1.2e-15  (23.2 ms) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ring` | 16 energy levels of a tight-binding ring (16x16 eigenproblem) | **11.0 ms** | 1.95 s | **176.53x** | **0.63 ms** | 38.8 ms (`61.30x`) | 0.06 ms | `PASS 2.2e-15 <= 1e-12` |

```math
\min_{v}\ v^\top K v\quad\text{s.t.}\quad v^\top v = 1
```

<img src="ring.png" width="760" alt="ring">

<details><summary>live-imported <code>ring/ring.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
n = 16
idx = linspace(0, n - 1, n)
K[i, j] = (2.0 + 0.6 * cos(2 * pi * idx[i] / n)) * (idx[i] = idx[j])
        - (abs(idx[i] - idx[j]) = 1)
        - 0.5 * (abs(idx[i] - idx[j]) = n - 1)
        - 0.15 * cos(0.7 * (idx[i] + idx[j]))

ground = @[v: [n]] v . (K v) st v . v = 1
ground via eigen
```

</details>
