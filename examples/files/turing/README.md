# turing

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/turing/README.md) &middot; [`turing/turing.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/turing/turing.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/turing/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/turing/turing.png" width="440" alt="turing, drawn by sel"></a> | <img src="turing.png" width="440" alt="turing, drawn by sel2metal"> |

**turing** — Gray–Scott reaction–diffusion: two coupled recurrences, 3,500 steps as one scan.

Check: the scan matches a numpy loop to 4e-15, and the feed/kill rates are recovered to ten digits by differentiating through the rollout.

*evaluated picture [128, 128]  (11.2 s, cpu-accelerate-f64) · backend `cpu-accelerate-f64`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `turing` | Gray-Scott reaction-diffusion, 128x128, 400 explicit steps | **0.35 s** | 2.54 s | **7.17x** | **0.32 s** | 1.53 s (`4.72x`) | 52.7 ms | `PASS 2.4e-15 <= 1e-11` |

```math
u_t=D_u\Delta u-uv^2+f(1-u),\quad v_t=D_v\Delta v+uv^2-(f{+}k)v;\qquad\min_{f,k\ge0}\ \sum_{ij}\big(u^{f,k}-u\big)^2+\big(v^{f,k}-v\big)^2\ \ \text{at }t=T_0{+}W
```

<img src="turing.png" width="760" alt="turing">

<details><summary>live-imported <code>turing/turing.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
A[i: 0..n-1, j: 0..n-1] = (j = mod(i + 1, n)) * 1.0 + (j = mod(i - 1, n)) - 2 (i = j)

U[t: 0..T] = U[t-1] + dt (Du (A U[t-1] + U[t-1] A) - U[t-1] * V[t-1]^2 + f (1 - U[t-1]))
V[t: 0..T] = V[t-1] + dt (Dv (A V[t-1] + V[t-1] A) + U[t-1] * V[t-1]^2 - (f + k) V[t-1])
U[0] = U0
V[0] = V0

fit = @[th: [2] >= 0] +[i] +[j] ((Uf[W, i, j] - U[T0 + W, i, j])^2
                                 + (Vf[W, i, j] - V[T0 + W, i, j])^2)
  where Uf[t: 0..W] = Uf[t-1] + dt (Du (A Uf[t-1] + Uf[t-1] A) - Uf[t-1] * Vf[t-1]^2 + th[0] (1 - Uf[t-1]))
        Vf[t: 0..W] = Vf[t-1] + dt (Dv (A Vf[t-1] + Vf[t-1] A) + Uf[t-1] * Vf[t-1]^2 - (th[0] + th[1]) Vf[t-1])
        Uf[0] = U[T0]
        Vf[0] = V[T0]
fit via lbfgs start th: th0

picture = V[T]
```

</details>
