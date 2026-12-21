# ct

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/ct/README.md) &middot; [`ct/ct.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/ct/ct.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/ct/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/ct/ct.png" width="440" alt="ct, drawn by sel"></a> | <img src="ct.png" width="440" alt="ct, drawn by sel2metal"> |

**ct** — computed tomography: Beer–Lambert, the Radon transform, filtered backprojection, and the argmin that replaces it.

Check: every route matches an independent NumPy/SciPy reference, and nonnegative TV halves the RMSE.

*argmin tvct: objective 1.66656 via lbfgs(55), converged, ||grad||_inf 5.1e-04  (0.50 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ct` | CT reconstruction, 48x48: ridge then total variation | **0.69 s** | 5.74 s | **8.37x** | **0.48 s** | 4.13 s (`8.67x`) | 0.63 s | `PASS 8.0e-15 <= 2e-03` |

```math
\min_{x}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\tfrac{\lambda_2}{2}\|x\|^2\qquad\min_{x\ge 0}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\lambda_{\mathrm{TV}}\mathrm{TV}_\epsilon(x),\qquad p=-\log(I/I_0),\ \ w=I/I_0
```

<img src="ct.png" width="760" alt="ct">

<details><summary>live-imported <code>ct/ct.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
p       = -log(I / I0)

A[v, t, i, j] = max(0, 1 - abs(c[j] cos(th[v]) + c[i] sin(th[v]) - s[t]))
proj(x)[v, t] = A[v, t, i, j] x[i, j]
back(q)[i, j] = (pi / V) A[v, t, i, j] q[v, t]

H[t, r] = h(abs(s[t] - s[r]))
h(n)    = (n = 0) * 0.25 - (sin(pi n / 2) / (pi max(n, 1)))^2
blur    = back(p)
fbp     = back(p H)

fid(x)  = 0.5 sum(I / I0 * (proj(x) - p)^2)
tv(x)   = +[i: 0..m-2, j: 0..m-2]
          sqrt((x[i+1, j] - x[i, j])^2 + (x[i, j+1] - x[i, j])^2 + eps)

ridge   = @[x: [m, m]]      fid(x) + 0.5 l2 sum(x^2)
tvct    = @[x: [m, m] >= 0] fid(x) + ltv tv(x)

ridge via newton
tvct  via lbfgs
```

</details>
