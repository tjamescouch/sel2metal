# denoise

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/denoise/README.md) &middot; [`denoise/denoise.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/denoise/denoise.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/denoise/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/denoise/denoise.png" width="440" alt="denoise, drawn by sel"></a> | <img src="denoise.png" width="440" alt="denoise, drawn by sel2metal"> |

**denoise** — the denoising family, one line apart; L1 fidelity shrugs off the impulses that pockmark every L2 method.

Check: the quadratic two match exact DCT closed forms, the nonlinear three match scipy.

*argmin l1_tv: objective 236.393 via lbfgs(2500), stationary, ||grad||_inf 6.1e-07  (0.71 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `denoise` | total-variation denoising, 48x48 image | **0.26 s** | 1.92 s | **7.36x** | **0.23 s** | 0.18 s (`0.80x`) | 15.8 ms | `PASS 6.6e-08 <= 5e-03` |

```math
\min_{u}\ \tfrac12\|u-y\|^2+\lambda\,R(u),\quad R\in\big\{\|\nabla u\|^2,\ \|\Delta u\|^2,\ \textstyle\sum|\nabla u|,\ \sum h_\delta(|\nabla u|)\big\};\qquad\min_u\ \|u-y\|_1+\lambda\textstyle\sum|\nabla u|
```

<img src="denoise.png" width="760" alt="denoise">

<details><summary>live-imported <code>denoise/denoise.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
N      = 48
eps    = 1e-4
delta  = 0.06
lam_h1 = 1.5
lam_h2 = 2.0
lam_tv = 0.22
lam_l1 = 0.70

xs[i: 0..N-1] = i / (N - 1)
onrmp(i, j) = 1.0 * (xs[j] < 0.5)
onplt(i, j) = 1.0 * ((i >= 6) * (i <= 19) * (j >= 27) * (j <= 41))
ondsk(i, j) = 1.0 * ((xs[j] - 0.72)^2 + (xs[i] - 0.72)^2 < 0.14^2)
clean[i: 0..N-1, j: 0..N-1] =
  select(ondsk(i, j) > 0, 0.95,
  select(onplt(i, j) > 0, 0.85, onrmp(i, j) * 0.70 * xs[i]))

frac(s)   = s - floor(s)
hsh(i, j, c) = frac(sin(12.9898 * i + 78.233 * j + c) * 43758.5453)
gz(i, j)  = sqrt(0 - 2.0 * log(hsh(i, j, 1.0) * 0.999998 + 1e-6))
            * cos(2.0 * pi * hsh(i, j, 2.0))
imp[i: 0..N-1, j: 0..N-1] = 1.0 * (hsh(i, j, 3.0) < 0.025)
spv(i, j) = select(hsh(i, j, 4.0) < 0.5, 0.0 - 0.25, 1.25)
y[i: 0..N-1, j: 0..N-1] =
  select(imp[i, j] > 0, spv(i, j), clean[i, j] + 0.055 * gz(i, j))

eq(a, b) = 1.0 * (abs(a - b) < 0.5)
D[i: 0..N-1, j: 0..N-1] = (i < N - 1) * (eq(j, i + 1) - eq(j, i))
DT[i: 0..N-1, j: 0..N-1] = D[j, i]
L = 0 - DT D

fid2(u)  = 0.5 sum((u - y)^2)
fid1(u)  = sum(sqrt((u - y)^2 + eps))

ux(u)    = D u
uy(u)    = u DT
g2(u)    = ux(u)^2 + uy(u)^2
lapu(u)  = L u + u L

tikhonov  = @[u: [N, N]] fid2(u) + lam_h1 * sum(g2(u))

laplacian = @[u: [N, N]] fid2(u) + lam_h2 * sum(lapu(u)^2)

tv        = @[u: [N, N]] fid2(u) + lam_tv * sum(sqrt(g2(u) + eps))

huber_tv  = @[u: [N, N]] fid2(u) + lam_tv * sum(h)
  where r = sqrt(g2(u) + eps)
        h = (r <= delta) * (r^2 / (2 delta)) + (r > delta) * (r - 0.5 delta)

l1_tv     = @[u: [N, N]] fid1(u) + lam_l1 * sum(sqrt(g2(u) + eps))

tikhonov  via lbfgs start u: y
laplacian via lbfgs start u: y
tv        via lbfgs start u: y
huber_tv  via lbfgs start u: y
l1_tv     via lbfgs start u: y
```

</details>
