# video

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/video/README.md) &middot; [`video/video.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/video/video.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/video/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/video/video.png" width="440" alt="video, drawn by sel"></a> | <img src="video.png" width="440" alt="video, drawn by sel2metal"> |

**video** — next-frame prediction, the codec example's sequel: Horn and Schunck's 1981 optical-flow energy stated verbatim as a selection over two unknown fields, on a synthetic clip whose true motion is known exactly.

Check: SEL matches an independent CG solve to 2.5e-4 px, the flow recovers the true pan to 0.13 px, prediction is worth 19 dB — and the accounting shows dense motion costing more than it saves, while block motion brings the clip to 35% of all-intra.

*argmin flow: objective 0.00294718 via lbfgs(2500), stationary, ||grad||_inf 6.0e-10  (5.37 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `video` | Horn-Schunck optical flow, one frame pair (73,728 unknowns) | **29.3 s** | 3.83 s | **0.13x** | **29.4 s** | 2.96 s (`0.10x`) | 0.22 s | `PASS 4.1e-04 <= 2e-03` |

```math
\min_{u,v}\ \overline{\big(I_x\,u+I_y\,v-I_t\big)^2}+\lambda\,\Big(\overline{|\nabla u|^2}+\overline{|\nabla v|^2}\Big)\qquad\text{(Horn--Schunck optical flow)}
```

<img src="video.png" width="760" alt="video">

<details><summary>live-imported <code>video/video.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Ix : [n, n]
Iy : [n, n]
It : [n, n]

flow = @[u: [n, n], v: [n, n]]
         mean((Ix * u + Iy * v - It)^2)
         + lam * (mean(dr(u)^2) + mean(dc(u)^2) + mean(dr(v)^2) + mean(dc(v)^2))
  where dr(W)[i: 0..n-1, j: 0..n-1] = W[min(i + 1, n - 1), j] - W[i, j]
        dc(W)[i: 0..n-1, j: 0..n-1] = W[i, min(j + 1, n - 1)] - W[i, j]

flow via lbfgs

picture[i: 0..n-1, j: 0..n-1] = sqrt(u[n-1-i, j]^2 + v[n-1-i, j]^2)
```

</details>
