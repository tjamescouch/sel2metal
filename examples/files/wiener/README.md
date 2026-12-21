# wiener

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/wiener/README.md) &middot; [`wiener/hedge.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/wiener/hedge.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/wiener/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/wiener/wiener.png" width="440" alt="wiener, drawn by sel"></a> | <img src="wiener.png" width="440" alt="wiener, drawn by sel2metal"> |

**wiener** — selections under a Wiener process: a variance-optimal hedge rediscovers Black–Scholes from sampled paths alone.

Check: the Kelly bet lands on Merton's closed form, and the learned delta matches Black–Scholes.

*argmin hedge: objective 2.68093e-04 via lbfgs(180), converged, ||grad||_inf 1.4e-04  (0.81 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{h,\,c}\ \mathbb E\Big[\big((S_T-K)^+-\,c-\textstyle\sum_t h(t,S_t)\,(S_{t+1}-S_t)\big)^2\Big],\qquad S_{t+1}=S_t\,(1+\sigma\sqrt{\Delta t}\,z_t)
```

<img src="wiener.png" width="760" alt="wiener">

<details><summary>live-imported <code>wiener/hedge.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
T  = 32
zs[t: 0..T-1] = 0

dt  = 1 / T
sig = 0.2
K   = 1

hedge = @[h: (R, R) -> R, c: R] E[z ~ N(zs, 1)]
          (max(S[T] - K, 0) - c - +[t: 0..T-1] h(t * dt, m(S[t])) * (S[t+1] - S[t]))^2
  where S[t: 0..T] = S[t-1] * (1 + sig * sqrt(dt) * z[t-1]),
        S[0] = 1,
        m(s) = (log(s) + 1) / 2
hedge via adam(0.05, 1500) >> lbfgs >> adam(0.001, 200) disc h: cheb(8, 8) samples 2048

-- xaxis: spot price, halfway to expiry
picture[i: 0..120] = h(0.5, (log(0.8 + 0.4 * i / 120) + 1) / 2)
picture_x[i: 0..120] = 0.8 + 0.4 * i / 120
```

</details>
