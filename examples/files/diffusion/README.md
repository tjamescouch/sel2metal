# diffusion

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/diffusion/README.md) &middot; [`diffusion/ddpm.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/diffusion/ddpm.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/diffusion/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/diffusion/diffusion.png" width="440" alt="diffusion, drawn by sel"></a> | <img src="diffusion.png" width="440" alt="diffusion, drawn by sel2metal"> |

**diffusion** — class-conditional DDPM from a 10-line residual MLP, trained twice: 8×8 pixels, and 32×32 images carried by 64 DCT coefficients.

Check: 32/32 samples drawn from pure noise classify as the class they were conditioned on, in both spaces.

*argmin fit: objective 0.111976 via adam(lr=0.003, steps=1800), converged, ||grad||_inf 0.0078  (1.85 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{\theta}\ \mathbb E_{(x_t,\,t),\,\varepsilon}\ \tfrac{1}{D}\big\|\varepsilon_\theta(x_t,t)-\varepsilon\big\|^2
```

<img src="diffusion.png" width="760" alt="diffusion">

<details><summary>live-imported <code>diffusion/ddpm.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Xin : [N, Din]
Yeps : [N, Dout]
Dtr = data(Xin, Yeps)

lin(n, m) ? W[m, n], b[m] = \x. W x + b
res(d) ? W1[d, d], b1[d], W2[d, d], b2[d] = \x. x + W2 relu(W1 x + b1) + b2

net = lin(Din, 128) >> res(128) >> res(128) >> lin(128, Dout)

fit = @ E[(x, y) ~ Dtr] sum((net(x) - y)^2) / Dout
fit via adam(0.003, 2000) batch 128

beta[t: 0..40] = 0.0001 + 0.2499 * t / 39
left[t: 0..40] = left[t-1] * (1 - beta[t])
left[0] = 1 - beta[0]
told(Z, t)[c: 0..3] = concat(Z[c], [t / 39, sin(pi * t / 39), cos(pi * t / 39), sin(2 pi * t / 39), (c = 0) * 1.0, (c = 1) * 1.0, (c = 2) * 1.0, (c = 3) * 1.0])
guess(Z, t)[c: 0..3] = net(told(Z, t)[c])
back(Z, e, t) = sqrt(left[t-1] / left[t]) * (Z - sqrt(1 - left[t]) * e) + sqrt(1 - left[t-1]) * e
sprite[k: 0..39] = back(sprite[k-1], guess(sprite[k-1], 40 - k), 40 - k)
sprite[0] = Yeps[0..3]
picture[r: 0..15, q: 0..15] = sprite[39, 2 * floor((15 - r) / 8) + floor(q / 8)][8 * mod(15 - r, 8) + mod(q, 8)]
```

</details>
