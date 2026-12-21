# codec

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/codec/README.md) &middot; [`codec/codec.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/codec/codec.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/codec/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/codec/codec.png" width="440" alt="codec, drawn by sel"></a> | <img src="codec.png" width="440" alt="codec, drawn by sel2metal"> |

**codec** — a VAE trained on one image's own 32x32 patches, shipped decoder and all: the four-line ELBO uses the runtime's reparameterised draws and closed-form KL.

Check: the shipped numpy decoder matches SEL's forward pass to 2e-15, and the VAE beats PCA at the same bit budget by 1.0 dB — while the README's accounting keeps the losses: JPEG wins at every size tried, PCA wins on smooth photographic content, and bit allocation wins nothing because the KL already whitened the latents.

*argmin elbo: objective 996.778 via adam(lr=0.003, steps=1200), converged, ||grad||_inf 62  (4.14 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{\theta,\phi}\ \mathbb E_{x,\,\varepsilon}\Big[\tfrac{1}{2\sigma^2}\big\|g_\theta(z)-x\big\|^2+\sum_i\mathrm{KL}\big(\mathcal N(\mu_i,\sigma_i)\,\big\|\,\mathcal N(0,1)\big)\Big],\qquad z=\mu_\phi(x)+\sigma_\phi(x)\,\varepsilon
```

<img src="codec.png" width="760" alt="codec">

<details><summary>live-imported <code>codec/codec.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
X : [R, D]
Ns : [R, K]
Dtr = data(X, Ns)

enc(d, h, k2) ? W1[h, d], b1[h], W2[k2, h], b2[k2] = \x. W2 tanh(W1 x + b1) + b2
dec(k, h, d) ? V1[h, k], c1[h], V2[d, h], c2[d] = \z. V2 tanh(V1 z + c1) + c2
f = enc(D, Hh, 2 K)
g = dec(K, Hh, D)

elbo = @ E[(x, e) ~ Dtr] (sum((g(z) - x)^2) / (2 s2)
                          + +[i: 0..K-1] KL(N(mu[i], sd[i]), N(0, 1)))
  where u = f(x)
        mu = u[0..K-1]
        sd = exp(u[K..2 K - 1] / 2)
        z = mu + sd * e
elbo via adam(0.002, 12000) batch 128 measure 512 warmup 200

coded[p] = g(f(X[p])[0..K-1])
picture[r: 0..575, c: 0..511] = coded[62 * floor((575 - r) / 32) + 2 * floor(c / 32), 32 * mod(575 - r, 32) + mod(c, 32)]
```

</details>
