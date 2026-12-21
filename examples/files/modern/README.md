# modern

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/modern/README.md) &middot; [`modern/modern.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/modern/modern.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/modern/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/modern/modern.png" width="440" alt="modern, drawn by sel"></a> | <img src="modern.png" width="440" alt="modern, drawn by sel2metal"> |

**modern** — a modern Transformer block: tied embeddings, RoPE, grouped-query attention; one head locks onto exactly j = i−1 (the query itself carries the other half of the order-2 rule).

Check: a numpy forward pass agrees to 1e-15, and the rotary scores come out Toeplitz.

*argmin fit: objective 0.4963 via adam(lr=0.013, steps=420), converged, ||grad||_inf 0.038  (9.22 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{\Theta}\ \mathbb{E}_{(x,y)\sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(\mathrm{model}_\Theta(x),\,y\big)
```

<img src="modern.png" width="760" alt="modern">

<details><summary>live-imported <code>modern/modern.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
C   = text("markov2.txt")
V   = vocab(C)
L   = 12
DK  = 8
D   = windows(C, L)
Dtr = train(D, 0.9)
Dte = test(D, 0.9)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

freq = exp(-log(10000) linspace(0, (DK - 2) / DK, DK / 2))
theta[i, m] = pos[i] freq[m]
rc[i, m] = cos(theta[i, m])
rs[i, m] = sin(theta[i, m])

rms(x)  = x / sqrt(mean(x^2) + 1e-6)
silu(x) = x / (1 + exp(-x))

modern(v, dm, dk, ng, nr, dh) ? Em[v, dm], Wqa[ng, nr, dk/2, dm], Wqb[ng, nr, dk/2, dm], Wka[ng, dk/2, dm], Wkb[ng, dk/2, dm], Wv[ng, dk, dm], Wo[ng, nr, dm, dk], W1[dh, dm], W3[dh, dm], W2[dm, dh] = \x. o
  where e[i] = Em[x[i]],
        qa[g, r, i] = rc[i] * (Wqa[g, r] rms(e[i])) - rs[i] * (Wqb[g, r] rms(e[i])),
        qb[g, r, i] = rs[i] * (Wqa[g, r] rms(e[i])) + rc[i] * (Wqb[g, r] rms(e[i])),
        ka[g, j] = rc[j] * (Wka[g] rms(e[j])) - rs[j] * (Wkb[g] rms(e[j])),
        kb[g, j] = rs[j] * (Wka[g] rms(e[j])) + rc[j] * (Wkb[g] rms(e[j])),
        w[g, j] = Wv[g] rms(e[j]),
        a[i] = e[i] + +[g, r] Wo[g, r] E[j ~ %[j; sqrt(dk)] (M[i, j] - (qa[g, r, i] . ka[g, j] + qb[g, r, i] . kb[g, j]))] w[g, j],
        f[i] = a[i] + W2 (silu(W1 rms(a[i])) * (W3 rms(a[i]))),
        o[i] = Em rms(f[i])

net = modern(V, 16, DK, 2, 2, 32)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 500) batch 32

loss = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>
