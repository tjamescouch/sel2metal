# slowrl

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/slowrl/README.md) &middot; [`slowrl/slowrl.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/slowrl/slowrl.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/slowrl/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/slowrl/slowrl.png" width="440" alt="slowrl, drawn by sel"></a> | <img src="slowrl.png" width="440" alt="slowrl, drawn by sel2metal"> |

**slowrl** — a slow pathway: the routing table is data, no gradient flows through it; GRPO moves it on the model's own prediction loss while adam trains the predictor underneath.

Check: the group's rewards are flat until the fast pathway makes routing consequential (spread ×1352 by round 2); the loss falls from chance 1.388 to 0.834 — and falls under a frozen-uniform control too, so the policy update's pinned effect is its mass concentrating on the far source's block, which the control cannot do; frozen-predictor reward evals match a numpy replica to 1e-15.

*argmin fit: objective 1.38727 via adam(lr=0.01, steps=250), converged, ||grad||_inf 0.063  (1.00 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\theta_{k+1}=\theta_k+\eta\,\frac1G\sum_{g,i}\min\big(\rho\,A_g,\ \mathrm{clip}(\rho,1\pm\epsilon)A_g\big)\nabla_\theta\log\pi_\theta(b_{g,i}\,|\,i),\qquad R_g=-\mathrm{loss}(\text{predictor}\,|\,\text{routing}_g)
```

<img src="slowrl.png" width="760" alt="slowrl">

<details><summary>live-imported <code>slowrl/slowrl.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
C   = text("duallag.txt")
V   = vocab(C)
L   = 24
W   = 4.0
B   = 4.0
D   = windows(C, L)
Dtr = train(D, 0.9)
Dte = test(D, 0.9)

pos  = linspace(0, L - 1, L)
bidx = linspace(0, 5, 6)

M[i, j]    = 1e9 ((pos[j] - pos[i]) > 0)
Mf[i, j]   = 1e9 (((pos[j] - pos[i]) > 0) + ((pos[i] - pos[j]) >= W))
has_c[i]   = (pos[i] >= 2.0 * B)
in_b[b, j] = ((pos[j] >= (bidx[b] * B)) * (pos[j] < ((bidx[b] + 1) * B)))
Mw[b, j]   = 1e9 (1.0 - in_b[b, j])

rms(x) = x / sqrt(mean(x^2) + 1e-6)

embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P
ffn(dm, dh)  ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 x + b1) + b2)
out(dm, v)   ? Wo[v, dm] = map(\x. Wo norm(x))

mix(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \xs. y
  where xn[i] = rms(xs[i]),
        qf[i] = Wq xn[i],
        kf[j] = Wk xn[j],
        vf[j] = Wv xn[j],
        yf[i] = E[j ~ %[j; sqrt(dk)] (Mf[i, j] - (qf[i] . kf[j]))] vf[j],
        pick(i, b) = E[j ~ %[j; sqrt(dk)] ((M[i, j] + Mw[b, j]) - (qf[i] . kf[j]))] vf[j],
        yc[i] = has_c[i] * (+[b] PI[i, b] pick(i, b)),
        y[i] = xs[i] + yf[i] + yc[i]

net = embed(V, 16) >> posenc(L, 16) >> mix(16, 8) >> ffn(16, 32) >> out(16, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 250) batch 32

loss  = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L
ploss = E[(x, y) ~ Dte] posxent
  where posxent[i] = xent(net(x)[i], y[i])

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>
