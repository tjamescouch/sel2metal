# transformer

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/transformer/README.md) &middot; [`transformer/transformer.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/transformer/transformer.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/transformer/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/transformer/transformer.png" width="440" alt="transformer, drawn by sel"></a> | <img src="transformer.png" width="440" alt="transformer, drawn by sel2metal"> |

**transformer** — a causal LM in 30 lines; attention finds the one position that matters.

Check: beats the bigram bound without beating the oracle (the mask does not leak).

*argmin fit: objective 0.465657 via adam(lr=0.013, steps=420), converged, ||grad||_inf 0.015  (2.31 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{\Theta}\ \mathbb{E}_{(x,y)\sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(\mathrm{model}_\Theta(x),\,y\big)
```

<img src="transformer.png" width="760" alt="transformer">

<details><summary>live-imported <code>transformer/transformer.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
C   = text("markov2.txt")
V   = vocab(C)
L   = 12
D   = windows(C, L)
Dtr = train(D, 0.9)
Dte = test(D, 0.9)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P

attn(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \xs. y
  where y[i] = xs[i] + E[j ~ %[j; sqrt(dk)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))] (Wv xs[j])

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 x + b1) + b2)

out(dm, v) ? Wo[v, dm] = map(\x. Wo norm(x))

net = embed(V, 16) >> posenc(L, 16) >> attn(16, 8) >> ffn(16, 32) >> out(16, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 500) batch 32

loss = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>
