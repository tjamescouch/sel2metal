# stories

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/stories/README.md) &middot; [`stories/stories.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/stories/stories.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/stories/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/stories/stories.png" width="440" alt="stories, drawn by sel"></a> | <img src="stories.png" width="440" alt="stories, drawn by sel2metal"> |

**stories** — a transformer learns English in minutes: 1.4M parameters on TinyStories, trained as one argmin.

Check: the solved model equals an independent numpy forward pass to 1e-12 and beats every n-gram yardstick.

*argmin fit: objective 3.04577 via adam(lr=0.004, steps=130), converged, ||grad||_inf 0.018  (1.97 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{\theta}\ \mathbb E_{x}\ \tfrac1L\sum_t\mathrm{xent}\big(p_\theta(\cdot\mid x_{\le t}),\ x_{t+1}\big),\qquad\text{attention}=\mathrm{softmax}\Big(\tfrac{q\,k^{ \top}}{\sqrt{d_k}}+M\Big)v\ \ \text{with causal mask }M
```

<img src="stories.png" width="760" alt="stories">

<details><summary>live-imported <code>stories/stories.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
L   = 128
Dtr = windows(Str, L)
Dte = data(Xte, Yte)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P

attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 norm(x) + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\x. Wo norm(x))

block(dm) = attn(dm, 48, 4) >> ffn(dm, 4 dm)
net = embed(V, 192) >> posenc(L, 192) >> block(192) >> block(192) >> block(192) >> out(192, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 350) batch 64 measure 1024

loss = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>
