# hello

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/hello/README.md) &middot; [`hello/shakespeare.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/hello/shakespeare.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/hello/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/hello/hello.png" width="440" alt="hello, drawn by sel"></a> | <img src="hello.png" width="440" alt="hello, drawn by sel2metal"> |

**hello** — the first program: a bigram of Shakespeare, and what it learned.

*argmin fit: objective 2.44142 via adam(lr=0.06, steps=1500), converged, ||grad||_inf 0.0023  (1.25 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{W}\ \mathbb{E}_{(c,\,c')\sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(W_{c},\,c'\big)
```

<img src="hello.png" width="760" alt="hello">

<details><summary>live-imported <code>hello/shakespeare.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
C     = corpus("tinyshakespeare")
V     = vocab(C)
D     = windows(C, 1)
Dtr   = train(D, 0.9)
Dte   = test(D, 0.9)

bigram(v) ? Wt[v, v] = \c. Wt[c]
model = bigram(V)

fit   = @ E[(x, y) ~ Dtr] xent(model x, y)
fit   via adam(0.05, 3000) batch 1024

loss  = E[(x, y) ~ Dte] xent(model x, y)

picture[c: 0..V-1] = softmax(model c)
```

</details>
