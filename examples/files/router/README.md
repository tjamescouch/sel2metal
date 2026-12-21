# router

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/router/README.md) &middot; [`router/router.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/router/router.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/router/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/router/router.png" width="440" alt="router, drawn by sel"></a> | <img src="router.png" width="440" alt="router, drawn by sel2metal"> |

**router** — attention that routes: a pooled block summary picks WHERE to look, exact attention does the reading; top-1 at inference, so a query reads W + K + B positions, not L.

Check: beats mean-pooled blocks on 3/3 seeds; the per-position loss sits at the oracle exactly where the router picks the right block and near chance where it misses; forcing top-1 routing changes the loss by 0.00000; a numpy replica matches the solved model to 1e-15.

*argmin fit: objective 1.1284 via adam(lr=0.014, steps=420), converged, ||grad||_inf 0.044  (1.85 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
y_i = x_i + \mathrm{attn}_{j \in (i-W,\,i]}(x_i, x_j) + \sum_b \pi_b(i)\,\mathrm{attn}_{j \in \mathrm{block}\,b}(x_i, x_j),\qquad \pi(i)=\mathrm{softmax}_b\ q_r(x_i)\cdot k_r(\bar x_b)/\tau_c
```

<img src="router.png" width="760" alt="router">

<details><summary>live-imported <code>router/router.sel</code> (from <code>$SEL_REPO</code>)</summary>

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
bend = linspace(B - 1, L - 1, 6)
bidx = linspace(0, 5, 6)

M[i, j]    = 1e9 ((pos[j] - pos[i]) > 0)
Mf[i, j]   = 1e9 (((pos[j] - pos[i]) > 0) + ((pos[i] - pos[j]) >= W))
Mc[i, b]   = 1e9 ((bend[b] - pos[i]) >= 0)
has_c[i]   = (pos[i] >= B)
in_b[b, j] = ((pos[j] >= (bidx[b] * B)) * (pos[j] < ((bidx[b] + 1) * B)))
Mw[b, j]   = 1e9 (1.0 - in_b[b, j])

rms(x) = x / sqrt(mean(x^2) + 1e-6)

embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P
ffn(dm, dh)  ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 x + b1) + b2)
out(dm, v)   ? Wo[v, dm] = map(\x. Wo norm(x))

route(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm],
                Wqr[dk, dm], Wkr[dk, dm],
                log_tc[1] = \xs. y
  where xn[i] = rms(xs[i]),
        qf[i] = Wq xn[i],
        kf[j] = Wk xn[j],
        vf[j] = Wv xn[j],
        yf[i] = E[j ~ %[j; sqrt(dk)] (Mf[i, j] - (qf[i] . kf[j]))] vf[j],
        xc[b] = (+[j] in_b[b, j] xn[j]) / B,
        qr[i] = Wqr xn[i],
        kr[b] = Wkr rms(xc[b]),
        tc = sqrt(dk) * exp(log_tc[0]),
        pick(i, b) = E[j ~ %[j; sqrt(dk)] ((M[i, j] + Mw[b, j]) - (qf[i] . kf[j]))] vf[j],
        yc[i] = has_c[i] * (E[b ~ %[b; tc] (Mc[i, b] - (qr[i] . kr[b]))] pick(i, b)),
        y[i] = xs[i] + yf[i] + yc[i]

pool(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm],
               Wqc[dk, dm], Wkc[dk, dm], Wvc[dm, dm],
               log_tc[1] = \xs. y
  where xn[i] = rms(xs[i]),
        xc[b] = (+[j] in_b[b, j] xn[j]) / B,
        xnc[b] = rms(xc[b]),
        qf[i] = Wq xn[i],
        kf[j] = Wk xn[j],
        vf[j] = Wv xn[j],
        yf[i] = E[j ~ %[j; sqrt(dk)] (Mf[i, j] - (qf[i] . kf[j]))] vf[j],
        qc[i] = Wqc xn[i],
        kc[b] = Wkc xnc[b],
        vc[b] = Wvc xnc[b],
        tc = sqrt(dk) * exp(log_tc[0]),
        yc[i] = has_c[i] * (E[b ~ %[b; tc] (Mc[i, b] - (qc[i] . kc[b]))] vc[b]),
        y[i] = xs[i] + yf[i] + yc[i]

dense(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \xs. y
  where y[i] = xs[i] + E[j ~ %[j; sqrt(dk)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))] (Wv xs[j])

net  = embed(V, 16) >> posenc(L, 16) >> route(16, 8) >> ffn(16, 32) >> out(16, V)
netp = embed(V, 16) >> posenc(L, 16) >> pool(16, 8)  >> ffn(16, 32) >> out(16, V)
netd = embed(V, 16) >> posenc(L, 16) >> dense(16, 8) >> ffn(16, 32) >> out(16, V)

fit  = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 2000) batch 32
fitp = @ E[(x, y) ~ Dtr] +[i] xent(netp(x)[i], y[i]) / L
fitp via adam(0.01, 2000) batch 32
fitd = @ E[(x, y) ~ Dtr] +[i] xent(netd(x)[i], y[i]) / L
fitd via adam(0.01, 2000) batch 32

loss  = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L
lossp = E[(x, y) ~ Dte] +[i] xent(netp(x)[i], y[i]) / L
lossd = E[(x, y) ~ Dte] +[i] xent(netd(x)[i], y[i]) / L

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>
