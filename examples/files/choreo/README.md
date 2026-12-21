# choreo

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/choreo/README.md) &middot; [`choreo/choreo.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/choreo/choreo.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/choreo/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/choreo/choreo.png" width="440" alt="choreo, drawn by sel"></a> | <img src="choreo.png" width="440" alt="choreo, drawn by sel2metal"> |

**choreo** — three bodies, one curve: the figure-eight as a strict local minimum of the action, seed-selected.

Fourier coefficients as unknowns; Newton, integrated without sel, keeps the bodies on the curve to 2e-6.

*argmin orbit: objective 3.87898 via lbfgs(2500), stationary, ||grad||_inf 2.0e-13  (29.9 ms) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{A,B}\ \tfrac{n}{2}\,\overline{|\dot q|^2}+\tfrac{n}{2}\sum_{d=1}^{n-1}\overline{\big\|q(t)-q(t+\tfrac{2\pi d}{n})\big\|^{-1}},\qquad q(t)=\Big(\sum_k A_k\cos\,(k{+}1)t,\ \sum_k B_k\sin\,(k{+}1)t\Big)
```

<img src="choreo.png" width="760" alt="choreo">

<details><summary>live-imported <code>choreo/choreo.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
n    = 3
K    = 8
M    = 96
soft = 1e-12

a0[k: 0..K-1] = select(k, 0, 1.2)
b0[k: 0..K-1] = select(k - 1, 0, 0.55)

t[m: 0..M-1] = 2 pi m / M

action(A, B) = (n / 2) * mean(dX^2 + dY^2)
             + (n / 2) * (+[d: 1..n-1] mean(gap(d)^(-1/2)))
  where dX[m: 0..M-1] = +[k: 0..K-1] -(k + 1) A[k] sin((k + 1) t[m])
        dY[m: 0..M-1] = +[k: 0..K-1]  (k + 1) B[k] cos((k + 1) t[m])
        cx(d)[m: 0..M-1] = +[k: 0..K-1] A[k] cos((k + 1) (t[m] + 2 pi d / n))
        cy(d)[m: 0..M-1] = +[k: 0..K-1] B[k] sin((k + 1) (t[m] + 2 pi d / n))
        gap(d)[m: 0..M-1] = (cx(0)[m] - cx(d)[m])^2
                          + (cy(0)[m] - cy(d)[m])^2 + soft

orbit = @[A: [K], B: [K]] action(A, B)

orbit via lbfgs start A: a0, B: b0

picture[m: 0..M-1, c: 0..1] =
  select(c, +[k: 0..K-1] B[k] sin((k + 1) 2 pi m / M),
            +[k: 0..K-1] A[k] cos((k + 1) 2 pi m / M))
```

</details>
