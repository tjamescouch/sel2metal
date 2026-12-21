# nosecone

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/nosecone/README.md) &middot; [`nosecone/nosecone.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/nosecone/nosecone.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/nosecone/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/nosecone/nosecone.png" width="440" alt="nosecone, drawn by sel"></a> | <img src="nosecone.png" width="440" alt="nosecone, drawn by sel2metal"> |

**nosecone** — the oldest problem in the calculus of variations, with the famous flat-nose shoulder solved as a scalar unknown so the kink is a domain edge, not a feature a polynomial must bend around.

Check: drag 0.239558 matches scipy quadrature on Newton's exact parametric curve to 1e-4, the flat-nose radius lands on r0 = 0.2037, the profile hugs the exact curve within 2.4e-6, and the 45° shoulder slope emerges rather than being imposed.

*argmin cone: objective 0.239558 via lbfgs(800) >> newton(30), stationary, ||grad||_inf 3.5e-15  (0.68 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{y,\,r_0}\ r_0^2+\int_0^1\frac{2\,r(s)\,(1-r_0)}{1+\big(y'(s)/(1-r_0)\big)^2}\,ds,\qquad r(s)=r_0+(1-r_0)\,s\quad\text{(Newton's least-resistance nose)}
```

<img src="nosecone.png" width="760" alt="nosecone">

<details><summary>live-imported <code>nosecone/nosecone.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
H = 1.5

cone = @[q: R -> R, c: R]
  r0^2 + int[s: 0.0..1.0]
    2.0 * (r0 + (1.0 - r0) * s) * (1.0 - r0) / (1.0 + (yp(s) / (1.0 - r0))^2)
  where r0    = 0.5 * (1.0 + tanh(c))
        y(s)  = H * (1.0 - s) + s * (1.0 - s) * q(s)
        yp(s) = '[s] y(s)

cone via lbfgs(800) >> newton disc q: cheb(64) quad 200
```

</details>
