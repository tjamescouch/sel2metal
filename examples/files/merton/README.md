# merton

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/merton/README.md) &middot; [`merton/hjb.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/merton/hjb.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/merton/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/merton/merton.png" width="440" alt="merton, drawn by sel"></a> | <img src="merton.png" width="440" alt="merton, drawn by sel2metal"> |

**merton** — one stochastic control problem solved in path space, by the HJB equation, and in closed form.

Check: the verification theorem says the three must agree, and they do.

*argmin hjb: objective 6.78477e-06 via adam(lr=0.008, steps=2500) >> lbfgs(200) >> newton(30), converged, ||grad||_inf 0.012  (1.03 s) · backend `cpu-accelerate-f64`*

```math
\min_{h,p,q}\ \int_0^1\int_{-0.7}^{0.7}\Big(R_{\mathrm{HJB}}^2 + R_{\mathrm{FOC}}^2 + R_{\mathrm{env}}^2\Big)\,dx\,dt \;+\; 10\int_{-0.7}^{0.7}\big(h(1,x) - e^{-\rho}\big)^2\,dx
```

<img src="merton.png" width="760" alt="merton">

<details><summary>live-imported <code>merton/hjb.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
mu  = 0.08
r   = 0.02
sig = 0.3
rho = 0.05

hjb = @[h: (R, R) -> R, pc: (R, R) -> R, qc: (R, R) -> R]
    (int[t: 0..1, x: -0.7..0.7]
        ( (-ht(t, x) + (r + pc(t, x) (mu - r) - exp(qc(t, x))) g(t, x)
           + 0.5 sig^2 pc(t, x)^2 d2(t, x) - exp(-rho t - qc(t, x)))^2
        + ((mu - r) g(t, x) + pc(t, x) sig^2 d2(t, x))^2
        + (g(t, x) - exp(-rho t - 2 qc(t, x)))^2 ))
    + 10 int[x: -0.7..0.7] (h(1, x) - exp(-rho))^2
  where ht(t, x)  = '[t] h(t, x),
        hx(t, x)  = '[x] h(t, x),
        hxx(t, x) = '[x] hx(t, x),
        g(t, x)   = h(t, x) - hx(t, x),
        d2(t, x)  = -2 h(t, x) + 3 hx(t, x) - hxx(t, x)
hjb via adam(0.003, 20000) disc h: cheb(6, 6) disc pc: cheb(4, 4) disc qc: cheb(6, 6) quad 20

-- xaxis: time t
picture[i: 0..240] = exp(qc(i / 240, 0.0))
picture_x[i: 0..240] = i / 240
```

</details>
