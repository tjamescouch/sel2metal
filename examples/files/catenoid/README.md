# catenoid

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/catenoid/README.md) &middot; [`catenoid/catenoid.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/catenoid/catenoid.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/catenoid/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/catenoid/catenoid.png" width="440" alt="catenoid, drawn by sel"></a> | <img src="catenoid.png" width="440" alt="catenoid, drawn by sel2metal"> |

**catenoid** — the soap film between two rings, swept across the Goldschmidt exchange to the existence limit; past it the witness refuses the aliased number and names the quadrature.

Check: the closed-form area and profile to 1e-4, H<sub>c</sub> = 1.3255, H<sub>g</sub> = 1.0554.

*argmin catenoid: objective 5.9918 via lbfgs(600) >> newton(30), stationary, ||grad||_inf 1.9e-12  (0.37 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{v}\ \int_{-1}^{1} 2\pi\,r\,\sqrt{(H/2)^2 + r'^2}\,dt,\qquad r = e^{-\mathrm{softplus}(v)\,(1-t^2)}
```

<img src="catenoid.png" width="760" alt="catenoid">

<details><summary>live-imported <code>catenoid/catenoid.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
H = 1.0

catenoid = @[v: R -> R]
  int[t: -1.0..1.0] (2.0 * pi * r(t) * sqrt((H / 2.0)^2 + rp(t)^2))
  where r(t)  = exp(-log(1.0 + exp(v(t))) * (1.0 - t^2))
        rp(t) = '[t] r(t)

catenoid via lbfgs(600) >> newton disc v: cheb(28) quad 64
```

</details>
