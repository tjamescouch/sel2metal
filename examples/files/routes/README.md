# routes

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/routes/README.md) &middot; [`routes/routes.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/routes/routes.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/routes/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/routes/routes.png" width="440" alt="routes, drawn by sel"></a> | <img src="routes.png" width="440" alt="routes, drawn by sel2metal"> |

**routes** — homotopy classes as starts: one functional, four seeded selections, three stable routes.

Check: an independent descent gains less than 6e-3 on each survivor, and the unstable class's escape is pinned, not narrated.

*argmin weave_nsn: objective 1.33568 via lbfgs(160) >> newton(30), stationary, ||grad||_inf 3.7e-14  (0.93 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{h}\ \int_0^1\big(w_\ell + V(x, y(x))\big)\sqrt{1 + y'(x)^2}\,dx,\qquad y = (\text{seed}(x) + h(x))\,x(1-x)
```

<img src="routes.png" width="760" alt="routes">

<details><summary>live-imported <code>routes/routes.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
wl = 0.35

V(x, y) = 2.6 * exp(-((x - 0.28)^2 + (y - 0.08)^2) / 0.018)
        + 2.8 * exp(-((x - 0.56)^2 + (y + 0.10)^2) / 0.020)
        + 2.3 * exp(-((x - 0.80)^2 + (y - 0.04)^2) / 0.016)

north = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (2.2 + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
north via lbfgs(400) >> newton disc h: cheb(28) quad 240

south = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (0.0 - 2.0 + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
south via lbfgs(400) >> newton disc h: cheb(28) quad 240

weave_nsn = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (2.6 * sin(3.0 * pi * x) + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
weave_nsn via lbfgs(400) >> newton disc h: cheb(28) quad 240

weave_sns = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (0.0 - 2.4 * sin(3.0 * pi * x) + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
weave_sns via lbfgs(400) >> newton disc h: cheb(28) quad 240
```

</details>
