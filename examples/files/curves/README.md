# curves

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/curves/README.md) &middot; [`curves/brachistochrone.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/curves/brachistochrone.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/curves/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/curves/curves.png" width="440" alt="curves, drawn by sel"></a> | <img src="curves.png" width="440" alt="curves, drawn by sel2metal"> |

**curves** — three variational classics, each one argmin over a function unknown.

Check: the chain matches the catenary to 1e-8, the bead rides the exact cycloid.

*argmin time: objective 0.530884 via newton(30), stationary, ||grad||_inf 1.7e-15  (91.5 ms) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{y}\ \int_0^1\sqrt{\frac{1+y'^2}{2\,g\,y}}\,dx\qquad\text{(the brachistochrone: fastest descent)}
```

```math
\min_{y}\ \int_0^1 y\,\sqrt{1+y'^2}\,dx\quad\text{s.t.}\quad\int_0^1\sqrt{1+y'^2}\,dx=L\qquad\text{(the hanging chain)}
```

```math
\min_{y\ge 0}\ \int_0^1 n(y)\,\sqrt{1+y'^2}\,dx,\qquad n(h)=e^{\kappa h}\qquad\text{(Fermat: light through a graded medium)}
```

<img src="curves.png" width="760" alt="curves">

<details><summary>live-imported <code>curves/brachistochrone.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
g     = 9.81
y0    = 0.02
depth = 0.3

time = @[v: R -> R] int[x: 0..1] sqrt((1 + yp(x)^2) / (2 * g * y(x)))
  where y(x)  = y0 * (1 - x) + depth * x + x * (1 - x) * v(x)
        yp(x) = (depth - y0) + (1 - 2 * x) * v(x) + x * (1 - x) * v'(x)
time via newton disc v: cheb(12) quad 64
```

</details>
