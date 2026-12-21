# allencahn

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/allencahn/README.md) &middot; [`allencahn/allencahn.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/allencahn/allencahn.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/allencahn/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/allencahn/allencahn.png" width="440" alt="allencahn, drawn by sel"></a> | <img src="allencahn.png" width="440" alt="allencahn, drawn by sel2metal"> |

**allencahn** — two phases forced to meet: the bridge is certified positive-definite, and the bare double well's u = 0 saddle is refused by name.

Check: the conjugate program agrees to 1e-12, and the wall matches the 1D tanh profile within 10%.

*argmin ac: objective 0.495513 via lbfgs(200) >> newton(30), stationary, ||grad||_inf 8.4e-12  (0.47 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{v}\ \int_{-1}^{1}\int_{-1}^{1}\Big(\tfrac{\varepsilon^2}{2}|\nabla u|^2 + \tfrac14\,(u^2-1)^2\Big)\,dx\,dy,\qquad u = (x^2{-}y^2) + (1{-}x^2)(1{-}y^2)\,v
```

<img src="allencahn.png" width="760" alt="allencahn">

<details><summary>live-imported <code>allencahn/allencahn.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
eps = 0.14

ac = @[v: (R, R) -> R]
  int[x: -1..1, y: -1..1] (
    0.5 * eps^2 * (dx(u)(x, y)^2 + dy(u)(x, y)^2)
    + 0.25 * (u(x, y)^2 - 1.0)^2
  )
  where u(x, y) = (x^2 - y^2) + (1.0 - x^2) * (1.0 - y^2) * v(x, y)

ac via lbfgs(500) >> newton disc v: cheb(18, 18) quad 28

well = @[u: (R, R) -> R]
  int[x: -1..1, y: -1..1] (
    0.5 * eps^2 * (dx(u)(x, y)^2 + dy(u)(x, y)^2)
    + 0.25 * (u(x, y)^2 - 1.0)^2
  )

well via lbfgs(400) seeds 3 disc u: cheb(16, 16) quad 24
```

</details>
