# nls3d

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/nls3d/README.md) &middot; [`nls3d/nls3d.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/nls3d/nls3d.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/nls3d/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/nls3d/nls3d.png" width="440" alt="nls3d, drawn by sel"></a> | <img src="nls3d.png" width="440" alt="nls3d, drawn by sel2metal"> |

**nls3d** — 3D supercritical NLS collapse: the complex profile and both nonlinear eigenvalues in one selection, three branches from three starts.

Check: each branch is confirmed by independent RK45 shooting (to 2.8e-8).

*argmin nls3d_far: objective 7.44472e-09 via lbfgs(2500) >> newton(30), stationary, ||grad||_inf 6.6e-11  (0.51 s) · backend `cpu-accelerate-f64`*

```math
\min_{U}\ \int_0^{L}y^2\,\Big|U''+\tfrac{2}{y}U'-U+|U|^2U+i\,b\,(U+y\,U')\Big|^2dy\ +\ \text{tail conditions at }y=L,\qquad U=u+iw
```

<img src="nls3d.png" width="760" alt="nls3d">

<details><summary>live-imported <code>nls3d/nls3d.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
L  = 10.0
A0 = 1.88
b0 = 0.92
d  = 1.0

obj(f, g, A, b) =
  (int[y: 0.05..L] (ru(y)^2 + rw(y)^2))
  + 10.0 * ((L * up(L) + u(L) - w(L) / b)^2 + (L * wp(L) + w(L) + u(L) / b)^2)
  where u(y)  = A / (1 + d * y^2 / 4) + (y / L)^2 * f(y)
        w(y)  = (y / L)^2 * g(y)
        up(y) = '[y] u(y)
        wp(y) = '[y] w(y)
        upp(y)= '[y] up(y)
        wpp(y)= '[y] wp(y)
        r2(y) = u(y)^2 + w(y)^2
        ru(y) = y * upp(y) + 2.0 * up(y) - y * (u(y) + b * (w(y) + y * wp(y)) - r2(y) * u(y))
        rw(y) = y * wpp(y) + 2.0 * wp(y) - y * (w(y) - b * (u(y) + y * up(y)) - r2(y) * w(y))

nls3d = @[f: R -> R, g: R -> R, A: R, b: R] obj(f, g, A, b)
nls3d via newton disc f: cheb(22) disc g: cheb(22) quad 48 start A: A0 start b: b0

nls3d_far = @[f: R -> R, g: R -> R, A: R, b: R] obj(f, g, A, b)
nls3d_far via lbfgs >> newton disc f: cheb(22) disc g: cheb(22) quad 48 start A: A0 start b: b0

-- xaxis: y  (similarity variable)
picture[i: 0..240] = sqrt((A / (1 + d * yi^2 / 4) + (yi / L)^2 * f(yi))^2 + ((yi / L)^2 * g(yi))^2)
  where yi = L * i / 240
picture_x[i: 0..240] = L * i / 240
```

</details>
