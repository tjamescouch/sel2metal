# stokes

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/stokes/README.md) &middot; [`stokes/stokes.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/stokes/stokes.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/stokes/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/stokes/stokes.png" width="440" alt="stokes, drawn by sel"></a> | <img src="stokes.png" width="440" alt="stokes, drawn by sel2metal"> |

**stokes** — least dissipation <code>st div(u) = 0</code>: a constraint on a continuum.

Check: exact to 2e-9.

*argmin stokes: objective -0.00413757 via AL[newton(30)], stationary, ||grad||_inf 3.0e-12, violation 4.5e-10  (5.78 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{u}\ \int_0^1\int_0^1\Big(\tfrac12\,\lVert\nabla u\rVert^2 - f\cdot u\Big)\,dx\,dy\quad\text{s.t.}\quad \nabla\cdot u = 0
```

<img src="stokes.png" width="760" alt="stokes">

<details><summary>live-imported <code>stokes/stokes.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
xi(t) = t (1 - t)
psi(x, y) = xi(x)^2 xi(y)^2 sin(2 pi x)
us1 = dy(psi)
us2(x, y) = 0 - dx(psi)(x, y)
f1(x, y) = 0 - lap(us1)(x, y)
f2(x, y) = 0 - lap(us2)(x, y)

stokes = @[v: (R, R) -> R[2]]
  int[x: 0..1, y: 0..1]
    (0.5 (('[x] u1(x, y))^2 + ('[y] u1(x, y))^2 + ('[x] u2(x, y))^2 + ('[y] u2(x, y))^2)
     - f1(x, y) u1(x, y) - f2(x, y) u2(x, y))
  st div(u)(x, y) = 0
  where
    u1(x, y) = xi(x) xi(y) v(x, y)[0]
    u2(x, y) = xi(x) xi(y) v(x, y)[1]
    u(x, y) = [u1(x, y), u2(x, y)]
stokes via newton disc v: cheb(14, 12)

picture[j: 0..60, i: 0..60] = xi(i / 60) xi(j / 60) sqrt(v(i / 60, j / 60)[0]^2 + v(i / 60, j / 60)[1]^2)
```

</details>
