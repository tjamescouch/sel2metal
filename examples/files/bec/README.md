# bec

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/bec/README.md) &middot; [`bec/bec.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/bec/bec.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/bec/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/bec/bec.png" width="440" alt="bec, drawn by sel"></a> | <img src="bec.png" width="440" alt="bec, drawn by sel2metal"> |

**bec** — a rotating Bose-Einstein condensate: the Gross-Pitaevskii energy over a complex order parameter, with a continuum norm constraint: the seed places eight quantised vortices — one central, seven in a ring — and the minimiser relaxes them; no lower state was found from ten independent layouts.

Check: the norm and energy re-measured by trapezoid rule, the walls carry no density (the check that catches a truncating box), and the phase circulation around every core is +1.0000 exactly.

*argmin bec: objective 2.62633 via AL[lbfgs(360)], stationary, ||grad||_inf 6.6e-08, violation 3.1e-12  (25.4 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{\psi=u+iv}\ \int_{[-6,6]^2}\Big(\tfrac12|\nabla\psi|^2+\tfrac12 r^2|\psi|^2+\tfrac{g}{2}|\psi|^4-\Omega\,\mathrm{Re}\,\psi^{*}L_z\psi\Big)\,dA\quad\text{s.t.}\quad\int|\psi|^2=1,\qquad L_z=-i(x\,\partial_y-y\,\partial_x)
```

<img src="bec.png" width="760" alt="bec">

<details><summary>live-imported <code>bec/bec.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
omega = 0.88
g = 80.0

bec = @[u: (R, R) -> R, v: (R, R) -> R]
  int[x: -6..6, y: -6..6] (
    0.5 * (dx(u)(x, y)^2 + dy(u)(x, y)^2 + dx(v)(x, y)^2 + dy(v)(x, y)^2)
    + 0.5 * (x^2 + y^2) * (u(x, y)^2 + v(x, y)^2)
    + 0.5 * g * (u(x, y)^2 + v(x, y)^2)^2
    - omega * (u(x, y) * (x * dy(v)(x, y) - y * dx(v)(x, y))
               - v(x, y) * (x * dy(u)(x, y) - y * dx(u)(x, y)))
  )
  st int[x: -6..6, y: -6..6] (u(x, y)^2 + v(x, y)^2) = 1

re2(x, y) = x^2 - y^2
im2(x, y) = 2 x y
re4(x, y) = re2(x, y)^2 - im2(x, y)^2
im4(x, y) = 2 re2(x, y) im2(x, y)
re8(x, y) = re4(x, y)^2 - im4(x, y)^2
im8(x, y) = 2 re4(x, y) im4(x, y)
env(x, y) = 0.001 exp(-(x^2 + y^2) / 4)
su(x, y) = env(x, y) (re8(x, y) - 2.3^7 x)
sv(x, y) = env(x, y) (im8(x, y) - 2.3^7 y)

bec via lbfgs >> lbfgs >> lbfgs disc u: cheb(34, 34), v: cheb(34, 34) quad 50
  start u: su, v: sv

picture[i: 0..120, j: 0..120] = u(xi, yj)^2 + v(xi, yj)^2
  where xi = -6 + 12 i / 120, yj = -6 + 12 j / 120
```

</details>
