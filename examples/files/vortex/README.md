# vortex

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/vortex/README.md) &middot; [`vortex/vortex.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/vortex/vortex.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/vortex/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/vortex/vortex.png" width="440" alt="vortex, drawn by sel"></a> | <img src="vortex.png" width="440" alt="vortex, drawn by sel2metal"> |

**vortex** — the Burgers–Rott vortex family of the 3D Navier–Stokes equations, at three viscosities.

Check: each circulation profile matches the exact closed form.

*argmin stretched: objective 6.35715e-09 via newton(30), stationary, ||grad||_inf 5.1e-16  (10.2 ms) · backend `cpu-accelerate-f64`*

```math
\min_{\Gamma}\ \int_{r}\Big(\tfrac{\gamma}{2}\,r\,\Gamma'(r)+\nu\big(\Gamma''(r)-\tfrac{\Gamma'(r)}{r}\big)\Big)^2dr\qquad\text{(Burgers--Rott: strain against diffusion)}
```

<img src="vortex.png" width="760" alt="vortex">

<details><summary>live-imported <code>vortex/vortex.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
gam     = 2.0
nu_low  = 0.25
nu_mid  = 0.06
nu_high = 0.02

res(v, nu) = int[r: 0.02..1.0] (0.5 * gam * r * gp(r) + nu * (gpp(r) - gp(r) / r))^2
  where g(r)   = r^2 + r * (1.0 - r) * v(r)
        gp(r)  = '[r] g(r)
        gpp(r) = '[r] gp(r)

viscous   = @[v: R -> R] res(v, nu_low)
balanced  = @[v: R -> R] res(v, nu_mid)
stretched = @[v: R -> R] res(v, nu_high)

viscous   via newton disc v: cheb(16) quad 32
balanced  via newton disc v: cheb(16) quad 32
stretched via newton disc v: cheb(16) quad 32

-- xaxis: r
picture[i: 0..200] = ri + (1 - ri) v(ri)
  where ri = 0.02 + 0.98 i / 200
picture_x[i: 0..200] = 0.02 + 0.98 i / 200
```

</details>
