# h2plus

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/h2plus/README.md) &middot; [`h2plus/h2plus.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/h2plus/h2plus.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/h2plus/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/h2plus/h2plus.png" width="440" alt="h2plus, drawn by sel"></a> | <img src="h2plus.png" width="440" alt="h2plus, drawn by sel2metal"> |

**h2plus** — the simplest molecule: the proton separation is an unknown of the same selection as the wavefunction, so one solve returns the bond, no scan.

Check: lands on the exact Born–Oppenheimer equilibrium (E to 2e-5, R to 3e-6 measured); bond 1.0569 Å, well depth 2.793 eV; the clamped curve's curvature gives 2322 cm⁻¹ vs the measured ω_e = 2321.7.

*argmin bond: objective -0.6025 via AL[newton(30)], converged, ||grad||_inf 0.0021, violation 1.1e-12  (89.5 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{v,\,R}\ \frac{2}{R^2}\!\int\!\big((x^2{-}1)\psi_x^2+(1{-}e^2)\psi_e^2\big)-\frac{4}{R}\!\int\! x\,\psi^2+\frac1R\quad\text{s.t.}\quad\int(x^2{-}e^2)\,\psi^2=1
```

<img src="h2plus.png" width="760" alt="h2plus">

<details><summary>live-imported <code>h2plus/h2plus.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Xm = 12.0
psi(v, b)  = \x e. exp(-b * (x - 1.0)) * v(x, e)
psx(v, b)  = \x e. '[x] psi(v, b)(x, e)
pse(v, b)  = \x e. '[e] psi(v, b)(x, e)
one(x, e)  = 1.0 + 0.0 * x
U(v, b, Rb) = (2.0 / Rb^2) * (int[x: 1.0..Xm, e: -1.0..1.0] ((x^2 - 1.0) * psx(v, b)(x, e)^2 + (1.0 - e^2) * pse(v, b)(x, e)^2))
         - (4.0 / Rb) * (int[x: 1.0..Xm, e: -1.0..1.0] x * psi(v, b)(x, e)^2)
         + 1.0 / Rb

bond = @[v: (R, R) -> R, Rb: R] U(v, 0.9 + 0.26 * Rb, Rb)
  st int[x: 1.0..Xm, e: -1.0..1.0] (x^2 - e^2) * psi(v, 0.9 + 0.26 * Rb)(x, e)^2 = 1
bond via newton disc v: cheb(20, 10) quad 56 start v: one start Rb: 2.5

clamp = @[vc: (R, R) -> R] U(vc, 0.9 + 0.26 * R0, R0)
  st int[x: 1.0..Xm, e: -1.0..1.0] (x^2 - e^2) * psi(vc, 0.9 + 0.26 * R0)(x, e)^2 = 1
clamp via lbfgs(400) >> newton disc vc: cheb(20, 10) quad 56 start vc: one

-- xaxis: z along the molecular axis  (Bohr radii)
picture[i: 0..240] = (exp(-(0.9 + 0.26 * Rb) * (xo - 1.0)) * v(xo, eo))^2
                     / (2.0 * pi * (Rb / 2.0)^3)
  where zi = 0.0 - 4.0 + 8.0 * i / 240,
        az = abs(zi),
        xo = select(az > Rb / 2.0, 2.0 * az / Rb, 1.0),
        eo = select(az > Rb / 2.0, select(zi >= 0.0, 1.0, 0.0 - 1.0), 2.0 * zi / Rb)
picture_x[i: 0..240] = 0.0 - 4.0 + 8.0 * i / 240
```

</details>
