# hydrogen

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/hydrogen/README.md) &middot; [`hydrogen/hydrogen.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/hydrogen/hydrogen.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/hydrogen/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/hydrogen/hydrogen.png" width="440" alt="hydrogen, drawn by sel"></a> | <img src="hydrogen.png" width="440" alt="hydrogen, drawn by sel2metal"> |

**hydrogen** — the real atom: solve the radial functional, then read off the experiments by unit conversion alone.

Check: ionization 13.5983 eV (measured 13.5984), Lyman-α 121.568 nm (121.567), the 21 cm line 1420.5 MHz (1420.4) from the solved density at the proton — and 1418.8 without the electron's anomalous moment, so the line sees QED; polarizability 9/2 a₀³ to 2e-5.

*argmin stark: objective -2.25 via newton(30), stationary, ||grad||_inf 7.1e-13  (35.0 ms) · backend `cpu-accelerate-f64`*

```math
E_{1s}=\min_u \int_0^{R_m}\Big(\tfrac12 u'(r)^2-\frac{u(r)^2}{r}\Big)dr\quad\text{s.t.}\quad\int_0^{R_m}u^2=1,\qquad u(r)=r\,R(r)
```

<img src="hydrogen.png" width="760" alt="hydrogen">

<details><summary>live-imported <code>hydrogen/hydrogen.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Rm = 30.0
env(r) = r * (Rm - r) / 225.0
rad(w)  = \r. env(r) * w(r)
drad(w) = \r. '[r] rad(w)(r)
sk1(r) = exp(-r)
sk2(r) = (1.0 - r / 2.0) * exp(-r / 2.0)

h1s = @[w1: R -> R] int[r: 0.0..Rm] (0.5 * drad(w1)(r)^2 - (r * (Rm - r)^2 / 50625.0) * w1(r)^2)
  st int[r: 0.0..Rm] rad(w1)(r)^2 = 1
h1s via newton disc w1: cheb(56) quad 96 start w1: sk1

h2s = @[w2: R -> R] int[r: 0.0..Rm] (0.5 * drad(w2)(r)^2 - (r * (Rm - r)^2 / 50625.0) * w2(r)^2)
  st int[r: 0.0..Rm] rad(w2)(r)^2 = 1,
     int[r: 0.0..Rm] rad(w2)(r) * rad(w1)(r) = 0
h2s via newton disc w2: cheb(56) quad 96 start w2: sk2

pf(g)  = \r. r^2 * (Rm - r) * g(r) / 4000.0
dpf(g) = \r. '[r] pf(g)(r)
stark = @[g: R -> R] (4.0 * pi / 3.0) * ((int[r: 0.0..Rm] (0.5 * dpf(g)(r)^2 + (r * (Rm - r) * g(r) / 4000.0)^2 - r^3 * ((Rm - r) * g(r) / 4000.0)^2 + 0.5 * pf(g)(r)^2))
        + (2.0 / sqrt(4.0 * pi)) * (int[r: 0.0..Rm] pf(g)(r) * r * rad(w1)(r)))
stark via newton disc g: cheb(56) quad 96

-- xaxis: r  (Bohr radii)
picture[i: 0..240] = rad(w1)(ri)^2
  where ri = Rm * i / 240
picture_x[i: 0..240] = Rm * i / 240
```

</details>
