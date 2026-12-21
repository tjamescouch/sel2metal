# trefoil

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/trefoil/README.md) &middot; [`trefoil/trefoil.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/trefoil/trefoil.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/trefoil/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/trefoil/trefoil.png" width="440" alt="trefoil, drawn by sel"></a> | <img src="trefoil.png" width="440" alt="trefoil, drawn by sel2metal"> |

**trefoil** — the potential of a charged knot: 3-D Poisson as an energy argmin.

Check: a DST spectral solve.

*argmin field: objective -2.49032e-06 via newton(30), stationary, ||grad||_inf 1.7e-10  (1.36 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `trefoil` | electrostatic energy of a charged trefoil knot in a box | **6.26 s** | 11.0 s | **1.76x** | **6.21 s** | 5.03 s (`0.81x`) | 0.12 s | `PASS 1.1e-08 <= 2e-02` |

```math
\min_{u}\ \int_{[0,1]^3}\Big(\tfrac12|\nabla u|^2-\rho\,u\Big),\quad u|_{\partial}=0,\qquad\rho=\tfrac1M\sum_k e^{-\|x-c_k\|^2/2s^2}\ \ \text{(}c_k\text{ on a trefoil knot)}
```

<img src="trefoil.png" width="760" alt="trefoil">

<details><summary>live-imported <code>trefoil/trefoil.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
M  = 120
s  = 0.08
tt[i: 0..M-1] = 2 pi i / M
cx[i: 0..M-1] = 0.5 + 0.13 (sin(tt[i]) + 2 sin(2 tt[i]))
cy[i: 0..M-1] = 0.5 + 0.13 (cos(tt[i]) - 2 cos(2 tt[i]))
cz[i: 0..M-1] = 0.5 + 0.22 (0 - sin(3 tt[i]))

rho(x, y, z) = +[k] exp(-((x - cx[k])^2 + (y - cy[k])^2 + (z - cz[k])^2) / (2 s^2)) / M

field = @[w: (R, R, R) -> R]
  int[x: 0..1, y: 0..1, z: 0..1]
    (0.5 (('[x] u(x, y, z))^2 + ('[y] u(x, y, z))^2 + ('[z] u(x, y, z))^2)
     - rho(x, y, z) u(x, y, z))
  where u(x, y, z) = x (1 - x) y (1 - y) z (1 - z) w(x, y, z)
field via newton disc w: cheb(12, 12, 12) quad 32
```

</details>
