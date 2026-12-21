# maxwell

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/maxwell/README.md) &middot; [`maxwell/maxwell.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/maxwell/maxwell.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/maxwell/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/maxwell/maxwell.png" width="440" alt="maxwell, drawn by sel"></a> | <img src="maxwell.png" width="440" alt="maxwell, drawn by sel2metal"> |

**maxwell** — Maxwell's equations in tensor form: the field of a radiating dipole as one spacetime least-squares selection.

Check: the light cone is found, not imposed, and an independent FDTD solve is 1e-3 away.

*argmin em: objective 2.24903e-04 via newton(30), converged, ||grad||_inf 2.0e-04  (2.88 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `maxwell` | a dipole's field in 2+1-D spacetime, until half a light-crossing | **7.40 s** | 77.1 s | **10.42x** | **7.29 s** | 73.7 s (`10.11x`) | 70.3 ms | `PASS 2.2e-02 <= 3e-02` |

```math
\min_{A_\mu}\ \int_0^{T}  \int_{[0,1]^2}\Big[\big(\nabla \cdot E-\rho\big)^2+\big(\partial_tE-\nabla \times B+j\big)^2+\big(\partial_tB+\nabla \times E\big)^2\Big]\,dA\,dt
```

<img src="maxwell.png" width="760" alt="maxwell">

<details><summary>live-imported <code>maxwell/maxwell.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
om   = 2 pi 2.0
sg   = 0.1
Tend = 0.5
eta  = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]
eps  = [[[0, 0, 0], [0, 0, 1], [0, -1, 0]],
        [[0, 0, -1], [0, 0, 0], [1, 0, 0]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]]

G(x, y)  = exp(-((x - 0.5)^2 + (y - 0.5)^2) / (2 sg^2))
s(t)     = sin(om t)
Sq(t)    = (1 - cos(om t)) / om
rho(t, x, y) = 0 - Sq(t) ('[x] G(x, y))
jx(t, x, y)  = s(t) G(x, y)

em = @[p: (R, R, R) -> R, q: (R, R, R) -> R, r: (R, R, R) -> R]
  int[t: 0..Tend, x: 0..1, y: 0..1]
    ((gauss(t, x, y) - rho(t, x, y))^2 + (ampx(t, x, y) - jx(t, x, y))^2
     + (ampy(t, x, y))^2 + (faraday(t, x, y))^2)
  where
    f1(t, x, y) = t y (1 - y) p(t, x, y)
    f2(t, x, y) = t x (1 - x) q(t, x, y)
    f3(t, x, y) = t r(t, x, y)
    gauss(t, x, y)   = ('[x] f1(t, x, y)) + ('[y] f2(t, x, y))
    ampx(t, x, y)    = 0 - ('[t] f1(t, x, y)) - ('[y] f3(t, x, y))
    ampy(t, x, y)    = 0 - ('[t] f2(t, x, y)) + ('[x] f3(t, x, y))
    faraday(t, x, y) = ('[t] f3(t, x, y)) - ('[x] f2(t, x, y)) + ('[y] f1(t, x, y))
    F(t, x, y) = [[0, f1(t, x, y), f2(t, x, y)],
                  [0 - f1(t, x, y), 0, f3(t, x, y)],
                  [0 - f2(t, x, y), 0 - f3(t, x, y), 0]]
    Fup(t, x, y)[m, n] = eta[m, mu] eta[n, nu] F(t, x, y)[mu, nu]
    Ftil(t, x, y)[m] = 0.5 eps[m, mu, nu] F(t, x, y)[mu, nu]
em via newton disc p: cheb(12, 16, 16) disc q: cheb(12, 16, 16) disc r: cheb(12, 16, 16) quad 22

picture[i: 0..60, j: 0..60] = 0 - Tend r(Tend, i / 60, j / 60)
```

</details>
