# blowup

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/blowup/README.md) &middot; [`blowup/blowup.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/blowup/blowup.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/blowup/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/blowup/blowup.png" width="440" alt="blowup, drawn by sel"></a> | <img src="blowup.png" width="440" alt="blowup, drawn by sel2metal"> |

**blowup** — finite-time blow-up of u<sub>t</sub> = u<sub>xx</sub> + u³: profile and quantized eigenvalue solved jointly.

Check: every mode matches RK45 shooting (the bell to 7e-13).

*argmin mode1: objective 2.03180e-20 via newton(30), stationary, ||grad||_inf 3.2e-13  (19.5 ms) · backend `cpu-accelerate-f64`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `blowup` | second mode of a nonlinear eigenvalue BVP (Bratu-type) | **32.4 ms** | 5.65 s | **174.40x** | **13.8 ms** | 3.50 s (`253.20x`) | 24.8 ms | `PASS 0.0e+00 <= 1e-08` |

```math
\min_{F,\,\lambda}\ \int_0^{L}\big(F''(y)-\tfrac{y}{2}F'(y)-\lambda F(y)+F(y)^3\big)^2\,dy\qquad\text{(three branches, selected by constraints on }\lambda\text{ and }F\text{)}
```

<img src="blowup.png" width="760" alt="blowup">

<details><summary>live-imported <code>blowup/blowup.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
L = 3.0
A = 1.2

res(v, lam) = int[y: 0.0..L] (Fpp(y) - 0.5 * y * Fp(y) - lam * F(y) + F(y)^3)^2
  where F(y)  = (1.0 - (y / L)^2) * (A + y^2 * v(y))
        Fp(y) = '[y] F(y)
        Fpp(y)= '[y] Fp(y)

mode0 = @[v: R -> R, lam: R] res(v, lam)
  st (1.0 - (2.5 / L)^2) * (A + 2.5^2 * v(2.5)) <= -0.5

mode1 = @[v: R -> R, lam: R] res(v, lam)
  st lam >= 0.2, lam <= 1.6

mode2 = @[v: R -> R, lam: R] res(v, lam)
  st lam >= 1.8

mode0 via newton disc v: cheb(20) quad 40 start lam: -0.4
mode1 via newton disc v: cheb(20) quad 40 start lam: 0.9
mode2 via newton disc v: cheb(22) quad 44 start lam: 2.4

lam0 = 0.0
scan = @[vs: R -> R] res(vs, lam0)
scan via newton disc vs: cheb(28) quad 40

polish = @[vp: R -> R, lamp: R] res(vp, lamp)
polish via newton disc vp: cheb(44) quad 60

-- xaxis: y  (similarity variable)
picture[i: 0..240] = (1.0 - (yi / L)^2) * (A + yi^2 * v(yi))
  where yi = L * i / 240
picture_x[i: 0..240] = L * i / 240
```

</details>
