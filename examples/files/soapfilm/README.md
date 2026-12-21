# soapfilm

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/soapfilm/README.md) &middot; [`soapfilm/soapfilm.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/soapfilm/soapfilm.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/soapfilm/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/soapfilm/soapfilm.png" width="440" alt="soapfilm, drawn by sel"></a> | <img src="soapfilm.png" width="440" alt="soapfilm, drawn by sel2metal"> |

**soapfilm** — the minimal surface pinned to a wavy wire.

The whole problem is three lines:

*argmin area: objective 1.16242 via lbfgs(100) >> newton(30), stationary, ||grad||_inf 1.3e-15  (0.90 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `soapfilm` | minimal surface over a square, 48x48 | **0.15 s** | 4.36 s | **28.55x** | **0.14 s** | 1.29 s (`9.19x`) | 44.1 ms | `PASS 7.1e-15 <= 2e-03` |

```math
\min_{v}\ \int_0^1\int_0^1 \sqrt{1 + u_x^2 + u_y^2}\;dx\,dy,\qquad u = g + x(1-x)\,y(1-y)\,v(x,y)
```

<img src="soapfilm.png" width="760" alt="soapfilm">

<details><summary>live-imported <code>soapfilm/soapfilm.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
a = 0.4
g(x, y) = a sin(2 pi x) (1 - y)

area = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
area via lbfgs(100) >> newton disc v: cheb(14, 12)
```

</details>
