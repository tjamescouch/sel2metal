# solitons

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/solitons/README.md) &middot; [`solitons/solitons.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/solitons/solitons.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/solitons/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/solitons/solitons.png" width="440" alt="solitons, drawn by sel"></a> | <img src="solitons.png" width="440" alt="solitons, drawn by sel2metal"> |

**solitons** — four solitons from high energy physics, solved as classical fields, each the least-energy field with its topology: a domain wall, a flux tube, a magnetic monopole and a Skyrmion.

Check: the first three equal their exact energies 2√2/3, π and 4π to 5e-9, and the Skyrmion matches a scipy boundary-value solve.

*argmin skyrmion: objective 1.23145 via lbfgs(400) >> newton(30), stationary, ||grad||_inf 8.8e-11  (0.56 s) · backend `cpu-accelerate-f64`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `skyrmion` | energy of the hedgehog Skyrmion (radial profile BVP) | **0.23 s** | 4.61 s | **20.45x** | **0.22 s** | 2.80 s (`12.97x`) | 12.7 ms | `PASS 1.2e-14 <= 1e-05` |

```math
E_{\text{vortex}}=\min_{f,a}\;2\pi\int_0^{\infty}\Big(\tfrac{a'^2}{2r^2}+\tfrac12f'^2+\tfrac{f^2(1-a)^2}{2r^2}+\tfrac18(f^2-1)^2\Big)\,r\,dr=\pi
```

<img src="solitons.png" width="760" alt="solitons">

<details><summary>live-imported <code>solitons/solitons.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Xk = 10.0
kink = @[v: R -> R] 2 * int[x: 0.0..Xk] (0.5 dphi(x)^2 + 0.25 (phi(x)^2 - 1)^2)
  where phi(x) = x / Xk + x (Xk - x) v(x),
        dphi(x) = ('[x] phi(x))
kink via lbfgs(200) >> newton disc v: cheb(48) quad 128

Xv = 14.0
vortex = @[g: R -> R, h: R -> R] 2 pi * int[r: 0.0..Xv] (0.5 da(r)^2 / r + 0.5 r df(r)^2 + 0.5 f(r)^2 (1 - a(r))^2 / r + 0.125 r (f(r)^2 - 1)^2)
  where f(r) = r / Xv + r (Xv - r) g(r),
        a(r) = (r / Xv)^2 + r^2 (Xv - r) h(r),
        df(r) = ('[r] f(r)),
        da(r) = ('[r] a(r))
vortex via lbfgs(400) >> newton disc g: cheb(48), h: cheb(48) quad 160

Xm = 14.0
monopole = @[p: R -> R, k: R -> R] 4 pi * ((int[x: 0.0..Xm] (dK(x)^2 + (K(x)^2 - 1)^2 / (2 x^2) + 0.5 x^2 dH(x)^2 + K(x)^2 H(x)^2)) + 0.5 Xm (1 - H(Xm))^2 + 1 / (2 Xm))
  where H(x) = x p(x),
        K(x) = (1 - (x / Xm)^2) (1 + x^2 k(x)),
        dH(x) = ('[x] H(x)),
        dK(x) = ('[x] K(x))
monopole via lbfgs(400) >> newton disc p: cheb(40), k: cheb(40) quad 128

Xs = 20.0
skyrmion = @[q: R -> R] (1 / (3 pi)) * ((int[r: 0.0..Xs] (r^2 dF(r)^2 + 2 sin(F(r))^2 (1 + dF(r)^2) + sin(F(r))^4 / r^2)) + 2 Xs F(Xs)^2)
  where F(r) = pi / (1 + r^2) + r q(r),
        dF(r) = ('[r] F(r))
skyrmion via lbfgs(400) >> newton disc q: cheb(60) quad 200
```

</details>
