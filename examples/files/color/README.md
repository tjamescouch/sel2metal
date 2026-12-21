# color

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/color/README.md) &middot; [`color/upsample.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/color/upsample.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/color/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/color/color.png" width="440" alt="color, drawn by sel"></a> | <img src="color.png" width="440" alt="color, drawn by sel2metal"> |

**color** — spectral upsampling for rendering: the smoothest reflectance in [0, 1] whose three tristimulus integrals land on a target color.

Check: each spectrum matches the closed-form QP (R'' spanned by the lobes) to ~4e-6, energy to six decimals.

*argmin upsample: objective 1.01537 via AL[newton(30)], stationary, ||grad||_inf 2.6e-15, violation 7.8e-10  (10.1 ms) · backend `cpu-accelerate-f64`*

```math
\min_{R}\ \int_0^1 R'(t)^2\,dt\quad\text{s.t.}\quad \int \bar x R = X,\ \int \bar y R = Y,\ \int \bar z R = Z,\quad 0 \le R \le 1
```

<img src="color.png" width="760" alt="color">

<details><summary>live-imported <code>color/upsample.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Xt = 0.18
Yt = 0.11
Zt = 0.04

cmf_x(t) = 1.05 * exp(-((t - 0.68) / 0.13)^2) + 0.35 * exp(-((t - 0.16) / 0.08)^2)
cmf_y(t) = 1.00 * exp(-((t - 0.50) / 0.14)^2)
cmf_z(t) = 1.70 * exp(-((t - 0.18) / 0.10)^2)

upsample = @[R: R -> R]
  int[t: 0..1] R'(t)^2
  st int[t: 0..1] cmf_x(t) * R(t) = Xt,
     int[t: 0..1] cmf_y(t) * R(t) = Yt,
     int[t: 0..1] cmf_z(t) * R(t) = Zt,
     R(t) >= 0,
     R(t) <= 1

upsample via newton disc R: cheb(24) quad 40
```

</details>
