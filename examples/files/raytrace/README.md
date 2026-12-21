# raytrace

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/raytrace/README.md) &middot; [`raytrace/raytrace.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/raytrace/raytrace.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/raytrace/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/raytrace/raytrace.png" width="440" alt="raytrace, drawn by sel"></a> | <img src="raytrace.png" width="440" alt="raytrace, drawn by sel2metal"> |

**raytrace** — a ray tracer run backwards: from the pixels to the ball's centre, radius and colour, and what a picture cannot say about distance.

Check: a separate renderer in numpy; all seven numbers to 1e-6.

*argmin fit: objective 6.06395e-27 via lbfgs(2500), stationary, ||grad||_inf 7.6e-13  (31.8 ms) · backend `cpu-accelerate-f64`*

```math
\min_{c,\,r,\,a}\ \sum_{\text{pixels}}\big\lVert \mathrm{picture} - \mathrm{shade}(c, r, a)\big\rVert^2
```

<img src="raytrace.png" width="760" alt="raytrace">

<details><summary>live-imported <code>raytrace/raytrace.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
eye = -3.0
sig(s) = 1.0 / (1.0 + exp(-s))
soft(a) = 0.5 * (a + sqrt(a^2 + 0.001))

hx = lx - dx
hy = ly - dy
hz = lz - dz
hn = sqrt(hx^2 + hy^2 + hz^2)

sky(low, rise) = low + rise * (0.5 + 0.5 * dy)

shade(cx, cy, cz, r, colour, behind) = hit * (colour * diff + spec) + (1.0 - hit) * behind
  where b     = -dx * cx - dy * cy + dz * (eye - cz)
        disc  = b^2 - (cx^2 + cy^2 + (eye - cz)^2 - r^2)
        hit   = sig(14.0 * disc)
        t     = -b - sqrt(soft(disc))
        nx    = (dx * t - cx) / r
        ny    = (dy * t - cy) / r
        nz    = (eye + dz * t - cz) / r
        diff  = 0.14 + 0.86 * soft(nx * lx + ny * ly + nz * lz)
        spec  = 0.62 * soft((nx * hx + ny * hy + nz * hz) / hn)^24

fit = @[cx, cy, cz, r, cr, cg, cb] ||red - shade(cx, cy, cz, r, cr, sky(0.04, 0.05))||^2
                                 + ||green - shade(cx, cy, cz, r, cg, sky(0.05, 0.07))||^2
                                 + ||blue - shade(cx, cy, cz, r, cb, sky(0.13, 0.16))||^2
  st r >= 0.15, r <= 1.5,
     cr >= 0, cr <= 1,
     cg >= 0, cg <= 1,
     cb >= 0, cb <= 1
fit via lbfgs start cx: -0.05, cy: -0.08, cz: 0.40, r: 0.52, cr: 0.28, cg: 0.72, cb: 0.88

side = sqrt(len(dx))
picture[i: 0..side-1, j: 0..side-1] = shade(cx, cy, cz, r, cr, sky(0.04, 0.05))[side * (side - 1 - i) + j]
```

</details>
