# teapot

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/teapot/README.md) &middot; [`teapot/teapot.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/teapot/teapot.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/teapot/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/teapot/teapot.png" width="440" alt="teapot, drawn by sel"></a> | <img src="teapot.png" width="440" alt="teapot, drawn by sel2metal"> |

**teapot** — a teapot with no mesh: distance formulas welded by a soft minimum, and the renderer is sel too.

Check: 1,500 rays against a brute-force tracer in numpy, and normals against finite differences.

*evaluated all7 [7, 19200]  (7.62 s, cpu-accelerate-f64) · backend `cpu-accelerate-f64`*

```math
\mathrm{smin}_k(a,b)=\min(a,b)-\frac{\max(k-|a-b|,0)^2}{4k},\qquad t_{j}=t_{j-1}+0.9\,d(o+t_{j-1}r)
```

<img src="teapot.png" width="760" alt="teapot">

<details><summary>live-imported <code>teapot/teapot.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
clamp(t, lo, hi) = max(lo, min(hi, t))
smin(a, b, k) = min(a, b) - max(k - abs(a - b), 0.0)^2 / (4.0 * k)
smax(a, b, k) = -smin(-a, -b, k)

sd_sphere(px, py, pz, r) = sqrt(px^2 + py^2 + pz^2) - r

sd_ellipsoid(px, py, pz, rx, ry, rz) = k0 * (k0 - 1.0) / max(k1, 1e-6)
  where k0 = sqrt((px / rx)^2 + (py / ry)^2 + (pz / rz)^2)
        k1 = sqrt((px / (rx * rx))^2 + (py / (ry * ry))^2 + (pz / (rz * rz))^2)

sd_torus_xy(px, py, pz, R, r) = sqrt((sqrt(px^2 + py^2) - R)^2 + pz^2) - r
sd_torus_xz(px, py, pz, R, r) = sqrt((sqrt(px^2 + pz^2) - R)^2 + py^2) - r

sd_cap(px, py, pz, ax, ay, az, bx, by, bz, r) = sqrt(dx^2 + dy^2 + dz^2) - r
  where bax = bx - ax
        bay = by - ay
        baz = bz - az
        pax = px - ax
        pay = py - ay
        paz = pz - az
        h = clamp((pax * bax + pay * bay + paz * baz) / (bax^2 + bay^2 + baz^2), 0.0, 1.0)
        dx = pax - bax * h
        dy = pay - bay * h
        dz = paz - baz * h

sd_tcap(px, py, pz, ax, ay, az, bx, by, bz, r1, r2) = sqrt(dx^2 + dy^2 + dz^2) - (r1 + (r2 - r1) * h)
  where bax = bx - ax
        bay = by - ay
        baz = bz - az
        pax = px - ax
        pay = py - ay
        paz = pz - az
        h = clamp((pax * bax + pay * bay + paz * baz) / (bax^2 + bay^2 + baz^2), 0.0, 1.0)
        dx = pax - bax * h
        dy = pay - bay * h
        dz = paz - baz * h

pot(wx, wy, wz) = smin(smin(body_all, spout, 0.08), handle, 0.03)
  where c = 0.92718385
        s = 0.37460659
        x = c * wx + s * wz
        y = wy
        z = -s * wx + c * wz
        belly_raw = sd_ellipsoid(x, y, z, 0.88, 0.62, 0.88)
        belly     = smax(belly_raw, -(y + 0.56), 0.04)
        foot      = sd_torus_xz(x, y + 0.55, z, 0.50, 0.06)
        collar    = sd_torus_xz(x, y - 0.52, z, 0.52, 0.045)
        body_mid  = smin(smin(belly, foot, 0.03), collar, 0.03)
        lid_dome  = smax(sd_ellipsoid(x, y - 0.44, z, 0.58, 0.28, 0.58), -(y - 0.50), 0.02)
        knob_stem = sd_cap(x, y, z, 0.0, 0.68, 0.0, 0.0, 0.82, 0.0, 0.065)
        knob      = sd_sphere(x, y - 0.88, z, 0.13)
        body_all  = smin(smin(body_mid, lid_dome, 0.02), smin(knob_stem, knob, 0.025), 0.025)
        sp1   = sd_tcap(x, y, z, 0.68, -0.18, 0.0, 1.08, -0.02, 0.0, 0.17, 0.12)
        sp2   = sd_tcap(x, y, z, 1.08, -0.02, 0.0, 1.38, 0.44, 0.0, 0.12, 0.085)
        lip   = sd_sphere(x - 1.41, y - 0.47, z, 0.088)
        spout = smin(smin(sp1, sp2, 0.06), lip, 0.03)
        handle_raw = sd_torus_xy(x + 0.78, y - 0.04, z, 0.42, 0.075)
        handle     = smax(handle_raw, x + 0.42, 0.02)

floor_y = -0.61
scene(x, y, z) = min(pot(x, y, z), y - floor_y)

gx(x, y, z) = '[x] sum(scene(x, y, z))
gy(x, y, z) = '[y] sum(scene(x, y, z))
gz(x, y, z) = '[z] sum(scene(x, y, z))

o = [0.15, 0.85, 4.15]
T[0] = 0.05 + 0.0 * dx
T[k: 0..200] = T[k-1] + 0.9 * scene(o[0] + T[k-1] * dx, o[1] + T[k-1] * dy, o[2] + T[k-1] * dz)
t = T[200]
px = o[0] + t * dx
py = o[1] + t * dy
pz = o[2] + t * dz
left = scene(px, py, pz)
hit = (left < 0.001) * (t < 14.0) * 1.0

ux = gx(px, py, pz)
uy = gy(px, py, pz)
uz = gz(px, py, pz)
un = sqrt(ux^2 + uy^2 + uz^2 + 1e-12)
nx = ux / un
ny = uy / un
nz = uz / un

unit(v) = v / sqrt(v . v)
l1 = unit([-2.2, 3.0, 2.4])
l2 = unit([2.6, 1.2, -1.5])
toward(s) = scene(px + 0.012 * nx + s * l1[0], py + 0.012 * ny + s * l1[1], pz + 0.012 * nz + s * l1[2])
S[0] = 0.04 + 0.0 * dx
S[k: 0..48] = S[k-1] + clamp(toward(S[k-1]), 0.02, 0.35)
R[0] = 1.0 + 0.0 * dx
R[k: 0..48] = min(R[k-1], 11.0 * toward(S[k-1]) / S[k-1])
shadow = clamp(R[48], 0.0, 1.0)

probe(h) = h - scene(px + h * nx, py + h * ny, pz + h * nz)
ao = clamp(1.0 - 2.2 * (probe(0.11) + 0.65 * probe(0.20) + 0.65^2 * probe(0.29) + 0.65^3 * probe(0.38) + 0.65^4 * probe(0.47)), 0.0, 1.0)

onfloor = (py - floor_y < 0.003) * 1.0
mix(a, b, s) = a * (1.0 - s) + b * s
facing(v) = max(nx * v[0] + ny * v[1] + nz * v[2], 0.0)
hx = l1[0] - dx
hy = l1[1] - dy
hz = l1[2] - dz
half = max(nx * hx + ny * hy + nz * hz, 0.0) / sqrt(hx^2 + hy^2 + hz^2)
spec = mix(0.55 * half^48, 0.06 * half^16, onfloor) * shadow
rim = 0.35 * (1.0 - max(-(nx * dx + ny * dy + nz * dz), 0.0))^3.5 * (1.0 - onfloor)
tile = 0.5 + 0.5 * sin(pi * px) * sin(pi * pz)
up = clamp(0.5 + 0.5 * dy, 0.0, 1.0)
haze = 1.0 - exp(-0.008 * t^2)
channel(copper, ground, edge, low, high) = mix(sky, mix(lit, sky, haze), hit)
  where sky = mix(low, high, up)
        paint = mix(copper, ground + 0.025 * tile, onfloor)
        lit = paint * (1.15 * facing(l1) * shadow + (0.30 * facing(l2) + 0.14) * ao) + spec + edge * rim
tone(c) = clamp(c / (1.0 + c), 0.0, 1.0)^(1.0 / 2.2)
red   = tone(channel(0.74, 0.10, 0.38, 0.07, 0.14))
green = tone(channel(0.45, 0.11, 0.46, 0.09, 0.18))
blue  = tone(channel(0.24, 0.13, 0.62, 0.14, 0.27))

picture[i: 0..rows-1, j: 0..cols-1] = green[cols * (rows - 1 - i) + j]
```

</details>
