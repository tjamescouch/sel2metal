# aufbau

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/aufbau/README.md) &middot; [`aufbau/aufbau.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/aufbau/aufbau.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/aufbau/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/aufbau/aufbau.png" width="440" alt="aufbau, drawn by sel"></a> | <img src="aufbau.png" width="440" alt="aufbau, drawn by sel2metal"> |

**aufbau** — the shells, and why 4s fills before 3d: one selection per (n, l), orthogonal to the states below; screening breaks the Coulomb degeneracy by penetration.

Check: eight Coulomb states land on −1/(2n²) (degenerate to 1e-7); every screened level matches a Richardson-extrapolated FD eigensolver; E(3s)&lt;E(3p)&lt;E(3d) and E(4s)&lt;E(3d) — the aufbau inversion — with every witness certified; twelve rungs solve via eigen (the global optimum, no start), and the three the eigen witness refuses to certify stay iterative — on 3d the refusal is earned, a 2e-4 gap pinned as a check.

*argmin z3d: objective -0.0768565 via AL[newton(30)], stationary, ||grad||_inf 8.8e-13, violation 1.9e-14  (0.67 s) · backend `cpu-accelerate-f64`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `aufbau` | screened-atom 2p and 3p energies (radial eigenproblem) | **31.2 ms** | 6.90 s | **220.90x** | **21.4 ms** | 2.99 s (`139.90x`) | 28.0 ms | `PASS 8.6e-13 <= 2e-04` |

```math
E_{nl}=\min_u\int_0^{R_m}\Big(\tfrac12u'^2+\frac{l(l+1)}{2r^2}u^2-\frac{Z(r)}{r}u^2\Big)dr\quad\text{s.t.}\quad\int u^2=1,\ u\perp\text{same-}l\text{ states below}
```

<img src="aufbau.png" width="760" alt="aufbau">

<details><summary>live-imported <code>aufbau/aufbau.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Rm = 60.0
Zc = 8.0
sc = 1.0
scr(r) = 1.0 + (Zc - 1.0) * exp(-r / sc)

n0 = Rm^2.0 / 4.0
n1 = (2.0 * Rm / 3.0)^2.0 * (Rm / 3.0)
n2 = (3.0 * Rm / 4.0)^3.0 * (Rm / 4.0)
n3 = (4.0 * Rm / 5.0)^4.0 * (Rm / 5.0)
e0(r) = r * (Rm - r) / n0
e1(r) = r^2.0 * (Rm - r) / n1
e2(r) = r^3.0 * (Rm - r) / n2
e3(r) = r^4.0 * (Rm - r) / n3
r0(w) = \r. e0(r) * w(r)
r1(w) = \r. e1(r) * w(r)
r2(w) = \r. e2(r) * w(r)
r3(w) = \r. e3(r) * w(r)
d0(w) = \r. '[r] r0(w)(r)
d1(w) = \r. '[r] r1(w)(r)
d2(w) = \r. '[r] r2(w)(r)
d3(w) = \r. '[r] r3(w)(r)

q0(r) = (Rm - r)^2.0 / n0^2.0
q1(r) = r^2.0 * (Rm - r)^2.0 / n1^2.0
q2(r) = r^4.0 * (Rm - r)^2.0 / n2^2.0
q3(r) = r^6.0 * (Rm - r)^2.0 / n3^2.0

g3d(r) = exp(-r / 3.0)
g4f(r) = exp(-r / 4.0)
y3d(r) = exp(-0.7 * r)

c1s = @[u1: R -> R] int[r: 0.0..Rm] (0.5 * d0(u1)(r)^2 - r * q0(r) * u1(r)^2)
  st int[r: 0.0..Rm] r0(u1)(r)^2 = 1
c1s via eigen disc u1: cheb(72) quad 130

c2s = @[u2: R -> R] int[r: 0.0..Rm] (0.5 * d0(u2)(r)^2 - r * q0(r) * u2(r)^2)
  st int[r: 0.0..Rm] r0(u2)(r)^2 = 1,
     int[r: 0.0..Rm] r0(u2)(r) * r0(u1)(r) = 0
c2s via eigen disc u2: cheb(72) quad 130

c3s = @[u3: R -> R] int[r: 0.0..Rm] (0.5 * d0(u3)(r)^2 - r * q0(r) * u3(r)^2)
  st int[r: 0.0..Rm] r0(u3)(r)^2 = 1,
     int[r: 0.0..Rm] r0(u3)(r) * r0(u1)(r) = 0,
     int[r: 0.0..Rm] r0(u3)(r) * r0(u2)(r) = 0
c3s via eigen disc u3: cheb(72) quad 130

c4s = @[u4: R -> R] int[r: 0.0..Rm] (0.5 * d0(u4)(r)^2 - r * q0(r) * u4(r)^2)
  st int[r: 0.0..Rm] r0(u4)(r)^2 = 1,
     int[r: 0.0..Rm] r0(u4)(r) * r0(u1)(r) = 0,
     int[r: 0.0..Rm] r0(u4)(r) * r0(u2)(r) = 0,
     int[r: 0.0..Rm] r0(u4)(r) * r0(u3)(r) = 0
c4s via eigen disc u4: cheb(72) quad 130

c2p = @[p2: R -> R] int[r: 0.0..Rm] (0.5 * d1(p2)(r)^2 + q1(r) * p2(r)^2 - r * q1(r) * p2(r)^2)
  st int[r: 0.0..Rm] r1(p2)(r)^2 = 1
c2p via eigen disc p2: cheb(72) quad 130

c3p = @[p3: R -> R] int[r: 0.0..Rm] (0.5 * d1(p3)(r)^2 + q1(r) * p3(r)^2 - r * q1(r) * p3(r)^2)
  st int[r: 0.0..Rm] r1(p3)(r)^2 = 1,
     int[r: 0.0..Rm] r1(p3)(r) * r1(p2)(r) = 0
c3p via eigen disc p3: cheb(72) quad 130

c3d = @[dd3: R -> R] int[r: 0.0..Rm] (0.5 * d2(dd3)(r)^2 + 3.0 * q2(r) * dd3(r)^2 - r * q2(r) * dd3(r)^2)
  st int[r: 0.0..Rm] r2(dd3)(r)^2 = 1
c3d via newton disc dd3: cheb(72) quad 130 start dd3: g3d

c4f = @[f4: R -> R] int[r: 0.0..Rm] (0.5 * d3(f4)(r)^2 + 6.0 * q3(r) * f4(r)^2 - r * q3(r) * f4(r)^2)
  st int[r: 0.0..Rm] r3(f4)(r)^2 = 1
c4f via newton disc f4: cheb(72) quad 130 start f4: g4f

z1s = @[v1: R -> R] int[r: 0.0..Rm] (0.5 * d0(v1)(r)^2 - scr(r) * r * q0(r) * v1(r)^2)
  st int[r: 0.0..Rm] r0(v1)(r)^2 = 1
z1s via eigen disc v1: cheb(88) quad 150

z2s = @[v2: R -> R] int[r: 0.0..Rm] (0.5 * d0(v2)(r)^2 - scr(r) * r * q0(r) * v2(r)^2)
  st int[r: 0.0..Rm] r0(v2)(r)^2 = 1,
     int[r: 0.0..Rm] r0(v2)(r) * r0(v1)(r) = 0
z2s via eigen disc v2: cheb(88) quad 150

z3s = @[v3: R -> R] int[r: 0.0..Rm] (0.5 * d0(v3)(r)^2 - scr(r) * r * q0(r) * v3(r)^2)
  st int[r: 0.0..Rm] r0(v3)(r)^2 = 1,
     int[r: 0.0..Rm] r0(v3)(r) * r0(v1)(r) = 0,
     int[r: 0.0..Rm] r0(v3)(r) * r0(v2)(r) = 0
z3s via eigen disc v3: cheb(88) quad 150

z4s = @[v4: R -> R] int[r: 0.0..Rm] (0.5 * d0(v4)(r)^2 - scr(r) * r * q0(r) * v4(r)^2)
  st int[r: 0.0..Rm] r0(v4)(r)^2 = 1,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v1)(r) = 0,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v2)(r) = 0,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v3)(r) = 0
z4s via eigen disc v4: cheb(88) quad 150

z2p = @[w2: R -> R] int[r: 0.0..Rm] (0.5 * d1(w2)(r)^2 + q1(r) * w2(r)^2 - scr(r) * r * q1(r) * w2(r)^2)
  st int[r: 0.0..Rm] r1(w2)(r)^2 = 1
z2p via eigen disc w2: cheb(88) quad 150

z3p = @[w3: R -> R] int[r: 0.0..Rm] (0.5 * d1(w3)(r)^2 + q1(r) * w3(r)^2 - scr(r) * r * q1(r) * w3(r)^2)
  st int[r: 0.0..Rm] r1(w3)(r)^2 = 1,
     int[r: 0.0..Rm] r1(w3)(r) * r1(w2)(r) = 0
z3p via eigen disc w3: cheb(88) quad 150

z3d = @[x3: R -> R] int[r: 0.0..Rm] (0.5 * d2(x3)(r)^2 + 3.0 * q2(r) * x3(r)^2 - scr(r) * r * q2(r) * x3(r)^2)
  st int[r: 0.0..Rm] r2(x3)(r)^2 = 1
z3d via newton disc x3: cheb(88) quad 150 start x3: y3d

-- xaxis: r  (Bohr radii)
picture[i: 0..240] = (e0(ri) * u1(ri))^2
  where ri = Rm * i / 240
picture_x[i: 0..240] = Rm * i / 240
```

</details>
