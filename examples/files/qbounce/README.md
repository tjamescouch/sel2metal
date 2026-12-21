# qbounce

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/qbounce/README.md) &middot; [`qbounce/qbounce.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/qbounce/qbounce.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/qbounce/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/qbounce/qbounce.png" width="440" alt="qbounce, drawn by sel"></a> | <img src="qbounce.png" width="440" alt="qbounce, drawn by sel2metal"> |

**qbounce** — a neutron bouncing on a mirror under gravity: quantum states tens of micrometres tall, the system the ILL experiment measured.

Check: the eigenvalues equal Airy zeros / 2^⅓ to ten digits; the CODATA conversion puts the ground state at 13.7 µm and 1.41 peV.

*argmin n3: objective 6.30526 via AL[newton(30)], stationary, ||grad||_inf 6.0e-15, violation 2.2e-16  (32.1 ms) · backend `cpu-accelerate-f64`*

```math
E_n=\min_u \int_0^{Z_m}\Big(\tfrac12u'(z)^2+z\,u(z)^2\Big)dz\quad\text{s.t.}\quad\int u^2=1\ \big(\perp\text{ the states below}\big),\qquad E_n=\frac{-a_n}{2^{1/3}}
```

<img src="qbounce.png" width="760" alt="qbounce">

<details><summary>live-imported <code>qbounce/qbounce.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Zm = 14.0
bz(w)  = \z. z * (Zm - z) * w(z) / 49.0
dbz(w) = \z. '[z] bz(w)(z)
b1s(z) = exp(-(z - 1.5)^2)
b2s(z) = (z - 2.5) * exp(-(z - 2.5)^2 / 2.0)
b3s(z) = ((z - 3.5)^2 - 1.0) * exp(-(z - 3.5)^2 / 3.0)

n1 = @[a1: R -> R] int[z: 0.0..Zm] (0.5 * dbz(a1)(z)^2 + z * bz(a1)(z)^2)
  st int[z: 0.0..Zm] bz(a1)(z)^2 = 1
n1 via newton disc a1: cheb(48) quad 80 start a1: b1s

n2 = @[a2: R -> R] int[z: 0.0..Zm] (0.5 * dbz(a2)(z)^2 + z * bz(a2)(z)^2)
  st int[z: 0.0..Zm] bz(a2)(z)^2 = 1,
     int[z: 0.0..Zm] bz(a2)(z) * bz(a1)(z) = 0
n2 via newton disc a2: cheb(48) quad 80 start a2: b2s

n3 = @[a3: R -> R] int[z: 0.0..Zm] (0.5 * dbz(a3)(z)^2 + z * bz(a3)(z)^2)
  st int[z: 0.0..Zm] bz(a3)(z)^2 = 1,
     int[z: 0.0..Zm] bz(a3)(z) * bz(a1)(z) = 0,
     int[z: 0.0..Zm] bz(a3)(z) * bz(a2)(z) = 0
n3 via newton disc a3: cheb(48) quad 80 start a3: b3s

-- xaxis: height z  (units of 7.39 um)
picture[i: 0..240] = bz(a1)(zi)^2
  where zi = Zm * i / 240
picture_x[i: 0..240] = Zm * i / 240
```

</details>
