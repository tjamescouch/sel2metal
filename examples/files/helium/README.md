# helium

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/helium/README.md) &middot; [`helium/helium.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/helium/helium.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/helium/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/helium/helium.png" width="440" alt="helium, drawn by sel"></a> | <img src="helium.png" width="440" alt="helium, drawn by sel2metal"> |

**helium** — the first unsolvable atom, to 2.7 microhartree: perimetric coordinates turn the three-body triangle into a box and cancel every Coulomb singularity, so the two-electron ground state is one smooth selection — and the same energy density at Z = 1 binds the hydrogen negative ion, which exists through correlation alone.

Check: repulsion-off yardstick lands on −Z² = −4 to 1e-6; E = −2.9037217 vs Pekeris −2.903724377, 2.7e-6 ABOVE it — the test asserts the sign, a variational bound sits above exact; ionization 24.5881 eV vs measured 24.5874 (the remainder is mass polarization + relativity + QED); E(H⁻) = −0.527644 between exact −0.527751 and the −0.5 of one bound electron with the other at infinity, affinity 0.7518 eV vs measured 0.7542; exchange symmetry emerges unimposed — and the witness refuses to certify the basis, by name, which is pinned as a check.

*argmin atom: objective -2.97387 via eigen, eigen, ||grad||_inf 3.5e-13, violation 1.1e-10  (4.44 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
E=\min_\psi\int\Big(\tfrac12\big[r_1r_2r_{12}(\Psi_1^2+\Psi_2^2+2\Psi_u^2)+r_2(r_1^2-r_2^2+r_{12}^2)\Psi_1\Psi_u+r_1(r_2^2-r_1^2+r_{12}^2)\Psi_2\Psi_u\big]+\big(r_1r_2-Z\,r_{12}(r_1+r_2)\big)\psi^2\Big)\ \ \text{st}\ \int r_1r_2r_{12}\,\psi^2=1
```

<img src="helium.png" width="760" alt="helium">

<details><summary>live-imported <code>helium/helium.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Z = 2.0
al  = 1.7
alb = 0.5
La = 16.0
Lb = 24.0

psi(v, alq) = \x y z. exp(-alq * (x + y + 2.0 * z) / 2.0) * v(x, y, z)
px(v, alq) = \x y z. '[x] psi(v, alq)(x, y, z)
py(v, alq) = \x y z. '[y] psi(v, alq)(x, y, z)
pz(v, alq) = \x y z. '[z] psi(v, alq)(x, y, z)
f1(v, alq) = \x y z. py(v, alq)(x, y, z) + pz(v, alq)(x, y, z) - px(v, alq)(x, y, z)
f2(v, alq) = \x y z. px(v, alq)(x, y, z) + pz(v, alq)(x, y, z) - py(v, alq)(x, y, z)
fu(v, alq) = \x y z. px(v, alq)(x, y, z) + py(v, alq)(x, y, z) - pz(v, alq)(x, y, z)
one(x, y, z) = 1.0 + 0.0 * x

r1c(y, z) = (y + z) / 2.0
r2c(x, z) = (x + z) / 2.0
uc(x, y)  = (x + y) / 2.0

den(v, alq, Zq, ee) = \x y z.
  0.5 * (r1c(y, z) * r2c(x, z) * uc(x, y) *
           (f1(v, alq)(x, y, z)^2 + f2(v, alq)(x, y, z)^2
            + 2.0 * fu(v, alq)(x, y, z)^2)
       + r2c(x, z) * (r1c(y, z)^2 - r2c(x, z)^2 + uc(x, y)^2)
           * f1(v, alq)(x, y, z) * fu(v, alq)(x, y, z)
       + r1c(y, z) * (r2c(x, z)^2 - r1c(y, z)^2 + uc(x, y)^2)
           * f2(v, alq)(x, y, z) * fu(v, alq)(x, y, z))
  + (ee * r1c(y, z) * r2c(x, z)
     - Zq * uc(x, y) * (r1c(y, z) + r2c(x, z))) * psi(v, alq)(x, y, z)^2
nrm(v, alq) = \x y z. r1c(y, z) * r2c(x, z) * uc(x, y) * psi(v, alq)(x, y, z)^2

atom = @[v: (R, R, R) -> R]
  int[x: 0.0..La, y: 0.0..La, z: 0.0..La] den(v, al, Z, 1.0)(x, y, z)
  st int[x: 0.0..La, y: 0.0..La, z: 0.0..La] nrm(v, al)(x, y, z) = 1
atom via lbfgs >> newton disc v: cheb(6, 6, 6) quad 20 start v: one

noee = @[w: (R, R, R) -> R]
  int[x: 0.0..La, y: 0.0..La, z: 0.0..La] den(w, al, Z, 0.0)(x, y, z)
  st int[x: 0.0..La, y: 0.0..La, z: 0.0..La] nrm(w, al)(x, y, z) = 1
noee via lbfgs >> newton disc w: cheb(6, 6, 6) quad 20 start w: one

anion = @[va: (R, R, R) -> R]
  int[x: 0.0..Lb, y: 0.0..Lb, z: 0.0..Lb] den(va, alb, 1.0, 1.0)(x, y, z)
  st int[x: 0.0..Lb, y: 0.0..Lb, z: 0.0..Lb] nrm(va, alb)(x, y, z) = 1
anion via lbfgs >> newton disc va: cheb(6, 6, 6) quad 20 start va: one

-- xaxis: r  (Bohr radii)
picture[i: 0..240] = psi(v, al)(0.0, 2.0 * ri, 0.0)^2
  where ri = 5.0 * i / 240
picture_x[i: 0..240] = 5.0 * i / 240
```

</details>
