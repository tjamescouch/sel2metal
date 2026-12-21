# orbitals

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/orbitals/README.md) &middot; [`orbitals/orbitals.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/orbitals/orbitals.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/orbitals/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/orbitals/orbitals.png" width="440" alt="orbitals, drawn by sel"></a> | <img src="orbitals.png" width="440" alt="orbitals, drawn by sel2metal"> |

**orbitals** — the s, p and d shells of an artificial atom, each a selection over a function of three variables.

Check: the energies match the closed forms to 5e-5; the clouds are draws from each solved orbital's own |ψ|².

*argmin d3: objective 3.80053 via eigen, eigen, ||grad||_inf 4.3e-13, violation 8.8e-16  (4.43 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{u}\ \int_{[-4,4]^3}\Big(\tfrac12|\nabla u|^2+\tfrac12 r^2u^2\Big)\quad\text{s.t.}\quad\int u^2=1\ \ \big(\text{and }\textstyle\int u\,u_j=0\text{ against the states below}\big)
```

<img src="orbitals.png" width="760" alt="orbitals">

<details><summary>live-imported <code>orbitals/orbitals.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
V(x, y, z) = 0.5 (x^2 + y^2 + z^2)

s1 = @[us: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] us(x, y, z))^2 + ('[y] us(x, y, z))^2 + ('[z] us(x, y, z))^2)
     + V(x, y, z) us(x, y, z)^2)
  st int[x: -4..4, y: -4..4, z: -4..4] us(x, y, z)^2 = 1
s1 via eigen disc us: cheb(16, 16, 16) quad 20

p2 = @[up: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] up(x, y, z))^2 + ('[y] up(x, y, z))^2 + ('[z] up(x, y, z))^2)
     + V(x, y, z) up(x, y, z)^2)
  st int[x: -4..4, y: -4..4, z: -4..4] up(x, y, z)^2 = 1,
     int[x: -4..4, y: -4..4, z: -4..4] up(x, y, z) us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] up(x, y, z) x us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] up(x, y, z) y us(x, y, z) = 0
p2 via eigen disc up: cheb(16, 16, 16) quad 20

d3 = @[ud: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] ud(x, y, z))^2 + ('[y] ud(x, y, z))^2 + ('[z] ud(x, y, z))^2)
     + V(x, y, z) ud(x, y, z)^2)
  st int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z)^2 = 1,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) x us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) y us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) up(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) x^2 us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) y^2 us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) z up(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) x up(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) y up(x, y, z) = 0
d3 via eigen disc ud: cheb(16, 16, 16) quad 20
```

</details>
