# bell

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/bell/README.md) &middot; [`bell/bell.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/bell/bell.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/bell/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/bell/bell.png" width="440" alt="bell, drawn by sel"></a> | <img src="bell.png" width="440" alt="bell, drawn by sel2metal"> |

**bell** — the bead-loaded string: three eigenmodes by deflation, the witness objective is ½ω², and the solved spectrum is synthesised into sound (<a href="files/bell/bell.wav">bell.wav</a>).

Check: frequencies match a finite-difference Sturm–Liouville solve to 1e-4, the uniform string lands on 1:2:3 to 1e-6, the loaded one on the inharmonic 1:2.3049:3.5818, and the note's FFT peaks sit at f₀ times those ratios.

*argmin m3: objective 45.6371 via AL[newton(30)], stationary, ||grad||_inf 5.3e-15, violation 2.2e-16  (10.3 ms) · backend `cpu-accelerate-f64`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `bell` | three lowest modes of a beaded string | **19.4 ms** | 7.63 s | **392.20x** | **8.6 ms** | 4.48 s (`518.50x`) | 4.1 ms | `PASS 6.3e-10 <= 1e-03` |

```math
\min_{u_k}\ \int_0^1\tfrac12\,u_k'(x)^2\,dx\quad\text{s.t.}\quad\int_0^1\rho\,u_k^2=1,\ \ \int_0^1\rho\,u_k u_j=0\ (j<k),\qquad\rho(x)=1-\beta\cos 2\pi x,\ \ u_k(0)=u_k(1)=0
```

<img src="bell.png" width="760" alt="bell">

<details><summary>live-imported <code>bell/bell.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
bead = 0.75

rho(x) = 1.0 - bead * cos(2.0 * pi * x)
bubble(v) = \x. x * (1.0 - x) * v(x)
du(f) = \x. '[x] f(x)

seed1(x) = sqrt(2) sin(pi x) / max(x (1 - x), 1e-9)
seed2(x) = sqrt(2) sin(2 pi x) / max(x (1 - x), 1e-9)
seed3(x) = sqrt(2) sin(3 pi x) / max(x (1 - x), 1e-9)

m1 = @[v1: R -> R] int[x: 0..1] 0.5 * du(bubble(v1))(x)^2
  st int[x: 0..1] rho(x) * bubble(v1)(x)^2 = 1
m1 via newton disc v1: cheb(28) quad 40 start v1: seed1

m2 = @[v2: R -> R] int[x: 0..1] 0.5 * du(bubble(v2))(x)^2
  st int[x: 0..1] rho(x) * bubble(v2)(x)^2 = 1,
     int[x: 0..1] rho(x) * bubble(v2)(x) * bubble(v1)(x) = 0
m2 via newton disc v2: cheb(28) quad 40 start v2: seed2

m3 = @[v3: R -> R] int[x: 0..1] 0.5 * du(bubble(v3))(x)^2
  st int[x: 0..1] rho(x) * bubble(v3)(x)^2 = 1,
     int[x: 0..1] rho(x) * bubble(v3)(x) * bubble(v1)(x) = 0,
     int[x: 0..1] rho(x) * bubble(v3)(x) * bubble(v2)(x) = 0
m3 via newton disc v3: cheb(28) quad 40 start v3: seed3

-- xaxis: position along the string
picture[i: 0..240] = bubble(v1)(i / 240)
picture_x[i: 0..240] = i / 240
```

</details>
