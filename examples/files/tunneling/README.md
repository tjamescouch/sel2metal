# tunneling

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/tunneling/README.md) &middot; [`tunneling/tunneling.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/tunneling/tunneling.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/tunneling/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/tunneling/tunneling.png" width="440" alt="tunneling, drawn by sel"></a> | <img src="tunneling.png" width="440" alt="tunneling, drawn by sel2metal"> |

**tunneling** — a 2×10⁻¹⁷ tunnelling splitting read off float64 witnesses: Herring's boundary-flux formula as one sel expression over the solved pair.

Check: matches a 40-digit mpmath diagonalisation to 1 part in 10⁶ at every one of 16 separations (worst 1.0×10⁻⁷) while energy subtraction fails six orders earlier; parity purity, the eigen cross-route and the under-resolved-quadrature refusal are all asserted.

*argmin w1: objective 0.948253 via AL[newton(30)], stationary, ||grad||_inf 3.6e-15, violation 1.1e-16  (96.2 ms) · backend `cpu-accelerate-f64`*

```math
\Delta E \;=\; \frac{v_0(0)\,v_1'(0)}{2\int_0^{6} v_0\,v_1\,dx}\;\approx\;E_1-E_0,\qquad V(x)=\tfrac18\,(x^2-a^2)^2
```

<img src="tunneling.png" width="760" alt="tunneling">

<details><summary>live-imported <code>tunneling/tunneling.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
a = 2.0
Vw(x) = (x^2 - a^2)^2 / 8
dpsi(u) = \x. '[x] u(x)

gs(x)  = exp(-a x^2 / 2)
sw0(x) = gs(x - a) + gs(x + a)
sw1(x) = gs(x - a) - gs(x + a)

w0 = @[v0: R -> R]
  int[x: -6..6] (0.5 dpsi(v0)(x)^2 + Vw(x) v0(x)^2)
  st int[x: -6..6] v0(x)^2 = 1
w0 via newton disc v0: cheb(96) quad 128 start v0: sw0

w1 = @[v1: R -> R]
  int[x: -6..6] (0.5 dpsi(v1)(x)^2 + Vw(x) v1(x)^2)
  st int[x: -6..6] v1(x)^2 = 1,
     int[x: -6..6] v1(x) v0(x) = 0
w1 via newton disc v1: cheb(96) quad 128 start v1: sw1

split = v0(0.0) * dpsi(v1)(0.0) / (2 * int[x: 0.0..6.0] v0(x) v1(x))

parity0 = int[x: -6..6] v0(x) v0(0 - x)
parity1 = int[x: -6..6] v1(x) v1(0 - x)
```

</details>
