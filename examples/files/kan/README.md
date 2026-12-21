# kan

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/kan/README.md) &middot; [`kan/kan.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/kan/kan.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/kan/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/kan/kan.png" width="440" alt="kan, drawn by sel"></a> | <img src="kan.png" width="440" alt="kan, drawn by sel2metal"> |

**kan** — a 27-parameter Kolmogorov–Arnold network recovers every part of exp(sin(pi x) + y²) as a readable curve.

Check: a sel-free forward pass generalises to 2e-6, and each learned edge matches its formula part with R² > 0.99.

*argmin kan: objective 1.15969e-05 via lbfgs(700), converged, ||grad||_inf 2.8e-05  (0.66 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{A,B}\ \frac{1}{600}\sum_r\big(\mathrm{net}(A,B,X_r) - y_r\big)^2 + 10^{-9}\big(\lVert A\rVert^2+\lVert B\rVert^2\big),\qquad \mathrm{net} = \ell_B\circ\ell_A,\ \ \ell_C(x)_o = \textstyle\sum_{i,m} C_{oim}\,T_m(\tanh x_i)
```

<img src="kan.png" width="760" alt="kan">

<details><summary>live-imported <code>kan/kan.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
cheb(m, s) = cos(m * acos1(s))
acos1(s) = atan2(sqrt(max(1 - s^2, 1e-12)), s)
layer(C, x)[b, o] = C[o, i, m] * T[b, i, m]
  where T[b: 0..len(x)-1, i: 0..len(C[0])-1, m: 0..len(C[0,0])-1] = cheb(m, tanh(x[b, i]))

K = 9
X[r: 0..599, i: 0..1] = 2 * frac(sin(12.9898 * r + 78.233 * i + 1) * 43758.5453) - 1
frac(s) = s - floor(s)
y[r: 0..599] = exp(sin(pi * X[r, 0]) + X[r, 1]^2)
net(A, B, x) = layer(B, layer(A, x))[:, 0]
A0[o: 0..0, i: 0..1, m: 0..K-1] = 0.3 * cos(2 * m + 3 * i + 1) / (1 + m)
B0[o: 0..0, i: 0..0, m: 0..K-1] = 0.3 * cos(3 * m + 1) / (1 + m)
kan = @[A: [1, 2, K], B: [1, 1, K]] mean((net(A, B, X) - y)^2) + 1e-9 * (sum(A^2) + sum(B^2))
kan via lbfgs(8000) start A: A0, B: B0

-- xaxis: x
picture[i: 0..240] = +[m: 0..K-1] A[0, 0, m] cheb(m, tanh(i / 120 - 1))
picture_x[i: 0..240] = i / 120 - 1
```

</details>
