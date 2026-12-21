# dualcontour

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/dualcontour/README.md) &middot; [`dualcontour/dualcontour.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/dualcontour/dualcontour.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/dualcontour/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/dualcontour/dualcontour.png" width="440" alt="dualcontour, drawn by sel"></a> | <img src="dualcontour.png" width="440" alt="dualcontour, drawn by sel2metal"> |

**dualcontour** — an isosurface as one argmin: every cell's vertex is the least-squares point of its crossing-edge tangent planes (dual contouring).

Check: every vertex sits on the field's zero set, and the edge-degeneracy sliders are counted, not hidden.

*argmin surface: objective 14.0737 via lbfgs(300), converged, ||grad||_inf 2.0e-06  (1.65 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{v}\ \sum_{\text{cells}}\sum_{e\,\in\,\text{hit edges}}\big(\nabla f(p_e)\cdot(v_c - p_e)\big)^2 + 10^{-3}\lVert v\rVert^2
```

<img src="dualcontour.png" width="760" alt="dualcontour">

<details><summary>live-imported <code>dualcontour/dualcontour.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
f(x, y, z) = max(max(max(abs(x), abs(y)), abs(z)) - 0.8, 0.95 - sqrt(x^2 + y^2 + z^2 + 1e-12))
n = 22
L = 1.13
ax[i: 0..n] = L * (2 * i / n - 1)
F[i: 0..n, j: 0..n, k: 0..n] = f(ax[i], ax[j], ax[k])
h = 2 * L / n
lo[i: 0..n-1] = L * (2 * i / n - 1)
fx(x, y, z) = '[x] f(x, y, z)
fy(x, y, z) = '[y] f(x, y, z)
fz(x, y, z) = '[z] f(x, y, z)
g(p) = [fx(p[0], p[1], p[2]), fy(p[0], p[1], p[2]), fz(p[0], p[1], p[2])]
S = [[0,0,0],[0,1,0],[0,0,1],[0,1,1],[0,0,0],[1,0,0],[0,0,1],[1,0,1],[0,0,0],[1,0,0],[0,1,0],[1,1,0]]
E3 = [[1,0,0],[1,0,0],[1,0,0],[1,0,0],[0,1,0],[0,1,0],[0,1,0],[0,1,0],[0,0,1],[0,0,1],[0,0,1],[0,0,1]]
a[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = F[i + S[e,0], j + S[e,1], k + S[e,2]]
b[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = F[i + S[e,0] + E3[e,0], j + S[e,1] + E3[e,1], k + S[e,2] + E3[e,2]]
hit = (a * b < 0) * 1.0
t = hit * a / select(hit > 0, a - b, 1)
P[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11, d: 0..2] = S[e,d] + t[i,j,k,e] * E3[e,d] - 0.5
W[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = g([lo[i] + h * (P[i,j,k,e,0] + 0.5), lo[j] + h * (P[i,j,k,e,1] + 0.5), lo[k] + h * (P[i,j,k,e,2] + 0.5)])
q[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = +[d: 0..2] W[i,j,k,e,d] * P[i,j,k,e,d]
surface = @[v: [n, n, n, 3]] sum(hit * (r - q)^2) + 0.001 * sum(v^2)
  where r[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = +[d: 0..2] W[i,j,k,e,d] * v[i,j,k,d]
surface via lbfgs(300)

picture[j: 0..n-1, i: 0..n-1] = max[k: 0..n-1] (select(sum(hit[i, j, k]) > 0, lo[k] + h * (v[i, j, k, 2] + 0.5), -L))
```

</details>
