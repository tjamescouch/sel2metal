# schwarz

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/schwarz/README.md) &middot; [`schwarz/schwarz.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/schwarz/schwarz.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/schwarz/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/schwarz/schwarz.png" width="440" alt="schwarz, drawn by sel"></a> | <img src="schwarz.png" width="440" alt="schwarz, drawn by sel2metal"> |

**schwarz** — differentiable marching tetrahedra, no lookup table: minimise the area of the extracted surface and triply periodic minimal surfaces come out; two starts find Schwarz P and Neovius.

Check: an explicit welded triangulation agrees on the area, P lands on the published 2.345103, and the Euler characteristics give the published genera 3 and 9.

*argmin schwarz: objective 3.5216 via lbfgs(200), stationary, ||grad||_inf 9.5e-13  (0.77 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{a\in\mathbb{R}^5}\ \mathrm{area}\{\,F_P(a) = 0\,\}\qquad\text{(marching-tetrahedra area of the level set)}
```

<img src="schwarz.png" width="760" alt="schwarz">

<details><summary>live-imported <code>schwarz/schwarz.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
n  = 32
a0 = [0.5, -0.3, 0.2, 0.1, -0.1]

x[i: 0..n-1] = 2 * pi * (i + 0.37) / n
at(F, a, b, c)[i: 0..n-1, j: 0..n-1, k: 0..n-1] = F[mod(i + a, n), mod(j + b, n), mod(k + c, n)]

cut(p, q, r, s) = 3 * select(p * s >= 0, 0, mid)
  where d(a, b) = select(b > a, b - a, 1)
        mid = select(q > 0, p^2 / (d(p, q) * d(p, r) * d(p, s)),
              select(r < 0, s^2 / (d(p, s) * d(q, s) * d(r, s)),
              (-p * r / (d(p, r) * d(q, r)) - s * q / (d(q, s) * d(q, r))) / d(p, s)))

tets(a, b, c, e) = sum(cut(lo1, m1, m2, hi1) * sqrt((b - a)^2 + (c - b)^2 + (e - c)^2))
  where l1 = min(a, b), h1 = max(a, b), l2 = min(c, e), h2 = max(c, e)
        lo1 = min(l1, l2), hi1 = max(h1, h2)
        s1 = max(l1, l2), s2 = min(h1, h2)
        m1 = min(s1, s2), m2 = max(s1, s2)

area(F) = (tets(F, X, XY, Z3) + tets(F, X, XZ, Z3) + tets(F, Y, XY, Z3)
         + tets(F, Y, YZ, Z3) + tets(F, Z, XZ, Z3) + tets(F, Z, YZ, Z3)) / (6 * n^2)
  where X = at(F, 1, 0, 0), Y = at(F, 0, 1, 0), Z = at(F, 0, 0, 1)
        XY = at(F, 1, 1, 0), XZ = at(F, 1, 0, 1), YZ = at(F, 0, 1, 1), Z3 = at(F, 1, 1, 1)

c(m, t) = cos(m * t)
sym(h, k, l)[i: 0..n-1, j: 0..n-1, q: 0..n-1] = (c(h,x[i]) c(k,x[j]) c(l,x[q]) + c(k,x[i]) c(l,x[j]) c(h,x[q]) + c(l,x[i]) c(h,x[j]) c(k,x[q])
   + c(h,x[i]) c(l,x[j]) c(k,x[q]) + c(k,x[i]) c(h,x[j]) c(l,x[q]) + c(l,x[i]) c(k,x[j]) c(h,x[q])) / 2
FP(a) = sym(1,0,0) + a[0] * sym(1,1,1) + a[1] * sym(2,1,0) + a[2] * sym(3,0,0) + a[3] * sym(2,2,1) + a[4] * sym(3,1,1)
schwarz = @[a: [5]] area(FP(a))
schwarz via lbfgs(200) start a: a0

picture[i: 0..n-1, j: 0..n-1] = FP(a)[i, j, 0]
```

</details>
