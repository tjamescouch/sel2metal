# geodesic

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/geodesic/README.md) &middot; [`geodesic/bump.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/geodesic/bump.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/geodesic/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/geodesic/geodesic.png" width="440" alt="geodesic, drawn by sel"></a> | <img src="geodesic.png" width="440" alt="geodesic, drawn by sel2metal"> |

**geodesic** — the metric tensor is the program: a fan of 24 geodesics as one selection; swap one line and the same fan does hyperbolic geometry.

Check: scipy's geodesic-ODE solve to 3e-5, and the half-plane's exact circles.

*argmin geo: objective 7.11101 via AL[lbfgs(220)], stationary, ||grad||_inf 5.4e-09, violation 7.3e-10  (1.36 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{p}\ \sum_{k,t}v_{k,t}^{ \top}\,g(\bar p_{k,t})\,v_{k,t},\qquad v_{k,t}=p_{k,t+1}-p_{k,t},\quad g=I+\nabla h\,\nabla h^{ \top}\ \ \text{(the metric of the surface }z=h(x,y)\text{)}
```

<img src="geodesic.png" width="760" alt="geodesic">

<details><summary>live-imported <code>geodesic/bump.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
K   = 24
T   = 128
T1  = T + 1
amp = 0.55
s   = 0.45
ys[k: 0..K-1] = -1.05 + 2.1 * k / (K - 1)
Pa[k: 0..K-1, a: 0..1] = select(a < 0.5, 0 - 1.6, ys[k])
Pb[k: 0..K-1, a: 0..1] = select(a < 0.5, 1.6, ys[k])
p0[k: 0..K-1, t: 0..T, a: 0..1] = Pa[k, a] + (Pb[k, a] - Pa[k, a]) * t / T

h(x, y) = amp exp(-(x^2 + y^2) / (2 s^2))
hx = dx(h)
hy = dy(h)

geo = @[p: [K, T1, 2]] +[k] +[t] +[a] +[b] g(mid[k, t])[a, b] v[k, t, a] v[k, t, b]
  st p[k, 0, a] = Pa[k, a], p[k, T, a] = Pb[k, a]
  where mid[k, t] = (p[k, t] + p[k, t+1]) / 2
        v[k, t] = p[k, t+1] - p[k, t]
        g(u) = [[1 + hx(u[0], u[1])^2, hx(u[0], u[1]) hy(u[0], u[1])],
                [hx(u[0], u[1]) hy(u[0], u[1]), 1 + hy(u[0], u[1])^2]]
geo via lbfgs start p: p0
```

</details>
