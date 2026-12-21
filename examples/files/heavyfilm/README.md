# heavyfilm

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/heavyfilm/README.md) &middot; [`heavyfilm/heavyfilm.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/heavyfilm/heavyfilm.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/heavyfilm/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/heavyfilm/heavyfilm.png" width="440" alt="heavyfilm, drawn by sel"></a> | <img src="heavyfilm.png" width="440" alt="heavyfilm, drawn by sel2metal"> |

**heavyfilm** — a soap film under gravity, loaded until no film can hang; SEL certifies k = 1.99 and refuses 2.00.

Check: a closed-form catenary to 1e-10, and an independent triangulated film whose limit is 1.992.

*argmin film: objective 0.922297 via newton(30), stationary, ||grad||_inf 2.8e-16  (1.01 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{v}\ \int_0^1\int_0^1 (1 + k\,u)\,\sqrt{1 + u_x^2 + u_y^2}\;dx\,dy,\qquad u = x(1-x)\,y(1-y)\,v(x,y)
```

<img src="heavyfilm.png" width="760" alt="heavyfilm">

<details><summary>live-imported <code>heavyfilm/heavyfilm.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
k = 1.5
g(x, y) = 0

film = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] (1 + k u(x, y)) sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
film via newton disc v: cheb(12, 12)
```

</details>
