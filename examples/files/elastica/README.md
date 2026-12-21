# elastica

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/elastica/README.md) &middot; [`elastica/elastica.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/elastica/elastica.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/elastica/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/elastica/elastica.png" width="440" alt="elastica, drawn by sel"></a> | <img src="elastica.png" width="440" alt="elastica, drawn by sel2metal"> |

**elastica** — Euler buckling as a constrained selection: above &lambda;<sub>c</sub> = &pi;&sup2; the straight rod is a constrained saddle, and a cold start walks down to the buckled branch.

Check: the exact elliptic pitchfork &radic;&lambda; = 2K(sin &theta;<sub>m</sub>/2), and the closed-form Jacobi profile to 2e-9.

*argmin elastica: objective 10.4616 via AL[newton(30)], stationary, ||grad||_inf 2.7e-15  (2.0 ms) · backend `cpu-accelerate-f64`*

```math
\min_{\theta}\ \int_0^1\Big(\tfrac12\,\theta'(s)^2 + \lambda\cos\theta(s)\Big)\,ds\qquad \text{s.t.}\ \int_0^1 \sin\theta(s)\,ds = 0
```

<img src="elastica.png" width="760" alt="elastica">

<details><summary>live-imported <code>elastica/elastica.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
lam = 10.5

elastica = @[th: R -> R]
  int[s: 0.0..1.0] (0.5 * thp(s)^2 + lam * cos(th(s)))
  st int[s: 0.0..1.0] sin(th(s)) = 0.0
  where thp(s) = '[s] th(s)

elastica via newton disc th: cheb(20) quad 48

-- xaxis: arc length s
picture[i: 0..240] = th(i / 240)
picture_x[i: 0..240] = i / 240
```

</details>
