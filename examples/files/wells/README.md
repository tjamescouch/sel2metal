# wells

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/wells/README.md) &middot; [`wells/wells.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/wells/wells.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/wells/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/wells/wells.png" width="440" alt="wells, drawn by sel"></a> | <img src="wells.png" width="440" alt="wells, drawn by sel2metal"> |

**wells** — twelve starts, twelve certified answers, three valleys: what a certificate does and does not say.

Check: a 601 by 601 grid search polished by scipy finds the same three minima.

*argmin well: objective -2.06734 via lbfgs(2500) >> newton(30), stationary, ||grad||_inf 5.1e-14  (1.36 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{x,y}\ V(x,y)
```

<img src="wells.png" width="760" alt="wells">

<details><summary>live-imported <code>wells/wells.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
V(x, y) = 0.08 * (x^2 + y^2)
        + 0.45 * sin(2.1 * x) * cos(2.1 * y)
        - 1.6 * exp(-((x - 1.2)^2 + (y - 0.9)^2))
        - 1.4 * exp(-((x + 1.3)^2 + (y - 1.0)^2))
        - 1.3 * exp(-((x - 0.2)^2 + (y + 1.4)^2))
        + 0.55 * cos(1.7 * sqrt(x^2 + y^2 + 0.2))

well = @[x: R, y: R] V(x, y)
well via lbfgs >> newton start x: 1.0, y: 0.8

picture[j: 0..120, i: 0..120] = V(i / 20 - 3, j / 20 - 3)
```

</details>
