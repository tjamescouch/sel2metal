# bilevel

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/bilevel/README.md) &middot; [`bilevel/hypertune.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/bilevel/hypertune.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/bilevel/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/bilevel/bilevel.png" width="440" alt="bilevel, drawn by sel"></a> | <img src="bilevel.png" width="440" alt="bilevel, drawn by sel2metal"> |

**bilevel** — differentiating <i>through</i> a solver: the ridge penalty tuned by gradient, not a grid.

Check: closed forms throughout, and scipy's scalar search lands on the same λ.

*argmin tune: objective 149.748 via lbfgs(2500), stationary, ||grad||_inf 3.0e-13  (3.42 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{\lambda\ge 0}\ \big\|y_{\mathrm{va}}-X_{\mathrm{va}}\,w^*(\lambda)\big\|^2,\qquad w^*(\lambda)=\arg\min_{w}\ \|y_{\mathrm{tr}}-X_{\mathrm{tr}}\,w\|^2+\lambda\|w\|^2
```

<img src="bilevel.png" width="760" alt="bilevel">

<details><summary>live-imported <code>bilevel/hypertune.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
R(l) = @[w: [d]] ||ytr - Xtr w||^2 + l ||w||^2
R via newton

tune = @[l >= 0] ||yva - Xva R(l)||^2
tune via lbfgs
```

</details>
