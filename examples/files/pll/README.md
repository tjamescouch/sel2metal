# pll

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/pll/README.md) &middot; [`pll/pll.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/pll/pll.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/pll/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/pll/pll.png" width="440" alt="pll, drawn by sel"></a> | <img src="pll.png" width="440" alt="pll, drawn by sel2metal"> |

**pll** — a phase-locked loop twice over: the loop gains tuned by differentiating through the whole loop, lock-in included; then the textbook sin detector replaced by four free harmonics across 128 drifting loops, and the calculus bends them onto -p'/p, the optimal detector for the wrapped noise density -- a formula the program is never given.

Check: an independent numpy re-simulation re-measures every reported objective to 1e-9, the tuned gains fall as the noise rises, the found detector never loses to sin held out on 30 fresh batches (+1.8% at noise 0.6, +6.6% at 1.0), and it correlates with the theory curve at r > 0.98 where the data constrains it.

*argmin tune: objective 0.0478232 via lbfgs(2500), stationary, ||grad||_inf 1.5e-12  (3.04 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{c,\,q}\ \frac{1}{(T{+}1)M}\sum_{t,m}\big(1-\cos(\theta_{t,m}-\phi_{t,m})\big),\quad\phi_{t+1}=\phi_t+\omega_t+d_c(y_t-\phi_t),\ \omega_{t+1}=\omega_t+q\,d_c(y_t-\phi_t),\quad d_c(x)=\textstyle\sum_{k=1}^{4}c_k\sin kx
```

<img src="pll.png" width="760" alt="pll">

<details><summary>live-imported <code>pll/pll.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
T = 400
th[t: 0..T] = 0.8 + 0.05 * t

e(kp, ki) = err
  where ph[t: 0..T] = ph[t-1] + om[t-1] + kp * sin(th[t-1] + nz[t-1] - ph[t-1])
        om[t: 0..T] = om[t-1] + ki * sin(th[t-1] + nz[t-1] - ph[t-1])
        ph[0] = 0
        om[0] = 0
        err[t] = th[t] - ph[t]

tune = @[k: [2] >= 0] (+[t] e(k[0], k[1])[t]^2) / T
tune via lbfgs start k: k0

picture = e(k[0], k[1])
```

</details>
