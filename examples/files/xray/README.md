# xray

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/xray/README.md) &middot; [`xray/xray.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/xray/xray.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/xray/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/xray/xray.png" width="440" alt="xray, drawn by sel"></a> | <img src="xray.png" width="440" alt="xray, drawn by sel2metal"> |

**xray** — X-ray spectrometry by attenuation: recover a 120 kVp tube spectrum from 23 transmission readings (NIST attenuation tables), and check what the data does <i>not</i> determine.

Check: at two smoothing weights the fits both sit inside the 0.3% noise and both recover HVL₁/HVL₂ and mean energy to 0.5%/1%/0.5% — while the recovered K-line share swings 0.26 → 0.08 (truth 0.10): beam quality is identifiable, the lines are not, and the spread is pinned in the test.

*argmin fit: objective 0.370518 via AL[lbfgs(2500) >> lbfgs(2500) >> newton(30) >> newton(30)], stationary, ||grad||_inf 7.1e-13  (0.25 s) · backend `cpu-accelerate-f64`*

```math
\min_{p,\,b}\ \frac{1}{M}\Big[\sum_m\frac{\big(\hat T_m(S)-T_m\big)^2}{\sigma^2}+\lambda\,\|D_2\,p\|^2\Big]\quad\text{s.t.}\quad\textstyle\sum_k E_k S_k=C,\qquad S_k=\mathrm{kram}_k\,p_k^2+b^2\,\mathrm{lines}_k
```

<img src="xray.png" width="760" alt="xray">

<details><summary>live-imported <code>xray/xray.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
Ev : [K]
kram : [K]
lines : [K]
KA : [MA, K]
KC : [MC, K]
mA : [MA]
mC : [MC]
sg : R
lam : R

eq(a, c) = 1.0 * (abs(a - c) < 0.5)
D2[i: 0..K-3, j: 0..K-1] = eq(j, i) - 2.0 * eq(j, i + 1) + eq(j, i + 2)

fit = @[p: [K], b: R]
  ((sum(((pa / pa[0] - mA) / mA)^2) + sum(((pc / pc[0] - mC) / mC)^2)) / sg^2
    + lam * sum((D2 p)^2)) / 23.0
  st +[k] Ev[k] * sp[k] / 2000.0 = 1.0
  where sp = kram * p^2 + b^2 * lines,
        pa = KA sp,
        pc = KC sp

p0[k: 0..K-1] = 1.0
fit via lbfgs >> lbfgs >> newton >> newton start p: p0, b: 0.1

-- xaxis: E  (keV)
picture[k: 0..K-1] = kram[k] * p[k]^2 + b^2 * lines[k]
picture_x[k: 0..K-1] = Ev[k]
```

</details>
