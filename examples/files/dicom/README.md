# dicom

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/dicom/README.md) &middot; [`ct/ct.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/ct/ct.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/dicom/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/dicom/dicom.png" width="440" alt="dicom, drawn by sel"></a> | <img src="dicom.png" width="440" alt="dicom, drawn by sel2metal"> |

**dicom** — the ct program, byte for byte, on a real DICOM slice, virtually re-scanned with Poisson noise (research demo, not clinical).

Check: FBP and ridge match the references to 1e-10, TV matches scipy and reads 36 HU against FBP's 61.

*argmin tvct: objective 0.17066 via lbfgs(55), converged, ||grad||_inf 4.8e-05  (1.11 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\min_{x}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\tfrac{\lambda_2}{2}\|x\|^2\qquad\min_{x\ge 0}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\lambda_{\mathrm{TV}}\mathrm{TV}_\epsilon(x),\qquad p=-\log(I/I_0),\ \ w=I/I_0
```

<img src="dicom.png" width="760" alt="dicom">

<details><summary>live-imported <code>ct/ct.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
p       = -log(I / I0)

A[v, t, i, j] = max(0, 1 - abs(c[j] cos(th[v]) + c[i] sin(th[v]) - s[t]))
proj(x)[v, t] = A[v, t, i, j] x[i, j]
back(q)[i, j] = (pi / V) A[v, t, i, j] q[v, t]

H[t, r] = h(abs(s[t] - s[r]))
h(n)    = (n = 0) * 0.25 - (sin(pi n / 2) / (pi max(n, 1)))^2
blur    = back(p)
fbp     = back(p H)

fid(x)  = 0.5 sum(I / I0 * (proj(x) - p)^2)
tv(x)   = +[i: 0..m-2, j: 0..m-2]
          sqrt((x[i+1, j] - x[i, j])^2 + (x[i, j+1] - x[i, j])^2 + eps)

ridge   = @[x: [m, m]]      fid(x) + 0.5 l2 sum(x^2)
tvct    = @[x: [m, m] >= 0] fid(x) + ltv tv(x)

ridge via newton
tvct  via lbfgs
```

</details>
