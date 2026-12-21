# grpo

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/grpo/README.md) &middot; [`grpo/grpo.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/grpo/grpo.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/grpo/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/grpo/grpo.png" width="440" alt="grpo, drawn by sel"></a> | <img src="grpo.png" width="440" alt="grpo, drawn by sel2metal"> |

**grpo** — GRPO in 25 lines; the flat rows where the policy never finds the answer are the sparse-reward story.

Check: the surrogate's gradient matches the policy-gradient formula to 1e-12.

*argmax th: objective 0.0125372 via adam(lr=0.05, steps=4), converged, ||grad||_inf 0.0078  (1.10 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\theta_k=\arg\max_{W}\ \mathbb E_c\Big[\tfrac1G\sum_g\min\big(\rho_gA_g,\ \mathrm{clip}(\rho_g,1 \pm \epsilon)\,A_g\big)\Big]-\beta\,\mathrm{KL}\big(\pi_W\|\pi_{W_0}\big),\quad\rho_g=\tfrac{\pi_W(s_g|c)}{\pi_{\theta_{k-1}}(s_g|c)},\ A_g=\tfrac{R_g-\bar R}{\mathrm{std}(R)}
```

<img src="grpo.png" width="760" alt="grpo">

<details><summary>live-imported <code>grpo/grpo.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
pi(W, c)      = %[a] -W[c, a]
logp(W, c, a) = log pi(W, c) a

surrogate(W, Wo, c) = +[g] min(rho[g] A[g], clip(rho[g], 1 - e, 1 + e) A[g]) / G
  where s      = draw(pi(Wo, c), G)
        R[g]   = r[c, s[g]]
        A[g]   = (R[g] - mean(R)) / (std(R) + 1e-6)
        rho[g] = exp(logp(W, c, s[g]) - logp(Wo, c, s[g]))

kl(W, c)  = E[a ~ pi(W, c)] (logp(W, c, a) - logp(W0, c, a))

prompts   = data(cs)
th[k]     = @+[W: [C, K]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)
th[0]     = W0
th via adam(0.05, 4) iterations 40

score(W)  = E[c ~ prompts] E[a ~ pi(W, c)] r[c, a]
curve[k]  = score(th[k])

picture[k: 0..40] = curve[k]
```

</details>
