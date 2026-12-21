# zoo

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/zoo/README.md) &middot; [`zoo/policy_gradient.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/zoo/policy_gradient.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/zoo/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/zoo/zoo.png" width="440" alt="zoo, drawn by sel"></a> | <img src="zoo.png" width="440" alt="zoo, drawn by sel2metal"> |

**zoo** — nine post-training methods: eight share one reward-vs-KL frontier, reference-free SimPO sits below it.

Check: every preference loss matches an independent scipy optimisation.

*argmax oracle: objective 0.947638 via adam(lr=0.1, steps=120), converged, ||grad||_inf 1.7e-04  (1.89 s) · backend `metal-df64 (Apple M3 Ultra)`*

```math
\theta_k=\arg\max_{W}\ \mathbb E_c\,\mathrm{sur}(W,\theta_{k-1},c)-\beta\,\mathrm{KL}\big(\pi_W\,\|\,\pi_{W_0}\big),\qquad\mathrm{sur}\in\{\text{REINFORCE},\ \text{PPO-clip},\ \text{GRPO},\ \dots\}
```

<img src="zoo.png" width="760" alt="zoo">

<details><summary>live-imported <code>zoo/policy_gradient.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
pi(W, c)      = %[a] -W[c, a]
logp(W, c, a) = log pi(W, c) a

prompts = data(zoo_cs)
score(W) = E[c ~ prompts] E[a ~ pi(W, c)] zoo_r[c, a]
kl(W, c) = E[a ~ pi(W, c)] (logp(W, c, a) - logp(zoo_W0, c, a))

G   = 16
e   = 0.2
bkl = 0.03

surRF(W, Wo, c) = +[g] logp(W, c, s[g]) R[g] / G
  where s    = draw(pi(Wo, c), G)
        R[g] = zoo_r[c, s[g]]

thRF[k] = @+[W: [zoo_C, zoo_K]] E[c ~ prompts] surRF(W, thRF[k-1], c) - bkl kl(W, c)
thRF[0] = zoo_W0
thRF via adam(0.1, 4) iterations 15
curveRF[k] = score(thRF[k])

surLO(W, Wo, c) = +[g] logp(W, c, s[g]) (R[g] - (tot - R[g]) / (G - 1)) / G
  where s    = draw(pi(Wo, c), G)
        R[g] = zoo_r[c, s[g]]
        tot  = +[h] R[h]

thLO[k] = @+[W: [zoo_C, zoo_K]] E[c ~ prompts] surLO(W, thLO[k-1], c) - bkl kl(W, c)
thLO[0] = zoo_W0
thLO via adam(0.1, 4) iterations 15
curveLO[k] = score(thLO[k])

surGR(W, Wo, c) = +[g] min(rho[g] A[g], clip(rho[g], 1 - e, 1 + e) A[g]) / G
  where s      = draw(pi(Wo, c), G)
        R[g]   = zoo_r[c, s[g]]
        A[g]   = (R[g] - mean(R)) / (std(R) + 1e-6)
        rho[g] = exp(logp(W, c, s[g]) - logp(Wo, c, s[g]))

thGR[k] = @+[W: [zoo_C, zoo_K]] E[c ~ prompts] surGR(W, thGR[k-1], c) - bkl kl(W, c)
thGR[0] = zoo_W0
thGR via adam(0.1, 4) iterations 15
curveGR[k] = score(thGR[k])

surDR(W, Wo, c) = +[g] min(rho[g] A[g], clip(rho[g], 1 - e, 1 + e) A[g]) / G
  where s      = draw(pi(Wo, c), G)
        R[g]   = zoo_r[c, s[g]]
        A[g]   = R[g] - mean(R)
        rho[g] = exp(logp(W, c, s[g]) - logp(Wo, c, s[g]))

thDR[k] = @+[W: [zoo_C, zoo_K]] E[c ~ prompts] surDR(W, thDR[k-1], c) - bkl kl(W, c)
thDR[0] = zoo_W0
thDR via adam(0.1, 4) iterations 15
curveDR[k] = score(thDR[k])

oracle = @+[W: [zoo_C, zoo_K]] E[c ~ prompts] (E[a ~ pi(W, c)] zoo_r[c, a]) - bkl kl(W, c)
oracle via adam(0.1, 120)

picture[c: 0..zoo_C-1] = softmax(oracle[c])
```

</details>
