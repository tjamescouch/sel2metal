# swarm

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/swarm/README.md) &middot; [`swarm/swarm.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/swarm/swarm.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/swarm/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/swarm/swarm.png" width="440" alt="swarm, drawn by sel"></a> | <img src="swarm.png" width="440" alt="swarm, drawn by sel2metal"> |

**swarm** — 24 agents crossing a ring under 15,732 pairwise separation constraints; the crossing becomes a vortex.

Check: the closest pair rides exactly on dmin, and scipy's SLSQP agrees to nine digits on a small instance.

*argmin traj: objective 0.130226 via AL[lbfgs(420)], stationary, ||grad||_inf 2.6e-08, violation 7.9e-08  (5.90 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `swarm` | 8 agents, 24 steps, collision-free (368 unknowns, ~700 constraints) | **0.21 s** | 9.97 s | **47.89x** | **0.20 s** | 1.86 s (`9.52x`) | 0.74 s | `PASS 6.6e-12 <= 5e-05` |

```math
\min_{p}\ \tfrac1N\sum_{t,i}\Big(\|p_{t+1,i}-p_{t,i}\|^2+\lambda\,\|p_{t+1,i}-2p_{t,i}+p_{t-1,i}\|^2\Big)\ \ \text{s.t.}\ \ p_0=P_0,\ p_T=P_1,\ \|p_{t,i}-p_{t,j}\|^2\ge d_{\min}^2
```

<img src="swarm.png" width="760" alt="swarm">

<details><summary>live-imported <code>swarm/swarm.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
traj = @[p: [T1, N, 2]] ((+[t] +[i] +[d] (p[t+1, i, d] - p[t, i, d])^2)
         + lam (+[t] +[i] +[d] (p[t+1, i, d] - 2 p[t, i, d] + p[t-1, i, d])^2)) / N
  st p[0, i, d] = P0[i, d],
     p[T, i, d] = P1[i, d],
     +[d] (p[t, i, d] - p[t, j, d])^2 >= dmin2[i, j]
```

</details>
