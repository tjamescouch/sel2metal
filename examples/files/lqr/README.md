# lqr

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/lqr/README.md) &middot; [`lqr/lqr.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/lqr/lqr.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/lqr/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/lqr/lqr.png" width="440" alt="lqr, drawn by sel"></a> | <img src="lqr.png" width="440" alt="lqr, drawn by sel2metal"> |

**lqr** — finite-horizon optimal control as one argmin: a double integrator driven to the origin, the trajectory defined by the recurrence so every candidate control sequence is dynamically feasible (single shooting), against the backward Riccati recursion run independently.

Check: controls, trajectory and objective match dynamic programming to 8.7e-14 / 1.1e-14 / 2.8e-14; the strictly convex quadratic solves in newton's first step, Hessian certified positive definite.

*argmin lqr: objective 69.2179 via newton(30), stationary, ||grad||_inf 9.8e-13  (1.06 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `lqr` | 40-step linear-quadratic regulator, 2 states | **22.6 ms** | 1.65 s | **72.97x** | **10.2 ms** | 0.40 s (`39.78x`) | 0.41 ms | `PASS 1.3e-15 <= 1e-09` |

```math
\min_{u}\ \sum_{t=0}^{H-1}\big(x_{t+1}^{ \top}Q\,x_{t+1}+u_t^{ \top}R\,u_t\big)+x_H^{ \top}Q_f\,x_H\quad\text{s.t.}\quad x_{t+1}=A\,x_t+B\,u_t,\ x_0\ \text{given}
```

<img src="lqr.png" width="760" alt="lqr">

<details><summary>live-imported <code>lqr/lqr.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
H  = 40
A  = [[1, 0.1], [0, 1]]
B  = [[0.005], [0.1]]
Q  = [[10, 0], [0, 1]]
R  = [[0.5]]
Qf = [[50, 0], [0, 10]]
x0 = [1.0, 0.0]

lqr = @[u: [H, 1]]
  (+[t] (x[t+1] . (Q x[t+1]) + u[t] . (R u[t]))) + x[H] . (Qf x[H])
  where x[t: 0..H] = A x[t-1] + B u[t-1], x[0] = x0

lqr via newton

picture[t: 0..H] = A picture[t-1] + B u[t-1]
picture[0] = x0
```

</details>
