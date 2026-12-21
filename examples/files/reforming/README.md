# reforming

[&larr; the gallery](../../README.md) &middot; [the sel example](https://github.com/tjamescouch/sel/blob/main/examples/files/reforming/README.md) &middot; [`reforming/reforming.sel`](https://github.com/tjamescouch/sel/blob/main/examples/files/reforming/reforming.sel)

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/reforming/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/reforming/reforming.png" width="440" alt="reforming, drawn by sel"></a> | <img src="reforming.png" width="440" alt="reforming, drawn by sel2metal"> |

**reforming** — chemical equilibrium without writing a reaction: methane and steam settle at the composition with the least Gibbs energy.

Check: 26 compositions match the equilibrium-constant route to 5e-5 mol, and the atoms balance to 1e-6.

*argmin eq: objective -205.979 via AL[lbfgs(2500)], stationary, ||grad||_inf 7.2e-10, violation 3.7e-11  (0.53 s) · backend `metal-df64 (Apple M3 Ultra)`*

## performance vs published `sel`

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | `ref` warm | agreement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `reforming` | steam-reforming equilibrium, 13 temperatures x 2 pressures | **80.3 ms** | 13.1 s | **162.70x** | **67.9 ms** | 11.4 s (`168.20x`) | 6.8 ms | `PASS 2.0e-09 <= 5e-05` |

```math
\min_{n\ge0}\ \sum_i n_i\Big(\frac{\mu_i(T)}{RT}+\ln\frac{P\,n_i}{\sum_j n_j}\Big)\quad\text{s.t.}\quad A\,n=b
```

<img src="reforming.png" width="760" alt="reforming">

<details><summary>live-imported <code>reforming/reforming.sel</code> (from <code>$SEL_REPO</code>)</summary>

```sel
T = 1000.0
P = 1.0

low  = [[5.14987613, -0.0136709788, 4.91800599e-05, -4.84743026e-08, 1.66693956e-11, -10246.6476, -4.64130376],
        [4.19864056, -0.0020364341, 6.52040211e-06, -5.48797062e-09, 1.77197817e-12, -30293.7267, -0.849032208],
        [3.57953347, -0.00061035368, 1.01681433e-06, 9.07005884e-10, -9.04424499e-13, -14344.086, 3.50840928],
        [2.35677352, 0.00898459677, -7.12356269e-06, 2.45919022e-09, -1.43699548e-13, -48371.9697, 9.90105222],
        [2.34433112, 0.00798052075, -1.9478151e-05, 2.01572094e-08, -7.37611761e-12, -917.935173, 0.683010238]]
high = [[0.074851495, 0.0133909467, -5.73285809e-06, 1.22292535e-09, -1.0181523e-13, -9468.34459, 18.437318],
        [3.03399249, 0.00217691804, -1.64072518e-07, -9.7041987e-11, 1.68200992e-14, -30004.2971, 4.9667701],
        [2.71518561, 0.00206252743, -9.98825771e-07, 2.30053008e-10, -2.03647716e-14, -14151.8724, 7.81868772],
        [3.85746029, 0.00441437026, -2.21481404e-06, 5.23490188e-10, -4.72084164e-14, -48759.166, 2.27163806],
        [3.3372792, -4.94024731e-05, 4.99456778e-07, -1.79566394e-10, 2.00255376e-14, -950.158922, -3.20502331]]

basis = [1 - log(T), -T / 2, -T^2 / 6, -T^3 / 12, -T^4 / 20, 1 / T, -1]
mu[i] = ((T < 1000) * low[i, k] + (T >= 1000) * high[i, k]) basis[k]

A = [[1, 0, 1, 1, 0], [4, 2, 0, 0, 2], [0, 1, 1, 2, 0]]
b = [1, 10, 3]

eq = @[n: [5]] +[i] n[i] (mu[i] + log(P n[i] / (+[j] n[j])))
  st A n = b, n >= 1e-12
eq via lbfgs start [0.5, 2.3, 0.3, 0.2, 1.5]
```

</details>
