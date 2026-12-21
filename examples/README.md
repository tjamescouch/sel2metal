# sel's examples, compiled in sel2metal

sel's [example gallery](https://github.com/tjamescouch/sel/blob/main/examples/README.md), imported **live and read-only** from `$SEL_REPO` and compiled in `sel2metal` with **zero Python, zero JAX, zero XLA, and zero external graph runtimes**: each `.sel` program is lowered to Ranked Tensor SSA, differentiated analytically (`build_vjp` / `build_jvp` + `ScanBwd`), solved on Apple Silicon (`metal-df64` / `metal-f32` / `Accelerate`), and drawn natively via `CoreGraphics` + `CoreText`. Next to each figure is the reference figure from `sel`. The six sections and order mirror `sel`'s own examples page.

* **Zero stale `.sel` copies**: `examples/` tracks only `sel2metal`'s 5 standalone smoke tests (`attn.sel`, `kmeans.sel`, `mlp_xor.sel`, `ols.sel`, `recurrence.sel`). All 70 gallery programs are read directly from `$SEL_REPO` at run time (`make bench && make gallery`).
* **Active gallery backend**: `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` (`140.4 s` total solve + render across 70 figures)

## Performance comparison vs published `sel`

All **29** cases from [`sel`'s benchmark suite](https://github.com/tjamescouch/sel/blob/main/examples/files/benchmark/README.md), compared against `sel`'s published Apple M3 Ultra timings (`$SEL_REPO/examples/files/benchmark/results.json`) without running the reference `sel` runtime. Cold runs spawn a fresh child process (`posix_spawn`); warm runs take the best of 3 in-process solves. Full details live in [`files/benchmark/README.md`](files/benchmark/README.md).

| slice | cases | `sel2metal` backend | cold speedup vs `sel` | warm speedup vs `sel` | numerical agreement |
|---|---:|---|---:|---:|---:|
| **like-for-like (`fair`)** | 16 | `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` | **20.64x** | **16.13x** | 16 / 16 |
| **different-method (`caveat`)** | 13 | `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` | **36.46x** | **38.72x** | 13 / 13 |
| **all 29 benchmark cases (geomean)** | 29 | `metal-df64 (Apple M3 Ultra) + cpu-accelerate-f64` | **26.63x** | **23.89x** | **28 / 29** |

<details open><summary><b>All 29 benchmark cases (`sel2metal` vs published `sel` on Apple M3 Ultra)</b></summary>

| case | problem | `sel2metal` cold | `sel` cold | cold speedup | `sel2metal` warm | `sel` warm | warm speedup | `ref` warm | check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`ring`](#ring) | 16 energy levels of a tight-binding ring (16x16 eigenproblem) | **19.2 ms** | 1.95 s | **101.81x** | **0.62 ms** | 38.8 ms | **63.05x** | 0.06 ms | `PASS 2.2e-15 <= 1e-12` |
| [`lqr`](#lqr) | 40-step linear-quadratic regulator, 2 states | **34.9 ms** | 1.65 s | **47.16x** | **9.5 ms** | 0.40 s | **42.65x** | 0.41 ms | `PASS 1.3e-15 <= 1e-09` |
| [`chirp`](#chirp) | nonlinear least squares, 160 samples, 8 parameters | **19.6 ms** | 1.43 s | **72.91x** | **1.9 ms** | 0.49 s | **253.30x** | 2.2 ms | `PASS 5.7e-12 <= 1e-06` |
| [`arbitrage`](#arbitrage) | currency arbitrage LP, 4 currencies (16 unknowns) | **19.0 ms** | 2.72 s | **143.00x** | **1.1 ms** | 0.30 s | **256.90x** | 0.62 ms | `PASS 2.0e-13 <= 2e-07` |
| [`blowup`](#blowup) | second mode of a nonlinear eigenvalue BVP (Bratu-type) | **36.1 ms** | 5.65 s | **156.60x** | **14.6 ms** | 3.50 s | **238.80x** | 24.8 ms | `PASS 0.0e+00 <= 1e-08` |
| [`frontier`](#frontier) | long-only mean-variance frontier, 8 assets, 12 target returns | **37.3 ms** | 4.43 s | **118.70x** | **18.2 ms** | 2.06 s | **113.60x** | 24.6 ms | `PASS 8.2e-09 <= 1e-04` |
| [`reforming`](#reforming) | steam-reforming equilibrium, 13 temperatures x 2 pressures | **84.7 ms** | 13.1 s | **154.30x** | **64.8 ms** | 11.4 s | **176.20x** | 6.8 ms | `PASS 2.0e-09 <= 5e-05` |
| [`skyrmion`](#solitons) | energy of the hedgehog Skyrmion (radial profile BVP) | **0.22 s** | 4.61 s | **21.01x** | **0.20 s** | 2.80 s | **13.96x** | 12.7 ms | `PASS 1.2e-14 <= 1e-05` |
| [`swarm`](#swarm) | 8 agents, 24 steps, collision-free (368 unknowns, ~700 constraints) | **0.20 s** | 9.97 s | **49.59x** | **0.18 s** | 1.86 s | **10.54x** | 0.74 s | `PASS 6.6e-12 <= 5e-05` |
| [`transport`](#transport) | entropic optimal transport, 2200 x 1800 points | **2.31 s** | 2.82 s | **1.22x** | **1.93 s** | 0.99 s | **0.51x** | 34.8 s | `PASS 4.3e-10 <= 1e-05` |
| [`turing`](#turing) | Gray-Scott reaction-diffusion, 128x128, 400 explicit steps | **0.35 s** | 2.54 s | **7.17x** | **0.32 s** | 1.53 s | **4.72x** | 52.7 ms | `PASS 2.4e-15 <= 1e-11` |
| [`video`](#video) | Horn-Schunck optical flow, one frame pair (73,728 unknowns) | **28.5 s** | 3.83 s | **0.13x** | **28.3 s** | 2.96 s | **0.10x** | 0.22 s | `PASS 1.1e-04 <= 2e-03` |
| [`denoise`](#denoise) | total-variation denoising, 48x48 image | **0.25 s** | 1.92 s | **7.71x** | **0.22 s** | 0.18 s | **0.81x** | 15.8 ms | `PASS 6.6e-08 <= 5e-03` |
| [`ct`](#ct) | CT reconstruction, 48x48: ridge then total variation | **0.60 s** | 5.74 s | **9.65x** | **0.49 s** | 4.13 s | **8.47x** | 0.63 s | `PASS 8.0e-15 <= 2e-03` |
| [`paths-lp`](#paths) | shortest-path field on a 32x32 grid, as a linear program | **3.43 s** | 5.69 s | **1.66x** | **3.39 s** | 4.62 s | **1.36x** | 21.8 ms | `PASS 2.1e-07 <= 2e-03` |
| [`momentum`](#optimizers) | 500 steps of heavy-ball momentum on the Rosenbrock function | **19.5 ms** | 0.97 s | **49.81x** | **1.1 ms** | 80.2 ms | **72.01x** | 0.90 ms | `PASS 2.7e-15 <= 1e-12` |
| [`bell`](#bell) \* | three lowest modes of a beaded string | **26.5 ms** | 7.63 s | **287.40x** | **8.5 ms** | 4.48 s | **525.80x** | 4.1 ms | `PASS 6.3e-10 <= 1e-03` |
| [`overdrive`](#overdrive) \* | periodic steady state of a clipping op-amp circuit | **0.50 s** | 10.0 s | **20.20x** | **0.48 s** | 7.93 s | **16.65x** | 68.1 ms | `PASS 1.6e-15 <= 2e-03` |
| [`schmitt`](#schmitt) \* | switching waveform of a comparator and a Schmitt trigger | **3.80 s** | 11.3 s | **2.97x** | **0.63 s** | 9.72 s | **15.40x** | 79.3 ms | `PASS 4.7e-13 <= 5e-02` |
| [`soapfilm`](#soapfilm) \* | minimal surface over a square, 48x48 | **0.16 s** | 4.36 s | **26.98x** | **0.14 s** | 1.29 s | **9.34x** | 44.1 ms | `PASS 7.1e-15 <= 2e-03` |
| [`paths-bellman`](#paths) \* | the same field by value iteration, 96 sweeps | **19.2 ms** | 1.06 s | **55.24x** | **1.3 ms** | 51.9 ms | **40.24x** | 1.3 ms | `PASS 0.0e+00 <= 1e-09` |
| [`rectifier`](#circuit) \* | half-wave rectifier transient, 801 time points | **0.14 s** | 3.35 s | **23.36x** | **0.12 s** | 1.71 s | **14.50x** | 0.17 s | `PASS 7.7e-14 <= 5e-03` |
| [`fano`](#tline) \* | broadband matching network: minimax gain over a band | **33.0 ms** | 1.38 s | **41.72x** | **5.6 ms** | 0.28 s | **50.33x** | 0.89 s | `PASS 1.5e-09 <= 2e-04` |
| [`aufbau`](#aufbau) \* | screened-atom 2p and 3p energies (radial eigenproblem) | **39.6 ms** | 6.90 s | **174.10x** | **20.3 ms** | 2.99 s | **147.00x** | 28.0 ms | `PASS 8.6e-13 <= 2e-04` |
| [`maxwell`](#maxwell) \* | a dipole's field in 2+1-D spacetime, until half a light-crossing | **4.92 s** | 77.1 s | **15.65x** | **2.90 s** | 73.7 s | **25.37x** | 70.3 ms | `PASS 2.3e-02 <= 3e-02` |
| [`tsp`](#tsp) \* | travelling salesman, 40 cities: tour length | **0.44 s** | 9.98 s | **22.59x** | **0.42 s** | 8.79 s | **20.87x** | 0.26 s | `DIFF 1.6e-01 <= 2e-02` |
| [`pendulum`](#pendulum) \* | a damped pendulum's swing from 2.4 rad over 20 s | **38.1 ms** | 6.16 s | **162.00x** | **19.3 ms** | 3.83 s | **198.80x** | 7.5 ms | `PASS 2.2e-15 <= 1e-03` |
| [`double-well`](#schrodinger) \* | the two lowest levels of a quantum double well | **31.6 ms** | 5.95 s | **188.40x** | **12.4 ms** | 3.07 s | **247.70x** | 2.9 ms | `PASS 9.6e-13 <= 1e-04` |
| [`trefoil`](#trefoil) \* | electrostatic energy of a charged trefoil knot in a box | **2.57 s** | 11.0 s | **4.28x** | **1.62 s** | 5.03 s | **3.10x** | 0.12 s | `PASS 1.1e-08 <= 2e-02` |

\* *different method or discretization between `sel` and its domain reference; `sel2metal` solves the identical `.sel` program as `sel`.*

</details>

## At a glance

Seventy programs in alphabetical order. Click any tile to jump to its side-by-side `sel` vs `sel2metal` comparison below, or open `files/<name>/README.md`.

<table>
<tr>
<td align="center" width="140"><a href="#allencahn"><img src="files/allencahn/allencahn.png" width="130"><br><sub><b>allencahn</b></sub></a></td>
<td align="center" width="140"><a href="#arbitrage"><img src="files/arbitrage/arbitrage.png" width="130"><br><sub><b>arbitrage</b></sub></a></td>
<td align="center" width="140"><a href="#aufbau"><img src="files/aufbau/aufbau.png" width="130"><br><sub><b>aufbau</b></sub></a></td>
<td align="center" width="140"><a href="#bec"><img src="files/bec/bec.png" width="130"><br><sub><b>bec</b></sub></a></td>
<td align="center" width="140"><a href="#bell"><img src="files/bell/bell.png" width="130"><br><sub><b>bell</b></sub></a></td>
<td align="center" width="140"><a href="#bilevel"><img src="files/bilevel/bilevel.png" width="130"><br><sub><b>bilevel</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#blowup"><img src="files/blowup/blowup.png" width="130"><br><sub><b>blowup</b></sub></a></td>
<td align="center" width="140"><a href="#catenoid"><img src="files/catenoid/catenoid.png" width="130"><br><sub><b>catenoid</b></sub></a></td>
<td align="center" width="140"><a href="#chirp"><img src="files/chirp/chirp.png" width="130"><br><sub><b>chirp</b></sub></a></td>
<td align="center" width="140"><a href="#choreo"><img src="files/choreo/choreo.png" width="130"><br><sub><b>choreo</b></sub></a></td>
<td align="center" width="140"><a href="#circuit"><img src="files/circuit/circuit.png" width="130"><br><sub><b>circuit</b></sub></a></td>
<td align="center" width="140"><a href="#codec"><img src="files/codec/codec.png" width="130"><br><sub><b>codec</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#color"><img src="files/color/color.png" width="130"><br><sub><b>color</b></sub></a></td>
<td align="center" width="140"><a href="#ct"><img src="files/ct/ct.png" width="130"><br><sub><b>ct</b></sub></a></td>
<td align="center" width="140"><a href="#curves"><img src="files/curves/curves.png" width="130"><br><sub><b>curves</b></sub></a></td>
<td align="center" width="140"><a href="#denoise"><img src="files/denoise/denoise.png" width="130"><br><sub><b>denoise</b></sub></a></td>
<td align="center" width="140"><a href="#dicom"><img src="files/dicom/dicom.png" width="130"><br><sub><b>dicom</b></sub></a></td>
<td align="center" width="140"><a href="#diffusion"><img src="files/diffusion/diffusion.png" width="130"><br><sub><b>diffusion</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#dualcontour"><img src="files/dualcontour/dualcontour.png" width="130"><br><sub><b>dualcontour</b></sub></a></td>
<td align="center" width="140"><a href="#elastica"><img src="files/elastica/elastica.png" width="130"><br><sub><b>elastica</b></sub></a></td>
<td align="center" width="140"><a href="#frontier"><img src="files/frontier/frontier.png" width="130"><br><sub><b>frontier</b></sub></a></td>
<td align="center" width="140"><a href="#geodesic"><img src="files/geodesic/geodesic.png" width="130"><br><sub><b>geodesic</b></sub></a></td>
<td align="center" width="140"><a href="#grpo"><img src="files/grpo/grpo.png" width="130"><br><sub><b>grpo</b></sub></a></td>
<td align="center" width="140"><a href="#h2plus"><img src="files/h2plus/h2plus.png" width="130"><br><sub><b>h2plus</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#heavyfilm"><img src="files/heavyfilm/heavyfilm.png" width="130"><br><sub><b>heavyfilm</b></sub></a></td>
<td align="center" width="140"><a href="#helium"><img src="files/helium/helium.png" width="130"><br><sub><b>helium</b></sub></a></td>
<td align="center" width="140"><a href="#hello"><img src="files/hello/hello.png" width="130"><br><sub><b>hello</b></sub></a></td>
<td align="center" width="140"><a href="#hydrogen"><img src="files/hydrogen/hydrogen.png" width="130"><br><sub><b>hydrogen</b></sub></a></td>
<td align="center" width="140"><a href="#kan"><img src="files/kan/kan.png" width="130"><br><sub><b>kan</b></sub></a></td>
<td align="center" width="140"><a href="#lqr"><img src="files/lqr/lqr.png" width="130"><br><sub><b>lqr</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#maxwell"><img src="files/maxwell/maxwell.png" width="130"><br><sub><b>maxwell</b></sub></a></td>
<td align="center" width="140"><a href="#merton"><img src="files/merton/merton.png" width="130"><br><sub><b>merton</b></sub></a></td>
<td align="center" width="140"><a href="#modern"><img src="files/modern/modern.png" width="130"><br><sub><b>modern</b></sub></a></td>
<td align="center" width="140"><a href="#nls3d"><img src="files/nls3d/nls3d.png" width="130"><br><sub><b>nls3d</b></sub></a></td>
<td align="center" width="140"><a href="#nosecone"><img src="files/nosecone/nosecone.png" width="130"><br><sub><b>nosecone</b></sub></a></td>
<td align="center" width="140"><a href="#optimizers"><img src="files/optimizers/optimizers.png" width="130"><br><sub><b>optimizers</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#orbitals"><img src="files/orbitals/orbitals.png" width="130"><br><sub><b>orbitals</b></sub></a></td>
<td align="center" width="140"><a href="#overdrive"><img src="files/overdrive/overdrive.png" width="130"><br><sub><b>overdrive</b></sub></a></td>
<td align="center" width="140"><a href="#paths"><img src="files/paths/paths.png" width="130"><br><sub><b>paths</b></sub></a></td>
<td align="center" width="140"><a href="#pendulum"><img src="files/pendulum/pendulum.png" width="130"><br><sub><b>pendulum</b></sub></a></td>
<td align="center" width="140"><a href="#pll"><img src="files/pll/pll.png" width="130"><br><sub><b>pll</b></sub></a></td>
<td align="center" width="140"><a href="#qbounce"><img src="files/qbounce/qbounce.png" width="130"><br><sub><b>qbounce</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#raytrace"><img src="files/raytrace/raytrace.png" width="130"><br><sub><b>raytrace</b></sub></a></td>
<td align="center" width="140"><a href="#reforming"><img src="files/reforming/reforming.png" width="130"><br><sub><b>reforming</b></sub></a></td>
<td align="center" width="140"><a href="#ring"><img src="files/ring/ring.png" width="130"><br><sub><b>ring</b></sub></a></td>
<td align="center" width="140"><a href="#router"><img src="files/router/router.png" width="130"><br><sub><b>router</b></sub></a></td>
<td align="center" width="140"><a href="#routes"><img src="files/routes/routes.png" width="130"><br><sub><b>routes</b></sub></a></td>
<td align="center" width="140"><a href="#schmitt"><img src="files/schmitt/schmitt.png" width="130"><br><sub><b>schmitt</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#schrodinger"><img src="files/schrodinger/schrodinger.png" width="130"><br><sub><b>schrodinger</b></sub></a></td>
<td align="center" width="140"><a href="#schwarz"><img src="files/schwarz/schwarz.png" width="130"><br><sub><b>schwarz</b></sub></a></td>
<td align="center" width="140"><a href="#slowrl"><img src="files/slowrl/slowrl.png" width="130"><br><sub><b>slowrl</b></sub></a></td>
<td align="center" width="140"><a href="#soapfilm"><img src="files/soapfilm/soapfilm.png" width="130"><br><sub><b>soapfilm</b></sub></a></td>
<td align="center" width="140"><a href="#solitons"><img src="files/solitons/solitons.png" width="130"><br><sub><b>solitons</b></sub></a></td>
<td align="center" width="140"><a href="#stokes"><img src="files/stokes/stokes.png" width="130"><br><sub><b>stokes</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#stories"><img src="files/stories/stories.png" width="130"><br><sub><b>stories</b></sub></a></td>
<td align="center" width="140"><a href="#swarm"><img src="files/swarm/swarm.png" width="130"><br><sub><b>swarm</b></sub></a></td>
<td align="center" width="140"><a href="#teapot"><img src="files/teapot/teapot.png" width="130"><br><sub><b>teapot</b></sub></a></td>
<td align="center" width="140"><a href="#tline"><img src="files/tline/tline.png" width="130"><br><sub><b>tline</b></sub></a></td>
<td align="center" width="140"><a href="#transformer"><img src="files/transformer/transformer.png" width="130"><br><sub><b>transformer</b></sub></a></td>
<td align="center" width="140"><a href="#transport"><img src="files/transport/transport.png" width="130"><br><sub><b>transport</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#trefoil"><img src="files/trefoil/trefoil.png" width="130"><br><sub><b>trefoil</b></sub></a></td>
<td align="center" width="140"><a href="#tsp"><img src="files/tsp/tsp.png" width="130"><br><sub><b>tsp</b></sub></a></td>
<td align="center" width="140"><a href="#tunneling"><img src="files/tunneling/tunneling.png" width="130"><br><sub><b>tunneling</b></sub></a></td>
<td align="center" width="140"><a href="#turing"><img src="files/turing/turing.png" width="130"><br><sub><b>turing</b></sub></a></td>
<td align="center" width="140"><a href="#video"><img src="files/video/video.png" width="130"><br><sub><b>video</b></sub></a></td>
<td align="center" width="140"><a href="#vortex"><img src="files/vortex/vortex.png" width="130"><br><sub><b>vortex</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="#wells"><img src="files/wells/wells.png" width="130"><br><sub><b>wells</b></sub></a></td>
<td align="center" width="140"><a href="#wiener"><img src="files/wiener/wiener.png" width="130"><br><sub><b>wiener</b></sub></a></td>
<td align="center" width="140"><a href="#xray"><img src="files/xray/xray.png" width="130"><br><sub><b>xray</b></sub></a></td>
<td align="center" width="140"><a href="#zoo"><img src="files/zoo/zoo.png" width="130"><br><sub><b>zoo</b></sub></a></td>
</tr>
</table>

Jump to: [Physics and PDEs](#physics-and-pdes) · [Imaging](#imaging) · [Geometry and motion](#geometry-and-motion) · [Finance and stochastics](#finance-and-stochastics) · [Learning](#learning) · [Solvers and machinery](#solvers-and-machinery)

## Physics and PDEs

### [orbitals](files/orbitals/README.md)

the s, p and d shells of an artificial atom, each a selection over a function of three variables.  
Check: the energies match the closed forms to 5e-5; the clouds are draws from each solved orbital's own |ψ|².

*argmin d3: objective 3.80053 via eigen, eigen, ||grad||_inf 3.9e-13, violation 2.2e-16  (1.92 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/orbitals/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/orbitals/orbitals.png" width="440" alt="orbitals, drawn by its sel example"></a> | <a href="files/orbitals/README.md"><img src="files/orbitals/orbitals.png" width="440" alt="orbitals, drawn by sel2metal"></a> |

```math
\min_{u}\ \int_{[-4,4]^3}\Big(\tfrac12|\nabla u|^2+\tfrac12 r^2u^2\Big)\quad\text{s.t.}\quad\int u^2=1\ \ \big(\text{and }\textstyle\int u\,u_j=0\text{ against the states below}\big)
```

<details><summary>the live-imported program (<code>orbitals/orbitals.sel</code>)</summary>

```sel
V(x, y, z) = 0.5 (x^2 + y^2 + z^2)

s1 = @[us: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] us(x, y, z))^2 + ('[y] us(x, y, z))^2 + ('[z] us(x, y, z))^2)
     + V(x, y, z) us(x, y, z)^2)
  st int[x: -4..4, y: -4..4, z: -4..4] us(x, y, z)^2 = 1
s1 via eigen disc us: cheb(16, 16, 16) quad 20

p2 = @[up: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] up(x, y, z))^2 + ('[y] up(x, y, z))^2 + ('[z] up(x, y, z))^2)
     + V(x, y, z) up(x, y, z)^2)
  st int[x: -4..4, y: -4..4, z: -4..4] up(x, y, z)^2 = 1,
     int[x: -4..4, y: -4..4, z: -4..4] up(x, y, z) us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] up(x, y, z) x us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] up(x, y, z) y us(x, y, z) = 0
p2 via eigen disc up: cheb(16, 16, 16) quad 20

d3 = @[ud: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] ud(x, y, z))^2 + ('[y] ud(x, y, z))^2 + ('[z] ud(x, y, z))^2)
     + V(x, y, z) ud(x, y, z)^2)
  st int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z)^2 = 1,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) x us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) y us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) up(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) x^2 us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) y^2 us(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) z up(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) x up(x, y, z) = 0,
     int[x: -4..4, y: -4..4, z: -4..4] ud(x, y, z) y up(x, y, z) = 0
d3 via eigen disc ud: cheb(16, 16, 16) quad 20
```

</details>

### [vortex](files/vortex/README.md)

the Burgers–Rott vortex family of the 3D Navier–Stokes equations, at three viscosities.  
Check: each circulation profile matches the exact closed form.

*argmin stretched: objective 6.35715e-09 via newton(30), stationary, ||grad||_inf 5.1e-16  (9.4 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/vortex/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/vortex/vortex.png" width="440" alt="vortex, drawn by its sel example"></a> | <a href="files/vortex/README.md"><img src="files/vortex/vortex.png" width="440" alt="vortex, drawn by sel2metal"></a> |

```math
\min_{\Gamma}\ \int_{r}\Big(\tfrac{\gamma}{2}\,r\,\Gamma'(r)+\nu\big(\Gamma''(r)-\tfrac{\Gamma'(r)}{r}\big)\Big)^2dr\qquad\text{(Burgers--Rott: strain against diffusion)}
```

<details><summary>the live-imported program (<code>vortex/vortex.sel</code>)</summary>

```sel
gam     = 2.0
nu_low  = 0.25
nu_mid  = 0.06
nu_high = 0.02

res(v, nu) = int[r: 0.02..1.0] (0.5 * gam * r * gp(r) + nu * (gpp(r) - gp(r) / r))^2
  where g(r)   = r^2 + r * (1.0 - r) * v(r)
        gp(r)  = '[r] g(r)
        gpp(r) = '[r] gp(r)

viscous   = @[v: R -> R] res(v, nu_low)
balanced  = @[v: R -> R] res(v, nu_mid)
stretched = @[v: R -> R] res(v, nu_high)

viscous   via newton disc v: cheb(16) quad 32
balanced  via newton disc v: cheb(16) quad 32
stretched via newton disc v: cheb(16) quad 32

-- xaxis: r
picture[i: 0..200] = ri + (1 - ri) v(ri)
  where ri = 0.02 + 0.98 i / 200
picture_x[i: 0..200] = 0.02 + 0.98 i / 200
```

</details>

### [turing](files/turing/README.md)

Gray–Scott reaction–diffusion: two coupled recurrences, 3,500 steps as one scan.  
Check: the scan matches a numpy loop to 4e-15, and the feed/kill rates are recovered to ten digits by differentiating through the rollout.

*evaluated picture [128, 128]  (11.2 s, cpu-accelerate-f64)*  
*benchmark `turing`: sel2metal **0.35 s** cold / **0.32 s** warm vs sel 2.54 s cold / 1.53 s warm (**7.17x** cold, **4.72x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/turing/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/turing/turing.png" width="440" alt="turing, drawn by its sel example"></a> | <a href="files/turing/README.md"><img src="files/turing/turing.png" width="440" alt="turing, drawn by sel2metal"></a> |

```math
u_t=D_u\Delta u-uv^2+f(1-u),\quad v_t=D_v\Delta v+uv^2-(f{+}k)v;\qquad\min_{f,k\ge0}\ \sum_{ij}\big(u^{f,k}-u\big)^2+\big(v^{f,k}-v\big)^2\ \ \text{at }t=T_0{+}W
```

<details><summary>the live-imported program (<code>turing/turing.sel</code>)</summary>

```sel
A[i: 0..n-1, j: 0..n-1] = (j = mod(i + 1, n)) * 1.0 + (j = mod(i - 1, n)) - 2 (i = j)

U[t: 0..T] = U[t-1] + dt (Du (A U[t-1] + U[t-1] A) - U[t-1] * V[t-1]^2 + f (1 - U[t-1]))
V[t: 0..T] = V[t-1] + dt (Dv (A V[t-1] + V[t-1] A) + U[t-1] * V[t-1]^2 - (f + k) V[t-1])
U[0] = U0
V[0] = V0

fit = @[th: [2] >= 0] +[i] +[j] ((Uf[W, i, j] - U[T0 + W, i, j])^2
                                 + (Vf[W, i, j] - V[T0 + W, i, j])^2)
  where Uf[t: 0..W] = Uf[t-1] + dt (Du (A Uf[t-1] + Uf[t-1] A) - Uf[t-1] * Vf[t-1]^2 + th[0] (1 - Uf[t-1]))
        Vf[t: 0..W] = Vf[t-1] + dt (Dv (A Vf[t-1] + Vf[t-1] A) + Uf[t-1] * Vf[t-1]^2 - (th[0] + th[1]) Vf[t-1])
        Uf[0] = U[T0]
        Vf[0] = V[T0]
fit via lbfgs start th: th0

picture = V[T]
```

</details>

### [reforming](files/reforming/README.md)

chemical equilibrium without writing a reaction: methane and steam settle at the composition with the least Gibbs energy.  
Check: 26 compositions match the equilibrium-constant route to 5e-5 mol, and the atoms balance to 1e-6.

*argmin eq: objective -205.979 via AL[lbfgs(2500)], stationary, ||grad||_inf 1.5e-13, violation 9.5e-10  (2.8 ms)*  
*benchmark `reforming`: sel2metal **84.7 ms** cold / **64.8 ms** warm vs sel 13.1 s cold / 11.4 s warm (**154.30x** cold, **176.20x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/reforming/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/reforming/reforming.png" width="440" alt="reforming, drawn by its sel example"></a> | <a href="files/reforming/README.md"><img src="files/reforming/reforming.png" width="440" alt="reforming, drawn by sel2metal"></a> |

```math
\min_{n\ge0}\ \sum_i n_i\Big(\frac{\mu_i(T)}{RT}+\ln\frac{P\,n_i}{\sum_j n_j}\Big)\quad\text{s.t.}\quad A\,n=b
```

<details><summary>the live-imported program (<code>reforming/reforming.sel</code>)</summary>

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

### [ring](files/ring/README.md)

sixteen coupled sites in a circle: the state of least energy, and every other level, from one eigen solve.  
Check: the matrix written out by hand, and numpy's eigenvalues to 1e-12.

*argmin ground: objective -0.879142 via eigen, eigen, ||grad||_inf 2.2e-15  (0.69 ms)*  
*benchmark `ring`: sel2metal **19.2 ms** cold / **0.62 ms** warm vs sel 1.95 s cold / 38.8 ms warm (**101.81x** cold, **63.05x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/ring/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/ring/ring.png" width="440" alt="ring, drawn by its sel example"></a> | <a href="files/ring/README.md"><img src="files/ring/ring.png" width="440" alt="ring, drawn by sel2metal"></a> |

```math
\min_{v}\ v^\top K v\quad\text{s.t.}\quad v^\top v = 1
```

<details><summary>the live-imported program (<code>ring/ring.sel</code>)</summary>

```sel
n = 16
idx = linspace(0, n - 1, n)
K[i, j] = (2.0 + 0.6 * cos(2 * pi * idx[i] / n)) * (idx[i] = idx[j])
        - (abs(idx[i] - idx[j]) = 1)
        - 0.5 * (abs(idx[i] - idx[j]) = n - 1)
        - 0.15 * cos(0.7 * (idx[i] + idx[j]))

ground = @[v: [n]] v . (K v) st v . v = 1
ground via eigen
```

</details>

### [maxwell](files/maxwell/README.md)

Maxwell's equations in tensor form: the field of a radiating dipole as one spacetime least-squares selection.  
Check: the light cone is found, not imposed, and an independent FDTD solve is 1e-3 away.

*argmin em: objective 2.24897e-04 via newton(30), converged, ||grad||_inf 6.8e-05  (3.79 s)*  
*benchmark `maxwell`: sel2metal **4.92 s** cold / **2.90 s** warm vs sel 77.1 s cold / 73.7 s warm (**15.65x** cold, **25.37x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/maxwell/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/maxwell/maxwell.png" width="440" alt="maxwell, drawn by its sel example"></a> | <a href="files/maxwell/README.md"><img src="files/maxwell/maxwell.png" width="440" alt="maxwell, drawn by sel2metal"></a> |

```math
\min_{A_\mu}\ \int_0^{T}  \int_{[0,1]^2}\Big[\big(\nabla \cdot E-\rho\big)^2+\big(\partial_tE-\nabla \times B+j\big)^2+\big(\partial_tB+\nabla \times E\big)^2\Big]\,dA\,dt
```

<details><summary>the live-imported program (<code>maxwell/maxwell.sel</code>)</summary>

```sel
om   = 2 pi 2.0
sg   = 0.1
Tend = 0.5
eta  = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]
eps  = [[[0, 0, 0], [0, 0, 1], [0, -1, 0]],
        [[0, 0, -1], [0, 0, 0], [1, 0, 0]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]]

G(x, y)  = exp(-((x - 0.5)^2 + (y - 0.5)^2) / (2 sg^2))
s(t)     = sin(om t)
Sq(t)    = (1 - cos(om t)) / om
rho(t, x, y) = 0 - Sq(t) ('[x] G(x, y))
jx(t, x, y)  = s(t) G(x, y)

em = @[p: (R, R, R) -> R, q: (R, R, R) -> R, r: (R, R, R) -> R]
  int[t: 0..Tend, x: 0..1, y: 0..1]
    ((gauss(t, x, y) - rho(t, x, y))^2 + (ampx(t, x, y) - jx(t, x, y))^2
     + (ampy(t, x, y))^2 + (faraday(t, x, y))^2)
  where
    f1(t, x, y) = t y (1 - y) p(t, x, y)
    f2(t, x, y) = t x (1 - x) q(t, x, y)
    f3(t, x, y) = t r(t, x, y)
    gauss(t, x, y)   = ('[x] f1(t, x, y)) + ('[y] f2(t, x, y))
    ampx(t, x, y)    = 0 - ('[t] f1(t, x, y)) - ('[y] f3(t, x, y))
    ampy(t, x, y)    = 0 - ('[t] f2(t, x, y)) + ('[x] f3(t, x, y))
    faraday(t, x, y) = ('[t] f3(t, x, y)) - ('[x] f2(t, x, y)) + ('[y] f1(t, x, y))
    F(t, x, y) = [[0, f1(t, x, y), f2(t, x, y)],
                  [0 - f1(t, x, y), 0, f3(t, x, y)],
                  [0 - f2(t, x, y), 0 - f3(t, x, y), 0]]
    Fup(t, x, y)[m, n] = eta[m, mu] eta[n, nu] F(t, x, y)[mu, nu]
    Ftil(t, x, y)[m] = 0.5 eps[m, mu, nu] F(t, x, y)[mu, nu]
em via newton disc p: cheb(12, 16, 16) disc q: cheb(12, 16, 16) disc r: cheb(12, 16, 16) quad 22

picture[i: 0..60, j: 0..60] = 0 - Tend r(Tend, i / 60, j / 60)
```

</details>

### [choreo](files/choreo/README.md)

three bodies, one curve: the figure-eight as a strict local minimum of the action, seed-selected.  
Fourier coefficients as unknowns; Newton, integrated without sel, keeps the bodies on the curve to 2e-6.

*argmin orbit: objective 3.87898 via lbfgs(2500), stationary, ||grad||_inf 2.0e-13  (2.6 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/choreo/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/choreo/choreo.png" width="440" alt="choreo, drawn by its sel example"></a> | <a href="files/choreo/README.md"><img src="files/choreo/choreo.png" width="440" alt="choreo, drawn by sel2metal"></a> |

```math
\min_{A,B}\ \tfrac{n}{2}\,\overline{|\dot q|^2}+\tfrac{n}{2}\sum_{d=1}^{n-1}\overline{\big\|q(t)-q(t+\tfrac{2\pi d}{n})\big\|^{-1}},\qquad q(t)=\Big(\sum_k A_k\cos\,(k{+}1)t,\ \sum_k B_k\sin\,(k{+}1)t\Big)
```

<details><summary>the live-imported program (<code>choreo/choreo.sel</code>)</summary>

```sel
n    = 3
K    = 8
M    = 96
soft = 1e-12

a0[k: 0..K-1] = select(k, 0, 1.2)
b0[k: 0..K-1] = select(k - 1, 0, 0.55)

t[m: 0..M-1] = 2 pi m / M

action(A, B) = (n / 2) * mean(dX^2 + dY^2)
             + (n / 2) * (+[d: 1..n-1] mean(gap(d)^(-1/2)))
  where dX[m: 0..M-1] = +[k: 0..K-1] -(k + 1) A[k] sin((k + 1) t[m])
        dY[m: 0..M-1] = +[k: 0..K-1]  (k + 1) B[k] cos((k + 1) t[m])
        cx(d)[m: 0..M-1] = +[k: 0..K-1] A[k] cos((k + 1) (t[m] + 2 pi d / n))
        cy(d)[m: 0..M-1] = +[k: 0..K-1] B[k] sin((k + 1) (t[m] + 2 pi d / n))
        gap(d)[m: 0..M-1] = (cx(0)[m] - cx(d)[m])^2
                          + (cy(0)[m] - cy(d)[m])^2 + soft

orbit = @[A: [K], B: [K]] action(A, B)

orbit via lbfgs start A: a0, B: b0

picture[m: 0..M-1, c: 0..1] =
  select(c, +[k: 0..K-1] B[k] sin((k + 1) 2 pi m / M),
            +[k: 0..K-1] A[k] cos((k + 1) 2 pi m / M))
```

</details>

### [soapfilm](files/soapfilm/README.md)

the minimal surface pinned to a wavy wire.  
The whole problem is three lines:

*argmin area: objective 1.16242 via lbfgs(100) >> newton(30), stationary, ||grad||_inf 5.9e-17  (0.14 s)*  
*benchmark `soapfilm`: sel2metal **0.16 s** cold / **0.14 s** warm vs sel 4.36 s cold / 1.29 s warm (**26.98x** cold, **9.34x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/soapfilm/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/soapfilm/soapfilm.png" width="440" alt="soapfilm, drawn by its sel example"></a> | <a href="files/soapfilm/README.md"><img src="files/soapfilm/soapfilm.png" width="440" alt="soapfilm, drawn by sel2metal"></a> |

```math
\min_{v}\ \int_0^1\int_0^1 \sqrt{1 + u_x^2 + u_y^2}\;dx\,dy,\qquad u = g + x(1-x)\,y(1-y)\,v(x,y)
```

<details><summary>the live-imported program (<code>soapfilm/soapfilm.sel</code>)</summary>

```sel
a = 0.4
g(x, y) = a sin(2 pi x) (1 - y)

area = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
area via lbfgs(100) >> newton disc v: cheb(14, 12)
```

</details>

### [schrodinger](files/schrodinger/README.md)

eigenstates as selections: argmin ⟨ψ|H|ψ⟩ st ‖ψ‖ = 1, excited states by one more constraint.  
Check: harmonic well exact to 4e-12; the double-well tunnelling pair matches an independent eigensolver.

*argmin w1: objective 0.948253 via AL[newton(30)], stationary, ||grad||_inf 4.6e-14, violation 4.0e-15  (35.1 ms)*  
*benchmark `double-well`: sel2metal **31.6 ms** cold / **12.4 ms** warm vs sel 5.95 s cold / 3.07 s warm (**188.40x** cold, **247.70x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/schrodinger/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/schrodinger/schrodinger.png" width="440" alt="schrodinger, drawn by its sel example"></a> | <a href="files/schrodinger/README.md"><img src="files/schrodinger/schrodinger.png" width="440" alt="schrodinger, drawn by sel2metal"></a> |

```math
\min_{u_0}\ \int_{-6}^{6}\Big(\tfrac12\,u_0'(x)^2 + \tfrac12 x^2\,u_0(x)^2\Big)\,dx\quad\text{s.t.}\quad \int_{-6}^{6} u_0^2 = 1
```

<details><summary>the live-imported program (<code>schrodinger/schrodinger.sel</code>)</summary>

```sel
Vh(x) = 0.5 x^2
Vw(x) = (x^2 - 4)^2 / 8
dpsi(u) = \x. '[x] u(x)

gs(x)   = exp(-x^2 / 2)
sx(x)   = x gs(x)
sxx(x)  = (2 x^2 - 1) gs(x)
sw0(x)  = gs(x - 2) + gs(x + 2)
sw1(x)  = gs(x - 2) - gs(x + 2)

h0 = @[u0: R -> R]
  int[x: -6..6] (0.5 dpsi(u0)(x)^2 + Vh(x) u0(x)^2)
  st int[x: -6..6] u0(x)^2 = 1
h0 via newton disc u0: cheb(48) start u0: gs

h1 = @[u1: R -> R]
  int[x: -6..6] (0.5 dpsi(u1)(x)^2 + Vh(x) u1(x)^2)
  st int[x: -6..6] u1(x)^2 = 1,
     int[x: -6..6] u1(x) u0(x) = 0
h1 via newton disc u1: cheb(48) start u1: sx

h2 = @[u2: R -> R]
  int[x: -6..6] (0.5 dpsi(u2)(x)^2 + Vh(x) u2(x)^2)
  st int[x: -6..6] u2(x)^2 = 1,
     int[x: -6..6] u2(x) u0(x) = 0,
     int[x: -6..6] u2(x) u1(x) = 0
h2 via newton disc u2: cheb(48) start u2: sxx

w0 = @[v0: R -> R]
  int[x: -6..6] (0.5 dpsi(v0)(x)^2 + Vw(x) v0(x)^2)
  st int[x: -6..6] v0(x)^2 = 1
w0 via newton disc v0: cheb(48) start v0: sw0

w1 = @[v1: R -> R]
  int[x: -6..6] (0.5 dpsi(v1)(x)^2 + Vw(x) v1(x)^2)
  st int[x: -6..6] v1(x)^2 = 1,
     int[x: -6..6] v1(x) v0(x) = 0
w1 via newton disc v1: cheb(48) start v1: sw1
```

</details>

### [tunneling](files/tunneling/README.md)

a 2×10⁻¹⁷ tunnelling splitting read off float64 witnesses: Herring's boundary-flux formula as one sel expression over the solved pair.  
Check: matches a 40-digit mpmath diagonalisation to 1 part in 10⁶ at every one of 16 separations (worst 1.0×10⁻⁷) while energy subtraction fails six orders earlier; parity purity, the eigen cross-route and the under-resolved-quadrature refusal are all asserted.

*argmin w1: objective 0.948253 via AL[newton(30)], stationary, ||grad||_inf 3.6e-15, violation 1.1e-16  (93.4 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/tunneling/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/tunneling/tunneling.png" width="440" alt="tunneling, drawn by its sel example"></a> | <a href="files/tunneling/README.md"><img src="files/tunneling/tunneling.png" width="440" alt="tunneling, drawn by sel2metal"></a> |

```math
\Delta E \;=\; \frac{v_0(0)\,v_1'(0)}{2\int_0^{6} v_0\,v_1\,dx}\;\approx\;E_1-E_0,\qquad V(x)=\tfrac18\,(x^2-a^2)^2
```

<details><summary>the live-imported program (<code>tunneling/tunneling.sel</code>)</summary>

```sel
a = 2.0
Vw(x) = (x^2 - a^2)^2 / 8
dpsi(u) = \x. '[x] u(x)

gs(x)  = exp(-a x^2 / 2)
sw0(x) = gs(x - a) + gs(x + a)
sw1(x) = gs(x - a) - gs(x + a)

w0 = @[v0: R -> R]
  int[x: -6..6] (0.5 dpsi(v0)(x)^2 + Vw(x) v0(x)^2)
  st int[x: -6..6] v0(x)^2 = 1
w0 via newton disc v0: cheb(96) quad 128 start v0: sw0

w1 = @[v1: R -> R]
  int[x: -6..6] (0.5 dpsi(v1)(x)^2 + Vw(x) v1(x)^2)
  st int[x: -6..6] v1(x)^2 = 1,
     int[x: -6..6] v1(x) v0(x) = 0
w1 via newton disc v1: cheb(96) quad 128 start v1: sw1

split = v0(0.0) * dpsi(v1)(0.0) / (2 * int[x: 0.0..6.0] v0(x) v1(x))

parity0 = int[x: -6..6] v0(x) v0(0 - x)
parity1 = int[x: -6..6] v1(x) v1(0 - x)
```

</details>

### [hydrogen](files/hydrogen/README.md)

the real atom: solve the radial functional, then read off the experiments by unit conversion alone.  
Check: ionization 13.5983 eV (measured 13.5984), Lyman-α 121.568 nm (121.567), the 21 cm line 1420.5 MHz (1420.4) from the solved density at the proton — and 1418.8 without the electron's anomalous moment, so the line sees QED; polarizability 9/2 a₀³ to 2e-5.

*argmin stark: objective -2.25 via newton(30), stationary, ||grad||_inf 7.1e-13  (36.8 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/hydrogen/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/hydrogen/hydrogen.png" width="440" alt="hydrogen, drawn by its sel example"></a> | <a href="files/hydrogen/README.md"><img src="files/hydrogen/hydrogen.png" width="440" alt="hydrogen, drawn by sel2metal"></a> |

```math
E_{1s}=\min_u \int_0^{R_m}\Big(\tfrac12 u'(r)^2-\frac{u(r)^2}{r}\Big)dr\quad\text{s.t.}\quad\int_0^{R_m}u^2=1,\qquad u(r)=r\,R(r)
```

<details><summary>the live-imported program (<code>hydrogen/hydrogen.sel</code>)</summary>

```sel
Rm = 30.0
env(r) = r * (Rm - r) / 225.0
rad(w)  = \r. env(r) * w(r)
drad(w) = \r. '[r] rad(w)(r)
sk1(r) = exp(-r)
sk2(r) = (1.0 - r / 2.0) * exp(-r / 2.0)

h1s = @[w1: R -> R] int[r: 0.0..Rm] (0.5 * drad(w1)(r)^2 - (r * (Rm - r)^2 / 50625.0) * w1(r)^2)
  st int[r: 0.0..Rm] rad(w1)(r)^2 = 1
h1s via newton disc w1: cheb(56) quad 96 start w1: sk1

h2s = @[w2: R -> R] int[r: 0.0..Rm] (0.5 * drad(w2)(r)^2 - (r * (Rm - r)^2 / 50625.0) * w2(r)^2)
  st int[r: 0.0..Rm] rad(w2)(r)^2 = 1,
     int[r: 0.0..Rm] rad(w2)(r) * rad(w1)(r) = 0
h2s via newton disc w2: cheb(56) quad 96 start w2: sk2

pf(g)  = \r. r^2 * (Rm - r) * g(r) / 4000.0
dpf(g) = \r. '[r] pf(g)(r)
stark = @[g: R -> R] (4.0 * pi / 3.0) * ((int[r: 0.0..Rm] (0.5 * dpf(g)(r)^2 + (r * (Rm - r) * g(r) / 4000.0)^2 - r^3 * ((Rm - r) * g(r) / 4000.0)^2 + 0.5 * pf(g)(r)^2))
        + (2.0 / sqrt(4.0 * pi)) * (int[r: 0.0..Rm] pf(g)(r) * r * rad(w1)(r)))
stark via newton disc g: cheb(56) quad 96

-- xaxis: r  (Bohr radii)
picture[i: 0..240] = rad(w1)(ri)^2
  where ri = Rm * i / 240
picture_x[i: 0..240] = Rm * i / 240
```

</details>

### [aufbau](files/aufbau/README.md)

the shells, and why 4s fills before 3d: one selection per (n, l), orthogonal to the states below; screening breaks the Coulomb degeneracy by penetration.  
Check: eight Coulomb states land on −1/(2n²) (degenerate to 1e-7); every screened level matches a Richardson-extrapolated FD eigensolver; E(3s)&lt;E(3p)&lt;E(3d) and E(4s)&lt;E(3d) — the aufbau inversion — with every witness certified; twelve rungs solve via eigen (the global optimum, no start), and the three the eigen witness refuses to certify stay iterative — on 3d the refusal is earned, a 2e-4 gap pinned as a check.

*argmin z3d: objective -0.0768565 via AL[newton(30)], stationary, ||grad||_inf 8.8e-13, violation 1.9e-14  (0.67 s)*  
*benchmark `aufbau`: sel2metal **39.6 ms** cold / **20.3 ms** warm vs sel 6.90 s cold / 2.99 s warm (**174.10x** cold, **147.00x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/aufbau/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/aufbau/aufbau.png" width="440" alt="aufbau, drawn by its sel example"></a> | <a href="files/aufbau/README.md"><img src="files/aufbau/aufbau.png" width="440" alt="aufbau, drawn by sel2metal"></a> |

```math
E_{nl}=\min_u\int_0^{R_m}\Big(\tfrac12u'^2+\frac{l(l+1)}{2r^2}u^2-\frac{Z(r)}{r}u^2\Big)dr\quad\text{s.t.}\quad\int u^2=1,\ u\perp\text{same-}l\text{ states below}
```

<details><summary>the live-imported program (<code>aufbau/aufbau.sel</code>)</summary>

```sel
Rm = 60.0
Zc = 8.0
sc = 1.0
scr(r) = 1.0 + (Zc - 1.0) * exp(-r / sc)

n0 = Rm^2.0 / 4.0
n1 = (2.0 * Rm / 3.0)^2.0 * (Rm / 3.0)
n2 = (3.0 * Rm / 4.0)^3.0 * (Rm / 4.0)
n3 = (4.0 * Rm / 5.0)^4.0 * (Rm / 5.0)
e0(r) = r * (Rm - r) / n0
e1(r) = r^2.0 * (Rm - r) / n1
e2(r) = r^3.0 * (Rm - r) / n2
e3(r) = r^4.0 * (Rm - r) / n3
r0(w) = \r. e0(r) * w(r)
r1(w) = \r. e1(r) * w(r)
r2(w) = \r. e2(r) * w(r)
r3(w) = \r. e3(r) * w(r)
d0(w) = \r. '[r] r0(w)(r)
d1(w) = \r. '[r] r1(w)(r)
d2(w) = \r. '[r] r2(w)(r)
d3(w) = \r. '[r] r3(w)(r)

q0(r) = (Rm - r)^2.0 / n0^2.0
q1(r) = r^2.0 * (Rm - r)^2.0 / n1^2.0
q2(r) = r^4.0 * (Rm - r)^2.0 / n2^2.0
q3(r) = r^6.0 * (Rm - r)^2.0 / n3^2.0

g3d(r) = exp(-r / 3.0)
g4f(r) = exp(-r / 4.0)
y3d(r) = exp(-0.7 * r)

c1s = @[u1: R -> R] int[r: 0.0..Rm] (0.5 * d0(u1)(r)^2 - r * q0(r) * u1(r)^2)
  st int[r: 0.0..Rm] r0(u1)(r)^2 = 1
c1s via eigen disc u1: cheb(72) quad 130

c2s = @[u2: R -> R] int[r: 0.0..Rm] (0.5 * d0(u2)(r)^2 - r * q0(r) * u2(r)^2)
  st int[r: 0.0..Rm] r0(u2)(r)^2 = 1,
     int[r: 0.0..Rm] r0(u2)(r) * r0(u1)(r) = 0
c2s via eigen disc u2: cheb(72) quad 130

c3s = @[u3: R -> R] int[r: 0.0..Rm] (0.5 * d0(u3)(r)^2 - r * q0(r) * u3(r)^2)
  st int[r: 0.0..Rm] r0(u3)(r)^2 = 1,
     int[r: 0.0..Rm] r0(u3)(r) * r0(u1)(r) = 0,
     int[r: 0.0..Rm] r0(u3)(r) * r0(u2)(r) = 0
c3s via eigen disc u3: cheb(72) quad 130

c4s = @[u4: R -> R] int[r: 0.0..Rm] (0.5 * d0(u4)(r)^2 - r * q0(r) * u4(r)^2)
  st int[r: 0.0..Rm] r0(u4)(r)^2 = 1,
     int[r: 0.0..Rm] r0(u4)(r) * r0(u1)(r) = 0,
     int[r: 0.0..Rm] r0(u4)(r) * r0(u2)(r) = 0,
     int[r: 0.0..Rm] r0(u4)(r) * r0(u3)(r) = 0
c4s via eigen disc u4: cheb(72) quad 130

c2p = @[p2: R -> R] int[r: 0.0..Rm] (0.5 * d1(p2)(r)^2 + q1(r) * p2(r)^2 - r * q1(r) * p2(r)^2)
  st int[r: 0.0..Rm] r1(p2)(r)^2 = 1
c2p via eigen disc p2: cheb(72) quad 130

c3p = @[p3: R -> R] int[r: 0.0..Rm] (0.5 * d1(p3)(r)^2 + q1(r) * p3(r)^2 - r * q1(r) * p3(r)^2)
  st int[r: 0.0..Rm] r1(p3)(r)^2 = 1,
     int[r: 0.0..Rm] r1(p3)(r) * r1(p2)(r) = 0
c3p via eigen disc p3: cheb(72) quad 130

c3d = @[dd3: R -> R] int[r: 0.0..Rm] (0.5 * d2(dd3)(r)^2 + 3.0 * q2(r) * dd3(r)^2 - r * q2(r) * dd3(r)^2)
  st int[r: 0.0..Rm] r2(dd3)(r)^2 = 1
c3d via newton disc dd3: cheb(72) quad 130 start dd3: g3d

c4f = @[f4: R -> R] int[r: 0.0..Rm] (0.5 * d3(f4)(r)^2 + 6.0 * q3(r) * f4(r)^2 - r * q3(r) * f4(r)^2)
  st int[r: 0.0..Rm] r3(f4)(r)^2 = 1
c4f via newton disc f4: cheb(72) quad 130 start f4: g4f

z1s = @[v1: R -> R] int[r: 0.0..Rm] (0.5 * d0(v1)(r)^2 - scr(r) * r * q0(r) * v1(r)^2)
  st int[r: 0.0..Rm] r0(v1)(r)^2 = 1
z1s via eigen disc v1: cheb(88) quad 150

z2s = @[v2: R -> R] int[r: 0.0..Rm] (0.5 * d0(v2)(r)^2 - scr(r) * r * q0(r) * v2(r)^2)
  st int[r: 0.0..Rm] r0(v2)(r)^2 = 1,
     int[r: 0.0..Rm] r0(v2)(r) * r0(v1)(r) = 0
z2s via eigen disc v2: cheb(88) quad 150

z3s = @[v3: R -> R] int[r: 0.0..Rm] (0.5 * d0(v3)(r)^2 - scr(r) * r * q0(r) * v3(r)^2)
  st int[r: 0.0..Rm] r0(v3)(r)^2 = 1,
     int[r: 0.0..Rm] r0(v3)(r) * r0(v1)(r) = 0,
     int[r: 0.0..Rm] r0(v3)(r) * r0(v2)(r) = 0
z3s via eigen disc v3: cheb(88) quad 150

z4s = @[v4: R -> R] int[r: 0.0..Rm] (0.5 * d0(v4)(r)^2 - scr(r) * r * q0(r) * v4(r)^2)
  st int[r: 0.0..Rm] r0(v4)(r)^2 = 1,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v1)(r) = 0,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v2)(r) = 0,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v3)(r) = 0
z4s via eigen disc v4: cheb(88) quad 150

z2p = @[w2: R -> R] int[r: 0.0..Rm] (0.5 * d1(w2)(r)^2 + q1(r) * w2(r)^2 - scr(r) * r * q1(r) * w2(r)^2)
  st int[r: 0.0..Rm] r1(w2)(r)^2 = 1
z2p via eigen disc w2: cheb(88) quad 150

z3p = @[w3: R -> R] int[r: 0.0..Rm] (0.5 * d1(w3)(r)^2 + q1(r) * w3(r)^2 - scr(r) * r * q1(r) * w3(r)^2)
  st int[r: 0.0..Rm] r1(w3)(r)^2 = 1,
     int[r: 0.0..Rm] r1(w3)(r) * r1(w2)(r) = 0
z3p via eigen disc w3: cheb(88) quad 150

z3d = @[x3: R -> R] int[r: 0.0..Rm] (0.5 * d2(x3)(r)^2 + 3.0 * q2(r) * x3(r)^2 - scr(r) * r * q2(r) * x3(r)^2)
  st int[r: 0.0..Rm] r2(x3)(r)^2 = 1
z3d via newton disc x3: cheb(88) quad 150 start x3: y3d

-- xaxis: r  (Bohr radii)
picture[i: 0..240] = (e0(ri) * u1(ri))^2
  where ri = Rm * i / 240
picture_x[i: 0..240] = Rm * i / 240
```

</details>

### [helium](files/helium/README.md)

the first unsolvable atom, to 2.7 microhartree: perimetric coordinates turn the three-body triangle into a box and cancel every Coulomb singularity, so the two-electron ground state is one smooth selection — and the same energy density at Z = 1 binds the hydrogen negative ion, which exists through correlation alone.  
Check: repulsion-off yardstick lands on −Z² = −4 to 1e-6; E = −2.9037217 vs Pekeris −2.903724377, 2.7e-6 ABOVE it — the test asserts the sign, a variational bound sits above exact; ionization 24.5881 eV vs measured 24.5874 (the remainder is mass polarization + relativity + QED); E(H⁻) = −0.527644 between exact −0.527751 and the −0.5 of one bound electron with the other at infinity, affinity 0.7518 eV vs measured 0.7542; exchange symmetry emerges unimposed — and the witness refuses to certify the basis, by name, which is pinned as a check.

*argmin atom: objective -2.97388 via eigen, eigen, ||grad||_inf 5.5e-13, violation 4.0e-13  (2.23 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/helium/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/helium/helium.png" width="440" alt="helium, drawn by its sel example"></a> | <a href="files/helium/README.md"><img src="files/helium/helium.png" width="440" alt="helium, drawn by sel2metal"></a> |

```math
E=\min_\psi\int\Big(\tfrac12\big[r_1r_2r_{12}(\Psi_1^2+\Psi_2^2+2\Psi_u^2)+r_2(r_1^2-r_2^2+r_{12}^2)\Psi_1\Psi_u+r_1(r_2^2-r_1^2+r_{12}^2)\Psi_2\Psi_u\big]+\big(r_1r_2-Z\,r_{12}(r_1+r_2)\big)\psi^2\Big)\ \ \text{st}\ \int r_1r_2r_{12}\,\psi^2=1
```

<details><summary>the live-imported program (<code>helium/helium.sel</code>)</summary>

```sel
Z = 2.0
al  = 1.7
alb = 0.5
La = 16.0
Lb = 24.0

psi(v, alq) = \x y z. exp(-alq * (x + y + 2.0 * z) / 2.0) * v(x, y, z)
px(v, alq) = \x y z. '[x] psi(v, alq)(x, y, z)
py(v, alq) = \x y z. '[y] psi(v, alq)(x, y, z)
pz(v, alq) = \x y z. '[z] psi(v, alq)(x, y, z)
f1(v, alq) = \x y z. py(v, alq)(x, y, z) + pz(v, alq)(x, y, z) - px(v, alq)(x, y, z)
f2(v, alq) = \x y z. px(v, alq)(x, y, z) + pz(v, alq)(x, y, z) - py(v, alq)(x, y, z)
fu(v, alq) = \x y z. px(v, alq)(x, y, z) + py(v, alq)(x, y, z) - pz(v, alq)(x, y, z)
one(x, y, z) = 1.0 + 0.0 * x

r1c(y, z) = (y + z) / 2.0
r2c(x, z) = (x + z) / 2.0
uc(x, y)  = (x + y) / 2.0

den(v, alq, Zq, ee) = \x y z.
  0.5 * (r1c(y, z) * r2c(x, z) * uc(x, y) *
           (f1(v, alq)(x, y, z)^2 + f2(v, alq)(x, y, z)^2
            + 2.0 * fu(v, alq)(x, y, z)^2)
       + r2c(x, z) * (r1c(y, z)^2 - r2c(x, z)^2 + uc(x, y)^2)
           * f1(v, alq)(x, y, z) * fu(v, alq)(x, y, z)
       + r1c(y, z) * (r2c(x, z)^2 - r1c(y, z)^2 + uc(x, y)^2)
           * f2(v, alq)(x, y, z) * fu(v, alq)(x, y, z))
  + (ee * r1c(y, z) * r2c(x, z)
     - Zq * uc(x, y) * (r1c(y, z) + r2c(x, z))) * psi(v, alq)(x, y, z)^2
nrm(v, alq) = \x y z. r1c(y, z) * r2c(x, z) * uc(x, y) * psi(v, alq)(x, y, z)^2

atom = @[v: (R, R, R) -> R]
  int[x: 0.0..La, y: 0.0..La, z: 0.0..La] den(v, al, Z, 1.0)(x, y, z)
  st int[x: 0.0..La, y: 0.0..La, z: 0.0..La] nrm(v, al)(x, y, z) = 1
atom via lbfgs >> newton disc v: cheb(6, 6, 6) quad 20 start v: one

noee = @[w: (R, R, R) -> R]
  int[x: 0.0..La, y: 0.0..La, z: 0.0..La] den(w, al, Z, 0.0)(x, y, z)
  st int[x: 0.0..La, y: 0.0..La, z: 0.0..La] nrm(w, al)(x, y, z) = 1
noee via lbfgs >> newton disc w: cheb(6, 6, 6) quad 20 start w: one

anion = @[va: (R, R, R) -> R]
  int[x: 0.0..Lb, y: 0.0..Lb, z: 0.0..Lb] den(va, alb, 1.0, 1.0)(x, y, z)
  st int[x: 0.0..Lb, y: 0.0..Lb, z: 0.0..Lb] nrm(va, alb)(x, y, z) = 1
anion via lbfgs >> newton disc va: cheb(6, 6, 6) quad 20 start va: one

-- xaxis: r  (Bohr radii)
picture[i: 0..240] = psi(v, al)(0.0, 2.0 * ri, 0.0)^2
  where ri = 5.0 * i / 240
picture_x[i: 0..240] = 5.0 * i / 240
```

</details>

### [h2plus](files/h2plus/README.md)

the simplest molecule: the proton separation is an unknown of the same selection as the wavefunction, so one solve returns the bond, no scan.  
Check: lands on the exact Born–Oppenheimer equilibrium (E to 2e-5, R to 3e-6 measured); bond 1.0569 Å, well depth 2.793 eV; the clamped curve's curvature gives 2322 cm⁻¹ vs the measured ω_e = 2321.7.

*argmin bond: objective -0.602635 via AL[newton(30)], stationary, ||grad||_inf 8.5e-10, violation 8.4e-11  (0.24 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/h2plus/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/h2plus/h2plus.png" width="440" alt="h2plus, drawn by its sel example"></a> | <a href="files/h2plus/README.md"><img src="files/h2plus/h2plus.png" width="440" alt="h2plus, drawn by sel2metal"></a> |

```math
\min_{v,\,R}\ \frac{2}{R^2}\!\int\!\big((x^2{-}1)\psi_x^2+(1{-}e^2)\psi_e^2\big)-\frac{4}{R}\!\int\! x\,\psi^2+\frac1R\quad\text{s.t.}\quad\int(x^2{-}e^2)\,\psi^2=1
```

<details><summary>the live-imported program (<code>h2plus/h2plus.sel</code>)</summary>

```sel
Xm = 12.0
psi(v, b)  = \x e. exp(-b * (x - 1.0)) * v(x, e)
psx(v, b)  = \x e. '[x] psi(v, b)(x, e)
pse(v, b)  = \x e. '[e] psi(v, b)(x, e)
one(x, e)  = 1.0 + 0.0 * x
U(v, b, Rb) = (2.0 / Rb^2) * (int[x: 1.0..Xm, e: -1.0..1.0] ((x^2 - 1.0) * psx(v, b)(x, e)^2 + (1.0 - e^2) * pse(v, b)(x, e)^2))
         - (4.0 / Rb) * (int[x: 1.0..Xm, e: -1.0..1.0] x * psi(v, b)(x, e)^2)
         + 1.0 / Rb

bond = @[v: (R, R) -> R, Rb: R] U(v, 0.9 + 0.26 * Rb, Rb)
  st int[x: 1.0..Xm, e: -1.0..1.0] (x^2 - e^2) * psi(v, 0.9 + 0.26 * Rb)(x, e)^2 = 1
bond via newton disc v: cheb(20, 10) quad 56 start v: one start Rb: 2.5

clamp = @[vc: (R, R) -> R] U(vc, 0.9 + 0.26 * R0, R0)
  st int[x: 1.0..Xm, e: -1.0..1.0] (x^2 - e^2) * psi(vc, 0.9 + 0.26 * R0)(x, e)^2 = 1
clamp via lbfgs(400) >> newton disc vc: cheb(20, 10) quad 56 start vc: one

-- xaxis: z along the molecular axis  (Bohr radii)
picture[i: 0..240] = (exp(-(0.9 + 0.26 * Rb) * (xo - 1.0)) * v(xo, eo))^2
                     / (2.0 * pi * (Rb / 2.0)^3)
  where zi = 0.0 - 4.0 + 8.0 * i / 240,
        az = abs(zi),
        xo = select(az > Rb / 2.0, 2.0 * az / Rb, 1.0),
        eo = select(az > Rb / 2.0, select(zi >= 0.0, 1.0, 0.0 - 1.0), 2.0 * zi / Rb)
picture_x[i: 0..240] = 0.0 - 4.0 + 8.0 * i / 240
```

</details>

### [qbounce](files/qbounce/README.md)

a neutron bouncing on a mirror under gravity: quantum states tens of micrometres tall, the system the ILL experiment measured.  
Check: the eigenvalues equal Airy zeros / 2^⅓ to ten digits; the CODATA conversion puts the ground state at 13.7 µm and 1.41 peV.

*argmin n3: objective 6.30526 via AL[newton(30)], stationary, ||grad||_inf 6.0e-15, violation 2.2e-16  (31.3 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/qbounce/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/qbounce/qbounce.png" width="440" alt="qbounce, drawn by its sel example"></a> | <a href="files/qbounce/README.md"><img src="files/qbounce/qbounce.png" width="440" alt="qbounce, drawn by sel2metal"></a> |

```math
E_n=\min_u \int_0^{Z_m}\Big(\tfrac12u'(z)^2+z\,u(z)^2\Big)dz\quad\text{s.t.}\quad\int u^2=1\ \big(\perp\text{ the states below}\big),\qquad E_n=\frac{-a_n}{2^{1/3}}
```

<details><summary>the live-imported program (<code>qbounce/qbounce.sel</code>)</summary>

```sel
Zm = 14.0
bz(w)  = \z. z * (Zm - z) * w(z) / 49.0
dbz(w) = \z. '[z] bz(w)(z)
b1s(z) = exp(-(z - 1.5)^2)
b2s(z) = (z - 2.5) * exp(-(z - 2.5)^2 / 2.0)
b3s(z) = ((z - 3.5)^2 - 1.0) * exp(-(z - 3.5)^2 / 3.0)

n1 = @[a1: R -> R] int[z: 0.0..Zm] (0.5 * dbz(a1)(z)^2 + z * bz(a1)(z)^2)
  st int[z: 0.0..Zm] bz(a1)(z)^2 = 1
n1 via newton disc a1: cheb(48) quad 80 start a1: b1s

n2 = @[a2: R -> R] int[z: 0.0..Zm] (0.5 * dbz(a2)(z)^2 + z * bz(a2)(z)^2)
  st int[z: 0.0..Zm] bz(a2)(z)^2 = 1,
     int[z: 0.0..Zm] bz(a2)(z) * bz(a1)(z) = 0
n2 via newton disc a2: cheb(48) quad 80 start a2: b2s

n3 = @[a3: R -> R] int[z: 0.0..Zm] (0.5 * dbz(a3)(z)^2 + z * bz(a3)(z)^2)
  st int[z: 0.0..Zm] bz(a3)(z)^2 = 1,
     int[z: 0.0..Zm] bz(a3)(z) * bz(a1)(z) = 0,
     int[z: 0.0..Zm] bz(a3)(z) * bz(a2)(z) = 0
n3 via newton disc a3: cheb(48) quad 80 start a3: b3s

-- xaxis: height z  (units of 7.39 um)
picture[i: 0..240] = bz(a1)(zi)^2
  where zi = Zm * i / 240
picture_x[i: 0..240] = Zm * i / 240
```

</details>

### [solitons](files/solitons/README.md)

four solitons from high energy physics, solved as classical fields, each the least-energy field with its topology: a domain wall, a flux tube, a magnetic monopole and a Skyrmion.  
Check: the first three equal their exact energies 2√2/3, π and 4π to 5e-9, and the Skyrmion matches a scipy boundary-value solve.

*argmin skyrmion: objective 1.23145 via lbfgs(400) >> newton(30), stationary, ||grad||_inf 8.8e-11  (0.55 s)*  
*benchmark `skyrmion`: sel2metal **0.22 s** cold / **0.20 s** warm vs sel 4.61 s cold / 2.80 s warm (**21.01x** cold, **13.96x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/solitons/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/solitons/solitons.png" width="440" alt="solitons, drawn by its sel example"></a> | <a href="files/solitons/README.md"><img src="files/solitons/solitons.png" width="440" alt="solitons, drawn by sel2metal"></a> |

```math
E_{\text{vortex}}=\min_{f,a}\;2\pi\int_0^{\infty}\Big(\tfrac{a'^2}{2r^2}+\tfrac12f'^2+\tfrac{f^2(1-a)^2}{2r^2}+\tfrac18(f^2-1)^2\Big)\,r\,dr=\pi
```

<details><summary>the live-imported program (<code>solitons/solitons.sel</code>)</summary>

```sel
Xk = 10.0
kink = @[v: R -> R] 2 * int[x: 0.0..Xk] (0.5 dphi(x)^2 + 0.25 (phi(x)^2 - 1)^2)
  where phi(x) = x / Xk + x (Xk - x) v(x),
        dphi(x) = ('[x] phi(x))
kink via lbfgs(200) >> newton disc v: cheb(48) quad 128

Xv = 14.0
vortex = @[g: R -> R, h: R -> R] 2 pi * int[r: 0.0..Xv] (0.5 da(r)^2 / r + 0.5 r df(r)^2 + 0.5 f(r)^2 (1 - a(r))^2 / r + 0.125 r (f(r)^2 - 1)^2)
  where f(r) = r / Xv + r (Xv - r) g(r),
        a(r) = (r / Xv)^2 + r^2 (Xv - r) h(r),
        df(r) = ('[r] f(r)),
        da(r) = ('[r] a(r))
vortex via lbfgs(400) >> newton disc g: cheb(48), h: cheb(48) quad 160

Xm = 14.0
monopole = @[p: R -> R, k: R -> R] 4 pi * ((int[x: 0.0..Xm] (dK(x)^2 + (K(x)^2 - 1)^2 / (2 x^2) + 0.5 x^2 dH(x)^2 + K(x)^2 H(x)^2)) + 0.5 Xm (1 - H(Xm))^2 + 1 / (2 Xm))
  where H(x) = x p(x),
        K(x) = (1 - (x / Xm)^2) (1 + x^2 k(x)),
        dH(x) = ('[x] H(x)),
        dK(x) = ('[x] K(x))
monopole via lbfgs(400) >> newton disc p: cheb(40), k: cheb(40) quad 128

Xs = 20.0
skyrmion = @[q: R -> R] (1 / (3 pi)) * ((int[r: 0.0..Xs] (r^2 dF(r)^2 + 2 sin(F(r))^2 (1 + dF(r)^2) + sin(F(r))^4 / r^2)) + 2 Xs F(Xs)^2)
  where F(r) = pi / (1 + r^2) + r q(r),
        dF(r) = ('[r] F(r))
skyrmion via lbfgs(400) >> newton disc q: cheb(60) quad 200
```

</details>

### [bell](files/bell/README.md)

the bead-loaded string: three eigenmodes by deflation, the witness objective is ½ω², and the solved spectrum is synthesised into sound (<a href="files/bell/bell.wav">bell.wav</a>).  
Check: frequencies match a finite-difference Sturm–Liouville solve to 1e-4, the uniform string lands on 1:2:3 to 1e-6, the loaded one on the inharmonic 1:2.3049:3.5818, and the note's FFT peaks sit at f₀ times those ratios.

*argmin m3: objective 45.6371 via AL[newton(30)], stationary, ||grad||_inf 5.3e-15, violation 2.2e-16  (10.0 ms)*  
*benchmark `bell`: sel2metal **26.5 ms** cold / **8.5 ms** warm vs sel 7.63 s cold / 4.48 s warm (**287.40x** cold, **525.80x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/bell/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/bell/bell.png" width="440" alt="bell, drawn by its sel example"></a> | <a href="files/bell/README.md"><img src="files/bell/bell.png" width="440" alt="bell, drawn by sel2metal"></a> |

```math
\min_{u_k}\ \int_0^1\tfrac12\,u_k'(x)^2\,dx\quad\text{s.t.}\quad\int_0^1\rho\,u_k^2=1,\ \ \int_0^1\rho\,u_k u_j=0\ (j<k),\qquad\rho(x)=1-\beta\cos 2\pi x,\ \ u_k(0)=u_k(1)=0
```

<details><summary>the live-imported program (<code>bell/bell.sel</code>)</summary>

```sel
bead = 0.75

rho(x) = 1.0 - bead * cos(2.0 * pi * x)
bubble(v) = \x. x * (1.0 - x) * v(x)
du(f) = \x. '[x] f(x)

seed1(x) = sqrt(2) sin(pi x) / max(x (1 - x), 1e-9)
seed2(x) = sqrt(2) sin(2 pi x) / max(x (1 - x), 1e-9)
seed3(x) = sqrt(2) sin(3 pi x) / max(x (1 - x), 1e-9)

m1 = @[v1: R -> R] int[x: 0..1] 0.5 * du(bubble(v1))(x)^2
  st int[x: 0..1] rho(x) * bubble(v1)(x)^2 = 1
m1 via newton disc v1: cheb(28) quad 40 start v1: seed1

m2 = @[v2: R -> R] int[x: 0..1] 0.5 * du(bubble(v2))(x)^2
  st int[x: 0..1] rho(x) * bubble(v2)(x)^2 = 1,
     int[x: 0..1] rho(x) * bubble(v2)(x) * bubble(v1)(x) = 0
m2 via newton disc v2: cheb(28) quad 40 start v2: seed2

m3 = @[v3: R -> R] int[x: 0..1] 0.5 * du(bubble(v3))(x)^2
  st int[x: 0..1] rho(x) * bubble(v3)(x)^2 = 1,
     int[x: 0..1] rho(x) * bubble(v3)(x) * bubble(v1)(x) = 0,
     int[x: 0..1] rho(x) * bubble(v3)(x) * bubble(v2)(x) = 0
m3 via newton disc v3: cheb(28) quad 40 start v3: seed3

-- xaxis: position along the string
picture[i: 0..240] = bubble(v1)(i / 240)
picture_x[i: 0..240] = i / 240
```

</details>

### [blowup](files/blowup/README.md)

finite-time blow-up of u<sub>t</sub> = u<sub>xx</sub> + u³: profile and quantized eigenvalue solved jointly.  
Check: every mode matches RK45 shooting (the bell to 7e-13).

*argmin mode1: objective 2.03180e-20 via newton(30), stationary, ||grad||_inf 3.2e-13  (18.6 ms)*  
*benchmark `blowup`: sel2metal **36.1 ms** cold / **14.6 ms** warm vs sel 5.65 s cold / 3.50 s warm (**156.60x** cold, **238.80x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/blowup/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/blowup/blowup.png" width="440" alt="blowup, drawn by its sel example"></a> | <a href="files/blowup/README.md"><img src="files/blowup/blowup.png" width="440" alt="blowup, drawn by sel2metal"></a> |

```math
\min_{F,\,\lambda}\ \int_0^{L}\big(F''(y)-\tfrac{y}{2}F'(y)-\lambda F(y)+F(y)^3\big)^2\,dy\qquad\text{(three branches, selected by constraints on }\lambda\text{ and }F\text{)}
```

<details><summary>the live-imported program (<code>blowup/blowup.sel</code>)</summary>

```sel
L = 3.0
A = 1.2

res(v, lam) = int[y: 0.0..L] (Fpp(y) - 0.5 * y * Fp(y) - lam * F(y) + F(y)^3)^2
  where F(y)  = (1.0 - (y / L)^2) * (A + y^2 * v(y))
        Fp(y) = '[y] F(y)
        Fpp(y)= '[y] Fp(y)

mode0 = @[v: R -> R, lam: R] res(v, lam)
  st (1.0 - (2.5 / L)^2) * (A + 2.5^2 * v(2.5)) <= -0.5

mode1 = @[v: R -> R, lam: R] res(v, lam)
  st lam >= 0.2, lam <= 1.6

mode2 = @[v: R -> R, lam: R] res(v, lam)
  st lam >= 1.8

mode0 via newton disc v: cheb(20) quad 40 start lam: -0.4
mode1 via newton disc v: cheb(20) quad 40 start lam: 0.9
mode2 via newton disc v: cheb(22) quad 44 start lam: 2.4

lam0 = 0.0
scan = @[vs: R -> R] res(vs, lam0)
scan via newton disc vs: cheb(28) quad 40

polish = @[vp: R -> R, lamp: R] res(vp, lamp)
polish via newton disc vp: cheb(44) quad 60

-- xaxis: y  (similarity variable)
picture[i: 0..240] = (1.0 - (yi / L)^2) * (A + yi^2 * v(yi))
  where yi = L * i / 240
picture_x[i: 0..240] = L * i / 240
```

</details>

### [nls3d](files/nls3d/README.md)

3D supercritical NLS collapse: the complex profile and both nonlinear eigenvalues in one selection, three branches from three starts.  
Check: each branch is confirmed by independent RK45 shooting (to 2.8e-8).

*argmin nls3d: objective 4.69278e-06 via newton(30), stationary, ||grad||_inf 3.2e-10  (0.12 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/nls3d/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/nls3d/nls3d.png" width="440" alt="nls3d, drawn by its sel example"></a> | <a href="files/nls3d/README.md"><img src="files/nls3d/nls3d.png" width="440" alt="nls3d, drawn by sel2metal"></a> |

```math
\min_{U}\ \int_0^{L}y^2\,\Big|U''+\tfrac{2}{y}U'-U+|U|^2U+i\,b\,(U+y\,U')\Big|^2dy\ +\ \text{tail conditions at }y=L,\qquad U=u+iw
```

<details><summary>the live-imported program (<code>nls3d/nls3d.sel</code>)</summary>

```sel
L  = 10.0
A0 = 1.88
b0 = 0.92
d  = 1.0

obj(f, g, A, b) =
  (int[y: 0.05..L] (ru(y)^2 + rw(y)^2))
  + 10.0 * ((L * up(L) + u(L) - w(L) / b)^2 + (L * wp(L) + w(L) + u(L) / b)^2)
  where u(y)  = A / (1 + d * y^2 / 4) + (y / L)^2 * f(y)
        w(y)  = (y / L)^2 * g(y)
        up(y) = '[y] u(y)
        wp(y) = '[y] w(y)
        upp(y)= '[y] up(y)
        wpp(y)= '[y] wp(y)
        r2(y) = u(y)^2 + w(y)^2
        ru(y) = y * upp(y) + 2.0 * up(y) - y * (u(y) + b * (w(y) + y * wp(y)) - r2(y) * u(y))
        rw(y) = y * wpp(y) + 2.0 * wp(y) - y * (w(y) - b * (u(y) + y * up(y)) - r2(y) * w(y))

nls3d = @[f: R -> R, g: R -> R, A: R, b: R] obj(f, g, A, b)
nls3d via newton disc f: cheb(22) disc g: cheb(22) quad 48 start A: A0 start b: b0

nls3d_far = @[f: R -> R, g: R -> R, A: R, b: R] obj(f, g, A, b)
nls3d_far via lbfgs >> newton disc f: cheb(22) disc g: cheb(22) quad 48 start A: A0 start b: b0

-- xaxis: y  (similarity variable)
picture[i: 0..240] = sqrt((A / (1 + d * yi^2 / 4) + (yi / L)^2 * f(yi))^2 + ((yi / L)^2 * g(yi))^2)
  where yi = L * i / 240
picture_x[i: 0..240] = L * i / 240
```

</details>

### [stokes](files/stokes/README.md)

least dissipation <code>st div(u) = 0</code>: a constraint on a continuum.  
Check: exact to 2e-9.

*argmin stokes: objective -0.00413757 via AL[newton(30)], stationary, ||grad||_inf 2.9e-12, violation 4.5e-10  (1.36 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/stokes/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/stokes/stokes.png" width="440" alt="stokes, drawn by its sel example"></a> | <a href="files/stokes/README.md"><img src="files/stokes/stokes.png" width="440" alt="stokes, drawn by sel2metal"></a> |

```math
\min_{u}\ \int_0^1\int_0^1\Big(\tfrac12\,\lVert\nabla u\rVert^2 - f\cdot u\Big)\,dx\,dy\quad\text{s.t.}\quad \nabla\cdot u = 0
```

<details><summary>the live-imported program (<code>stokes/stokes.sel</code>)</summary>

```sel
xi(t) = t (1 - t)
psi(x, y) = xi(x)^2 xi(y)^2 sin(2 pi x)
us1 = dy(psi)
us2(x, y) = 0 - dx(psi)(x, y)
f1(x, y) = 0 - lap(us1)(x, y)
f2(x, y) = 0 - lap(us2)(x, y)

stokes = @[v: (R, R) -> R[2]]
  int[x: 0..1, y: 0..1]
    (0.5 (('[x] u1(x, y))^2 + ('[y] u1(x, y))^2 + ('[x] u2(x, y))^2 + ('[y] u2(x, y))^2)
     - f1(x, y) u1(x, y) - f2(x, y) u2(x, y))
  st div(u)(x, y) = 0
  where
    u1(x, y) = xi(x) xi(y) v(x, y)[0]
    u2(x, y) = xi(x) xi(y) v(x, y)[1]
    u(x, y) = [u1(x, y), u2(x, y)]
stokes via newton disc v: cheb(14, 12)

picture[j: 0..60, i: 0..60] = xi(i / 60) xi(j / 60) sqrt(v(i / 60, j / 60)[0]^2 + v(i / 60, j / 60)[1]^2)
```

</details>

### [trefoil](files/trefoil/README.md)

the potential of a charged knot: 3-D Poisson as an energy argmin.  
Check: a DST spectral solve.

*argmin field: objective -2.49032e-06 via newton(30), stationary, ||grad||_inf 6.3e-11  (1.58 s)*  
*benchmark `trefoil`: sel2metal **2.57 s** cold / **1.62 s** warm vs sel 11.0 s cold / 5.03 s warm (**4.28x** cold, **3.10x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/trefoil/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/trefoil/trefoil.png" width="440" alt="trefoil, drawn by its sel example"></a> | <a href="files/trefoil/README.md"><img src="files/trefoil/trefoil.png" width="440" alt="trefoil, drawn by sel2metal"></a> |

```math
\min_{u}\ \int_{[0,1]^3}\Big(\tfrac12|\nabla u|^2-\rho\,u\Big),\quad u|_{\partial}=0,\qquad\rho=\tfrac1M\sum_k e^{-\|x-c_k\|^2/2s^2}\ \ \text{(}c_k\text{ on a trefoil knot)}
```

<details><summary>the live-imported program (<code>trefoil/trefoil.sel</code>)</summary>

```sel
M  = 120
s  = 0.08
tt[i: 0..M-1] = 2 pi i / M
cx[i: 0..M-1] = 0.5 + 0.13 (sin(tt[i]) + 2 sin(2 tt[i]))
cy[i: 0..M-1] = 0.5 + 0.13 (cos(tt[i]) - 2 cos(2 tt[i]))
cz[i: 0..M-1] = 0.5 + 0.22 (0 - sin(3 tt[i]))

rho(x, y, z) = +[k] exp(-((x - cx[k])^2 + (y - cy[k])^2 + (z - cz[k])^2) / (2 s^2)) / M

field = @[w: (R, R, R) -> R]
  int[x: 0..1, y: 0..1, z: 0..1]
    (0.5 (('[x] u(x, y, z))^2 + ('[y] u(x, y, z))^2 + ('[z] u(x, y, z))^2)
     - rho(x, y, z) u(x, y, z))
  where u(x, y, z) = x (1 - x) y (1 - y) z (1 - z) w(x, y, z)
field via newton disc w: cheb(12, 12, 12) quad 32
```

</details>

### [pendulum](files/pendulum/README.md)

an ODE as an argmin.  
Check: RK45 dots on every curve.

*argmin swing: objective 1.47931e-07 via AL[newton(30)], stationary, ||grad||_inf 6.7e-13, violation 1.4e-14  (22.6 ms)*  
*benchmark `pendulum`: sel2metal **38.1 ms** cold / **19.3 ms** warm vs sel 6.16 s cold / 3.83 s warm (**162.00x** cold, **198.80x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/pendulum/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/pendulum/pendulum.png" width="440" alt="pendulum, drawn by its sel example"></a> | <a href="files/pendulum/README.md"><img src="files/pendulum/pendulum.png" width="440" alt="pendulum, drawn by sel2metal"></a> |

```math
\min_{\theta}\ \int_0^{20}\big(\theta''(t) + c\,\theta'(t) + \sin\theta(t)\big)^2\,dt,\qquad \theta(0)=\theta_0,\ \ \theta'(0)=0
```

<details><summary>the live-imported program (<code>pendulum/pendulum.sel</code>)</summary>

```sel
c   = 0.25
th0 = 2.4

swing = @[th: R -> R] int[t: 0..20] (th''(t) + c th'(t) + sin(th(t)))^2
          st  th(0) = th0,  th'(0) = 0
swing via lsq disc th: cheb(48)
```

</details>

## Imaging

### [raytrace](files/raytrace/README.md)

a ray tracer run backwards: from the pixels to the ball's centre, radius and colour, and what a picture cannot say about distance.  
Check: a separate renderer in numpy; all seven numbers to 1e-6.

*argmin fit: objective 6.06395e-27 via lbfgs(2500), stationary, ||grad||_inf 7.6e-13  (30.4 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/raytrace/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/raytrace/raytrace.png" width="440" alt="raytrace, drawn by its sel example"></a> | <a href="files/raytrace/README.md"><img src="files/raytrace/raytrace.png" width="440" alt="raytrace, drawn by sel2metal"></a> |

```math
\min_{c,\,r,\,a}\ \sum_{\text{pixels}}\big\lVert \mathrm{picture} - \mathrm{shade}(c, r, a)\big\rVert^2
```

<details><summary>the live-imported program (<code>raytrace/raytrace.sel</code>)</summary>

```sel
eye = -3.0
sig(s) = 1.0 / (1.0 + exp(-s))
soft(a) = 0.5 * (a + sqrt(a^2 + 0.001))

hx = lx - dx
hy = ly - dy
hz = lz - dz
hn = sqrt(hx^2 + hy^2 + hz^2)

sky(low, rise) = low + rise * (0.5 + 0.5 * dy)

shade(cx, cy, cz, r, colour, behind) = hit * (colour * diff + spec) + (1.0 - hit) * behind
  where b     = -dx * cx - dy * cy + dz * (eye - cz)
        disc  = b^2 - (cx^2 + cy^2 + (eye - cz)^2 - r^2)
        hit   = sig(14.0 * disc)
        t     = -b - sqrt(soft(disc))
        nx    = (dx * t - cx) / r
        ny    = (dy * t - cy) / r
        nz    = (eye + dz * t - cz) / r
        diff  = 0.14 + 0.86 * soft(nx * lx + ny * ly + nz * lz)
        spec  = 0.62 * soft((nx * hx + ny * hy + nz * hz) / hn)^24

fit = @[cx, cy, cz, r, cr, cg, cb] ||red - shade(cx, cy, cz, r, cr, sky(0.04, 0.05))||^2
                                 + ||green - shade(cx, cy, cz, r, cg, sky(0.05, 0.07))||^2
                                 + ||blue - shade(cx, cy, cz, r, cb, sky(0.13, 0.16))||^2
  st r >= 0.15, r <= 1.5,
     cr >= 0, cr <= 1,
     cg >= 0, cg <= 1,
     cb >= 0, cb <= 1
fit via lbfgs start cx: -0.05, cy: -0.08, cz: 0.40, r: 0.52, cr: 0.28, cg: 0.72, cb: 0.88

side = sqrt(len(dx))
picture[i: 0..side-1, j: 0..side-1] = shade(cx, cy, cz, r, cr, sky(0.04, 0.05))[side * (side - 1 - i) + j]
```

</details>

### [ct](files/ct/README.md)

computed tomography: Beer–Lambert, the Radon transform, filtered backprojection, and the argmin that replaces it.  
Check: every route matches an independent NumPy/SciPy reference, and nonnegative TV halves the RMSE.

*argmin tvct: objective 1.66656 via lbfgs(55), converged, ||grad||_inf 5.1e-04  (0.46 s)*  
*benchmark `ct`: sel2metal **0.60 s** cold / **0.49 s** warm vs sel 5.74 s cold / 4.13 s warm (**9.65x** cold, **8.47x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/ct/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/ct/ct.png" width="440" alt="ct, drawn by its sel example"></a> | <a href="files/ct/README.md"><img src="files/ct/ct.png" width="440" alt="ct, drawn by sel2metal"></a> |

```math
\min_{x}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\tfrac{\lambda_2}{2}\|x\|^2\qquad\min_{x\ge 0}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\lambda_{\mathrm{TV}}\mathrm{TV}_\epsilon(x),\qquad p=-\log(I/I_0),\ \ w=I/I_0
```

<details><summary>the live-imported program (<code>ct/ct.sel</code>)</summary>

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

### [dicom](files/dicom/README.md)

the ct program, byte for byte, on a real DICOM slice, virtually re-scanned with Poisson noise (research demo, not clinical).  
Check: FBP and ridge match the references to 1e-10, TV matches scipy and reads 36 HU against FBP's 61.

*argmin tvct: objective 0.17066 via lbfgs(55), converged, ||grad||_inf 4.8e-05  (1.06 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/dicom/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/dicom/dicom.png" width="440" alt="dicom, drawn by its sel example"></a> | <a href="files/dicom/README.md"><img src="files/dicom/dicom.png" width="440" alt="dicom, drawn by sel2metal"></a> |

```math
\min_{x}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\tfrac{\lambda_2}{2}\|x\|^2\qquad\min_{x\ge 0}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\lambda_{\mathrm{TV}}\mathrm{TV}_\epsilon(x),\qquad p=-\log(I/I_0),\ \ w=I/I_0
```

<details><summary>the live-imported program (<code>ct/ct.sel</code>)</summary>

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

### [xray](files/xray/README.md)

X-ray spectrometry by attenuation: recover a 120 kVp tube spectrum from 23 transmission readings (NIST attenuation tables), and check what the data does <i>not</i> determine.  
Check: at two smoothing weights the fits both sit inside the 0.3% noise and both recover HVL₁/HVL₂ and mean energy to 0.5%/1%/0.5% — while the recovered K-line share swings 0.26 → 0.08 (truth 0.10): beam quality is identifiable, the lines are not, and the spread is pinned in the test.

*argmin fit: objective 0.370518 via AL[lbfgs(2500) >> lbfgs(2500) >> newton(30) >> newton(30)], stationary, ||grad||_inf 7.1e-13  (0.24 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/xray/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/xray/xray.png" width="440" alt="xray, drawn by its sel example"></a> | <a href="files/xray/README.md"><img src="files/xray/xray.png" width="440" alt="xray, drawn by sel2metal"></a> |

```math
\min_{p,\,b}\ \frac{1}{M}\Big[\sum_m\frac{\big(\hat T_m(S)-T_m\big)^2}{\sigma^2}+\lambda\,\|D_2\,p\|^2\Big]\quad\text{s.t.}\quad\textstyle\sum_k E_k S_k=C,\qquad S_k=\mathrm{kram}_k\,p_k^2+b^2\,\mathrm{lines}_k
```

<details><summary>the live-imported program (<code>xray/xray.sel</code>)</summary>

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

### [denoise](files/denoise/README.md)

the denoising family, one line apart; L1 fidelity shrugs off the impulses that pockmark every L2 method.  
Check: the quadratic two match exact DCT closed forms, the nonlinear three match scipy.

*argmin l1_tv: objective 236.393 via lbfgs(2500), stationary, ||grad||_inf 2.1e-08  (0.43 s)*  
*benchmark `denoise`: sel2metal **0.25 s** cold / **0.22 s** warm vs sel 1.92 s cold / 0.18 s warm (**7.71x** cold, **0.81x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/denoise/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/denoise/denoise.png" width="440" alt="denoise, drawn by its sel example"></a> | <a href="files/denoise/README.md"><img src="files/denoise/denoise.png" width="440" alt="denoise, drawn by sel2metal"></a> |

```math
\min_{u}\ \tfrac12\|u-y\|^2+\lambda\,R(u),\quad R\in\big\{\|\nabla u\|^2,\ \|\Delta u\|^2,\ \textstyle\sum|\nabla u|,\ \sum h_\delta(|\nabla u|)\big\};\qquad\min_u\ \|u-y\|_1+\lambda\textstyle\sum|\nabla u|
```

<details><summary>the live-imported program (<code>denoise/denoise.sel</code>)</summary>

```sel
N      = 48
eps    = 1e-4
delta  = 0.06
lam_h1 = 1.5
lam_h2 = 2.0
lam_tv = 0.22
lam_l1 = 0.70

xs[i: 0..N-1] = i / (N - 1)
onrmp(i, j) = 1.0 * (xs[j] < 0.5)
onplt(i, j) = 1.0 * ((i >= 6) * (i <= 19) * (j >= 27) * (j <= 41))
ondsk(i, j) = 1.0 * ((xs[j] - 0.72)^2 + (xs[i] - 0.72)^2 < 0.14^2)
clean[i: 0..N-1, j: 0..N-1] =
  select(ondsk(i, j) > 0, 0.95,
  select(onplt(i, j) > 0, 0.85, onrmp(i, j) * 0.70 * xs[i]))

frac(s)   = s - floor(s)
hsh(i, j, c) = frac(sin(12.9898 * i + 78.233 * j + c) * 43758.5453)
gz(i, j)  = sqrt(0 - 2.0 * log(hsh(i, j, 1.0) * 0.999998 + 1e-6))
            * cos(2.0 * pi * hsh(i, j, 2.0))
imp[i: 0..N-1, j: 0..N-1] = 1.0 * (hsh(i, j, 3.0) < 0.025)
spv(i, j) = select(hsh(i, j, 4.0) < 0.5, 0.0 - 0.25, 1.25)
y[i: 0..N-1, j: 0..N-1] =
  select(imp[i, j] > 0, spv(i, j), clean[i, j] + 0.055 * gz(i, j))

eq(a, b) = 1.0 * (abs(a - b) < 0.5)
D[i: 0..N-1, j: 0..N-1] = (i < N - 1) * (eq(j, i + 1) - eq(j, i))
DT[i: 0..N-1, j: 0..N-1] = D[j, i]
L = 0 - DT D

fid2(u)  = 0.5 sum((u - y)^2)
fid1(u)  = sum(sqrt((u - y)^2 + eps))

ux(u)    = D u
uy(u)    = u DT
g2(u)    = ux(u)^2 + uy(u)^2
lapu(u)  = L u + u L

tikhonov  = @[u: [N, N]] fid2(u) + lam_h1 * sum(g2(u))

laplacian = @[u: [N, N]] fid2(u) + lam_h2 * sum(lapu(u)^2)

tv        = @[u: [N, N]] fid2(u) + lam_tv * sum(sqrt(g2(u) + eps))

huber_tv  = @[u: [N, N]] fid2(u) + lam_tv * sum(h)
  where r = sqrt(g2(u) + eps)
        h = (r <= delta) * (r^2 / (2 delta)) + (r > delta) * (r - 0.5 delta)

l1_tv     = @[u: [N, N]] fid1(u) + lam_l1 * sum(sqrt(g2(u) + eps))

tikhonov  via lbfgs start u: y
laplacian via lbfgs start u: y
tv        via lbfgs start u: y
huber_tv  via lbfgs start u: y
l1_tv     via lbfgs start u: y
```

</details>

### [color](files/color/README.md)

spectral upsampling for rendering: the smoothest reflectance in [0, 1] whose three tristimulus integrals land on a target color.  
Check: each spectrum matches the closed-form QP (R'' spanned by the lobes) to ~4e-6, energy to six decimals.

*argmin upsample: objective 1.01537 via AL[newton(30)], stationary, ||grad||_inf 2.6e-15, violation 7.8e-10  (9.4 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/color/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/color/color.png" width="440" alt="color, drawn by its sel example"></a> | <a href="files/color/README.md"><img src="files/color/color.png" width="440" alt="color, drawn by sel2metal"></a> |

```math
\min_{R}\ \int_0^1 R'(t)^2\,dt\quad\text{s.t.}\quad \int \bar x R = X,\ \int \bar y R = Y,\ \int \bar z R = Z,\quad 0 \le R \le 1
```

<details><summary>the live-imported program (<code>color/upsample.sel</code>)</summary>

```sel
Xt = 0.18
Yt = 0.11
Zt = 0.04

cmf_x(t) = 1.05 * exp(-((t - 0.68) / 0.13)^2) + 0.35 * exp(-((t - 0.16) / 0.08)^2)
cmf_y(t) = 1.00 * exp(-((t - 0.50) / 0.14)^2)
cmf_z(t) = 1.70 * exp(-((t - 0.18) / 0.10)^2)

upsample = @[R: R -> R]
  int[t: 0..1] R'(t)^2
  st int[t: 0..1] cmf_x(t) * R(t) = Xt,
     int[t: 0..1] cmf_y(t) * R(t) = Yt,
     int[t: 0..1] cmf_z(t) * R(t) = Zt,
     R(t) >= 0,
     R(t) <= 1

upsample via newton disc R: cheb(24) quad 40
```

</details>

## Geometry and motion

### [teapot](files/teapot/README.md)

a teapot with no mesh: distance formulas welded by a soft minimum, and the renderer is sel too.  
Check: 1,500 rays against a brute-force tracer in numpy, and normals against finite differences.

*evaluated all7 [7, 19200]  (7.63 s, cpu-accelerate-f64)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/teapot/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/teapot/teapot.png" width="440" alt="teapot, drawn by its sel example"></a> | <a href="files/teapot/README.md"><img src="files/teapot/teapot.png" width="440" alt="teapot, drawn by sel2metal"></a> |

```math
\mathrm{smin}_k(a,b)=\min(a,b)-\frac{\max(k-|a-b|,0)^2}{4k},\qquad t_{j}=t_{j-1}+0.9\,d(o+t_{j-1}r)
```

<details><summary>the live-imported program (<code>teapot/teapot.sel</code>)</summary>

```sel
clamp(t, lo, hi) = max(lo, min(hi, t))
smin(a, b, k) = min(a, b) - max(k - abs(a - b), 0.0)^2 / (4.0 * k)
smax(a, b, k) = -smin(-a, -b, k)

sd_sphere(px, py, pz, r) = sqrt(px^2 + py^2 + pz^2) - r

sd_ellipsoid(px, py, pz, rx, ry, rz) = k0 * (k0 - 1.0) / max(k1, 1e-6)
  where k0 = sqrt((px / rx)^2 + (py / ry)^2 + (pz / rz)^2)
        k1 = sqrt((px / (rx * rx))^2 + (py / (ry * ry))^2 + (pz / (rz * rz))^2)

sd_torus_xy(px, py, pz, R, r) = sqrt((sqrt(px^2 + py^2) - R)^2 + pz^2) - r
sd_torus_xz(px, py, pz, R, r) = sqrt((sqrt(px^2 + pz^2) - R)^2 + py^2) - r

sd_cap(px, py, pz, ax, ay, az, bx, by, bz, r) = sqrt(dx^2 + dy^2 + dz^2) - r
  where bax = bx - ax
        bay = by - ay
        baz = bz - az
        pax = px - ax
        pay = py - ay
        paz = pz - az
        h = clamp((pax * bax + pay * bay + paz * baz) / (bax^2 + bay^2 + baz^2), 0.0, 1.0)
        dx = pax - bax * h
        dy = pay - bay * h
        dz = paz - baz * h

sd_tcap(px, py, pz, ax, ay, az, bx, by, bz, r1, r2) = sqrt(dx^2 + dy^2 + dz^2) - (r1 + (r2 - r1) * h)
  where bax = bx - ax
        bay = by - ay
        baz = bz - az
        pax = px - ax
        pay = py - ay
        paz = pz - az
        h = clamp((pax * bax + pay * bay + paz * baz) / (bax^2 + bay^2 + baz^2), 0.0, 1.0)
        dx = pax - bax * h
        dy = pay - bay * h
        dz = paz - baz * h

pot(wx, wy, wz) = smin(smin(body_all, spout, 0.08), handle, 0.03)
  where c = 0.92718385
        s = 0.37460659
        x = c * wx + s * wz
        y = wy
        z = -s * wx + c * wz
        belly_raw = sd_ellipsoid(x, y, z, 0.88, 0.62, 0.88)
        belly     = smax(belly_raw, -(y + 0.56), 0.04)
        foot      = sd_torus_xz(x, y + 0.55, z, 0.50, 0.06)
        collar    = sd_torus_xz(x, y - 0.52, z, 0.52, 0.045)
        body_mid  = smin(smin(belly, foot, 0.03), collar, 0.03)
        lid_dome  = smax(sd_ellipsoid(x, y - 0.44, z, 0.58, 0.28, 0.58), -(y - 0.50), 0.02)
        knob_stem = sd_cap(x, y, z, 0.0, 0.68, 0.0, 0.0, 0.82, 0.0, 0.065)
        knob      = sd_sphere(x, y - 0.88, z, 0.13)
        body_all  = smin(smin(body_mid, lid_dome, 0.02), smin(knob_stem, knob, 0.025), 0.025)
        sp1   = sd_tcap(x, y, z, 0.68, -0.18, 0.0, 1.08, -0.02, 0.0, 0.17, 0.12)
        sp2   = sd_tcap(x, y, z, 1.08, -0.02, 0.0, 1.38, 0.44, 0.0, 0.12, 0.085)
        lip   = sd_sphere(x - 1.41, y - 0.47, z, 0.088)
        spout = smin(smin(sp1, sp2, 0.06), lip, 0.03)
        handle_raw = sd_torus_xy(x + 0.78, y - 0.04, z, 0.42, 0.075)
        handle     = smax(handle_raw, x + 0.42, 0.02)

floor_y = -0.61
scene(x, y, z) = min(pot(x, y, z), y - floor_y)

gx(x, y, z) = '[x] sum(scene(x, y, z))
gy(x, y, z) = '[y] sum(scene(x, y, z))
gz(x, y, z) = '[z] sum(scene(x, y, z))

o = [0.15, 0.85, 4.15]
T[0] = 0.05 + 0.0 * dx
T[k: 0..200] = T[k-1] + 0.9 * scene(o[0] + T[k-1] * dx, o[1] + T[k-1] * dy, o[2] + T[k-1] * dz)
t = T[200]
px = o[0] + t * dx
py = o[1] + t * dy
pz = o[2] + t * dz
left = scene(px, py, pz)
hit = (left < 0.001) * (t < 14.0) * 1.0

ux = gx(px, py, pz)
uy = gy(px, py, pz)
uz = gz(px, py, pz)
un = sqrt(ux^2 + uy^2 + uz^2 + 1e-12)
nx = ux / un
ny = uy / un
nz = uz / un

unit(v) = v / sqrt(v . v)
l1 = unit([-2.2, 3.0, 2.4])
l2 = unit([2.6, 1.2, -1.5])
toward(s) = scene(px + 0.012 * nx + s * l1[0], py + 0.012 * ny + s * l1[1], pz + 0.012 * nz + s * l1[2])
S[0] = 0.04 + 0.0 * dx
S[k: 0..48] = S[k-1] + clamp(toward(S[k-1]), 0.02, 0.35)
R[0] = 1.0 + 0.0 * dx
R[k: 0..48] = min(R[k-1], 11.0 * toward(S[k-1]) / S[k-1])
shadow = clamp(R[48], 0.0, 1.0)

probe(h) = h - scene(px + h * nx, py + h * ny, pz + h * nz)
ao = clamp(1.0 - 2.2 * (probe(0.11) + 0.65 * probe(0.20) + 0.65^2 * probe(0.29) + 0.65^3 * probe(0.38) + 0.65^4 * probe(0.47)), 0.0, 1.0)

onfloor = (py - floor_y < 0.003) * 1.0
mix(a, b, s) = a * (1.0 - s) + b * s
facing(v) = max(nx * v[0] + ny * v[1] + nz * v[2], 0.0)
hx = l1[0] - dx
hy = l1[1] - dy
hz = l1[2] - dz
half = max(nx * hx + ny * hy + nz * hz, 0.0) / sqrt(hx^2 + hy^2 + hz^2)
spec = mix(0.55 * half^48, 0.06 * half^16, onfloor) * shadow
rim = 0.35 * (1.0 - max(-(nx * dx + ny * dy + nz * dz), 0.0))^3.5 * (1.0 - onfloor)
tile = 0.5 + 0.5 * sin(pi * px) * sin(pi * pz)
up = clamp(0.5 + 0.5 * dy, 0.0, 1.0)
haze = 1.0 - exp(-0.008 * t^2)
channel(copper, ground, edge, low, high) = mix(sky, mix(lit, sky, haze), hit)
  where sky = mix(low, high, up)
        paint = mix(copper, ground + 0.025 * tile, onfloor)
        lit = paint * (1.15 * facing(l1) * shadow + (0.30 * facing(l2) + 0.14) * ao) + spec + edge * rim
tone(c) = clamp(c / (1.0 + c), 0.0, 1.0)^(1.0 / 2.2)
red   = tone(channel(0.74, 0.10, 0.38, 0.07, 0.14))
green = tone(channel(0.45, 0.11, 0.46, 0.09, 0.18))
blue  = tone(channel(0.24, 0.13, 0.62, 0.14, 0.27))

picture[i: 0..rows-1, j: 0..cols-1] = green[cols * (rows - 1 - i) + j]
```

</details>

### [schwarz](files/schwarz/README.md)

differentiable marching tetrahedra, no lookup table: minimise the area of the extracted surface and triply periodic minimal surfaces come out; two starts find Schwarz P and Neovius.  
Check: an explicit welded triangulation agrees on the area, P lands on the published 2.345103, and the Euler characteristics give the published genera 3 and 9.

*argmin schwarz: objective 3.5216 via lbfgs(200), stationary, ||grad||_inf 6.9e-13  (1.75 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/schwarz/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/schwarz/schwarz.png" width="440" alt="schwarz, drawn by its sel example"></a> | <a href="files/schwarz/README.md"><img src="files/schwarz/schwarz.png" width="440" alt="schwarz, drawn by sel2metal"></a> |

```math
\min_{a\in\mathbb{R}^5}\ \mathrm{area}\{\,F_P(a) = 0\,\}\qquad\text{(marching-tetrahedra area of the level set)}
```

<details><summary>the live-imported program (<code>schwarz/schwarz.sel</code>)</summary>

```sel
n  = 32
a0 = [0.5, -0.3, 0.2, 0.1, -0.1]

x[i: 0..n-1] = 2 * pi * (i + 0.37) / n
at(F, a, b, c)[i: 0..n-1, j: 0..n-1, k: 0..n-1] = F[mod(i + a, n), mod(j + b, n), mod(k + c, n)]

cut(p, q, r, s) = 3 * select(p * s >= 0, 0, mid)
  where d(a, b) = select(b > a, b - a, 1)
        mid = select(q > 0, p^2 / (d(p, q) * d(p, r) * d(p, s)),
              select(r < 0, s^2 / (d(p, s) * d(q, s) * d(r, s)),
              (-p * r / (d(p, r) * d(q, r)) - s * q / (d(q, s) * d(q, r))) / d(p, s)))

tets(a, b, c, e) = sum(cut(lo1, m1, m2, hi1) * sqrt((b - a)^2 + (c - b)^2 + (e - c)^2))
  where l1 = min(a, b), h1 = max(a, b), l2 = min(c, e), h2 = max(c, e)
        lo1 = min(l1, l2), hi1 = max(h1, h2)
        s1 = max(l1, l2), s2 = min(h1, h2)
        m1 = min(s1, s2), m2 = max(s1, s2)

area(F) = (tets(F, X, XY, Z3) + tets(F, X, XZ, Z3) + tets(F, Y, XY, Z3)
         + tets(F, Y, YZ, Z3) + tets(F, Z, XZ, Z3) + tets(F, Z, YZ, Z3)) / (6 * n^2)
  where X = at(F, 1, 0, 0), Y = at(F, 0, 1, 0), Z = at(F, 0, 0, 1)
        XY = at(F, 1, 1, 0), XZ = at(F, 1, 0, 1), YZ = at(F, 0, 1, 1), Z3 = at(F, 1, 1, 1)

c(m, t) = cos(m * t)
sym(h, k, l)[i: 0..n-1, j: 0..n-1, q: 0..n-1] = (c(h,x[i]) c(k,x[j]) c(l,x[q]) + c(k,x[i]) c(l,x[j]) c(h,x[q]) + c(l,x[i]) c(h,x[j]) c(k,x[q])
   + c(h,x[i]) c(l,x[j]) c(k,x[q]) + c(k,x[i]) c(h,x[j]) c(l,x[q]) + c(l,x[i]) c(k,x[j]) c(h,x[q])) / 2
FP(a) = sym(1,0,0) + a[0] * sym(1,1,1) + a[1] * sym(2,1,0) + a[2] * sym(3,0,0) + a[3] * sym(2,2,1) + a[4] * sym(3,1,1)
schwarz = @[a: [5]] area(FP(a))
schwarz via lbfgs(200) start a: a0

picture[i: 0..n-1, j: 0..n-1] = FP(a)[i, j, 0]
```

</details>

### [dualcontour](files/dualcontour/README.md)

an isosurface as one argmin: every cell's vertex is the least-squares point of its crossing-edge tangent planes (dual contouring).  
Check: every vertex sits on the field's zero set, and the edge-degeneracy sliders are counted, not hidden.

*argmin surface: objective 14.0737 via lbfgs(300), converged, ||grad||_inf 2.0e-06  (1.64 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/dualcontour/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/dualcontour/dualcontour.png" width="440" alt="dualcontour, drawn by its sel example"></a> | <a href="files/dualcontour/README.md"><img src="files/dualcontour/dualcontour.png" width="440" alt="dualcontour, drawn by sel2metal"></a> |

```math
\min_{v}\ \sum_{\text{cells}}\sum_{e\,\in\,\text{hit edges}}\big(\nabla f(p_e)\cdot(v_c - p_e)\big)^2 + 10^{-3}\lVert v\rVert^2
```

<details><summary>the live-imported program (<code>dualcontour/dualcontour.sel</code>)</summary>

```sel
f(x, y, z) = max(max(max(abs(x), abs(y)), abs(z)) - 0.8, 0.95 - sqrt(x^2 + y^2 + z^2 + 1e-12))
n = 22
L = 1.13
ax[i: 0..n] = L * (2 * i / n - 1)
F[i: 0..n, j: 0..n, k: 0..n] = f(ax[i], ax[j], ax[k])
h = 2 * L / n
lo[i: 0..n-1] = L * (2 * i / n - 1)
fx(x, y, z) = '[x] f(x, y, z)
fy(x, y, z) = '[y] f(x, y, z)
fz(x, y, z) = '[z] f(x, y, z)
g(p) = [fx(p[0], p[1], p[2]), fy(p[0], p[1], p[2]), fz(p[0], p[1], p[2])]
S = [[0,0,0],[0,1,0],[0,0,1],[0,1,1],[0,0,0],[1,0,0],[0,0,1],[1,0,1],[0,0,0],[1,0,0],[0,1,0],[1,1,0]]
E3 = [[1,0,0],[1,0,0],[1,0,0],[1,0,0],[0,1,0],[0,1,0],[0,1,0],[0,1,0],[0,0,1],[0,0,1],[0,0,1],[0,0,1]]
a[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = F[i + S[e,0], j + S[e,1], k + S[e,2]]
b[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = F[i + S[e,0] + E3[e,0], j + S[e,1] + E3[e,1], k + S[e,2] + E3[e,2]]
hit = (a * b < 0) * 1.0
t = hit * a / select(hit > 0, a - b, 1)
P[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11, d: 0..2] = S[e,d] + t[i,j,k,e] * E3[e,d] - 0.5
W[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = g([lo[i] + h * (P[i,j,k,e,0] + 0.5), lo[j] + h * (P[i,j,k,e,1] + 0.5), lo[k] + h * (P[i,j,k,e,2] + 0.5)])
q[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = +[d: 0..2] W[i,j,k,e,d] * P[i,j,k,e,d]
surface = @[v: [n, n, n, 3]] sum(hit * (r - q)^2) + 0.001 * sum(v^2)
  where r[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = +[d: 0..2] W[i,j,k,e,d] * v[i,j,k,d]
surface via lbfgs(300)

picture[j: 0..n-1, i: 0..n-1] = max[k: 0..n-1] (select(sum(hit[i, j, k]) > 0, lo[k] + h * (v[i, j, k, 2] + 0.5), -L))
```

</details>

### [transport](files/transport/README.md)

entropic optimal transport by its concave dual: 4,000 duals against a 3.96-million-entry kernel in ~2 s.  
Check: matches a log-domain Sinkhorn fixed point entrywise.

*argmax plan: objective 0.157408 via lbfgs(2500), stationary, ||grad||_inf 1.2e-10  (0.45 s)*  
*benchmark `transport`: sel2metal **2.31 s** cold / **1.93 s** warm vs sel 2.82 s cold / 0.99 s warm (**1.22x** cold, **0.51x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/transport/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/transport/transport.png" width="440" alt="transport, drawn by its sel example"></a> | <a href="files/transport/README.md"><img src="files/transport/transport.png" width="440" alt="transport, drawn by sel2metal"></a> |

```math
\max_{f,\,g}\ f^{ \top}a+g^{ \top}b-\epsilon\sum_{i,j}a_i\,b_j\,e^{(f_i+g_j-c_{ij})/\epsilon},\qquad c_{ij}=\|X_i-Y_j\|^2\quad\text{(entropic optimal transport, dual)}
```

<details><summary>the live-imported program (<code>transport/transport.sel</code>)</summary>

```sel
cost[i, j] = ||X[i] - Y[j]||^2

plan = @+[f: [n], g: [m]] f . a + g . b
         - eps (+[i] +[j] a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps))
plan via lbfgs

P[i, j] = a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps)
ot      = +[i] +[j] P[i, j] cost[i, j]

halfway[i] = 0.5 X[i] + 0.5 (+[j] P[i, j] Y[j]) / (+[j] P[i, j])
picture[r: 0..80, c: 0..80] = +[i] a[i] exp(-((halfway[i, 0] - (c / 40 - 1))^2 + (halfway[i, 1] - (r / 40 - 1))^2) / 0.0008)
```

</details>

### [elastica](files/elastica/README.md)

Euler buckling as a constrained selection: above &lambda;<sub>c</sub> = &pi;&sup2; the straight rod is a constrained saddle, and a cold start walks down to the buckled branch.  
Check: the exact elliptic pitchfork &radic;&lambda; = 2K(sin &theta;<sub>m</sub>/2), and the closed-form Jacobi profile to 2e-9.

*argmin elastica: objective 10.4616 via AL[newton(30)], stationary, ||grad||_inf 2.7e-15  (2.0 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/elastica/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/elastica/elastica.png" width="440" alt="elastica, drawn by its sel example"></a> | <a href="files/elastica/README.md"><img src="files/elastica/elastica.png" width="440" alt="elastica, drawn by sel2metal"></a> |

```math
\min_{\theta}\ \int_0^1\Big(\tfrac12\,\theta'(s)^2 + \lambda\cos\theta(s)\Big)\,ds\qquad \text{s.t.}\ \int_0^1 \sin\theta(s)\,ds = 0
```

<details><summary>the live-imported program (<code>elastica/elastica.sel</code>)</summary>

```sel
lam = 10.5

elastica = @[th: R -> R]
  int[s: 0.0..1.0] (0.5 * thp(s)^2 + lam * cos(th(s)))
  st int[s: 0.0..1.0] sin(th(s)) = 0.0
  where thp(s) = '[s] th(s)

elastica via newton disc th: cheb(20) quad 48

-- xaxis: arc length s
picture[i: 0..240] = th(i / 240)
picture_x[i: 0..240] = i / 240
```

</details>

### [catenoid](files/catenoid/README.md)

the soap film between two rings, swept across the Goldschmidt exchange to the existence limit; past it the witness refuses the aliased number and names the quadrature.  
Check: the closed-form area and profile to 1e-4, H<sub>c</sub> = 1.3255, H<sub>g</sub> = 1.0554.

*argmin catenoid: objective 5.9918 via lbfgs(600) >> newton(30), stationary, ||grad||_inf 2.1e-15  (91.9 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/catenoid/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/catenoid/catenoid.png" width="440" alt="catenoid, drawn by its sel example"></a> | <a href="files/catenoid/README.md"><img src="files/catenoid/catenoid.png" width="440" alt="catenoid, drawn by sel2metal"></a> |

```math
\min_{v}\ \int_{-1}^{1} 2\pi\,r\,\sqrt{(H/2)^2 + r'^2}\,dt,\qquad r = e^{-\mathrm{softplus}(v)\,(1-t^2)}
```

<details><summary>the live-imported program (<code>catenoid/catenoid.sel</code>)</summary>

```sel
H = 1.0

catenoid = @[v: R -> R]
  int[t: -1.0..1.0] (2.0 * pi * r(t) * sqrt((H / 2.0)^2 + rp(t)^2))
  where r(t)  = exp(-log(1.0 + exp(v(t))) * (1.0 - t^2))
        rp(t) = '[t] r(t)

catenoid via lbfgs(600) >> newton disc v: cheb(28) quad 64
```

</details>

### [heavyfilm](files/heavyfilm/README.md)

a soap film under gravity, loaded until no film can hang; SEL certifies k = 1.99 and refuses 2.00.  
Check: a closed-form catenary to 1e-10, and an independent triangulated film whose limit is 1.992.

*argmin film: objective 0.922297 via newton(30), stationary, ||grad||_inf 2.1e-17  (0.17 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/heavyfilm/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/heavyfilm/heavyfilm.png" width="440" alt="heavyfilm, drawn by its sel example"></a> | <a href="files/heavyfilm/README.md"><img src="files/heavyfilm/heavyfilm.png" width="440" alt="heavyfilm, drawn by sel2metal"></a> |

```math
\min_{v}\ \int_0^1\int_0^1 (1 + k\,u)\,\sqrt{1 + u_x^2 + u_y^2}\;dx\,dy,\qquad u = x(1-x)\,y(1-y)\,v(x,y)
```

<details><summary>the live-imported program (<code>heavyfilm/heavyfilm.sel</code>)</summary>

```sel
k = 1.5
g(x, y) = 0

film = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] (1 + k u(x, y)) sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
film via newton disc v: cheb(12, 12)
```

</details>

### [arbitrage](files/arbitrage/README.md)

free money in a table of currency quotes, or the fair prices that prove there is none.  
Check: the two selections meet, scipy's linear program agrees, and every round trip is multiplied out in exact fractions.

*max trade: objective 0.00399736 via AL[lbfgs(2500)], stationary, ||grad||_inf 3.9e-16  (1.1 ms)*  
*benchmark `arbitrage`: sel2metal **19.0 ms** cold / **1.1 ms** warm vs sel 2.72 s cold / 0.30 s warm (**143.00x** cold, **256.90x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/arbitrage/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/arbitrage/arbitrage.png" width="440" alt="arbitrage, drawn by its sel example"></a> | <a href="files/arbitrage/README.md"><img src="files/arbitrage/arbitrage.png" width="440" alt="arbitrage, drawn by sel2metal"></a> |

```math
\max_{0\le x\le 1}\ \sum_{ij}(G_{ij}-1)\,x_{ij}\ \ \text{s.t.}\ \ \sum_i G_{ij}x_{ij}\ge\sum_i x_{ji}\qquad=\qquad\min_{p\ge 1}\ \sum_{ij}\big(G_{ij}\,p_j-p_i\big)_+
```

<details><summary>the live-imported program (<code>arbitrage/arbitrage.sel</code>)</summary>

```sel
Q = [[1.0,        0.908909,   0.787165,  149.194],
     [1.09978,    1.0,        0.870037,  164.081],
     [1.26962,    1.14823,    1.0,       189.42],
     [0.00669732, 0.00608725, 0.0052719, 1.0]]

worth = [1, 1.10, 1.27, 0.0067]
G[i, j] = (1 - (i = j)) Q[i, j] worth[j] / worth[i]

o = [1, 1, 1, 1]
trade = ^[x: [4, 4]] +[i, j] (G[i, j] - 1) x[i, j]
  st o (G * x) - x o >= 0, x >= 0, x <= 1
trade via lbfgs

fair = @[p: [4], s: [4, 4]] +[i, j] s[i, j]
  st s >= gap, s >= 0, p >= 1
  where gap[i, j] = G[i, j] p[j] - p[i]
fair via lbfgs
```

</details>

### [allencahn](files/allencahn/README.md)

two phases forced to meet: the bridge is certified positive-definite, and the bare double well's u = 0 saddle is refused by name.  
Check: the conjugate program agrees to 1e-12, and the wall matches the 1D tanh profile within 10%.

*argmin ac: objective 0.495513 via lbfgs(200) >> newton(30), stationary, ||grad||_inf 1.7e-16  (61.8 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/allencahn/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/allencahn/allencahn.png" width="440" alt="allencahn, drawn by its sel example"></a> | <a href="files/allencahn/README.md"><img src="files/allencahn/allencahn.png" width="440" alt="allencahn, drawn by sel2metal"></a> |

```math
\min_{v}\ \int_{-1}^{1}\int_{-1}^{1}\Big(\tfrac{\varepsilon^2}{2}|\nabla u|^2 + \tfrac14\,(u^2-1)^2\Big)\,dx\,dy,\qquad u = (x^2{-}y^2) + (1{-}x^2)(1{-}y^2)\,v
```

<details><summary>the live-imported program (<code>allencahn/allencahn.sel</code>)</summary>

```sel
eps = 0.14

ac = @[v: (R, R) -> R]
  int[x: -1..1, y: -1..1] (
    0.5 * eps^2 * (dx(u)(x, y)^2 + dy(u)(x, y)^2)
    + 0.25 * (u(x, y)^2 - 1.0)^2
  )
  where u(x, y) = (x^2 - y^2) + (1.0 - x^2) * (1.0 - y^2) * v(x, y)

ac via lbfgs(500) >> newton disc v: cheb(18, 18) quad 28

well = @[u: (R, R) -> R]
  int[x: -1..1, y: -1..1] (
    0.5 * eps^2 * (dx(u)(x, y)^2 + dy(u)(x, y)^2)
    + 0.25 * (u(x, y)^2 - 1.0)^2
  )

well via lbfgs(400) seeds 3 disc u: cheb(16, 16) quad 24
```

</details>

### [routes](files/routes/README.md)

homotopy classes as starts: one functional, four seeded selections, three stable routes.  
Check: an independent descent gains less than 6e-3 on each survivor, and the unstable class's escape is pinned, not narrated.

*argmin weave_nsn: objective 1.33568 via lbfgs(160) >> newton(30), stationary, ||grad||_inf 4.4e-16  (30.1 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/routes/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/routes/routes.png" width="440" alt="routes, drawn by its sel example"></a> | <a href="files/routes/README.md"><img src="files/routes/routes.png" width="440" alt="routes, drawn by sel2metal"></a> |

```math
\min_{h}\ \int_0^1\big(w_\ell + V(x, y(x))\big)\sqrt{1 + y'(x)^2}\,dx,\qquad y = (\text{seed}(x) + h(x))\,x(1-x)
```

<details><summary>the live-imported program (<code>routes/routes.sel</code>)</summary>

```sel
wl = 0.35

V(x, y) = 2.6 * exp(-((x - 0.28)^2 + (y - 0.08)^2) / 0.018)
        + 2.8 * exp(-((x - 0.56)^2 + (y + 0.10)^2) / 0.020)
        + 2.3 * exp(-((x - 0.80)^2 + (y - 0.04)^2) / 0.016)

north = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (2.2 + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
north via lbfgs(400) >> newton disc h: cheb(28) quad 240

south = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (0.0 - 2.0 + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
south via lbfgs(400) >> newton disc h: cheb(28) quad 240

weave_nsn = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (2.6 * sin(3.0 * pi * x) + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
weave_nsn via lbfgs(400) >> newton disc h: cheb(28) quad 240

weave_sns = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (0.0 - 2.4 * sin(3.0 * pi * x) + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
weave_sns via lbfgs(400) >> newton disc h: cheb(28) quad 240
```

</details>

### [geodesic](files/geodesic/README.md)

the metric tensor is the program: a fan of 24 geodesics as one selection; swap one line and the same fan does hyperbolic geometry.  
Check: scipy's geodesic-ODE solve to 3e-5, and the half-plane's exact circles.

*argmin geo: objective 7.11101 via AL[lbfgs(220)], stationary, ||grad||_inf 1.9e-08, violation 2.9e-10  (0.60 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/geodesic/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/geodesic/geodesic.png" width="440" alt="geodesic, drawn by its sel example"></a> | <a href="files/geodesic/README.md"><img src="files/geodesic/geodesic.png" width="440" alt="geodesic, drawn by sel2metal"></a> |

```math
\min_{p}\ \sum_{k,t}v_{k,t}^{ \top}\,g(\bar p_{k,t})\,v_{k,t},\qquad v_{k,t}=p_{k,t+1}-p_{k,t},\quad g=I+\nabla h\,\nabla h^{ \top}\ \ \text{(the metric of the surface }z=h(x,y)\text{)}
```

<details><summary>the live-imported program (<code>geodesic/bump.sel</code>)</summary>

```sel
K   = 24
T   = 128
T1  = T + 1
amp = 0.55
s   = 0.45
ys[k: 0..K-1] = -1.05 + 2.1 * k / (K - 1)
Pa[k: 0..K-1, a: 0..1] = select(a < 0.5, 0 - 1.6, ys[k])
Pb[k: 0..K-1, a: 0..1] = select(a < 0.5, 1.6, ys[k])
p0[k: 0..K-1, t: 0..T, a: 0..1] = Pa[k, a] + (Pb[k, a] - Pa[k, a]) * t / T

h(x, y) = amp exp(-(x^2 + y^2) / (2 s^2))
hx = dx(h)
hy = dy(h)

geo = @[p: [K, T1, 2]] +[k] +[t] +[a] +[b] g(mid[k, t])[a, b] v[k, t, a] v[k, t, b]
  st p[k, 0, a] = Pa[k, a], p[k, T, a] = Pb[k, a]
  where mid[k, t] = (p[k, t] + p[k, t+1]) / 2
        v[k, t] = p[k, t+1] - p[k, t]
        g(u) = [[1 + hx(u[0], u[1])^2, hx(u[0], u[1]) hy(u[0], u[1])],
                [hx(u[0], u[1]) hy(u[0], u[1]), 1 + hy(u[0], u[1])^2]]
geo via lbfgs start p: p0
```

</details>

### [paths](files/paths/README.md)

pathfinding as a selection: the cost-to-goal field is one argmax (the LP dual of shortest path), and A*, Dijkstra and a Bellman recurrence are fast ways of reaching it.  
Check: the recurrence, Dijkstra, scipy's LP solver and A* all agree to 0.0; the argmax lands 5e-5 away.

*argmax field: objective 62.0168 via AL[lbfgs(2500)], stationary, ||grad||_inf 7.1e-08, violation 5.0e-09  (3.32 s)*  
*benchmark `paths-lp`: sel2metal **3.43 s** cold / **3.39 s** warm vs sel 5.69 s cold / 4.62 s warm (**1.66x** cold, **1.36x** warm)*  
*benchmark `paths-bellman`: sel2metal **19.2 ms** cold / **1.3 ms** warm vs sel 1.06 s cold / 51.9 ms warm (**55.24x** cold, **40.24x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/paths/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/paths/paths.png" width="440" alt="paths, drawn by its sel example"></a> | <a href="files/paths/README.md"><img src="files/paths/paths.png" width="440" alt="paths, drawn by sel2metal"></a> |

```math
V_k=\min\big(V_{k-1},\ c+\min_{\mathrm{nbrs}}V_{k-1}\big)\qquad\qquad\max_{v}\ \bar v\quad\text{s.t.}\quad v_i-v_j\le c\ \ (j\sim i)
```

<details><summary>the live-imported program (<code>paths/paths.sel</code>)</summary>

```sel
near(W)[i: 0..n-1, j: 0..n-1] =
  min(min(W[max(i - 1, 0), j], W[min(i + 1, n - 1), j]),
      min(W[i, max(j - 1, 0)], W[i, min(j + 1, n - 1)]))
V[k: 0..K] = min(V[k-1], c + near(V[k-1]))
V[0] = V0
bell = V[K]

up(W)[i: 0..n-1, j: 0..n-1] = W[max(i - 1, 0), j]
dn(W)[i: 0..n-1, j: 0..n-1] = W[min(i + 1, n - 1), j]
lf(W)[i: 0..n-1, j: 0..n-1] = W[i, max(j - 1, 0)]
rt(W)[i: 0..n-1, j: 0..n-1] = W[i, min(j + 1, n - 1)]
field = @+[u: [n, n]] mean(v)
  st v - up(v) <= c, v - dn(v) <= c, v - lf(v) <= c, v - rt(v) <= c
  where v = u * M

field via lbfgs
```

</details>

### [tsp](files/tsp/README.md)

the travelling salesman by annealed elastic net: a continuous relaxation of a combinatorial problem, warm-started through 25 shrinking temperatures.  
Check: 0.4% from 2-opt's best of 20 on 40 cities; against brute force on ten 8-city instances it finds 4 exact optima and misses by up to 20% — the relaxation is not exact, and the captions say so.

*argmin net: objective -1.3594 via lbfgs(2500), stationary, ||grad||_inf 3.7e-12  (38.7 ms)*  
*benchmark `tsp`: sel2metal **0.44 s** cold / **0.42 s** warm vs sel 9.98 s cold / 8.79 s warm (**22.59x** cold, **20.87x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/tsp/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/tsp/tsp.png" width="440" alt="tsp, drawn by its sel example"></a> | <a href="files/tsp/README.md"><img src="files/tsp/tsp.png" width="440" alt="tsp, drawn by sel2metal"></a> |

```math
\min_{y}\ \beta\,\overline{\|y_{j+1}-y_j\|^2}-\alpha\,\overline{\mathrm{lse}_j\big(-\|C_i-y_j\|^2/2\kappa^2\big)}\qquad\text{(an elastic net pulled onto the cities)}
```

<details><summary>the live-imported program (<code>tsp/tsp.sel</code>)</summary>

```sel
n = 40
M = 100
k = 0.05
a = 1.0
b = 2.0
frac(s) = s - floor(s)
C[i: 0..n-1, j: 0..1] = frac(sin(12.9898 * i + 78.233 * j + 1.0) * 43758.5453)
cx = mean(C[:, 0])
cy = mean(C[:, 1])
y0[j: 0..M-1, d: 0..1] = select(d < 0.5, cx + 0.1 * cos(2 * pi * j / M),
                                cy + 0.1 * sin(2 * pi * j / M))

net = @[y: [M, 2]] b * mean(seg) - a * mean(att)
  where D[i: 0..n-1, j: 0..M-1] = (C[i, 0] - y[j, 0])^2 + (C[i, 1] - y[j, 1])^2
        att[i: 0..n-1] = logsumexp(-D[i, :] / (2 k^2))
        seg[j: 0..M-1] = (y[mod(j + 1, M), 0] - y[j, 0])^2 + (y[mod(j + 1, M), 1] - y[j, 1])^2
net via lbfgs start y: y0
```

</details>

### [curves](files/curves/README.md)

three variational classics, each one argmin over a function unknown.  
Check: the chain matches the catenary to 1e-8, the bead rides the exact cycloid.

*argmin time: objective 0.530884 via newton(30), stationary, ||grad||_inf 1.5e-16  (2.1 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/curves/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/curves/curves.png" width="440" alt="curves, drawn by its sel example"></a> | <a href="files/curves/README.md"><img src="files/curves/curves.png" width="440" alt="curves, drawn by sel2metal"></a> |

```math
\min_{y}\ \int_0^1\sqrt{\frac{1+y'^2}{2\,g\,y}}\,dx\qquad\text{(the brachistochrone: fastest descent)}
```

```math
\min_{y}\ \int_0^1 y\,\sqrt{1+y'^2}\,dx\quad\text{s.t.}\quad\int_0^1\sqrt{1+y'^2}\,dx=L\qquad\text{(the hanging chain)}
```

```math
\min_{y\ge 0}\ \int_0^1 n(y)\,\sqrt{1+y'^2}\,dx,\qquad n(h)=e^{\kappa h}\qquad\text{(Fermat: light through a graded medium)}
```

<details><summary>the live-imported program (<code>curves/brachistochrone.sel</code>)</summary>

```sel
g     = 9.81
y0    = 0.02
depth = 0.3

time = @[v: R -> R] int[x: 0..1] sqrt((1 + yp(x)^2) / (2 * g * y(x)))
  where y(x)  = y0 * (1 - x) + depth * x + x * (1 - x) * v(x)
        yp(x) = (depth - y0) + (1 - 2 * x) * v(x) + x * (1 - x) * v'(x)
time via newton disc v: cheb(12) quad 64
```

</details>

### [nosecone](files/nosecone/README.md)

the oldest problem in the calculus of variations, with the famous flat-nose shoulder solved as a scalar unknown so the kink is a domain edge, not a feature a polynomial must bend around.  
Check: drag 0.239558 matches scipy quadrature on Newton's exact parametric curve to 1e-4, the flat-nose radius lands on r0 = 0.2037, the profile hugs the exact curve within 2.4e-6, and the 45° shoulder slope emerges rather than being imposed.

*argmin cone: objective 0.239558 via lbfgs(800) >> newton(30), stationary, ||grad||_inf 2.5e-16  (27.3 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/nosecone/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/nosecone/nosecone.png" width="440" alt="nosecone, drawn by its sel example"></a> | <a href="files/nosecone/README.md"><img src="files/nosecone/nosecone.png" width="440" alt="nosecone, drawn by sel2metal"></a> |

```math
\min_{y,\,r_0}\ r_0^2+\int_0^1\frac{2\,r(s)\,(1-r_0)}{1+\big(y'(s)/(1-r_0)\big)^2}\,ds,\qquad r(s)=r_0+(1-r_0)\,s\quad\text{(Newton's least-resistance nose)}
```

<details><summary>the live-imported program (<code>nosecone/nosecone.sel</code>)</summary>

```sel
H = 1.5

cone = @[q: R -> R, c: R]
  r0^2 + int[s: 0.0..1.0]
    2.0 * (r0 + (1.0 - r0) * s) * (1.0 - r0) / (1.0 + (yp(s) / (1.0 - r0))^2)
  where r0    = 0.5 * (1.0 + tanh(c))
        y(s)  = H * (1.0 - s) + s * (1.0 - s) * q(s)
        yp(s) = '[s] y(s)

cone via lbfgs(800) >> newton disc q: cheb(64) quad 200
```

</details>

### [swarm](files/swarm/README.md)

24 agents crossing a ring under 15,732 pairwise separation constraints; the crossing becomes a vortex.  
Check: the closest pair rides exactly on dmin, and scipy's SLSQP agrees to nine digits on a small instance.

*argmin traj: objective 0.131107 via AL[lbfgs(420)], stationary, ||grad||_inf 3.4e-07, violation 5.8e-08  (22.4 s)*  
*benchmark `swarm`: sel2metal **0.20 s** cold / **0.18 s** warm vs sel 9.97 s cold / 1.86 s warm (**49.59x** cold, **10.54x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/swarm/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/swarm/swarm.png" width="440" alt="swarm, drawn by its sel example"></a> | <a href="files/swarm/README.md"><img src="files/swarm/swarm.png" width="440" alt="swarm, drawn by sel2metal"></a> |

```math
\min_{p}\ \tfrac1N\sum_{t,i}\Big(\|p_{t+1,i}-p_{t,i}\|^2+\lambda\,\|p_{t+1,i}-2p_{t,i}+p_{t-1,i}\|^2\Big)\ \ \text{s.t.}\ \ p_0=P_0,\ p_T=P_1,\ \|p_{t,i}-p_{t,j}\|^2\ge d_{\min}^2
```

<details><summary>the live-imported program (<code>swarm/swarm.sel</code>)</summary>

```sel
traj = @[p: [T1, N, 2]] ((+[t] +[i] +[d] (p[t+1, i, d] - p[t, i, d])^2)
         + lam (+[t] +[i] +[d] (p[t+1, i, d] - 2 p[t, i, d] + p[t-1, i, d])^2)) / N
  st p[0, i, d] = P0[i, d],
     p[T, i, d] = P1[i, d],
     +[d] (p[t, i, d] - p[t, j, d])^2 >= dmin2[i, j]
```

</details>

## Finance and stochastics

### [merton](files/merton/README.md)

one stochastic control problem solved in path space, by the HJB equation, and in closed form.  
Check: the verification theorem says the three must agree, and they do.

*argmin hjb: objective 6.78477e-06 via adam(lr=0.008, steps=2500) >> lbfgs(200) >> newton(30), converged, ||grad||_inf 0.012  (1.03 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/merton/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/merton/merton.png" width="440" alt="merton, drawn by its sel example"></a> | <a href="files/merton/README.md"><img src="files/merton/merton.png" width="440" alt="merton, drawn by sel2metal"></a> |

```math
\min_{h,p,q}\ \int_0^1\int_{-0.7}^{0.7}\Big(R_{\mathrm{HJB}}^2 + R_{\mathrm{FOC}}^2 + R_{\mathrm{env}}^2\Big)\,dx\,dt \;+\; 10\int_{-0.7}^{0.7}\big(h(1,x) - e^{-\rho}\big)^2\,dx
```

<details><summary>the live-imported program (<code>merton/hjb.sel</code>)</summary>

```sel
mu  = 0.08
r   = 0.02
sig = 0.3
rho = 0.05

hjb = @[h: (R, R) -> R, pc: (R, R) -> R, qc: (R, R) -> R]
    (int[t: 0..1, x: -0.7..0.7]
        ( (-ht(t, x) + (r + pc(t, x) (mu - r) - exp(qc(t, x))) g(t, x)
           + 0.5 sig^2 pc(t, x)^2 d2(t, x) - exp(-rho t - qc(t, x)))^2
        + ((mu - r) g(t, x) + pc(t, x) sig^2 d2(t, x))^2
        + (g(t, x) - exp(-rho t - 2 qc(t, x)))^2 ))
    + 10 int[x: -0.7..0.7] (h(1, x) - exp(-rho))^2
  where ht(t, x)  = '[t] h(t, x),
        hx(t, x)  = '[x] h(t, x),
        hxx(t, x) = '[x] hx(t, x),
        g(t, x)   = h(t, x) - hx(t, x),
        d2(t, x)  = -2 h(t, x) + 3 hx(t, x) - hxx(t, x)
hjb via adam(0.003, 20000) disc h: cheb(6, 6) disc pc: cheb(4, 4) disc qc: cheb(6, 6) quad 20

-- xaxis: time t
picture[i: 0..240] = exp(qc(i / 240, 0.0))
picture_x[i: 0..240] = i / 240
```

</details>

### [wiener](files/wiener/README.md)

selections under a Wiener process: a variance-optimal hedge rediscovers Black–Scholes from sampled paths alone.  
Check: the Kelly bet lands on Merton's closed form, and the learned delta matches Black–Scholes.

*argmin hedge: objective 2.18696e-04 via lbfgs(180), converged, ||grad||_inf 3.4e-05  (1.26 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/wiener/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/wiener/wiener.png" width="440" alt="wiener, drawn by its sel example"></a> | <a href="files/wiener/README.md"><img src="files/wiener/wiener.png" width="440" alt="wiener, drawn by sel2metal"></a> |

```math
\min_{h,\,c}\ \mathbb E\Big[\big((S_T-K)^+-\,c-\textstyle\sum_t h(t,S_t)\,(S_{t+1}-S_t)\big)^2\Big],\qquad S_{t+1}=S_t\,(1+\sigma\sqrt{\Delta t}\,z_t)
```

<details><summary>the live-imported program (<code>wiener/hedge.sel</code>)</summary>

```sel
T  = 32
zs[t: 0..T-1] = 0

dt  = 1 / T
sig = 0.2
K   = 1

hedge = @[h: (R, R) -> R, c: R] E[z ~ N(zs, 1)]
          (max(S[T] - K, 0) - c - +[t: 0..T-1] h(t * dt, m(S[t])) * (S[t+1] - S[t]))^2
  where S[t: 0..T] = S[t-1] * (1 + sig * sqrt(dt) * z[t-1]),
        S[0] = 1,
        m(s) = (log(s) + 1) / 2
hedge via adam(0.05, 1500) >> lbfgs >> adam(0.001, 200) disc h: cheb(8, 8) samples 2048

-- xaxis: spot price, halfway to expiry
picture[i: 0..120] = h(0.5, (log(0.8 + 0.4 * i / 120) + 1) / 2)
picture_x[i: 0..120] = 0.8 + 0.4 * i / 120
```

</details>

### [frontier](files/frontier/README.md)

Markowitz portfolio selection: the frontier traced by one sweep of constrained argmins.  
Check: every portfolio matches its closed form (KKT, two-fund, tangency), and the long-only mandate matches scipy.

*argmin long: objective 0.0167992 via AL[lbfgs(2500)], stationary, ||grad||_inf 1.1e-13, violation 3.4e-10  (0.96 ms)*  
*benchmark `frontier`: sel2metal **37.3 ms** cold / **18.2 ms** warm vs sel 4.43 s cold / 2.06 s warm (**118.70x** cold, **113.60x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/frontier/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/frontier/frontier.png" width="440" alt="frontier, drawn by its sel example"></a> | <a href="files/frontier/README.md"><img src="files/frontier/frontier.png" width="440" alt="frontier, drawn by sel2metal"></a> |

```math
\min_{w}\ w^{ \top}\Sigma\,w\quad\text{s.t.}\quad\textstyle\sum_i w_i=1,\ \ w^{ \top}\mu=r_t\qquad\qquad\max_{w}\ \frac{w^{ \top}\mu-r_f}{\sqrt{w^{ \top}\Sigma\,w}}\quad\text{s.t.}\quad\textstyle\sum_i w_i=1
```

<details><summary>the live-imported program (<code>frontier/frontier.sel</code>)</summary>

```sel
port = @[w: [N]] w . (S w)
  st +[i] w[i] = 1, w . mu = rt
port via lbfgs

long = @[w: [N] >= 0] w . (S w)
  st +[i] w[i] = 1, w . mu = rt
long via lbfgs

sharpe = @+[w: [N]] (w . mu - rf) / sqrt(w . (S w))
  st +[i] w[i] = 1
sharpe via lbfgs
```

</details>

## Learning

### [kan](files/kan/README.md)

a 27-parameter Kolmogorov–Arnold network recovers every part of exp(sin(pi x) + y²) as a readable curve.  
Check: a sel-free forward pass generalises to 2e-6, and each learned edge matches its formula part with R² > 0.99.

*argmin kan: objective 1.35410e-05 via lbfgs(700), converged, ||grad||_inf 0.0014  (0.14 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/kan/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/kan/kan.png" width="440" alt="kan, drawn by its sel example"></a> | <a href="files/kan/README.md"><img src="files/kan/kan.png" width="440" alt="kan, drawn by sel2metal"></a> |

```math
\min_{A,B}\ \frac{1}{600}\sum_r\big(\mathrm{net}(A,B,X_r) - y_r\big)^2 + 10^{-9}\big(\lVert A\rVert^2+\lVert B\rVert^2\big),\qquad \mathrm{net} = \ell_B\circ\ell_A,\ \ \ell_C(x)_o = \textstyle\sum_{i,m} C_{oim}\,T_m(\tanh x_i)
```

<details><summary>the live-imported program (<code>kan/kan.sel</code>)</summary>

```sel
cheb(m, s) = cos(m * acos1(s))
acos1(s) = atan2(sqrt(max(1 - s^2, 1e-12)), s)
layer(C, x)[b, o] = C[o, i, m] * T[b, i, m]
  where T[b: 0..len(x)-1, i: 0..len(C[0])-1, m: 0..len(C[0,0])-1] = cheb(m, tanh(x[b, i]))

K = 9
X[r: 0..599, i: 0..1] = 2 * frac(sin(12.9898 * r + 78.233 * i + 1) * 43758.5453) - 1
frac(s) = s - floor(s)
y[r: 0..599] = exp(sin(pi * X[r, 0]) + X[r, 1]^2)
net(A, B, x) = layer(B, layer(A, x))[:, 0]
A0[o: 0..0, i: 0..1, m: 0..K-1] = 0.3 * cos(2 * m + 3 * i + 1) / (1 + m)
B0[o: 0..0, i: 0..0, m: 0..K-1] = 0.3 * cos(3 * m + 1) / (1 + m)
kan = @[A: [1, 2, K], B: [1, 1, K]] mean((net(A, B, X) - y)^2) + 1e-9 * (sum(A^2) + sum(B^2))
kan via lbfgs(8000) start A: A0, B: B0

-- xaxis: x
picture[i: 0..240] = +[m: 0..K-1] A[0, 0, m] cheb(m, tanh(i / 120 - 1))
picture_x[i: 0..240] = i / 120 - 1
```

</details>

### [diffusion](files/diffusion/README.md)

class-conditional DDPM from a 10-line residual MLP, trained twice: 8×8 pixels, and 32×32 images carried by 64 DCT coefficients.  
Check: 32/32 samples drawn from pure noise classify as the class they were conditioned on, in both spaces.

*argmin fit: objective 0.111976 via adam(lr=0.003, steps=1800), converged, ||grad||_inf 0.0078  (1.99 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/diffusion/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/diffusion/diffusion.png" width="440" alt="diffusion, drawn by its sel example"></a> | <a href="files/diffusion/README.md"><img src="files/diffusion/diffusion.png" width="440" alt="diffusion, drawn by sel2metal"></a> |

```math
\min_{\theta}\ \mathbb E_{(x_t,\,t),\,\varepsilon}\ \tfrac{1}{D}\big\|\varepsilon_\theta(x_t,t)-\varepsilon\big\|^2
```

<details><summary>the live-imported program (<code>diffusion/ddpm.sel</code>)</summary>

```sel
Xin : [N, Din]
Yeps : [N, Dout]
Dtr = data(Xin, Yeps)

lin(n, m) ? W[m, n], b[m] = \x. W x + b
res(d) ? W1[d, d], b1[d], W2[d, d], b2[d] = \x. x + W2 relu(W1 x + b1) + b2

net = lin(Din, 128) >> res(128) >> res(128) >> lin(128, Dout)

fit = @ E[(x, y) ~ Dtr] sum((net(x) - y)^2) / Dout
fit via adam(0.003, 2000) batch 128

beta[t: 0..40] = 0.0001 + 0.2499 * t / 39
left[t: 0..40] = left[t-1] * (1 - beta[t])
left[0] = 1 - beta[0]
told(Z, t)[c: 0..3] = concat(Z[c], [t / 39, sin(pi * t / 39), cos(pi * t / 39), sin(2 pi * t / 39), (c = 0) * 1.0, (c = 1) * 1.0, (c = 2) * 1.0, (c = 3) * 1.0])
guess(Z, t)[c: 0..3] = net(told(Z, t)[c])
back(Z, e, t) = sqrt(left[t-1] / left[t]) * (Z - sqrt(1 - left[t]) * e) + sqrt(1 - left[t-1]) * e
sprite[k: 0..39] = back(sprite[k-1], guess(sprite[k-1], 40 - k), 40 - k)
sprite[0] = Yeps[0..3]
picture[r: 0..15, q: 0..15] = sprite[39, 2 * floor((15 - r) / 8) + floor(q / 8)][8 * mod(15 - r, 8) + mod(q, 8)]
```

</details>

### [stories](files/stories/README.md)

a transformer learns English in minutes: 1.4M parameters on TinyStories, trained as one argmin.  
Check: the solved model equals an independent numpy forward pass to 1e-12 and beats every n-gram yardstick.

*argmin fit: objective 3.04577 via adam(lr=0.004, steps=130), converged, ||grad||_inf 0.018  (28.0 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/stories/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/stories/stories.png" width="440" alt="stories, drawn by its sel example"></a> | <a href="files/stories/README.md"><img src="files/stories/stories.png" width="440" alt="stories, drawn by sel2metal"></a> |

```math
\min_{\theta}\ \mathbb E_{x}\ \tfrac1L\sum_t\mathrm{xent}\big(p_\theta(\cdot\mid x_{\le t}),\ x_{t+1}\big),\qquad\text{attention}=\mathrm{softmax}\Big(\tfrac{q\,k^{ \top}}{\sqrt{d_k}}+M\Big)v\ \ \text{with causal mask }M
```

<details><summary>the live-imported program (<code>stories/stories.sel</code>)</summary>

```sel
L   = 128
Dtr = windows(Str, L)
Dte = data(Xte, Yte)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P

attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 norm(x) + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\x. Wo norm(x))

block(dm) = attn(dm, 48, 4) >> ffn(dm, 4 dm)
net = embed(V, 192) >> posenc(L, 192) >> block(192) >> block(192) >> block(192) >> out(192, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 350) batch 64 measure 1024

loss = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>

### [modern](files/modern/README.md)

a modern Transformer block: tied embeddings, RoPE, grouped-query attention; one head locks onto exactly j = i−1 (the query itself carries the other half of the order-2 rule).  
Check: a numpy forward pass agrees to 1e-15, and the rotary scores come out Toeplitz.

*argmin fit: objective 0.4963 via adam(lr=0.013, steps=420), converged, ||grad||_inf 0.038  (2.11 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/modern/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/modern/modern.png" width="440" alt="modern, drawn by its sel example"></a> | <a href="files/modern/README.md"><img src="files/modern/modern.png" width="440" alt="modern, drawn by sel2metal"></a> |

```math
\min_{\Theta}\ \mathbb{E}_{(x,y)\sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(\mathrm{model}_\Theta(x),\,y\big)
```

<details><summary>the live-imported program (<code>modern/modern.sel</code>)</summary>

```sel
C   = text("markov2.txt")
V   = vocab(C)
L   = 12
DK  = 8
D   = windows(C, L)
Dtr = train(D, 0.9)
Dte = test(D, 0.9)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

freq = exp(-log(10000) linspace(0, (DK - 2) / DK, DK / 2))
theta[i, m] = pos[i] freq[m]
rc[i, m] = cos(theta[i, m])
rs[i, m] = sin(theta[i, m])

rms(x)  = x / sqrt(mean(x^2) + 1e-6)
silu(x) = x / (1 + exp(-x))

modern(v, dm, dk, ng, nr, dh) ? Em[v, dm], Wqa[ng, nr, dk/2, dm], Wqb[ng, nr, dk/2, dm], Wka[ng, dk/2, dm], Wkb[ng, dk/2, dm], Wv[ng, dk, dm], Wo[ng, nr, dm, dk], W1[dh, dm], W3[dh, dm], W2[dm, dh] = \x. o
  where e[i] = Em[x[i]],
        qa[g, r, i] = rc[i] * (Wqa[g, r] rms(e[i])) - rs[i] * (Wqb[g, r] rms(e[i])),
        qb[g, r, i] = rs[i] * (Wqa[g, r] rms(e[i])) + rc[i] * (Wqb[g, r] rms(e[i])),
        ka[g, j] = rc[j] * (Wka[g] rms(e[j])) - rs[j] * (Wkb[g] rms(e[j])),
        kb[g, j] = rs[j] * (Wka[g] rms(e[j])) + rc[j] * (Wkb[g] rms(e[j])),
        w[g, j] = Wv[g] rms(e[j]),
        a[i] = e[i] + +[g, r] Wo[g, r] E[j ~ %[j; sqrt(dk)] (M[i, j] - (qa[g, r, i] . ka[g, j] + qb[g, r, i] . kb[g, j]))] w[g, j],
        f[i] = a[i] + W2 (silu(W1 rms(a[i])) * (W3 rms(a[i]))),
        o[i] = Em rms(f[i])

net = modern(V, 16, DK, 2, 2, 32)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 500) batch 32

loss = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>

### [video](files/video/README.md)

next-frame prediction, the codec example's sequel: Horn and Schunck's 1981 optical-flow energy stated verbatim as a selection over two unknown fields, on a synthetic clip whose true motion is known exactly.  
Check: SEL matches an independent CG solve to 2.5e-4 px, the flow recovers the true pan to 0.13 px, prediction is worth 19 dB — and the accounting shows dense motion costing more than it saves, while block motion brings the clip to 35% of all-intra.

*argmin flow: objective 0.00294718 via lbfgs(2500), stationary, ||grad||_inf 6.5e-11  (5.83 s)*  
*benchmark `video`: sel2metal **28.5 s** cold / **28.3 s** warm vs sel 3.83 s cold / 2.96 s warm (**0.13x** cold, **0.10x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/video/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/video/video.png" width="440" alt="video, drawn by its sel example"></a> | <a href="files/video/README.md"><img src="files/video/video.png" width="440" alt="video, drawn by sel2metal"></a> |

```math
\min_{u,v}\ \overline{\big(I_x\,u+I_y\,v-I_t\big)^2}+\lambda\,\Big(\overline{|\nabla u|^2}+\overline{|\nabla v|^2}\Big)\qquad\text{(Horn--Schunck optical flow)}
```

<details><summary>the live-imported program (<code>video/video.sel</code>)</summary>

```sel
Ix : [n, n]
Iy : [n, n]
It : [n, n]

flow = @[u: [n, n], v: [n, n]]
         mean((Ix * u + Iy * v - It)^2)
         + lam * (mean(dr(u)^2) + mean(dc(u)^2) + mean(dr(v)^2) + mean(dc(v)^2))
  where dr(W)[i: 0..n-1, j: 0..n-1] = W[min(i + 1, n - 1), j] - W[i, j]
        dc(W)[i: 0..n-1, j: 0..n-1] = W[i, min(j + 1, n - 1)] - W[i, j]

flow via lbfgs

picture[i: 0..n-1, j: 0..n-1] = sqrt(u[n-1-i, j]^2 + v[n-1-i, j]^2)
```

</details>

### [circuit](files/circuit/README.md)

four steps into SPICE territory, each one selection: Maxwell's minimum-heat theorem for a resistor ladder, a diode bridge solved as a convex co-content argmin, the rectifier's whole .TRAN as a single function unknown, and a tunnel diode marking where bistability ends the variational story.  
Check: ladder == nodal solve == continued fraction (1e-10, heading for the golden-ratio conjugate); bridge |KCL| = 6e-11 with scipy's Newton pinned failing from a start the convex argmin shrugs off; rectifier vs stiff Radau 2.1e-3; both tunnel wells on the load line's roots.

*argmin tran: objective 0.00276425 via lbfgs(300) >> newton(30), stationary, ||grad||_inf 4.8e-13  (94.1 ms)*  
*benchmark `rectifier`: sel2metal **0.14 s** cold / **0.12 s** warm vs sel 3.35 s cold / 1.71 s warm (**23.36x** cold, **14.50x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/circuit/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/circuit/circuit.png" width="440" alt="circuit, drawn by its sel example"></a> | <a href="files/circuit/README.md"><img src="files/circuit/circuit.png" width="440" alt="circuit, drawn by sel2metal"></a> |

```math
\min_{v}\ \tfrac12\sum_e g_e\,(B^{\mathrm r}v+s^{\mathrm r})_e^2+\sum_d\Big(I_sV_T\big(e^{u_d/V_T}-1\big)-I_s\,u_d\Big),\qquad u=B^{\mathrm d}v+s^{\mathrm d}\quad\text{(the co-content; its stationarity is KCL)}
```

<details><summary>the live-imported program (<code>circuit/rectifier.sel</code>)</summary>

```sel
tran = @[h: R -> R]
  int[t: 0.0..T] (C * vp(t) - isat * (exp((vs(t) - v(t)) / vt) - 1) + v(t) / R)^2
  where v(t)  = t * h(t)
        vp(t) = '[t] v(t)
        vs(t) = Vm * sin(2 * pi * t)

tran via lbfgs(1200) >> newton disc h: cheb(128) quad 300
```

</details>

### [tline](files/tline/README.md)

the argmins hiding in the telegrapher's equations: the coax's Z0 as a ratio of two energy argmins (Dirichlet and its magnetostatic dual), the lossy line's steady state as one least-squares selection, single-stub matching walked on an actual Smith chart to its center, and broadband matching as a minimax selection pressed against Fano's integral limit.  
Check: C and L on the log closed forms (2.2e-9 / 6.7e-11) with LC = mu eps; Z_in on the tanh transformation and the standing wave on the two-wave form (2.2e-16 / 4.2e-16); the stub argmin on the Smith chart's own solution at |Gamma| = 6e-32; the minimax equal to 60-start Nelder-Mead (3.4e-9), above Fano's floor, within the integral budget.

*argmin line: objective 2.80622e-31 via AL[lbfgs(2500) >> newton(30)], stationary, ||grad||_inf 5.6e-15, violation 1.7e-16  (77.0 ms)*  
*benchmark `fano`: sel2metal **33.0 ms** cold / **5.6 ms** warm vs sel 1.38 s cold / 0.28 s warm (**41.72x** cold, **50.33x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/tline/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/tline/tline.png" width="440" alt="tline, drawn by its sel example"></a> | <a href="files/tline/README.md"><img src="files/tline/tline.png" width="440" alt="tline, drawn by sel2metal"></a> |

```math
\min_{f}\ \int_a^b\pi\,r\,f'(r)^2\,dr\quad\text{s.t.}\quad f(a)=1,\ f(b)=0\qquad\text{(the coax potential; }C\text{ and }L\text{ fall out of the minimum)}
```

<details><summary>the live-imported program (<code>tline/line.sel</code>)</summary>

```sel
line = @[vr: R -> R, vi: R -> R, ir: R -> R, ii: R -> R]
  int[z: 0..l] (
      (('[z] vr(z)) + R * ir(z) - om * L * ii(z))^2
    + (('[z] vi(z)) + R * ii(z) + om * L * ir(z))^2
    + (('[z] ir(z)) + G * vr(z) - om * C * vi(z))^2
    + (('[z] ii(z)) + G * vi(z) + om * C * vr(z))^2)
  st vr(0) = 1, vi(0) = 0,
     vr(l) = Rl * ir(l) - Xl * ii(l),
     vi(l) = Rl * ii(l) + Xl * ir(l)
line via lbfgs >> newton disc vr: cheb(24) disc vi: cheb(24) disc ir: cheb(24) disc ii: cheb(24) quad 64
```

</details>

### [overdrive](files/overdrive/README.md)

a Tube Screamer-style op-amp diode clipper, the whole cycle as one KCL least-squares selection with a periodicity constraint, rendered to a playable note (<a href="files/overdrive/overdrive.wav">overdrive.wav</a>).  
Check: the waveform matches scipy's integration of the same ODE to its periodic steady state (~2e-5), the clean gain lands on the RC closed form to 1%, THD climbs 9.4% → 17.9% with drive, and every even harmonic sits at the −100 dB floor.

*argmin overdrive: objective 1.44467e-12 via AL[lbfgs(250) >> newton(30)], stationary, ||grad||_inf 3.6e-15, violation 5.6e-16  (0.13 s)*  
*benchmark `overdrive`: sel2metal **0.50 s** cold / **0.48 s** warm vs sel 10.0 s cold / 7.93 s warm (**20.20x** cold, **16.65x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/overdrive/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/overdrive/overdrive.png" width="440" alt="overdrive, drawn by its sel example"></a> | <a href="files/overdrive/README.md"><img src="files/overdrive/overdrive.png" width="440" alt="overdrive, drawn by sel2metal"></a> |

```math
\min_{u}\ \int_0^1\Big(\tfrac{v_{\mathrm{in}}-v_-}{R_{\mathrm{in}}}+\tfrac{v_{\mathrm{out}}-v_-}{R_f}+i_D(v_{\mathrm{out}}-v_-)+C_f\tfrac{d}{dt}(v_{\mathrm{out}}-v_-)\Big)^2dt\ \ \text{s.t.}\ u(0)=u(1),\qquad v_-=\tfrac{u}{A},\ v_{\mathrm{out}}=-V_{\mathrm{rail}}\tanh\tfrac{u}{V_{\mathrm{rail}}}
```

<details><summary>the live-imported program (<code>overdrive/overdrive.sel</code>)</summary>

```sel
Vin   = 0.25
Rin   = 1.0
Rf    = 10.0
Cf    = 0.04
A     = 500.0
Vrail = 4.5
Is    = 1e-6
nVt   = 0.048

vin(t) = Vin * sin(2.0 * pi * t)
i_diode(vd) = 2.0 * Is * sinh(0.95 * tanh(vd / 0.95) / nVt)

overdrive = @[u: R -> R]
  int[t: 0.0..1.0] (
    (vin(t) - u(t) / A) / Rin
    + (vout(t) - u(t) / A) / Rf
    + i_diode(vout(t) - u(t) / A)
    + Cf * dvdf(t)
  )^2
  st u(0) = u(1)
  where vout(t) = -Vrail * tanh(u(t) / Vrail)
        vd(t)   = vout(t) - u(t) / A
        dvdf(t) = '[t] vd(t)

overdrive via lbfgs(600) >> newton disc u: cheb(128) quad 320
```

</details>

### [schmitt](files/schmitt/README.md)

a plain inverting gate and a Schmitt trigger on the same slow noisy ramp, both gate ODEs solved whole; the bistable trigger needs a staged solve, seeded with the memoryless gate's solution, to escape a wrong-switch-time local minimum.  
Check: both waveforms match scipy's integration within 0.05 V, the plain gate's transitions carry >1.5 V of excess travel vs <0.05 V for the trigger, and the trigger switches exactly at its own VT+ = 2.01 V and VT− = 1.29 V.

*argmin schmitt: objective 0.00614004 via lbfgs(220), converged, ||grad||_inf 3.2e-04  (28.8 ms)*  
*benchmark `schmitt`: sel2metal **3.80 s** cold / **0.63 s** warm vs sel 11.3 s cold / 9.72 s warm (**2.97x** cold, **15.40x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/schmitt/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/schmitt/schmitt.png" width="440" alt="schmitt, drawn by its sel example"></a> | <a href="files/schmitt/README.md"><img src="files/schmitt/schmitt.png" width="440" alt="schmitt, drawn by sel2metal"></a> |

```math
\min_{v}\ \int_0^1\big(\tau\,\dot v+v-V_{dd}\,\sigma(G\,(v_+-v_{\mathrm{in}}))\big)^2\,dt,\qquad v_+=(1-\beta)V_{\mathrm{ref}}+\beta v,\quad\sigma(x)=\tfrac12(1+\tanh x)
```

<details><summary>the live-imported program (<code>schmitt/schmitt.sel</code>)</summary>

```sel
Vdd    = 3.3
Vref   = 1.65
G      = 9.0
tau    = 0.014
beta_s = 0.22

ramp(t)  = 0.25 + 2.8 * (1.0 - sqrt((2.0 * t - 1.0)^2 + 0.004))
noise(t) = 0.14 * sin(2.0 * pi * 15.0 * t) + 0.09 * sin(2.0 * pi * 23.0 * t + 0.7)
vin(t)   = ramp(t) + noise(t)

gate_res(h, beta) =
  int[t: 0.0..1.0] (tau * vp(t) + v(t) - target(t))^2
  where v(t)      = Vdd + t * h(t)
        vp(t)     = '[t] v(t)
        vplus(t)  = (1.0 - beta) * Vref + beta * v(t)
        target(t) = Vdd * 0.5 * (1.0 + tanh(G * (vplus(t) - vin(t))))

plain   = @[h: R -> R] gate_res(h, 0.0)
schmitt = @[h: R -> R] gate_res(h, beta_s)

plain   via lbfgs(1500) >> newton disc h: cheb(256) quad 640
schmitt via lbfgs(1500) >> newton disc h: cheb(256) quad 640

-- xaxis: cycle t
picture[i: 0..600] = Vdd + i / 600 * plain(i / 600)
picture_x[i: 0..600] = i / 600
```

</details>

### [pll](files/pll/README.md)

a phase-locked loop twice over: the loop gains tuned by differentiating through the whole loop, lock-in included; then the textbook sin detector replaced by four free harmonics across 128 drifting loops, and the calculus bends them onto -p'/p, the optimal detector for the wrapped noise density -- a formula the program is never given.  
Check: an independent numpy re-simulation re-measures every reported objective to 1e-9, the tuned gains fall as the noise rises, the found detector never loses to sin held out on 30 fresh batches (+1.8% at noise 0.6, +6.6% at 1.0), and it correlates with the theory curve at r > 0.98 where the data constrains it.

*argmin tune: objective 0.0478232 via lbfgs(2500), stationary, ||grad||_inf 9.6e-15  (31.0 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/pll/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/pll/pll.png" width="440" alt="pll, drawn by its sel example"></a> | <a href="files/pll/README.md"><img src="files/pll/pll.png" width="440" alt="pll, drawn by sel2metal"></a> |

```math
\min_{c,\,q}\ \frac{1}{(T{+}1)M}\sum_{t,m}\big(1-\cos(\theta_{t,m}-\phi_{t,m})\big),\quad\phi_{t+1}=\phi_t+\omega_t+d_c(y_t-\phi_t),\ \omega_{t+1}=\omega_t+q\,d_c(y_t-\phi_t),\quad d_c(x)=\textstyle\sum_{k=1}^{4}c_k\sin kx
```

<details><summary>the live-imported program (<code>pll/pll.sel</code>)</summary>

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

### [lqr](files/lqr/README.md)

finite-horizon optimal control as one argmin: a double integrator driven to the origin, the trajectory defined by the recurrence so every candidate control sequence is dynamically feasible (single shooting), against the backward Riccati recursion run independently.  
Check: controls, trajectory and objective match dynamic programming to 8.7e-14 / 1.1e-14 / 2.8e-14; the strictly convex quadratic solves in newton's first step, Hessian certified positive definite.

*argmin lqr: objective 69.2179 via newton(30), stationary, ||grad||_inf 2.4e-14  (9.7 ms)*  
*benchmark `lqr`: sel2metal **34.9 ms** cold / **9.5 ms** warm vs sel 1.65 s cold / 0.40 s warm (**47.16x** cold, **42.65x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/lqr/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/lqr/lqr.png" width="440" alt="lqr, drawn by its sel example"></a> | <a href="files/lqr/README.md"><img src="files/lqr/lqr.png" width="440" alt="lqr, drawn by sel2metal"></a> |

```math
\min_{u}\ \sum_{t=0}^{H-1}\big(x_{t+1}^{ \top}Q\,x_{t+1}+u_t^{ \top}R\,u_t\big)+x_H^{ \top}Q_f\,x_H\quad\text{s.t.}\quad x_{t+1}=A\,x_t+B\,u_t,\ x_0\ \text{given}
```

<details><summary>the live-imported program (<code>lqr/lqr.sel</code>)</summary>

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

### [bec](files/bec/README.md)

a rotating Bose-Einstein condensate: the Gross-Pitaevskii energy over a complex order parameter, with a continuum norm constraint: the seed places eight quantised vortices — one central, seven in a ring — and the minimiser relaxes them; no lower state was found from ten independent layouts.  
Check: the norm and energy re-measured by trapezoid rule, the walls carry no density (the check that catches a truncating box), and the phase circulation around every core is +1.0000 exactly.

*argmin bec: objective 2.62633 via AL[lbfgs(360)], converged, ||grad||_inf 0.36, violation 3.3e-11  (28.9 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/bec/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/bec/bec.png" width="440" alt="bec, drawn by its sel example"></a> | <a href="files/bec/README.md"><img src="files/bec/bec.png" width="440" alt="bec, drawn by sel2metal"></a> |

```math
\min_{\psi=u+iv}\ \int_{[-6,6]^2}\Big(\tfrac12|\nabla\psi|^2+\tfrac12 r^2|\psi|^2+\tfrac{g}{2}|\psi|^4-\Omega\,\mathrm{Re}\,\psi^{*}L_z\psi\Big)\,dA\quad\text{s.t.}\quad\int|\psi|^2=1,\qquad L_z=-i(x\,\partial_y-y\,\partial_x)
```

<details><summary>the live-imported program (<code>bec/bec.sel</code>)</summary>

```sel
omega = 0.88
g = 80.0

bec = @[u: (R, R) -> R, v: (R, R) -> R]
  int[x: -6..6, y: -6..6] (
    0.5 * (dx(u)(x, y)^2 + dy(u)(x, y)^2 + dx(v)(x, y)^2 + dy(v)(x, y)^2)
    + 0.5 * (x^2 + y^2) * (u(x, y)^2 + v(x, y)^2)
    + 0.5 * g * (u(x, y)^2 + v(x, y)^2)^2
    - omega * (u(x, y) * (x * dy(v)(x, y) - y * dx(v)(x, y))
               - v(x, y) * (x * dy(u)(x, y) - y * dx(u)(x, y)))
  )
  st int[x: -6..6, y: -6..6] (u(x, y)^2 + v(x, y)^2) = 1

re2(x, y) = x^2 - y^2
im2(x, y) = 2 x y
re4(x, y) = re2(x, y)^2 - im2(x, y)^2
im4(x, y) = 2 re2(x, y) im2(x, y)
re8(x, y) = re4(x, y)^2 - im4(x, y)^2
im8(x, y) = 2 re4(x, y) im4(x, y)
env(x, y) = 0.001 exp(-(x^2 + y^2) / 4)
su(x, y) = env(x, y) (re8(x, y) - 2.3^7 x)
sv(x, y) = env(x, y) (im8(x, y) - 2.3^7 y)

bec via lbfgs >> lbfgs >> lbfgs disc u: cheb(34, 34), v: cheb(34, 34) quad 50
  start u: su, v: sv

picture[i: 0..120, j: 0..120] = u(xi, yj)^2 + v(xi, yj)^2
  where xi = -6 + 12 i / 120, yj = -6 + 12 j / 120
```

</details>

### [codec](files/codec/README.md)

a VAE trained on one image's own 32x32 patches, shipped decoder and all: the four-line ELBO uses the runtime's reparameterised draws and closed-form KL.  
Check: the shipped numpy decoder matches SEL's forward pass to 2e-15, and the VAE beats PCA at the same bit budget by 1.0 dB — while the README's accounting keeps the losses: JPEG wins at every size tried, PCA wins on smooth photographic content, and bit allocation wins nothing because the KL already whitened the latents.

*argmin elbo: objective 996.778 via adam(lr=0.003, steps=1200), converged, ||grad||_inf 62  (2.80 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/codec/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/codec/codec.png" width="440" alt="codec, drawn by its sel example"></a> | <a href="files/codec/README.md"><img src="files/codec/codec.png" width="440" alt="codec, drawn by sel2metal"></a> |

```math
\min_{\theta,\phi}\ \mathbb E_{x,\,\varepsilon}\Big[\tfrac{1}{2\sigma^2}\big\|g_\theta(z)-x\big\|^2+\sum_i\mathrm{KL}\big(\mathcal N(\mu_i,\sigma_i)\,\big\|\,\mathcal N(0,1)\big)\Big],\qquad z=\mu_\phi(x)+\sigma_\phi(x)\,\varepsilon
```

<details><summary>the live-imported program (<code>codec/codec.sel</code>)</summary>

```sel
X : [R, D]
Ns : [R, K]
Dtr = data(X, Ns)

enc(d, h, k2) ? W1[h, d], b1[h], W2[k2, h], b2[k2] = \x. W2 tanh(W1 x + b1) + b2
dec(k, h, d) ? V1[h, k], c1[h], V2[d, h], c2[d] = \z. V2 tanh(V1 z + c1) + c2
f = enc(D, Hh, 2 K)
g = dec(K, Hh, D)

elbo = @ E[(x, e) ~ Dtr] (sum((g(z) - x)^2) / (2 s2)
                          + +[i: 0..K-1] KL(N(mu[i], sd[i]), N(0, 1)))
  where u = f(x)
        mu = u[0..K-1]
        sd = exp(u[K..2 K - 1] / 2)
        z = mu + sd * e
elbo via adam(0.002, 12000) batch 128 measure 512 warmup 200

coded[p] = g(f(X[p])[0..K-1])
picture[r: 0..575, c: 0..511] = coded[62 * floor((575 - r) / 32) + 2 * floor(c / 32), 32 * mod(575 - r, 32) + mod(c, 32)]
```

</details>

### [transformer](files/transformer/README.md)

a causal LM in 30 lines; attention finds the one position that matters.  
Check: beats the bigram bound without beating the oracle (the mask does not leak).

*argmin fit: objective 0.465657 via adam(lr=0.013, steps=420), converged, ||grad||_inf 0.015  (0.32 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/transformer/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/transformer/transformer.png" width="440" alt="transformer, drawn by its sel example"></a> | <a href="files/transformer/README.md"><img src="files/transformer/transformer.png" width="440" alt="transformer, drawn by sel2metal"></a> |

```math
\min_{\Theta}\ \mathbb{E}_{(x,y)\sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(\mathrm{model}_\Theta(x),\,y\big)
```

<details><summary>the live-imported program (<code>transformer/transformer.sel</code>)</summary>

```sel
C   = text("markov2.txt")
V   = vocab(C)
L   = 12
D   = windows(C, L)
Dtr = train(D, 0.9)
Dte = test(D, 0.9)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P

attn(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \xs. y
  where y[i] = xs[i] + E[j ~ %[j; sqrt(dk)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))] (Wv xs[j])

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 x + b1) + b2)

out(dm, v) ? Wo[v, dm] = map(\x. Wo norm(x))

net = embed(V, 16) >> posenc(L, 16) >> attn(16, 8) >> ffn(16, 32) >> out(16, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 500) batch 32

loss = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>

### [router](files/router/README.md)

attention that routes: a pooled block summary picks WHERE to look, exact attention does the reading; top-1 at inference, so a query reads W + K + B positions, not L.  
Check: beats mean-pooled blocks on 3/3 seeds; the per-position loss sits at the oracle exactly where the router picks the right block and near chance where it misses; forcing top-1 routing changes the loss by 0.00000; a numpy replica matches the solved model to 1e-15.

*argmin fit: objective 1.1284 via adam(lr=0.014, steps=420), converged, ||grad||_inf 0.044  (1.42 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/router/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/router/router.png" width="440" alt="router, drawn by its sel example"></a> | <a href="files/router/README.md"><img src="files/router/router.png" width="440" alt="router, drawn by sel2metal"></a> |

```math
y_i = x_i + \mathrm{attn}_{j \in (i-W,\,i]}(x_i, x_j) + \sum_b \pi_b(i)\,\mathrm{attn}_{j \in \mathrm{block}\,b}(x_i, x_j),\qquad \pi(i)=\mathrm{softmax}_b\ q_r(x_i)\cdot k_r(\bar x_b)/\tau_c
```

<details><summary>the live-imported program (<code>router/router.sel</code>)</summary>

```sel
C   = text("duallag.txt")
V   = vocab(C)
L   = 24
W   = 4.0
B   = 4.0
D   = windows(C, L)
Dtr = train(D, 0.9)
Dte = test(D, 0.9)

pos  = linspace(0, L - 1, L)
bend = linspace(B - 1, L - 1, 6)
bidx = linspace(0, 5, 6)

M[i, j]    = 1e9 ((pos[j] - pos[i]) > 0)
Mf[i, j]   = 1e9 (((pos[j] - pos[i]) > 0) + ((pos[i] - pos[j]) >= W))
Mc[i, b]   = 1e9 ((bend[b] - pos[i]) >= 0)
has_c[i]   = (pos[i] >= B)
in_b[b, j] = ((pos[j] >= (bidx[b] * B)) * (pos[j] < ((bidx[b] + 1) * B)))
Mw[b, j]   = 1e9 (1.0 - in_b[b, j])

rms(x) = x / sqrt(mean(x^2) + 1e-6)

embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P
ffn(dm, dh)  ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 x + b1) + b2)
out(dm, v)   ? Wo[v, dm] = map(\x. Wo norm(x))

route(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm],
                Wqr[dk, dm], Wkr[dk, dm],
                log_tc[1] = \xs. y
  where xn[i] = rms(xs[i]),
        qf[i] = Wq xn[i],
        kf[j] = Wk xn[j],
        vf[j] = Wv xn[j],
        yf[i] = E[j ~ %[j; sqrt(dk)] (Mf[i, j] - (qf[i] . kf[j]))] vf[j],
        xc[b] = (+[j] in_b[b, j] xn[j]) / B,
        qr[i] = Wqr xn[i],
        kr[b] = Wkr rms(xc[b]),
        tc = sqrt(dk) * exp(log_tc[0]),
        pick(i, b) = E[j ~ %[j; sqrt(dk)] ((M[i, j] + Mw[b, j]) - (qf[i] . kf[j]))] vf[j],
        yc[i] = has_c[i] * (E[b ~ %[b; tc] (Mc[i, b] - (qr[i] . kr[b]))] pick(i, b)),
        y[i] = xs[i] + yf[i] + yc[i]

pool(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm],
               Wqc[dk, dm], Wkc[dk, dm], Wvc[dm, dm],
               log_tc[1] = \xs. y
  where xn[i] = rms(xs[i]),
        xc[b] = (+[j] in_b[b, j] xn[j]) / B,
        xnc[b] = rms(xc[b]),
        qf[i] = Wq xn[i],
        kf[j] = Wk xn[j],
        vf[j] = Wv xn[j],
        yf[i] = E[j ~ %[j; sqrt(dk)] (Mf[i, j] - (qf[i] . kf[j]))] vf[j],
        qc[i] = Wqc xn[i],
        kc[b] = Wkc xnc[b],
        vc[b] = Wvc xnc[b],
        tc = sqrt(dk) * exp(log_tc[0]),
        yc[i] = has_c[i] * (E[b ~ %[b; tc] (Mc[i, b] - (qc[i] . kc[b]))] vc[b]),
        y[i] = xs[i] + yf[i] + yc[i]

dense(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \xs. y
  where y[i] = xs[i] + E[j ~ %[j; sqrt(dk)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))] (Wv xs[j])

net  = embed(V, 16) >> posenc(L, 16) >> route(16, 8) >> ffn(16, 32) >> out(16, V)
netp = embed(V, 16) >> posenc(L, 16) >> pool(16, 8)  >> ffn(16, 32) >> out(16, V)
netd = embed(V, 16) >> posenc(L, 16) >> dense(16, 8) >> ffn(16, 32) >> out(16, V)

fit  = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 2000) batch 32
fitp = @ E[(x, y) ~ Dtr] +[i] xent(netp(x)[i], y[i]) / L
fitp via adam(0.01, 2000) batch 32
fitd = @ E[(x, y) ~ Dtr] +[i] xent(netd(x)[i], y[i]) / L
fitd via adam(0.01, 2000) batch 32

loss  = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L
lossp = E[(x, y) ~ Dte] +[i] xent(netp(x)[i], y[i]) / L
lossd = E[(x, y) ~ Dte] +[i] xent(netd(x)[i], y[i]) / L

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>

### [slowrl](files/slowrl/README.md)

a slow pathway: the routing table is data, no gradient flows through it; GRPO moves it on the model's own prediction loss while adam trains the predictor underneath.  
Check: the group's rewards are flat until the fast pathway makes routing consequential (spread ×1352 by round 2); the loss falls from chance 1.388 to 0.834 — and falls under a frozen-uniform control too, so the policy update's pinned effect is its mass concentrating on the far source's block, which the control cannot do; frozen-predictor reward evals match a numpy replica to 1e-15.

*argmin fit: objective 1.38727 via adam(lr=0.01, steps=250), converged, ||grad||_inf 0.063  (0.73 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/slowrl/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/slowrl/slowrl.png" width="440" alt="slowrl, drawn by its sel example"></a> | <a href="files/slowrl/README.md"><img src="files/slowrl/slowrl.png" width="440" alt="slowrl, drawn by sel2metal"></a> |

```math
\theta_{k+1}=\theta_k+\eta\,\frac1G\sum_{g,i}\min\big(\rho\,A_g,\ \mathrm{clip}(\rho,1\pm\epsilon)A_g\big)\nabla_\theta\log\pi_\theta(b_{g,i}\,|\,i),\qquad R_g=-\mathrm{loss}(\text{predictor}\,|\,\text{routing}_g)
```

<details><summary>the live-imported program (<code>slowrl/slowrl.sel</code>)</summary>

```sel
C   = text("duallag.txt")
V   = vocab(C)
L   = 24
W   = 4.0
B   = 4.0
D   = windows(C, L)
Dtr = train(D, 0.9)
Dte = test(D, 0.9)

pos  = linspace(0, L - 1, L)
bidx = linspace(0, 5, 6)

M[i, j]    = 1e9 ((pos[j] - pos[i]) > 0)
Mf[i, j]   = 1e9 (((pos[j] - pos[i]) > 0) + ((pos[i] - pos[j]) >= W))
has_c[i]   = (pos[i] >= 2.0 * B)
in_b[b, j] = ((pos[j] >= (bidx[b] * B)) * (pos[j] < ((bidx[b] + 1) * B)))
Mw[b, j]   = 1e9 (1.0 - in_b[b, j])

rms(x) = x / sqrt(mean(x^2) + 1e-6)

embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P
ffn(dm, dh)  ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 x + b1) + b2)
out(dm, v)   ? Wo[v, dm] = map(\x. Wo norm(x))

mix(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \xs. y
  where xn[i] = rms(xs[i]),
        qf[i] = Wq xn[i],
        kf[j] = Wk xn[j],
        vf[j] = Wv xn[j],
        yf[i] = E[j ~ %[j; sqrt(dk)] (Mf[i, j] - (qf[i] . kf[j]))] vf[j],
        pick(i, b) = E[j ~ %[j; sqrt(dk)] ((M[i, j] + Mw[b, j]) - (qf[i] . kf[j]))] vf[j],
        yc[i] = has_c[i] * (+[b] PI[i, b] pick(i, b)),
        y[i] = xs[i] + yf[i] + yc[i]

net = embed(V, 16) >> posenc(L, 16) >> mix(16, 8) >> ffn(16, 32) >> out(16, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 250) batch 32

loss  = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L
ploss = E[(x, y) ~ Dte] posxent
  where posxent[i] = xent(net(x)[i], y[i])

picture[i: 0..L-1] = E[(x, y) ~ Dte] xent(net(x)[i], y[i])
```

</details>

### [grpo](files/grpo/README.md)

GRPO in 25 lines; the flat rows where the policy never finds the answer are the sparse-reward story.  
Check: the surrogate's gradient matches the policy-gradient formula to 1e-12.

*argmax th: objective 0.0123534 via adam(lr=0.05, steps=4), converged, ||grad||_inf 0.0078  (99.7 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/grpo/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/grpo/grpo.png" width="440" alt="grpo, drawn by its sel example"></a> | <a href="files/grpo/README.md"><img src="files/grpo/grpo.png" width="440" alt="grpo, drawn by sel2metal"></a> |

```math
\theta_k=\arg\max_{W}\ \mathbb E_c\Big[\tfrac1G\sum_g\min\big(\rho_gA_g,\ \mathrm{clip}(\rho_g,1 \pm \epsilon)\,A_g\big)\Big]-\beta\,\mathrm{KL}\big(\pi_W\|\pi_{W_0}\big),\quad\rho_g=\tfrac{\pi_W(s_g|c)}{\pi_{\theta_{k-1}}(s_g|c)},\ A_g=\tfrac{R_g-\bar R}{\mathrm{std}(R)}
```

<details><summary>the live-imported program (<code>grpo/grpo.sel</code>)</summary>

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

### [zoo](files/zoo/README.md)

nine post-training methods: eight share one reward-vs-KL frontier, reference-free SimPO sits below it.  
Check: every preference loss matches an independent scipy optimisation.

*argmax oracle: objective 0.947638 via adam(lr=0.1, steps=120), converged, ||grad||_inf 1.7e-04  (98.3 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/zoo/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/zoo/zoo.png" width="440" alt="zoo, drawn by its sel example"></a> | <a href="files/zoo/README.md"><img src="files/zoo/zoo.png" width="440" alt="zoo, drawn by sel2metal"></a> |

```math
\theta_k=\arg\max_{W}\ \mathbb E_c\,\mathrm{sur}(W,\theta_{k-1},c)-\beta\,\mathrm{KL}\big(\pi_W\,\|\,\pi_{W_0}\big),\qquad\mathrm{sur}\in\{\text{REINFORCE},\ \text{PPO-clip},\ \text{GRPO},\ \dots\}
```

<details><summary>the live-imported program (<code>zoo/policy_gradient.sel</code>)</summary>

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

### [hello](files/hello/README.md)

the first program: a bigram of Shakespeare, and what it learned.

*argmin fit: objective 2.44142 via adam(lr=0.06, steps=1500), converged, ||grad||_inf 0.0023  (0.79 s)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/hello/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/hello/hello.png" width="440" alt="hello, drawn by its sel example"></a> | <a href="files/hello/README.md"><img src="files/hello/hello.png" width="440" alt="hello, drawn by sel2metal"></a> |

```math
\min_{W}\ \mathbb{E}_{(c,\,c')\sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(W_{c},\,c'\big)
```

<details><summary>the live-imported program (<code>hello/shakespeare.sel</code>)</summary>

```sel
C     = corpus("tinyshakespeare")
V     = vocab(C)
D     = windows(C, 1)
Dtr   = train(D, 0.9)
Dte   = test(D, 0.9)

bigram(v) ? Wt[v, v] = \c. Wt[c]
model = bigram(V)

fit   = @ E[(x, y) ~ Dtr] xent(model x, y)
fit   via adam(0.05, 3000) batch 1024

loss  = E[(x, y) ~ Dte] xent(model x, y)

picture[c: 0..V-1] = softmax(model c)
```

</details>

## Solvers and machinery

### [wells](files/wells/README.md)

twelve starts, twelve certified answers, three valleys: what a certificate does and does not say.  
Check: a 601 by 601 grid search polished by scipy finds the same three minima.

*argmin well: objective -2.06734 via lbfgs(2500) >> newton(30), stationary, ||grad||_inf 4.4e-14  (1.9 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/wells/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/wells/wells.png" width="440" alt="wells, drawn by its sel example"></a> | <a href="files/wells/README.md"><img src="files/wells/wells.png" width="440" alt="wells, drawn by sel2metal"></a> |

```math
\min_{x,y}\ V(x,y)
```

<details><summary>the live-imported program (<code>wells/wells.sel</code>)</summary>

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

### [chirp](files/chirp/README.md)

the residuals of a one-mode fit name the mode it is missing; the second fit leaves only the ripple.  
Check: scipy's least squares to 1e-6, and a Fourier scan of what each fit leaves.

*argmin two: objective 0.127132 via lbfgs(2500) >> newton(30), stationary, ||grad||_inf 3.4e-13  (2.3 ms)*  
*benchmark `chirp`: sel2metal **19.6 ms** cold / **1.9 ms** warm vs sel 1.43 s cold / 0.49 s warm (**72.91x** cold, **253.30x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/chirp/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/chirp/chirp.png" width="440" alt="chirp, drawn by its sel example"></a> | <a href="files/chirp/README.md"><img src="files/chirp/chirp.png" width="440" alt="chirp, drawn by sel2metal"></a> |

```math
\min_{a,b,d,\omega}\ \sum_i \Big(y_i - e^{-d\,t_i}\big(a\cos\omega t_i + b\sin\omega t_i\big)\Big)^2
```

<details><summary>the live-imported program (<code>chirp/chirp.sel</code>)</summary>

```sel
t = linspace(0.0, 12.0, 160)
y[i] = exp(-0.18 * t[i]) * cos(2.6 * t[i])
     + 0.42 * exp(-0.12 * t[i]) * sin(5.1 * t[i])
     + 0.04 * sin(17.0 * t[i])

mode(a, b, d, w)[i] = exp(-d * t[i]) * (a * cos(w * t[i]) + b * sin(w * t[i]))

one = @[a: R, b: R, d: R, w: R] +[i] (y[i] - mode(a, b, d, w)[i])^2
one via lbfgs >> newton start a: 1.0, b: 0.0, d: 0.15, w: 2.5

two = @[a: R, b: R, d: R, w: R, p: R, q: R, e: R, z: R]
        +[i] (y[i] - mode(a, b, d, w)[i] - mode(p, q, e, z)[i])^2
two via lbfgs >> newton start a: 1.0, b: 0.0, d: 0.15, w: 2.5, p: 0.0, q: 0.3, e: 0.15, z: 5.0

-- xaxis: t
picture[i: 0..159] = mode(a, b, d, w)[i]
picture_x[i: 0..159] = t[i]
```

</details>

### [optimizers](files/optimizers/README.md)

optimizers written in SEL (<code>via rule(step)</code>), raced down the Rosenbrock valley.  
Check: the SEL sgd rule reproduces <code>via sgd</code> exactly.

*argmin fit: objective 7.44071e-10 via rule(500), converged, ||grad||_inf 0.0011  (4.3 ms)*  
*benchmark `momentum`: sel2metal **19.5 ms** cold / **1.1 ms** warm vs sel 0.97 s cold / 80.2 ms warm (**49.81x** cold, **72.01x** warm)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/optimizers/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/optimizers/optimizers.png" width="440" alt="optimizers, drawn by its sel example"></a> | <a href="files/optimizers/README.md"><img src="files/optimizers/optimizers.png" width="440" alt="optimizers, drawn by sel2metal"></a> |

```math
\min_{p}\ (1-p_1)^2+100\,(p_2-p_1^2)^2,\qquad x_{k+1}=x_k-\eta\,(\beta\,m_k+\nabla f(x_k)),\ \ m_{k+1}=\beta\,m_k+\nabla f(x_k)
```

<details><summary>the live-imported program (<code>optimizers/optimizers.sel</code>)</summary>

```sel
p0 = [-1.5, 1.8]

lo(p) = (1 - p[0])^2 + 100 (p[1] - p[0]^2)^2
g(p)  = '[p] lo(p)

gd(x, gr)     = x - 0.0015 gr
mom(x, gr, m) = (x - 0.0015 (0.95 m + gr), 0.95 m + gr)
sgn(x, gr, m) = (x - 0.01 sign(0.9 m + gr), 0.9 m + gr)

fit = @[p: [2]] lo(p)
fit via rule(mom) steps 500 start p: p0

xg[k: 0..500] = xg[k-1] - 0.0015 g(xg[k-1])
xg[0] = p0

xm[k: 0..500] = xm[k-1] - 0.0015 (0.95 mm[k-1] + g(xm[k-1]))
mm[k: 0..500] = 0.95 mm[k-1] + g(xm[k-1])
xm[0] = p0
mm[0] = [0.0, 0.0]

xs[k: 0..500] = xs[k-1] - 0.01 sign(0.9 ms[k-1] + g(xs[k-1]))
ms[k: 0..500] = 0.9 ms[k-1] + g(xs[k-1])
xs[0] = p0
ms[0] = [0.0, 0.0]

picture = xm
```

</details>

### [bilevel](files/bilevel/README.md)

differentiating <i>through</i> a solver: the ridge penalty tuned by gradient, not a grid.  
Check: closed forms throughout, and scipy's scalar search lands on the same λ.

*argmin tune: objective 149.748 via lbfgs(2500), stationary, ||grad||_inf 3.0e-13  (8.1 ms)*

| sel, by hand | sel2metal |
|---|---|
| <a href="https://github.com/tjamescouch/sel/blob/main/examples/files/bilevel/README.md"><img src="https://raw.githubusercontent.com/tjamescouch/sel/main/examples/files/bilevel/bilevel.png" width="440" alt="bilevel, drawn by its sel example"></a> | <a href="files/bilevel/README.md"><img src="files/bilevel/bilevel.png" width="440" alt="bilevel, drawn by sel2metal"></a> |

```math
\min_{\lambda\ge 0}\ \big\|y_{\mathrm{va}}-X_{\mathrm{va}}\,w^*(\lambda)\big\|^2,\qquad w^*(\lambda)=\arg\min_{w}\ \|y_{\mathrm{tr}}-X_{\mathrm{tr}}\,w\|^2+\lambda\|w\|^2
```

<details><summary>the live-imported program (<code>bilevel/hypertune.sel</code>)</summary>

```sel
R(l) = @[w: [d]] ||ytr - Xtr w||^2 + l ||w||^2
R via newton

tune = @[l >= 0] ||yva - Xva R(l)||^2
tune via lbfgs
```

</details>

