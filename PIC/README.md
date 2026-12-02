# PIC

Cumulative particle-in-cell project, one HPC session after another:

- **Session 2**: Boris pusher for test particles in uniform static fields.
- **Session 3**: 1D3V hybrid PIC (1D in space, 3D velocities and field components) with self-consistent fields (Ohm's law with resistivity and hyper-resistivity + Faraday on a periodic Yee mesh, iterated Crank–Nicolson), and periodic boundaries along x.
- **Python front end**: the `pic_prequeijo` module (pybind11) runs both modes from Python and returns NumPy arrays; see [Python front end](#python-front-end-pybind11).

## Session 2: Boris pusher

Integrates the motion of N charged particles, each with its own species (charge, mass), in electric and magnetic fields:

$$\frac{d\vec v}{dt} = \frac{q}{m}\left(\vec E + \vec v \times \vec B\right), \qquad \frac{d\vec x}{dt} = \vec v$$

with a time-centered drift-kick-drift Boris step (see `src/boris_pusher.hpp` for the sequence). The bundled examples use normalized units: $q = m = 1$, $|\vec B| = 1$, so $\omega_c = 1$ and $r_L = v_0$; the pusher itself accepts any species. This mode is fully 3D: positions and velocities have three components, and since the fields are uniform no grid is needed.

Two scenarios (see `examples/` and `tests/scenarios.hpp`):

- **`cyclotron`**: $\vec E = 0$ → circular gyration.
- **`drift`**: $\vec E = (0.1,0,0)$ → gyration plus E×B drift.

The Catch2 suite checks the pusher against these closed-form solutions and against further species and field geometries; see [TESTS.md](TESTS.md).

## Session 3: hybrid PIC and periodic boundaries

> **Work in progress: not yet stable.** Session 3 is still being validated and may change. The last stable state is the `session-2` tag; the Session 3 commits are all the ones after it on `main`, and the `session-3-unstable` tag marks the first published Session 3 state.

**Dimensionality: 1D3V.** The hybrid model is one-dimensional in space but keeps all three components of velocities and fields:

| | Dimensions |
|---|---|
| Grid (`Grid1D`) | 1: $n_x$ nodes along $x$, no $y$/$z$ nodes |
| $\vec E$, $\vec B$, $\vec j$, $n$, $\vec u$ | depend on $x$ only; each vector keeps its 3 components (3 arrays of $n_x$ values) |
| Particle velocity | 3 components |
| Particle position | 1: a scalar $x$ (`Particle1D`) |

- The plasma is assumed uniform in $y$ and $z$ ($\partial_y = \partial_z = 0$): each plane $x = $ const is an infinite slab with the same values everywhere. Hence only $x$ derivatives appear, $j_x = 0$ and $B_x$ never changes.
- Velocities must stay 3D: with $\vec B_0 = B_0\hat x$, the $\vec v\times\vec B$ force and the ion gyration live in the $y$–$z$ plane, and so do the transverse waves ($B_y$, $B_z$, $j_y$, $j_z$).
- Particle positions are a scalar $x$: $y$ and $z$ would never feed back into the fields, so they are neither stored nor pushed. `Particle` is a template on the position type (`src/boris_pusher.hpp`): the hybrid PIC uses `Particle1D` (position `double`), while the Session 2 test particles keep `Particle3D` (position `Vector3`) to record their full 3D orbits. Both share the same Boris step and periodic wrap.
- This is exact for waves propagating along $\vec B_0 = B_0\hat x$ (plane wavefronts), which is what this session studies. It cannot describe oblique propagation, 2D/3D structures (reconnection, turbulence) or instabilities growing across $x$.

**Periodic boundaries.** A particle leaving the box $[0, L)$ through $+x$ re-enters through $-x$ (`src/grid.hpp`), and grid indices wrap the same way. In test-particle mode an optional `length=` line turns this on for the Session 2 pusher (`examples/periodic_drift.txt`).

**Hybrid model** (course slides 130–138; slide numbers refer to `docs/Nicolas_Sessions.pdf`). Ions are macroparticles. Electrons are a massless isothermal fluid. Normalized units: $B_0 = n_0 = m_p = e = \mu_0 = 1$, so lengths are in $d_i$, times in $\Omega_{ci}^{-1}$ and velocities in $v_A$:

$$\vec j = \nabla\times\vec B, \qquad \frac{\partial \vec B}{\partial t} = -\nabla\times\vec E, \qquad \vec E = -\left(\vec u - \frac{\vec j}{n}\right)\times\vec B - \frac{T_e \nabla n}{n} + \eta\,\vec j - \nu\,\nabla^2\vec j$$

$\vec E$ is not evolved in time; it is recomputed from Ohm's law, using the ion moments described below.

**Hyper-resistivity** (`nu`, the $-\nu\nabla^2\nabla\times\vec B$ term of the course's ICN slide, slide 167). In Faraday's law it becomes $-\nu\nabla^4\vec B$, a dissipation rate $\sim\nu k^4$ that removes grid-scale whistlers while barely touching long wavelengths ($\eta$ acts as $\eta k^2$). In 1D, $\nabla^2\vec j = \partial_x^2\vec j$ is the three-point stencil obtained by applying the Yee derivative twice (primal → dual → primal). Two caveats:

- In this Ohm's law, $\eta$ and $\nu$ act on $\vec E$, which the ions also feel, so they do not only dissipate. For cold parallel modes with $\eta' = \eta + \nu k^2$, the dispersion relation (derived below) becomes $\omega^2 + a\omega - a = 0$ with $a = k^2(1 + i\eta')$. At $k d_i = 1$ the R mode is damped ($\gamma_R = -1.17\,\eta'$) but the L mode *grows* slowly ($\gamma_L = +0.17\,\eta'$): the energy budget picks up $\eta'\!\int n\,\vec j\cdot\vec u$, which is positive when the ions move faster than the current, as in the L mode. Both rates are reproduced by the `[hyper]` test ([TESTS.md](TESTS.md)).
- The term is explicit, so it does not allow a larger `dt`: it adds its own stability limit (see below). Its purpose is to clean grid-scale noise, e.g. in `thermal_noise`.

**Initial ion load** (`src/loader.hpp`), in three steps:

1. *Initial moments on the mesh*: the ion density $n(x)$, bulk velocity $\vec u(x)$ and thermal speed $v_{th}(x)$, each either uniform (`density=`, $\vec u = 0$, `vth=`) or given node by node on the primal nodes $x_i = i\,dx$ by a profile file (`profile_file=`, `src/profile_file.hpp`). The loader only sees the arrays of node values, so the Python module can pass NumPy arrays instead of a file (`density=`, `vth=`, `bulk_velocity=`).
2. *Particles*: `ppc` macroparticles per cell, evenly spaced.
3. *Weights and velocities*: each particle at $x_p$ gets $w_p = n(x_p)/$`ppc` and $\vec v_p = \vec u(x_p) + v_{th}(x_p)\,\mathcal N(0, 1)$ per component (fixed `seed`), with the moments interpolated at $x_p$ by the same linear shape function as the deposit. Every cell has the same number of particles whatever its density, so the statistical noise is the same everywhere. Depositing the load gives back the mesh moments: exactly for uniform ones, to $O((k\,dx)^2)$ otherwise (total charge exact), plus the sampling noise of the thermal draws. The weights never change during the run.

Profile file format: `#` comments and blank lines are skipped; the first line names the columns, any subset of `n ux uy uz vth` in any order; then exactly $n_x$ rows, one per primal node. Columns left out stay uniform. For example `examples/density_sine_profile.txt` has only an `n` column.

**Moments of the distribution function on the grid** (slides 136–137, `src/shape.hpp`). Ohm's law needs the fluid quantities $n$ and $\vec u$ on the grid, but the ions are a set of macroparticles that sample $f(\vec r, \vec v)$. Each particle *deposits* its contribution on the surrounding nodes through a shape function $S$:

$$n_i = \sum_p q_p\, w_p\, S(x_p - x_i), \qquad \vec u_i = \frac{1}{n_i}\sum_p q_p\, w_p\, \vec v_p\, S(x_p - x_i)$$

- $w_p$ is the macroparticle **statistical weight**: how much it contributes to the local density. It is fixed at load time from the density mesh (see above); a uniform load uses $w_p = $ `density/ppc`.
- $S$ is the order-1 B-spline, i.e. linear interpolation. A particle between $x_i$ and $x_{i+1}$ gives $\left(1 - \frac{x_p - x_i}{\Delta x}\right) w_p$ to node $i$ and $\frac{x_p - x_i}{\Delta x}\, w_p$ to node $i+1$.
- The charge $q_p$ makes $n$ the ion *charge* density. By quasi-neutrality that is the electron density in Ohm's law. For protons ($q = 1$) it reduces to the plain number density.
- $n$ and $\vec u$ live on primal nodes, and the indices wrap periodically: a particle near $x = L$ also deposits on node 0. An empty cell is clamped to a tiny density floor before dividing.
- The same weights do the reverse operation, interpolating $\vec E$ and $\vec B$ from the grid to each particle at its mid-step position $\vec r^{n+1/2}$ (slide 147). Each field component is interpolated from its own primal or dual centering.

The moments are saved as `n`, `ux`, `uy`, `uz` in `results.h5`.

**Ion temperature** (diagnostic, `depositTemperature` in `src/shape.hpp`): the second moment $T_i = \langle m\,|\vec v - \vec u|^2\rangle / 3$ on the primal nodes, computed from the deposited sums of $w$, $w m$, $w m\vec v$ and $w m |\vec v|^2$, with $\vec u$ the mass-weighted bulk velocity. A Maxwellian of per-component spread $v_{th}$ gives $T_i = m v_{th}^2$. Ohm's law does not need it, so it is only computed at output times and saved as `Ti`.

**Yee mesh** (slide 157, `src/grid.hpp`): 1D in $x$, $n_x$ cells, periodic. $E_x$, $B_y$, $B_z$ live on dual nodes $x_{i+1/2}$; $E_y$, $E_z$, $B_x$, $n$, $\vec u$ live on primal nodes $x_i$. Every derivative is then a centered two-point difference (second order), and $\partial_t B_x = 0$ keeps the discrete $\nabla\cdot\vec B$ exactly zero. Centering is defined per component *and per direction* (`electricCentering`, `magneticCentering`), so a 2D/3D extension only has to add the $y$/$z$ directions. (Slide 151 writes $\partial_t B_z = +\partial_x E_y - \partial_y E_x$; the curl gives the opposite sign, which is what the code uses.)

**Time scheme** (`src/hybrid_step.hpp`): iterated Crank–Nicolson predictor-corrector, as in PHARE:

```
predict:  B* = Faraday(B^n, E^n),  E* = Ohm(moments^n, B*)
repeat `iterations` times:
    Ebar = (E^n + E*)/2,  Bbar = (B^n + B*)/2           (fields at n+1/2)
    particles* = Boris(particles^n, Ebar, Bbar), x wrapped periodically
    moments*   = deposit(particles*)                     (moments at n+1)
    B* = Faraday(B^n, Ebar),  E* = Ohm(moments*, B*)
commit
```

With 2 corrections the scheme is second order in $dt$, with 1 correction only first order (measured by the `[convergence]` test, [TESTS.md](TESTS.md)).

Stability: the fastest grid mode, $k = 2/dx$, oscillates as a whistler ($\omega \approx k^2 |B_0|/n$) and decays by hyper-resistivity (rate $\nu k^4$). With 2 corrections the ICN amplification factor is $g(z) = 1 - z + z^2/2 - z^3/4$, $z = dt\,(\nu k^4 + i\omega)$, and $|g| \le 1$ holds up to $|z| = 2$ on the imaginary axis but only $|z| \approx 1.77$ in between. The driver therefore warns when $dt > r/|\nu k^4 + i\omega|$, with $r = 2$ for $\nu = 0$ (i.e. $dt < n\,dx^2/(2|B_0|)$) and $r = 1.75$ otherwise (`timestepLimit`, at most 12.5% below the exact boundary). With $dx = 2\pi/64$: for $\nu = 0$ the runs blow up between $dt = 0.004$ and $0.005$, as predicted (limit $0.0048$); with $\nu = 0.005$ the limit drops to $0.0018$, and the `alfven_R` setup ($dt = 0.002$) blows up once `nu=0.005` is added. A naive pure-diffusion estimate $dt < dx^4/(8\nu) = 0.0023$ would miss this.

Why 2 corrections: each correction pushes and deposits every particle again, so with many particles per cell the cost of a step is roughly proportional to `iterations`, and a third correction costs about 50% more. The extra cost buys little, because the corrections converge to the Crank–Nicolson solution, which already has an $O(dt^2)$ error. Two corrections reach that order, and more do not raise it. For a pure oscillation of the field equation alone ($z = i y$, $y = \omega\,dt$, as for a grid-scale whistler), the corrections change $|g|^2$ as follows:

| corrections | $\lvert g\rvert^2$ | |
|---|---|---|
| 1 | $1 + y^4/4$ | unstable: every wave grows |
| 2 (default) | $1 - y^4/4 + y^6/16$ | stable for $y \le 2$, damping $\sim y^4$ |
| 3 | $1 - y^6/16 + y^8/64$ | stable for $y \le 2$, damping $\sim y^6$ |
| $\infty$ (CN) | $1$ | no damping, for $y < 2$ |

The limit $y \le 2$ does not move: it is the convergence condition $|z/2| < 1$ of the fixed-point iteration, and beyond it more corrections only make things worse. The only gain is less numerical damping at grid scale, where hyper-resistivity removes the waves anyway; long waves ($y \ll 1$) barely feel either term. To improve long-wave accuracy, reduce $dt$ (error $\propto dt^2$) rather than add corrections. (The rows for 1 and 3 corrections are computed analytically, not measured.)

**Eigenmodes: R and L waves** (`src/loader.hpp`). The validation waves are not in the course slides; they are the standard parallel electromagnetic waves (R and L waves in F. F. Chen, *Introduction to Plasma Physics and Controlled Fusion*, ch. 4), in the limit of cold ions and massless electrons. Derivation from the hybrid equations above:

1. *Equilibrium*: $n = 1$, $\vec u = 0$, $\vec E = 0$, $\vec B_0 = \hat x$. Nothing moves.
2. *Perturbation*: transverse fields written as complex numbers, $b = B_y + iB_z$, $w = u_y + iu_z$, $e = E_y + iE_z$, all $\propto e^{i(kx - \omega t)}$. The motion is transverse, so the density stays uniform and the pressure term drops out.
3. *Complex identities*: for a transverse vector $\vec v$, $\vec v\times\hat x \leftrightarrow -i\,v$; in 1D, $\nabla\times$ acts as $i\partial_x \to -k$. Hence $j = -k\,b$ (Ampère) and $\partial_t b = k\,e$ (Faraday).
4. *Ohm* (linearized, $\vec v_e = \vec u - \vec j$): $e = -(\vec u - \vec j)\times\hat x \to i(w - j) = i(w + kb)$.
5. *Ion momentum*: $\partial_t w = e - iw = ikb$, so $-i\omega w = ikb$ and
$$w = -\frac{k}{\omega}\,b$$
This is the ion velocity loaded with the wave, so that only one branch is excited.
6. *Faraday*: $-i\omega b = k\,e = i k w + i k^2 b = i k^2 b\left(1 - \tfrac{1}{\omega}\right)$, which gives the dispersion relation
$$\omega^2 + k^2\omega - k^2 = 0 \quad\Rightarrow\quad \omega = \frac{k^2}{2}\left(-1 \pm \sqrt{1 + \frac{4}{k^2}}\right)$$

The $+$ root ($\omega > 0$) is the **L** wave: it rotates with the ions and saturates at the ion cyclotron frequency, $\omega \to \Omega_{ci} = 1$ as $k\to\infty$. The $-$ root ($\omega < 0$) is the **R** wave or whistler: it rotates with the electrons and grows as $\omega \approx -k^2$, because the electron resonance $\Omega_{ce}$ is infinite for massless electrons. For $k d_i \ll 1$ both reduce to the Alfvén wave, $|\omega| = k$. At $k d_i = 1$, $\omega_L = (\sqrt5 - 1)/2 = 0.618$ and $\omega_R = -(\sqrt5 + 1)/2 = -1.618$. Adding a dissipative term $\eta' j$ to Ohm's law (step 4) replaces $k^2$ by $a = k^2(1 + i\eta')$, which gives the hyper-resistive rates above.

On the mesh the same derivation gives $\omega^2 + (K^2 - \sigma)\,\omega - K^2 = 0$, with the Yee wavenumber $K = (2/\Delta x)\sin(k\Delta x/2)$ and $\sigma = 4\sin^2(k\Delta x/2)\,(1/6 + 1/(12\,\text{ppc}^2))$, by which the linear shape (gather, then deposit) reduces the ion response (`discreteWaveFrequency`, also `pic.discrete_wave_frequency` in Python). It is the exact linear dispersion of the code's spatial discretization, and the eigenmode tests compare with it; see [TESTS.md](TESTS.md).

**Validation.** The Catch2 suite checks each part (periodic folding, shape function, initial load, input, field solver, eigenmodes, hyper-resistivity, ICN order and stability) against an analytic reference; [TESTS.md](TESTS.md) gives the physics and the tolerance of each test. `analysis_session_3.ipynb` shows the same comparisons as plots.

## Parallelism

Two independent layers, each optional at build time:

| | OpenMP (threads) | MPI (processes) |
|---|---|---|
| What is split | The particle push, among the threads of one process | The particles, among processes; each pushes and deposits its own |
| Memory | Shared: threads read the same $\vec E$, $\vec B$ | Distributed: each process has its own copy of the grid |
| Where | `pushAll` (`src/hybrid_step.hpp`); driver, tests, Python module | `src/distribution.hpp`; the driver only |
| Results | Bit for bit the serial ones | Equal to round-off (summation order changes) |
| CMake option | `PIC_USE_OPENMP` (default `ON`) | `PIC_USE_MPI` (default `ON`) |
| Run | `OMP_NUM_THREADS=4 ./pic_prequeijo ...` | `mpirun -np 4 ./pic_prequeijo ...` |

They can be combined (hybrid MPI + threads), but each process then starts its own threads: with `mpirun -np P`, set `OMP_NUM_THREADS` so that $P \times$ threads does not exceed the cores. The scaling study below uses one thread per process.

### OpenMP: threaded particle push

The particle push is the only threaded part of the code. 
Measured on `thermal_noise` (12 800 particles, one core), one hybrid step spends ~81 % of its time pushing particles (2 pushes of 456 µs), ~17 % depositing moments (2 × 97 µs) and ~2 % in Ohm's law and Faraday on the 128-node mesh.

`pushAll` (`src/hybrid_step.hpp`) splits the particles among threads with `#pragma omp parallel for`:

- **No race condition**: each particle only reads $\vec E$ and $\vec B$ (shared reads are safe) and writes its own slot of the output vector, sized beforehand (`push_back` from several threads would race on the vector's size).
- **Bit-for-bit identical** to the serial push: every particle performs the same operations in the same order whatever thread runs it (same executable; another build may round differently, e.g. with FMA). The `[openmp]` test checks this, and the full HDF5 output of `thermal_noise` is identical with 1 and 22 threads.
- **Serial below 2048 particles** (`kParallelPushMinParticles`): starting and joining the threads costs ~10–25 µs, more than pushing a few hundred particles (`alfven_R`, 256 particles: 9 µs serial, 22 µs on 16 threads).
- **Dynamic schedule**, chunks of 256 particles: on a CPU mixing fast and slow cores (Intel Core Ultra 7 155H: P, E and LP-E cores), an even static split makes every thread wait for the slowest one.

Choose the number of threads with `OMP_NUM_THREADS` (default: all logical cores). Measured on the Core Ultra 7 155H:

| Threads | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `pushAll`, 12 800 particles | 456 µs | 253 µs | 160 µs | 157 µs | 106 µs |
| Whole `thermal_noise` run | 4.9 s | | 2.4 s | 2.3 s | 2.5 s |

The whole run gains only ~2× (Amdahl's law): the deposit, the field solve and the output stay serial, so even an infinitely fast push could not do better than ~5×. The deposit is the next candidate (the MPI decomposition below parallelizes it), but threads would add to the same nodes (a race condition that needs atomics or one private mesh per thread), and the summation order, hence the round-off, would change with the number of threads.

Configure with `-DPIC_USE_OPENMP=OFF` for a purely serial build; without an OpenMP compiler the pragmas are ignored and CMake prints a warning.

### MPI: particle decomposition

The particle decomposition splits the **particles** among the processes; every process keeps the **whole grid**. In one ICN correction, each process:

1. pushes its own particles with the full $\vec E$, $\vec B$ (no communication);
2. deposits them on its own copy of the grid (no race condition: the memory is not shared);
3. adds its partial moments to everyone else's with one `MPI_Allreduce` of $n$, $n\vec u$ ($4 n_x$ values in a single message: each message has a fixed latency, so one message of $4n_x$ values is cheaper than four of $n_x$);
4. solves Ohm's law and Faraday's law on the full grid.

So the push and the deposit (98 % of a step) are parallel, and the field solve is not. The ion temperature (at output times) and the kinetic energy are summed over the processes the same way. Rank 0 prints and writes the HDF5 file. Test-particle runs are not split: rank 0 runs them alone.

**Why every process solves the field equations.** The alternative is to solve them on rank 0 only: reduce the moments to rank 0 (`MPI_Reduce`), solve there, and send $\vec E$ and $\vec B$ back to everyone (`MPI_Bcast`). Solving everywhere was chosen instead because:

- *It needs one communication per moment deposit instead of two.* `MPI_Allreduce` gives every process the total moments at once, while the root-only scheme needs a reduce and then a broadcast, and the other processes sit idle waiting for the root's solve in between.
- *The repeated work costs nothing.* The field solve is ~2 % of a step on 128 nodes (7 µs). Doing it on P processes at once takes the same wall-clock time as doing it on one, so nothing is lost; it is the serial fraction of Amdahl's law either way.
- *It keeps the code unchanged.* `hybridStep`, `ohm` and `faraday` run exactly as in the serial code: the only change is the sum inside `depositMoments`. There is no special role for rank 0 inside the time loop, so no "only on rank 0" branches in the physics.
- *Every process holds identical fields.* `MPI_Allreduce` returns bitwise the same sums on every process, and they all apply the same deterministic operations to them, so their $\vec E$, $\vec B$ cannot drift apart.

The trade-off: this only works because the 1D grid is tiny (128 nodes, a few KB). For a large 2D/3D grid, storing and solving the full grid on every process would not fit or would dominate; the grid must then be split as well (domain decomposition), with *ghost nodes* copied from the neighbouring processes for the stencils and the deposits across the boundaries, and particles sent to the neighbour when they cross.

**Initial load and reproducibility.** Every process loads *all* the particles with the same seed and keeps its contiguous share (`localShare`, sizes differing by at most one). The initial state is thus the same whatever the number of processes. The run itself is not bit for bit the same: the moments are summed in a different order (each process sums its share, then the shares are added), which changes the round-off. Measured: the deposit agrees with the serial one to 1–2 machine epsilon; over a full run of the `alfven_R` eigenmode, $\vec B$ and $n$ differ by less than $10^{-14}$ (relative to their maximum), and over `thermal_noise` the difference grows from $10^{-16}$ to ~$10^{-10}$, whose noisy, nonlinear particle dynamics amplifies round-off. Both are far below the physical noise. The `[mpi]` tests check the sums against a single-process deposit ([TESTS.md](TESTS.md)).

```bash
mpirun -np 4 ./pic_prequeijo ../examples/thermal_noise.txt results.h5 /thermal_noise
```

`thermal_noise` (12 800 particles, 4000 steps) takes 4.9 s on 1 process and 1.6 s on 4 (2.4 s with 4 OpenMP threads, which leave the deposit serial). Configure with `-DPIC_USE_MPI=OFF` for a driver without MPI.

**Strong and weak scaling.** `python/scaling.py` runs `thermal_noise` (1000 steps) on 1 to 16 processes and writes `build/scaling.json`; `analysis_scaling.ipynb` fits Amdahl's and Gustafson's laws to it:

```bash
cd build && ../../.venv/bin/python ../python/scaling.py
```

On the test machine (Intel Core Ultra 7 155H: 6 fast P-cores, 8 E-cores, 2 low-power cores; `mpirun` fills them in that order):

| Processes | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| Strong speedup $T(1)/T(P)$ | 1 | 1.7 | 3.2 | 4.3 | 3.7 | 4.1 | 4.3 |
| Weak efficiency (100 ppc per process) | 1 | 0.84 | 0.80 | 0.60 | 0.39 | 0.33 | 0.21 |

- Up to 6 processes (all on P-cores) the speedup follows Amdahl's law with an *effective* parallel fraction $f = 0.91$, lower than the 0.98 of the profile: message latency, the lower clock of several busy cores and the shared cache and memory act like extra serial time.
- Beyond 6 processes the speedup stalls: the particles are split evenly, but processes on the slower cores need longer for the same share, and every `MPI_Allreduce` waits for the slowest one. That is a load imbalance; the remedy would be shares proportional to each core's speed (dynamic load balancing), not more processes.

## Project layout

```
PIC/
├── CMakeLists.txt
├── src/
│   ├── vector3.hpp             # 3D vector type + operators
│   ├── boris_pusher.hpp        # particle pusher (Species, Particle, EMFields, ...), periodic wrap
│   ├── trajectory.hpp          # test-particle trajectory: Boris run, saved columns
│   ├── grid.hpp                # periodic wrap + 1D Yee mesh: centering, node positions, Field, VecField
│   ├── shape.hpp               # linear shape: moment deposit, field gather
│   ├── field_solver.hpp        # Ampere, Faraday, Ohm's law
│   ├── hybrid_step.hpp         # ICN predictor-corrector time step, stability limit
│   ├── snapshot.hpp            # field snapshots: saved quantities and their names
│   ├── loader.hpp              # ion load from mesh moments + eigenmode wave
│   ├── profile_file.hpp        # initial n, u, vth profile file reader
│   ├── parse.hpp               # value parsing helpers, key=value line reader
│   ├── input.hpp               # Input struct (either mode) and its range checks
│   ├── input_file.hpp          # .txt parsing (test-particle / hybrid mode)
│   ├── hybrid_settings.hpp     # hybrid-model settings, their keys and validation
│   ├── cli.hpp                 # argv parsing
│   ├── distribution.hpp        # MPI particle decomposition: shares, sums over processes
│   ├── simulation.hpp          # runs shared by the driver and Python: loop, diagnostics
│   ├── hdf5_writer.hpp         # HDF5 output (datasets + run settings as attributes)
│   └── main.cpp                # generic driver
├── python/
│   ├── bindings.cpp            # pybind11 module pic_prequeijo
│   ├── pic_analysis.py         # notebook helpers: style, HDF5 loading, mode frequency
│   ├── scaling.py              # MPI strong/weak scaling runs -> build/scaling.json
│   ├── conftest.py             # pytest: imports the module from build/
│   ├── test_bindings.py        # Python vs driver, bit for bit
│   └── test_analysis.py        # tests of pic_analysis
├── examples/
│   ├── cyclotron.txt           # pure-B input
│   ├── drift.txt               # E×B input
│   ├── multi_cyclotron.txt     # pure-B input, 4 fixed-seed mixed species
│   ├── multi_drift.txt         # E×B input, same 4 particles
│   ├── periodic_drift.txt      # E×B drift along x in a periodic box
│   ├── alfven_R.txt            # hybrid: R-mode (whistler) eigenmode
│   ├── alfven_L.txt            # hybrid: L-mode (ion cyclotron) eigenmode
│   ├── thermal_noise.txt       # hybrid: warm plasma, dispersion from noise
│   ├── density_sine.txt        # hybrid: density bump, ion acoustic wave
│   └── density_sine_profile.txt # its initial density, one value per node
├── tests/
│   ├── scenarios.hpp           # test fixtures + analytic references
│   ├── tolerances.hpp          # shared error model of the tolerances
│   ├── test_boris_pusher.cpp   # Catch2 tests of the pusher
│   ├── test_distribution.cpp   # particle shares among processes (no MPI needed)
│   ├── test_mpi.cpp            # sums over MPI processes vs one process (mpirun)
│   ├── test_input.cpp          # Catch2 tests of the .txt input parser
│   ├── test_periodic.cpp       # periodic wrap and folded trajectories
│   ├── test_shape.cpp          # deposit / gather
│   ├── test_loader.cpp         # initial load vs analytic n, u, vth
│   ├── test_field_solver.cpp   # Yee derivatives, Ampere, Faraday, Ohm
│   └── test_hybrid_step.cpp    # eigenmodes, hyper-resistivity, ICN order
├── analysis_session_2.ipynb    # Session 2: trajectories vs analytic references
├── analysis_session_3.ipynb    # Session 3: periodic drift, eigenmodes, dispersion
├── analysis_python.ipynb       # Python front end: omega(k) scan, convergence, ion phase space
├── analysis_scaling.ipynb      # MPI strong/weak scaling vs Amdahl and Gustafson
├── TESTS.md                    # physics and tolerance of every test
└── README.md
```

Input format (`key=value`, `#` = comment), two modes:

- **Test-particle mode**: `dt`, `steps`, `E`, `B`, then per-particle `q=`, `m=`, `x=`, `v=` lines. Uniform static `E`/`B` shared by all particles. Optional `length=` makes $x$ periodic in $[0, L)$.
- **Hybrid mode**, selected by an `nx=` line. Required: `dt`, `steps`, `B` (initial uniform $\vec B_0$), `length`, `nx`, `ppc` (protons per cell). Optional: `iterations` (ICN corrections, default 2), `output_every` (snapshot period in steps, default 1), `Te`, `eta`, `nu` (electron temperature, resistivity, hyper-resistivity; default 0), `density` (uniform, default 1), `vth` (uniform thermal speed, default 0), `profile_file` (initial `n ux uy uz vth` columns on the primal nodes, format above, path relative to the input file; a column excludes its uniform key), `seed` (default 1), `wave_mode`, `wave_amplitude`, `wave_branch` (`R`/`L`; needs `B=1 0 0`, `density=1` and no `profile_file`). `E=` and explicit particles are rejected: $\vec E$ comes from Ohm's law.

## Build and run (C++)

```bash
cd PIC
mkdir -p build && cd build
cmake ..
cmake --build .
```

The first configure fetches [Catch2](https://github.com/catchorg/Catch2) v3.5.4 via CMake `FetchContent` (requires internet access). OpenMP and MPI are used when found (`libopenmpi-dev` on Debian/Ubuntu); see [Parallelism](#parallelism).

```bash
./pic_prequeijo ../examples/cyclotron.txt results.h5 /cyclotron
./pic_prequeijo ../examples/drift.txt results.h5 /drift
./pic_prequeijo ../examples/multi_cyclotron.txt results.h5 /multi_cyclotron
./pic_prequeijo ../examples/multi_drift.txt results.h5 /multi_drift
./pic_prequeijo ../examples/periodic_drift.txt results.h5 /periodic_drift
./pic_prequeijo ../examples/alfven_R.txt results.h5 /alfven_R
./pic_prequeijo ../examples/alfven_L.txt results.h5 /alfven_L
./pic_prequeijo ../examples/thermal_noise.txt results.h5 /thermal_noise
./pic_prequeijo ../examples/density_sine.txt results.h5 /density_sine
```

Test-particle runs print a per-particle summary and write `t`, `x`, `y`, `z`, `vx`, `vy`, `vz` per group (in `particle_N` subgroups for the multi runs). Hybrid runs print the initial/final energies and $\max|\nabla\cdot\vec B|$, and write `t`, `x_primal`, `x_dual` and one `(snapshots × nx)` dataset per grid quantity: `Ex`, `Ey`, `Ez`, `Bx`, `By`, `Bz`, `n`, `ux`, `uy`, `uz`, `Ti`. Each of these has a `centering` attribute (`primal`/`dual`). `thermal_noise` takes a few seconds and writes ~20 MB.

Every group also stores the input settings as attributes, named like the `.txt` keys (`dt`, `steps`, `B`, `length`, and `E` in test-particle mode; `nx`, `iterations`, `output_every`, `Te`, `eta`, `nu`, `ppc`, `seed`, `density`, `vth`, `wave_mode`, `wave_amplitude`, `wave_branch`, `profile_file` in hybrid mode), and each trajectory has `q` and `m`. A uniform `density`/`vth` is left out when a profile replaces it: the profile is in the $t = 0$ snapshot. In Python: `dict(h5py.File("results.h5")["alfven_R"].attrs)`.

Full usage: `./pic_prequeijo <input.txt> [output.h5] [group]`, or `--group <group>` (defaults `results.h5`, `/trajectory`).

Run the tests:

```bash
ctest --output-on-failure    # Catch2 suite + pytest suite of the Python module
# or directly:
./pic_prequeijo_test
```

What each test checks and why its tolerance is what it is: [TESTS.md](TESTS.md).

On GitHub, every push and pull request runs the workflow `.github/workflows/pic.yml` (Actions tab): it checks the C++ formatting against `.clang-format` (clang-format 23.1.1, the version in the local `.venv`), builds the project (driver and Python module), runs the Catch2 and pytest suites and runs every input in `examples/` end to end.

## Python front end (pybind11)

`python/bindings.cpp` builds the module `pic_prequeijo` (`build/pic_prequeijo.cpython-*.so`) on the same headers as the driver: `src/simulation.hpp` holds the run loop both use. So with the same input and seed, Python gives bit-identical results (checked by `python/test_bindings.py`). The CLI and HDF5 stay the reference path. The module is a second front end for interactive work and parameter scans, which would otherwise need one `.txt` file per run.

Build: the configure step also fetches [pybind11](https://github.com/pybind/pybind11) v3.1.0 and needs the Python headers. Configure with the repo venv so that the module and the pytest suite use its Python (`-DPIC_BUILD_PYTHON=OFF` skips the module):

```bash
cd PIC/build
cmake .. -DPython_EXECUTABLE=../../.venv/bin/python
cmake --build .
```

Use (from `PIC/`, with `build/` on the path):

```python
import sys; sys.path.insert(0, "build")
import numpy as np
import pic_prequeijo as pic

# Hybrid mode, from a .txt file or from keywords named like the .txt keys
sim = pic.HybridSimulation.from_file("examples/alfven_R.txt")
sim = pic.HybridSimulation(nx=64, length=20 * np.pi, dt=0.05, steps=2600,
                           output_every=20, B=(1, 0, 0), Te=1, ppc=100,
                           density=1 + 0.01 * np.cos(0.1 * np.arange(64) * 20 * np.pi / 64))
sim.run()               # up to steps=; sim.run(100) advances 100 more steps
h = sim.history()       # dict: t, x_primal, x_dual, Ex..Ez, Bx..Bz, n, ux..uz, Ti
sim.fields()            # the same quantities now, (nx,) each
sim.particles()         # x (N,), v (N, 3), weight (N,)
sim.energies(), sim.max_div_b(), sim.time, sim.step, sim.timestep_limit
sim.save("build/results.h5", "/density_sine")   # same layout as the driver

# Test-particle mode: one dict (t, x, y, z, vx, vy, vz, q, m) per particle
trajectories = pic.run_test_particles("examples/multi_drift.txt")
trajectories = pic.run_test_particles(q=[1], m=[1], x=[[0, 0, 0]], v=[[1, 0, 0]],
                                      E=(0, 0, 0), B=(0, 0, 1), dt=0.01, steps=1000)

pic.wave_frequency(k, "R")   # analytic cold-plasma branch (scalar or array k)
```

A profile (`density=`, `vth=` as arrays of `nx` values, `bulk_velocity=` as `(nx, 3)`) replaces the uniform value, like a `profile_file` column. Values are checked like the `.txt` keys: `ValueError` for a bad value, `TypeError` for an unknown keyword. An unstable `dt` or `iterations=1` raises a `RuntimeWarning`, the driver's stderr warnings. The returned arrays are copies. `run()` releases the GIL.

## Analysis notebooks

`analysis_session_2.ipynb` reads `build/results.h5` with `h5py` and plots each Session 2 scenario against its analytic reference (including per-particle checks for the mixed-species runs). `analysis_session_3.ipynb` plots the periodic drift, the R/L eigenmodes (space-time, measured frequency, energy) and the $(k, \omega)$ spectrum of the thermal-noise run against the analytic dispersion branches. Both compute their analytic references from the settings stored as HDF5 attributes, not from values copied out of the input files.

`analysis_python.ipynb` drives the simulation from Python instead (no `results.h5` needed). It scans the R and L eigenmodes over $k d_i = 0.25 \dots 3$, compares the measured $\omega(k)$ with the analytic branches, checks that the frequency error converges as $\Delta x^2$, and plots the ions of the `density_sine` ion acoustic wave in phase space against the linear solution. It runs in about 35 s.

`analysis_scaling.ipynb` reads `build/scaling.json`, written by `python/scaling.py` (see [Parallelism](#parallelism)), and compares the measured strong and weak scaling of the MPI driver with Amdahl's and Gustafson's laws.

The notebooks share `python/pic_analysis.py`: plot style and colors (a fixed, colorblind-checked categorical order; diverging and one-hue colormaps), `load_group`/`load_particles` (datasets and settings of a run), `mode_frequency` and `plot_wave_branches`. All four need the project built with the Python module (`build/` and `python/` are added to `sys.path` by their first cell).

```bash
cd PIC
jupyter notebook analysis_session_2.ipynb   # or analysis_session_3.ipynb, analysis_python.ipynb
```

For the two session notebooks, run the C++ program first so `build/results.h5` exists before opening them.

## Expected result

Session 2:

- `|v(t)|` flat at 1.0 to floating-point precision (~1e-15).
- Numeric trajectory overlays the analytic circle (max error ~6e-5).
- Mean `vy` converges to the drift velocity −0.1 (≈ −0.09996).
- Mixed species: per-particle `|v|` flat (~1e-15), per-particle trajectories within ~1e-4 of their own analytic curves, common drift for all.

Session 3:

- Periodic drift: $x \in [0, 4)$ always, 17 boundary crossings, folded orbit within $r_L = 0.9$ of the guiding center.
- R/L eigenmodes: $\omega$ within ~0.1% of analytic, energy conserved to ~$10^{-10}$, $\nabla\cdot\vec B = 0$ exactly.
- Thermal noise: spectral power on the R and L branches.
- Density profile (`density_sine`): $n(x, 0)$ matches `density_sine_profile.txt` ($1 + 0.01\cos kx$, $k = 0.1$) within $\sim 10^{-5}$, and the density bump oscillates as a standing ion acoustic wave with $\omega = 0.0999$ (analytic $k\sqrt{T_e} = 0.1$).

## Changelog

Sessions 2 and 3 are described in their own sections above (tags `session-2` and `session-3-unstable`). Later work:

### December 2 2026: MPI particle decomposition and scaling study

- **MPI** (`src/distribution.hpp`). With `mpirun -np P`, the driver splits the particles among P processes; the moments, ion temperature and kinetic energy are summed with `MPI_Allreduce`, and every process solves the fields on the full grid (see [Parallelism](#parallelism) for why). Rank 0 prints and writes. The driver prints the wall-clock time of the time loop. Option `PIC_USE_MPI` (default `ON`); the Python module stays single-process. `depositMoments` and `depositTemperature` are split into local deposit, sum over processes and final division, so the tests can compare the distributed and the serial results.
- **Scaling study**. `python/scaling.py` measures strong and weak scaling; `analysis_scaling.ipynb` fits Amdahl's and Gustafson's laws.
- **Tests**. `test_distribution.cpp` (split of the particle indices, serial build) and `test_mpi.cpp` (sums over processes against one process, run by `ctest` with `mpirun -np 3`).

### December 2 2026: OpenMP particle push

- **Threaded push**. `pushAll` runs on several threads with OpenMP when there are at least 2048 particles; results are unchanged bit for bit. Option `PIC_USE_OPENMP` (default `ON`), linked to the driver, the tests and the Python module. See [Parallelism](#parallelism) for the profile, the scaling and the limits (Amdahl). New test `[openmp]`.

### November 26 2026: Python front end and discrete dispersion

- **Python module** (`4444ab5`). `pic_prequeijo` (pybind11, `python/bindings.cpp`) runs both modes from Python on the same headers as the driver. `HybridSimulation` is built from a `.txt` file or from keywords named like its keys, with `density`/`vth` as numbers or NumPy profiles. It advances on demand and returns snapshots, current fields, particles and energies as NumPy arrays named like the HDF5 datasets. `run_test_particles` and `wave_frequency` complete it. The run loop moved from `main.cpp` to `src/simulation.hpp`, so Python and the driver run the same code. A pytest suite, run by `ctest`, checks them bit for bit. In-memory profiles are validated like a profile file.
- **Run settings in HDF5** (`4444ab5`). Every group stores the input settings as attributes named like the `.txt` keys, and every trajectory stores its `q` and `m`. The notebooks read them instead of copying values from the input files.
- **Code structure** (`3362507`, `0fc3cf4`). `input.hpp` is split into the `Input` struct and its checks (`input.hpp`), the key=value line reader (`parse.hpp`) and the `.txt` parser (`input_file.hpp`). `hybrid_input.hpp` is renamed `hybrid_settings.hpp`. Field snapshots and test-particle trajectories have their own headers (`snapshot.hpp`, `trajectory.hpp`), shared by the HDF5 writer and Python. Repeated code is factored out (`leftNeighbour`, one `kPi`, `trajectoryColumns`, `Energies`), and the unused `initialDensity` is removed. All outputs are unchanged bit for bit.
- **Analysis notebooks** (`6c11399`). `python/pic_analysis.py` holds what the notebooks share: plot style with a fixed, colorblind-checked color order, HDF5 loading with the run settings, `mode_frequency` and `plot_wave_branches`. It has its own tests. The new `analysis_python.ipynb` scans 24 R/L eigenmodes over $kd_i = 0.25\dots3$, checks that the frequency error converges as $\Delta x^2$, and plots the ions of the ion acoustic wave in phase space against the linear solution.
- **Discrete dispersion relation** (`d4c0d01`). On the mesh the R and L waves obey $\omega^2 + (K^2 - \sigma)\,\omega - K^2 = 0$: the Yee wavenumber $K$, and the reduction $\sigma$ of the ion response by the linear shape (see [the eigenmodes](#session-3-hybrid-pic-and-periodic-boundaries) and [TESTS.md](TESTS.md)). It accounts for 98.7 to 99.9 % of the measured frequency error. It also explains an error $\propto k\,\Delta x^2$ at small $k$ that the earlier estimate $(k\Delta x)^2/4$ missed. The eigenmode tests now compare with it, with a tolerance about 17 times tighter for the R mode. In Python: `pic.discrete_wave_frequency`.
- **CI** (`8573f53`). The workflow builds the Python module, runs pytest, and uses the Node 24 versions of `actions/checkout` and `actions/setup-python` (v7).

## Next steps

- 2D/3D Yee mesh (add the y/z directions to the centering-aware operators).
