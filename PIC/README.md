# PIC

A particle-in-cell code in C++17, built up over the HPC course. It has two modes:

- **Test particles**: charged particles moving in fixed, uniform electric and magnetic fields (Boris pusher). Positions and velocities are 3D; there is no grid.
- **Hybrid PIC (1D3V)**: proton ions are particles, electrons are a massless fluid, and the fields respond to the plasma. The grid is one-dimensional and periodic (only $x$); velocities and fields have three components ($x$, $y$, $z$), but depend only on $x$ ([limitations](#limitations)).

It runs from the command line or from Python, and can use OpenMP threads and MPI processes.

More documents: [THEORY.md](THEORY.md) (derivations), [TESTS.md](TESTS.md) (what each test checks), [CHANGELOG.md](CHANGELOG.md).

**Contents:** [Quick start](#quick-start) · [Input and output](#input-and-output) · [Examples](#examples) · [Python](#python) · [Model](#model) · [Numerical method](#numerical-method) · [Parallelism](#parallelism) · [Tests](#tests) · [Notebooks](#notebooks) · [Code layout](#code-layout) · [Limitations](#limitations)

## Quick start

You need CMake ≥ 3.14, a C++17 compiler and HDF5 with its C++ bindings. The first configure downloads Catch2 and pybind11, so it needs internet access.

```bash
cd PIC
mkdir -p build && cd build
cmake .. -DPython_EXECUTABLE=../../.venv/bin/python
cmake --build .
```

| CMake option (all `ON` by default) | What it adds |
|---|---|
| `PIC_BUILD_PYTHON` | The Python module (needs the Python development files, `python3-dev` on Debian/Ubuntu) |
| `PIC_USE_OPENMP` | Threads in the particle push |
| `PIC_USE_MPI` | Several processes in the command-line program |

If OpenMP or MPI is missing, CMake prints a warning and builds without it.

## Input and output

Full command: `./pic_prequeijo <input.ini> [output.h5] [group]`. The defaults are `results.h5` and `/trajectory`. The output name must end in `.h5`, and the group is a single name. Other groups of the file are kept; a group with the same name is replaced. `--help` shows the usage.

### Input

An `.ini` text file: `key = value` lines grouped in sections, with `#` comments. The order of the lines inside a section does not matter. `mode` in `[run]` chooses between the two modes:

```ini
[run]                    [run]
mode = hybrid            mode = test_particles
dt = 0.002               dt = 0.01
steps = 15000            steps = 3000

[grid]                   [fields]
nx = 64                  E = 0 0 0
length = 6.2832          B = 0 0 1

[fields]                 [particle_0]
B = 1 0 0                q = 1
                         m = 1
[ions]                   x = 0 0 0
ppc = 4                  v = 1 0 0
```

(Two files side by side.) Unknown, repeated, misplaced or missing keys stop the program with a message.

*Test particles*: one section per particle, `[particle_0]`, `[particle_1]`, ..., each with `q`, `m`, `x`, `v`. `length` is optional: it makes $x$ periodic.

*Hybrid*: `E` and particles are rejected, because the code computes both.

| Section | Key | Meaning | Default | Mode |
|---|---|---|---|---|
| `[run]` | `mode` | `hybrid` or `test_particles` | required | both |
| | `dt`, `steps` | Time step and number of steps | required | both |
| | `output_every` | Steps between snapshots | 1 | hybrid |
| | `iterations` | Corrections per step | 2 | hybrid |
| `[grid]` | `nx` | Number of cells | required | hybrid |
| | `length` | Box length | required (hybrid), unbounded (test particles) | both |
| `[fields]` | `B` | Magnetic field (hybrid: the initial one) | required | both |
| | `E` | Electric field | required | test particles |
| `[electrons]` | `Te`, `eta`, `nu` | Electron temperature, resistivity, hyper-resistivity | 0 | hybrid |
| `[ions]` | `ppc` | Protons per cell | required | hybrid |
| | `density`, `vth` | Uniform density and thermal speed | 1, 0 | hybrid |
| | `profile_file` | Initial values node by node (below) | none | hybrid |
| | `seed` | Seed of the random velocities | 1 | hybrid |
| `[wave]` | `wave_mode`, `wave_amplitude` | Initial wave: wavelengths in the box (below `nx`/2) and amplitude; needs `B = 1 0 0`, `density = 1` and no profile | no wave | hybrid |
| | `wave_branch` | `R` or `L` | `R` | hybrid |

A profile file names its columns on the first line (any of `density ux uy uz vth`, in any order) and then has exactly `nx` rows. Its path is relative to the input file. A column replaces the uniform key and cannot be combined with it. Example: `examples/density_sine_profile.dat`.

### Output

One HDF5 group per run. Its attributes are `mode` and the input settings. In every 2D dataset the first axis is time.

| Mode | Datasets | Shape |
|---|---|---|
| Test particles | `t` | (times) |
| | `q`, `m` | (particles) |
| | `x`, `y`, `z`, `vx`, `vy`, `vz` | (times × particles), also for one particle |
| Hybrid | `t`, `energy_magnetic`, `energy_kinetic`, `energy_total` | (snapshots) |
| | `x_primal`, `x_dual` | (`nx`) |
| | `Ex Ey Ez Bx By Bz n ux uy uz Ti`, each with a `centering` attribute | (snapshots × `nx`) |

- **Snapshots** are taken every `output_every` steps, plus the last step. Use a multiple of `output_every` as `steps` if the times must be evenly spaced (e.g. for a Fourier transform in time).
- **Left-out attributes**: `density` or `vth` when a profile replaces it (the initial values are in the first snapshot), and `wave_branch` when there is no wave.
- **Failures**: an output file that cannot be written is reported before the run. Results are written to `results.h5.part`, which replaces `results.h5` only once it is complete, so a failed write never damages earlier results. A hybrid run that blows up (its energy is not a finite number) stops with an error and writes nothing.

## Examples

Run any of them with `./pic_prequeijo ../examples/NAME.ini results.h5 /NAME`.

| Input | What it shows | Expected result |
|---|---|---|
| `cyclotron` | Circular motion in a uniform, static magnetic field (E = 0) | Speed constant to ~1e-15, orbit within ~6e-5 of the exact circle |
| `drift` | Circular motion plus E×B drift, in uniform, static E and B | Mean $v_y \approx -0.09996$ (exact: $-0.1$) |
| `multi_cyclotron`, `multi_drift` | The same with 4 different particles | Each within ~1e-4 of its own exact orbit; same drift for all |
| `periodic_drift` | E×B drift in a periodic box | $x$ stays in $[0, 4)$, 17 boundary crossings |
| `alfven_R`, `alfven_L` | One R or L wave | Frequency within ~0.1 % of theory, energy conserved to ~1e-10, $\nabla\cdot\vec B = 0$ exactly |
| `thermal_noise` | Waves excited by particle noise | Spectral power on the R and L curves |
| `density_sine` | Ion acoustic wave from a density bump | $\omega = 0.0999$ (theory: $k\sqrt{T_e} = 0.1$) |

## Python

The module `pic_prequeijo` runs the same C++ code as the command-line program and returns NumPy arrays. It always uses a single process. From `PIC/`:

```python
import sys; sys.path.insert(0, "build")
import numpy as np
import pic_prequeijo as pic

# Hybrid mode, from an input file or from keywords named like its keys.
# density, vth, ux, uy, uz can be arrays with one value per node.
sim = pic.HybridSimulation.from_file("examples/alfven_R.ini")
sim = pic.HybridSimulation(nx=64, length=20 * np.pi, dt=0.05, steps=2600,
                           output_every=20, B=(1, 0, 0), Te=1, ppc=100,
                           density=1 + 0.01 * np.cos(0.1 * np.arange(64) * 20 * np.pi / 64))
sim.run()               # up to steps=; sim.run(100) advances 100 more steps
h = sim.history()       # dict with the datasets of the HDF5 file (see Output)
sim.fields()            # the same quantities now
sim.particles()         # x, vx, vy, vz, weight (one value per particle)
sim.max_div_b(), sim.time, sim.step, sim.timestep_limit
sim.save("build/results.h5", "/density_sine")   # same layout as the driver

# Test-particle mode: one dict with the datasets of the HDF5 file;
# run["x"][:, 2] is x(t) of particle 2
run = pic.run_test_particles("examples/multi_drift.ini")
run = pic.run_test_particles(q=[1], m=[1], x=[[0, 0, 0]], v=[[1, 0, 0]],
                             E=(0, 0, 0), B=(0, 0, 1), dt=0.01, steps=1000)

pic.wave_frequency(k, "R")   # analytic cold-plasma branch (scalar or array k)
```

## Model

**Test particles** follow

$$\frac{d\vec v}{dt} = \frac{q}{m}\left(\vec E + \vec v \times \vec B\right), \qquad \frac{d\vec x}{dt} = \vec v.$$

**Hybrid PIC** moves the ions with the same equations and gets the fields from

$$\vec j = \nabla\times\vec B, \qquad \frac{\partial \vec B}{\partial t} = -\nabla\times\vec E, \qquad \vec E = -\left(\vec u - \frac{\vec j}{n}\right)\times\vec B - \frac{T_e \nabla n}{n} + \eta\,\vec j - \nu\,\nabla^2\vec j$$

where $n$ and $\vec u$ are the ion charge density and bulk velocity. $\vec E$ is not stepped in time: it is recomputed from Ohm's law.

- **Units**: $B_0 = n_0 = m_p = e = \mu_0 = 1$. Lengths are in ion inertial lengths $d_i$, times in $1/\Omega_{ci}$, velocities in Alfvén speeds $v_A$.
- **One dimension**: everything depends on $x$ only, so $j_x = 0$ and $B_x$ never changes. This is exact for waves along $x$, but cannot describe oblique waves or 2D/3D structures such as reconnection.
- **Hyper-resistivity** $\nu$ damps noise at the grid scale. It also acts on the ions, so it makes the L mode grow slowly ([details](THEORY.md#hyper-resistivity)).

## Numerical method

**Pusher** (`particle_boris.hpp`). Boris step: half a drift, a full velocity update, half a drift.

**Grid** (`grid.hpp`). Yee mesh: $E_x, B_y, B_z$ are stored halfway between nodes (dual); $E_y, E_z, B_x, n, \vec u$ on the nodes (primal). Every derivative is then a second-order difference between two neighbours, and $\nabla\cdot\vec B$ keeps its initial value of zero exactly.

**Particles and grid** (`grid_shape.hpp`). Each particle shares its charge between its two nearest nodes by linear interpolation. The same weights bring $\vec E$ and $\vec B$ back to the particle. For a particle of charge $q_p$ and weight $w_p$,

$$n_i = \sum_p q_p\, w_p\, S(x_p - x_i), \qquad \vec u_i = \frac{1}{n_i}\sum_p q_p\, w_p\, \vec v_p\, S(x_p - x_i).$$

The ion temperature $T_i = \langle m|\vec v - \vec u|^2\rangle/3$ is computed only for the output.

**Initial particles** (`particle_loader.hpp`). Every cell gets `ppc` evenly spaced protons. The weight $n(x_p)/$`ppc` sets the density; velocities are the bulk velocity plus a random thermal part.

**Time step** (`run_hybrid_step.hpp`). Moving the ions needs the fields at mid-step, but those depend on where the ions end up. The code guesses the new fields and then corrects the guess:

```
predict:  B* = Faraday(B^n, E^n),  E* = Ohm(moments^n, B*)
repeat `iterations` times:
    Ebar, Bbar = averages of the old fields and the guess
    particles* = Boris(particles^n, Ebar, Bbar)
    moments*   = deposit(particles*)
    B* = Faraday(B^n, Ebar),  E* = Ohm(moments*, B*)
```

Two corrections give second-order accuracy; a third costs about 50 % more and does not raise the order ([why](THEORY.md#why-two-corrections)). One correction is unstable. The program warns when `dt` is too large; for $\eta = \nu = 0$ the limit is about $n\,dx^2/(2|B_0|)$ ([stability](THEORY.md#stability-of-the-time-step)).

## Parallelism

| | OpenMP | MPI |
|---|---|---|
| Splits | The particle push, among threads | All particles, among processes |
| Memory | Shared | Each process has its own copy of the grid |
| Result | Identical for any number of threads (same executable) | Equal up to rounding |
| Run | `OMP_NUM_THREADS=4 ./pic_prequeijo ...` | `mpirun -np 4 ./pic_prequeijo ...` |

Why split the particles? In `thermal_noise` (12 800 particles, 128 cells) the push takes about 75 % of a step, the deposit 23 % and the fields 2 %.

With both, keep processes × threads at or below the number of cores. Test-particle runs use one process.

### OpenMP

Each particle only reads the fields and writes its own slot, so threads never write to the same place. Below 2048 particles the push stays serial, because starting the threads costs more than it saves. Threads take particles in blocks of 256, so fast cores can do more blocks than slow ones.

| Threads | 1 | 4 | 8 | 16 | 22 |
|---|---|---|---|---|---|
| `thermal_noise` time loop (s) | 3.7 | 2.3 | 2.2 | 2.4 | 2.6 |

The gain stops near 1.7× because the deposit stays serial: threads would add to the same nodes at once.

### MPI

Each process moves and deposits its own particles. `MPI_Allreduce` then adds up the partial moments, and **every process solves the fields on the whole grid**.

Why not solve the fields on one process only?

- **Less communication**: one `Allreduce` instead of collecting the moments and sending the fields back.
- **Little to gain**: the field solve is only about 2 % of a step.
- **Simpler code**: the field equations are the same as in the serial program.

The limit of this choice is grid size. A large 2D/3D grid would have to be split too, with ghost nodes (copies of the neighbour's edge values) and particles sent between processes.

Every process creates the same initial particles from the same seed and keeps its share, so the initial particles do not depend on the number of processes. Later, sums are added in a different order, which changes the rounding: comparing 1 and 4 processes, $B_y$ in `thermal_noise` differs by up to ~$10^{-10}$ (relative) at the end of the run.

### Scaling

`python/scaling.py` (run from `build/`) times 1000 steps of `thermal_noise` and writes `build/scaling.json`; `analysis_scaling.ipynb` compares it with Amdahl's and Gustafson's laws. Measured on an Intel Core Ultra 7 155H (6 fast P-cores, 8 E-cores, 2 low-power cores), one thread per process:

| Processes | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| Speedup, same problem | 1 | 1.7 | 3.1 | 4.1 | 3.7 | 3.9 | 3.7 |
| Efficiency, problem grows with processes | 1 | 0.84 | 0.80 | 0.60 | 0.39 | 0.31 | 0.20 |

These are the best times of three measurements, which vary: the speedup on 6 processes was between 3.4 and 4.1.

- **Up to 6 processes** (all on P-cores) Amdahl's law fits with a parallel fraction of 0.90, below the 0.98 of the profile. Likely causes, not measured separately: communication, lower clock speed with many busy cores, and shared memory.
- **Beyond 6** the speedup stalls. Slower cores join with the same number of particles, so the fast ones probably wait for them.

## Tests

`ctest --output-on-failure` (from `build/`) runs the Catch2 suite, the MPI checks (on 3 processes) and the Python tests. [TESTS.md](TESTS.md) explains the physics and tolerance of each one. GitHub Actions also checks the formatting and runs every example on each push.

## Notebooks

Build first, with the Python module.

| Notebook | Shows | Needs |
|---|---|---|
| `analysis_session_2.ipynb` | Test-particle orbits against theory | `build/results.h5` |
| `analysis_session_3.ipynb` | Periodic drift, R/L waves, thermal spectrum | `build/results.h5` |
| `analysis_python.ipynb` | Wave frequency scan, convergence, ion phase space | nothing else |
| `analysis_scaling.ipynb` | MPI scaling | `build/scaling.json` |

For the two session notebooks, run the examples they plot first. Shared plotting and loading code is in `python/pic_analysis.py`.

## Code layout

| Where | What |
|---|---|
| `src/input*.hpp` | Reading and checking the input; every key is defined in `input_settings.hpp` |
| `src/grid*.hpp` | Mesh, particle–grid transfers (`grid_shape.hpp`), field equations (`grid_fields.hpp`) |
| `src/particle*.hpp` | Pusher, initial particles, test-particle orbits |
| `src/run*.hpp` | Time step, run loop shared with Python, MPI |
| `src/output*.hpp` | Snapshots, energies, HDF5 |
| `src/main.cpp`, `vector3.hpp` | Main program, 3D vectors |
| `python/bindings*` | Python module |
| `python/test_*.py`, `conftest.py` | Python tests: module, driver, notebook helpers |
| `python/pic_analysis.py`, `scaling.py` | Notebook helpers, scaling script |
| `tests/` | Catch2 tests |
| `examples/` | Input files (`.ini`) and data files (`.dat`) |

## Limitations

- **One space dimension**. The hybrid mode cannot describe oblique waves or 2D/3D structures such as reconnection.
