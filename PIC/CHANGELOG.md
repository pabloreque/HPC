# Changelog

Sessions 2 and 3 are described in the [README](README.md) (tags `session-2` and `session-3-unstable`). Later work:

## December 2 2026: Review, part 7c (notebooks and timings)

- The notebooks are run again with the current code, and `analysis_session_3.ipynb` uses the saved energies. The profile, OpenMP and MPI timings are measured again.

## December 2 2026: Review, part 7b (Python files)

- **Split by topic**, without changes to the code: `bindings.cpp` into `bindings_arrays`, `bindings_hybrid`, `bindings_particles` and `bindings_waves`, and `test_bindings.py` into `test_hybrid`, `test_particles`, `test_waves` and `test_driver`.

## December 2 2026: Review, part 7a (Python interface)

- **Same names everywhere**. `particles()` returns `x`, `vx`, `vy`, `vz`, `weight` instead of `v`, and `energies()` is removed (`fields()` has the energies).
- **Checks**. `save()` rejects the same file and group names as the driver, and the wave frequencies reject $k \le 0$.

## December 2 2026: Review, part 6 (MPI and main program)

- **Safe writes**. The output is written to a `.part` copy that replaces the file only once it is complete. Before, a write that failed made the whole file unreadable, with every earlier run in it. Saving needs room for both copies, and a `.part` left by an interrupted run must be deleted.
- **Simplification**. `--group` is removed (give the group after the output file), and `main` handles every error in one place, with HDF5's reason.
- **Tests**. Saving twice, failed and interrupted writes, and the driver on 2 processes.

## December 2 2026: Source files grouped by name

- The files of `src/` are renamed with the prefix of their group (`input`, `grid`, `particle`, `run`, `output`), without any change to the code. Older entries use the old names.

## December 2 2026: Review, part 5c (output format)

- **One layout for test particles**. One or several particles are saved as `(times × particles)` tables with a single `t`, and `q`, `m` as arrays; `run_test_particles` returns the same as a dict. Old HDF5 files must be generated again.
- **Energies saved**. Every snapshot of a hybrid run has `energy_magnetic`, `energy_kinetic` and `energy_total`.
- **`mode` attribute** in every group, and the same screen messages in both modes.

## December 2 2026: Review, part 5b (input format)

- **Input files are `.ini`**. Keys are grouped in sections, `mode = hybrid` or `mode = test_particles` is explicit, and each particle has its own `[particle_N]` section, so the order of the lines no longer matters. Old `.txt` inputs must be converted; the examples are. Repeated, misplaced and incomplete entries are errors, and all missing keys are listed at once.
- **One table of settings** (`src/settings_table.hpp`). The file reader, the Python keywords and the HDF5 attributes share it, instead of defining every key three times.
- **Same names everywhere**. The profile column `n` is now `density`, and Python takes `ux`, `uy`, `uz` instead of `bulk_velocity`. A wave needs `wave_amplitude`, and `wave_branch` needs a wave.

## December 2 2026: Review, part 5a (checks of input and output)

- **Output checked first**. A missing folder or a file that is not HDF5 is reported before the run, not after it.
- **Command line**. The output file must end in `.h5`, the group must be one name, and `--help` prints the usage. Before, `out.hdf5` became a group of `results.h5`, and the second of two `.h5` files silently replaced the first.
- **Python**. NaN and infinite values are rejected, and a value of the wrong type raises a readable `TypeError`.

## December 2 2026: Review, part 4 (time step and run loop)

- **Last step saved**. The driver and `save()` also write the last step when `steps` is not a multiple of `output_every`; that last interval is then shorter than the others. `history()` does not change.
- **Blown-up runs stay put**. Calling `run()` again after a blow-up repeats the error instead of advancing.
- **Tests**. Wrap in the push, energies and div B by hand, the timestep limit with another density and field, the saved times and the single-correction warning.

## December 2 2026: Review, part 3 (field solver and initial load)

- **Time step warning**. `timestepLimit` includes the resistivity `eta`; before, a large `eta` could blow up without a warning.
- **Unresolved waves rejected**. `wave_mode` must be below `nx/2`; before, the grid silently held a different wave.
- **Tests**. Ohm's law against values computed by hand, the stability limit with `eta`, the seed, the independence of the velocity components and the minimum density.
- **Simplification**. `negated` is removed, and the constructor parameters of `ParticleLoader` no longer hide its members.

## December 2 2026: Review, part 2 (interpolation and deposit)

- **Faster push**. `gatherFields` computes the linear weights once per centering instead of once per field component. Results are the same bit for bit.
- **Simplification**. A vector `scatter` replaces repeated lines in the two deposits. The wave theory (`meanShapeOverlap`, `shapeResponseDeficit`) moves from `shape.hpp` to `loader.hpp`, its only user.
- **Tests**. New checks of `gatherFields` and of empty cells.

## December 2 2026: Review, part 1 (vectors, grid, pusher, trajectories)

- **Blow-ups are reported**. A hybrid run whose energy is not finite now stops with an error, checked at every snapshot and after the last step. The driver exits with code 1 and writes nothing; Python raises `RuntimeError`. Before, the run ended normally with NaN in its output. `wrapPosition` no longer turns NaN into `x = 0`.
- **Infinite box rejected**. `makeGrid` requires a finite length.
- **Simplification**. `wrapPeriodicX` and `applyPeriodicX` are removed; their callers use `wrapPosition`. Valid runs give the same results bit for bit.

## December 2 2026: MPI particle decomposition and scaling study

- **MPI** (`src/distribution.hpp`). With `mpirun -np P`, the driver splits the particles among P processes; the moments, ion temperature and kinetic energy are summed with `MPI_Allreduce`, and every process solves the fields on the full grid (see [Parallelism](README.md#parallelism) for why). Rank 0 prints and writes. The driver prints the wall-clock time of the time loop. Option `PIC_USE_MPI` (default `ON`); the Python module stays single-process. `depositMoments` and `depositTemperature` are split into local deposit, sum over processes and final division, so the tests can compare the distributed and the serial results.
- **Scaling study**. `python/scaling.py` measures strong and weak scaling; `analysis_scaling.ipynb` fits Amdahl's and Gustafson's laws.
- **Tests**. `test_distribution.cpp` (split of the particle indices, serial build) and `test_mpi.cpp` (sums over processes against one process, run by `ctest` with `mpirun -np 3`).

## December 2 2026: OpenMP particle push

- **Threaded push**. `pushAll` runs on several threads with OpenMP when there are at least 2048 particles; with one executable, the results are identical for any number of threads. Option `PIC_USE_OPENMP` (default `ON`), linked to the driver, the tests and the Python module. See [Parallelism](README.md#parallelism) for the profile, the scaling and the limits (Amdahl). New test `[openmp]`.

## November 26 2026: Python front end and discrete dispersion

- **Python module** (`4444ab5`). `pic_prequeijo` (pybind11, `python/bindings.cpp`) runs both modes from Python on the same headers as the driver. `HybridSimulation` is built from a `.txt` file or from keywords named like its keys, with `density`/`vth` as numbers or NumPy profiles. It advances on demand and returns snapshots, current fields, particles and energies as NumPy arrays named like the HDF5 datasets. `run_test_particles` and `wave_frequency` complete it. The run loop moved from `main.cpp` to `src/simulation.hpp`, so Python and the driver run the same code. A pytest suite, run by `ctest`, checks them bit for bit. In-memory profiles are validated like a profile file.
- **Run settings in HDF5** (`4444ab5`). Every group stores the input settings as attributes named like the `.txt` keys, and every trajectory stores its `q` and `m`. The notebooks read them instead of copying values from the input files.
- **Code structure** (`3362507`, `0fc3cf4`). `input.hpp` is split into the `Input` struct and its checks (`input.hpp`), the key=value line reader (`parse.hpp`) and the `.txt` parser (`input_file.hpp`). `hybrid_input.hpp` is renamed `hybrid_settings.hpp`. Field snapshots and test-particle trajectories have their own headers (`snapshot.hpp`, `trajectory.hpp`), shared by the HDF5 writer and Python. Repeated code is factored out (`leftNeighbour`, one `kPi`, `trajectoryColumns`, `Energies`), and the unused `initialDensity` is removed. All outputs are unchanged bit for bit.
- **Analysis notebooks** (`6c11399`). `python/pic_analysis.py` holds what the notebooks share: plot style with a fixed, colorblind-checked color order, HDF5 loading with the run settings, `mode_frequency` and `plot_wave_branches`. It has its own tests. The new `analysis_python.ipynb` scans 24 R/L eigenmodes over $kd_i = 0.25\dots3$, checks that the frequency error converges as $\Delta x^2$, and plots the ions of the ion acoustic wave in phase space against the linear solution.
- **Discrete dispersion relation** (`d4c0d01`). On the mesh the R and L waves obey $\omega^2 + (K^2 - \sigma)\,\omega - K^2 = 0$: the Yee wavenumber $K$, and the reduction $\sigma$ of the ion response by the linear shape (see [THEORY.md](THEORY.md#dispersion-on-the-mesh) and [TESTS.md](TESTS.md)). It accounts for 98.7 to 99.9 % of the measured frequency error. It also explains an error $\propto k\,\Delta x^2$ at small $k$ that the earlier estimate $(k\Delta x)^2/4$ missed. The eigenmode tests now compare with it, with a tolerance about 17 times tighter for the R mode. In Python: `pic.discrete_wave_frequency`.
- **CI** (`8573f53`). The workflow builds the Python module, runs pytest, and uses the Node 24 versions of `actions/checkout` and `actions/setup-python` (v7).
