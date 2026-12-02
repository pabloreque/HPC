"""Strong and weak scaling of the MPI hybrid PIC driver.

Runs ``examples/thermal_noise.ini`` (shortened) with ``mpirun`` on an
increasing number of processes and records the wall-clock time of the
time loop printed by the driver:

- strong scaling (Amdahl): the same plasma (100 particles per cell) on
  every process count, so each process gets 1/P of the work;
- weak scaling (Gustafson): 100 particles per cell per process, so each
  process keeps the same work while the problem grows with P.

Each point is the fastest of a few repetitions: timing noise from the
operating system only ever adds time. OpenMP is limited to one thread per
process, so only MPI is measured. The results go to a JSON file read by
``analysis_scaling.ipynb``.

From ``PIC/build``::

    ../../.venv/bin/python ../python/scaling.py
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

PIC_DIR = Path(__file__).resolve().parents[1]
BASE_INPUT = PIC_DIR / "examples" / "thermal_noise.ini"
# Process counts measured: up to the 16 physical cores of the test machine.
DEFAULT_PROCESSES = (1, 2, 4, 6, 8, 12, 16)
# Time steps per run: long enough that the loop dwarfs the startup, short
# enough for the whole study to take a few minutes.
STEPS = 1000
# Particles per cell of the strong runs, and per process in the weak runs.
BASE_PARTICLES_PER_CELL = 100
REPETITIONS = 3
LOOP_TIME_PATTERN = re.compile(r"time loop: ([0-9.eE+-]+) s")


def scaled_input(directory, particles_per_cell):
    """Writes the base input with STEPS steps and the given ppc; returns its path."""
    replacements = {"steps": STEPS, "ppc": particles_per_cell}
    lines = []
    for line in BASE_INPUT.read_text().splitlines():
        key = line.partition("=")[0].strip()
        lines.append(f"{key} = {replacements[key]}" if key in replacements else line)
    path = Path(directory) / f"scaling_ppc{particles_per_cell}.ini"
    path.write_text("\n".join(lines) + "\n")
    return path


def loop_seconds(driver, input_path, processes, output_path):
    """Runs the driver on 'processes' MPI processes and returns its loop time."""
    command = ["mpirun", "-np", str(processes), str(driver), str(input_path)]
    command += [str(output_path), "/scaling"]
    environment = {**os.environ, "OMP_NUM_THREADS": "1"}
    result = subprocess.run(
        command, check=True, capture_output=True, text=True, env=environment
    )
    return float(LOOP_TIME_PATTERN.search(result.stdout).group(1))


def fastest_loop_seconds(driver, input_path, processes, output_path):
    """Smallest loop time over REPETITIONS runs."""
    return min(
        loop_seconds(driver, input_path, processes, output_path)
        for _ in range(REPETITIONS)
    )


def measure(driver, processes, particles_per_cell, directory):
    """Loop times for each process count; 'particles_per_cell(P)' sets the load."""
    output_path = Path(directory) / "scaling.h5"
    seconds = []
    for count in processes:
        input_path = scaled_input(directory, particles_per_cell(count))
        seconds.append(fastest_loop_seconds(driver, input_path, count, output_path))
        print(f"  P={count:2d}: {seconds[-1]:.3f} s")
    return seconds


def main():
    """Measures strong and weak scaling and writes them to a JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, default=PIC_DIR / "build")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--processes", type=int, nargs="+", default=DEFAULT_PROCESSES)
    args = parser.parse_args()
    driver = args.build / "pic_prequeijo"
    with tempfile.TemporaryDirectory() as directory:
        print("strong scaling (fixed problem):")
        strong = measure(
            driver, args.processes, lambda P: BASE_PARTICLES_PER_CELL, directory
        )
        print("weak scaling (fixed work per process):")
        weak = measure(
            driver, args.processes, lambda P: BASE_PARTICLES_PER_CELL * P, directory
        )
    results = {
        "processes": list(args.processes),
        "steps": STEPS,
        "base_particles_per_cell": BASE_PARTICLES_PER_CELL,
        "strong_seconds": strong,
        "weak_seconds": weak,
    }
    output = args.output or args.build / "scaling.json"
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
