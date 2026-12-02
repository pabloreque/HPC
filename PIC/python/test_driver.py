"""Tests of the C++ driver: example inputs, command line, saving and MPI."""

import configparser
import resource
import shutil
import signal
import subprocess

import h5py
import numpy as np
import pytest

import pic_prequeijo as pic
from conftest import (
    EXAMPLES_DIR,
    assert_same_arrays,
    blow_up_input,
    read_group,
    run_driver,
    shortened_input,
)


@pytest.mark.parametrize(
    "path", sorted(EXAMPLES_DIR.glob("*.ini")), ids=lambda p: p.stem
)
def test_examples_are_standard_ini_files(path):
    parser = configparser.ConfigParser()
    parser.read(path)
    assert parser["run"]["mode"] in ("hybrid", "test_particles")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["out.hdf5"], "'out.hdf5' must end in .h5"),
        (["a.h5", "/run", "b.h5"], "unexpected argument 'b.h5'"),
        (["a.h5", "/x/y"], "bad group '/x/y'"),
        (["a.h5", "/"], "bad group '/'"),
        (["a.h5", "--group"], "unknown option '--group'"),
        (["nodir/a.h5"], "does not exist"),
        (["text.h5"], "as an HDF5 file"),
    ],
)
def test_bad_command_line_fails_before_running(tmp_path, driver, arguments, message):
    (tmp_path / "text.h5").write_text("not HDF5")
    before = sorted(tmp_path.iterdir())
    result = subprocess.run(
        [driver, EXAMPLES_DIR / "alfven_R.ini", *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert message in result.stderr
    # Nothing ran and nothing was written.
    assert result.stdout == ""
    assert sorted(tmp_path.iterdir()) == before


def run_output(command, **options):
    """Runs a command that must succeed and returns what it prints."""
    result = subprocess.run(
        command, check=True, capture_output=True, text=True, **options
    )
    return result.stdout


def test_saving_keeps_other_groups_and_replaces_its_own(tmp_path, driver):
    output = tmp_path / "runs.h5"
    run_driver(driver, shortened_input(tmp_path, "cyclotron.ini"), output, "/other")
    other = read_group(output, "/other")[0]
    for steps in (20, 40):
        input_path = shortened_input(tmp_path, "alfven_R.ini", steps=steps)
        run_driver(driver, input_path, output, "/run")
        datasets, settings = read_group(output, "/run")
        assert settings["steps"] == steps
        assert datasets["t"][-1] == pytest.approx(steps * settings["dt"])
    assert_same_arrays(other, read_group(output, "/other")[0])
    assert sorted(path.name for path in tmp_path.glob("runs*")) == ["runs.h5"]


def limit_file_size():
    """Makes writes beyond 200 kB fail in a child process, like a full disk."""
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (200_000, 200_000))


# No previous file, one below the size limit (the new run does not fit), and
# one above it (not even its copy fits).
@pytest.mark.parametrize("old_steps", [None, 10, 10_000])
def test_failed_write_keeps_the_previous_results(tmp_path, driver, old_steps):
    output = tmp_path / "runs.h5"
    if old_steps is not None:
        old = shortened_input(tmp_path, "cyclotron.ini", steps=old_steps)
        run_driver(driver, old, output, "/old")
    before = output.read_bytes() if output.exists() else None
    result = subprocess.run(
        [driver, EXAMPLES_DIR / "alfven_R.ini", output, "/run"],
        capture_output=True,
        text=True,
        preexec_fn=limit_file_size,
        restore_signals=False,
    )
    assert result.returncode == 1
    assert "error: cannot write" in result.stderr
    assert (output.read_bytes() if output.exists() else None) == before
    assert not (tmp_path / "runs.h5.part").exists()


def test_saving_through_a_link_replaces_the_file_it_points_to(tmp_path, driver):
    target, link = tmp_path / "target.h5", tmp_path / "link.h5"
    input_path = shortened_input(tmp_path, "cyclotron.ini", steps=10)
    run_driver(driver, input_path, target, "/first")
    link.symlink_to(target)
    run_driver(driver, input_path, link, "/second")
    assert link.is_symlink()
    with h5py.File(target, "r") as file:
        assert sorted(file) == ["first", "second"]


def test_interrupted_write_is_reported_before_running(tmp_path, driver):
    output = tmp_path / "runs.h5"
    partial = tmp_path / "runs.h5.part"
    partial.write_text("left by another run")
    result = subprocess.run(
        [driver, EXAMPLES_DIR / "alfven_R.ini", output, "/run"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "runs.h5.part' exists" in result.stderr
    assert result.stdout == ""
    assert partial.read_text() == "left by another run"


@pytest.fixture
def mpi_command(driver):
    """Command that runs the driver on 2 MPI processes."""
    linked = run_output(["ldd", driver])
    if "libmpi" not in linked or shutil.which("mpirun") is None:
        pytest.skip("the driver is built without MPI")
    return ["mpirun", "-np", "2", driver]


def test_only_one_process_prints_and_saves(tmp_path, mpi_command):
    input_path = shortened_input(tmp_path, "alfven_R.ini")
    printed = run_output([*mpi_command, input_path, tmp_path / "runs.h5", "/run"])
    # 64 cells with 4 particles, counted over both processes.
    assert printed.count("hybrid: nx=64 particles=256 steps=200 processes=2") == 1
    assert printed.count("Wrote") == 1
    sim = pic.HybridSimulation.from_file(input_path)
    sim.run()
    saved, _ = read_group(tmp_path / "runs.h5", "/run")
    assert np.allclose(saved["By"], sim.history()["By"], rtol=0, atol=1e-12)


def test_only_one_process_runs_test_particles(tmp_path, mpi_command):
    input_path = shortened_input(tmp_path, "cyclotron.ini")
    printed = run_output([*mpi_command, input_path, tmp_path / "runs.h5", "/run"])
    assert printed.count("test_particles:") == 1
    assert printed.count("Wrote") == 1


def test_help_prints_the_usage(driver):
    result = subprocess.run([driver, "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.startswith("Usage:")


def test_blow_up_fails_the_driver_without_output(tmp_path, driver):
    output = tmp_path / "driver.h5"
    result = subprocess.run(
        [driver, blow_up_input(tmp_path, 30), output, "/run"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "error: simulation blew up" in result.stderr
    assert not output.exists()
