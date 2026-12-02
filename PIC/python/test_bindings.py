"""Tests of the pic_prequeijo Python module (pybind11 bindings).

The physics is validated by the Catch2 suite (TESTS.md). These tests only
check the bridge: that Python runs exactly what the C++ driver runs (same
input, same seed, hence bit-identical arrays), that NumPy profiles are
loaded like a profile file, and that bad arguments raise clean errors.
"""

import configparser
import re
import resource
import shutil
import signal
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

import pic_prequeijo as pic
from conftest import PIC_DIR

EXAMPLES_DIR = PIC_DIR / "examples"
# Steps of the shortened example runs: enough for several snapshots.
SHORT_STEPS = 200
# Relative round-off allowed when C++ and NumPy evaluate the same formula.
ROUND_OFF = 4 * np.finfo(float).eps


# --- Helpers --------------------------------------------------------------------------


def with_values(text, **values):
    """Input file content with the values of some keys replaced."""
    for key, value in values.items():
        text, count = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
        assert count == 1, key
    return text


def shortened_input(tmp_path, example, **values):
    """Copies an example input into tmp_path with steps (and 'values') replaced."""
    values = {"steps": SHORT_STEPS} | values
    path = tmp_path / example
    path.write_text(with_values((EXAMPLES_DIR / example).read_text(), **values))
    return path


def input_value(input_path, key):
    """Value of 'key' in an input file, as a float, read by configparser."""
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(input_path)
    sections = [name for name in parser.sections() if key in parser[name]]
    return float(parser[sections[0]][key])


def run_driver(driver, input_path, output_path, group):
    """Runs the C++ driver on one input into one HDF5 group."""
    subprocess.run(
        [driver, input_path, output_path, group], check=True, capture_output=True
    )


def read_group(path, group):
    """Reads the datasets (not the subgroups) and attributes of one HDF5 group."""
    with h5py.File(path, "r") as file:
        node = file[group]
        datasets = {
            key: item[()]
            for key, item in node.items()
            if isinstance(item, h5py.Dataset)
        }
        attributes = dict(node.attrs)
    return datasets, attributes


def assert_same_arrays(expected, actual):
    """Asserts two dicts hold the same keys and bit-identical values."""
    assert expected.keys() == actual.keys()
    for key in expected:
        assert np.array_equal(expected[key], actual[key]), key


# --- Hybrid runs ----------------------------------------------------------------------


def test_hybrid_history_matches_driver(tmp_path, driver):
    input_path = shortened_input(tmp_path, "alfven_R.ini")
    run_driver(driver, input_path, tmp_path / "driver.h5", "/run")
    driver_datasets, driver_attributes = read_group(tmp_path / "driver.h5", "/run")

    sim = pic.HybridSimulation.from_file(input_path)
    sim.run()
    assert_same_arrays(driver_datasets, sim.history())
    assert driver_attributes["mode"] == "hybrid"

    sim.save(tmp_path / "python.h5", "/run")
    python_datasets, python_attributes = read_group(tmp_path / "python.h5", "/run")
    assert_same_arrays(driver_datasets, python_datasets)
    assert_same_arrays(driver_attributes, python_attributes)


def test_save_includes_the_last_step(tmp_path, driver):
    # 200 steps with a snapshot every 30: step 200 is not one of them.
    input_path = shortened_input(tmp_path, "alfven_L.ini")
    assert SHORT_STEPS % input_value(input_path, "output_every") != 0
    run_driver(driver, input_path, tmp_path / "driver.h5", "/run")
    sim = pic.HybridSimulation.from_file(input_path)
    sim.run()
    sim.save(tmp_path / "python.h5", "/run")
    saved, _ = read_group(tmp_path / "driver.h5", "/run")
    assert_same_arrays(saved, read_group(tmp_path / "python.h5", "/run")[0])
    assert saved["t"][-1] == sim.time
    assert np.array_equal(saved["By"][-1], sim.fields()["By"])
    assert len(sim.history()["t"]) == len(saved["t"]) - 1


def test_run_defaults_to_the_input_steps(tmp_path):
    input_path = shortened_input(tmp_path, "alfven_L.ini")
    sim = pic.HybridSimulation.from_file(input_path)
    sim.run(SHORT_STEPS // 2)
    sim.run()
    assert sim.step == SHORT_STEPS
    sim.run()
    assert sim.step == SHORT_STEPS
    assert sim.time == SHORT_STEPS * input_value(input_path, "dt")


def test_current_state_matches_last_snapshot(tmp_path):
    sim = pic.HybridSimulation.from_file(shortened_input(tmp_path, "alfven_R.ini"))
    sim.run()
    history, fields = sim.history(), sim.fields()
    assert fields["t"] == history["t"][-1]
    for name in ("Ex", "Ey", "Ez", "Bx", "By", "Bz", "n", "ux", "uy", "uz", "Ti"):
        assert np.array_equal(fields[name], history[name][-1]), name
    total = fields["energy_magnetic"] + fields["energy_kinetic"]
    assert fields["energy_total"] == total
    for name in ("energy_magnetic", "energy_kinetic", "energy_total"):
        assert fields[name] == history[name][-1]


def test_particles_match_the_grid_moments():
    sim = pic.HybridSimulation(**(VALID_HYBRID | {"vth": 0.1, "uz": np.full(8, 0.5)}))
    particles = sim.particles()
    assert {values.shape for values in particles.values()} == {(16,)}
    dx = VALID_HYBRID["length"] / VALID_HYBRID["nx"]
    speed2 = particles["vx"] ** 2 + particles["vy"] ** 2 + particles["vz"] ** 2
    kinetic = 0.5 * np.sum(particles["weight"] * speed2) * dx
    fields = sim.fields()
    assert kinetic == pytest.approx(fields["energy_kinetic"], rel=1e-13)
    for name in ("x", "y", "z"):
        flux = np.sum(particles["weight"] * particles["v" + name])
        expected = np.sum(fields["n"] * fields["u" + name])
        assert flux == pytest.approx(expected, rel=1e-13)


@pytest.mark.parametrize(
    ("name", "group", "message"),
    [
        ("a.hdf5", "/run", "must end in .h5"),
        ("a.h5", "", "bad group ''"),
        ("a.h5", "/x/y", "bad group '/x/y'"),
    ],
)
def test_save_rejects_the_names_the_driver_rejects(tmp_path, name, group, message):
    sim = pic.HybridSimulation(**VALID_HYBRID)
    with pytest.raises(ValueError, match=message):
        sim.save(tmp_path / name, group)
    assert list(tmp_path.iterdir()) == []


# Small profile setup written both as a .txt + profile file and as NumPy
# arrays: the two loads must give bit-identical runs.
PROFILE_NX = 16
PROFILE_LENGTH = 8.0
PROFILE_SETTINGS = dict(
    nx=PROFILE_NX,
    length=PROFILE_LENGTH,
    dt=0.01,
    steps=20,
    output_every=5,
    B=(1.0, 0.0, 0.0),
    Te=0.5,
    ppc=8,
    seed=7,
)


def profile_columns():
    """Initial n, ux, uy, uz, vth on the primal nodes of the profile setup."""
    phase = 2 * np.pi * np.arange(PROFILE_NX) / PROFILE_NX
    return {
        "density": 1.0 + 0.1 * np.cos(phase),
        "ux": 0.01 * np.sin(phase),
        "uy": 0.02 * np.cos(phase),
        "uz": np.zeros(PROFILE_NX),
        "vth": 0.1 + 0.05 * np.sin(phase),
    }


def write_profile_input(tmp_path):
    """Writes the profile setup as an input file plus its profile file."""
    columns = profile_columns()
    table = np.column_stack(list(columns.values()))
    np.savetxt(
        tmp_path / "profile.txt",
        table,
        header=" ".join(columns),
        comments="",
        fmt="%.17g",
    )
    sections = {
        "run": {"mode": "hybrid"},
        "grid": {},
        "fields": {},
        "ions": {},
        "electrons": {},
    }
    section_of = {"nx": "grid", "length": "grid", "B": "fields"}
    section_of |= {"ppc": "ions", "seed": "ions", "Te": "electrons"}
    for key, value in PROFILE_SETTINGS.items():
        sections[section_of.get(key, "run")][key] = value
    sections["fields"]["B"] = "1 0 0"
    sections["ions"]["profile_file"] = "profile.txt"
    lines = []
    for name, values in sections.items():
        lines += [f"[{name}]"] + [f"{key} = {value}" for key, value in values.items()]
    path = tmp_path / "input.ini"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_numpy_profiles_match_profile_file(tmp_path):
    from_file = pic.HybridSimulation.from_file(write_profile_input(tmp_path))
    columns = profile_columns()
    from_arrays = pic.HybridSimulation(
        **PROFILE_SETTINGS,
        **columns,
    )
    from_file.run()
    from_arrays.run()
    assert_same_arrays(from_file.history(), from_arrays.history())


VALID_HYBRID = dict(nx=8, length=1.0, dt=1e-3, B=(1, 0, 0), ppc=2)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"density": np.ones(3)}, ValueError, "profile 'density' needs nx=8"),
        ({"vth": -np.ones(8)}, ValueError, "vth must be >= 0"),
        ({"ux": np.zeros(8), "uy": np.zeros(7)}, ValueError, "same length"),
        ({"ppc": 0}, ValueError, "ppc must be > 0"),
        ({"wave_branch": "X"}, ValueError, "expected R or L"),
        ({"wave_branch": "R"}, ValueError, "wave_branch needs wave_mode > 0"),
        ({"wave_mode": 1}, ValueError, "wave_mode needs wave_amplitude"),
        ({"E": (0, 0, 0)}, TypeError, "unexpected keyword argument 'E'"),
        ({"profile_file": "p"}, TypeError, "unexpected keyword argument"),
        (
            {"wave_mode": 1, "wave_amplitude": 0.1, "density": np.ones(8)},
            ValueError,
            "uniform moments",
        ),
        ({"dt": np.inf}, ValueError, "dt must be finite"),
        ({"B": (np.nan, 0, 0)}, ValueError, "B must be finite"),
        ({"Te": np.inf}, ValueError, "Te must be finite"),
        ({"eta": np.inf}, ValueError, "eta must be finite"),
        ({"nu": np.inf}, ValueError, "nu must be finite"),
        ({"density": np.inf}, ValueError, "density must be finite"),
        ({"vth": np.inf}, ValueError, "vth must be finite"),
        ({"density": np.full(8, np.inf)}, ValueError, "density must be finite"),
        ({"uz": np.full(8, np.nan)}, ValueError, "u must be finite"),
        ({"wave_mode": 1, "wave_amplitude": np.nan}, ValueError, "must be finite"),
        ({"steps": 2.5}, TypeError, "bad type for 'steps': 2.5"),
        ({"nx": "8"}, TypeError, "bad type for 'nx': '8'"),
        ({"foo": 1}, TypeError, "unexpected keyword argument 'foo'"),
    ],
)
def test_bad_hybrid_arguments_raise(changes, error, message):
    with pytest.raises(error, match=message):
        pic.HybridSimulation(**(VALID_HYBRID | changes))


def test_missing_hybrid_key_raises():
    settings = dict(VALID_HYBRID)
    del settings["ppc"]
    with pytest.raises(
        ValueError, match="missing required keys for mode = hybrid: ppc"
    ):
        pic.HybridSimulation(**settings)


@pytest.mark.parametrize(
    "path", sorted(EXAMPLES_DIR.glob("*.ini")), ids=lambda p: p.stem
)
def test_examples_are_standard_ini_files(path):
    parser = configparser.ConfigParser()
    parser.read(path)
    assert parser["run"]["mode"] in ("hybrid", "test_particles")


def test_unstable_settings_warn():
    with pytest.warns(RuntimeWarning, match="exceeds the stability limit"):
        sim = pic.HybridSimulation(**(VALID_HYBRID | {"dt": 1.0}))
    assert sim.timestep_limit < 1.0


def test_infinite_length_raises():
    with pytest.raises(ValueError, match="length must be finite"):
        pic.HybridSimulation(**(VALID_HYBRID | {"length": float("inf")}))


def blow_up_input(tmp_path, output_every):
    """Short wave input whose dt is 100 times above the stability limit."""
    return shortened_input(tmp_path, "alfven_L.ini", dt=0.5, output_every=output_every)


# The second value takes no snapshot: only the check after the last step sees it.
@pytest.mark.parametrize("output_every", [30, 2 * SHORT_STEPS])
@pytest.mark.filterwarnings("ignore:dt=:RuntimeWarning")
def test_blow_up_raises(tmp_path, output_every):
    sim = pic.HybridSimulation.from_file(blow_up_input(tmp_path, output_every))
    with pytest.raises(RuntimeError, match="blew up"):
        sim.run()
    assert all(np.isfinite(values).all() for values in sim.history().values())


@pytest.mark.filterwarnings("ignore:dt=:RuntimeWarning")
def test_blown_up_run_does_not_advance(tmp_path):
    sim = pic.HybridSimulation.from_file(blow_up_input(tmp_path, 30))
    with pytest.raises(RuntimeError, match="blew up"):
        sim.run()
    step = sim.step
    with pytest.raises(RuntimeError, match=f"at step {step} "):
        sim.run()
    assert sim.step == step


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


def test_wrong_mode_file_raises():
    with pytest.raises(ValueError, match="use run_test_particles"):
        pic.HybridSimulation.from_file(EXAMPLES_DIR / "cyclotron.ini")
    with pytest.raises(ValueError, match="use HybridSimulation"):
        pic.run_test_particles(EXAMPLES_DIR / "alfven_R.ini")


# --- Test particles -------------------------------------------------------------------


@pytest.mark.parametrize("example", ["cyclotron.ini", "multi_drift.ini"])
def test_test_particles_match_driver(tmp_path, driver, example):
    input_path = shortened_input(tmp_path, example)
    run_driver(driver, input_path, tmp_path / "driver.h5", "/run")
    datasets, attributes = read_group(tmp_path / "driver.h5", "/run")
    run = pic.run_test_particles(input_path)
    assert_same_arrays(datasets, run)
    assert attributes["mode"] == "test_particles"
    # One particle has the same layout as several.
    assert run["x"].shape == (SHORT_STEPS + 1, len(run["q"]))


def test_test_particle_arrays_match_file(tmp_path, driver):
    input_path = shortened_input(tmp_path, "multi_cyclotron.ini")
    run_driver(driver, input_path, tmp_path / "driver.h5", "/run")
    _, settings = read_group(tmp_path / "driver.h5", "/run")
    from_file = pic.run_test_particles(input_path)
    from_arrays = pic.run_test_particles(
        q=from_file["q"],
        m=from_file["m"],
        x=np.column_stack([from_file[name][0] for name in ("x", "y", "z")]),
        v=np.column_stack([from_file[name][0] for name in ("vx", "vy", "vz")]),
        E=settings["E"],
        B=settings["B"],
        dt=settings["dt"],
        steps=settings["steps"],
    )
    assert_same_arrays(from_file, from_arrays)


def test_test_particle_tables_keep_each_particle_apart():
    # No fields: particle p moves in a straight line at its own velocity.
    x = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    v = np.array([[1.0, 2.0, 3.0], [-4.0, -5.0, -6.0]])
    run = pic.run_test_particles(
        q=[1, -1], m=[1, 2], x=x, v=v, E=(0, 0, 0), B=(0, 0, 0), dt=0.5, steps=3
    )
    assert np.array_equal(run["q"], [1, -1])
    assert np.array_equal(run["m"], [1, 2])
    for axis, name in enumerate("xyz"):
        expected = x[:, axis] + v[:, axis] * run["t"][:, None]
        assert np.array_equal(run[name], expected)
        assert np.array_equal(run["v" + name], np.tile(v[:, axis], (4, 1)))


def test_bad_test_particle_arguments_raise():
    common = dict(E=(0, 0, 0), B=(0, 0, 1), dt=0.1, steps=1)
    with pytest.raises(ValueError, match="m must be > 0"):
        pic.run_test_particles(q=[1], m=[0], x=[[0, 0, 0]], v=[[1, 0, 0]], **common)
    with pytest.raises(ValueError, match="same number of particles"):
        pic.run_test_particles(q=[1, 1], m=[1], x=[[0, 0, 0]], v=[[1, 0, 0]], **common)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dt": np.inf}, "dt must be finite"),
        ({"q": [np.nan]}, "q must be finite"),
        ({"v": [[np.inf, 0, 0]]}, "v must be finite"),
        ({"E": (np.nan, 0, 0)}, "E must be finite"),
    ],
)
def test_test_particle_values_must_be_finite(changes, message):
    valid = dict(q=[1], m=[1], x=[[0, 0, 0]], v=[[1, 0, 0]], steps=1)
    valid |= dict(E=(0, 0, 0), B=(0, 0, 1), dt=0.1)
    with pytest.raises(ValueError, match=message):
        pic.run_test_particles(**(valid | changes))


# --- Command line ---------------------------------------------------------------------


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


# --- Analytic references --------------------------------------------------------------


def test_wave_frequency_at_k_di_1():
    golden_ratio = (1 + np.sqrt(5)) / 2
    assert pic.wave_frequency(1.0, "L") == pytest.approx(
        golden_ratio - 1, rel=ROUND_OFF
    )
    assert pic.wave_frequency(1.0, "R") == pytest.approx(-golden_ratio, rel=ROUND_OFF)
    k = np.linspace(0.1, 3.0, 12).reshape(3, 4)
    assert pic.wave_frequency(k, "R").shape == k.shape


@pytest.mark.parametrize("k", [0.0, -1.0, np.nan, [1.0, 0.0]])
def test_wave_frequencies_need_positive_wavenumbers(k):
    with pytest.raises(ValueError, match="k must be > 0"):
        pic.wave_frequency(k, "R")
    with pytest.raises(ValueError, match="k must be > 0"):
        pic.discrete_wave_frequency(k, 0.1, 4, "L")


def test_discrete_wave_frequency_matches_its_formula():
    k = np.array([0.25, 1.0, 3.0])
    dx, ppc = 2 * np.pi / 64, 4
    half_phase = np.sin(k * dx / 2)
    yee_k = 2 / dx * half_phase
    sigma = 4 * half_phase**2 * (1 / 6 + 1 / (12 * ppc**2))
    linear = yee_k**2 - sigma
    root = np.sqrt(linear**2 + 4 * yee_k**2)
    expected = {"L": (-linear + root) / 2, "R": (-linear - root) / 2}
    for branch in ("L", "R"):
        omega = pic.discrete_wave_frequency(k, dx, ppc, branch)
        assert omega == pytest.approx(expected[branch], rel=ROUND_OFF)
        # dx -> 0 recovers the continuous branch (error ~ dx^2 ~ 1e-12).
        fine = pic.discrete_wave_frequency(k, 1e-6, ppc, branch)
        assert fine == pytest.approx(pic.wave_frequency(k, branch), rel=1e-9)
