"""Tests of HybridSimulation.

The physics is validated by the Catch2 suite (TESTS.md). These tests check the
bridge: Python runs exactly what the C++ driver runs (bit-identical arrays),
NumPy profiles are loaded like a profile file, and bad arguments raise clean
errors.
"""

import numpy as np
import pytest

import pic_prequeijo as pic
from conftest import (
    EXAMPLES_DIR,
    SHORT_STEPS,
    assert_same_arrays,
    blow_up_input,
    input_value,
    read_group,
    run_driver,
    shortened_input,
)

VALID_HYBRID = dict(nx=8, length=1.0, dt=1e-3, B=(1, 0, 0), ppc=2)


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


def test_unstable_settings_warn():
    with pytest.warns(RuntimeWarning, match="exceeds the stability limit"):
        sim = pic.HybridSimulation(**(VALID_HYBRID | {"dt": 1.0}))
    assert sim.timestep_limit < 1.0


def test_infinite_length_raises():
    with pytest.raises(ValueError, match="length must be finite"):
        pic.HybridSimulation(**(VALID_HYBRID | {"length": float("inf")}))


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


def test_wrong_mode_file_raises():
    with pytest.raises(ValueError, match="use run_test_particles"):
        pic.HybridSimulation.from_file(EXAMPLES_DIR / "cyclotron.ini")
    with pytest.raises(ValueError, match="use HybridSimulation"):
        pic.run_test_particles(EXAMPLES_DIR / "alfven_R.ini")
