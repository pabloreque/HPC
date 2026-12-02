"""Tests of run_test_particles against the C++ driver, and of its arguments."""

import numpy as np
import pytest

import pic_prequeijo as pic
from conftest import (
    SHORT_STEPS,
    assert_same_arrays,
    read_group,
    run_driver,
    shortened_input,
)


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
