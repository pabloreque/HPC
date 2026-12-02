"""Pytest setup: imports pic_prequeijo from the CMake build directory, and what
several test files share.

The build directory is ``$PIC_BUILD_DIR`` (set by ctest), or ``PIC/build``.
"""

import configparser
import os
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

PIC_DIR = Path(__file__).resolve().parents[1]
BUILD_DIR = Path(os.environ.get("PIC_BUILD_DIR", PIC_DIR / "build"))
sys.path.insert(0, str(BUILD_DIR))


@pytest.fixture
def driver():
    """Path of the C++ driver executable built next to the module."""
    return BUILD_DIR / "pic_prequeijo"


# --- Inputs ---------------------------------------------------------------------------

EXAMPLES_DIR = PIC_DIR / "examples"
# Steps of the shortened example runs: enough for several snapshots.
SHORT_STEPS = 200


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


def blow_up_input(tmp_path, output_every):
    """Short wave input whose dt is 100 times above the stability limit."""
    return shortened_input(tmp_path, "alfven_L.ini", dt=0.5, output_every=output_every)


# --- Runs and results -----------------------------------------------------------------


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
