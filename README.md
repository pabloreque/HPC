# HPC - Pablo Requeijo

[![PIC](https://github.com/pabloreque/HPC/actions/workflows/pic.yml/badge.svg)](https://github.com/pabloreque/HPC/actions/workflows/pic.yml)

Coursework for a High Performance Computing class on the numerical simulation of plasmas (gases of charged particles). The programs are written in C++17, and the results are analyzed in Jupyter notebooks.

## Session 1: accuracy of finite differences

[`Session_1/`](Session_1/) measures how the error of two approximate derivatives shrinks as the grid spacing $\Delta x$ decreases: as $\Delta x$ for the forward difference, and as $\Delta x^2$ for the central one.

## PIC: a plasma simulation

A plasma is a gas hot enough for its atoms to break into ions and electrons. Most of the visible matter in the Universe is plasma, including the Sun and the solar wind.

[`PIC/`](PIC/) simulates one with the particle-in-cell method. The ions are particles pushed by electric and magnetic fields, and their motion changes those fields in turn. The electrons are treated as a fluid.

![Two waves crossing a simulated plasma, with the speed predicted by theory](figures/plasma_waves.png)

*Two magnetic waves in the simulation. Color shows the magnetic field, position runs across and time runs upwards, so a moving wave appears as tilted stripes. The dashed lines are the speeds predicted by theory.*

- **Accurate**: the measured wave frequencies differ from theory by 0.13 % (R wave, left) and 0.05 % (L wave, right).
- **Parallel**: the work can be split among several processor cores (OpenMP and MPI). Six cores run it up to 4.1 times faster than one.
- **Tested**: automatic tests check the physics after every change pushed to GitHub.
- **Usable from Python**: the fast C++ code can be run from a Python script or notebook.

**For the details, see the [PIC README](PIC/README.md)**: equations, numerical method and how to run it. The results can be read directly on GitHub:

- [Orbits of single particles](PIC/analysis_session_2.ipynb)
- [Waves in the plasma](PIC/analysis_session_3.ipynb)
- [Wave measurements from Python](PIC/analysis_python.ipynb)
- [Speed on several cores](PIC/analysis_scaling.ipynb)
