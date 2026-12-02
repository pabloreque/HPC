cmake_minimum_required(VERSION 3.14)
project(PIC CXX)

# --- General settings -------------------------------------------------------

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)

# --- Dependencies -----------------------------------------------------------

find_package(HDF5 REQUIRED COMPONENTS CXX)

# OpenMP threads for the particle push (pushAll, src/run_hybrid_step.hpp).
# Without OpenMP the pragmas are ignored and everything runs serially.
option(PIC_USE_OPENMP "Push particles on several threads with OpenMP" ON)
if(PIC_USE_OPENMP)
    find_package(OpenMP COMPONENTS CXX)
    if(NOT OpenMP_CXX_FOUND)
        message(WARNING "OpenMP not found: the particle push runs serially")
    endif()
endif()

# Targets that push particles link to this to get OpenMP when it is enabled
# and available; otherwise it is empty.
add_library(pic_openmp INTERFACE)
if(PIC_USE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(pic_openmp INTERFACE OpenMP::OpenMP_CXX)
endif()

# MPI particle decomposition (src/run_mpi.hpp) in the driver only: the
# Python module and the serial Catch2 suite always run as one process.
option(PIC_USE_MPI "Split the driver's particles among MPI processes" ON)
if(PIC_USE_MPI)
    find_package(MPI COMPONENTS CXX)
    if(NOT MPI_CXX_FOUND)
        message(WARNING "MPI not found: the driver runs as one process")
    endif()
endif()

# --- Driver -----------------------------------------------------------------

add_executable(pic_prequeijo src/main.cpp)
target_include_directories(pic_prequeijo PRIVATE ${HDF5_INCLUDE_DIRS})
target_link_libraries(pic_prequeijo PRIVATE ${HDF5_CXX_LIBRARIES} pic_openmp)

if(PIC_USE_MPI AND MPI_CXX_FOUND)
    target_link_libraries(pic_prequeijo PRIVATE MPI::MPI_CXX)
    target_compile_definitions(pic_prequeijo PRIVATE PIC_USE_MPI)
endif()

# --- Tests ------------------------------------------------------------------

FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.5.4
)
FetchContent_MakeAvailable(Catch2)

add_executable(pic_prequeijo_test
    tests/test_boris_pusher.cpp
    tests/test_distribution.cpp
    tests/test_input.cpp
    tests/test_periodic.cpp
    tests/test_shape.cpp
    tests/test_loader.cpp
    tests/test_field_solver.cpp
    tests/test_hybrid_step.cpp
)
target_include_directories(pic_prequeijo_test PRIVATE src tests)
target_link_libraries(pic_prequeijo_test
                      PRIVATE Catch2::Catch2WithMain pic_openmp)

list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(CTest)
include(Catch)
catch_discover_tests(pic_prequeijo_test)

if(PIC_USE_MPI AND MPI_CXX_FOUND)
    # Checks of the distributed deposit and sums, run on several processes
    # (an uneven number, so the particles do not split evenly).
    set(PIC_MPI_TEST_PROCESSES 3 CACHE STRING "Processes of the MPI tests")
    add_executable(pic_prequeijo_mpi_test tests/test_mpi.cpp)
    target_include_directories(pic_prequeijo_mpi_test PRIVATE src tests)
    target_link_libraries(pic_prequeijo_mpi_test
                          PRIVATE Catch2::Catch2 MPI::MPI_CXX)
    target_compile_definitions(pic_prequeijo_mpi_test PRIVATE PIC_USE_MPI)
    add_test(NAME mpi_distribution
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
                     ${PIC_MPI_TEST_PROCESSES} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:pic_prequeijo_mpi_test>
                     ${MPIEXEC_POSTFLAGS})
    # A failed check on one process can leave the others waiting in a
    # collective call: stop the test instead of hanging.
    set_tests_properties(mpi_distribution PROPERTIES TIMEOUT 120)
endif()

# --- Python module ----------------------------------------------------------

# Python module pic_prequeijo (pybind11), built next to the executables.
# Needs the Python headers; configure with the project venv active (or
# -DPython_EXECUTABLE=...) so that pytest, numpy and h5py are found.
option(PIC_BUILD_PYTHON "Build the pic_prequeijo Python module" ON)
if(PIC_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v3.1.0
    )
    FetchContent_MakeAvailable(pybind11)

    pybind11_add_module(pic_prequeijo_python python/bindings.cpp)
    set_target_properties(pic_prequeijo_python PROPERTIES
                          OUTPUT_NAME pic_prequeijo)
    target_include_directories(pic_prequeijo_python
                               PRIVATE src ${HDF5_INCLUDE_DIRS})
    target_link_libraries(pic_prequeijo_python
                          PRIVATE ${HDF5_CXX_LIBRARIES} pic_openmp)

    # The pytest suite checks the bindings against the C++ driver.
    add_test(NAME python_bindings
             COMMAND ${Python_EXECUTABLE} -m pytest -q
                     ${CMAKE_CURRENT_SOURCE_DIR}/python)
    set_tests_properties(python_bindings PROPERTIES ENVIRONMENT
                         "PIC_BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}")
endif()
