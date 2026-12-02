/*
Pablo Requeijo, September 24 2026 (Session 2); October 1 2026 (Session 3).
HPC coursework: PIC.
HDF5 output: trajectory datasets, field histories, run settings as
attributes, and file/group handling.
*/
#pragma once

#include <H5Cpp.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <unistd.h> // access: is the output folder writable
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "particle_boris.hpp"
#include "grid.hpp"
#include "run_hybrid_step.hpp"
#include "input.hpp"
#include "particle_loader.hpp"
#include "input_settings.hpp"
#include "output_snapshot.hpp"
#include "particle_trajectory.hpp"
#include "vector3.hpp"

// Writes one 1D array of doubles to disk inside 'group'.
inline void writeDataset(H5::Group &group, const std::string &name,
                         const std::vector<double> &data,
                         const H5::DataSpace &dataspace) {
    H5::DataSet dataset =
        group.createDataSet(name, H5::PredType::NATIVE_DOUBLE, dataspace);
    dataset.write(data.data(), H5::PredType::NATIVE_DOUBLE);
}

// Writes one 1D dataset with as many values as 'data' holds.
inline void writeSeries(H5::Group &group, const std::string &name,
                        const std::vector<double> &data) {
    const hsize_t dims[1] = {static_cast<hsize_t>(data.size())};
    writeDataset(group, name, data, H5::DataSpace(1, dims));
}

// Writes a test-particle run: t, the charge q and mass m of every
// particle, and the (times x particles) tables x, y, z, vx, vy, vz.
inline void writeTrajectories(H5::Group &group,
                              const std::vector<Trajectory> &trajectories,
                              const std::vector<Particle3D> &particles) {
    const std::vector<double> &time = trajectories.front().time;
    writeSeries(group, "t", time);
    writeSeries(group, "q", charges(particles));
    writeSeries(group, "m", masses(particles));
    const hsize_t dims[2] = {static_cast<hsize_t>(time.size()),
                             static_cast<hsize_t>(particles.size())};
    for (const TrajectoryTable &table : trajectoryTables(trajectories)) {
        writeDataset(group, table.name, table.values, H5::DataSpace(2, dims));
    }
}

// Deletes 'groupName' if it already exists, so re-running the driver
// replaces the old trajectory instead of failing.
inline void replaceGroup(H5::H5File &file, const std::string &groupName) {
    if (H5Lexists(file.getId(), groupName.c_str(), H5P_DEFAULT) > 0) {
        file.unlink(groupName);
    }
}

// Why 'path' cannot be written as an HDF5 file, or empty if it can.
// Changes nothing on disk, so a run can check it before it starts.
inline std::string outputProblem(const std::string &path) {
    const std::filesystem::path parent =
        std::filesystem::absolute(path).parent_path();
    if (!std::filesystem::is_directory(parent)) {
        return "output folder '" + parent.string() + "' does not exist";
    }
    if (!std::filesystem::exists(path)) {
        return access(parent.c_str(), W_OK) == 0
                   ? ""
                   : "output folder '" + parent.string() + "' is read-only";
    }
    try {
        H5::H5File(path, H5F_ACC_RDWR);
    } catch (const H5::Exception &) {
        return "cannot open '" + path + "' as an HDF5 file to write";
    }
    return "";
}

// Opens 'path' read-write if it exists, to keep its other groups;
// otherwise creates it.
inline H5::H5File openOutputFile(const std::string &path) {
    return H5::H5File(path, std::filesystem::exists(path) ? H5F_ACC_RDWR
                                                          : H5F_ACC_TRUNC);
}

// Replaces group 'groupName' of 'file' by a new empty one.
inline H5::Group recreateGroup(H5::H5File &file, const std::string &groupName) {
    replaceGroup(file, groupName);
    return file.createGroup(groupName);
}

// Attaches a scalar double attribute to a group or dataset.
inline void writeAttribute(H5::H5Object &object, const std::string &name,
                           double value) {
    H5::Attribute attribute = object.createAttribute(
        name, H5::PredType::NATIVE_DOUBLE, H5::DataSpace(H5S_SCALAR));
    attribute.write(H5::PredType::NATIVE_DOUBLE, &value);
}

// Attaches a scalar integer attribute to a group or dataset.
inline void writeAttribute(H5::H5Object &object, const std::string &name,
                           int value) {
    H5::Attribute attribute = object.createAttribute(
        name, H5::PredType::NATIVE_INT, H5::DataSpace(H5S_SCALAR));
    attribute.write(H5::PredType::NATIVE_INT, &value);
}

// Attaches a 3-component double attribute to a group or dataset.
inline void writeAttribute(H5::H5Object &object, const std::string &name,
                           const Vector3 &value) {
    const double components[3] = {value.x, value.y, value.z};
    const hsize_t dims[1] = {3};
    H5::Attribute attribute = object.createAttribute(
        name, H5::PredType::NATIVE_DOUBLE, H5::DataSpace(1, dims));
    attribute.write(H5::PredType::NATIVE_DOUBLE, components);
}

// Attaches a string attribute to a group or dataset.
inline void writeAttribute(H5::H5Object &object, const std::string &name,
                           const std::string &value) {
    const H5::StrType type(H5::PredType::C_S1, H5T_VARIABLE);
    H5::Attribute attribute =
        object.createAttribute(name, type, H5::DataSpace(H5S_SCALAR));
    attribute.write(type, value);
}

// Attaches a string attribute "centering" = "primal"/"dual" to a dataset.
inline void writeCenteringAttribute(H5::DataSet &dataset, Centering centering) {
    writeAttribute(
        dataset, "centering",
        std::string(centering == Centering::Primal ? "primal" : "dual"));
}

// Writes the mode and the input settings as attributes of 'group', named like
// the input keys, so the analysis reads them instead of copying them by hand.
inline void writeRunAttributes(H5::Group &group, const Input &input) {
    writeAttribute(group, "mode", modeName(runMode(input)));
    for (const Setting &setting : settingsTable()) {
        if (useIn(setting, runMode(input)) == Use::No) {
            continue;
        }
        if (const std::optional<SettingValue> value = setting.get(input)) {
            std::visit(
                [&](const auto &v) { writeAttribute(group, setting.name, v); },
                *value);
        }
    }
}

// Writes grid quantity number quantityIndex over time as a (snapshots x nx)
// dataset, tagged with its centering.
inline void writeFieldDataset(H5::Group &group,
                              const std::vector<FieldSnapshot> &history,
                              std::size_t quantityIndex) {
    const Field &first = *snapshotFields(history.front())[quantityIndex];
    const hsize_t dims[2] = {static_cast<hsize_t>(history.size()),
                             static_cast<hsize_t>(first.values.size())};
    H5::DataSet dataset = group.createDataSet(kSavedFieldNames[quantityIndex],
                                              H5::PredType::NATIVE_DOUBLE,
                                              H5::DataSpace(2, dims));
    dataset.write(stackSnapshots(history, quantityIndex).data(),
                  H5::PredType::NATIVE_DOUBLE);
    writeCenteringAttribute(dataset, first.centering);
}

// Writes the primal and dual node positions, x_primal and x_dual.
inline void writeNodePositions(H5::Group &group, const Grid1D &grid) {
    writeSeries(group, "x_primal", nodePositions(grid, Centering::Primal));
    writeSeries(group, "x_dual", nodePositions(grid, Centering::Dual));
}

// Writes a hybrid run: t, the energies at every snapshot, x_primal, x_dual
// and one (snapshots x nx) dataset per grid quantity (Ex..Ez, Bx..Bz, n,
// ux..uz, Ti).
inline void writeFieldHistory(H5::Group &group,
                              const std::vector<FieldSnapshot> &history,
                              const Grid1D &grid) {
    writeSeries(group, "t", snapshotTimes(history));
    for (const SnapshotSeries &series : energySeries(history)) {
        writeSeries(group, series.name, series.values);
    }
    writeNodePositions(group, grid);
    for (std::size_t q = 0; q < kSavedFieldCount; ++q) {
        writeFieldDataset(group, history, q);
    }
}
