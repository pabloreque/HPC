/*
Pablo Requeijo, October 1 2026.
Sessions 2-3, HPC coursework: PIC.
Catch2 tests of the .ini input reader (src/input_file.hpp), in test-particle
and hybrid mode.

Each test writes a small input file to the system temp directory and
checks that parseInputFile either reads it correctly or fails with a
"path:line: message" error pointing at the offending line.
*/

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "input_file.hpp"

using Catch::Matchers::ContainsSubstring;

// A minimal valid test-particle input (line numbers start at 1).
const std::vector<std::string> kParticleLines = {
    "[run]",     "mode = test_particles",
    "dt = 0.1",  "steps = 10",
    "[fields]",  "E = 0 0 0",
    "B = 0 0 1", "[particle_0]",
    "q = 1",     "m = 1",
    "x = 0 0 0", "v = 1 0 0"};

// A minimal valid hybrid input.
const std::vector<std::string> kHybridLines = {
    "[run]",     "mode = hybrid", "dt = 0.002",    "steps = 10",
    "[grid]",    "nx = 64",       "length = 6.28", "[fields]",
    "B = 1 0 0", "[ions]",        "ppc = 4"};

// Joins lines into one file content.
std::string joined(const std::vector<std::string> &lines) {
    std::string content;
    for (const std::string &line : lines) {
        content += line + "\n";
    }
    return content;
}

// 'lines' with the one equal to 'from' replaced by 'to' (which may hold
// several lines), joined into one file content.
std::string replaced(std::vector<std::string> lines, const std::string &from,
                     const std::string &to) {
    const auto line = std::find(lines.begin(), lines.end(), from);
    REQUIRE(line != lines.end());
    *line = to;
    return joined(lines);
}

// kHybridLines followed by 'extra' lines, as one file content.
std::string hybridInputWith(const std::vector<std::string> &extra) {
    return joined(kHybridLines) + joined(extra);
}

// Writes 'content' to a temp file named 'name' and returns its path.
// Each test case uses its own name so ctest can run them in parallel.
std::string writeTempInput(const std::string &name,
                           const std::string &content) {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / name;
    std::ofstream(path) << content;
    return path.string();
}

struct BadInputCase {
    std::string content;
    std::string expectedError;
};

// Checks that every case makes parseInputFile throw the expected error.
void checkAllFail(const std::string &name,
                  const std::vector<BadInputCase> &cases) {
    for (const BadInputCase &c : cases) {
        CAPTURE(c.content, c.expectedError);
        const std::string path = writeTempInput(name, c.content);
        CHECK_THROWS_WITH(parseInputFile(path),
                          ContainsSubstring(c.expectedError));
    }
}

TEST_CASE("Input reader reads a valid file, skipping comments and blanks",
          "[input]") {
    const std::string path = writeTempInput(
        "pic_input_valid.ini",
        "# header comment\n\n" +
            replaced(kParticleLines, "E = 0 0 0", "E=0.5 0 0  # inline"));
    const Input input = parseInputFile(path);

    REQUIRE(input.dt == 0.1);
    REQUIRE(input.numSteps == 10);
    REQUIRE(input.E.x == 0.5);
    REQUIRE(input.B.z == 1.0);
    REQUIRE(input.particles.size() == 1);
    REQUIRE(input.particles[0].velocity.x == 1.0);
    REQUIRE(input.particles[0].species.mass == 1.0);
    REQUIRE_FALSE(input.hybrid.has_value());
}

TEST_CASE("Particles are ordered by number, whatever their order in the file",
          "[input]") {
    const std::string extra = "[particle_2]\nv = 3 0 0\nx = 0 0 0\nm = 1\n"
                              "q = -1\n[particle_1]\nq = 1\nm = 2\n"
                              "x = 0 0 0\nv = 2 0 0\n";
    const Input input = parseInputFile(
        writeTempInput("pic_input_order.ini", joined(kParticleLines) + extra));
    REQUIRE(input.particles.size() == 3);
    for (int p = 0; p < 3; ++p) {
        REQUIRE(input.particles[p].velocity.x == p + 1.0);
    }
    REQUIRE(input.particles[2].species.charge == -1.0);
}

TEST_CASE("Input reader rejects malformed numbers with path:line", "[input]") {
    const auto with = [](const std::string &from, const std::string &to) {
        return replaced(kParticleLines, from, to);
    };
    checkAllFail("pic_input_numbers.ini",
                 {{with("dt = 0.1", "dt = abc"),
                   ":3: bad value for 'dt', expected a number"},
                  {with("dt = 0.1", "dt = 0.1abc"),
                   ":3: bad value for 'dt', expected a number"},
                  {with("steps = 10", "steps = 1.5"),
                   ":4: bad value for 'steps', expected an integer"},
                  {with("B = 0 0 1", "B = 0 0 1 7"),
                   ":7: bad value for 'B', expected three numbers"},
                  {with("m = 1", "m = -1"), "m must be > 0"}});
}

TEST_CASE("Input reader rejects malformed, repeated and misplaced lines",
          "[input]") {
    const auto with = [](const std::string &from, const std::string &to) {
        return replaced(kParticleLines, from, to);
    };
    checkAllFail(
        "pic_input_lines.ini",
        {{with("E = 0 0 0", "E"), ":6: expected key = value"},
         {with("E = 0 0 0", "E ="), ":6: empty value for 'E'"},
         {with("E = 0 0 0", "foo = 1"), ":6: unknown key 'foo'"},
         {with("[fields]", "[fields"), ":5: expected ']'"},
         {with("dt = 0.1", "dt = 0.1\ndt = 0.2"),
          ":4: 'dt' appears twice in [run]"},
         {with("q = 1", "q = 1\nq = -3"),
          ":10: 'q' appears twice in [particle_0]"},
         {joined(kParticleLines) + "[run]\n", ":13: section [run] appears"},
         {with("E = 0 0 0", "E = 0 0 0\ndt = 1"),
          ":7: 'dt' belongs in [run], not in [fields]"},
         {with("[run]", "dt = 1\n[run]"), ":1: 'dt' comes before any"}});
}

TEST_CASE("Input reader rejects incomplete or misnumbered particles",
          "[input]") {
    const auto with = [](const std::string &from, const std::string &to) {
        return replaced(kParticleLines, from, to);
    };
    checkAllFail(
        "pic_input_particles.ini",
        {{with("v = 1 0 0", "# no v"), "[particle_0] needs 'v'"},
         {with("v = 1 0 0", "v = 1 0 0\nw = 2"), "unknown particle key 'w'"},
         {with("[particle_0]", "[particle_1]"), "[particle_0] is missing"},
         {joined(kParticleLines) + "[particle_1]\nq = 1\nm = 1\n",
          "[particle_1] needs 'x'"}});
}

TEST_CASE("Input reader reports the mode and every missing key", "[input]") {
    checkAllFail(
        "pic_input_missing.ini",
        {{replaced(kHybridLines, "mode = hybrid", ""),
          "missing 'mode = hybrid'"},
         {replaced(kHybridLines, "mode = hybrid", "mode = pic"),
          "bad value for 'mode'"},
         {"[run]\nmode = hybrid\n[grid]\nnx = 8\n",
          "missing required keys for mode = hybrid: dt, steps, length, B, ppc"},
         {"[run]\nmode = test_particles\ndt = 1\n",
          "missing required keys for mode = test_particles: steps, E, B"}});
    CHECK_THROWS_WITH(
        parseInputFile(std::filesystem::temp_directory_path().string()),
        ContainsSubstring("cannot open input file"));
}

TEST_CASE("Input reader reads a periodic length in test-particle mode",
          "[input][periodic]") {
    const std::string path =
        writeTempInput("pic_input_length.ini",
                       joined(kParticleLines) + "[grid]\nlength = 4\n");
    const Input input = parseInputFile(path);
    REQUIRE(input.length.has_value());
    REQUIRE(*input.length == 4.0);
}

TEST_CASE("Input reader reads a hybrid file with defaults", "[input][hybrid]") {
    const std::string path = writeTempInput(
        "pic_input_hybrid.ini",
        hybridInputWith({"[electrons]", "Te = 0.1", "nu = 0.001", "[wave]",
                         "wave_mode = 1", "wave_amplitude = 0.01",
                         "wave_branch = L"}));
    const Input input = parseInputFile(path);
    REQUIRE(input.hybrid.has_value());
    const HybridSettings &s = *input.hybrid;
    REQUIRE(s.nx == 64);
    REQUIRE(*input.length == 6.28);
    REQUIRE(s.population.ppc == 4);
    REQUIRE(s.population.density == 1.0);
    REQUIRE(s.iterations == 2);
    REQUIRE(s.electrons.temperature == 0.1);
    REQUIRE(s.electrons.resistivity == 0.0);
    REQUIRE(s.electrons.hyperResistivity == 0.001);
    REQUIRE(s.wave.mode == 1);
    REQUIRE(s.wave.amplitude == 0.01);
    REQUIRE(s.wave.branch == WaveBranch::L);
    REQUIRE(input.particles.empty());
}

TEST_CASE("Every hybrid key of the table reaches its own setting",
          "[input][hybrid]") {
    const std::string path = writeTempInput(
        "pic_input_all_keys.ini",
        "[run]\nmode = hybrid\ndt = 0.5\nsteps = 3\noutput_every = 4\n"
        "iterations = 5\n[grid]\nnx = 6\nlength = 7\n[fields]\nB = 8 9 10\n"
        "[electrons]\nTe = 11\neta = 12\nnu = 13\n[ions]\nppc = 14\n"
        "density = 15\nvth = 16\nseed = 17\n");
    const Input input = parseInputFile(path);
    const HybridSettings &s = *input.hybrid;
    REQUIRE(input.dt == 0.5);
    REQUIRE(input.numSteps == 3);
    REQUIRE(s.outputEvery == 4);
    REQUIRE(s.iterations == 5);
    REQUIRE(s.nx == 6);
    REQUIRE(*input.length == 7.0);
    REQUIRE(input.B.x == 8.0);
    REQUIRE(input.B.y == 9.0);
    REQUIRE(input.B.z == 10.0);
    REQUIRE(s.electrons.temperature == 11.0);
    REQUIRE(s.electrons.resistivity == 12.0);
    REQUIRE(s.electrons.hyperResistivity == 13.0);
    REQUIRE(s.population.ppc == 14);
    REQUIRE(s.population.density == 15.0);
    REQUIRE(s.population.vth == 16.0);
    REQUIRE(s.population.seed == 17);
}

TEST_CASE("Input reader rejects inconsistent hybrid files", "[input][hybrid]") {
    const auto with = [](const std::string &from, const std::string &to) {
        return replaced(kHybridLines, from, to);
    };
    checkAllFail(
        "pic_input_hybrid_bad.ini",
        {{with("B = 1 0 0", "B = 1 0 0\nE = 0 0 0"),
          ":10: 'E' is not used in mode = hybrid"},
         {hybridInputWith({"[particle_0]", "q = 1"}),
          ":13: [particle_0] is not used in mode = hybrid"},
         {with("steps = 10", "steps = 10\niterations = 0"),
          "iterations must be >= 1"},
         {with("nx = 64", "nx = 0"), "nx must be > 0"},
         {with("ppc = 4", "ppc = 4\nseed = -1"), "seed must be >= 0"},
         {hybridInputWith({"[electrons]", "nu = -0.1"}), "nu must be >= 0"},
         {hybridInputWith({"[wave]", "wave_branch = X"}), "expected R or L"},
         {hybridInputWith({"[wave]", "wave_branch = R"}),
          "wave_branch needs wave_mode > 0"},
         {hybridInputWith({"[wave]", "wave_mode = 1"}),
          "wave_mode needs wave_amplitude"},
         {hybridInputWith({"[wave]", "wave_mode = 32", "wave_amplitude = 0.1"}),
          "wave_mode must be < nx/2"},
         {hybridInputWith({"[wave]", "wave_amplitude = 0.1"}),
          "wave_amplitude needs wave_mode > 0"},
         {with("ppc = 4", "ppc = 4\ndensity = 2\n[wave]\nwave_mode = 1\n"
                          "wave_amplitude = 0.1"),
          "a wave needs density=1"}});
    checkAllFail("pic_input_hybrid_key.ini",
                 {{joined(kParticleLines) + "[ions]\nppc = 4\n",
                   ":14: 'ppc' is not used in mode = test_particles"}});
}

// Content of a profile file: a comment, a blank line, the header, then
// the data rows.
std::string profileContent(const std::string &header,
                           const std::vector<std::string> &rows) {
    std::string content = "# initial moments on the primal nodes\n\n";
    content += header + "\n";
    for (const std::string &row : rows) {
        content += row + "\n";
    }
    return content;
}

// 'count' rows "density uy" with n = 1, 1.01, 1.02, ... and uy = 0.5.
std::vector<std::string> rampRows(int count) {
    std::vector<std::string> rows;
    for (int i = 0; i < count; ++i) {
        rows.push_back(std::to_string(1.0 + 0.01 * i) + " 0.5");
    }
    return rows;
}

TEST_CASE("Input reader reads a profile file next to the input",
          "[input][hybrid][profile]") {
    writeTempInput("pic_profile_ramp.txt",
                   profileContent("density uy", rampRows(64)));
    const std::string path = writeTempInput(
        "pic_input_profile.ini",
        hybridInputWith({"profile_file = pic_profile_ramp.txt", "vth = 0.2"}));
    const Input input = parseInputFile(path);
    const PopulationSettings &population = input.hybrid->population;
    const NodeProfiles &profiles = population.profiles;
    REQUIRE(profiles.density.size() == 64);
    REQUIRE(profiles.density.front() == 1.0);
    REQUIRE(profiles.density.back() == 1.63);
    REQUIRE(profiles.bulkVelocity.size() == 64);
    REQUIRE(profiles.bulkVelocity[3].x == 0.0);
    REQUIRE(profiles.bulkVelocity[3].y == 0.5);
    REQUIRE(profiles.bulkVelocity[3].z == 0.0);
    // No vth column: the uniform vth= applies.
    REQUIRE(profiles.thermalSpeed.empty());
    REQUIRE(population.vth == 0.2);
}

struct BadProfileCase {
    std::string header;
    std::vector<std::string> rows;
    std::vector<std::string> extraLines;
    std::string expectedError;
};

TEST_CASE("Input reader rejects bad profile files",
          "[input][hybrid][profile]") {
    std::vector<std::string> withZero = rampRows(64);
    withZero[5] = "0 0.5";
    std::vector<std::string> withText = rampRows(64);
    withText[0] = "abc 0.5";
    std::vector<std::string> shortRow = rampRows(64);
    shortRow[2] = "1.0";
    const std::string fileLine = "profile_file = pic_profile_bad.txt";
    const std::vector<BadProfileCase> cases = {
        {"density uy", rampRows(63), {fileLine}, "expected nx=64 rows, got 63"},
        {"density uy",
         withZero,
         {fileLine},
         "pic_profile_bad.txt:9: density must be > 0"},
        {"density uy",
         withText,
         {fileLine},
         "pic_profile_bad.txt:4: bad value"},
        {"density uy",
         shortRow,
         {fileLine},
         "pic_profile_bad.txt:6: expected 2"},
        {"vth", {"-0.1"}, {fileLine}, "vth must be >= 0"},
        {"density T", rampRows(64), {fileLine}, "unknown profile column 'T'"},
        {"density density",
         rampRows(64),
         {fileLine},
         "column 'density' appears twice"},
        {"density uy",
         rampRows(64),
         {fileLine, "density = 2"},
         "'density' conflicts"},
        {"vth",
         std::vector<std::string>(64, "0.1"),
         {fileLine, "vth = 0.1"},
         "'vth' conflicts"},
        {"density uy",
         rampRows(64),
         {fileLine, "[wave]", "wave_mode = 1", "wave_amplitude = 0.1"},
         "a wave needs uniform moments"},
        {"density uy",
         rampRows(64),
         {"profile_file = pic_profile_missing.txt"},
         "cannot open profile file"}};
    for (const BadProfileCase &c : cases) {
        CAPTURE(c.expectedError);
        writeTempInput("pic_profile_bad.txt", profileContent(c.header, c.rows));
        const std::string path = writeTempInput("pic_input_profile_bad.ini",
                                                hybridInputWith(c.extraLines));
        CHECK_THROWS_WITH(parseInputFile(path),
                          ContainsSubstring(c.expectedError));
    }
}

// Valid hybrid settings with 'nx' cells and in-memory profiles, as a
// Python front end builds them (no profile file, so no line numbers).
HybridSettings settingsWithProfiles(int nx, NodeProfiles profiles) {
    HybridSettings settings;
    settings.nx = nx;
    settings.population.ppc = 1;
    settings.population.profiles = std::move(profiles);
    return settings;
}

TEST_CASE("Hybrid validation rejects bad in-memory profiles",
          "[input][hybrid][profile]") {
    const Vector3 B0{1.0, 0.0, 0.0};
    const int nx = 4;
    const std::vector<double> ones(nx, 1.0);
    CHECK_NOTHROW(
        validateHybridSettings(settingsWithProfiles(nx, {ones, {}, ones}), B0));

    struct BadProfileCase {
        NodeProfiles profiles;
        std::string expectedError;
    };
    const std::vector<BadProfileCase> cases = {
        {{std::vector<double>(nx + 1, 1.0), {}, {}},
         "profile 'density' needs nx=4"},
        {{{}, std::vector<Vector3>(nx - 1), {}}, "profile 'u' needs nx=4"},
        {{{}, {}, std::vector<double>(2 * nx, 0.1)},
         "profile 'vth' needs nx=4"},
        {{{1.0, 1.0, 0.0, 1.0}, {}, {}}, "density must be > 0"},
        {{{}, {}, {0.1, -0.1, 0.1, 0.1}}, "vth must be >= 0"}};
    for (const BadProfileCase &c : cases) {
        CAPTURE(c.expectedError);
        CHECK_THROWS_WITH(
            validateHybridSettings(settingsWithProfiles(nx, c.profiles), B0),
            ContainsSubstring(c.expectedError));
    }

    HybridSettings wave = settingsWithProfiles(nx, {ones, {}, {}});
    wave.wave.mode = 1;
    CHECK_THROWS_WITH(validateHybridSettings(wave, B0),
                      ContainsSubstring("a wave needs uniform moments"));
}
