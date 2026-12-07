#include "app/cutting.hpp"
#include "app/cutting_loads.hpp"
#include "app/traction_table.hpp"
#include "driver/fixed_step.hpp"
#include "io/fixed_output.hpp"
#include "linalg/moving_boundary.hpp"
#include "mesh/fixed_forest.hpp"
#include "physics/jc03_thermal.hpp"
#include "physics/legacy_af_thermal.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

/**
 * @file cutting.cpp
 * @brief 固定网格热力耦合切削工况主控逻辑：参数解析、载荷与移动边界配置、自适应步长推进、能量收支校验及输出。
 */
namespace softwall {

namespace {

constexpr double default_dt_max = 5e-7;
constexpr double default_end_time = 1e-5;
constexpr char default_mesh_id[] = "load7-69bfec58-legacy_af";

struct CuttingOptions {
    std::string mesh_path, out_dir, restart_path, case_file;
    PetscInt profile_steps = 0;
    bool audit_gamg = false;
    std::filesystem::path prm_path;
    std::optional<CaseParameters> cfg;
    bool jc = false, grid = false, prescribed = false;
};

CuttingOptions parse_cutting_options(MPI_Comm comm) {
    CuttingOptions opt;
    char mesh[PETSC_MAX_PATH_LEN]{}, out[PETSC_MAX_PATH_LEN]{}, restart[PETSC_MAX_PATH_LEN]{}, case_file[PETSC_MAX_PATH_LEN]{};
    PetscCallAbort(comm, PetscOptionsGetString(nullptr, nullptr, "-mesh", mesh, sizeof(mesh), nullptr));
    PetscCallAbort(comm, PetscOptionsGetString(nullptr, nullptr, "-output", out, sizeof(out), nullptr));
    PetscCallAbort(comm, PetscOptionsGetString(nullptr, nullptr, "-restart", restart, sizeof(restart), nullptr));
    PetscCallAbort(comm, PetscOptionsGetString(nullptr, nullptr, "-case", case_file, sizeof(case_file), nullptr));
    PetscCheckAbort((*case_file || *mesh) && *out && !(*case_file && *mesh), comm, PETSC_ERR_USER_INPUT,
                    "Supply -case <parameters.prm or input directory> or -mesh <mesh file>, plus -output <directory>");
    opt.mesh_path = mesh;
    opt.out_dir = out;
    opt.restart_path = restart;
    opt.case_file = case_file;

    PetscCallAbort(comm, PetscOptionsGetInt(nullptr, nullptr, "-profile_steps", &opt.profile_steps, nullptr));
    PetscBool audit = PETSC_FALSE;
    PetscCallAbort(comm, PetscOptionsGetBool(nullptr, nullptr, "-audit_gamg", &audit, nullptr));
    opt.audit_gamg = static_cast<bool>(audit);
    if (opt.audit_gamg) PetscCallAbort(comm, PetscLogDefaultBegin());

    if (*case_file) {
        opt.prm_path = case_file;
        if (std::filesystem::is_directory(opt.prm_path)) {
            if (std::filesystem::exists(opt.prm_path / "inputs")) opt.prm_path /= "inputs";
            opt.prm_path /= "parameters.prm";
        }
        opt.cfg.emplace(opt.prm_path);
        const auto& c = *opt.cfg;
        opt.jc = c.at("Material model") == "johnson_cook_03";
        opt.grid = c.at("Profile") == "grid";
        opt.prescribed = c.at("Thermal boundary") == "temperature";
        PetscCheckAbort((opt.jc || c.at("Material model") == "legacy_af") &&
                        (opt.grid || c.at("Profile") == "analytic") &&
                        (opt.prescribed || c.at("Thermal boundary") == "flux") &&
                        (!opt.prescribed || (c.at("Temperature coordinates") == "current" && c.at("Temperature release surface") == "internal")) &&
                        (!opt.grid || (opt.prescribed && c.integer("Traction quadrature order") == 8)) &&
                        c.at("Element type") == "hex8_full" && c.at("Adaptive mesh") == "false" &&
                        c.at("Mixed volume mode") == "mean_dilatation" && c.at("Thermal density") == "initial" &&
                        c.at("Thermal capacity") == "lumped" && c.at("Configuration") == "current" &&
                        c.at("Material temperature sampling") == "abaqus_c3d8t" &&
                        c.at("Thermal time discretization") == "backward_euler" &&
                        c.at("Viscosity coupling") == "endpoint",
                        comm, PETSC_ERR_SUP, "Unsupported cutting model configuration");
    }
    return opt;
}

StepControls build_step_controls(const CuttingOptions& opt) {
    StepControls ctrl{0, 0, 1e-7, 1e-7, 8, 50, true, true};
    ctrl.max_newton = 160;
    ctrl.c3d8t_temperature = true;
    ctrl.mean_dilatation = true;
    ctrl.profile = opt.profile_steps > 0;
    ctrl.audit_gamg = opt.audit_gamg;
    if (opt.jc) {
        ctrl.heat_capacity_at = jc03::ThermalLaw::capacity;
        ctrl.conductivity_at = jc03::ThermalLaw::conductivity;
        ctrl.capacity_derivative = jc03::ThermalLaw::capacity_derivative;
        ctrl.conductivity_derivative = jc03::ThermalLaw::conductivity_derivative;
    } else {
        ctrl.heat_capacity_at = legacy_af::ThermalLaw::capacity;
        ctrl.conductivity_at = legacy_af::ThermalLaw::conductivity;
        ctrl.capacity_derivative = legacy_af::ThermalLaw::capacity_derivative;
        ctrl.conductivity_derivative = legacy_af::ThermalLaw::conductivity_derivative;
    }
    if (opt.cfg) {
        const auto& c = *opt.cfg;
        ctrl.plastic_heat = c.at("Plastic heat") == "true";
        ctrl.max_iterations = c.integer("Maximum coupling iterations");
        ctrl.max_newton = c.integer("Maximum Newton iterations");
        ctrl.max_temperature_change = c.number("Maximum temperature increment");
        ctrl.force_residual_limit = c.number("Mechanical tolerance");
        if (c.has("Thermal tolerance")) ctrl.heat_residual_limit = c.number("Thermal tolerance");
    }
    return ctrl;
}

StepLoads build_base_loads(MPI_Comm comm, const CuttingOptions& opt, const FixedForest& mesh,
                           double initial, Vec t) {
    StepLoads loads;
    loads.ambient = initial;
    loads.film = opt.prescribed ? 0. : (opt.cfg ? opt.cfg->number("Convection") : 100.);
    if (opt.cfg && !opt.grid) {
        const auto& c = *opt.cfg;
        auto& a = loads.analytic;
        a.speed = c.number("Speed");
        a.y0 = c.number("Origin y");
        a.x0 = c.number("Origin x");
        a.width = c.number("Footprint width");
        a.flat = c.number("Flat width");
        a.tail = a.width - a.flat;
        a.shear_length = c.number("Shear length");
        a.primary_length = c.number("Primary length");
        a.normal = c.number("Normal peak");
        a.tangential = c.number("Tangential peak");
        a.shear_flux = c.number("Shear heat flux");
        a.primary_flux = c.number("Primary heat flux");
        a.bounds = {c.number("Loaded x minimum"), c.number("Loaded x maximum"),
                    c.number("Loaded y minimum"), c.number("Loaded y maximum")};
    }
    int top = 0, fixed = 0;
    for (const auto& cell : mesh.cells) if (cell.x[7][2] == 0) ++top;
    for (size_t i = 0; i < mesh.nodes.size(); ++i) {
        if (!mesh.fixed.count(coordinate_key(mesh.nodes[i]))) continue;
        ++fixed;
        const auto row = static_cast<PetscInt>(mesh.layout->global_offset + i);
        loads.temperature.push_back({row, initial});
        for (int j = 0; j < 3; ++j) loads.displacement.push_back({3 * row + j, 0});
    }
    PetscCallAbort(comm, MPI_Allreduce(MPI_IN_PLACE, &fixed, 1, MPI_INT, MPI_SUM, comm));
    PetscCallAbort(comm, MPI_Allreduce(MPI_IN_PLACE, &top, 1, MPI_INT, MPI_SUM, comm));
    PetscInt nodes;
    PetscCallAbort(comm, VecGetSize(t, &nodes));
    PetscCallAbort(comm, PetscPrintf(comm, "MESH cells=%lld independent=%d fixed=%d top=%d\n",
                                     static_cast<long long>(mesh.forest->global_num_quadrants),
                                     static_cast<int>(nodes), fixed, top));
    return loads;
}

void configure_step_loads(StepLoads& loads, const CuttingOptions& opt,
                          const std::optional<TractionTable>& tractions,
                          double begin, double end) {
    configure_analytic_loads(loads, begin, end);
    if (opt.prescribed) {
        loads.boundary_interval = {begin, end};
        loads.heat_load = [](const Cell&, const Corners&) { return Temperature{}; };
        loads.film_load = {};
        loads.nodal_film_coefficient = {};
    }
    if (!opt.grid) return;
    const auto& c = *opt.cfg;
    loads.surface_interval = loads.boundary_interval = {begin, end};
    const double cut = c.number("Cut time");
    const double period = cut + c.number("Interpass cooling time");
    const int count = c.integer("Number of passes");
    int pass = 0;
    while (pass + 1 < count && begin >= (pass + 1) * period) ++pass;
    auto frame = tractions->frame;
    frame.ox = c.number("Origin x") + pass * c.number("Pass feed");
    frame.oy = c.number("Origin y") + (end - pass * period) * c.number("Speed");
    frame.active = end < pass * period + cut;
    loads.traction_frame = frame;
    loads.traction_table = &tractions->values;
    loads.force_load = [frame](const Cell& cell, const Corners& x) {
        return cell.x[7][2] == 0 ? frame.integrate(x, nullptr) : Corners{};
    };
    loads.traction_tangent = [frame](const Cell& cell, const Corners& x, StiffnessMatrix& k) {
        if (cell.x[7][2] == 0) frame.integrate(x, &k);
    };
}

double compute_event_and_dt(const CuttingOptions& opt, StepCursor& cursor, double end_time,
                            double min_dt, int& previous_stage, int& easy, std::deque<double>& rates) {
    double event = end_time;
    if (opt.cfg && opt.cfg->has("Number of passes")) {
        const auto& c = *opt.cfg;
        const int passes = c.integer("Number of passes");
        int stage = 2 * passes;
        double maximum = c.number("Maximum final cooling dt");
        const double cut = c.number("Cut time"), period = cut + c.number("Interpass cooling time");
        for (int i = 0; i < passes; ++i) {
            TemperaturePass pass{i * period, i * period + cut,
                                 i * period + cut + (opt.prescribed ? c.number("Temperature trailing time") : 0.),
                                 (i + 1) * period, 0.};
            if (cursor.time >= pass.end) continue;
            stage = 2 * i + (cursor.time >= pass.cut_end);
            if (cursor.time < pass.release) {
                event = std::min(end_time, cursor.time < pass.cut_end ? pass.cut_end : pass.release);
                maximum = c.number("Maximum cutting dt");
            } else {
                event = std::min(end_time, pass.end);
                maximum = c.number("Maximum cooling dt");
            }
            break;
        }
        if (stage != previous_stage) {
            easy = 0;
            rates.clear();
            if (stage < 2 * passes && stage % 2 == 0 && cursor.accepted > 0)
                cursor.next_dt = c.number("Initial dt");
            previous_stage = stage;
        }
        cursor.next_dt = std::min(cursor.next_dt, maximum);
        const double remaining = event - cursor.time;
        if (remaining > cursor.next_dt && remaining - cursor.next_dt < min_dt && remaining >= 2 * min_dt)
            cursor.next_dt = remaining / 2;
    } else {
        const double maximum = opt.cfg ? opt.cfg->number("Maximum cutting dt") : default_dt_max;
        const double last_output = (opt.cfg && opt.cfg->has("Checkpoint time"))
                                     ? opt.cfg->number("Checkpoint time")
                                     : (opt.cfg ? end_time : 19 * default_dt_max);
        event = cursor.time < last_output ? last_output : end_time;
        cursor.next_dt = std::min(cursor.next_dt, maximum);
    }
    return event;
}

void update_next_dt(const CuttingOptions& opt, const StepControls& ctrl, const StepResult& result,
                    StepCursor& cursor, double dt, int previous_attempts, int slow, int fast,
                    int& easy, std::deque<double>& rates) {
    const int iterations = std::max({result.iterations, result.mechanical_updates, result.thermal_updates});
    if (iterations > slow || cursor.attempts - previous_attempts > 1) {
        easy = 0;
        rates.clear();
        cursor.next_dt = iterations > slow ? .75 * dt : dt;
        return;
    }
    easy = iterations <= fast ? std::min(2, easy + 1) : 0;
    rates.push_back(result.temperature_change / dt);
    if (rates.size() > 3) rates.pop_front();
    cursor.next_dt = dt;
    if (easy == 2 && rates.size() == 3 &&
        dt * *std::max_element(rates.begin(), rates.end()) < .75 * ctrl.max_temperature_change) {
        const double rate = std::accumulate(rates.begin(), rates.end(), 0.) / 3.;
        cursor.next_dt = opt.cfg ? 1.5 * dt : std::min(default_dt_max, 1.5 * dt);
        if (rate > 0) cursor.next_dt = std::min(cursor.next_dt, .8 * ctrl.max_temperature_change / rate);
    }
}

void report_attempt(MPI_Comm comm, FixedGridStep& solver, const StepControls& ctrl,
                    StepResult& result, double end, double trial_dt, double wall,
                    std::array<double, 9>& device_seconds, std::array<double, 3>& linear_seconds) {
    if (ctrl.profile) {
        auto sample = solver.finish_device_timing();
        for (size_t i = 0; i < sample.size(); ++i) device_seconds[i] += sample[i];
        linear_seconds[0] += result.profile.setup;
        linear_seconds[1] += result.profile.krylov;
        linear_seconds[2] += result.profile.thermal_krylov;

        struct { double seconds; int rank; } slow{wall, 0};
        PetscCallAbort(comm, MPI_Comm_rank(comm, &slow.rank));
        PetscCallAbort(comm, MPI_Allreduce(MPI_IN_PLACE, &slow, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm));
        PetscCallAbort(comm, MPI_Bcast(sample.data(), int(sample.size()), MPI_DOUBLE, slow.rank, comm));
        PetscCallAbort(comm, PetscPrintf(comm,
            "DEVICE_STEP rank=%d t=%.12g geometry_s=%.9f heat_volume_s=%.9f force_volume_s=%.9f heat_slots_s=%.9f force_slots_s=%.9f face_s=%.9f material_s=%.9f force_volume_tangent_s=%.9f material_tangent_s=%.9f\n",
            slow.rank, end, sample[0], sample[1], sample[2], sample[3], sample[4], sample[5], sample[6], sample[7], sample[8]));

        auto& p = result.profile;
        if (ctrl.audit_gamg) {
            double audit_times[] = {p.build_time, p.refresh_time, p.unchanged_time};
            PetscCallAbort(comm, MPI_Bcast(audit_times, 3, MPI_DOUBLE, slow.rank, comm));
            PetscCallAbort(comm, PetscPrintf(comm,
                "GAMG t=%.12g builds=%d refreshes=%d unchanged=%d build_s=%.8f refresh_s=%.8f unchanged_s=%.8f reused_residuals=%d true_ratio=%.12g\n",
                end, p.builds, p.refreshes, p.unchanged, audit_times[0], audit_times[1], audit_times[2], p.reused_residuals, p.max_linear_ratio));
        }
        double v[] = {p.heat, p.material_tangent, p.material_residual, p.stiffness.element, p.stiffness.reduction,
                      p.stiffness.submission, p.residual.element, p.residual.reduction, p.residual.submission,
                      p.bc, p.setup, p.krylov, p.thermal_krylov};
        PetscCallAbort(comm, MPI_Bcast(v, 13, MPI_DOUBLE, slow.rank, comm));
        PetscCallAbort(comm, PetscPrintf(comm,
            "PROFILE rank=%d t=%.9g wall=%.6f heat=%.6f material_tangent=%.6f material_residual=%.6f element_tangent=%.6f stiffness_slots=%.6f stiffness_submit=%.6f element_residual=%.6f rhs_accumulate=%.6f rhs_submit=%.6f bc=%.6f gamg_setup=%.6f krylov=%.6f other=%.6f tangents=%d residuals=%d ksp_iterations=%d\n",
            slow.rank, end, slow.seconds, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11],
            slow.seconds - std::accumulate(v, v + 12, 0.), p.tangents, p.residuals, p.ksp_iterations));
        PetscCallAbort(comm, PetscPrintf(comm,
            "THERMAL_STEP rank=%d t=%.12g solves=%d reviews_reused=%d ksp_s=%.9f\n",
            slow.rank, end, p.thermal_solves, p.thermal_reviews_reused, v[12]));
    }

    const char* setup_names[] = {"reuse", "initial", "layout", "limit", "retry"};
    for (const auto& line : result.mechanical_linear) {
        double seconds[] = {line.setup_seconds, line.solve_seconds};
        PetscCallAbort(comm, MPI_Allreduce(MPI_IN_PLACE, seconds, 2, MPI_DOUBLE, MPI_MAX, comm));
        PetscCallAbort(comm, PetscPrintf(comm,
            "MECH_LINEAR t=%.12g equation=%" PetscInt_FMT " pc_age=%d setup=%s reason=%d ksp_it=%d setup_s=%.9f solve_s=%.9f defect=%.12g tolerance=%.12g\n",
            end, line.equation, line.age, setup_names[int(line.setup)], int(line.reason), line.iterations,
            seconds[0], seconds[1], line.defect, line.tolerance));
    }

    PetscCallAbort(comm, MPI_Allreduce(MPI_IN_PLACE, &wall, 1, MPI_DOUBLE, MPI_MAX, comm));
    std::string blocks;
    for (const auto& counts : result.block_updates) {
        if (!blocks.empty()) blocks += ",";
        blocks += std::to_string(counts[0]) + "/" + std::to_string(counts[1]);
    }
    PetscCallAbort(comm, PetscPrintf(comm,
        "ATTEMPT end=%.12g dt=%.12g accepted=%d outer=%d thermal=%d mechanical=%d blocks=%s heat=%.9g target=%.9g correction=%.9g balance=%.9g status=%d force=%.9g compute_s=%.6f\n",
        end, trial_dt, int(result.accepted), result.iterations, result.thermal_updates, result.mechanical_updates,
        blocks.c_str(), result.heat_residual, result.heat_target, result.correction, result.heat_balance,
        result.heat_status, result.force_residual, wall));
}

} // namespace

PetscErrorCode run_cutting(MPI_Comm comm) {
    const auto opt = parse_cutting_options(comm);
    std::optional<MovingTemperature> temperatures;
    std::optional<TractionTable> tractions;
    if (opt.prescribed) temperatures.emplace(opt.prm_path.parent_path(), *opt.cfg);
    if (opt.grid) tractions.emplace(opt.cfg->input_file(opt.prm_path.parent_path(), "Dataset file"), *opt.cfg);

    const auto mesh_file = (opt.cfg && opt.cfg->has("Mesh file"))
                               ? opt.cfg->input_file(opt.prm_path.parent_path(), "Mesh file")
                               : std::filesystem::path(opt.mesh_path);
    auto forest = mesh_file.empty() ? std::make_unique<FixedForest>(comm, *opt.cfg)
                                    : std::make_unique<FixedForest>(comm, mesh_file);
    auto& mesh = *forest;

    const double initial = opt.cfg ? opt.cfg->number("Initial temperature") : 20.;
    const double end_time = opt.cfg ? opt.cfg->number("End time") : default_end_time;
    const std::string mesh_id = opt.cfg
        ? (opt.cfg->has("Mesh ID") ? opt.cfg->at("Mesh ID")
                                   : opt.prm_path.parent_path().parent_path().filename().string() + "-" + opt.cfg->at("Material model"))
        : default_mesh_id;
    const int slow = opt.cfg ? opt.cfg->integer("Slow increment iterations") : 24;
    const int fast = opt.cfg ? opt.cfg->integer("Fast increment iterations") : 12;
    const double min_dt = opt.cfg ? opt.cfg->number("Minimum dt") : 1e-10;
    const int attempts = opt.cfg ? opt.cfg->integer("Maximum increment attempts") : 10;

    SolidMaterial material = opt.jc ? SolidMaterial{jc03::Material(initial)} : SolidMaterial{LegacyAF(initial)};
    PetscCall(PetscPrintf(comm, "GRID global_cells=%lld model=%s\n",
                          static_cast<long long>(mesh.forest->global_num_quadrants), opt.jc ? "JC03" : "legacy_af"));
    if (opt.cfg && opt.cfg->has("Mechanical linear tolerance")) {
        PetscBool supplied;
        PetscCall(PetscOptionsHasName(nullptr, nullptr, "-mechanical_ksp_rtol", &supplied));
        if (!supplied) PetscCall(PetscOptionsSetValue(nullptr, "-mechanical_ksp_rtol", opt.cfg->at("Mechanical linear tolerance").c_str()));
    }

    FixedGridStep solver(comm, mesh.cells, mesh.nodes, material);
    for (const auto* cost : {&solver.force_layout_stats(), &solver.heat_layout_stats()}) {
        unsigned long long bytes = cost->bytes, total = 0, peak = 0;
        double times[] = {cost->index_seconds, cost->graph_seconds};
        PetscCallMPI(MPI_Allreduce(&bytes, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm));
        PetscCallMPI(MPI_Allreduce(&bytes, &peak, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm));
        PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, times, 2, MPI_DOUBLE, MPI_MAX, comm));
        PetscCall(PetscPrintf(comm, "LAYOUT kind=%s bytes_total=%llu bytes_peak_rank=%llu index_s=%.8f graph_s=%.8f\n",
                              cost == &solver.force_layout_stats() ? "force" : "heat", total, peak, times[0], times[1]));
    }

    Vec u, t;
    PetscCall(VecDuplicate(solver.temperature_layout(), &t));
    PetscCall(VecSet(t, initial));
    PetscCall(VecDuplicate(solver.displacement_layout(), &u));
    PetscCall(VecSet(u, 0));

    auto loads = build_base_loads(comm, opt, mesh, initial, t);
    auto ctrl = build_step_controls(opt);

    std::unique_ptr<MovingBoundary> moving;
    if (opt.prescribed) {
        std::vector<SurfaceNode> surface;
        for (size_t i = 0; i < mesh.nodes.size(); ++i)
            if (std::abs(mesh.nodes[i][2]) < 1e-12) surface.push_back({static_cast<PetscInt>(i), mesh.nodes[i]});
        moving = std::make_unique<MovingBoundary>(t, surface, loads.temperature, *temperatures);
        loads.moving_temperature = moving.get();
        if (opt.restart_path.empty()) {
            moving->refresh(u, 0, 0);
            moving->apply(t, false);
        }
    }

    StepCursor cursor{0, 0, 0, opt.cfg ? opt.cfg->number("Initial dt") : default_dt_max};
    std::filesystem::path source_mesh;
    if (!opt.restart_path.empty()) {
        std::vector<jc03::History> history;
        cursor = load_checkpoint(opt.restart_path.c_str(), mesh_id, t, u, mesh.cells, history);
        solver.restore_history(std::move(history));
        source_mesh = std::filesystem::path(opt.restart_path).parent_path() / "mesh";
    }

    FixedOutput output(opt.out_dir.c_str(), source_mesh, mesh_id, t, mesh.nodes, mesh.cells);
    const auto manifest = (std::filesystem::path(opt.out_dir) / "run-options.txt").string();
    PetscViewer viewer;
    int ranks;
    PetscCallMPI(MPI_Comm_size(comm, &ranks));
    PetscCall(PetscViewerASCIIOpen(comm, manifest.c_str(), &viewer));
    PetscCall(PetscViewerASCIIPrintf(viewer, "case=%s material=%s mpi_ranks=%d endpoint=%.17g\n",
                                     mesh_id.c_str(), opt.jc ? "johnson_cook_03" : "legacy_af", ranks, end_time));
    PetscCall(PetscOptionsView(nullptr, viewer));
    PetscCall(PetscViewerDestroy(&viewer));

    double compute = 0;
    std::array<double, 9> device_seconds{};
    std::array<double, 3> linear_seconds{};
    int easy = 0, previous_stage = -1;
    std::deque<double> rates;
    PetscCall(PetscPrintf(comm, "MODEL %s T0=%g plastic_heat=%d outer_max=%d newton_max=%d end=%.17g\n",
                          opt.jc ? "JC03" : "legacy_af", initial, int(ctrl.plastic_heat),
                          ctrl.max_iterations, ctrl.max_newton, end_time));

    while (cursor.time < end_time) {
        const double event = compute_event_and_dt(opt, cursor, end_time, min_dt, previous_stage, easy, rates);
        StepResult result;
        const int previous_attempts = cursor.attempts;
        const double dt = advance_to_event(cursor, event, min_dt, attempts,
            [&](double end, double trial_dt) {
                configure_step_loads(loads, opt, tractions, cursor.time, end);
                double wall = MPI_Wtime();
                result = solver.advance(t, u, trial_dt, ctrl, loads);
                wall = MPI_Wtime() - wall;
                compute += wall;
                report_attempt(comm, solver, ctrl, result, end, trial_dt, wall, device_seconds, linear_seconds);
                return result.accepted;
            },
            [&] {
                if (opt.cfg && result.temperature_change > ctrl.max_temperature_change && result.heat_status)
                    return .85 * ctrl.max_temperature_change / result.temperature_change;
                return .5;
            });

        update_next_dt(opt, ctrl, result, cursor, dt, previous_attempts, slow, fast, easy, rates);

        const auto& b = result.balance;
        const double w = std::abs(b.internal_work - b.traction_work - b.support_work);
        const double q = std::abs(b.stored_heat - b.plastic_heat - b.surface_heat - b.prescribed_heat);
        PetscCall(PetscPrintf(comm,
            "ACCEPT step=%d time=%.12g internal=%.12g traction=%.12g support=%.12g stored=%.12g plastic=%.12g surface=%.12g prescribed=%.12g dW=%.12g dQ=%.12g\n",
            cursor.accepted, cursor.time, b.internal_work, b.traction_work, b.support_work,
            b.stored_heat, b.plastic_heat, b.surface_heat, b.prescribed_heat, w, q));
        PetscCheck(w < 1e-6 && q < 1e-5, comm, PETSC_ERR_PLIB, "Increment balance exceeded tolerance");

        if (opt.profile_steps && cursor.accepted >= opt.profile_steps) break;
        if (cursor.time == event) {
            const PetscScalar* tv;
            PetscCall(VecGetArrayRead(t, &tv));
            double surface[2]{};
            for (size_t i = 0; i < mesh.nodes.size(); ++i)
                if (mesh.nodes[i][2] == 0) { surface[0] += tv[i]; ++surface[1]; }
            PetscCall(VecRestoreArrayRead(t, &tv));
            PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, surface, 2, MPI_DOUBLE, MPI_SUM, comm));
            output.accepted(cursor, t, u, mesh.cells, solver.history(), material,
                            surface[0] / surface[1], event == end_time);
        }
    }

    PetscReal maxt;
    PetscCall(VecMax(t, nullptr, &maxt));
    double peeq = 0;
    for (const auto& h : solver.history()) peeq = std::max(peeq, h.peeq);
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &peeq, 1, MPI_DOUBLE, MPI_MAX, comm));
    if (ctrl.profile) {
        int rank;
        PetscCallMPI(MPI_Comm_rank(comm, &rank));
        PetscCall(PetscSynchronizedPrintf(comm,
            "RANK_TOTAL rank=%d compute=%.9f device_geometry_material=%.9f device_heat_element=%.9f device_force_element=%.9f device_heat_reduce=%.9f device_force_reduce=%.9f gamg_setup=%.9f mechanical_ksp=%.9f thermal_ksp=%.9f\n",
            rank, compute, device_seconds[0] + device_seconds[6], device_seconds[1],
            device_seconds[2] + device_seconds[5], device_seconds[3], device_seconds[4],
            linear_seconds[0], linear_seconds[1], linear_seconds[2]));
        PetscCall(PetscSynchronizedFlush(comm, PETSC_STDOUT));
    }
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &compute, 1, MPI_DOUBLE, MPI_MAX, comm));
    if (cursor.time == end_time) {
        PetscCall(PetscPrintf(comm, "END_CUT steps=%d attempts=%d time=%.12g Tmax=%.12g PEEQ=%.12g pure_compute=%.6f\n",
                              cursor.accepted, cursor.attempts, cursor.time, maxt, peeq, compute));
    }
    PetscCall(VecDestroy(&u));
    PetscCall(VecDestroy(&t));
    return PETSC_SUCCESS;
}

}
