#pragma once
#include "execution/material_batch.hpp"
#include "fem/finite_hex8.hpp"
#include "app/grid_traction.hpp"
#include "app/analytic_surface.hpp"
#include "linalg/coo.hpp"
#include "linalg/nodal_read.hpp"
#include "linalg/thermal_solve.hpp"
#include "fem/mean_dilatation.hpp"
#include <functional>
#include <memory>
#include <limits>
#include <optional>
#ifdef SOFTWALL_HAS_CUDA
#include "execution/device_grid.hpp"
#include "linalg/cuda_mixed_gamg.hpp"
#endif

/**
 * @file fixed_step.hpp
 * @brief 固定网格热力耦合增量求解器接口：管理热→力嵌套迭代、COO 装配、线性求解与历史提交/回滚。
 */
namespace softwall {
class MovingBoundary;
struct StepLoads {
    // Owned independent rows; both boundary lists contain absolute end-of-step values.
    std::vector<Prescribed> temperature, displacement;
    std::function<Temperature(const Cell&,const Corners&)> heat_load;
    std::function<Corners(const Cell&,const Corners&)> force_load;
    std::function<void(const Cell&,const Corners&,StiffnessMatrix&)> traction_tangent;
    std::function<Temperature(const Cell&,const Corners&,const Temperature&)> film_load;
    std::function<Temperature(const Cell&,const Corners&)> nodal_film_coefficient;
    std::optional<std::array<double,2>> surface_interval;
    AnalyticParameters analytic{};
    double film=100,ambient=20;
    GridTraction traction_frame{};
    const std::vector<Point>* traction_table=nullptr;
    MovingBoundary* moving_temperature=nullptr;
    std::array<double,2> boundary_interval{};
};
struct StepControls {
    double reference_heat_capacity, conductivity, heat_residual_limit, force_residual_limit;
    int max_iterations;
    double max_temperature_change=std::numeric_limits<double>::infinity();
    bool measure_balance=false;
    bool lump_capacity=false;
    std::function<double(double)> heat_capacity_at, conductivity_at;
    bool profile=false,audit_gamg=false;
    int max_newton=0;
    bool c3d8t_temperature=false, mean_dilatation=false;
    std::function<double(double)> capacity_derivative, conductivity_derivative;
    bool plastic_heat=true;
};
struct IncrementBalance {
    double internal_work=0, traction_work=0, support_work=0;
    double stored_heat=0, plastic_heat=0, surface_heat=0, prescribed_heat=0;
};
enum class MechanicalSetup { reuse, initial, layout, limit, retry };
struct MechanicalLinearRecord {
    PetscInt equation;
    int age, iterations;
    MechanicalSetup setup;
    KSPConvergedReason reason;
    double setup_seconds, solve_seconds, defect, tolerance;
};
struct StepResult {
    bool accepted=false;
    int iterations=0,thermal_updates=0,mechanical_updates=0;
    std::vector<std::array<int,2>> block_updates;
    double heat_target=0,correction=0,heat_balance=0,temperature_change=0;
    int heat_status=0;
    double heat_residual=0, force_residual=0;
    double first_solve_delay=0, first_mechanical_setup=0;
    struct {
        CooTiming stiffness,residual;
        double material_tangent=0,material_residual=0,setup=0,krylov=0,bc=0,heat=0,thermal_krylov=0;
        int thermal_solves=0,thermal_reviews_reused=0;
        int tangents=0,residuals=0,ksp_iterations=0;
        int builds=0,refreshes=0,unchanged=0,reused_residuals=0;
        double build_time=0,refresh_time=0,unchanged_time=0,max_linear_ratio=0;
    } profile;
    std::vector<MechanicalLinearRecord> mechanical_linear;
    IncrementBalance balance;
    std::array<double,7> seconds{}; // thermal solve, material+tangent, force assembly+BC, KSP setup, solve, material, remaining residual assembly
};
class FixedGridStep {
public:
    FixedGridStep(MPI_Comm comm,const std::vector<Cell>& cells,std::vector<Point> owned_nodes,
                  SolidMaterial material);
    ~FixedGridStep();
    FixedGridStep(const FixedGridStep&)=delete;
    FixedGridStep& operator=(const FixedGridStep&)=delete;
    Vec temperature_layout() const { return thermal.rhs(); }
    const CooLayoutCost& force_layout_stats() const {return mechanical.layout_stats();}
    const CooLayoutCost& heat_layout_stats() const {return thermal.layout_stats();}
    Vec displacement_layout() const { return mechanical.rhs(); }
    void restore_history(std::vector<jc03::History> committed);
    const std::vector<jc03::History>& history() const;
    std::array<double,9> finish_device_timing();
    // Caller fields and point history are committed together on success.
    StepResult advance(Vec temperature,Vec displacement,double dt,const StepControls&,const StepLoads&);
private:
    bool evaluate(Vec temperature, Vec displacement,double dt,bool tangent,const StepControls&);
    StepResult advance_nested(Vec,Vec,double,const StepControls&,const StepLoads&);
    IncrementBalance measure(Vec start_u, double dt, const StepControls&, const StepLoads&,
                             double support_work, double prescribed_heat);
    void heat_system(double dt,const StepControls&,const StepLoads&);
    void force_system(bool tangent,const StepLoads&,CooTiming* timing=nullptr);
    MPI_Comm comm;
    const std::vector<Cell>& cells;
    std::vector<Point> nodes;
    CooSystem<1> thermal;
    CooSystem<3> mechanical;
    NodalRead<1> read_t;
    NodalRead<3> read_u;
    MaterialBatch points;
#ifdef SOFTWALL_HAS_CUDA
    std::unique_ptr<DeviceGrid> device;
    std::unique_ptr<r19::MixedGamg> mixed_gamg;
#endif
    std::vector<std::array<VolumePoint,8>> reference;
    std::vector<Corners> current;
    std::vector<Temperature> vertex_weights;
    std::vector<std::array<int,8>> nearest;
    std::vector<MeanDilatation> mixed;
    std::vector<Temperature> old_t, local_t;
    std::vector<std::array<double,24>> local_u;
    std::vector<jc03::Input> inputs;
    std::unique_ptr<ThermalSolve> heat;
    KSP mechanics;
    PetscObjectId interpolation_id=0;
    PetscObjectState mechanical_pattern=0;
    int mechanical_pc_solves=0;
    PetscInt mechanical_equations=0;
    Vec t,u,du,thermal_residual;
};
}
