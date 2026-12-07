#pragma once
#include "linalg/coo.hpp"
#include "app/grid_traction.hpp"
#include "app/analytic_surface.hpp"
#include "linalg/nodal_read.hpp"
#include "physics/jc03.hpp"
#include <memory>

/**
 * @file device_grid.hpp
 * @brief CUDA 设备端全流程单元计算与装配协调器接口（几何、材料、热/力单元、COO 归并、设备端历史）。
 */
namespace softwall {
struct ThermalSurface {
    bool moving_flux=true;
    double film=100,ambient=20;
};
class DeviceGrid {
public:
    using Rule=std::array<VolumePoint,8>;
    DeviceGrid(MPI_Comm,const std::vector<Cell>&,const std::vector<Rule>&,
               const std::vector<Temperature>&,const std::vector<std::array<int,8>>&,
               NodalRead<1>&,NodalRead<3>&,CooSystem<1>&,CooSystem<3>&,
               double reference_temperature,bool legacy_af=true);
    ~DeviceGrid();
    void begin(Vec t,Vec u,Vec fixed_t,Vec fixed_u,double begin,double end,AnalyticParameters parameters={});
    void configure_grid(GridTraction,const std::vector<Point>&);
    bool evaluate(Vec t,Vec u,double dt,bool tangent);
    void force(double begin,double end,bool tangent,CooTiming*);
    void heat(Vec t,double dt,double begin,double end,bool tangent,std::array<double,5>& energy,
              ThermalSurface surface={});
    void update_heat(double dt);
    void update_heat(const jc03::Response* device_response,double dt);
    void set_temperature_mask(Vec mask);
    std::array<double,2> work(double begin,double end);
    void accept();
    void restore(const std::vector<jc03::History>&);
    const std::vector<jc03::History>& history() const;
    // Device intervals in seconds: field gather and geometry, heat/force volume integration,
    // heat/force reduction, force face integration, material, tangent volume and tangent material.
    std::array<double,9> finish_timing();
private:
    struct State;
    std::unique_ptr<State> state;
};
}
