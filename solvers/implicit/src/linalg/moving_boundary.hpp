#pragma once
#include "app/moving_temperature.hpp"
#include "linalg/boundary.hpp"
#include <memory>

/**
 * @file moving_boundary.hpp
 * @brief 移动指定温度边界的活跃节点集合跟踪、边界释放恢复及 CPU/GPU 掩码同步。
 */
namespace softwall {
// Rows/points are locally owned independent nodes of the tracked surface.
struct SurfaceNode { PetscInt local; Point position; };
struct MovingBoundaryGPU;
class MovingBoundary {
public:
    MovingBoundary(Vec layout,const std::vector<SurfaceNode>&,const std::vector<Prescribed>& far,
                   const MovingTemperature&);
    ~MovingBoundary();
    bool refresh(Vec displacement,double begin,double end,bool track_change=false);
    void apply(Vec field,bool increment) const;
    double global_reaction(Vec load) const;
    double free_count() const {return count;}
    Vec active_mask() const {return mask;}
    const auto& cpu_rows() const {return rows;}
private:
    MPI_Comm comm;
    const MovingTemperature& law;
    std::vector<SurfaceNode> surface;
    std::vector<Prescribed> rows;
    Vec mask{},values{},free{},old_mask{},old_values{},far_mask{},far_values{};
    double count{};
    MovingBoundaryGPU* gpu=nullptr;
};
MovingBoundaryGPU* create_moving_gpu(MPI_Comm,const std::vector<SurfaceNode>&,const std::vector<double>&);
void destroy_moving_gpu(MovingBoundaryGPU*);
void update_moving_gpu(MovingBoundaryGPU*,ThermalFrame,Vec displacement,Vec mask,Vec values);
}
