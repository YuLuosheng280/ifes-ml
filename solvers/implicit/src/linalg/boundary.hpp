#pragma once
#include "fem/hex8.hpp"
#include <petscksp.h>
#include <vector>

/**
 * @file boundary.hpp
 * @brief 独立节点分量约束（Dirichlet 边界消元）、支承反力/功统计及 GAMG 三维刚体近零空间构造。
 */
namespace softwall {
struct Prescribed {
    PetscInt row;
    PetscScalar increment;
};
// Owned rows only. The packed vectors have PETSC_COMM_SELF so sums and work
// remain local contributions to the driver's existing balance reductions.
class BoundaryRows {
public:
    BoundaryRows(Vec layout, const std::vector<Prescribed>& rows);
    ~BoundaryRows();
    BoundaryRows(const BoundaryRows&) = delete;
    BoundaryRows& operator=(const BoundaryRows&) = delete;
    void apply(Vec field, bool homogeneous) const;
    void mark(Vec field) const;
    double sum(Vec field) const;
    void set_step_start(Vec initial);
    double support_work(Vec force) const;
private:
    void gather(Vec field, Vec packed) const;
    MPI_Comm comm;
    VecScatter scatter{};
    Vec prescribed{}, zeros{}, scratch{}, increment{};
};
void constrain(Mat matrix, Vec rhs, const std::vector<Prescribed>& owned);
void attach_rigid_modes(Mat matrix,const std::vector<Point>& owned_coordinates,
                        const std::vector<Prescribed>& owned);
}
