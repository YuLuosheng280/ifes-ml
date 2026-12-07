#include "linalg/moving_boundary.hpp"
#include "execution/backend.hpp"

/**
 * @file moving_boundary.cpp
 * @brief 移动指定温度边界的 CPU/GPU 统一调度实现：按当前构形刷新活跃表面节点并统计边界热流出。
 */
namespace softwall {
MovingBoundary::MovingBoundary(Vec layout,const std::vector<SurfaceNode>& nodes,const std::vector<Prescribed>& far,
                               const MovingTemperature& table)
    : comm(PetscObjectComm((PetscObject)layout)),law(table),surface(nodes) {
    for(auto v:{&mask,&values,&free,&old_mask,&old_values,&far_mask,&far_values}) PetscCallAbort(comm,VecDuplicate(layout,v));
    BoundaryRows fixed(layout,far);
    fixed.mark(far_mask);
    PetscCallAbort(comm,VecSet(far_values,0));
    fixed.apply(far_values,false);
#ifdef SOFTWALL_HAS_CUDA
    if(cuda_backend) gpu=create_moving_gpu(comm,surface,law.data());
#endif
}
MovingBoundary::~MovingBoundary() {
#ifdef SOFTWALL_HAS_CUDA
    destroy_moving_gpu(gpu);
#endif
    for(auto v:{&mask,&values,&free,&old_mask,&old_values,&far_mask,&far_values}) PetscCallAbort(comm,VecDestroy(v));
}
bool MovingBoundary::refresh(Vec u,double begin,double end,bool track_change) {
    const auto frame=law.frame(begin,end);
    if(track_change) {
        PetscCallAbort(comm,VecCopy(mask,old_mask));PetscCallAbort(comm,VecCopy(values,old_values));
    }
    PetscCallAbort(comm,VecCopy(far_mask,mask));
    PetscCallAbort(comm,VecCopy(far_values,values));
#ifdef SOFTWALL_HAS_CUDA
    if(gpu) update_moving_gpu(gpu,frame,u,mask,values);
    else
#endif
    {
        const double* displacement;
        double *active,*g;
        PetscCallAbort(comm,VecGetArrayRead(u,&displacement));
        PetscCallAbort(comm,VecGetArray(mask,&active));PetscCallAbort(comm,VecGetArray(values,&g));
        for(const auto& node:surface) {
            Point x=node.position;
            for(int d=0;d<3;++d) x[d]+=displacement[3*node.local+d];
            double v;
            if(frame.sample(x,law.data().data(),v)) {active[node.local]=1;g[node.local]=v;}
        }
        PetscInt lo,hi;
        PetscCallAbort(comm,VecGetOwnershipRange(mask,&lo,&hi));
        rows.clear();
        for(PetscInt i=0;i<hi-lo;++i) if(active[i]) rows.push_back({lo+i,0});
        PetscCallAbort(comm,VecRestoreArray(values,&g));PetscCallAbort(comm,VecRestoreArray(mask,&active));
        PetscCallAbort(comm,VecRestoreArrayRead(u,&displacement));
    }
    PetscCallAbort(comm,VecCopy(mask,free));
    PetscCallAbort(comm,VecScale(free,-1));
    PetscCallAbort(comm,VecShift(free,1));
    PetscCallAbort(comm,VecSum(free,&count));
    if(!track_change) return false;
    PetscReal membership,delta;
    PetscCallAbort(comm,VecAXPY(old_mask,-1,mask));PetscCallAbort(comm,VecNorm(old_mask,NORM_INFINITY,&membership));
    PetscCallAbort(comm,VecAXPY(old_values,-1,values));PetscCallAbort(comm,VecNorm(old_values,NORM_INFINITY,&delta));
    return membership>0 || delta>1e-6;
}
void MovingBoundary::apply(Vec field,bool increment) const {
    PetscCallAbort(comm,VecPointwiseMult(field,field,free));
    if(!increment) PetscCallAbort(comm,VecAXPY(field,1,values));
}
double MovingBoundary::global_reaction(Vec rhs) const {
    double reaction;
    PetscCallAbort(comm,VecDot(mask,rhs,&reaction));
    return reaction;
}
}
