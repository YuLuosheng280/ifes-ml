#include "driver/heat_control.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

/**
 * @file heat_control.cpp
 * @brief 热学增量收敛判据实现：结合浮点舍入误差底噪（CPU/CUDA）与能量收支误差判断是否收敛。
 */
namespace softwall {
int HeatCheck::status(Mat jacobian,Vec temperature,Vec residual,const std::vector<Prescribed>& fixed,Vec device_mask) const {
    const double limit=std::max(1e-10,tolerance*std::max(1.,increment));
    const double strict_balance=dt*std::sqrt(free_count)*target+energy_error;
    if(!std::isfinite(norm)||!std::isfinite(correction)||!std::isfinite(balance)||!std::isfinite(strict_balance)) return 0;
    if(norm<=target && correction<=limit && std::abs(balance)<=strict_balance) return 1;

    // An upper bound on the largest participating ULP avoids gathering columns for a large correction.
    MPI_Comm comm=PetscObjectComm((PetscObject)jacobian);
    double magnitude;
    PetscCallAbort(comm,VecNorm(temperature,NORM_INFINITY,&magnitude));
    if(correction>8*(std::nextafter(magnitude,INFINITY)-magnitude)) return 0;
#ifdef SOFTWALL_HAS_CUDA
    if(device_mask) {
        const auto v=cuda_roundoff(jacobian,temperature,residual,device_mask);
        return std::isfinite(v[2]) && v[1]<=1 && correction<=8*v[0] && std::abs(balance)<=dt*v[2]+energy_error?2:0;
    }
#endif
    PetscInt begin,end;
    PetscCallAbort(comm,MatGetOwnershipRange(jacobian,&begin,&end));
    std::vector<bool> free(end-begin,true);
    for(const auto& bc:fixed) free[bc.row-begin]=false;
    std::vector<PetscInt> cols;
    std::unordered_map<PetscInt,size_t> index;
    for(PetscInt row=begin;row<end;++row) if(free[row-begin]) {
        PetscInt n;const PetscInt* col;
        PetscCallAbort(comm,MatGetRow(jacobian,row,&n,&col,nullptr));
        for(PetscInt j=0;j<n;++j) if(index.emplace(col[j],cols.size()).second) cols.push_back(col[j]);
        PetscCallAbort(comm,MatRestoreRow(jacobian,row,&n,&col,nullptr));
    }
    IS source;Vec halo;VecScatter gather;
    PetscCallAbort(comm,ISCreateGeneral(PETSC_COMM_SELF,(PetscInt)cols.size(),cols.data(),PETSC_COPY_VALUES,&source));
    PetscCallAbort(comm,VecCreateSeq(PETSC_COMM_SELF,(PetscInt)cols.size(),&halo));
    PetscCallAbort(comm,VecScatterCreate(temperature,source,halo,nullptr,&gather));
    PetscCallAbort(comm,VecScatterBegin(gather,temperature,halo,INSERT_VALUES,SCATTER_FORWARD));
    PetscCallAbort(comm,VecScatterEnd(gather,temperature,halo,INSERT_VALUES,SCATTER_FORWARD));
    const PetscScalar *v,*r;
    PetscCallAbort(comm,VecGetArrayRead(halo,&v));PetscCallAbort(comm,VecGetArrayRead(residual,&r));
    double maxima[2]{},sum=0;
    for(PetscInt row=begin;row<end;++row) if(free[row-begin]) {
        PetscInt n;const PetscInt* col;const PetscScalar* a;
        PetscCallAbort(comm,MatGetRow(jacobian,row,&n,&col,&a));
        double uncertainty=0;
        for(PetscInt j=0;j<n;++j) {
            const double t=v[index.at(col[j])],ulp=std::nextafter(t,INFINITY)-t;
            maxima[0]=std::max(maxima[0],ulp);
            uncertainty+=std::abs(a[j])*ulp;
        }
        uncertainty*=16;
        maxima[1]=std::max(maxima[1],std::abs(r[row-begin])/std::max(std::numeric_limits<double>::min(),uncertainty));
        sum+=uncertainty;
        PetscCallAbort(comm,MatRestoreRow(jacobian,row,&n,&col,&a));
    }
    PetscCallAbort(comm,VecRestoreArrayRead(halo,&v));PetscCallAbort(comm,VecRestoreArrayRead(residual,&r));
    PetscCallAbort(comm,VecScatterDestroy(&gather));PetscCallAbort(comm,VecDestroy(&halo));PetscCallAbort(comm,ISDestroy(&source));
    PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,maxima,2,MPI_DOUBLE,MPI_MAX,comm));
    PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,&sum,1,MPI_DOUBLE,MPI_SUM,comm));
    return std::isfinite(sum) && maxima[1]<=1 && correction<=8*maxima[0] && std::abs(balance)<=dt*sum+energy_error?2:0;
}
}

