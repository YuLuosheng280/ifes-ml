#include "linalg/boundary.hpp"
#include "execution/backend.hpp"
#include <limits>

/**
 * @file boundary.cpp
 * @brief Dirichlet 边界行列消元、支承反力功计量及 GAMG 三维刚体近零空间向量构造实现。
 */
namespace softwall {
BoundaryRows::BoundaryRows(Vec layout, const std::vector<Prescribed>& rows)
    : comm(PetscObjectComm((PetscObject)layout)) {
    std::vector<PetscInt> indices;
    indices.reserve(rows.size());
    PetscInt n;
    PetscCallAbort(comm,PetscIntCast(rows.size(),&n));
    PetscCallAbort(comm,VecCreate(PETSC_COMM_SELF,&prescribed));
    PetscCallAbort(comm,VecSetSizes(prescribed,n,n));
    PetscCallAbort(comm,VecSetType(prescribed,cuda_backend ? VECSEQCUDA : VECSEQ));
    PetscScalar* data;
    PetscCallAbort(comm,VecGetArrayWrite(prescribed,&data));
    for (PetscInt i=0;i<n;++i) {
        indices.push_back(rows[i].row);
        data[i]=rows[i].increment;
    }
    PetscCallAbort(comm,VecRestoreArrayWrite(prescribed,&data));
    IS source;
    PetscCallAbort(comm,ISCreateGeneral(PETSC_COMM_SELF,n,indices.data(),PETSC_COPY_VALUES,&source));
    PetscCallAbort(comm,VecScatterCreate(layout,source,prescribed,nullptr,&scatter));
    PetscCallAbort(comm,ISDestroy(&source));
    PetscCallAbort(comm,VecDuplicate(prescribed,&zeros));
    PetscCallAbort(comm,VecDuplicate(prescribed,&scratch));
    PetscCallAbort(comm,VecSet(zeros,0));
}

BoundaryRows::~BoundaryRows() {
    PetscCallAbort(comm,VecScatterDestroy(&scatter));
    for(auto v:{&prescribed,&zeros,&scratch,&increment}) PetscCallAbort(comm,VecDestroy(v));
}

void BoundaryRows::apply(Vec field,bool homogeneous) const {
    Vec packed=homogeneous ? zeros : prescribed;
    PetscCallAbort(comm,VecScatterBegin(scatter,packed,field,INSERT_VALUES,SCATTER_REVERSE));
    PetscCallAbort(comm,VecScatterEnd(scatter,packed,field,INSERT_VALUES,SCATTER_REVERSE));
}

void BoundaryRows::gather(Vec field,Vec packed) const {
    PetscCallAbort(comm,VecScatterBegin(scatter,field,packed,INSERT_VALUES,SCATTER_FORWARD));
    PetscCallAbort(comm,VecScatterEnd(scatter,field,packed,INSERT_VALUES,SCATTER_FORWARD));
}

void BoundaryRows::mark(Vec field) const {
    PetscCallAbort(comm,VecSet(field,0));
    PetscCallAbort(comm,VecSet(scratch,1));
    PetscCallAbort(comm,VecScatterBegin(scatter,scratch,field,INSERT_VALUES,SCATTER_REVERSE));
    PetscCallAbort(comm,VecScatterEnd(scatter,scratch,field,INSERT_VALUES,SCATTER_REVERSE));
}

double BoundaryRows::sum(Vec field) const {
    gather(field,scratch);
    PetscScalar total;
    PetscCallAbort(comm,VecSum(scratch,&total));
    return total;
}

void BoundaryRows::set_step_start(Vec initial) {
    if(!increment) PetscCallAbort(comm,VecDuplicate(prescribed,&increment));
    gather(initial,scratch);
    PetscCallAbort(comm,VecWAXPY(increment,-1.,scratch,prescribed));
}

double BoundaryRows::support_work(Vec force) const {
    gather(force,scratch);
    PetscScalar work;
    PetscCallAbort(comm,VecDot(scratch,increment,&work));
    return -work;
}

void constrain(Mat matrix, Vec rhs, const std::vector<Prescribed>& owned) {
    MPI_Comm comm=PetscObjectComm((PetscObject)matrix);
    Vec prescribed;
    PetscCallAbort(comm,VecDuplicate(rhs,&prescribed));
    PetscCallAbort(comm,VecSet(prescribed,0));
    std::vector<PetscInt> rows;
    for (const auto& entry:owned) {
        rows.push_back(entry.row);
        PetscCallAbort(comm,VecSetValue(prescribed,entry.row,entry.increment,INSERT_VALUES));
    }
    PetscCallAbort(comm,VecAssemblyBegin(prescribed));
    PetscCallAbort(comm,VecAssemblyEnd(prescribed));
    PetscCallAbort(comm,MatZeroRowsColumns(matrix,static_cast<PetscInt>(rows.size()),rows.data(),1,prescribed,rhs));
    PetscCallAbort(comm,VecDestroy(&prescribed));
}

void attach_rigid_modes(Mat matrix,const std::vector<Point>& coordinates,
                        const std::vector<Prescribed>& owned) {
    MPI_Comm comm=PetscObjectComm((PetscObject)matrix);
    PetscInt start,end;
    PetscCallAbort(comm,MatGetOwnershipRange(matrix,&start,&end));
    PetscCheckAbort(end-start==3*static_cast<PetscInt>(coordinates.size()),comm,PETSC_ERR_ARG_SIZ,"Nodal layout mismatch");
    std::vector<Vec> basis;
    Point local_sum{},center{};
    for (const auto& x:coordinates)
        for (int i=0;i<3;++i) local_sum[i]+=x[i];
    PetscCallAbort(comm,MPI_Allreduce(local_sum.data(),center.data(),3,MPI_DOUBLE,MPI_SUM,comm));
    PetscInt size;
    PetscCallAbort(comm,MatGetSize(matrix,&size,nullptr));
    for (auto& v:center) v/=size/3;
    for(int mode=0;mode<6;++mode) {
        Vec v;
        PetscCallAbort(comm,MatCreateVecs(matrix,&v,nullptr));
        PetscScalar* local;
        PetscCallAbort(comm,VecGetArray(v,&local));
        for(size_t a=0;a<coordinates.size();++a) {
            Point value{};
            const int axis=mode%3;
            if(mode<3) value[axis]=1;
            else {
                const int j=(axis+1)%3,k=(axis+2)%3;
                value[j]=center[k]-coordinates[a][k];
                value[k]=coordinates[a][j]-center[j];
            }
            for(int i=0;i<3;++i) local[3*a+i]=value[i];
        }
        for(const auto& entry:owned) local[entry.row-start]=0;
        PetscCallAbort(comm,VecRestoreArray(v,&local));
        PetscReal initial,norm;
        PetscCallAbort(comm,VecNorm(v,NORM_2,&initial));
        for(Vec q:basis) {
            PetscScalar product;
            PetscCallAbort(comm,VecDot(q,v,&product));
            PetscCallAbort(comm,VecAXPY(v,-product,q));
        }
        PetscCallAbort(comm,VecNorm(v,NORM_2,&norm));
        if(norm>64*std::numeric_limits<PetscReal>::epsilon()*initial) {
            PetscCallAbort(comm,VecScale(v,1/norm));
            basis.push_back(v);
        } else PetscCallAbort(comm,VecDestroy(&v));
    }
    MatNullSpace modes;
    PetscCallAbort(comm,MatNullSpaceCreate(comm,PETSC_FALSE,static_cast<PetscInt>(basis.size()),basis.data(),&modes));
    PetscCallAbort(comm,MatSetNearNullSpace(matrix,modes));
    PetscCallAbort(comm,MatNullSpaceDestroy(&modes));
    for(Vec& v:basis) PetscCallAbort(comm,VecDestroy(&v));
}
}
