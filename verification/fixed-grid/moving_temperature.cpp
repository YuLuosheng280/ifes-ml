#include "linalg/thermal_solve.hpp"
#include <algorithm>
#include <cmath>

using namespace softwall;
namespace {
Mat chain(MPI_Comm comm) {
    Mat a;
    PetscCallAbort(comm,MatCreateAIJ(comm,PETSC_DECIDE,PETSC_DECIDE,3,3,3,nullptr,3,nullptr,&a));
    const PetscScalar entries[3][3]={{2,-1,0},{-1,3,-1},{0,-1,2}};
    PetscInt first,end;
    PetscCallAbort(comm,MatGetOwnershipRange(a,&first,&end));
    for (PetscInt i=first; i<end; ++i) for (PetscInt j=0; j<3; ++j)
        if (entries[i][j]) PetscCallAbort(comm,MatSetValue(a,i,j,entries[i][j],INSERT_VALUES));
    PetscCallAbort(comm,MatAssemblyBegin(a,MAT_FINAL_ASSEMBLY));
    PetscCallAbort(comm,MatAssemblyEnd(a,MAT_FINAL_ASSEMBLY));
    return a;
}

PetscErrorCode test(MPI_Comm comm) {
    Mat base=chain(comm), fresh=chain(comm);
    Vec old,x,y,v,work;
    PetscCall(MatCreateVecs(base,&old,&x)); PetscCall(VecDuplicate(x,&y));
    PetscCall(VecDuplicate(x,&v)); PetscCall(VecDuplicate(x,&work));
    PetscCall(VecSet(old,4));
    PetscInt first,end;
    PetscCall(VecGetOwnershipRange(old,&first,&end));
    auto bc=[&](PetscInt row,double value) {
        std::vector<Prescribed> result;
        if (row>=first && row<end) result.push_back({row,value});
        return result;
    };
    {
        ThermalSolve reuse(base), rebuilt(fresh);
        reuse.prepare(base,old,bc(0,4));
        PetscCheck(reuse.solve(x)>0,comm,PETSC_ERR_NOT_CONVERGED,"First increment");
        PetscCall(VecAXPY(x,-1,old)); PetscReal first_error;
        PetscCall(VecNorm(x,NORM_INFINITY,&first_error)); PetscCall(VecAXPY(x,1,old));
        PetscCall(VecCopy(x,old));
        reuse.prepare(base,old,bc(2,9)); rebuilt.prepare(fresh,old,bc(2,9));
        PetscCheck(reuse.solve(x)>0 && rebuilt.solve(y)>0,comm,PETSC_ERR_NOT_CONVERGED,"Second increment");
        const PetscScalar exact_a[3][3]={{2,-1,0},{-1,3,0},{0,0,1}};
        const PetscScalar exact_b[]={4,13,9}, exact_x[]={5,6,9}, test_x[]={1,-2,3}, exact_ax[]={4,-7,3};
        const PetscInt columns[]={0,1,2};
        double matrix_error=0;
        for (auto m : {reuse.matrix(),rebuilt.matrix()}) for (PetscInt row=first; row<end; ++row) {
            PetscScalar entries[3]; PetscCall(MatGetValues(m,1,&row,3,columns,entries));
            for (int col=0; col<3; ++col) matrix_error=std::max(matrix_error,std::abs(entries[col]-exact_a[row][col]));
        }
        PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE,&matrix_error,1,MPI_DOUBLE,MPI_MAX,comm));
        auto fill=[&](Vec dest,const PetscScalar* array) {
            PetscScalar* a; PetscCallAbort(comm,VecGetArrayWrite(dest,&a));
            std::copy(array+first,array+end,a); PetscCallAbort(comm,VecRestoreArrayWrite(dest,&a));
        };
        auto diff=[&](Vec a,Vec b) {
            PetscReal err; PetscCallAbort(comm,VecCopy(a,work)); PetscCallAbort(comm,VecAXPY(work,-1,b));
            PetscCallAbort(comm,VecNorm(work,NORM_INFINITY,&err)); return err;
        };
        fill(v,exact_x);
        const double solution=std::max(diff(x,v),diff(x,y));
        fill(v,exact_b);
        const double rhs=std::max(diff(reuse.rhs(),v),diff(reuse.rhs(),rebuilt.rhs()));
        fill(v,test_x); PetscCall(MatMult(reuse.matrix(),v,x)); PetscCall(MatMult(rebuilt.matrix(),v,y));
        fill(v,exact_ax); const double action=std::max(diff(x,y),diff(x,v));
        PetscCall(PetscPrintf(comm,"RELEASE first=%.12g matrix=%.12g Ax=%.12g rhs=%.12g temperature=%.12g\n",
                              first_error,matrix_error,action,rhs,solution));
        PetscCheck(std::max({first_error,matrix_error,action,rhs,solution})<1e-11,comm,PETSC_ERR_PLIB,"Moving boundary mismatch");
    }
    for (auto* p : {&old,&x,&y,&v,&work}) PetscCall(VecDestroy(p));
    PetscCall(MatDestroy(&base)); PetscCall(MatDestroy(&fresh)); return PETSC_SUCCESS;
}
}
int main(int argc,char** argv) {
    PetscCall(PetscInitialize(&argc,&argv,nullptr,nullptr));
    PetscCallAbort(PETSC_COMM_WORLD,test(PETSC_COMM_WORLD));
    return PetscFinalize();
}
