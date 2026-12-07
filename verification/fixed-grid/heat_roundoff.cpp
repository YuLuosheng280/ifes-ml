#include "driver/heat_control.hpp"
#include <cmath>
#include <stdexcept>
using namespace softwall;
namespace {
PetscErrorCode run(MPI_Comm comm) {
    Mat A; Vec t,r;
    int ranks;PetscCallMPI(MPI_Comm_size(comm,&ranks));
    const PetscInt local=2/ranks;
    PetscCall(MatCreateAIJ(comm,local,local,2,2,local,nullptr,2-local,nullptr,&A));
    PetscInt begin,end;
    PetscCall(MatGetOwnershipRange(A,&begin,&end));
    const PetscInt cols[]={0,1};
    for(PetscInt i=begin;i<end;++i) {
        const double coeff[]={i==0?3.:-1.,i==1?3.:-1.};
        PetscCall(MatSetValues(A,1,&i,2,cols,coeff,INSERT_VALUES));
    }
    PetscCall(MatAssemblyBegin(A,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(A,MAT_FINAL_ASSEMBLY));
    PetscCall(MatCreateVecs(A,&t,&r));
    for(PetscInt i=begin;i<end;++i) PetscCall(VecSetValue(t,i,i?256.:20.,INSERT_VALUES));
    PetscCall(VecAssemblyBegin(t));PetscCall(VecAssemblyEnd(t));
    const double ulp=std::nextafter(256.,INFINITY)-256.;
    // Row 0 needs the larger ULP from the remote column to pass.
    PetscCall(VecSet(r,0));
    if(begin==0) PetscCall(VecSetValue(r,0,10*ulp,INSERT_VALUES));
    PetscCall(VecAssemblyBegin(r));PetscCall(VecAssemblyEnd(r));
    HeatCheck h{10*ulp,1e-16,ulp,0,1,0,0,2,1e-7};
    auto expect=[&](int wanted) {if(h.status(A,t,r,{})!=wanted) throw std::runtime_error("Unexpected thermal acceptance branch");};
    expect(2);h.balance=1e-6;expect(0);
    h.balance=0;h.correction=9*ulp;expect(0);
    h.correction=ulp;h.target=1e-10;expect(1);
    h.target=1e-16;PetscCall(VecScale(r,100));h.norm*=100;expect(0);
    PetscCall(PetscPrintf(comm,"HEAT_CONTROL strict=1 roundoff=2 rejected=3 checks=5\n"));
    PetscCall(VecDestroy(&t));PetscCall(VecDestroy(&r));PetscCall(MatDestroy(&A));return PETSC_SUCCESS;
}
}
int main(int argc,char** argv) {
    PetscCall(PetscInitialize(&argc,&argv,nullptr,nullptr));PetscCallAbort(PETSC_COMM_WORLD,run(PETSC_COMM_WORLD));return PetscFinalize();
}

