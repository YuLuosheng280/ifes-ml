#include <petscksp.h>
#include <algorithm>

namespace {
PetscErrorCode run(MPI_Comm comm) {
    PetscCall(PetscLogDefaultBegin());
    Mat A;Vec b,x,r;KSP ksp;PC pc;
    constexpr PetscInt N=1024;
    PetscCall(MatCreateAIJ(comm,PETSC_DECIDE,PETSC_DECIDE,N,N,4,nullptr,3,nullptr,&A));
    PetscInt begin,end;PetscCall(MatGetOwnershipRange(A,&begin,&end));
    for(PetscInt i=begin;i<end;++i) {
        PetscCall(MatSetValue(A,i,i,3.,INSERT_VALUES));
        if(i>0) PetscCall(MatSetValue(A,i,i-1,-1.,INSERT_VALUES));
        if(i+1<N) PetscCall(MatSetValue(A,i,i+1,-1.,INSERT_VALUES));
    }
    PetscCall(MatAssemblyBegin(A,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(A,MAT_FINAL_ASSEMBLY));
    PetscCall(MatCreateVecs(A,&x,&b));PetscCall(VecDuplicate(b,&r));PetscCall(VecSet(b,1.));
    PetscCall(KSPCreate(comm,&ksp));PetscCall(KSPSetType(ksp,KSPFGMRES));PetscCall(KSPGetPC(ksp,&pc));PetscCall(PCSetType(pc,PCGAMG));
    PetscCall(KSPSetOperators(ksp,A,A));PetscCall(KSPSetTolerances(ksp,1e-8,1e-12,PETSC_DEFAULT,PETSC_DEFAULT));
    PetscObjectId last_id=0;
    PetscLogEvent event;PetscCall(PetscLogEventGetId("PCSetUp_GAMG+",&event));
    for(int mode=0;mode<4;++mode) {
        if(mode==1) PetscCall(VecScale(b,2.));
        if(mode==2) PetscCall(MatShift(A,.1));
        if(mode==3) {
            PetscCall(MatSetOption(A,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_FALSE));
            for(PetscInt i=begin;i<end;++i) PetscCall(MatSetValue(A,i,(i+N/2)%N,-.05,INSERT_VALUES));
            PetscCall(MatAssemblyBegin(A,MAT_FINAL_ASSEMBLY));PetscCall(MatAssemblyEnd(A,MAT_FINAL_ASSEMBLY));
        }
        if(mode>=2) PetscCall(KSPSetOperators(ksp,A,A));
        PetscEventPerfInfo before,after;PetscCall(PetscLogEventGetPerfInfo(0,event,&before));
        PetscCall(KSPSolve(ksp,b,x));PetscCall(PetscLogEventGetPerfInfo(0,event,&after));
        KSPConvergedReason reason;PetscCall(KSPGetConvergedReason(ksp,&reason));
        PetscInt levels;Mat P;PetscObjectId id;PetscCall(PCMGGetLevels(pc,&levels));
        PetscCheck(levels>1,comm,PETSC_ERR_PLIB,"Expected multilevel test matrix");
        PetscCall(PCMGGetInterpolation(pc,levels-1,&P));PetscCall(PetscObjectGetId((PetscObject)P,&id));
        PetscCall(MatMult(A,x,r));PetscCall(VecAXPY(r,-1.,b));
        double residual,rhs;PetscCall(VecNorm(r,NORM_2,&residual));PetscCall(VecNorm(b,NORM_2,&rhs));
        const int setups=after.count-before.count;
        PetscCheck(reason>0 && residual<=std::max(1e-12,1e-8*rhs),comm,PETSC_ERR_NOT_CONVERGED,"True residual exceeds threshold");
        PetscCheck(setups==(mode==1?0:1) && ((id!=last_id)==(mode==0 || mode==3)),comm,PETSC_ERR_PLIB,"Unexpected GAMG setup path");
        PetscCall(PetscPrintf(comm,"REUSE_CASE mode=%d setups=%d new_interpolation=%d true_relative=%.12g\n",mode,setups,(int)(id!=last_id),residual/rhs));
        last_id=id;
    }
    PetscCall(KSPDestroy(&ksp));PetscCall(VecDestroy(&r));PetscCall(VecDestroy(&b));PetscCall(VecDestroy(&x));PetscCall(MatDestroy(&A));
    return PETSC_SUCCESS;
}
}
int main(int argc,char** argv) {PetscCall(PetscInitialize(&argc,&argv,nullptr,nullptr));PetscCallAbort(PETSC_COMM_WORLD,run(PETSC_COMM_WORLD));return PetscFinalize();}

