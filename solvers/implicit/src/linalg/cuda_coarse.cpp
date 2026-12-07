#include "cuda_jacobi.hpp"
#include <nvtx3/nvToolsExt.h>
#include <string>

/**
 * @file cuda_coarse.cpp
 * @brief CUDA GAMG 力学平滑器配置：注册设备端 Jacobi 平滑与最粗层稠密精确 LU（解除 CPU 固定）。
 */
namespace {
struct Range {
    explicit Range(const char* name) { nvtxRangePushA(name); }
    ~Range() { nvtxRangePop(); }
};
// A local exact LU for a size-reduced coarse grid. PETSc cuSPARSE SpMM
// packs A into a CUDA dense matrix; PETSc dense CUDA factors and solves it.
struct DenseLU {Mat identity=nullptr, factor=nullptr;};
PetscErrorCode dense_setup(PC pc) {
  DenseLU* s; Mat a; PetscInt n; MPI_Comm c=PetscObjectComm((PetscObject)pc);
  PetscCall(PCShellGetContext(pc,&s)); PetscCall(PCGetOperators(pc,nullptr,&a));
  PetscCall(MatGetSize(a,&n,nullptr));
  if(n==0) return PETSC_SUCCESS;
  if(!s->identity) {
    Range tag("R19/COARSE_IDENTITY");
    PetscCall(MatCreateSeqDenseCUDA(c,n,n,nullptr,&s->identity));
    PetscCall(MatZeroEntries(s->identity)); PetscCall(MatShift(s->identity,1));
  }
  PetscCall(MatDestroy(&s->factor));
  { Range tag("R19/COARSE_PACK"); PetscCall(MatMatMult(a,s->identity,MAT_INITIAL_MATRIX,PETSC_DETERMINE,&s->factor)); }
  { Range tag("R19/COARSE_NUMERIC_LU"); PetscCall(MatLUFactor(s->factor,nullptr,nullptr,nullptr)); }
  return PETSC_SUCCESS;
}
PetscErrorCode dense_apply(PC pc,Vec x,Vec y) {
  Range tag("R19/COARSE_TRIANGULAR_SOLVE");
  DenseLU* s; PetscCall(PCShellGetContext(pc,&s));
  if(s->factor) PetscCall(MatSolve(s->factor,x,y));
  return PETSC_SUCCESS;
}
PetscErrorCode dense_destroy(PC pc) {
  DenseLU* s; PetscCall(PCShellGetContext(pc,&s));
  PetscCall(MatDestroy(&s->identity)); PetscCall(MatDestroy(&s->factor)); delete s;
  return PETSC_SUCCESS;
}
PetscErrorCode dense_create(PC pc) {
  PetscCall(PCSetType(pc,PCSHELL)); PetscCall(PCShellSetContext(pc,new DenseLU{}));
  PetscCall(PCShellSetName(pc,"R19 PETSc CUDA dense exact LU"));
  PetscCall(PCShellSetSetUp(pc,dense_setup)); PetscCall(PCShellSetApply(pc,dense_apply));
  PetscCall(PCShellSetDestroy(pc,dense_destroy)); return PETSC_SUCCESS;
}
}

PetscErrorCode r19::register_cuda_coarse() {
    return PCRegister("r19_cuda_lu",dense_create);
}

PetscErrorCode r19::configure_cuda_mechanics(KSP ksp) {
    PC pc;
    const char* prefix;
    PetscOptions options;
    PetscCall(KSPGetPC(ksp,&pc));
    PetscCall(PCGAMGSetCpuPinCoarseGrids(pc,PETSC_FALSE));
    PetscCall(PCGAMGSetReuseInterpolation(pc,PETSC_TRUE));
    PetscCall(configure_cuda_gamg_smoothers(ksp));
    PetscCall(register_cuda_coarse());
    PetscCall(KSPGetOptionsPrefix(ksp,&prefix));
    PetscCall(PetscObjectGetOptions((PetscObject)ksp,&options));
    const std::string base=std::string("-")+(prefix?prefix:"")+"mg_coarse_";
    PetscCall(PetscOptionsSetValue(options,(base+"pc_type").c_str(),PCBJACOBI));
    PetscCall(PetscOptionsSetValue(options,(base+"sub_ksp_type").c_str(),KSPPREONLY));
    PetscCall(PetscOptionsSetValue(options,(base+"sub_pc_type").c_str(),"r19_cuda_lu"));
    return PETSC_SUCCESS;
}
