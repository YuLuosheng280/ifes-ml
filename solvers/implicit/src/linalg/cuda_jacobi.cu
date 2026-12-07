#include "cuda_jacobi.hpp"
#include <petscdevice.h>
#include <string>
#include <nvtx3/nvToolsExt.h>

/**
 * @file cuda_jacobi.cu
 * @brief 自定义 R19 设备端 Jacobi 预条件器（PCSHELL）：在 GPU 上提取对角、求逆并应用点迭代。
 */
namespace {
class Range {
public:
  explicit Range(const char *name) { nvtxRangePushA(name); }
  ~Range() { nvtxRangePop(); }
};
struct Diagonal { Vec inverse = nullptr; };

__global__ void fix_zero_diagonal(PetscScalar *values, PetscInt n) {
  const auto i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<size_t>(n) && values[i] == 0) values[i] = 1;
}

PetscErrorCode setup(PC pc) {
  Range tag("R19/JACOBI_SETUP");
  Diagonal *state;
  Mat matrix;
  PetscBool known, spd, fix = PETSC_TRUE, absolute = PETSC_FALSE;
  const char *prefix;
  PetscOptions options;
  PetscCall(PCShellGetContext(pc, &state));
  PetscCall(PCGetOperators(pc, nullptr, &matrix));
  PetscCall(PCGetOptionsPrefix(pc, &prefix));
  PetscCall(PetscObjectGetOptions((PetscObject)pc, &options));
  PetscCall(PetscOptionsGetBool(options, prefix, "-pc_jacobi_fixdiagonal", &fix, nullptr));
  PetscCall(PetscOptionsGetBool(options, prefix, "-pc_jacobi_abs", &absolute, nullptr));
  if (!state->inverse) PetscCall(MatCreateVecs(matrix, &state->inverse, nullptr));
  Vec d = state->inverse;
  // CPU Galerkin products leave their coarse values current in host memory.
  // Materialize the local device block once, before PETSc selects the diagonal implementation.
  Mat diagonal_block=matrix;
  PetscBool distributed;
  PetscCall(PetscObjectTypeCompare((PetscObject)matrix,MATMPIAIJCUSPARSE,&distributed));
  if(distributed) {
    Mat off;
    PetscCall(MatMPIAIJGetSeqAIJ(matrix,&diagonal_block,&off,nullptr));
  }
  const PetscScalar* entries;
  PetscCall(MatSeqAIJCUSPARSEGetArrayRead(diagonal_block,&entries));
  PetscCall(MatSeqAIJCUSPARSERestoreArrayRead(diagonal_block,&entries));
  PetscCall(MatGetDiagonal(matrix, d));
  PetscCall(VecReciprocal(d));
  if (absolute) PetscCall(VecAbs(d));
  PetscCall(MatIsSPDKnown(matrix, &known, &spd));
  if (fix && (!known || !spd)) {
    PetscInt n;
    PetscCall(VecGetLocalSize(d, &n));
    if (n) {
      PetscDeviceContext context;
      void *handle;
      PetscScalar *values;
      PetscCall(PetscDeviceContextGetCurrentContext(&context));
      PetscCall(PetscDeviceContextGetStreamHandle(context, &handle));
      const cudaStream_t stream = *static_cast<cudaStream_t *>(handle);
      PetscCall(VecCUDAGetArray(d, &values));
      fix_zero_diagonal<<<1 + (n - 1) / 256, 256, 0, stream>>>(values, n);
      const cudaError_t status = cudaGetLastError();
      PetscCheck(status == cudaSuccess, PETSC_COMM_SELF, PETSC_ERR_GPU, "%s", cudaGetErrorString(status));
      PetscCall(VecCUDARestoreArray(d, &values));
    }
  }
  return PETSC_SUCCESS;
}

PetscErrorCode apply(PC pc, Vec x, Vec y) {
  Range tag("R19/JACOBI_APPLY");
  Diagonal *state;
  PetscCall(PCShellGetContext(pc, &state));
  PetscCall(VecPointwiseMult(y, x, state->inverse));
  return PETSC_SUCCESS;
}

PetscErrorCode destroy(PC pc) {
  Diagonal *state;
  PetscCall(PCShellGetContext(pc, &state));
  PetscCall(VecDestroy(&state->inverse));
  delete state;
  return PETSC_SUCCESS;
}

PetscErrorCode create(PC pc) {
  PetscCall(PCSetType(pc, PCSHELL));
  PetscCall(PCShellSetContext(pc, new Diagonal{}));
  PetscCall(PCShellSetDestroy(pc, destroy));
  PetscCall(PCShellSetName(pc, "R19 CUDA diagonal Jacobi"));
  PetscCall(PCShellSetSetUp(pc, setup));
  PetscCall(PCShellSetApply(pc, apply));
  return PETSC_SUCCESS;
}
}

PetscErrorCode r19::register_cuda_jacobi() {
  return PCRegister("r19_cuda_jacobi", create);
}

PetscErrorCode r19::configure_cuda_gamg_smoothers(KSP ksp) {
  const char *prefix;
  PetscOptions options;
  PetscCall(register_cuda_jacobi());
  PetscCall(KSPGetOptionsPrefix(ksp, &prefix));
  PetscCall(PetscObjectGetOptions((PetscObject)ksp, &options));
  std::string key = "-";
  if (prefix) key += prefix;
  key += "mg_levels_pc_type";
  return PetscOptionsSetValue(options, key.c_str(), "r19_cuda_jacobi");
}
