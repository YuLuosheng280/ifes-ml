#pragma once
#include <petscksp.h>

/**
 * @file cuda_jacobi.hpp
 * @brief R19 自定义 CUDA Jacobi 预条件器、GAMG 平滑器配置及多卡 UCX CUDA IPC 传输检查接口。
 */
namespace r19 {
PetscErrorCode register_cuda_jacobi();
PetscErrorCode configure_cuda_gamg_smoothers(KSP ksp);
PetscErrorCode register_cuda_coarse();
PetscErrorCode configure_cuda_mechanics(KSP ksp);
PetscErrorCode check_cuda_transport(MPI_Comm comm);
}
