#include "app/cutting.hpp"
#include "execution/backend.hpp"
#ifdef SOFTWALL_HAS_CUDA
#include "linalg/cuda_jacobi.hpp"
#endif
#include <p4est.h>

/**
 * @file main.cpp
 * @brief 隐式求解器 `implicit_solver` 进程入口：初始化 PETSc/MPI、CUDA 传输检查与 p4est，并调用切削工况驱动。
 */
int main(int argc, char** argv) {
    PetscCall(PetscInitialize(&argc, &argv, nullptr,
        "R19 implicit fixed-grid cutting: -case <inputs> or -mesh <mesh file>; -output <new run directory>\n"));
    PetscBool cuda = PETSC_FALSE;
    PetscCall(PetscOptionsGetBool(nullptr, nullptr, "-r19_cuda", &cuda, nullptr));
    softwall::cuda_backend = cuda == PETSC_TRUE;
    if (softwall::cuda_backend) {
#ifdef SOFTWALL_HAS_CUDA
        PetscCallAbort(PETSC_COMM_WORLD, r19::check_cuda_transport(PETSC_COMM_WORLD));
        PetscCallAbort(PETSC_COMM_WORLD, r19::register_cuda_jacobi());
#else
        SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_SUP, "CUDA requires a SOFTWALL_IMPLICIT_CUDA build");
#endif
    }
    sc_init(PETSC_COMM_WORLD, 0, 0, nullptr, SC_LP_ERROR);
    p4est_init(nullptr, SC_LP_ERROR);
    PetscCallAbort(PETSC_COMM_WORLD, softwall::run_cutting(PETSC_COMM_WORLD));
    sc_finalize();
    return PetscFinalize();
}