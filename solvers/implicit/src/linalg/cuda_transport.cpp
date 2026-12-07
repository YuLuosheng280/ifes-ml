#include "cuda_jacobi.hpp"
#include <cuda_runtime_api.h>
#include <mpi-ext.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>

/**
 * @file cuda_transport.cpp
 * @brief 多卡启动传输门禁：校验 CUDA-aware MPI 支持、UCX PML/CUDA IPC 配置及卡间 P2P 可达性。
 */
#include <string>

namespace {
// UCX 1.22 prints a table for each endpoint configuration used by a tag operation.
// Require a direct route for the entire positive length range in each GPU table.
bool direct_protocols(const char *filename) {
  std::ifstream log(filename);
  std::string line;
  bool table = false, send = false, transfer = false, has_route = false;
  while (std::getline(log, line)) {
    if (line.find("| ") == std::string::npos) continue;
    const bool tag = line.find("tagged message by ucp_tag_send") != std::string::npos;
    const bool rndv = line.find("rendezvous data ") != std::string::npos;
    if (tag || rndv || line.find("message by ucp_") != std::string::npos) {
      if (table && !has_route) return false;
      table = (tag && line.find("from cuda/GPU") != std::string::npos) ||
              (rndv && line.find("cuda/GPU") != std::string::npos && line.find("host") == std::string::npos);
      send |= table && tag;
      transfer |= table && rndv;
      has_route = false;
    } else if (table && line.find("..") != std::string::npos) {
      if (line.find(" 1..inf ") == std::string::npos || line.find("zero-copy") == std::string::npos ||
          line.find("| cuda_ipc/cuda ") == std::string::npos) return false;
      has_route = true;
    }
  }
  return send && transfer && (!table || has_route);
}
}

PetscErrorCode r19::check_cuda_transport(MPI_Comm comm) {
  int rank, ranks;
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCallMPI(MPI_Comm_size(comm, &ranks));
  if (ranks == 1) return PETSC_SUCCESS;
  const char *pml = std::getenv("OMPI_MCA_pml"), *log = std::getenv("UCX_LOG_FILE");
  PetscBool aware = PETSC_FALSE;
  PetscCall(PetscOptionsGetBool(nullptr, nullptr, "-use_gpu_aware_mpi", &aware, nullptr));
  PetscCheck(pml && std::string(pml) == "ucx" && log && aware && MPIX_Query_cuda_support(),
             comm, PETSC_ERR_SUP, "R19 multi-GPU requires the single-node UCX launcher and GPU-aware MPI");
  Vec tx, rx;
  PetscCall(VecCreateSeqCUDA(PETSC_COMM_SELF, 1, &tx));
  PetscCall(VecDuplicate(tx, &rx));
  PetscCall(VecSet(tx, rank + 1));
  const PetscScalar *s;
  PetscScalar *r;
  PetscCall(VecCUDAGetArrayRead(tx, &s));
  PetscCall(VecCUDAGetArrayWrite(rx, &r));
  PetscCheck(cudaDeviceSynchronize() == cudaSuccess, comm, PETSC_ERR_GPU, "CUDA send buffer unavailable");
  for (int step = 1; step < ranks; ++step) {
    const int from = (rank + ranks - step) % ranks, to = (rank + step) % ranks;
    MPI_Request req[2];
    PetscCallMPI(MPI_Recv_init(r, 1, MPIU_SCALAR, from, 0, comm, &req[0]));
    PetscCallMPI(MPI_Send_init(s, 1, MPIU_SCALAR, to, 0, comm, &req[1]));
    PetscCallMPI(MPI_Startall(2, req));
    PetscCallMPI(MPI_Waitall(2, req, MPI_STATUSES_IGNORE));
    PetscCallMPI(MPI_Request_free(&req[0]));
    PetscCallMPI(MPI_Request_free(&req[1]));
    PetscScalar received;
    PetscCheck(cudaMemcpy(&received, r, sizeof(received), cudaMemcpyDeviceToHost) == cudaSuccess &&
               received == from + 1, comm, PETSC_ERR_GPU, "CUDA MPI peer %d data mismatch", from);
  }
  PetscCall(VecCUDARestoreArrayWrite(rx, &r));
  PetscCall(VecCUDARestoreArrayRead(tx, &s));
  PetscCall(VecDestroy(&rx));
  PetscCall(VecDestroy(&tx));
  std::fflush(nullptr);
  PetscCheck(direct_protocols(log), comm, PETSC_ERR_SUP,
             "UCX failed CUDA IPC protocol verification on rank %d (see %s)", rank, log);
  PetscCall(PetscPrintf(comm, "R19_UCX_P2P=PASS all ordered peers, CUDA IPC for 1..inf bytes\n"));
  return PETSC_SUCCESS;
}
