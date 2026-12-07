#pragma once
#include <petscsys.h>
#include <cstdio>
#include <stdexcept>

/**
 * @file collective_io.hpp
 * @brief MPI 集体文件 I/O 错误同步辅助模板，确保任一进程写盘失败时全体进程一致报错。
 */
namespace softwall {
template<class F> void collective_io(MPI_Comm comm,F op) {
    int success=1;
    try {op();} catch(const std::exception& e) {
        int rank; MPI_Comm_rank(comm,&rank); std::fprintf(stderr,"I/O rank %d: %s\n",rank,e.what()); success=0;
    }
    PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,&success,1,MPI_INT,MPI_MIN,comm));
    if(!success) throw std::runtime_error("Collective I/O operation failed");
}
}
