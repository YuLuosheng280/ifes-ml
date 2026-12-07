#pragma once
#include <cuda_runtime.h>
#include <petscsys.h>
#include <utility>

/**
 * @file device_storage.cuh
 * @brief RAII 封装的 CUDA 显存缓冲区模板 DeviceStorage<T>，管理分配、清零、H2D 上传与释放。
 */
namespace softwall {
inline void cuda_check(cudaError_t error,MPI_Comm comm) {
    PetscCheckAbort(error==cudaSuccess,comm,PETSC_ERR_GPU,"%s",cudaGetErrorString(error));
}
// Device storage for one local rank. Uploads and kernels are ordered on the PETSc stream.
template<class T> class DeviceStorage {
public:
    DeviceStorage() = default;
    DeviceStorage(const DeviceStorage&) = delete;
    DeviceStorage& operator=(const DeviceStorage&) = delete;
    ~DeviceStorage() { if(ptr) cuda_check(cudaFree(ptr),comm); }
    void allocate(MPI_Comm c,size_t count) {
        comm=c;
        if(!count) return;
        const size_t bytes=count*sizeof(T);
        size_t free_bytes=0,total_bytes=0;
        cuda_check(cudaMemGetInfo(&free_bytes,&total_bytes),comm);
        const auto error=cudaMalloc(&ptr,bytes);
        PetscCheckAbort(error==cudaSuccess,comm,PETSC_ERR_GPU,
                        "cudaMalloc requested=%zu free_before=%zu total=%zu: %s",
                        bytes,free_bytes,total_bytes,cudaGetErrorString(error));
    }
    void upload(const T* source,size_t count,cudaStream_t stream) {
        if(count) cuda_check(cudaMemcpyAsync(ptr,source,count*sizeof(T),cudaMemcpyHostToDevice,stream),comm);
    }
    void zero(size_t count,cudaStream_t stream) {
        if(count) cuda_check(cudaMemsetAsync(ptr,0,count*sizeof(T),stream),comm);
    }
    T* data() const { return ptr; }
    void swap(DeviceStorage& other) { std::swap(ptr,other.ptr); }
private:
    MPI_Comm comm=MPI_COMM_SELF;
    T* ptr=nullptr;
};
}
