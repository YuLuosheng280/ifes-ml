#include "linalg/moving_boundary.hpp"
#include "execution/device_storage.cuh"
#include <petscdevice.h>

/**
 * @file cuda_moving_boundary.cu
 * @brief 移动指定温度边界的 CUDA 设备端核函数：更新活跃节点掩码并直接写入设备端温度向量。
 */
namespace softwall {
struct MovingBoundaryGPU {
    MPI_Comm comm;
    cudaStream_t stream;
    size_t size;
    DeviceStorage<SurfaceNode> nodes;
    DeviceStorage<double> table;
};
MovingBoundaryGPU* create_moving_gpu(MPI_Comm comm,const std::vector<SurfaceNode>& nodes,const std::vector<double>& t) {
    auto g=std::make_unique<MovingBoundaryGPU>();
    g->comm=comm;g->size=nodes.size();
    PetscDeviceContext ctx;void* handle;
    PetscCallAbort(comm,PetscDeviceContextGetCurrentContext(&ctx));
    PetscCallAbort(comm,PetscDeviceContextGetStreamHandle(ctx,&handle));
    g->stream=*static_cast<cudaStream_t*>(handle);
    g->nodes.allocate(comm,nodes.size());g->nodes.upload(nodes.data(),nodes.size(),g->stream);
    g->table.allocate(comm,t.size());g->table.upload(t.data(),t.size(),g->stream);
    cuda_check(cudaStreamSynchronize(g->stream),comm);
    return g.release();
}
void destroy_moving_gpu(MovingBoundaryGPU* g) {delete g;}
__global__ void sample_boundary(size_t n,const SurfaceNode* rows,ThermalFrame frame,const double* table,
                                const double* u,double* mask,double* prescribed) {
    const size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const auto& node=rows[i];
    Point x=node.position;
    for(int d=0;d<3;++d) x[d]+=u[3*node.local+d];
    double value;
    if(frame.sample(x,table,value)) {mask[node.local]=1;prescribed[node.local]=value;}
}
void update_moving_gpu(MovingBoundaryGPU* g,ThermalFrame frame,Vec displacement,Vec mask,Vec values) {
    const double* u;
    double *active,*p;
    PetscCallAbort(g->comm,VecCUDAGetArrayRead(displacement,&u));
    PetscCallAbort(g->comm,VecCUDAGetArray(mask,&active));
    PetscCallAbort(g->comm,VecCUDAGetArray(values,&p));
    if(g->size) sample_boundary<<<(g->size+127)/128,128,0,g->stream>>>(g->size,g->nodes.data(),frame,g->table.data(),u,active,p);
    cuda_check(cudaGetLastError(),g->comm);
    PetscCallAbort(g->comm,VecCUDARestoreArray(values,&p));
    PetscCallAbort(g->comm,VecCUDARestoreArray(mask,&active));
    PetscCallAbort(g->comm,VecCUDARestoreArrayRead(displacement,&u));
}
}
