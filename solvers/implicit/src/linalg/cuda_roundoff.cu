#include "driver/heat_control.hpp"
#include "execution/device_storage.cuh"
#include <petscdevice.h>
#include <cfloat>

/**
 * @file cuda_roundoff.cu
 * @brief CUDA 设备端热学 CSR 矩阵浮点舍入误差底噪估计（用于 heat_control 收敛底噪判定）。
 */
namespace softwall {
namespace {
struct DeviceCSR {
    const PetscInt *row{},*col{};
    const double* values{};
};
void read_csr(Mat m,DeviceCSR& a,MPI_Comm comm) {
    PetscCallAbort(comm,MatSeqAIJCUSPARSEGetArrayRead(m,&a.values));
    PetscCallAbort(comm,MatSeqAIJCUSPARSEGetIJ(m,PETSC_FALSE,&a.row,&a.col));
}
void restore_csr(Mat m,DeviceCSR& a,MPI_Comm comm) {
    PetscCallAbort(comm,MatSeqAIJCUSPARSERestoreIJ(m,PETSC_FALSE,&a.row,&a.col));
    PetscCallAbort(comm,MatSeqAIJCUSPARSERestoreArrayRead(m,&a.values));
}
__device__ void uncertainty(DeviceCSR a,int row,const double* t,double& maximum,double& sum) {
    for(PetscInt k=a.row[row];k<a.row[row+1];++k) {
        const double v=t[a.col[k]],ulp=nextafter(v,static_cast<double>(INFINITY))-v;
        maximum=fmax(maximum,ulp);
        sum+=fabs(a.values[k])*ulp;
    }
}
__global__ void bounds(PetscInt count,DeviceCSR diag,DeviceCSR off,const double* t,const double* ghost,
                       const double* r,const double* fixed,double* output) {
    const PetscInt i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count || fixed[i]) return;
    double maximum=0,w=0;
    uncertainty(diag,i,t,maximum,w);
    if(off.row) uncertainty(off,i,ghost,maximum,w);
    w*=16;
    atomicMax(reinterpret_cast<unsigned long long*>(output),__double_as_longlong(maximum));
    atomicMax(reinterpret_cast<unsigned long long*>(output+1),__double_as_longlong(fabs(r[i])/fmax(DBL_MIN,w)));
    atomicAdd(output+2,w);
}
}
std::array<double,3> cuda_roundoff(Mat matrix,Vec t,Vec rhs,Vec mask) {
    MPI_Comm comm=PetscObjectComm((PetscObject)matrix);
    PetscBool mpi;
    PetscCallAbort(comm,PetscObjectTypeCompare((PetscObject)matrix,MATMPIAIJCUSPARSE,&mpi));
    Mat diag=matrix,off=nullptr;
    Vec halo=nullptr;
    VecScatter scatter=nullptr;
    const double* ghost=nullptr;
    if(mpi) {
        const PetscInt* columns;
        PetscCallAbort(comm,MatMPIAIJGetSeqAIJ(matrix,&diag,&off,&columns));
        PetscInt n;
        PetscCallAbort(comm,MatGetSize(off,nullptr,&n));
        IS from;
        PetscCallAbort(comm,ISCreateGeneral(PETSC_COMM_SELF,n,columns,PETSC_COPY_VALUES,&from));
        PetscCallAbort(comm,VecCreateSeqCUDA(PETSC_COMM_SELF,n,&halo));
        PetscCallAbort(comm,VecScatterCreate(t,from,halo,nullptr,&scatter));
        PetscCallAbort(comm,ISDestroy(&from));
        PetscCallAbort(comm,VecScatterBegin(scatter,t,halo,INSERT_VALUES,SCATTER_FORWARD));
        PetscCallAbort(comm,VecScatterEnd(scatter,t,halo,INSERT_VALUES,SCATTER_FORWARD));
        PetscCallAbort(comm,VecCUDAGetArrayRead(halo,&ghost));
    }
    DeviceCSR d,o;
    read_csr(diag,d,comm);
    if(off) read_csr(off,o,comm);
    const double *temp,*r,*fixed;
    PetscCallAbort(comm,VecCUDAGetArrayRead(t,&temp));
    PetscCallAbort(comm,VecCUDAGetArrayRead(rhs,&r));
    PetscCallAbort(comm,VecCUDAGetArrayRead(mask,&fixed));
    PetscInt n;
    PetscCallAbort(comm,VecGetLocalSize(t,&n));
    PetscDeviceContext ctx;
    void* handle;
    PetscCallAbort(comm,PetscDeviceContextGetCurrentContext(&ctx));
    PetscCallAbort(comm,PetscDeviceContextGetStreamHandle(ctx,&handle));
    const auto stream=*static_cast<cudaStream_t*>(handle);
    DeviceStorage<double> result;
    result.allocate(comm,3);
    result.zero(3,stream);
    if(n) bounds<<<(n+127)/128,128,0,stream>>>(n,d,o,temp,ghost,r,fixed,result.data());
    std::array<double,3> v{};
    cuda_check(cudaMemcpyAsync(v.data(),result.data(),sizeof(v),cudaMemcpyDeviceToHost,stream),comm);
    cuda_check(cudaStreamSynchronize(stream),comm);
    PetscCallAbort(comm,VecCUDARestoreArrayRead(mask,&fixed));
    PetscCallAbort(comm,VecCUDARestoreArrayRead(rhs,&r));
    PetscCallAbort(comm,VecCUDARestoreArrayRead(t,&temp));
    if(off) {
        restore_csr(off,o,comm);
        PetscCallAbort(comm,VecCUDARestoreArrayRead(halo,&ghost));
        PetscCallAbort(comm,VecScatterDestroy(&scatter));
        PetscCallAbort(comm,VecDestroy(&halo));
    }
    restore_csr(diag,d,comm);
    PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,v.data(),2,MPI_DOUBLE,MPI_MAX,comm));
    PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,v.data()+2,1,MPI_DOUBLE,MPI_SUM,comm));
    return v;
}
}
