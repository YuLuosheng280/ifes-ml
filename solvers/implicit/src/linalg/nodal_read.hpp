#pragma once
#include "mesh/forest.hpp"
#include "execution/backend.hpp"
#include <petscvec.h>
#include <algorithm>
#include <vector>

/**
 * @file nodal_read.hpp
 * @brief 跨 MPI 进程节点场读取（Ghost Scatter）与反向节点贡献归并模板（支持 CPU 与 CUDA 设备指针）。
 */

namespace softwall {
// Gather only independent nodes used by locally owned cells; hanging corners use the same H as assembly.
template<int B> class NodalRead {
public:
    using Values = std::array<double,8*B>;
    NodalRead(Vec layout, const std::vector<Cell>& cells) : comm(PetscObjectComm((PetscObject)layout)) {
        std::vector<PetscInt> nodes;
        for (const auto& cell : cells)
            for (const auto& h : cell.corner)
                for (int j=0; j<h.count; ++j) nodes.push_back(static_cast<PetscInt>(h.node[j]));
        std::sort(nodes.begin(),nodes.end());
        nodes.erase(std::unique(nodes.begin(),nodes.end()),nodes.end());
        corners.resize(cells.size());
        for (size_t e=0; e<cells.size(); ++e)
            for (int a=0; a<8; ++a) {
                auto& local=corners[e][a];
                local=cells[e].corner[a];
                for (int j=0; j<local.count; ++j)
                    local.node[j]=std::lower_bound(nodes.begin(),nodes.end(),local.node[j])-nodes.begin();
            }
        std::vector<PetscInt> indices;
        for (auto n : nodes) for (int c=0; c<B; ++c) indices.push_back(B*n+c);
        IS from;
        PetscCallAbort(comm,ISCreateGeneral(PETSC_COMM_SELF,(PetscInt)indices.size(),indices.data(),PETSC_COPY_VALUES,&from));
        PetscCallAbort(comm,VecCreate(PETSC_COMM_SELF,&buffer));
        PetscCallAbort(comm,VecSetSizes(buffer,(PetscInt)indices.size(),(PetscInt)indices.size()));
        PetscCallAbort(comm,VecSetType(buffer,cuda_backend ? VECSEQCUDA : VECSEQ));
        PetscCallAbort(comm,VecScatterCreate(layout,from,buffer,nullptr,&scatter));
        PetscCallAbort(comm,ISDestroy(&from));
    }
    const auto& corner_map() const { return corners; }
    Vec master_buffer() const {return buffer;}
    void sum_to_owners(Vec field) {
        PetscCallAbort(comm,VecSet(field,0));
        PetscCallAbort(comm,VecScatterBegin(scatter,buffer,field,ADD_VALUES,SCATTER_REVERSE));
        PetscCallAbort(comm,VecScatterEnd(scatter,buffer,field,ADD_VALUES,SCATTER_REVERSE));
    }
    Vec gather_masters(Vec field) {
        PetscCallAbort(comm,VecScatterBegin(scatter,field,buffer,INSERT_VALUES,SCATTER_FORWARD));
        PetscCallAbort(comm,VecScatterEnd(scatter,field,buffer,INSERT_VALUES,SCATTER_FORWARD));
        return buffer;
    }
    void gather(Vec field,std::vector<Values>& values) {
        gather_masters(field);
        const PetscScalar* local;
        PetscCallAbort(comm,VecGetArrayRead(buffer,&local));
        values.assign(corners.size(),Values{});
        for (size_t e=0; e<corners.size(); ++e)
            for (int a=0; a<8; ++a) {
                const auto& h=corners[e][a];
                for (int j=0; j<h.count; ++j)
                    for (int c=0; c<B; ++c) values[e][B*a+c]+=h.weight()*local[B*h.node[j]+c];
            }
        PetscCallAbort(comm,VecRestoreArrayRead(buffer,&local));
    }
    NodalRead(const NodalRead&) = delete;
    NodalRead& operator=(const NodalRead&) = delete;
    ~NodalRead() {
        PetscCallAbort(comm,VecScatterDestroy(&scatter));
        PetscCallAbort(comm,VecDestroy(&buffer));
    }
private:
    MPI_Comm comm;
    std::vector<std::array<NodeInterpolation,8>> corners;
    Vec buffer;
    VecScatter scatter;
};
}
