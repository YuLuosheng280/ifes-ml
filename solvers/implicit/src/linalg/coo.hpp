#pragma once
#include "mesh/forest.hpp"
#include "execution/backend.hpp"
#include <petscksp.h>
#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

/**
 * @file coo.hpp
 * @brief PETSc 分布式矩阵 COO 预分配、唯一槽位归并及批量提交适配层（支持 CPU AIJ 与 CUDA AIJCUSPARSE）。
 */

namespace softwall {
struct CooLayoutCost {
    size_t bytes=0;
    double index_seconds=0, graph_seconds=0;
};
struct CooTiming {double element=0, reduction=0, submission=0;};
struct ElementSlots { size_t first; std::array<double,8> weights; };
struct DeviceCooGraph {
    std::vector<PetscInt> nodes;
    std::vector<std::array<PetscInt,2>> pairs;
};
// The callback fills one element at a time. A null tangent requests only the physical RHS.
template<int B> struct ElementSystem {
    using Vector=std::array<double,8*B>;
    using Matrix=std::array<Vector,8*B>;
};

template<int B> class CooSystem {
    using Vector=typename ElementSystem<B>::Vector;
    using Matrix=typename ElementSystem<B>::Matrix;
    using Key=std::pair<PetscInt,PetscInt>;
    MPI_Comm comm;
    const std::vector<Cell>& cells;
    std::vector<ElementSlots> cell_map;
    DeviceCooGraph device_graph_;
    std::vector<PetscInt> block_slots;
    CooLayoutCost layout_cost;
    std::vector<PetscScalar> values;
    Mat matrix_=nullptr;
    Vec rhs_=nullptr;
    int submissions_=0;
    int batches_=0;

    static PetscInt dof(p4est_gloidx_t node,int component) {
        if (node>(std::numeric_limits<PetscInt>::max()-component)/B)
            throw std::overflow_error("Degree of freedom exceeds PetscInt");
        return static_cast<PetscInt>(B*node+component);
    }
    template<class Visit>
    static void visit_pairs(const Cell& cell,Visit visit) {
        for(int a=0;a<8;++a) for(int m=0;m<cell.corner[a].count;++m)
            for(int b=0;b<8;++b) for(int n=0;n<cell.corner[b].count;++n)
                visit(a,b,cell.corner[a].node[m],cell.corner[b].node[n]);
    }
public:
    CooSystem(MPI_Comm communicator,const std::vector<Cell>& owned_cells,PetscInt owned_nodes)
        : comm(communicator), cells(owned_cells) { rebuild_layout(owned_nodes); }

    // Collective. A new mesh, independent-node numbering or hanging constraint stencil requires a new layout.
    // Dirichlet rows are imposed on the assembled operator and do not change the interpolation stencil.
    void rebuild_layout(PetscInt owned_nodes) {
        const double start=MPI_Wtime();
        PetscCallAbort(comm,MatDestroy(&matrix_));
        PetscCallAbort(comm,VecDestroy(&rhs_));
        std::vector<PetscInt> rows,cols;
        {
            std::map<Key,PetscInt> blocks;
            size_t count=0;
            for(const auto& cell:cells) visit_pairs(cell,[&](int,int,p4est_gloidx_t row,p4est_gloidx_t col) {
                blocks.try_emplace({dof(row,0),dof(col,0)},0);
                ++count;
            });
            cell_map.resize(cells.size());block_slots.resize(count);
            values.resize(blocks.size()*B*B);
            rows.reserve(values.size());cols.reserve(values.size());
            size_t next=0;
            for(auto& [key,slot]:blocks) {
                PetscCallAbort(comm,PetscIntCast(next++,&slot));
                for(int i=0;i<B;++i) for(int j=0;j<B;++j) {
                    rows.push_back(key.first+i);cols.push_back(key.second+j);
                }
            }
            const double index_start=MPI_Wtime();
            size_t pos=0;
            for(size_t e=0;e<cells.size();++e) {
                const auto& cell=cells[e];
                cell_map[e].first=pos;
                for(int a=0;a<8;++a) cell_map[e].weights[a]=cell.corner[a].weight();
                visit_pairs(cell,[&](int,int,p4est_gloidx_t row,p4est_gloidx_t col){
                    block_slots[pos++]=blocks.at({dof(row,0),dof(col,0)});
                });
            }
            layout_cost.index_seconds=MPI_Wtime()-index_start;
            layout_cost.bytes=cell_map.capacity()*sizeof(ElementSlots)+block_slots.capacity()*sizeof(PetscInt);
            if(cuda_backend) {
                auto& graph=device_graph_;
                graph.nodes.clear();
                graph.pairs.clear();
                for(const auto& entry:blocks) {
                    const PetscInt node=entry.first.first/B;
                    if(graph.nodes.empty() || graph.nodes.back()!=node) graph.nodes.push_back(node);
                }
                auto index=[&](PetscInt row) {
                    return static_cast<PetscInt>(std::lower_bound(graph.nodes.begin(),graph.nodes.end(),row/B)-graph.nodes.begin());
                };
                graph.pairs.reserve(blocks.size());
                for(const auto& entry:blocks) graph.pairs.push_back({index(entry.first.first),index(entry.first.second)});
            }
        }
        const PetscInt local=dof(owned_nodes,0);
        PetscCallAbort(comm,MatCreate(comm,&matrix_));
        PetscCallAbort(comm,MatSetSizes(matrix_,local,local,PETSC_DETERMINE,PETSC_DETERMINE));
        PetscCallAbort(comm,MatSetType(matrix_,cuda_backend ? MATAIJCUSPARSE : MATAIJ));
        PetscCallAbort(comm,MatSetBlockSize(matrix_,B));
        PetscCallAbort(comm,MatSetPreallocationCOO(matrix_,static_cast<PetscCount>(rows.size()),rows.data(),cols.data()));
        PetscCallAbort(comm,MatCreateVecs(matrix_,nullptr,&rhs_));
        layout_cost.graph_seconds=MPI_Wtime()-start;
    }
    CooSystem(const CooSystem&)=delete;
    CooSystem& operator=(const CooSystem&)=delete;
    ~CooSystem() {
        PetscCallAbort(comm,VecDestroy(&rhs_));
        PetscCallAbort(comm,MatDestroy(&matrix_));
    }
    const CooLayoutCost& layout_stats() const {return layout_cost;}
    Mat matrix() const {return matrix_;}
    const DeviceCooGraph& device_graph() const {return device_graph_;}
    const auto& slots() const {return block_slots;}
    const auto& cell_slots() const {return cell_map;}
    Vec rhs() const {return rhs_;}
    int submissions() const {return submissions_;}
    int batches() const {return batches_;}

    template<class Evaluate>
    void update(size_t batch_size,bool tangent,Evaluate evaluate,CooTiming* timing=nullptr) {
        if (!batch_size) throw std::invalid_argument("Empty batch size");
        if (tangent) std::fill(values.begin(),values.end(),0.);
        PetscCallAbort(comm,VecSet(rhs_,0));
        batches_=0;
        // Each batch owns its element values until they have been reduced to unique slots.
        std::vector<Vector> loads(std::min(batch_size,cells.size()));
        std::vector<Matrix> matrices(tangent ? loads.size() : 0);
        for (size_t first=0; first<cells.size(); first+=loads.size()) {
            const size_t count=std::min(loads.size(),cells.size()-first);
            ++batches_;
            double stamp=timing?MPI_Wtime():0;
            for (size_t j=0; j<count; ++j)
                evaluate(cells[first+j],loads[j],tangent ? &matrices[j] : nullptr);
            if(timing) {const double now=MPI_Wtime();timing->element+=now-stamp;stamp=now;}
            for (size_t j=0; j<count; ++j) {
                const auto& cell=cells[first+j];
                const auto& map=cell_map[first+j];
                for(int a=0;a<8;++a) for(int i=0;i<B;++i) for(int m=0;m<cell.corner[a].count;++m) {
                    const PetscInt row=dof(cell.corner[a].node[m],i);
                    PetscCallAbort(comm,VecSetValue(rhs_,row,map.weights[a]*loads[j][B*a+i],ADD_VALUES));
                }
                if(tangent) {
                    size_t pos=map.first;
                    for(int a=0;a<8;++a) for(int m=0;m<cell.corner[a].count;++m)
                        for(int b=0;b<8;++b) for(int n=0;n<cell.corner[b].count;++n) {
                            auto* dst=values.data()+size_t(block_slots[pos++])*B*B;
                            const double w=map.weights[a]*map.weights[b];
                            for(int i=0;i<B;++i) for(int k=0;k<B;++k)
                                dst[B*i+k]+=w*matrices[j][B*a+i][B*b+k];
                        }
                }
            }
            if(timing) timing->reduction+=MPI_Wtime()-stamp;
        }
        const double stamp=timing?MPI_Wtime():0;
        PetscCallAbort(comm,VecAssemblyBegin(rhs_));
        PetscCallAbort(comm,VecAssemblyEnd(rhs_));
        if (tangent) {
            PetscCallAbort(comm,MatSetValuesCOO(matrix_,values.data(),INSERT_VALUES));
            ++submissions_;
        }
        if(timing) timing->submission+=MPI_Wtime()-stamp;
    }
};
}
