#pragma once
#include "execution/device_storage.cuh"
#include "linalg/coo.hpp"
#include "linalg/nodal_read.hpp"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <numeric>

/**
 * @file device_assembly.cuh
 * @brief CUDA 设备端单元贡献归并（COO 槽位累加、节点 RHS 反向归并、约束置零与矩阵提交）。
 */
namespace softwall {
namespace detail {

using CornerMap = std::array<NodeInterpolation, 8>;

constexpr int kThreads = 128;
constexpr int kBatchSize = 1024;

inline int cuda_blocks(int n) { return (n + kThreads - 1) / kThreads; }

struct NvtxRange {
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
};

template<class T>
void copy_vector(DeviceStorage<T>& storage, MPI_Comm comm, const std::vector<T>& src, cudaStream_t stream) {
    storage.allocate(comm, src.size());
    storage.upload(src.data(), src.size(), stream);
}

template<int B>
__global__ void sum_rhs(int nodes, const int* offsets, const int* corners, const ElementSlots* maps,
                        const typename ElementSystem<B>::Vector* loads, double* rhs) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B * nodes) return;
    const int node = row / B, component = row % B;
    double value = 0;
    for (int p = offsets[node]; p < offsets[node + 1]; ++p) {
        const int e = corners[p] / 8, a = corners[p] % 8;
        value += maps[e].weights[a] * loads[e][a * B + component];
    }
    rhs[row] = value;
}

template<int B>
__global__ void reduce_elements(int first, int count, const CornerMap* map,
                                const ElementSlots* maps, const PetscInt* slots,
                                const typename ElementSystem<B>::Matrix* K, double* values) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= count * 8 * B) return;
    const int local = task / (8 * B), e = first + local, a = task / B % 8, i = task % B;
    const auto& corners = map[e];
    const auto& layout = maps[e];
    size_t prefix = 0, total = 0;
    for (int b = 0; b < 8; ++b) {
        if (b < a) prefix += corners[b].count;
        total += corners[b].count;
    }
    size_t pos = layout.first + prefix * total;
    for (int m = 0; m < corners[a].count; ++m) {
        for (int b = 0; b < 8; ++b) for (int n = 0; n < corners[b].count; ++n) {
            auto* dst = values + size_t(slots[pos++]) * B * B + i * B;
            for (int d = 0; d < B; ++d)
                atomicAdd(dst + d, layout.weights[a] * layout.weights[b] * K[local][B * a + i][B * b + d]);
        }
    }
}

// Prescribed absolute values were applied to the iterate. Its Newton correction is homogeneous.
template<int B>
__global__ void constrain_values(int pairs, const std::array<PetscInt, 2>* index,
                                 const PetscInt* global, const double* fixed,
                                 PetscInt begin, PetscInt end, double* values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs * B * B) return;
    const auto rc = index[i / (B * B)];
    const int r = B * rc[0] + i / B % B, c = B * rc[1] + i % B;
    if (fixed[r] || fixed[c]) {
        const PetscInt row = B * global[rc[0]] + i / B % B;
        values[i] = (r == c && row >= begin && row < end) ? 1. : 0.;
    }
}

template<int B>
struct DeviceAssembly {
    using System = CooSystem<B>;
    System& system;
    NodalRead<B>& masters;
    DeviceStorage<PetscInt> slots, global;
    DeviceStorage<int> offsets, incidence;
    DeviceStorage<std::array<PetscInt, 2>> pairs;
    DeviceStorage<ElementSlots> maps;
    DeviceStorage<double> values, fixed;
    DeviceStorage<typename ElementSystem<B>::Vector> loads;
    DeviceStorage<typename ElementSystem<B>::Matrix> matrix;
    int nodes, blocks_count;
    PetscInt begin, end;
    MPI_Comm comm;

    DeviceAssembly(MPI_Comm c, System& s, NodalRead<B>& reader, cudaStream_t stream)
        : system(s), masters(reader), comm(c) {
        const auto& corners = reader.corner_map();
        const auto& g = s.device_graph();
        nodes = static_cast<int>(g.nodes.size());
        blocks_count = static_cast<int>(g.pairs.size());
        copy_vector(global, c, g.nodes, stream);
        copy_vector(pairs, c, g.pairs, stream);
        copy_vector(slots, c, s.slots(), stream);
        copy_vector(maps, c, s.cell_slots(), stream);
        fixed.allocate(c, size_t(nodes) * B);
        values.allocate(c, size_t(blocks_count) * B * B);
        std::vector<int> starts(nodes + 1);
        for (const auto& cell : corners) for (const auto& a : cell)
            for (int m = 0; m < a.count; ++m) ++starts[a.node[m] + 1];
        std::partial_sum(starts.begin(), starts.end(), starts.begin());
        auto next = starts;
        std::vector<int> entries(starts.back());
        for (size_t e = 0; e < corners.size(); ++e) for (int a = 0; a < 8; ++a)
            for (int m = 0; m < corners[e][a].count; ++m) entries[next[corners[e][a].node[m]]++] = 8 * e + a;
        copy_vector(offsets, c, starts, stream);
        copy_vector(incidence, c, entries, stream);
        cuda_check(cudaStreamSynchronize(stream), c);
        loads.allocate(c, corners.size());
        matrix.allocate(c, std::min<size_t>(kBatchSize, corners.size()));
        PetscCallAbort(c, VecGetOwnershipRange(s.rhs(), &begin, &end));
    }

    void set_mask(Vec mask, cudaStream_t stream) {
        const double* m;
        PetscCallAbort(comm, VecCUDAGetArrayRead(mask, &m));
        if (nodes) cuda_check(cudaMemcpyAsync(fixed.data(), m, size_t(nodes) * B * sizeof(double), cudaMemcpyDeviceToDevice, stream), comm);
        PetscCallAbort(comm, VecCUDARestoreArrayRead(mask, &m));
    }

    void clear(bool tangent, cudaStream_t stream) {
        if (tangent) values.zero(size_t(blocks_count) * B * B, stream);
    }

    void reduce(int first, int count, bool tangent, const CornerMap* corners, cudaStream_t stream) {
        if (tangent) reduce_elements<B><<<cuda_blocks(count * 8 * B), kThreads, 0, stream>>>(
            first, count, corners, maps.data(), slots.data(), matrix.data(), values.data());
    }

    void submit(bool tangent, cudaStream_t stream) {
        {
            NvtxRange range("R19/RHS_to_owners");
            Vec local = masters.master_buffer();
            double* destination;
            PetscCallAbort(comm, VecCUDAGetArrayWrite(local, &destination));
            if (nodes) sum_rhs<B><<<cuda_blocks(B * nodes), kThreads, 0, stream>>>(
                nodes, offsets.data(), incidence.data(), maps.data(), loads.data(), destination);
            PetscCallAbort(comm, VecCUDARestoreArrayWrite(local, &destination));
            masters.sum_to_owners(system.rhs());
        }
        if (tangent) {
            NvtxRange range("R19/matrix_COO");
            const int n = blocks_count * B * B;
            if (n) constrain_values<B><<<cuda_blocks(n), kThreads, 0, stream>>>(
                blocks_count, pairs.data(), global.data(), fixed.data(), begin, end, values.data());
            PetscCallAbort(comm, MatSetValuesCOO(system.matrix(), values.data(), INSERT_VALUES));
        }
        cuda_check(cudaGetLastError(), comm);
    }
};

}
}
