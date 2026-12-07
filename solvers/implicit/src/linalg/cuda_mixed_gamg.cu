#include "linalg/cuda_mixed_gamg.hpp"
#include <petscdevice.h>
#include <petscsf.h>
#include <petsc/private/kspimpl.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

/**
 * @file cuda_mixed_gamg.cu
 * @brief 单卡与多卡 CUDA 混合精度 GAMG 实现：按本地列与远端列分块，最细层两块均借用 PETSc 显存 CSR 索引，
 *        以 FP32 执行 Chebyshev 平滑、层间运算及 PetscSF UCX 显存直传，最粗层调用原生 FP64 GPU LU。
 */
namespace {

static_assert(std::is_same_v<PetscScalar, double> && sizeof(PetscInt) == 4);

// 与 PETSc 3.26.x src/ksp/ksp/impls/cheby/chebyshevimpl.h 一致的内部结构，用于读取谱上下界与切比雪夫类型。
struct R19_KSP_Chebyshev {
    PetscReal emin, emax;
    PetscReal emin_computed, emax_computed;
    PetscReal emin_provided, emax_provided;
    PetscReal* betas;
    PetscInt num_betas_alloc;
    KSP kspest;
    PetscReal tform[4];
    PetscInt eststeps;
    PetscBool usenoisy;
    KSPChebyshevKind chebykind;
    MatState amatstate, pmatstate;
};

void ck(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

void ck(cusparseStatus_t code) {
    if (code != CUSPARSE_STATUS_SUCCESS) throw std::runtime_error(cusparseGetErrorString(code));
}

template<class T>
constexpr cudaDataType data_type = std::is_same<T, float>::value ? CUDA_R_32F : CUDA_R_64F;

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) {
        if (n) ck(cudaMalloc(&data, sizeof(T) * n));
    }
    ~DeviceBuffer() {
        if (data) cudaFree(data);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void upload(const T* source, size_t n) {
        if (n) ck(cudaMemcpy(data, source, n * sizeof(T), cudaMemcpyHostToDevice));
    }
};

template<class T>
struct DenseVec {
    int n;
    DeviceBuffer<T> values;
    cusparseDnVecDescr_t desc = nullptr;
    explicit DenseVec(int count) : n(count), values(n) {
        if (n) ck(cusparseCreateDnVec(&desc, n, values.data, data_type<T>));
    }
    ~DenseVec() {
        if (desc) cusparseDestroyDnVec(desc);
    }
};

template<class T, class U>
__global__ void convert(int n, const U* in, T* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = static_cast<T>(in[i]);
}

template<class T>
__global__ void cheby_initial(int n, const T* previous, const T* r, const T* inverse, T* x, T scale, bool zero) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const T z = scale * (inverse[i] * r[i]);
        x[i] = zero ? z : previous[i] + z;
    }
}

template<class T>
__global__ void cheby_iterate(int n, const T* old, const T* x, const T* ax, const T* rhs,
                              const T* inverse, T* next, T a, T b, T c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) next[i] = a * old[i] + b * x[i] + c * (inverse[i] * (rhs[i] - ax[i]));
}

template<class T>
struct SparseMat {
    struct BorrowedIndices { const int* row; const int* column; };
    int nonzeros;
    DeviceBuffer<int> row, index;
    DeviceBuffer<T> value;
    BorrowedIndices borrowed{};
    cusparseSpMatDescr_t desc = nullptr;
    void* workspace = nullptr;
    bool initialized = false;

    SparseMat(int m, int n, int nz, const int* rp, const int* ci, const T* v)
        : nonzeros(nz), row(m + 1), index(nz), value(nz) {
        row.upload(rp, m + 1);
        index.upload(ci, nz);
        value.upload(v, nz);
        ck(cusparseCreateCsr(&desc, m, n, nz, row.data, index.data, value.data,
                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, data_type<T>));
    }

    SparseMat(int m, int n, int nz, BorrowedIndices indices, const T* host_values)
        : nonzeros(nz), value(nz), borrowed(indices) {
        value.upload(host_values, nz);
        ck(cusparseCreateCsr(&desc, m, n, nz, const_cast<int*>(indices.row), const_cast<int*>(indices.column),
                             value.data, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                             data_type<T>));
    }

    void rebind(BorrowedIndices indices) {
        if (indices.row == borrowed.row && indices.column == borrowed.column) return;
        ck(cusparseCsrSetPointers(desc, const_cast<int*>(indices.row), const_cast<int*>(indices.column), value.data));
        borrowed = indices;
    }

    ~SparseMat() {
        if (workspace) cudaFree(workspace);
        if (desc) cusparseDestroySpMat(desc);
    }

    void apply(cusparseHandle_t h, const DenseVec<T>& x, DenseVec<T>& y, T alpha = 1, T beta = 0) {
        constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
        constexpr auto algorithm = CUSPARSE_SPMV_CSR_ALG1;
        if (!initialized) {
            size_t bytes = 0;
            ck(cusparseSpMV_bufferSize(h, op, &alpha, desc, x.desc, &beta, y.desc, data_type<T>, algorithm, &bytes));
            if (bytes) ck(cudaMalloc(&workspace, bytes));
            initialized = true;
        }
        ck(cusparseSpMV(h, op, &alpha, desc, x.desc, &beta, y.desc, data_type<T>, algorithm, workspace));
    }
};

template<class T>
PetscErrorCode load_host_csr(Mat part, std::unique_ptr<SparseMat<T>>& result) {
    PetscFunctionBeginUser;
    PetscInt m, n, rows;
    const PetscInt* rp;
    const PetscInt* ci;
    const PetscScalar* v;
    PetscBool done;
    PetscCall(MatGetSize(part, &m, &n));
    PetscCall(MatGetRowIJ(part, 0, PETSC_FALSE, PETSC_FALSE, &rows, &rp, &ci, &done));
    PetscCheck(done && rows == m, PETSC_COMM_SELF, PETSC_ERR_SUP, "Missing sequential CSR layout");
    PetscCall(MatSeqAIJGetArrayRead(part, &v));
    std::vector<T> x(v, v + rp[m]);
    result = std::make_unique<SparseMat<T>>(m, n, rp[m], rp, ci, x.data());
    PetscCall(MatSeqAIJRestoreArrayRead(part, &v));
    PetscCall(MatRestoreRowIJ(part, 0, PETSC_FALSE, PETSC_FALSE, &rows, &rp, &ci, &done));
    PetscFunctionReturn(PETSC_SUCCESS);
}

// 统一封装单卡顺序矩阵与多卡 MPIAIJ（本地列 + 远端列）的 FP32 算子及显存 CSR 索引借用。
template<class T>
struct OperatorMat {
    std::unique_ptr<SparseMat<T>> owned, remote;
    std::unique_ptr<DenseVec<T>> ghosts;
    PetscSF sf = nullptr;
    Mat local_part = nullptr, remote_part = nullptr;
    const PetscInt* row[2]{};
    const PetscInt* column[2]{};
    PetscInt rows = 0, cols = 0, ghost_count = 0;

    PetscErrorCode load(Mat mat, bool share) {
        PetscFunctionBeginUser;
        PetscCall(MatGetLocalSize(mat, &rows, &cols));
        PetscBool mpi = PETSC_FALSE;
        PetscCall(PetscObjectBaseTypeCompare((PetscObject)mat, MATMPIAIJ, &mpi));
        if (mpi) {
            const PetscInt* global_columns = nullptr;
            PetscCall(MatMPIAIJGetSeqAIJ(mat, &local_part, &remote_part, &global_columns));
            PetscCall(MatGetSize(remote_part, nullptr, &ghost_count));
            PetscCall(MatGetMultPetscSF(mat, &sf));
            PetscInt roots = 0, leaves = 0;
            const PetscInt* leaf_indices = nullptr;
            PetscCall(PetscSFGetGraph(sf, &roots, &leaves, &leaf_indices, nullptr));
            PetscCheck(roots == cols && leaves == ghost_count, PetscObjectComm((PetscObject)mat), PETSC_ERR_PLIB,
                       "MPIAIJ column SF and off-diagonal CSR layout differ");
            for (PetscInt i = 0; leaf_indices && i < leaves; ++i)
                PetscCheck(leaf_indices[i] == i, PETSC_COMM_SELF, PETSC_ERR_PLIB,
                           "Unexpected noncontiguous MPIAIJ column SF");
            ghosts = std::make_unique<DenseVec<T>>(ghost_count);
        } else {
            local_part = mat;
        }
        PetscCall(load_block(local_part, 0, share, owned));
        if (remote_part) PetscCall(load_block(remote_part, 1, share, remote));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode load_block(Mat block, int id, bool share, std::unique_ptr<SparseMat<T>>& dest) {
        PetscFunctionBeginUser;
        MatInfo info;
        PetscCall(MatGetInfo(block, MAT_LOCAL, &info));
        if (info.nz_used == 0) PetscFunctionReturn(PETSC_SUCCESS);
        if (!share) PetscFunctionReturn(load_host_csr(block, dest));
        PetscInt m, n;
        PetscCall(MatGetSize(block, &m, &n));
        const auto count = static_cast<PetscInt>(info.nz_used);
        PetscCall(MatSeqAIJCUSPARSEGetIJ(block, PETSC_FALSE, &row[id], &column[id]));
        const PetscScalar* values;
        PetscCall(MatSeqAIJGetArrayRead(block, &values));
        std::vector<T> converted(values, values + count);
        typename SparseMat<T>::BorrowedIndices indices{row[id], column[id]};
        dest = std::make_unique<SparseMat<T>>(m, n, count, indices, converted.data());
        PetscCall(MatSeqAIJRestoreArrayRead(block, &values));
        PetscCall(MatSeqAIJCUSPARSERestoreIJ(block, PETSC_FALSE, &row[id], &column[id]));
        row[id] = column[id] = nullptr;
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode acquire() {
        PetscFunctionBeginUser;
        const Mat blocks[] = {local_part, remote_part};
        SparseMat<T>* copies[] = {owned.get(), remote.get()};
        for (int i = 0; i < 2; ++i) {
            if (!copies[i]) continue;
            PetscCall(MatSeqAIJCUSPARSEGetIJ(blocks[i], PETSC_FALSE, &row[i], &column[i]));
            copies[i]->rebind({row[i], column[i]});
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode release() {
        PetscFunctionBeginUser;
        const Mat blocks[] = {local_part, remote_part};
        for (int i = 0; i < 2; ++i) {
            if (!row[i]) continue;
            PetscCall(MatSeqAIJCUSPARSERestoreIJ(blocks[i], PETSC_FALSE, &row[i], &column[i]));
            row[i] = column[i] = nullptr;
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode update(cudaStream_t stream) {
        PetscFunctionBeginUser;
        const Mat blocks[] = {local_part, remote_part};
        SparseMat<T>* copies[] = {owned.get(), remote.get()};
        for (int i = 0; i < 2; ++i) {
            if (!copies[i]) continue;
            const double* values;
            PetscCall(MatSeqAIJCUSPARSEGetArrayRead(blocks[i], &values));
            const int n = copies[i]->nonzeros;
            if (n) convert<<<(n + 255) / 256, 256, 0, stream>>>(n, values, copies[i]->value.data);
            ck(cudaPeekAtLastError());
            PetscCall(MatSeqAIJCUSPARSERestoreArrayRead(blocks[i], &values));
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode apply(cusparseHandle_t h, cudaStream_t stream, const DenseVec<T>& x, DenseVec<T>& y,
                         T alpha = 1, T beta = 0) {
        PetscFunctionBeginUser;
        if (sf) {
            constexpr auto device = PETSC_MEMTYPE_CUDA;
            MPI_Datatype type = std::is_same_v<T, float> ? MPI_FLOAT : MPI_DOUBLE;
            PetscCall(PetscSFBcastWithMemTypeBegin(sf, type, device, x.values.data, device, ghosts->values.data, MPI_REPLACE));
            if (owned) owned->apply(h, x, y, alpha, beta);
            else if (rows && beta == 0) ck(cudaMemsetAsync(y.values.data, 0, rows * sizeof(T), stream));
            PetscCall(PetscSFBcastEnd(sf, type, x.values.data, ghosts->values.data, MPI_REPLACE));
            if (remote) remote->apply(h, *ghosts, y, alpha, 1);
        } else {
            if (owned) owned->apply(h, x, y, alpha, beta);
            else if (rows && beta == 0) ck(cudaMemsetAsync(y.values.data, 0, rows * sizeof(T), stream));
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }
};

template<class T>
struct Level {
    int n, iterations = 0;
    double scale = 0, mu = 0;
    DenseVec<T> rhs, x, ax, p, q;
    DeviceBuffer<T> inverse;
    std::unique_ptr<OperatorMat<T>> a, pmap, rmap;
    Mat restriction = nullptr;

    explicit Level(int n_) : n(n_), rhs(n), x(n), ax(n), p(n), q(n), inverse(n) {}
    ~Level() {
        rmap.reset();
        if (restriction) MatDestroy(&restriction);
    }
};

template<class T>
struct Cycle {
    std::vector<std::unique_ptr<Level<T>>> levels;
    KSP coarse = nullptr;
    KSP fine_smoother = nullptr;
    Vec coarse_rhs = nullptr, coarse_x = nullptr;
    cusparseHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;

    Cycle() { ck(cusparseCreate(&handle)); }
    ~Cycle() {
        if (coarse_rhs) VecDestroy(&coarse_rhs);
        if (coarse_x) VecDestroy(&coarse_x);
        if (handle) cusparseDestroy(handle);
    }

    PetscErrorCode borrow_finest() { return levels.back()->a->acquire(); }
    PetscErrorCode restore_finest() { return levels.back()->a->release(); }

    PetscErrorCode coefficients(Level<T>& l, KSP down) {
        PetscFunctionBeginUser;
        PetscBool same;
        PetscCall(PetscObjectTypeCompare((PetscObject)down, KSPCHEBYSHEV, &same));
        PetscCheck(same, PETSC_COMM_SELF, PETSC_ERR_SUP, "Expected Chebyshev smoother");
        const auto* d = static_cast<const R19_KSP_Chebyshev*>(down->data);
        KSPNormType norm;
        PetscCall(KSPGetNormType(down, &norm));
        PetscCheck(d->chebykind == KSP_CHEBYSHEV_FIRST && norm == KSP_NORM_NONE,
                   PETSC_COMM_SELF, PETSC_ERR_SUP, "Unexpected Chebyshev kind or norm");
        auto eig = [&](double fixed, double computed, int k) {
            if (fixed != 0.) return fixed;
            const bool use_computed = computed != 0.;
            return d->tform[k] * (use_computed ? d->emin_computed : d->emin_provided) +
                   d->tform[k + 1] * (use_computed ? d->emax_computed : d->emax_provided);
        };
        const double lo = eig(d->emin, d->emin_computed, 0), hi = eig(d->emax, d->emax_computed, 2);
        PetscCheck(std::isfinite(lo) && std::isfinite(hi) && hi > lo && lo > 0.,
                   PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Invalid Chebyshev bounds");
        l.scale = 2. / (hi + lo);
        l.mu = 1. / (1. - l.scale * lo);
        PetscCall(KSPGetTolerances(down, nullptr, nullptr, nullptr, &l.iterations));
        PetscCheck(l.iterations > 0, PETSC_COMM_SELF, PETSC_ERR_SUP, "Expected active smoother");
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode initialize(PC native) {
        PetscFunctionBeginUser;
        PetscDeviceContext context;
        void* stream_handle = nullptr;
        PetscCall(PetscDeviceContextGetCurrentContext(&context));
        PetscCall(PetscDeviceContextGetStreamHandle(context, &stream_handle));
        stream = *static_cast<const cudaStream_t*>(stream_handle);
        ck(cusparseSetStream(handle, stream));
        PetscInt count;
        PetscCall(PCMGGetLevels(native, &count));
        PetscCheck(count > 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "Missing GAMG hierarchy");
        PetscCall(PCMGGetCoarseSolve(native, &coarse));
        Mat a, p, r, coarse_mat;
        PetscCall(KSPGetOperators(coarse, &coarse_mat, nullptr));
        PetscCall(MatCreateVecs(coarse_mat, &coarse_x, &coarse_rhs));
        for (int i = 0; i < count; ++i) {
            KSP down = nullptr;
            PetscInt m;
            if (i == 0) a = coarse_mat;
            else {
                PetscCall(PCMGGetSmoother(native, i, &down));
                PetscCall(KSPGetOperators(down, &a, nullptr));
            }
            PetscCall(MatGetLocalSize(a, &m, nullptr));
            levels.push_back(std::make_unique<Level<T>>(m));
            if (i == 0) continue;
            auto& l = *levels.back();
            PetscCall(KSPSetUp(down));
            PetscCall(coefficients(l, down));
            const bool finest = i == count - 1;
            if (finest) fine_smoother = down;
            l.a = std::make_unique<OperatorMat<T>>();
            PetscCall(l.a->load(a, finest));
            PetscCall(PCMGGetInterpolation(native, i, &p));
            PetscCall(PCMGGetRestriction(native, i, &r));
            PetscCheck(p == r, PETSC_COMM_SELF, PETSC_ERR_SUP, "Expected transpose restriction");
            l.pmap = std::make_unique<OperatorMat<T>>();
            l.rmap = std::make_unique<OperatorMat<T>>();
            PetscCall(l.pmap->load(p, false));
            PetscCall(MatTranspose(r, MAT_INITIAL_MATRIX, &l.restriction));
            PetscCall(l.rmap->load(l.restriction, false));
            PC smooth_pc;
            Vec ones, inverse;
            PetscCall(KSPGetPC(down, &smooth_pc));
            PetscCall(MatCreateVecs(a, &ones, &inverse));
            PetscCall(VecSet(ones, 1));
            PetscCall(PCApply(smooth_pc, ones, inverse));
            if (m) {
                const double* v;
                PetscCall(VecCUDAGetArrayRead(inverse, &v));
                cast(m, v, l.inverse.data);
                PetscCall(VecCUDARestoreArrayRead(inverse, &v));
            }
            PetscCall(VecDestroy(&ones));
            PetscCall(VecDestroy(&inverse));
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    void copy(int n, const T* from, T* to) {
        if (n) ck(cudaMemcpyAsync(to, from, n * sizeof(T), cudaMemcpyDeviceToDevice, stream));
    }

    template<class U, class V>
    void cast(int n, const U* in, V* out) {
        if (n) convert<<<(n + 255) / 256, 256, 0, stream>>>(n, in, out);
    }

    PetscErrorCode smooth(Level<T>& l, bool zero) {
        PetscFunctionBeginUser;
        DenseVec<T>* old = &l.x, * current = &l.p, * next = &l.q;
        if (!zero) {
            copy(l.n, l.rhs.values.data, l.ax.values.data);
            PetscCall(l.a->apply(handle, stream, *old, l.ax, -1, 1));
        }
        if (l.n) {
            cheby_initial<<<(l.n + 255) / 256, 256, 0, stream>>>(
                l.n, old->values.data, zero ? l.rhs.values.data : l.ax.values.data,
                l.inverse.data, current->values.data, T(l.scale), zero);
        }
        if (zero && l.n) ck(cudaMemsetAsync(old->values.data, 0, l.n * sizeof(T), stream));
        double cm = 1, c = l.mu;
        for (int i = 1; i < l.iterations; ++i) {
            PetscCall(l.a->apply(handle, stream, *current, l.ax));
            const double cn = 2 * l.mu * c - cm, w = 2 * l.mu * c / cn;
            if (l.n) {
                cheby_iterate<<<(l.n + 255) / 256, 256, 0, stream>>>(
                    l.n, old->values.data, current->values.data, l.ax.values.data,
                    l.rhs.values.data, l.inverse.data, next->values.data,
                    T(1 - w), T(w), T(w * l.scale));
            }
            auto* temp = old;
            old = current;
            current = next;
            next = temp;
            cm = c;
            c = cn;
        }
        if (current != &l.x) copy(l.n, current->values.data, l.x.values.data);
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode vcycle(int i) {
        PetscFunctionBeginUser;
        auto& l = *levels[i];
        if (i == 0) {
            if (l.n) {
                double* in;
                PetscCall(VecCUDAGetArrayWrite(coarse_rhs, &in));
                cast(l.n, l.rhs.values.data, in);
                PetscCall(VecCUDARestoreArrayWrite(coarse_rhs, &in));
            }
            PetscCall(KSPSolve(coarse, coarse_rhs, coarse_x));
            if (l.n) {
                const double* out;
                PetscCall(VecCUDAGetArrayRead(coarse_x, &out));
                cast(l.n, out, l.x.values.data);
                PetscCall(VecCUDARestoreArrayRead(coarse_x, &out));
            }
        } else {
            PetscCall(smooth(l, true));
            copy(l.n, l.rhs.values.data, l.ax.values.data);
            PetscCall(l.a->apply(handle, stream, l.x, l.ax, -1, 1));
            auto& c = *levels[i - 1];
            PetscCall(l.rmap->apply(handle, stream, l.ax, c.rhs));
            PetscCall(vcycle(i - 1));
            PetscCall(l.pmap->apply(handle, stream, c.x, l.x, 1, 1));
            PetscCall(smooth(l, false));
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode sync_finest() {
        PetscFunctionBeginUser;
        PetscCall(KSPSetUp(fine_smoother));
        PetscCall(coefficients(*levels.back(), fine_smoother));
        PetscCall(levels.back()->a->update(stream));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode apply(Vec in, Vec out) {
        PetscFunctionBeginUser;
        auto& f = *levels.back();
        if (f.n) {
            const double* x;
            PetscCall(VecCUDAGetArrayRead(in, &x));
            cast(f.n, x, f.rhs.values.data);
            PetscCall(VecCUDARestoreArrayRead(in, &x));
        }
        PetscCall(vcycle(int(levels.size()) - 1));
        if (f.n) {
            double* y;
            PetscCall(VecCUDAGetArrayWrite(out, &y));
            cast(f.n, f.x.values.data, y);
            PetscCall(VecCUDARestoreArrayWrite(out, &y));
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }
};

template<class T>
PetscErrorCode shell_apply(PC pc, Vec in, Vec out) {
    void* ctx = nullptr;
    PetscCall(PCShellGetContext(pc, &ctx));
    try {
        return static_cast<Cycle<T>*>(ctx)->apply(in, out);
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
}

template<class T>
PetscErrorCode make_shell_pc(Mat a, Cycle<T>& cycle, PC& pc) {
    PetscFunctionBeginUser;
    PetscCall(PCCreate(PetscObjectComm((PetscObject)a), &pc));
    PetscCall(PCSetType(pc, PCSHELL));
    PetscCall(PCSetOperators(pc, a, a));
    PetscCall(PCShellSetContext(pc, &cycle));
    PetscCall(PCShellSetApply(pc, shell_apply<T>));
    PetscCall(PCSetUp(pc));
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

namespace r19 {

struct MixedGamg::Impl {
    std::unique_ptr<Cycle<float>> cycle;
    PC shell = nullptr;
    PC native = nullptr;

    PetscErrorCode reset() {
        PetscFunctionBeginUser;
        PetscCall(PCDestroy(&shell));
        cycle.reset();
        PetscFunctionReturn(PETSC_SUCCESS);
    }
};

MixedGamg::MixedGamg() : impl(std::make_unique<Impl>()) {}

MixedGamg::~MixedGamg() {
    if (impl) {
        if (impl->native) PCDestroy(&impl->native);
        if (impl->shell) PCDestroy(&impl->shell);
    }
}

PetscErrorCode MixedGamg::begin_solve(KSP ksp, bool refresh) {
    PetscFunctionBeginUser;
    try {
        PC pc;
        Mat a;
        PetscCall(KSPGetPC(ksp, &pc));
        PetscCall(KSPGetOperators(ksp, &a, nullptr));
        if (refresh || !impl->cycle) {
            PetscCall(impl->reset());
            impl->cycle = std::make_unique<Cycle<float>>();
            PetscCall(impl->cycle->initialize(pc));
            PetscCall(make_shell_pc(a, *impl->cycle, impl->shell));
        } else {
            PetscCall(impl->cycle->sync_finest());
        }
        PetscCall(impl->cycle->borrow_finest());
        impl->native = pc;
        PetscCall(PetscObjectReference((PetscObject)impl->native));
        PetscCall(KSPSetPC(ksp, impl->shell));
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode MixedGamg::end_solve(KSP ksp) {
    PetscFunctionBeginUser;
    try {
        if (impl->cycle) PetscCall(impl->cycle->restore_finest());
        if (impl->native) {
            PetscCall(KSPSetPC(ksp, impl->native));
            PetscCall(PCDestroy(&impl->native));
            impl->native = nullptr;
        }
    } catch (const std::exception& e) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "%s", e.what());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

}
