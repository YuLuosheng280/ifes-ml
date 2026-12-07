#pragma once
#include <petscksp.h>
#include <memory>

/**
 * @file cuda_mixed_gamg.hpp
 * @brief 单卡与多卡 CUDA 混合精度 GAMG 预条件器：外层 FGMRES/原矩阵/最粗层 LU 保持 FP64，V-cycle 平滑与层间运算使用 FP32。
 */
namespace r19 {

class MixedGamg {
public:
    MixedGamg();
    ~MixedGamg();
    MixedGamg(const MixedGamg&) = delete;
    MixedGamg& operator=(const MixedGamg&) = delete;

    /// 在 KSPSetUp 之后、KSPSolve 之前调用：refresh=true 时重建 FP32 层级，否则仅更新最细层 FP32 系数并借用 CSR 索引。
    PetscErrorCode begin_solve(KSP ksp, bool refresh);
    /// 在 KSPSolve 之后调用：归还最细层 CSR 设备指针并恢复原生 FP64 GAMG PC。
    PetscErrorCode end_solve(KSP ksp);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
