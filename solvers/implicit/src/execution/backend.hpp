#pragma once

/**
 * @file backend.hpp
 * @brief 全局执行后端开关：在进程启动时选择 CPU 或 CUDA 路径（运行期间不可变）。
 */
namespace softwall {
// 仅在进程启动时、创建矩阵和工作向量之前设置一次。
inline bool cuda_backend = false;
}