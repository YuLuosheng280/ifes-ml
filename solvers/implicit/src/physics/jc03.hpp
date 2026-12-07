#pragma once
#include <Eigen/Core>

/**
 * @file jc03.hpp
 * @brief JC03（Johnson-Cook 有限变形弹塑性）本构模型的公共数据结构与 CPU 包装类。
 *
 * JC03 模块拆分为 4 个文件以兼顾 CPU 与 CUDA 编译约束：
 * - jc03.hpp         : 数据结构（History/Input/Response/Tangent）与 CPU 异常包装类 Material
 * - jc03.cpp         : Material 类的 CPU 端实现（将状态码转换为 C++ 异常）
 * - jc03_point.hpp   : CPU/CUDA 共用的单积分点核心积分算法（纯 EIGEN_DEVICE_FUNC 内联，无异常）
 * - jc03_thermal.hpp : JC03 配套的随温度变化热物性（比热容与热导率，CPU/CUDA 共用）
 */
namespace softwall::jc03 {
using Matrix = Eigen::Matrix3d;
// dP/dF 切线矩阵的行列索引映射规则：(i, J) -> 3*i + J。
using Tangent = Eigen::Matrix<double,9,9,Eigen::RowMajor>;

/// 单个积分点在步初或试算末的状态历史。
struct History {
    Matrix F=Matrix::Identity();               ///< 变形梯度张量 F
    Matrix elastic_dev=Matrix::Zero();         ///< 对数弹性偏应变（或 AF 模型下的弹性偏量）
    Matrix plastic_strain=Matrix::Zero();      ///< 累计塑性应变张量
    Matrix normalized_backstress=Matrix::Zero(); ///< 归一化背应力（AF 随动硬化模型使用）
    double normalized_backstress_mean=0;       ///< 归一化背应力均值
    double peeq=0;                             ///< 等效塑性应变 (PEEQ)
    double temperature=25;                     ///< 积分点当前温度 (°C)
    double expansion_temperature=25;           ///< 用于热膨胀计算的参考/采样温度 (°C)
};
/// 单个积分点在本时间步的输入载荷。
struct Input {
    Matrix F;                      ///< 本步试算变形梯度 F
    double temperature;            ///< 本步积分点温度 (°C)
    double expansion_temperature;  ///< 本步热膨胀采样温度 (°C)
    double dt;                     ///< 时间步长 (s)
};
/// 单个积分点本构积分输出。
struct Response {
    Matrix cauchy, piola;          ///< Cauchy 应力与第一 Piola-Kirchhoff 应力 P
    double delta_peeq, heat;       ///< 本步等效塑性应变增量与塑性生热量
};
/// CPU 端 JC03 本构模型封装（底层调用 jc03_point.hpp，出错时抛出标准异常）。
class Material {
public:
    explicit Material(double reference_temperature=25) : reference(reference_temperature) {}
    History initial() const;
    Matrix cauchy(const History& h) const;
    Response evaluate(const History& start,const Input& input,History& trial,Tangent* tangent=nullptr) const;
private:
    double reference;
};
}
