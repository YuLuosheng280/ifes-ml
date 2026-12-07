#pragma once
#include "fem/hex8.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

/**
 * @file analytic_surface.hpp
 * @brief 解析型移动表面载荷（牵引力、切线及移动热流）求值与面片积分工具（CPU/CUDA 共用）。
 */
namespace softwall {

/**
 * @brief 解析型移动表面载荷（三类应力分量 + 移动热流）的几何与物理参数。
 *
 * 用于无外部离散网格载荷表时的解析切削热力边界条件（CPU/CUDA 共用）。
 */
struct AnalyticParameters {
    double speed = 2500, y0 = -.675, x0 = -1.11, width = 1.14, flat = .18, tail = .96;
    double shear_length = .075, primary_length = .060, tangential = 616, normal = 2771;
    double shear_flux = 1.001e6, primary_flux = 366000;
    std::array<double, 4> bounds{-1.15, 1.15, -.75, .75}; ///< 有效加载区域 [xmin, xmax, ymin, ymax]
};

/**
 * @brief 根据节点坐标计算解析载荷沿切削宽度方向的梯形分布权重。
 */
struct AnalyticFootprint {
    double shear_zone = 0, primary_zone = 0;
    EIGEN_DEVICE_FUNC AnalyticFootprint(const Point& x, const AnalyticParameters& p) {
        const double dx = x[0] - p.x0;
        if (x[0] < p.bounds[0] || x[0] > p.bounds[1] || x[1] < p.bounds[2] || x[1] > p.bounds[3] ||
            dx < 0 || dx > p.width)
            return;
        shear_zone = dx <= p.flat ? 1. : (p.width - dx) / p.tail;
        primary_zone = dx <= p.flat ? dx / p.flat : shear_zone;
    }
};

/// 计算两个一维时间区间 [a, b] 与 [begin, end] 的重叠长度。
EIGEN_DEVICE_FUNC inline double interval_overlap(double a, double b, double begin, double end) {
    return std::max(0., std::min(b, end) - std::max(a, begin));
}

/// 估算 Hex8 顶面角点 a (a in 4..7) 所分配的局部表面微元面积（叉积模的 1/4）。
EIGEN_DEVICE_FUNC inline double nodal_area(const Corners& x, int a) {
    Point s{}, t{};
    for (int j = 0; j < 3; ++j) {
        s[j] = x[a ^ 1][j] - x[a][j];
        t[j] = x[a ^ 2][j] - x[a][j];
    }
    const double a0 = s[1] * t[2] - s[2] * t[1], a1 = s[2] * t[0] - s[0] * t[2], a2 = s[0] * t[1] - s[1] * t[0];
    return .25 * std::hypot(std::hypot(a0, a1), a2);
}

/**
 * @brief 解析型移动表面载荷求值器：提供步末表面应力（牵引力）、几何/位置导数切线及时间平均热流。
 */
struct AnalyticSurfaceLoad {
    double begin = 0, end = 0;
    AnalyticParameters parameters{};

    /// 计算当前构形表面点 pos 处的三维牵引力向量 [0, t_y, -p_n]。
    EIGEN_DEVICE_FUNC Point traction(const Point& pos) const {
        const double v = (pos[1] - (parameters.y0 + parameters.speed * end - parameters.shear_length)) /
                         parameters.shear_length;
        const double shape = AnalyticFootprint(pos, parameters).shear_zone *
                             std::sqrt(std::max(0., 1 - (2 * v - 1) * (2 * v - 1)));
        return Point{0, parameters.tangential * shape, -parameters.normal * shape};
    }

    /// 组装顶面 4 个节点 (4..7) 移动牵引力对当前位移的载荷切线矩阵贡献。
    EIGEN_DEVICE_FUNC void traction_tangent(const Corners& x, StiffnessMatrix& K) const {
        using V = Eigen::Vector3d;
        const double h = 1e-7 * std::max(1., parameters.width);
        for (int q = 0; q < 4; ++q) {
            const double s = .5 + ((q & 1) ? 1 : -1) * .5 / std::sqrt(3.);
            const double t = .5 + ((q & 2) ? 1 : -1) * .5 / std::sqrt(3.);
            const double N[] = {(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t};
            const double Ns[] = {t - 1, 1 - t, -t, t}, Nt[] = {s - 1, -s, 1 - s, s};
            V gs = V::Zero(), gt = V::Zero();
            Point pos{};
            for (int a = 0; a < 4; ++a) {
                const Eigen::Map<const V> node(x[a + 4].data());
                gs += Ns[a] * node;
                gt += Nt[a] * node;
                for (int j = 0; j < 3; ++j) pos[j] += N[a] * node[j];
            }
            const V area = gs.cross(gt), normal = area.normalized();
            const auto tr = traction(pos);
            for (int k = 0; k < 3; ++k) {
                Point plus = pos, minus = pos;
                plus[k] += h;
                minus[k] -= h;
                const auto tp = traction(plus), tm = traction(minus);
                const V axis = V::Unit(k);
                for (int b = 0; b < 4; ++b) {
                    const double darea = normal.dot(Ns[b] * axis.cross(gt) + Nt[b] * gs.cross(axis));
                    for (int a = 0; a < 4; ++a) for (int i = 0; i < 3; ++i)
                        K[3 * (a + 4) + i][3 * (b + 4) + k] -=
                            .25 * N[a] * (tr[i] * darea + area.norm() * N[b] * (tp[i] - tm[i]) / (2 * h));
                }
            }
        }
    }

    /// 计算时间步 [begin, end] 内顶面节点 (4..7) 接收到的平均移动热流载荷。
    EIGEN_DEVICE_FUNC Temperature heat(const Corners& x) const {
        Temperature load{};
        for (int a = 4; a < 8; ++a) {
            const AnalyticFootprint shape(x[a], parameters);
            const double t = (x[a][1] - parameters.y0) / parameters.speed;
            const double flux =
                parameters.shear_flux * shape.shear_zone *
                    interval_overlap(t, t + parameters.shear_length / parameters.speed, begin, end) +
                parameters.primary_flux * shape.primary_zone *
                    interval_overlap(t - parameters.primary_length / parameters.speed, t, begin, end);
            load[a] = nodal_area(x, a) * flux / (end - begin);
        }
        return load;
    }
};

}
