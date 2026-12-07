#pragma once
#include "app/analytic_surface.hpp"
#include "driver/fixed_step.hpp"

/**
 * @file cutting_loads.hpp
 * @brief 将解析型表面载荷（力、热流、对流）绑定到 StepLoads 回调。
 */
namespace softwall {

/**
 * @brief 为时间步 [begin, end] 绑定解析型表面载荷（表面牵引力、牵引切线、移动热流及表面对流）。
 */
inline void configure_analytic_loads(StepLoads& loads, double begin, double end) {
    loads.surface_interval = std::array<double, 2>{begin, end};
    const AnalyticSurfaceLoad surface{begin, end, loads.analytic};
    loads.force_load = [surface](const Cell& cell, const Corners& x) {
        if (cell.x[7][2] != 0) return Corners{};
        return integrate_traction(x, 5, [surface](const Point& p) { return surface.traction(p); });
    };
    loads.traction_tangent = [surface](const Cell& cell, const Corners& x, StiffnessMatrix& K) {
        if (cell.x[7][2] == 0) surface.traction_tangent(x, K);
    };
    loads.heat_load = [surface](const Cell& cell, const Corners& x) {
        return cell.x[7][2] == 0 ? surface.heat(x) : Temperature{};
    };
    loads.nodal_film_coefficient = [film = loads.film](const Cell& cell, const Corners& x) {
        Temperature h{};
        if (cell.x[7][2] == 0) for (int a = 4; a < 8; ++a) h[a] = film * nodal_area(x, a);
        return h;
    };
    loads.film_load = [film = loads.film, ambient = loads.ambient](const Cell& cell, const Corners& x,
                                                                   const Temperature& temp) {
        Temperature load{};
        if (cell.x[7][2] == 0) for (int a = 4; a < 8; ++a) load[a] = film * nodal_area(x, a) * (ambient - temp[a]);
        return load;
    };
}

}
