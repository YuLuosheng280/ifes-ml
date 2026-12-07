#pragma once
#include "fem/hex8.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <vector>

/**
 * @file moving_temperature.hpp
 * @brief 移动指定温度边界（一类温度输入）的二维插值表与多道次时间表（CPU/CUDA 共用）。
 */
namespace softwall {
// 坐标为当前物理构形下各有效表面独立节点的位置。
struct ThermalFrame {
    int nx,ny;
    double x0,y0,dx,dy,cosine,sine,source_x,origin_x,origin_y;
    bool active;
    EIGEN_DEVICE_FUNC bool sample(const Point& position,const double* table,double& value) const {
        if(!active) return false;
        const double rx=position[0]-origin_x,ry=position[1]-origin_y;
        const double x=cosine*rx+sine*ry+source_x,y=-sine*rx+cosine*ry;
        const double max_x=x0+(nx-1)*dx,max_y=y0+(ny-1)*dy;
        if(!(x>=x0-1e-9 && x<=max_x+1e-9 && y>=y0-1e-9 && y<=max_y+1e-9)) return false;
        const double u=std::clamp((x-x0)/dx,0.,double(nx-1));
        const double v=std::clamp((y-y0)/dy,0.,double(ny-1));
        const int i=std::min(int(u),nx-2),j=std::min(int(v),ny-2);
        const double a=u-i,b=v-j;
        value=(1-a)*(1-b)*table[j*nx+i]+a*(1-b)*table[j*nx+i+1]
             +(1-a)*b*table[(j+1)*nx+i]+a*b*table[(j+1)*nx+i+1];
        return true;
    }
};
struct TemperaturePass { double start,cut_end,release,end,origin_x; };
class MovingTemperature {
public:
    explicit MovingTemperature(const std::filesystem::path& inputs);
    MovingTemperature(const std::filesystem::path& inputs,const class CaseParameters& settings);
    ThermalFrame frame(double begin,double end) const;
    const std::vector<double>& data() const { return values; }
    const std::vector<TemperaturePass>& schedule() const { return passes; }
    double speed() const {return travel_speed;}
    double reference() const {return initial;}
    const Point& cell_size() const {return spacing;}
    double convection() const {return film;}
private:
    ThermalFrame grid{};
    std::vector<double> values;
    std::vector<TemperaturePass> passes;
    double travel_speed,initial,y_start,film;
    Point spacing;
};
}
