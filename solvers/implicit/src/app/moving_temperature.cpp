#include "app/case_parameters.hpp"
#include "app/moving_temperature.hpp"
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

/**
 * @file moving_temperature.cpp
 * @brief 从 CSV 温度表与 parameters.prm 加载移动指定温度边界的网格数据、多道次日程及扫描参数。
 */

namespace softwall {
namespace {
std::ifstream read_file(const std::filesystem::path& path) {
    std::ifstream input(path);
    if(!input) throw std::runtime_error("Cannot open "+path.string());
    return input;
}
}
MovingTemperature::MovingTemperature(const std::filesystem::path& inputs)
    : MovingTemperature(inputs,CaseParameters(inputs/"parameters.prm")) {}
MovingTemperature::MovingTemperature(const std::filesystem::path& inputs,const CaseParameters& settings) {
    std::string line;
    if(settings.at("Thermal boundary")!="temperature" || settings.at("Temperature coordinates")!="current")
        throw std::runtime_error("Moving boundary requires a current-coordinate temperature table");
    travel_speed=std::stod(settings.at("Speed"));
    y_start=std::stod(settings.at("Origin y"));
    initial=std::stod(settings.at("Initial temperature"));
    film=std::stod(settings.at("Convection"));
    spacing={std::stod(settings.at("Finest cell x")),std::stod(settings.at("Finest cell y")),
             std::stod(settings.at("Finest cell z"))};
    const double theta=std::stod(settings.at("Footprint angle degrees"))*std::acos(-1.)/180.;
    grid.cosine=std::cos(theta);grid.sine=std::sin(theta);
    auto temperature=read_file(settings.input_file(inputs,"Temperature file"));
    double plane;
    if(!(temperature>>grid.nx>>grid.ny>>grid.x0>>grid.y0>>grid.dx>>grid.dy>>plane) ||
       grid.nx<2 || grid.ny<2 || !(grid.dx>0 && grid.dy>0))
        throw std::runtime_error("Invalid temperature grid header");
    values.resize(size_t(grid.nx)*grid.ny);
    for(auto& v:values) if(!(temperature>>v) || !std::isfinite(v)) throw std::runtime_error("Invalid temperature grid value");
    grid.source_x=grid.x0;
    if(settings.at("Profile")=="grid") {
        auto loads=read_file(settings.input_file(inputs,"Dataset file"));
        std::getline(loads,line);
        grid.source_x=std::numeric_limits<double>::infinity();
        while(std::getline(loads,line)) if(!line.empty()) grid.source_x=std::min(grid.source_x,std::stod(line));
    }
    const int count=std::stoi(settings.at("Number of passes"));
    const double cut=std::stod(settings.at("Cut time"));
    const double cooling=std::stod(settings.at("Interpass cooling time"));
    const double trailing=std::stod(settings.at("Temperature trailing time"));
    const double origin=std::stod(settings.at("Origin x"));
    const double feed=std::stod(settings.at("Pass feed"));
    for(int i=0;i<count;++i) {
        const double start=i*(cut+cooling);
        passes.push_back({start,start+cut,start+cut+trailing,(i+1)*(cut+cooling),origin+i*feed});
    }
    if(passes.empty() || !std::isfinite(grid.source_x)) throw std::runtime_error("No temperature pass or traction grid origin");
}
ThermalFrame MovingTemperature::frame(double begin,double end) const {
    const auto next=std::upper_bound(passes.begin(),passes.end(),begin,
                         [](double t,const TemperaturePass& pass){return t<pass.start;});
    if(next==passes.begin() || end<begin) throw std::domain_error("Invalid temperature increment");
    const auto& pass=*std::prev(next);
    auto f=grid;
    f.active=begin<pass.release;
    f.origin_x=pass.origin_x;
    f.origin_y=y_start+travel_speed*(end-pass.start);
    return f;
}
}
