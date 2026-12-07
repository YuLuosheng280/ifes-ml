#pragma once
#include "app/grid_traction.hpp"
#include "app/case_parameters.hpp"
#include <set>

/**
 * @file traction_table.hpp
 * @brief 从 CSV 数据表加载规则网格上的三类表面应力分量，校验均匀性与边界完整性。
 */
namespace softwall {
struct TractionTable {
    GridTraction frame;
    std::vector<Point> values;
    TractionTable(const std::filesystem::path& file,const CaseParameters& params) {
        std::ifstream in(file);
        auto fields=[](const std::string& line) {
            std::vector<std::string> v;
            std::istringstream row(line);
            std::string s;
            while(std::getline(row,s,',')) v.push_back(s);
            return v;
        };
        std::string line;
        std::getline(in,line);
        if(line.compare(0,3,"\xef\xbb\xbf")==0) line.erase(0,3);
        if(!line.empty() && line.back()=='\r') line.pop_back();
        auto header=fields(line);
        std::map<std::string,size_t> names;
        for(size_t i=0;i<header.size();++i) names[header[i]]=i;
        struct Row {double x,y; Point value; bool valid;};
        std::vector<Row> rows;
        std::set<double> xs,ys;
        while(std::getline(in,line)) {
            if(line.empty()) continue;
            auto v=fields(line);
            auto number=[&](const char* key){return std::stod(v.at(names.at(key)));};
            Row row{number("X_mm"),number("Y_mm"),{number("tx_MPa"),number("ty_MPa"),-number("p_MPa")},number("valid_frame_count")==3};
            for(double t:row.value) row.valid=row.valid && std::isfinite(t);
            xs.insert(row.x);ys.insert(row.y);rows.push_back(row);
        }
        frame.nx=int(xs.size());frame.ny=int(ys.size());
        if(frame.nx<3 || frame.ny<2 || rows.size()!=xs.size()*ys.size()) throw std::runtime_error("Incomplete traction grid");
        const double xmin=*xs.begin();
        frame.ymin=*ys.begin();
        frame.dx=(*xs.rbegin()-xmin)/(frame.nx-1);
        frame.dy=(*ys.rbegin()-frame.ymin)/(frame.ny-1);
        std::vector<int> valid(rows.size(),-1);
        values.resize(rows.size());
        for(const auto& r:rows) {
            const int i=int(std::lround((r.x-xmin)/frame.dx)),j=int(std::lround((r.y-frame.ymin)/frame.dy));
            if(std::abs(r.x-xmin-i*frame.dx)>1e-9 || std::abs(r.y-frame.ymin-j*frame.dy)>1e-9)
                throw std::runtime_error("Nonuniform traction grid");
            const auto k=i*frame.ny+j;
            if(valid.at(k)!=-1) throw std::runtime_error("Repeated traction sample");
            valid[k]=r.valid;values[k]=r.value;
        }
        for(int i=0;i<frame.nx;++i) for(int j=0;j<frame.ny;++j) {
            const int k=i*frame.ny+j;
            if(valid[k]==1) continue;
            const int source=(i==0?1:frame.nx-2)*frame.ny+j;
            if((i!=0 && i!=frame.nx-1) || valid[source]!=1) throw std::runtime_error("Unsupported traction table gap");
            values[k]=values[source];
        }
        const double angle=params.number("Footprint angle degrees")*std::acos(-1.)/180;
        frame.cosine=std::cos(angle);frame.sine=std::sin(angle);
        frame.h=1e-7*std::max(1.,params.number("Footprint width"));
        frame.limits={params.number("Loaded x minimum"),params.number("Loaded x maximum"),
                      params.number("Loaded y minimum"),params.number("Loaded y maximum")};
        frame.values=values.data();
    }
};
}
