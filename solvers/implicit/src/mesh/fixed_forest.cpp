#include "mesh/fixed_forest.hpp"
#include <cmath>
#include "app/case_parameters.hpp"
#include <fstream>

/**
 * @file fixed_forest.cpp
 * @brief 固定拓扑 p8est 八叉树构建（从 `.mesh` 文件读取或按参数生成）、2:1 平衡、分区及坐标键构造。
 */
namespace softwall {
namespace {
using Parent=std::array<int,7>;
struct Refinement {
    std::set<Parent> parents;
    std::vector<std::array<int,3>> roots;
};
int refine(p8est_t* forest,p4est_topidx_t tree,p8est_quadrant_t* q) {
    const auto& spec=*static_cast<Refinement*>(forest->user_pointer);
    const auto& r=spec.roots[tree];
    const auto h=P8EST_QUADRANT_LEN(q->level);
    return spec.parents.count({r[0],r[1],r[2],q->level,q->x/h,q->y/h,q->z/h})!=0;
}
}
CoordinateKey coordinate_key(const Point& p) {
    return {std::llround(p[0]*1e12),std::llround(p[1]*1e12),std::llround(p[2]*1e12)};
}
FixedForest::FixedForest(MPI_Comm comm,const std::filesystem::path& path) {
    std::ifstream file(path);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    std::array<std::vector<double>,3> axes;
    for(auto& axis:axes) {
        int count; file>>count;
        axis.resize(count); for(auto& x:axis) file>>x;
    }
    Refinement spec;
    int count; file>>count;
    for(int i=0;i<count;++i) {
        Parent key; for(auto& x:key) file>>x; spec.parents.insert(key);
    }
    file>>count;
    for(int i=0;i<count;++i) {
        Point p; file>>p[0]>>p[1]>>p[2]; fixed.insert(coordinate_key(p));
    }
    connectivity=p8est_connectivity_new_brick((int)axes[0].size()-1,(int)axes[1].size()-1,
                                              (int)axes[2].size()-1,0,0,0);
    for(int t=0;t<connectivity->num_trees;++t) {
        const auto* p=connectivity->vertices+3*connectivity->tree_to_vertex[8*t];
        spec.roots.push_back({(int)p[0],(int)p[1],(int)p[2]});
    }
    for(int i=0;i<connectivity->num_vertices;++i) for(int j=0;j<3;++j) {
        auto& x=connectivity->vertices[3*i+j]; x=axes[j].at((size_t)x);
    }
    forest=p8est_new(comm,connectivity,0,nullptr,&spec);
    p8est_refine(forest,1,refine,nullptr);
    forest->user_pointer=nullptr;
    finish();
}
void FixedForest::finish() {
    p8est_partition(forest,0,nullptr);
    ghosts=p8est_ghost_new(forest,P8EST_CONNECT_FULL);
    layout=p8est_lnodes_new(forest,ghosts,1);
    cells=local_cells(*forest,*layout);
    nodes.resize(layout->owned_count);
    for(const auto& c:cells) for(int a=0;a<8;++a) {
        const auto& basis=c.corner[a];
        const auto i=basis.node[0]-layout->global_offset;
        if(basis.count==1 && i>=0 && i<layout->owned_count) nodes[i]=c.x[a];
    }
}
namespace {
struct RefineWindow {
    std::array<double,6> bounds;
    bool extra;
};
int within_window(p8est_t* forest,p4est_topidx_t tree,p8est_quadrant_t* q) {
    const auto& window=*static_cast<const RefineWindow*>(forest->user_pointer);
    Point lo,hi;
    const auto h=P8EST_QUADRANT_LEN(q->level);
    p8est_qcoord_to_vertex(forest->connectivity,tree,q->x,q->y,q->z,lo.data());
    p8est_qcoord_to_vertex(forest->connectivity,tree,q->x+h,q->y+h,q->z+h,hi.data());
    for(int d=0;d<3;++d) {
        if(window.extra) {
            if(lo[d]>=window.bounds[2*d+1]-1e-12 || hi[d]<=window.bounds[2*d]+1e-12) return 0;
        } else if(lo[d]>window.bounds[2*d+1] || hi[d]<window.bounds[2*d]) return 0;
    }
    return 1;
}
}
FixedForest::FixedForest(MPI_Comm comm,const CaseParameters& p) {
    const Point lengths{p.number("Length x"),p.number("Length y"),p.number("Thickness")};
    const Point finest{p.number("Finest cell x"),p.number("Finest cell y"),p.number("Finest cell z")};
    const int levels=p.integer("Refinement levels");
    std::array<std::vector<double>,3> axes;
    std::array<int,3> count;
    for(int d=0;d<3;++d) {
        const double h=std::ldexp(finest[d],levels);
        count[d]=static_cast<int>(std::floor(lengths[d]/h+1e-10));
        const double remainder=lengths[d]-count[d]*h;
        auto& v=axes[d];
        v.push_back(d==2?-lengths[d]:-.5*lengths[d]);
        for(int i=0;i<count[d];++i) {
            double width=h;
            if(i==0) width+=d==2?remainder:.5*remainder;
            if(i==count[d]-1 && d!=2) width+=.5*remainder;
            v.push_back(v.back()+width);
        }
        v.back()=d==2?0:.5*lengths[d];
    }
    connectivity=p8est_connectivity_new_brick(count[0],count[1],count[2],0,0,0);
    for(int i=0;i<connectivity->num_vertices;++i) for(int d=0;d<3;++d) {
        auto& x=connectivity->vertices[3*i+d]; x=axes[d].at(static_cast<size_t>(x));
    }
    const auto region=p.has("Fixed refinement bounds")?p.range<4>("Fixed refinement bounds"):
        std::array<double,4>{p.number("Loaded x minimum"),p.number("Loaded x maximum"),
                             p.number("Loaded y minimum"),p.number("Loaded y maximum")};
    const auto padding=p.number("Mesh padding");
    RefineWindow window{{region[0]-padding,region[1]+padding,region[2]-padding,region[3]+padding,-p.number("Fine depth"),0},false};
    forest=p8est_new(comm,connectivity,0,nullptr,&window);
    const int passes=levels+(p.has("Extra refinement box") && !p.at("Extra refinement box").empty());
    for(int level=0;level<passes;++level) {
        if(level==levels) window={p.range<6>("Extra refinement box"),true};
        p8est_refine(forest,0,within_window,nullptr);
        p8est_balance(forest,P8EST_CONNECT_FULL,nullptr);
    }
    forest->user_pointer=nullptr;
    finish();
    for(const auto& point:nodes) {
        if(std::abs(std::abs(point[0])-.5*lengths[0])<1e-12 ||
           std::abs(std::abs(point[1])-.5*lengths[1])<1e-12 ||
           std::abs(point[2]+lengths[2])<1e-12) fixed.insert(coordinate_key(point));
    }
}
FixedForest::~FixedForest() {
    p8est_lnodes_destroy(layout); p8est_ghost_destroy(ghosts);
    p8est_destroy(forest); p8est_connectivity_destroy(connectivity);
}
}
