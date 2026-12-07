#pragma once
#include "mesh/forest.hpp"
#include <p8est_extended.h>
#include <filesystem>
#include <set>

/**
 * @file fixed_forest.hpp
 * @brief 固定拓扑 p8est 八叉树网格加载/生成与分区管理，提供本地单元与独立节点映射。
 */
namespace softwall {
using CoordinateKey=std::array<long long,3>;
CoordinateKey coordinate_key(const Point& xyz);
struct FixedForest {
    FixedForest(MPI_Comm comm,const std::filesystem::path& path);
    FixedForest(MPI_Comm,const class CaseParameters&);
    ~FixedForest();
    FixedForest(const FixedForest&)=delete;
    FixedForest& operator=(const FixedForest&)=delete;
    p8est_connectivity_t* connectivity;
    p8est_t* forest;
    p8est_ghost_t* ghosts;
    p8est_lnodes_t* layout;
    std::vector<Cell> cells;
    std::vector<Point> nodes;
    std::set<CoordinateKey> fixed;
private:
    void finish();
};
}
