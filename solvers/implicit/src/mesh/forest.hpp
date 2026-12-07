#pragma once
#include "fem/hex8.hpp"
#include <p8est_lnodes.h>
#include <cstdint>
#include <vector>

/**
 * @file forest.hpp
 * @brief p8est 叶单元、独立节点编号及悬挂节点（1:2/1:4）Q1 插值权重数据结构。
 */
namespace softwall {
struct NodeInterpolation {
    std::array<p4est_gloidx_t,4> node{};
    int count=0;
    double weight() const { return 1.0/count; }
};
struct Cell {
    p4est_topidx_t tree;
    std::array<p4est_qcoord_t,3> origin;
    int level;
    Corners x;
    std::array<NodeInterpolation,8> corner;
};
std::vector<Cell> local_cells(p8est_t& forest, p8est_lnodes_t& layout);
}
