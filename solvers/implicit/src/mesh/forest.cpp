#include "mesh/forest.hpp"
#include <stdexcept>

/**
 * @file forest.cpp
 * @brief 从 p8est_lnodes_t 提取本地 Hex8 单元角点连接关系及悬挂边/面 Q1 插值权重。
 */
namespace softwall {
std::vector<Cell> local_cells(p8est_t& forest, p8est_lnodes_t& layout) {
    if (layout.degree!=1) throw std::invalid_argument("Hex8 requires degree-one lnodes");
    std::vector<Cell> cells;
    cells.reserve(forest.local_num_quadrants);
    for (auto tree_id=forest.first_local_tree; tree_id>=0 && tree_id<=forest.last_local_tree; ++tree_id) {
        auto* tree=p8est_tree_array_index(forest.trees,tree_id);
        for (size_t n=0; n<tree->quadrants.elem_count; ++n) {
            auto* q=p8est_quadrant_array_index(&tree->quadrants,n);
            const auto len=P8EST_QUADRANT_LEN(q->level);
            const auto element=cells.size();
            const int code=layout.face_code[element];
            const int child=code & 7;
            Cell cell{tree_id,{q->x,q->y,q->z},q->level,{},{}};
            for (int a=0; a<8; ++a) {
                p8est_qcoord_to_vertex(forest.connectivity,tree_id,
                    q->x+(a&1)*len,q->y+((a>>1)&1)*len,q->z+((a>>2)&1)*len,cell.x[a].data());
                // p8est Q1 face bits mark face centers; edge bits mark edge midpoints.
                int mask=0;
                for (int axis=0; axis<3; ++axis) {
                    const int edge=1<<axis, face=7^edge;
                    if ((a^child)==face && (code & (1<<(3+axis)))) mask=face;
                    if ((a^child)==edge && (code & (1<<(6+axis)))) mask=edge;
                }
                auto& interpolation=cell.corner[a];
                for (int sub=0; sub<8; ++sub) {
                    if ((sub & mask)!=sub) continue;
                    const auto local=layout.element_nodes[8*element+(a^sub)];
                    interpolation.node[interpolation.count++]=p8est_lnodes_global_index(&layout,local);
                }
            }
            cells.push_back(cell);
        }
    }
    return cells;
}
}
