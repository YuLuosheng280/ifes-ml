#pragma once
#include "driver/time_step.hpp"
#include "mesh/forest.hpp"
#include "physics/jc03.hpp"
#include <petscvec.h>
#include <filesystem>

/**
 * @file checkpoint.hpp
 * @brief 滚动重启检查点（温度、位移、积分点材料历史及步长控制器状态）的 MPI 集体读写。
 */
namespace softwall {
 
// Fixed topology and partition. The mesh identifier names the immutable reference mesh.
// All ranks call both operations. A directory becomes visible only when all shards are complete.
void save_checkpoint(const std::filesystem::path& directory, const std::string& mesh_id,
                     StepCursor cursor, Vec temperature, Vec displacement,
                     const std::vector<Cell>& cells, const std::vector<jc03::History>& history);
StepCursor load_checkpoint(const std::filesystem::path& directory, const std::string& mesh_id,
                           Vec temperature, Vec displacement,const std::vector<Cell>& cells,
                           std::vector<jc03::History>& history);
}
