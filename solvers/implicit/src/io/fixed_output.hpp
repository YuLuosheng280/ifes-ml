#pragma once
#include "io/checkpoint.hpp"
#include "physics/material.hpp"
#include <deque>

/**
 * @file fixed_output.hpp
 * @brief 固定网格运行输出管理：参考网格（一次）、表面温度曲线（每步）、三维场帧（终态）及滚动检查点。
 */
namespace softwall {
// Fixed-grid output policy for the short CPU case: mesh once, curve each accepted step,
// full field at the requested final time and rolling accepted checkpoints.
class FixedOutput {
public:
    FixedOutput(const std::filesystem::path& directory, const std::filesystem::path& source_mesh,
                const std::string& mesh_id, Vec temperature, const std::vector<Point>& owned,
                const std::vector<Cell>& cells);
    void accepted(StepCursor cursor,Vec t,Vec u,const std::vector<Cell>& cells,
                  const std::vector<jc03::History>& history,const SolidMaterial& material,
                  double curve_temperature,bool full_frame);
private:
    MPI_Comm comm;
    int rank;
    std::filesystem::path dir,mesh_path;
    std::string mesh;
    std::deque<std::filesystem::path> written_checkpoints;
    uint64_t written=0,peak=0;
    double write_seconds=0;
    void record(const char* category,const std::filesystem::path& path,double start);
};
}
