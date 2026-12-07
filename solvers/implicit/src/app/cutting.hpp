#pragma once
#include <petscsys.h>

/**
 * @file cutting.hpp
 * @brief 固定网格热力耦合切削工况应用入口声明。
 */
namespace softwall {
PetscErrorCode run_cutting(MPI_Comm comm);
}