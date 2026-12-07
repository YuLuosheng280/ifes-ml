#include "fem/transient_heat.hpp"
#include "linalg/coo.hpp"
#include "linalg/nodal_read.hpp"
#include "linalg/thermal_solve.hpp"
#include <p8est_extended.h>
#include <chrono>
#include <cmath>
#include <memory>

using namespace softwall;
using Clock=std::chrono::steady_clock;
namespace {
double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }

PetscErrorCode verify(MPI_Comm comm,Clock::time_point entry) {
    PetscInt depth=3;
    PetscCall(PetscOptionsGetInt(nullptr,nullptr,"-grid_level",&depth,nullptr));
    auto* conn=p8est_connectivity_new_unitcube();
    auto* forest=p8est_new_ext(comm,conn,0,(int)depth,1,0,nullptr,nullptr);
    p8est_partition(forest,0,nullptr);
    auto* ghost=p8est_ghost_new(forest,P8EST_CONNECT_FULL);
    auto* layout=p8est_lnodes_new(forest,ghost,1);
    const auto cells=local_cells(*forest,*layout);
    const double before_graph=elapsed(entry);
    CooSystem<1> system(comm,cells,layout->owned_count);
    Vec temperature,err;
    PetscCall(VecDuplicate(system.rhs(),&temperature));
    PetscCall(VecDuplicate(temperature,&err));
    PetscCall(VecSet(temperature,4));
    NodalRead<1> read(temperature,cells);
    std::vector<Temperature> start;
    std::vector<std::array<VolumePoint,8>> rule;
    PetscInt lo,hi; PetscCall(VecGetOwnershipRange(temperature,&lo,&hi));
    std::vector<double> x(hi-lo);
    for (const auto& cell:cells) {
        rule.push_back(volume_rule(cell.x));
        for (int a=0; a<8; ++a) {
            const auto n=cell.corner[a].node[0];
            if (n>=lo && n<hi) x[n-lo]=cell.x[a][0];
        }
    }
    const double ready=elapsed(entry);
    constexpr int steps=6;
    constexpr double dt=.125;
    Temperature capacity,conductivity;
    capacity.fill(1); conductivity.fill(1);
    std::unique_ptr<ThermalSolve> solver;
    const double run_start=elapsed(entry);
    double first_solve=0,first_accept=0,max_error=0,max_residual=0;
    for (int step=1; step<=steps; ++step) {
        const double time=step*dt;
        read.gather(temperature,start);
        system.update(32,step==1,[&](const Cell& cell,Temperature& b,ConductivityMatrix* k){
            const size_t e=&cell-cells.data();
            Temperature source{};
            for (int q=0; q<8; ++q) {
                source[q]=1;
                for (int a=0; a<8; ++a) source[q]+=rule[e][q].shape[a]*cell.x[a][0];
            }
            transient_heat(rule[e],rule[e],start[e],capacity,conductivity,source,dt,b,k);
            for (unsigned face=0; face<2; ++face) {
                if (cell.x[face][0]!=double(face)) continue;
                const auto flux=face_load(cell.x,face,{face ? time : -time,0,0});
                for (int a=0; a<8; ++a) b[a]+=flux[a][0];
            }
        });
        if (!solver) solver=std::make_unique<ThermalSolve>(system.matrix());
        std::vector<Prescribed> bc;
        const double wall=(step%2==1) ? 0. : 1.;
        for (PetscInt i=lo; i<hi; ++i) if (x[i-lo]==wall) bc.push_back({i,4+time*(1+wall)});
        solver->prepare(system.matrix(),system.rhs(),bc);
        if (step==1) first_solve=elapsed(entry);
        PetscCheck(solver->solve(temperature)>0,comm,PETSC_ERR_NOT_CONVERGED,"Thermal solve diverged");
        PetscReal norm,scale;
        PetscCall(MatMult(solver->matrix(),temperature,err)); PetscCall(VecAXPY(err,-1,solver->rhs()));
        PetscCall(VecNorm(err,NORM_2,&norm)); PetscCall(VecNorm(solver->rhs(),NORM_2,&scale));
        const double residual=norm/scale;
        const PetscScalar* t; PetscCall(VecGetArrayRead(temperature,&t));
        double error=0;
        for (PetscInt i=lo; i<hi; ++i) error=std::max(error,std::abs(t[i-lo]-(4+time*(1+x[i-lo]))));
        PetscCall(VecRestoreArrayRead(temperature,&t));
        PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,comm));
        PetscCheck(error<1e-8 && residual<1e-10,comm,PETSC_ERR_PLIB,"Manufactured step %d err=%g residual=%g",step,error,residual);
        max_error=std::max(max_error,error); max_residual=std::max(max_residual,residual);
        if (step==1) first_accept=elapsed(entry);
    }
    double times[]={before_graph,ready,first_solve,first_accept,elapsed(entry)-run_start};
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE,times,5,MPI_DOUBLE,MPI_MAX,comm));
    int ranks; PetscCallMPI(MPI_Comm_size(comm,&ranks));
    PetscCall(PetscPrintf(comm,"HEAT ranks=%d cells=%lld steps=%d matrix_submissions=%d max_temperature_error=%.12g max_true_residual=%.12g entry_graph_s=%.9g ready_s=%.9g first_solve_s=%.9g first_checked_s=%.9g six_steps_s=%.9g\n",ranks,(long long)forest->global_num_quadrants,steps,system.submissions(),max_error,max_residual,times[0],times[1],times[2],times[3],times[4]));
    PetscCheck(system.submissions()==1,comm,PETSC_ERR_PLIB,"Unexpected heat matrix rebuild");
    PetscCall(VecDestroy(&temperature)); PetscCall(VecDestroy(&err));
    p8est_lnodes_destroy(layout); p8est_ghost_destroy(ghost);
    p8est_destroy(forest); p8est_connectivity_destroy(conn); return PETSC_SUCCESS;
}
}
int main(int argc,char** argv) {
    const auto entry=Clock::now();
    PetscCall(PetscInitialize(&argc,&argv,nullptr,nullptr));
    sc_init(PETSC_COMM_WORLD,0,0,nullptr,SC_LP_ERROR); p4est_init(nullptr,SC_LP_ERROR);
    PetscCallAbort(PETSC_COMM_WORLD,verify(PETSC_COMM_WORLD,entry));
    sc_finalize(); return PetscFinalize();
}
