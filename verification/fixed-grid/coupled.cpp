#include "driver/fixed_step.hpp"
#include "io/fixed_output.hpp"
#include <p8est_extended.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <iostream>

using namespace softwall;
using Clock=std::chrono::steady_clock;
namespace {
// Uniform constrained extension has F=diag(1+strain,1,1). Close the adiabatic
// energy balance by scalar bisection, independently of the FEM fixed-point iteration.
jc03::History uniform_reference(const jc03::Material& material,const jc03::History& start,
                                double strain,double dt,double capacity,jc03::Response& response) {
    auto F=jc03::Matrix::Identity().eval(); F(0,0)+=strain;
    jc03::History h;
    auto balance=[&](double T) {
        response=material.evaluate(start,{F,T,T,dt},h);
        return capacity*(T-start.temperature)-response.heat;
    };
    double lo=start.temperature,hi=lo+50.;
    if(balance(lo)==0.) return h;
    if(balance(lo)>0 || balance(hi)<0) throw std::runtime_error("Reference temperature not bracketed");
    for(int i=0;i<55;++i) { double mid=(lo+hi)/2; if(balance(mid)>0) hi=mid; else lo=mid; }
    balance((lo+hi)/2); return h;
}

double history_error(const jc03::History& h,const jc03::History& ref) {
    return std::max({(h.F-ref.F).cwiseAbs().maxCoeff(),(h.elastic_dev-ref.elastic_dev).cwiseAbs().maxCoeff(),
        (h.plastic_strain-ref.plastic_strain).cwiseAbs().maxCoeff(),std::abs(h.peeq-ref.peeq),
        std::abs(h.temperature-ref.temperature),std::abs(h.expansion_temperature-ref.expansion_temperature)});
}

PetscErrorCode verify(MPI_Comm comm,Clock::time_point entry) {
    int rank,ranks;
    PetscCallMPI(MPI_Comm_rank(comm,&rank)); PetscCallMPI(MPI_Comm_size(comm,&ranks));
    auto now=[&](){ return std::chrono::duration<double>(Clock::now()-entry).count(); };
    PetscBool benchmark=PETSC_FALSE;
    PetscCall(PetscOptionsGetBool(nullptr,nullptr,"-large_compute",&benchmark,nullptr));
    auto* conn=benchmark ? p8est_connectivity_new_brick(5,5,4,0,0,0) : p8est_connectivity_new_unitcube();
    if(benchmark) {
        // Keep the physical domain and end displacements identical to the reference problem.
        Point extent{};
        for(p4est_topidx_t i=0;i<conn->num_vertices;++i)
            for(int j=0;j<3;++j) extent[j]=std::max(extent[j],conn->vertices[3*i+j]);
        for(p4est_topidx_t i=0;i<conn->num_vertices;++i)
            for(int j=0;j<3;++j) conn->vertices[3*i+j]/=extent[j];
    }
    auto* forest=p8est_new_ext(comm,conn,0,benchmark?3:2,1,0,nullptr,nullptr);
    p8est_partition(forest,0,nullptr);
    auto* ghost=p8est_ghost_new(forest,P8EST_CONNECT_FULL);
    auto* layout=p8est_lnodes_new(forest,ghost,1);
    auto cells=local_cells(*forest,*layout);
    const PetscInt lo=(PetscInt)layout->global_offset;
    std::vector<Point> coords(layout->owned_count);
    for(const auto& cell:cells) for(int a=0;a<8;++a) {
        auto id=cell.corner[a].node[0]-lo;
        if(id>=0 && id<layout->owned_count) coords[id]=cell.x[a];
    }
    const double graph_start=now();
    jc03::Material material;
    jc03::History ref=material.initial();
    FixedGridStep problem(comm,cells,coords,material);
    Vec u,t; PetscCall(VecDuplicate(problem.temperature_layout(),&t));
    PetscCall(VecDuplicate(problem.displacement_layout(),&u)); PetscCall(VecSet(u,0)); PetscCall(VecSet(t,25));
    StepControls ctrl{4,1,5e-10,2e-8,24};
    if(benchmark) {
        const double volume_ratio=64./forest->global_num_quadrants;
        ctrl.heat_residual_limit*=volume_ratio;
        ctrl.force_residual_limit*=volume_ratio;
    }
    StepLoads loads;
    loads.heat_load=[](const Cell&,const Corners&){return Temperature{};};
    loads.force_load=[](const Cell&,const Corners&){return Corners{};};
    constexpr char mesh_id[]="unitcube-p8est-uniform-level2-Q1";
    char restart[PETSC_MAX_PATH_LEN]{},output[PETSC_MAX_PATH_LEN]{};
    PetscCall(PetscOptionsGetString(nullptr,nullptr,"-restart",restart,sizeof(restart),nullptr));
    PetscCall(PetscOptionsGetString(nullptr,nullptr,"-output",output,sizeof(output),nullptr));
    PetscInt stop=3; PetscCall(PetscOptionsGetInt(nullptr,nullptr,"-stop_step",&stop,nullptr));
    StepCursor cursor{0,0,0,.05};
    PetscCheck(!benchmark || (!*restart && !*output && stop==3),comm,PETSC_ERR_ARG_INCOMP,"Compute benchmark uses three steps from fresh in-memory state");
    if(*restart) {
        std::vector<jc03::History> restored;
        cursor=load_checkpoint(restart,mesh_id,t,u,cells,restored);
        problem.restore_history(std::move(restored));
        PetscCall(PetscPrintf(comm,"RESTART step=%d attempts=%d time=%.17g next_dt=%.17g\n",
                              cursor.accepted,cursor.attempts,cursor.time,cursor.next_dt));
    }
    std::unique_ptr<FixedOutput> files;
    if(*output) {
        std::filesystem::path parent_mesh;
        if(*restart) {
            const auto parent=std::filesystem::path(restart).parent_path();
            std::ifstream link(parent/"mesh-reference.txt"); std::string id,relative;
            if(!std::getline(link,id) || !std::getline(link,relative) || id!=mesh_id)
                throw std::runtime_error("Missing restart mesh reference");
            parent_mesh=parent/relative;
        }
        files=std::make_unique<FixedOutput>(output,parent_mesh,mesh_id,t,coords,cells);
    }
    PetscCallMPI(MPI_Barrier(comm));
    const double run_start=now();
    double first_solve=0,first_gamg=0,first_accept=0,retry=0,first_residual=0,first_force=0;
    double previous=run_start,compute_only_sum=0;
    if(benchmark) {
        PetscInt nodes; PetscCall(VecGetSize(t,&nodes));
        PetscCheck(forest->global_num_quadrants==51200 && nodes==55473,comm,PETSC_ERR_PLIB,"Unexpected large grid");
        PetscCall(PetscPrintf(comm,"BENCH_READY ranks=%d cells=51200 nodes=%d gauss_points=409600\n",ranks,(int)nodes));
    }
    int index=0;
    for(double strain:{.012,.006,.014}) {
        ++index;
        if(index<=cursor.accepted) {
            jc03::Response expected;
            ref=uniform_reference(material,ref,strain,.05,ctrl.reference_heat_capacity,expected);
            continue;
        }
        loads.displacement.clear();
        for(size_t i=0;i<coords.size();++i) for(int j=0;j<3;++j)
            if(std::abs(coords[i][j])<1e-14 || std::abs(coords[i][j]-1)<1e-14)
                loads.displacement.push_back({3*(lo+(PetscInt)i)+j,j==0 ? strain*coords[i][j] : 0.});
        const double dt=cursor.next_dt;
        if(index==1 && !benchmark) {
            StepControls trial=ctrl; trial.max_iterations=1;
            double attempt=now();
            ++cursor.attempts;
            const auto rejected=problem.advance(t,u,dt,trial,loads);
            retry=now()-attempt;
            first_solve=attempt+rejected.first_solve_delay;
            first_gamg=rejected.first_mechanical_setup;
            first_residual=rejected.heat_residual; first_force=rejected.force_residual;
            PetscCheck(!rejected.accepted && first_residual>ctrl.heat_residual_limit,comm,PETSC_ERR_PLIB,"Trial accepted before plastic heat feedback");
            PetscReal unorm,tmin,tmax;
            PetscCall(VecNorm(u,NORM_INFINITY,&unorm)); PetscCall(VecMin(t,nullptr,&tmin)); PetscCall(VecMax(t,nullptr,&tmax));
            double unchanged=0; for(const auto& h:problem.history()) unchanged=std::max(unchanged,history_error(h,ref));
            PetscCheck(unorm==0 && tmin==25 && tmax==25 && unchanged==0,comm,PETSC_ERR_PLIB,"Rejected state was committed");
        }
        ++cursor.attempts;
        double begin=0,wall=0;
        if(benchmark) {
            PetscCallMPI(MPI_Barrier(comm));
            begin=MPI_Wtime();
        }
        auto result=problem.advance(t,u,dt,ctrl,loads);
        if(benchmark) {
            const double local=MPI_Wtime()-begin;
            PetscCallMPI(MPI_Allreduce(&local,&wall,1,MPI_DOUBLE,MPI_MAX,comm));
            compute_only_sum+=wall;
        }
        const double accepted_at=now(); if(index==1) first_accept=accepted_at;
        PetscCheck(result.accepted,comm,PETSC_ERR_NOT_CONVERGED,"Step %d after %d iterations heat=%g force=%g",
                   index,result.iterations,result.heat_residual,result.force_residual);
        jc03::Response response;
        ref=uniform_reference(material,ref,strain,dt,ctrl.reference_heat_capacity,response);
        double errors[3]{};
        const PetscScalar *tv,*uv; PetscCall(VecGetArrayRead(t,&tv)); PetscCall(VecGetArrayRead(u,&uv));
        for(size_t i=0;i<coords.size();++i) {
            errors[0]=std::max(errors[0],std::abs(tv[i]-ref.temperature));
            for(int j=0;j<3;++j) errors[1]=std::max(errors[1],std::abs(uv[3*i+j]-(j==0 ? strain*coords[i][0] : 0.)));
        }
        PetscCall(VecRestoreArrayRead(u,&uv)); PetscCall(VecRestoreArrayRead(t,&tv));
        for(const auto& h:problem.history()) errors[2]=std::max(errors[2],history_error(h,ref));
        PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE,errors,3,MPI_DOUBLE,MPI_MAX,comm));
        PetscCall(PetscPrintf(comm,"COUPLED step=%d iterations=%d temperature=%.12g peeq=%.12g heat_res=%.12g force_res=%.12g T_error=%.12g u_error=%.12g history_error=%.12g\n",
                              index,result.iterations,ref.temperature,ref.peeq,result.heat_residual,result.force_residual,errors[0],errors[1],errors[2]));
        PetscCheck(errors[0]<2e-7 && errors[1]<1e-8 && errors[2]<2e-7,comm,PETSC_ERR_PLIB,"Uniform solution mismatch");
        if(benchmark) {
            PetscCall(PetscPrintf(comm,"BENCH_STEP ranks=%d step=%d iterations=%d compute_s=%.9f\n",ranks,index,result.iterations,wall));
            cursor.time+=dt; cursor.accepted=index;
            continue;
        }
        PetscCall(PetscSynchronizedPrintf(comm,"TIMING rank=%d step=%d accepted_at=%.9g since_previous=%.9g attempts=%d\n",
                                          rank,index,accepted_at,accepted_at-previous,index==1?2:1));
        PetscCall(PetscSynchronizedFlush(comm,PETSC_STDOUT));
        previous=accepted_at;
        cursor.time+=dt; cursor.accepted=index;
        if(files) {
            double face[2]{};
            PetscCall(VecGetArrayRead(t,&tv));
            for(size_t i=0;i<coords.size();++i) if(coords[i][0]==1) {face[0]+=tv[i]; face[1]+=1;}
            PetscCall(VecRestoreArrayRead(t,&tv)); PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE,face,2,MPI_DOUBLE,MPI_SUM,comm));
            files->accepted(cursor,t,u,cells,problem.history(),material,face[0]/face[1],index==3);
        }
        if(index==stop) break;
    }
    if(benchmark) {
        PetscCall(PetscPrintf(comm,"BENCH_PASS ranks=%d accepted=%d max_rank_seconds_sum=%.9f\n",ranks,cursor.accepted,compute_only_sum));
    } else {
    const double compute=previous-run_start;
    PetscCall(PetscSynchronizedPrintf(comm,"TIMING rank=%d graph_start=%.9g first_solve=%.9g solve_to_first_accept=%.9g first_accept=%.9g first_GAMG_setup=%.9g rejected_attempt=%.9g three_steps=%.9g\n",
                                      rank,graph_start,first_solve,first_accept-first_solve,first_accept,first_gamg,retry,compute));
    PetscCall(PetscSynchronizedFlush(comm,PETSC_STDOUT));
    PetscCall(PetscPrintf(comm,"COUPLED_ACCEPT ranks=%d ref_peeq=%.12g first_rejected_heat_res=%.12g first_rejected_force_res=%.12g\n",
                          ranks,ref.peeq,first_residual,first_force));
    }
    PetscCall(VecDestroy(&t)); PetscCall(VecDestroy(&u)); p8est_lnodes_destroy(layout);
    p8est_ghost_destroy(ghost); p8est_destroy(forest); p8est_connectivity_destroy(conn);
    return PETSC_SUCCESS;
}
}
int main(int argc,char** argv) {
    const auto entry=Clock::now();
    PetscCall(PetscInitialize(&argc,&argv,nullptr,nullptr));
    sc_init(PETSC_COMM_WORLD,0,0,nullptr,SC_LP_ERROR); p4est_init(nullptr,SC_LP_ERROR);
    PetscCallAbort(PETSC_COMM_WORLD,verify(PETSC_COMM_WORLD,entry));
    sc_finalize(); return PetscFinalize();
}
