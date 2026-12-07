#include "driver/fixed_step.hpp"
#include "driver/time_step.hpp"
#include <p8est_extended.h>
#include <cmath>

using namespace softwall;
namespace {
PetscErrorCode verify(MPI_Comm comm) {
    auto* conn=p8est_connectivity_new_unitcube();
    auto* forest=p8est_new_ext(comm,conn,0,2,1,0,nullptr,nullptr);
    p8est_partition(forest,0,nullptr);
    auto* ghost=p8est_ghost_new(forest,P8EST_CONNECT_FULL);
    auto* layout=p8est_lnodes_new(forest,ghost,1);
    auto cells=local_cells(*forest,*layout);
    const PetscInt offset=(PetscInt)layout->global_offset;
    std::vector<Point> nodes(layout->owned_count);
    for(const auto& cell:cells) for(int a=0;a<8;++a) {
        const auto i=cell.corner[a].node[0]-offset;
        if(i>=0 && i<layout->owned_count) nodes[i]=cell.x[a];
    }
    {
        FixedGridStep step(comm,cells,nodes,jc03::Material{});
        Vec t,u;
        PetscCall(VecDuplicate(step.temperature_layout(),&t));
        PetscCall(VecDuplicate(step.displacement_layout(),&u));
        PetscCall(VecSet(t,25)); PetscCall(VecSet(u,0));
        StepControls controls{4,1,5e-9,2e-7,36,3,true};
        StepCursor cursor{0,0,0,.1};
        StepLoads loads;
        for(size_t i=0;i<nodes.size();++i) if(nodes[i][2]==0)
            for(int j=0;j<3;++j) loads.displacement.push_back({3*(offset+(PetscInt)i)+j,0});
        loads.heat_load=[](const Cell&,const Corners&){return Temperature{};};
        int rejected=0;
        double max_plastic=0,max_work=0,max_heat=0;
        while(cursor.time<.1) {
            advance_to_event(cursor,.1,.001,8,[&](double end,double dt){
                loads.temperature.clear();
                for(size_t i=0;i<nodes.size();++i) if(nodes[i][2]==1 && nodes[i][0]<=.5)
                    loads.temperature.push_back({offset+(PetscInt)i,25+60*end});
                loads.force_load=[end](const Cell& c,const Corners& x){
                    if(c.x[7][2]==1 && c.x[0][0]<.5) return face_load(x,5,{0,0,-18000*end});
                    return Corners{};
                };
                auto result=step.advance(t,u,dt,controls,loads);
                if(!result.accepted) {
                    ++rejected;
                    if(cursor.accepted==0) {
                        PetscReal tmin,tmax,unorm;
                        PetscCallAbort(comm,VecMin(t,nullptr,&tmin)); PetscCallAbort(comm,VecMax(t,nullptr,&tmax));
                        PetscCallAbort(comm,VecNorm(u,NORM_INFINITY,&unorm));
                        PetscCheckAbort(tmin==25 && tmax==25 && unorm==0,comm,PETSC_ERR_PLIB,"Rejected primary fields changed");
                        for(const auto& h:step.history())
                            PetscCheckAbort(h.peeq==0 && h.temperature==25 && h.F.isIdentity() &&
                              h.plastic_strain.isZero() && h.elastic_dev.isZero() && h.expansion_temperature==25,
                              comm,PETSC_ERR_PLIB,"Rejected history changed");
                    }
                    PetscCallAbort(comm,PetscPrintf(comm,"CUTBACK_REJECT start=%g end=%g dt=%g iterations=%d\n",cursor.time,end,dt,result.iterations));
                    return false;
                }
                const auto& b=result.balance;
                const double w=std::abs(b.internal_work-b.traction_work-b.support_work);
                const double q=std::abs(b.stored_heat-b.plastic_heat-b.surface_heat-b.prescribed_heat);
                max_work=std::max(max_work,w); max_heat=std::max(max_heat,q);
                max_plastic=std::max(max_plastic,b.plastic_heat);
                PetscCallAbort(comm,PetscPrintf(comm,"BALANCE end=%g dt=%g internal=%.12g traction=%.12g support=%.12g storage=%.12g plastic=%.12g flux=%.12g prescribed=%.12g work_error=%.12g heat_error=%.12g\n",
                    end,dt,b.internal_work,b.traction_work,b.support_work,b.stored_heat,b.plastic_heat,b.surface_heat,b.prescribed_heat,w,q));
                return true;
            });
        }
        PetscCheck(rejected>0 && cursor.time==.1 && max_plastic>0 && max_work<1e-7 && max_heat<2e-7,comm,PETSC_ERR_PLIB,"Balance or cutback check failed");
        PetscCall(PetscPrintf(comm,"CUTBACK_PASS steps=%d attempts=%d rejected=%d max_work=%.12g max_heat=%.12g\n",cursor.accepted,cursor.attempts,rejected,max_work,max_heat));
        PetscCall(VecDestroy(&t)); PetscCall(VecDestroy(&u));
    }
    p8est_lnodes_destroy(layout); p8est_ghost_destroy(ghost); p8est_destroy(forest); p8est_connectivity_destroy(conn);
    return PETSC_SUCCESS;
}
}
int main(int argc,char** argv) {
    PetscCall(PetscInitialize(&argc,&argv,nullptr,nullptr));
    sc_init(PETSC_COMM_WORLD,0,0,nullptr,SC_LP_ERROR); p4est_init(nullptr,SC_LP_ERROR);
    PetscCallAbort(PETSC_COMM_WORLD,verify(PETSC_COMM_WORLD));
    sc_finalize(); return PetscFinalize();
}
