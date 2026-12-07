#include "driver/fixed_step.hpp"
#include "fem/transient_heat.hpp"
#include <numeric>
#ifdef SOFTWALL_HAS_CUDA
#include "linalg/cuda_jacobi.hpp"
#endif

/**
 * @file fixed_step.cpp
 * @brief FixedGridStep 构造、CPU 端材料/单元评估、矩阵装配、能量收支计量及增量入口实现。
 */

namespace softwall {
namespace {
void set_rows(Vec x,const std::vector<Prescribed>& rows,bool homogeneous) {
    MPI_Comm comm=PetscObjectComm((PetscObject)x);
    for(const auto& row:rows)
        PetscCallAbort(comm,VecSetValue(x,row.row,homogeneous?0:row.increment,INSERT_VALUES));
    PetscCallAbort(comm,VecAssemblyBegin(x)); PetscCallAbort(comm,VecAssemblyEnd(x));
}
}
FixedGridStep::FixedGridStep(MPI_Comm c,const std::vector<Cell>& elements,std::vector<Point> owned,
                             SolidMaterial material)
    : comm(c),cells(elements),nodes(std::move(owned)),thermal(c,cells,(PetscInt)nodes.size()),
      mechanical(c,cells,(PetscInt)nodes.size()),read_t(thermal.rhs(),cells),
      read_u(mechanical.rhs(),cells),points(cuda_backend?0:8*cells.size(),material),current(cuda_backend?0:cells.size()),
      inputs(cuda_backend?0:8*cells.size()) {
    for(const auto& cell:cells) {
        reference.push_back(volume_rule(cell.x));
        const auto vertices=volume_rule(cell.x,1.);
        Temperature weights{};
        std::array<int,8> closest{};
        for(int q=0;q<8;++q) {
            weights[q]=vertices[q].weight;
            Point pos{};
            for(int a=0;a<8;++a) for(int d=0;d<3;++d)
                pos[d]+=reference.back()[q].shape[a]*cell.x[a][d];
            double best=std::numeric_limits<double>::infinity();
            for(int a=0;a<8;++a) {
                double dist=0;
                for(int d=0;d<3;++d) {const double v=pos[d]-cell.x[a][d];dist+=v*v;}
                if(dist<best) {best=dist;closest[q]=a;}
            }
        }
        vertex_weights.push_back(weights);nearest.push_back(closest);
    }
    PetscCallAbort(comm,VecDuplicate(thermal.rhs(),&t)); PetscCallAbort(comm,VecDuplicate(t,&thermal_residual));
    PetscCallAbort(comm,VecDuplicate(mechanical.rhs(),&u)); PetscCallAbort(comm,VecDuplicate(u,&du));
    PetscCallAbort(comm,KSPCreate(comm,&mechanics));
    PetscCallAbort(comm,KSPSetOptionsPrefix(mechanics,"mechanical_"));
    PetscCallAbort(comm,KSPSetType(mechanics,KSPFGMRES));
    PC pc; PetscCallAbort(comm,KSPGetPC(mechanics,&pc)); PetscCallAbort(comm,PCSetType(pc,PCGAMG));
    PetscCallAbort(comm,PCGAMGSetType(pc,PCGAMGAGG));
#ifdef SOFTWALL_HAS_CUDA
    if (cuda_backend) {
        PetscCallAbort(comm,r19::configure_cuda_mechanics(mechanics));
        // 单卡和多卡 CUDA 默认启用 FP32+FP64 混合精度 GAMG；可通过 -r19_mechanical_fp64 或 -r19_mixed_gamg false 切回全 FP64。
        PetscBool use_mixed=PETSC_TRUE, force_fp64=PETSC_FALSE;
        PetscCallAbort(comm,PetscOptionsGetBool(nullptr,nullptr,"-r19_mixed_gamg",&use_mixed,nullptr));
        PetscCallAbort(comm,PetscOptionsGetBool(nullptr,nullptr,"-r19_mechanical_fp64",&force_fp64,nullptr));
        if(use_mixed && !force_fp64) mixed_gamg=std::make_unique<r19::MixedGamg>();
        device=std::make_unique<DeviceGrid>(comm,cells,reference,vertex_weights,nearest,read_t,read_u,
                                            thermal,mechanical,material.initial().temperature,material.legacy_af()!=nullptr);
        decltype(reference){}.swap(reference);
        decltype(vertex_weights){}.swap(vertex_weights);
        decltype(nearest){}.swap(nearest);
    }
#endif
    PetscCallAbort(comm,KSPSetFromOptions(mechanics));
}
FixedGridStep::~FixedGridStep() {
#ifdef SOFTWALL_HAS_CUDA
    mixed_gamg.reset();
#endif
    PetscCallAbort(comm,KSPDestroy(&mechanics));
    for(auto* v:{&t,&thermal_residual,&u,&du}) PetscCallAbort(comm,VecDestroy(v));
}
const std::vector<jc03::History>& FixedGridStep::history() const {
#ifdef SOFTWALL_HAS_CUDA
    if(device) return device->history();
#endif
    return points.accepted();
}
std::array<double,9> FixedGridStep::finish_device_timing() {
#ifdef SOFTWALL_HAS_CUDA
    if(device) return device->finish_timing();
#endif
    return {};
}
void FixedGridStep::restore_history(std::vector<jc03::History> committed) {
#ifdef SOFTWALL_HAS_CUDA
    if(device) {device->restore(committed);return;}
#endif
    points.restore(std::move(committed));
}
bool FixedGridStep::evaluate(Vec temperature,Vec displacement,double dt,bool tangent,const StepControls& ctrl) {
#ifdef SOFTWALL_HAS_CUDA
    if(device) return device->evaluate(temperature,displacement,dt,tangent);
#endif
    read_t.gather(temperature,local_t); read_u.gather(displacement,local_u);
    int admissible=1;
    mixed.clear();
    try {
    for(size_t e=0;e<cells.size();++e) {
        Corners disp{};
        for(int a=0;a<8;++a) for(int j=0;j<3;++j) {
            disp[a][j]=local_u[e][3*a+j];
            current[e][a][j]=cells[e].x[a][j]+disp[a][j];
        }
        auto F=deformation_gradients(reference[e],disp);
        if(ctrl.mean_dilatation) F=mixed.emplace_back(reference[e],F).projected;
        const double mean=std::accumulate(local_t[e].begin(),local_t[e].end(),0.)/8;
        for(int q=0;q<8;++q) {
            const auto& N=reference[e][q].shape;
            double T=std::inner_product(N.begin(),N.end(),local_t[e].begin(),0.);
            inputs[8*e+q]={F[q],ctrl.c3d8t_temperature?local_t[e][nearest[e][q]]:T,ctrl.c3d8t_temperature?mean:T,dt};
        }
    }
    points.evaluate(inputs,tangent); }
    catch(const std::domain_error&) { admissible=0; }
    PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,&admissible,1,MPI_INT,MPI_MIN,comm));
    return admissible!=0;
}
void FixedGridStep::heat_system(double dt,const StepControls& ctrl,const StepLoads& loads) {
    Temperature capacity,k;
    capacity.fill(ctrl.reference_heat_capacity); k.fill(ctrl.conductivity);
    thermal.update(32,true,[&](const Cell& cell,Temperature& rhs,ConductivityMatrix* a){
        const auto e=&cell-cells.data(); Temperature power;
        for(int q=0;q<8;++q) {
            const auto n=8*e+q;
            power[q]=points.responses()[n].heat/dt;
            if(ctrl.heat_capacity_at) capacity[q]=ctrl.heat_capacity_at(inputs[n].temperature);
            if(ctrl.conductivity_at) k[q]=ctrl.conductivity_at(inputs[n].temperature);
        }
        const auto geometry=(ctrl.mean_dilatation && mixed.size()==cells.size())
            ? mixed[e].current_rule(reference[e])
            : volume_rule(current[e]);
        transient_heat(reference[e],geometry,old_t[e],capacity,k,power,dt,rhs,a,ctrl.lump_capacity);
        const auto ext=loads.heat_load(cell,current[e]);
        const auto film=loads.film_load ? loads.film_load(cell,current[e],local_t[e]):Temperature{};
        for(int i=0;i<8;++i) rhs[i]+=ext[i]+film[i];
    });
}
void FixedGridStep::force_system(bool tangent,const StepLoads& loads,CooTiming* timing) {
#ifdef SOFTWALL_HAS_CUDA
    if(device) {
        const auto& span=loads.surface_interval.value();
        device->force(span[0],span[1],tangent,timing);
        return;
    }
#endif
    mechanical.update(32,tangent,[&](const Cell& cell,ElementSystem<3>::Vector& rhs,StiffnessMatrix* matrix){
        const auto e=&cell-cells.data();
        Corners internal{};
        if(!mixed.empty()) {
            if(matrix) *matrix={};
            mixed[e].assemble(reference[e],inputs.data()+8*e,points.responses().data()+8*e,
                              matrix?points.tangents().data()+8*e:nullptr,internal,matrix,points.uses_legacy_af());
        } else internal=reference_internal_force(reference[e],points.responses().data()+8*e);
        const auto external=loads.force_load(cell,current[e]);
        for(int a=0;a<8;++a) for(int j=0;j<3;++j) rhs[3*a+j]=external[a][j]-internal[a][j];
        if(matrix && mixed.empty()) *matrix=reference_material_tangent(reference[e],points.tangents().data()+8*e);
        if(matrix && loads.traction_tangent) loads.traction_tangent(cell,current[e],*matrix);
    },timing);
}
IncrementBalance FixedGridStep::measure(Vec start_u,double dt,const StepControls& ctrl,const StepLoads& loads,
                                        double support_work,double prescribed_heat) {
    std::vector<std::array<double,24>> old_u;
    read_u.gather(start_u,old_u);
    std::array<double,7> sums{0,0,support_work,0,0,0,prescribed_heat};
    for(size_t e=0;e<cells.size();++e) {
        const auto traction=loads.force_load(cells[e],current[e]);
        const auto flux=loads.heat_load(cells[e],current[e]);
        const auto film=loads.film_load ? loads.film_load(cells[e],current[e],local_t[e]):Temperature{};
        for(int a=0;a<8;++a) {
            sums[5]+=dt*(flux[a]+film[a]);
            for(int j=0;j<3;++j)
                sums[1]+=traction[a][j]*(local_u[e][3*a+j]-old_u[e][3*a+j]);
        }
        for(int q=0;q<8;++q) {
            const auto n=8*e+q;
            const auto& rule=reference[e][q];
            const auto& response=points.responses()[n];
            const auto& trial=points.trials()[n];
            const auto& start=points.accepted()[n];
            sums[0]+=rule.weight*response.piola.cwiseProduct(trial.F-start.F).sum();
            const double old=std::inner_product(rule.shape.begin(),rule.shape.end(),old_t[e].begin(),0.);
            const double capacity=ctrl.heat_capacity_at?ctrl.heat_capacity_at(trial.temperature):ctrl.reference_heat_capacity;
            sums[3]+=rule.weight*capacity*(trial.temperature-old);
            sums[4]+=rule.weight*response.heat;
        }
    }
    PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,sums.data(),7,MPI_DOUBLE,MPI_SUM,comm));
    return {sums[0],sums[1],sums[2],sums[3],sums[4],sums[5],sums[6]};
}
StepResult FixedGridStep::advance(Vec temperature,Vec displacement,double dt,const StepControls& ctrl,const StepLoads& loads) {
    if(!(dt>0)) throw std::invalid_argument("Step duration must be positive");
    PetscCheckAbort(!cuda_backend || ctrl.max_newton>0,comm,PETSC_ERR_SUP,"CUDA cutting requires the nested thermal/mechanical driver");
    if(ctrl.max_newton>0) return advance_nested(temperature,displacement,dt,ctrl,loads);
    const double entry=MPI_Wtime();
    StepResult result;
    read_t.gather(temperature,old_t);
    PetscCallAbort(comm,VecCopy(temperature,t)); PetscCallAbort(comm,VecCopy(displacement,u));
    std::vector<Prescribed> fixed=loads.displacement;
    for(auto& bc:fixed) bc.increment=0;
    // Start the predictor at the last accepted configuration; impose displacement with the mechanical update.
    if(!evaluate(t,u,dt,false,ctrl)) { points.reject(); return result; }
    heat_system(dt,ctrl,loads);
    for(int iter=0;iter<ctrl.max_iterations;++iter) {
        result.iterations=iter+1;
        if(!heat) heat=std::make_unique<ThermalSolve>(thermal.matrix());
        heat->prepare(thermal.matrix(),thermal.rhs(),loads.temperature);
        if(iter==0) result.first_solve_delay=MPI_Wtime()-entry;
        double clock=ctrl.profile?MPI_Wtime():0;
        auto lap=[&](size_t phase) {
            if(ctrl.profile) { const double now=MPI_Wtime(); result.seconds[phase]+=now-clock; clock=now; }
        };
        if(heat->solve(t)<=0) break;
        lap(0);
        set_rows(t,loads.temperature,false);
        set_rows(u,loads.displacement,false);
        if(!evaluate(t,u,dt,true,ctrl)) break;
        lap(1);
        force_system(true,loads);
        constrain(mechanical.matrix(),mechanical.rhs(),fixed);
        if(iter==0) attach_rigid_modes(mechanical.matrix(),nodes,fixed);
        PetscCallAbort(comm,KSPSetOperators(mechanics,mechanical.matrix(),mechanical.matrix()));
        lap(2);
        const double setup=MPI_Wtime();
        PetscCallAbort(comm,KSPSetUp(mechanics));
        if(iter==0) result.first_mechanical_setup=MPI_Wtime()-setup;
        lap(3);
        PetscCallAbort(comm,KSPSolve(mechanics,mechanical.rhs(),du));
        lap(4);
        KSPConvergedReason reason; PetscCallAbort(comm,KSPGetConvergedReason(mechanics,&reason));
        if(reason<=0) break;
        PetscCallAbort(comm,VecAXPY(u,1.,du));
        set_rows(u,loads.displacement,false);
        if(!evaluate(t,u,dt,false,ctrl)) break;
        lap(5);
        force_system(false,loads);
        double support_work=0, prescribed_heat=0;
        if(ctrl.measure_balance) for(const auto& bc:loads.displacement) {
            PetscScalar imbalance,start;
            PetscCallAbort(comm,VecGetValues(mechanical.rhs(),1,&bc.row,&imbalance));
            PetscCallAbort(comm,VecGetValues(displacement,1,&bc.row,&start));
            support_work-=imbalance*(bc.increment-start);
        }
        set_rows(mechanical.rhs(),fixed,true);
        PetscCallAbort(comm,VecNorm(mechanical.rhs(),NORM_INFINITY,&result.force_residual));
        // Reintegrate on updated geometry and with this trial's plastic heat.
        heat_system(dt,ctrl,loads);
        PetscCallAbort(comm,MatMult(thermal.matrix(),t,thermal_residual));
        PetscCallAbort(comm,VecAXPY(thermal_residual,-1,thermal.rhs()));
        if(ctrl.measure_balance) for(const auto& bc:loads.temperature) {
            PetscScalar rate;
            PetscCallAbort(comm,VecGetValues(thermal_residual,1,&bc.row,&rate));
            prescribed_heat+=dt*rate;
        }
        set_rows(thermal_residual,loads.temperature,true);
        PetscCallAbort(comm,VecNorm(thermal_residual,NORM_INFINITY,&result.heat_residual));
        lap(6);
        if(result.heat_residual<=ctrl.heat_residual_limit && result.force_residual<=ctrl.force_residual_limit) {
            if(std::isfinite(ctrl.max_temperature_change)) {
                PetscReal change;
                PetscCallAbort(comm,VecWAXPY(thermal_residual,-1.,temperature,t));
                PetscCallAbort(comm,VecNorm(thermal_residual,NORM_INFINITY,&change));
                if(change>ctrl.max_temperature_change) break;
            }
            if(ctrl.measure_balance)
                result.balance=measure(displacement,dt,ctrl,loads,support_work,prescribed_heat);
            PetscCallAbort(comm,VecCopy(t,temperature)); PetscCallAbort(comm,VecCopy(u,displacement));
            points.accept(); result.accepted=true; return result;
        }
    }
    points.reject(); return result;
}
}
