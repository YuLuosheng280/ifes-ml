#include "driver/fixed_step.hpp"
#include "driver/heat_control.hpp"
#include "fem/heat_element.hpp"
#include "linalg/moving_boundary.hpp"
#include <numeric>
#include <cmath>

/**
 * @file nested_step.cpp
 * @brief 固定网格热→力嵌套非线性耦合求解器（CPU 与 CUDA 共用驱动逻辑，含线搜索与 GAMG 预条件器复用）。
 */
namespace softwall {
namespace {
struct WorkVector {
    MPI_Comm comm;
    Vec v;
    explicit WorkVector(Vec layout):comm(PetscObjectComm((PetscObject)layout)) {PetscCallAbort(comm,VecDuplicate(layout,&v));}
    ~WorkVector(){PetscCallAbort(comm,VecDestroy(&v));}
};
struct HostThermalLaw {
    const StepControls& c;
    double capacity(double t) const { return c.heat_capacity_at?c.heat_capacity_at(t):c.reference_heat_capacity; }
    double capacity_derivative(double t) const { return c.capacity_derivative?c.capacity_derivative(t):0.; }
    double conductivity(double t) const { return c.conductivity_at?c.conductivity_at(t):c.conductivity; }
    double conductivity_derivative(double t) const { return c.conductivity_derivative?c.conductivity_derivative(t):0.; }
};
}
StepResult FixedGridStep::advance_nested(Vec initial_t,Vec initial_u,double dt,const StepControls& ctrl,const StepLoads& loads) {
    const double entry=MPI_Wtime();
    StepResult out;
    WorkVector delta(t),before(t),scratch(t),before_u(u);
    PetscCallAbort(comm,VecCopy(initial_t,t));PetscCallAbort(comm,VecCopy(initial_u,u));
    BoundaryRows temperature_rows(t,loads.temperature), displacement_rows(u,loads.displacement);
    auto* moving=loads.moving_temperature;
    const auto interval=loads.boundary_interval;
    if(moving) moving->refresh(u,interval[0],interval[1]);
    auto impose_temperature=[&](Vec v,bool zero) {
        if(moving) moving->apply(v,zero);
        else temperature_rows.apply(v,zero);
    };
    std::unique_ptr<WorkVector> temperature_mask;
#ifdef SOFTWALL_HAS_CUDA
    if(device) {
        PetscCheckAbort(loads.surface_interval && ctrl.mean_dilatation && ctrl.c3d8t_temperature && ctrl.lump_capacity,
                        comm,PETSC_ERR_SUP,"CUDA Hex8 requires full C3D8T, mean dilatation and lumped capacity");
        temperature_mask=std::make_unique<WorkVector>(t);
        temperature_rows.mark(temperature_mask->v);
        displacement_rows.mark(before_u.v);
        const auto& span=*loads.surface_interval;
        if(loads.traction_table) device->configure_grid(loads.traction_frame,*loads.traction_table);
        device->begin(initial_t,initial_u,moving?moving->active_mask():temperature_mask->v,before_u.v,span[0],span[1],loads.analytic);
    } else
#endif
    read_t.gather(initial_t,old_t);
    if(ctrl.measure_balance) displacement_rows.set_step_start(initial_u);
    impose_temperature(t,false);
    if(!evaluate(t,u,dt,false,ctrl)) {points.reject();return out;}
    auto fixed_t=loads.temperature,fixed_u=loads.displacement;
    for(auto& bc:fixed_t) bc.increment=0;
    for(auto& bc:fixed_u) bc.increment=0;
    std::vector<Temperature> power(cells.size(),Temperature{});
    PetscInt global;
    PetscCallAbort(comm,VecGetSize(t,&global));
    double count=double(fixed_t.size());PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,&count,1,MPI_DOUBLE,MPI_SUM,comm));
    double free_count=global-count;
    if(moving) { free_count=moving->free_count();fixed_t=moving->cpu_rows(); }
    double reference_norm=-1;
    std::array<double,5> energy{}; // stored increment, surface input, plastic input, film loss, boundary outflow
    auto assemble_heat=[&](bool tangent) {
        energy={};
#ifdef SOFTWALL_HAS_CUDA
        if(device) {
            const auto& span=*loads.surface_interval;
            device->heat(t,dt,span[0],span[1],tangent,energy,ThermalSurface{!moving,loads.film,loads.ambient});
        } else
#endif
        {
        read_t.gather(t,local_t);
        thermal.update(32,tangent,[&](const Cell& cell,Temperature& rhs,ConductivityMatrix* matrix) {
            const size_t e=&cell-cells.data();
            const auto geometry=(ctrl.mean_dilatation && mixed.size()==cells.size())
                ? mixed[e].current_rule(reference[e])
                : volume_rule(current[e]);
            if(matrix) *matrix={};
            const auto ext=loads.heat_load(cell,current[e]);
            const auto film=loads.film_load?loads.film_load(cell,current[e],local_t[e]):Temperature{};
            const auto film_diag=loads.nodal_film_coefficient?loads.nodal_film_coefficient(cell,current[e]):Temperature{};
            heat_element(geometry,reference[e],local_t[e],old_t[e],vertex_weights[e],power[e],
                         ext,film,film_diag,dt,ctrl.lump_capacity,HostThermalLaw{ctrl},rhs,matrix,energy);
        });
        }
        double moving_reaction=0;
        if(moving) {
            if(tangent) moving_reaction=moving->global_reaction(thermal.rhs());
        } else energy[4]=temperature_rows.sum(thermal.rhs());
        impose_temperature(thermal.rhs(),true);
        PetscCallAbort(comm,VecNorm(thermal.rhs(),NORM_2,&out.heat_residual));
        if(tangent) PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,energy.data(),5,MPI_DOUBLE,MPI_SUM,comm));
        if(moving) energy[4]=moving_reaction;
    };
    auto check_heat=[&]()->bool {
        assemble_heat(true);
        if(reference_norm<0) reference_norm=out.heat_residual;
        out.heat_target=std::max(1e-8,ctrl.heat_residual_limit*reference_norm);
        if(!heat) heat=std::make_unique<ThermalSolve>(thermal.matrix(),cuda_backend);
        heat->prepare(thermal.matrix(),thermal.rhs(),fixed_t);
        if(!out.first_solve_delay) out.first_solve_delay=MPI_Wtime()-entry;
        const double solve_begin=ctrl.profile?MPI_Wtime():0;
        const auto reason=heat->solve(delta.v);
        if(ctrl.profile) {
            out.profile.thermal_krylov+=MPI_Wtime()-solve_begin;
            ++out.profile.thermal_solves;
        }
        if(reason<=0) return false;
        PetscCallAbort(comm,MatMult(heat->matrix(),delta.v,scratch.v));
        PetscCallAbort(comm,VecAXPY(scratch.v,-1,heat->rhs()));
        double defect;
        PetscCallAbort(comm,VecNorm(scratch.v,NORM_2,&defect));
        if(!(defect<=std::max(1e-12,1e-9*out.heat_residual))) return false;
        PetscCallAbort(comm,VecNorm(delta.v,NORM_INFINITY,&out.correction));
        PetscCallAbort(comm,VecWAXPY(scratch.v,-1.,initial_t,t));
        impose_temperature(scratch.v,true);
        PetscCallAbort(comm,VecNorm(scratch.v,NORM_INFINITY,&out.temperature_change));
        const double input=energy[1]+energy[2];
        out.heat_balance=energy[0]-dt*(input-energy[3]-energy[4]);
        const double error=32*std::numeric_limits<double>::epsilon()*(std::abs(energy[0])+dt*(std::abs(input)+std::abs(energy[3])+std::abs(energy[4])));
        HeatCheck check{out.heat_residual,out.heat_target,out.correction,out.temperature_change,dt,out.heat_balance,error,free_count,ctrl.heat_residual_limit};
        Vec mask=temperature_mask?(moving?moving->active_mask():temperature_mask->v):nullptr;
        out.heat_status=check.status(heat->matrix(),t,heat->rhs(),fixed_t,mask);
        return true;
    };
    auto thermal_block=[&](bool use_review)->bool {
        for(int it=0;;++it) {
            if(it==0 && use_review) {
                if(ctrl.profile) ++out.profile.thermal_reviews_reused;
            } else if(!check_heat()) return false;
            if(out.heat_status) return true;
            if(it==ctrl.max_newton) return false;
            const double prior=out.heat_residual;
            PetscCallAbort(comm,VecCopy(t,before.v));
            bool decreased=false;
            for(int line=0;line<14;++line) {
                PetscCallAbort(comm,VecWAXPY(t,std::ldexp(1.,-line),delta.v,before.v));
                PetscCallAbort(comm,VecWAXPY(scratch.v,-1.,before.v,t));
                double change;PetscCallAbort(comm,VecNorm(scratch.v,NORM_INFINITY,&change));
                assemble_heat(false);
                if(change>0 && out.heat_residual<prior*(1-8*std::numeric_limits<double>::epsilon())) {decreased=true;break;}
            }
            if(!decreased) return false;
            ++out.thermal_updates;
        }
    };
    double support_work=0;
    auto material_at=[&](bool tangent) {
        const double start=ctrl.profile?MPI_Wtime():0;
        const bool ok=evaluate(t,u,dt,tangent,ctrl);
        if(ctrl.profile) (tangent?out.profile.material_tangent:out.profile.material_residual)+=MPI_Wtime()-start;
        return ok;
    };
    auto forces=[&](bool tangent) {
        auto& p=out.profile;
        if(ctrl.profile) ++(tangent?p.tangents:p.residuals);
        force_system(tangent,loads,ctrl.profile?(tangent?&p.stiffness:&p.residual):nullptr);
    };
    WorkVector linear_residual(u);
    auto gamg_setups=[&]() {
        PetscLogEvent event;
        PetscEventPerfInfo info;
        PetscCallAbort(comm,PetscLogEventGetId("PCSetUp_GAMG+",&event));
        PetscCallAbort(comm,PetscLogEventGetPerfInfo(0,event,&info));
        return info.count;
    };
    auto mechanical_block=[&]()->bool {
        displacement_rows.apply(u,false);
        auto free_force_norm=[&]() {
            if(ctrl.measure_balance) support_work=displacement_rows.support_work(mechanical.rhs());
            displacement_rows.apply(mechanical.rhs(),true);
            double norm;PetscCallAbort(comm,VecNorm(mechanical.rhs(),NORM_2,&norm));
            return norm;
        };
        if(!material_at(false)) return false;
        forces(false);
        out.force_residual=free_force_norm();
        const double target=std::max(1e-8,ctrl.force_residual_limit*out.force_residual);
        for(int it=0;;++it) {
            if(out.force_residual<=target) return true;
            if(it>=ctrl.max_newton || !material_at(true)) return false;
            forces(true);
            double stamp=ctrl.profile?MPI_Wtime():0;
            if(cuda_backend) displacement_rows.apply(mechanical.rhs(),true);
            else constrain(mechanical.matrix(),mechanical.rhs(),fixed_u);
            if(!out.mechanical_updates) attach_rigid_modes(mechanical.matrix(),nodes,fixed_u);
            PetscCallAbort(comm,KSPSetOperators(mechanics,mechanical.matrix(),mechanical.matrix()));
            if(ctrl.profile) out.profile.bc+=MPI_Wtime()-stamp;
            PetscObjectState pattern;
            PetscCallAbort(comm,MatGetNonzeroState(mechanical.matrix(),&pattern));
            constexpr int max_pc_solves=64;
            const auto equation=++mechanical_equations;
            auto setup=mechanical_pc_solves==0 ? MechanicalSetup::initial :
                pattern!=mechanical_pattern ? MechanicalSetup::layout :
                mechanical_pc_solves==max_pc_solves ? MechanicalSetup::limit : MechanicalSetup::reuse;
            double rtol,atol,norm_rhs;
            PetscCallAbort(comm,KSPGetTolerances(mechanics,&rtol,&atol,nullptr,nullptr));
            PetscCallAbort(comm,VecNorm(mechanical.rhs(),NORM_2,&norm_rhs));
            const double bound=std::max(atol,rtol*norm_rhs);
            for(;;) {
                const bool reuse=setup==MechanicalSetup::reuse;
                if(!reuse) {
                    mechanical_pc_solves=0;
                    mechanical_pattern=pattern;
                }
                PetscCallAbort(comm,KSPSetReusePreconditioner(mechanics,reuse?PETSC_TRUE:PETSC_FALSE));
                const int previous=ctrl.audit_gamg?gamg_setups():0;
                stamp=MPI_Wtime();
                PetscCallAbort(comm,KSPSetUp(mechanics));
                const double elapsed=MPI_Wtime()-stamp;
                if(ctrl.profile) out.profile.setup+=elapsed;
                if(ctrl.audit_gamg) {
                    PC pc;PetscInt levels;Mat prolongation;
                    PetscCallAbort(comm,KSPGetPC(mechanics,&pc));PetscCallAbort(comm,PCMGGetLevels(pc,&levels));
                    PetscCheckAbort(levels>1,comm,PETSC_ERR_SUP,"GAMG interpolation audit requires multiple levels");
                    PetscCallAbort(comm,PCMGGetInterpolation(pc,levels-1,&prolongation));
                    PetscObjectId id;PetscCallAbort(comm,PetscObjectGetId((PetscObject)prolongation,&id));
                    if(previous==gamg_setups()) {++out.profile.unchanged;out.profile.unchanged_time+=elapsed;}
                    else if(id!=interpolation_id) {++out.profile.builds;out.profile.build_time+=elapsed;}
                    else {++out.profile.refreshes;out.profile.refresh_time+=elapsed;}
                    interpolation_id=id;
                }
#ifdef SOFTWALL_HAS_CUDA
                if(mixed_gamg) PetscCallAbort(comm,mixed_gamg->begin_solve(mechanics,!reuse));
#endif
                stamp=MPI_Wtime();
                PetscCallAbort(comm,KSPSolve(mechanics,mechanical.rhs(),du));
                const double solve_seconds=MPI_Wtime()-stamp;
#ifdef SOFTWALL_HAS_CUDA
                if(mixed_gamg) PetscCallAbort(comm,mixed_gamg->end_solve(mechanics));
#endif
                ++mechanical_pc_solves;
                PetscInt iterations;
                PetscCallAbort(comm,KSPGetIterationNumber(mechanics,&iterations));
                if(ctrl.profile) {
                    out.profile.krylov+=solve_seconds;
                    out.profile.ksp_iterations+=iterations;
                }
                KSPConvergedReason reason;
                PetscCallAbort(comm,KSPGetConvergedReason(mechanics,&reason));
                PetscCallAbort(comm,MatMult(mechanical.matrix(),du,linear_residual.v));
                PetscCallAbort(comm,VecAXPY(linear_residual.v,-1,mechanical.rhs()));
                double norm_res;
                PetscCallAbort(comm,VecNorm(linear_residual.v,NORM_2,&norm_res));
                if(ctrl.audit_gamg || !reuse)
                    out.mechanical_linear.push_back({equation,mechanical_pc_solves,int(iterations),setup,reason,elapsed,solve_seconds,norm_res,bound});
                if(reason>0 && norm_res<=bound) {
                    if(bound>0) out.profile.max_linear_ratio=std::max(out.profile.max_linear_ratio,norm_res/bound);
                    break;
                }
                if(!reuse) return false;
                setup=MechanicalSetup::retry;
            }
            PetscCallAbort(comm,VecCopy(u,before_u.v));
            bool decreased=false;
            for(int line=0;line<16;++line) {
                PetscCallAbort(comm,VecWAXPY(u,std::ldexp(1.,-line),du,before_u.v));
                if(!material_at(false)) continue;
                forces(false);
                const double trial=free_force_norm();
                if(trial<out.force_residual) {
                    // u, point trials and the constrained force vector now describe the same accepted line.
                    // The enclosing block fixes t, loads and committed history throughout this Newton solve.
                    out.force_residual=trial;
                    ++out.profile.reused_residuals;
                    decreased=true;break;
                }
            }
            if(!decreased) return false;
            ++out.mechanical_updates;
        }
    };
    for(int outer=0;outer<ctrl.max_iterations;++outer) {
        ++out.iterations;
        const int ht=out.thermal_updates,me=out.mechanical_updates;
        double stamp=ctrl.profile?MPI_Wtime():0;
        // Only a completed heat review can continue to the next outer iteration.
        // Its correction and checks still match the current geometry, sources and temperature mask.
        const bool heat_ok=thermal_block(outer!=0);
        if(ctrl.profile) out.profile.heat+=MPI_Wtime()-stamp;
        const bool solved=heat_ok && mechanical_block();
        out.block_updates.push_back({out.thermal_updates-ht,out.mechanical_updates-me});
        if(!solved) break;
        bool boundary_changed=false;
        if(moving) {
            boundary_changed=moving->refresh(u,interval[0],interval[1],true);
            fixed_t=moving->cpu_rows();
            free_count=moving->free_count();
            impose_temperature(t,false);
#ifdef SOFTWALL_HAS_CUDA
            if(device) device->set_temperature_mask(moving->active_mask());
#endif
        }
#ifdef SOFTWALL_HAS_CUDA
        if(device) {if(ctrl.plastic_heat) device->update_heat(dt);}
        else
#endif
        for(size_t e=0;e<cells.size();++e) for(int q=0;q<8;++q) power[e][q]=ctrl.plastic_heat?points.responses()[8*e+q].heat/dt:0.;
        stamp=ctrl.profile?MPI_Wtime():0;
        const bool checked=check_heat();
        if(ctrl.profile) out.profile.heat+=MPI_Wtime()-stamp;
        if(!checked) break;
        if(!out.heat_status || boundary_changed) continue;
        if(out.temperature_change>ctrl.max_temperature_change*(1+1e-10)) break;
        if(ctrl.measure_balance) {
            double work[3]{0,0,support_work};
#ifdef SOFTWALL_HAS_CUDA
            if(device) {
                const auto& span=*loads.surface_interval;
                const auto values=device->work(span[0],span[1]);
                work[0]=values[0];work[1]=values[1];
            } else
#endif
            {
            std::vector<std::array<double,24>> old_u;
            read_u.gather(initial_u,old_u);
            for(size_t e=0;e<cells.size();++e) {
                Corners internal{};
                if(!mixed.empty()) mixed[e].assemble(reference[e],inputs.data()+8*e,points.responses().data()+8*e,nullptr,internal,nullptr);
                else internal=reference_internal_force(reference[e],points.responses().data()+8*e);
                const auto external=loads.force_load(cells[e],current[e]);
                for(int a=0;a<8;++a) for(int j=0;j<3;++j) {
                    const double increment=local_u[e][3*a+j]-old_u[e][3*a+j];
                    work[0]+=internal[a][j]*increment;work[1]+=external[a][j]*increment;
                }
            }
            }
            PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,work,3,MPI_DOUBLE,MPI_SUM,comm));
            out.balance={work[0],work[1],work[2],energy[0],dt*energy[2],dt*(energy[1]-energy[3]),-dt*energy[4]};
        }
        PetscCallAbort(comm,VecCopy(t,initial_t));PetscCallAbort(comm,VecCopy(u,initial_u));
#ifdef SOFTWALL_HAS_CUDA
        if(device) device->accept();
        else
#endif
        points.accept();
        out.accepted=true;return out;
    }
    points.reject();return out;
}
}

