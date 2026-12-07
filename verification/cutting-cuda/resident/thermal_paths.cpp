#include "app/analytic_surface.hpp"
#include "physics/legacy_af_thermal.hpp"
#include "execution/backend.hpp"
#include "execution/device_grid.hpp"
#include "fem/heat_element.hpp"
#include "linalg/cuda_jacobi.hpp"
#include "linalg/moving_boundary.hpp"
#include "linalg/thermal_solve.hpp"
#include <cuda_runtime.h>
#include <Eigen/LU>
#include <numeric>

using namespace softwall;
namespace {
using Dense=Eigen::MatrixXd;
using Field=Eigen::VectorXd;
Field read(Vec v) {
    PetscInt n;const double* p;
    PetscCallAbort(PETSC_COMM_SELF,VecGetLocalSize(v,&n));
    PetscCallAbort(PETSC_COMM_SELF,VecGetArrayRead(v,&p));
    Field x=Eigen::Map<const Field>(p,n);
    PetscCallAbort(PETSC_COMM_SELF,VecRestoreArrayRead(v,&p));
    return x;
}
void write(Vec v,const Field& x) {
    double* p;
    PetscCallAbort(PETSC_COMM_SELF,VecGetArrayWrite(v,&p));
    std::copy_n(x.data(),x.size(),p);
    PetscCallAbort(PETSC_COMM_SELF,VecRestoreArrayWrite(v,&p));
}
PetscErrorCode verify(MPI_Comm comm,const char* directory) {
    MovingTemperature law(directory);
    const auto d=law.cell_size();
    const double dt=d[1]/law.speed();
    const auto start=law.frame(0,0);
    PetscCheck(start.sine==0 && start.cosine==1,comm,PETSC_ERR_USER_INPUT,"case 01 footprint angle");
    const double width=(start.ny-1)*start.dy;
    const int strips=4+int(std::ceil(width/d[1]));
    const int n=4*(strips+1);
    std::vector<Point> nodes(n);
    std::vector<SurfaceNode> surface;
    std::vector<Cell> cells(strips);
    std::vector<DeviceGrid::Rule> rules;
    std::vector<Temperature> vertex(strips);
    std::vector<std::array<int,8>> nearest(strips);
    const auto hot=std::max_element(law.data().begin(),law.data().end())-law.data().begin();
    const double hot_x=start.origin_x+start.x0+(hot%start.nx)*start.dx-start.source_x;
    for(int j=0;j<=strips;++j) for(int z=0;z<2;++z) for(int x=0;x<2;++x) {
        const int row=4*j+2*z+x;
        nodes[row]={d[0]*(std::round(hot_x/d[0])+x-1),
                    d[1]*(std::floor((start.origin_y+start.y0)/d[1])+j),
                    d[2]*(z-1)};
        if(z) surface.push_back({row,nodes[row]});
    }
    for(int j=0;j<strips;++j) {
        auto& c=cells[j];
        for(int a=0;a<8;++a) {
            int row=4*(j+(a>>1&1))+2*(a>>2)+(a&1);
            c.x[a]=nodes[row];c.corner[a].count=1;c.corner[a].node[0]=row;nearest[j][a]=a;
        }
        rules.push_back(volume_rule(c.x));
        auto v=volume_rule(c.x,1.);
        for(int a=0;a<8;++a) vertex[j][a]=v[a].weight;
    }
    CooSystem<1> heat(comm,cells,n);
    CooSystem<3> mechanics(comm,cells,n);
    NodalRead<1> rt(heat.rhs(),cells);NodalRead<3> ru(mechanics.rhs(),cells);
    DeviceGrid grid(comm,cells,rules,vertex,nearest,rt,ru,heat,mechanics,law.reference());
    MovingBoundary bc(heat.rhs(),surface,{},law);
    Vec t,u,fixed_u,old,action,probe,delta;
    for(auto v:{&t,&old,&action,&probe,&delta}) PetscCall(VecDuplicate(heat.rhs(),v));
    PetscCall(VecDuplicate(mechanics.rhs(),&u));PetscCall(VecDuplicate(u,&fixed_u));PetscCall(VecSet(fixed_u,0));
    constexpr double translation=0.0012;
    Field shift=Field::Zero(3*n);
    for(int a=0;a<n;++a) shift[3*a+1]=translation;
    write(u,shift);
    Field x=Field::NullaryExpr(n,[](Eigen::Index i){return std::sin(.37*i);});
    write(probe,x);
    PetscCall(VecSet(t,law.reference()));
    ThermalSolve solve(heat.matrix(),true);
    std::vector<int> prior(n),released,added;
    double total_action=0,total_rhs=0,total_solution=0,max_offdiag=0,release_change=0;
    ThermalSurface policy{false,law.convection(),law.reference()};
    for(int step=1;step<=2;++step) {
        const double begin=(step-1)*dt,end=step*dt;
        Field previous=read(t);
        PetscCall(VecCopy(t,old));
        bc.refresh(u,begin,end,step>1);
        grid.begin(t,u,bc.active_mask(),fixed_u,begin,end);
        bc.apply(t,false);
        const auto mask=read(bc.active_mask()), prescribed=read(t);
        const auto frame=law.frame(begin,end);
        std::vector<int> active(n);
        for(const auto& node:surface) {
            Point p=node.position;p[1]+=translation;
            double value;
            const bool covered=frame.sample(p,law.data().data(),value);
            PetscCheck(mask[node.local]==double(covered) && (!covered || std::abs(prescribed[node.local]-value)<1e-9),
                       comm,PETSC_ERR_PLIB,"Device footprint/value mismatch at row %d",int(node.local));
            active[node.local]=covered;
            if(step==2 && prior[node.local] && !covered) released.push_back(node.local);
            if(step==2 && !prior[node.local] && covered) added.push_back(node.local);
        }
        PetscCheck(grid.evaluate(t,u,dt,false),comm,PETSC_ERR_PLIB,"Invalid translated geometry");
        Field gpu_t=read(t);
        for(int it=0;;++it) {
            PetscCheck(it<18,comm,PETSC_ERR_NOT_CONVERGED,"Temperature strip Newton");
            std::array<double,5> balance{};
            grid.heat(t,dt,begin,end,true,balance,policy);
            bc.apply(heat.rhs(),true);
            solve.prepare(heat.matrix(),heat.rhs(),{});
            PetscCheck(solve.solve(delta)>0,comm,PETSC_ERR_NOT_CONVERGED,"Temperature correction");
            Dense a=Dense::Zero(n,n);Field b=Field::Zero(n);
            for(int e=0;e<strips;++e) {
                const auto& c=cells[e];
                Corners current=c.x;
                Temperature local{},prev{},ext{},film{},h{},power{},r{};
                ConductivityMatrix k{};std::array<double,5> energy{};
                for(int j=0;j<8;++j) {
                    current[j][1]+=translation;
                    auto row=c.corner[j].node[0];local[j]=gpu_t[row];prev[j]=previous[row];
                }
                for(int j=4;j<8;++j) {h[j]=policy.film*nodal_area(current,j);film[j]=h[j]*(policy.ambient-local[j]);}
                heat_element(volume_rule(current),rules[e],local,prev,vertex[e],power,ext,film,h,dt,true,legacy_af::ThermalLaw{},r,&k,energy);
                for(int i=0;i<8;++i) {
                    int row=c.corner[i].node[0];b[row]+=r[i];
                    for(int j=0;j<8;++j) a(row,c.corner[j].node[0])+=k[i][j];
                }
            }
            for(int row=0;row<n;++row) if(active[row]) {
                a.row(row).setZero();a.col(row).setZero();a(row,row)=1;b[row]=0;
            }
            PetscCall(MatMult(heat.matrix(),probe,action));
            total_action=std::max(total_action,(read(action)-a*x).lpNorm<Eigen::Infinity>());
            total_rhs=std::max(total_rhs,(read(heat.rhs())-b).lpNorm<Eigen::Infinity>());
            Field correction=read(delta);
            total_solution=std::max(total_solution,(correction-a.partialPivLu().solve(b)).lpNorm<Eigen::Infinity>());
            for(auto row:released) {
                PetscInt count;const PetscInt* cols;const double* values;
                PetscCall(MatGetRow(heat.matrix(),row,&count,&cols,&values));
                for(int j=0;j<count;++j) if(cols[j]!=row) max_offdiag=std::max(max_offdiag,std::abs(values[j]));
                PetscCall(MatRestoreRow(heat.matrix(),row,&count,&cols,&values));
            }
            gpu_t+=correction;write(t,gpu_t);
            if(correction.lpNorm<Eigen::Infinity>()<1e-9) break;
        }
        for(auto row:released) release_change=std::max(release_change,std::abs(gpu_t[row]-previous[row]));
        prior=std::move(active);
    }
    PetscCall(PetscPrintf(comm,"MOVING strips=%d dt=%.12g released=%zu added=%zu offdiag=%.12g released_change=%.12g Ax=%.12g RHS=%.12g correction=%.12g\n",
             strips,dt,released.size(),added.size(),max_offdiag,release_change,total_action,total_rhs,total_solution));
    PetscCheck(!released.empty() && !added.empty() && max_offdiag>0 && release_change>1e-9 &&
               total_action<1e-9 && total_rhs<1e-8 && total_solution<1e-7,comm,PETSC_ERR_PLIB,"Moving temperature release mismatch");
    // Isolate feedback from a plastically loading JC03 state. A paired zero-source assembly cancels all surface terms.
    jc03::Material model(law.reference());
    auto initial=model.initial();
    jc03::Input in{jc03::Matrix::Identity(),law.reference(),law.reference(),dt};
    in.F(0,0)=1.025;
    jc03::History trial;
    auto response=model.evaluate(initial,in,trial);
    PetscCheck(response.delta_peeq>0 && response.heat>0,comm,PETSC_ERR_PLIB,"JC03 must dissipate plastic work");
    std::vector<jc03::Response> points(8*strips,response);
    jc03::Response* resident;
    PetscCheck(cudaMalloc(&resident,points.size()*sizeof(response))==cudaSuccess,comm,PETSC_ERR_GPU,"Feedback sample allocation");
    PetscCheck(cudaMemcpy(resident,points.data(),points.size()*sizeof(response),cudaMemcpyHostToDevice)==cudaSuccess,comm,PETSC_ERR_GPU,"Feedback sample upload");
    std::array<double,5> before{},after{};
    grid.heat(t,dt,dt,2*dt,true,before,policy);
    auto residual=read(heat.rhs());
    grid.update_heat(resident,dt);
    grid.heat(t,dt,dt,2*dt,true,after,policy);
    Field expected=Field::Zero(n);
    for(int e=0;e<strips;++e) for(const auto& p:rules[e]) for(int a=0;a<8;++a)
        expected[cells[e].corner[a].node[0]]+=p.shape[a]*p.weight*response.heat/dt;
    const auto nodal=(read(heat.rhs())-residual-expected).norm()/expected.norm();
    const auto energy=std::abs(dt*(after[2]-before[2])-dt*expected.sum())/(dt*expected.sum());
    PetscCall(PetscPrintf(comm,"PLASTIC_FEEDBACK beta=0.9 delta_peeq=%.12g heat=%.12g integrated=%.12g energy_rel=%.12g nodal_rel=%.12g\n",
                 response.delta_peeq,response.heat,dt*after[2],energy,nodal));
    PetscCheck(nodal<1e-11 && energy<1e-12,comm,PETSC_ERR_PLIB,"Device plastic source feedback mismatch");
    PetscCheck(cudaFree(resident)==cudaSuccess,comm,PETSC_ERR_GPU,"Feedback sample release");
    for(auto v:{&t,&old,&action,&probe,&delta,&u,&fixed_u}) PetscCall(VecDestroy(v));
    return PETSC_SUCCESS;
}
}
int main(int argc,char** argv) {
    PetscCall(PetscInitialize(&argc,&argv,nullptr,nullptr));
    softwall::cuda_backend=true;
    PetscCall(r19::register_cuda_jacobi());
    char dir[PETSC_MAX_PATH_LEN]{};
    PetscCall(PetscOptionsGetString(nullptr,nullptr,"-temperature_input",dir,sizeof(dir),nullptr));
    PetscCallAbort(PETSC_COMM_WORLD,verify(PETSC_COMM_WORLD,dir));
    return PetscFinalize();
}
