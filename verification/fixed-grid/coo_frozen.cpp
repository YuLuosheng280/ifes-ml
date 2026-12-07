#include "app/cutting_loads.hpp"
#include "io/checkpoint.hpp"
#include "mesh/fixed_forest.hpp"
#include <numeric>
#include <map>
using namespace softwall;
namespace {
using Vector=ElementSystem<3>::Vector;
using Matrix=ElementSystem<3>::Matrix;

// Scalar (row,column) reduction used by the previous assembler, fed the identical element arrays.
template<class Kernel>
PetscErrorCode compare(MPI_Comm comm,CooSystem<3>& system,Kernel kernel,const char* name) {
    std::map<std::pair<PetscInt,PetscInt>,double> scalar;
    Vec old_rhs;PetscCall(VecDuplicate(system.rhs(),&old_rhs));PetscCall(VecSet(old_rhs,0));
    system.update(32,true,[&](const Cell& c,Vector& f,Matrix* k){
        kernel(c,f,*k);
        for(int a=0;a<8;++a) for(int i=0;i<3;++i) for(int m=0;m<c.corner[a].count;++m) {
            const auto& h=c.corner[a];
            const PetscInt row=(PetscInt)(3*h.node[m]+i);
            PetscCallAbort(comm,VecSetValue(old_rhs,row,h.weight()*f[3*a+i],ADD_VALUES));
            for(int b=0;b<8;++b) for(int j=0;j<3;++j) for(int n=0;n<c.corner[b].count;++n) {
                const auto& g=c.corner[b];
                scalar[{row,(PetscInt)(3*g.node[n]+j)}]+=h.weight()*(*k)[3*a+i][3*b+j]*g.weight();
            }
        }
    });
    PetscCall(VecAssemblyBegin(old_rhs));PetscCall(VecAssemblyEnd(old_rhs));
    std::vector<PetscInt> rows,cols;std::vector<PetscScalar> values;
    for(const auto& [pair,v]:scalar) {rows.push_back(pair.first);cols.push_back(pair.second);values.push_back(v);}
    PetscInt size,local;PetscCall(VecGetSize(old_rhs,&size));PetscCall(VecGetLocalSize(old_rhs,&local));
    Mat reference;PetscCall(MatCreate(comm,&reference));PetscCall(MatSetSizes(reference,local,local,size,size));
    PetscCall(MatSetType(reference,MATAIJ));PetscCall(MatSetBlockSize(reference,3));
    PetscCall(MatSetPreallocationCOO(reference,(PetscCount)values.size(),rows.data(),cols.data()));
    PetscCall(MatSetValuesCOO(reference,values.data(),INSERT_VALUES));
    PetscReal K,b,dK,db;PetscCall(MatNorm(reference,NORM_FROBENIUS,&K));PetscCall(VecNorm(old_rhs,NORM_2,&b));
    PetscCall(MatAXPY(reference,-1.,system.matrix(),DIFFERENT_NONZERO_PATTERN));
    PetscCall(VecAXPY(old_rhs,-1.,system.rhs()));
    PetscCall(MatNorm(reference,NORM_FROBENIUS,&dK));PetscCall(VecNorm(old_rhs,NORM_2,&db));
    PetscCall(PetscPrintf(comm,"MAPPING_CHECK state=%s K=%.12g b=%.12g delta_K_F=%.12g delta_b_2=%.12g\n",name,K,b,dK,db));
    PetscCheck(K>0 && b>0 && dK<=64*PETSC_MACHINE_EPSILON*K && db<=64*PETSC_MACHINE_EPSILON*b,comm,PETSC_ERR_PLIB,"Frozen assembly mismatch");
    PetscCall(MatDestroy(&reference));PetscCall(VecDestroy(&old_rhs));return PETSC_SUCCESS;
}
PetscErrorCode run(MPI_Comm comm) {
    char mesh_file[PETSC_MAX_PATH_LEN]{},checkpoint[PETSC_MAX_PATH_LEN]{};
    PetscCall(PetscOptionsGetString(nullptr,nullptr,"-mesh",mesh_file,sizeof(mesh_file),nullptr));
    PetscCall(PetscOptionsGetString(nullptr,nullptr,"-checkpoint",checkpoint,sizeof(checkpoint),nullptr));
    FixedForest mesh(comm,mesh_file);
    CooSystem<3> system(comm,mesh.cells,(PetscInt)mesh.nodes.size());
    Vec u,t;PetscCall(VecDuplicate(system.rhs(),&u));PetscCall(VecCreateMPI(comm,(PetscInt)mesh.nodes.size(),PETSC_DETERMINE,&t));
    constexpr double dt_max=5e-7;
    constexpr char mesh_id[]="load7-69bfec58-legacy_af";
    std::vector<jc03::History> state;
    const auto step=load_checkpoint(checkpoint,mesh_id,t,u,mesh.cells,state);
    StepLoads loads;configure_analytic_loads(loads,step.time,step.time+dt_max);
    std::vector<std::array<double,24>> displacements;
    std::vector<Temperature> temperatures;
    NodalRead<3>(u,mesh.cells).gather(u,displacements);
    NodalRead<1>(t,mesh.cells).gather(t,temperatures);
    LegacyAF material(20);
    auto frozen=[&](const Cell& c,Vector& f,Matrix& K) {
        const size_t e=&c-mesh.cells.data();
        Corners disp{},current=c.x;
        for(int a=0;a<8;++a) for(int i=0;i<3;++i) {
            disp[a][i]=displacements[e][3*a+i];
            current[a][i]+=disp[a][i];
        }
        const auto rule=volume_rule(c.x);
        const MeanDilatation mixed(rule,deformation_gradients(rule,disp));
        const auto& temp=temperatures[e];
        const double mean=std::accumulate(temp.begin(),temp.end(),0.)/8;
        jc03::Input inputs[8];jc03::Response response[8];jc03::Tangent D[8];
        for(int q=0;q<8;++q) {
            // This benchmark consists of axis-aligned octants in binary vertex order.
            inputs[q]={mixed.projected[q],temp[q],mean,dt_max};
            jc03::History trial;
            response[q]=material.evaluate(state[8*e+q],inputs[q],trial,&D[q]);
        }
        K={};Corners internal{};
        mixed.assemble(rule,inputs,response,D,internal,&K);
        const auto external=loads.force_load(c,current);loads.traction_tangent(c,current,K);
        for(int a=0;a<8;++a) for(int i=0;i<3;++i) f[3*a+i]=external[a][i]-internal[a][i];
    };
    PetscCall(compare(comm,system,frozen,"accepted_9.5us_next_load"));
    PetscCall(VecDestroy(&t));PetscCall(VecDestroy(&u));

    // The same graph owner acquires a different numbering and a two-master constraint.
    int rank;PetscCallMPI(MPI_Comm_rank(comm,&rank));
    std::vector<Cell> cells(1);
    for(int a=0;a<8;++a) {auto& c=cells[0].corner[a];c.count=1;c.node[0]=8*rank+a;}
    CooSystem<3> changed(comm,cells,8);
    auto test=[](const Cell&,Vector& f,Matrix& k){
        for(int i=0;i<24;++i) {f[i]=i+2.;for(int j=0;j<24;++j) k[i][j]=1.+24*i+j;}
    };
    PetscCall(compare(comm,changed,test,"unconstrained"));
    std::swap(cells[0].corner[0].node[0],cells[0].corner[2].node[0]);
    auto& constraint=cells[0].corner[7];constraint.count=2;
    constraint.node[0]=8*rank+3;constraint.node[1]=8*rank+5;
    changed.rebuild_layout(8);
    PetscCall(compare(comm,changed,test,"renumbered_two_masters"));
    return PETSC_SUCCESS;
}
}
int main(int argc,char** argv) {
    PetscCall(PetscInitialize(&argc,&argv,nullptr,nullptr));sc_init(PETSC_COMM_WORLD,0,0,nullptr,SC_LP_ERROR);p4est_init(nullptr,SC_LP_ERROR);
    PetscCallAbort(PETSC_COMM_WORLD,run(PETSC_COMM_WORLD));sc_finalize();return PetscFinalize();
}

