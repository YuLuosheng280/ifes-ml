#include "linalg/boundary.hpp"
#include "linalg/coo.hpp"
#include <p8est_extended.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>

using namespace softwall;
namespace {
MPI_Comm comm=MPI_COMM_NULL;
int rank_id,rank_count;
bool passed=true;
void measure(double& maximum,double difference) {
    maximum=std::isfinite(difference) ? std::max(maximum,std::abs(difference)) : INFINITY;
}
void check(const char* label,double error,double limit) {
    double global;
    if (!std::isfinite(error)) error=INFINITY;
    MPI_Allreduce(&error,&global,1,MPI_DOUBLE,MPI_MAX,comm);
    if (!rank_id) std::cout<<label<<" error="<<std::setprecision(14)<<global<<" limit="<<limit<<"\n";
    passed=passed && global<=limit;
}
int refine_corner(p8est_t*,p4est_topidx_t,p8est_quadrant_t* q) {
    return q->level==1 && q->x==0 && q->y==0 && q->z==0;
}
int find_node(const std::vector<Point>& x,const Point& location) {
    const auto it=std::find(x.begin(),x.end(),location);
    return it==x.end() ? -1 : static_cast<int>(it-x.begin());
}
// Independent geometric interpolation on the seven unrefined octants.
using Weights=std::vector<std::pair<int,double>>;
Weights geometric_weights(const std::vector<Point>& nodes,const Point& x) {
    const int same=find_node(nodes,x);
    if (same>=0) return {{same,1}};
    for(int coarse=1;coarse<8;++coarse) {
        Point base{};
        bool inside=true;
        for(int i=0;i<3;++i) {
            base[i]=.5*((coarse>>i)&1);
            inside=inside && x[i]>=base[i] && x[i]<=base[i]+.5;
        }
        if(!inside) continue;
        Weights w;
        for(int corner=0;corner<8;++corner) {
            double factor=1;
            Point p=base;
            for(int i=0;i<3;++i) {
                const double xi=2*(x[i]-base[i]);
                const bool high=(corner>>i)&1;
                factor*=high ? xi : 1-xi;
                p[i]+=high ? .5 : 0.;
            }
            if(factor) {
                const int id=find_node(nodes,p);
                if(id<0) throw std::logic_error("Missing coarse master");
                w.emplace_back(id,factor);
            }
        }
        return w;
    }
    throw std::logic_error("Unclassified fixture vertex");
}

std::vector<double> solve_dense(std::vector<double> a,std::vector<double> b) {
    const size_t n=b.size();
    for(size_t k=0;k<n;++k) {
        size_t pivot=k;
        for(size_t i=k+1;i<n;++i)
            if(std::abs(a[i*n+k])>std::abs(a[pivot*n+k])) pivot=i;
        if(a[pivot*n+k]==0) throw std::logic_error("Singular dense reference");
        for(size_t j=k;j<n;++j) std::swap(a[k*n+j],a[pivot*n+j]);
        std::swap(b[k],b[pivot]);
        for(size_t i=k+1;i<n;++i) {
            const double factor=a[i*n+k]/a[k*n+k];
            for(size_t j=k+1;j<n;++j) a[i*n+j]-=factor*a[k*n+j];
            b[i]-=factor*b[k];
        }
    }
    for(size_t k=n;k-- >0;) {
        for(size_t j=k+1;j<n;++j) b[k]-=a[k*n+j]*b[j];
        b[k]/=a[k*n+k];
    }
    return b;
}

template<int B>
void verify(const std::vector<Cell>& cells,int owned,const std::vector<Point>& nodes) {
    const int n=static_cast<int>(nodes.size())*B;
    CooSystem<B> system(comm,cells,owned);
    double coefficient=.5,loading=.25;
    auto evaluate=[&](const Cell& cell,auto& rhs,typename ElementSystem<B>::Matrix* k) {
        rhs.fill(0);
        const auto rule=volume_rule(cell.x);
        if constexpr(B==3) {
            // E=10, nu=1/4. The analytic extension has sigma_xx=1.
            if(k) *k=elastic_tangent(rule,{4*coefficient,4*coefficient});
        } else if(k) *k=conductivity_matrix(rule,2*coefficient);
        if(cell.x[1][0]==1) {
            const auto load=face_load(cell.x,1,{B==3 ? loading : 2*loading,0,0});
            for(int a=0;a<8;++a)
                for(int i=0;i<B;++i) rhs[B*a+i]=load[a][i];
        }
    };
    system.update(7,true,evaluate);
    check("first_submission",std::abs(system.submissions()-1),0);
    coefficient=1;
    system.update(7,true,evaluate);
    check("second_submission",std::abs(system.submissions()-2),0);
    loading=1;
    system.update(7,false,evaluate);
    check("residual_only_submissions",std::abs(system.submissions()-2),0);
    const int batches=system.batches();
    std::vector<int> batch_counts(rank_count);
    MPI_Allgather(&batches,1,MPI_INT,batch_counts.data(),1,MPI_INT,comm);
    if(!rank_id) {
        std::cout<<"components="<<B<<" batches_per_rank=";
        for(auto b:batch_counts) std::cout<<" "<<b;
        std::cout<<" submissions_per_rank=1,1,0\n";
    }
    if(rank_count==2) check("unequal_batches",batch_counts[0]==batch_counts[1],0);

    std::vector<double> dense(n*n),rhs(n);
    int remote_rows=0;
    PetscInt start,end,block;
    Mat mat=system.matrix();
    Vec b=system.rhs();
    PetscCallAbort(comm,MatGetOwnershipRange(mat,&start,&end));
    PetscCallAbort(comm,MatGetBlockSize(mat,&block));
    check("layout",std::abs(end-start-B*owned)+std::abs(block-B),0);
    for(const Cell& cell:cells) {
        typename ElementSystem<B>::Vector r;
        typename ElementSystem<B>::Matrix k;
        evaluate(cell,r,&k);
        std::array<Weights,8> w;
        for(int a=0;a<8;++a) w[a]=geometric_weights(nodes,cell.x[a]);
        for(int a=0;a<8;++a) for(auto [m,u]:w[a]) for(int i=0;i<B;++i) {
            const int row=m*B+i;
            if(row<start || row>=end) ++remote_rows;
            rhs[row]+=u*r[a*B+i];
            for(int c=0;c<8;++c) for(auto [l,v]:w[c]) for(int j=0;j<B;++j)
                dense[row*n+B*l+j]+=u*v*k[B*a+i][B*c+j];
        }
    }
    int remote_sum=0;
    MPI_Allreduce(&remote_rows,&remote_sum,1,MPI_INT,MPI_SUM,comm);
    if(rank_count==2) check("off_process_contributions",remote_sum==0,0);
    MPI_Allreduce(MPI_IN_PLACE,dense.data(),n*n,MPI_DOUBLE,MPI_SUM,comm);
    MPI_Allreduce(MPI_IN_PLACE,rhs.data(),n,MPI_DOUBLE,MPI_SUM,comm);
    std::vector<PetscInt> columns(n);
    std::iota(columns.begin(),columns.end(),0);
    auto compare=[&](const char* matrix_name,const char* rhs_name) {
        std::vector<PetscScalar> row(n);
        double error=0,rhs_error=0;
        for(PetscInt i=start;i<end;++i) {
            PetscCallAbort(comm,MatGetValues(mat,1,&i,n,columns.data(),row.data()));
            for(int j=0;j<n;++j) measure(error,row[j]-dense[i*n+j]);
            PetscScalar v;
            PetscCallAbort(comm,VecGetValues(b,1,&i,&v));
            measure(rhs_error,v-rhs[i]);
        }
        check(matrix_name,error,1e-11);
        check(rhs_name,rhs_error,1e-12);
    };
    compare("full_matrix","full_rhs");
    const auto physical_matrix=dense,physical_rhs=rhs;
    std::vector<Prescribed> prescribed;
    std::vector<double> exact(n);
    std::vector<int> fixed;
    for(int i=0;i<n;++i) {
        int component=i%B;
        const Point& x=nodes[i/B];
        if constexpr(B==1) exact[i]=3+x[0];
        else exact[i]=component==0 ? .2+.1*x[0] : -.025*x[component];
        if(x[component]==0) {
            fixed.push_back(i);
            if(i>=start && i<end) prescribed.push_back({i,exact[i]});
        }
    }
    for(int i=0;i<n;++i)
        for(int j:fixed) rhs[i]-=dense[i*n+j]*exact[j];
    for(int i:fixed) {
        for(int j=0;j<n;++j) dense[i*n+j]=dense[j*n+i]=0;
        dense[i*n+i]=1;
        rhs[i]=exact[i];
    }
    constrain(mat,b,prescribed);
    compare("constrained_matrix","lifted_rhs");
    if constexpr(B==3) {
        attach_rigid_modes(mat,{nodes.begin()+start/B,nodes.begin()+end/B},prescribed);
        MatNullSpace modes;
        const Vec* vecs;
        PetscInt count;
        PetscCallAbort(comm,MatGetNearNullSpace(mat,&modes));
        PetscCallAbort(comm,MatNullSpaceGetVecs(modes,nullptr,&count,&vecs));
        check("projected_mode_count",std::abs(count-6),0);
        double err=0;
        for(PetscInt i=0;i<count;++i) {
            for(auto bc:prescribed) {
                PetscScalar v;
                PetscCallAbort(comm,VecGetValues(vecs[i],1,&bc.row,&v));
                measure(err,v);
            }
            for(PetscInt j=0;j<=i;++j) {
                PetscScalar dot;
                PetscCallAbort(comm,VecDot(vecs[i],vecs[j],&dot));
                measure(err,dot-(i==j));
            }
        }
        check("projected_basis",err,1e-12);
    }
    const auto direct=solve_dense(dense,rhs);
    KSP solver;
    PC pc;
    Vec solution;
    PetscCallAbort(comm,VecDuplicate(b,&solution));
    PetscCallAbort(comm,KSPCreate(comm,&solver));
    PetscCallAbort(comm,KSPSetOperators(solver,mat,mat));
    PetscCallAbort(comm,KSPSetType(solver,KSPFGMRES));
    PetscCallAbort(comm,KSPGetPC(solver,&pc));
    PetscCallAbort(comm,PCSetType(pc,B==3 ? PCGAMG : PCJACOBI));
    PetscCallAbort(comm,KSPSetTolerances(solver,1e-13,1e-14,PETSC_CURRENT,500));
    PetscCallAbort(comm,KSPSolve(solver,b,solution));
    KSPConvergedReason reason;
    PetscCallAbort(comm,KSPGetConvergedReason(solver,&reason));
    check("ksp_converged",reason<=0,0);
    std::vector<double> field(n);
    for(PetscInt i=start;i<end;++i) PetscCallAbort(comm,VecGetValues(solution,1,&i,&field[i]));
    MPI_Allreduce(MPI_IN_PLACE,field.data(),n,MPI_DOUBLE,MPI_SUM,comm);
    // Reassemble the physical residual with the converged field and raw loads.
    system.update(7,false,[&](const Cell& cell,auto& residual,typename ElementSystem<B>::Matrix*) {
        evaluate(cell,residual,nullptr);
        const auto rule=volume_rule(cell.x);
        Corners u{};
        Temperature t{};
        for(int a=0;a<8;++a) {
            const auto& h=cell.corner[a];
            for(int m=0;m<h.count;++m) {
                if constexpr(B==1) t[a]+=h.weight()*field[h.node[m]];
                else for(int j=0;j<3;++j) u[a][j]+=h.weight()*field[3*h.node[m]+j];
            }
        }
        if constexpr(B==1) {
            const auto internal=conduction(rule,2,t);
            for(int a=0;a<8;++a) residual[a]-=internal[a];
        } else {
            const auto internal=internal_force(rule,{4,4},u);
            for(int a=0;a<8;++a) for(int j=0;j<3;++j) residual[3*a+j]-=internal[a][j];
        }
    });
    check("physical_residual_submissions",std::abs(system.submissions()-2),0);
    double dense_error=0,analytic_error=0,free_residual=0,reaction=0,restored=0;
    double residual_difference=0;
    for(int i=0;i<n;++i) {
        measure(dense_error,field[i]-direct[i]);
        measure(analytic_error,field[i]-exact[i]);
        double r=-physical_rhs[i];
        for(int j=0;j<n;++j) r+=physical_matrix[n*i+j]*field[j];
        if(i>=start && i<end) {
            const PetscInt row=i;
            PetscScalar physical;
            PetscCallAbort(comm,VecGetValues(system.rhs(),1,&row,&physical));
            measure(residual_difference,r+physical);
            if(std::find(fixed.begin(),fixed.end(),i)==fixed.end()) measure(free_residual,physical);
            else if(i%B==0) reaction-=physical;
        }
    }
    for(const Cell& cell:cells) for(int a=0;a<8;++a) for(int j=0;j<B;++j) {
        const auto& h=cell.corner[a];
        double y=0;
        for(int k=0;k<h.count;++k) y+=h.weight()*field[B*h.node[k]+j];
        const auto& x=cell.x[a];
        const double target=B==1 ? 3+x[0] : (j==0 ? .2+.1*x[0] : -.025*x[j]);
        measure(restored,y-target);
    }
    check("dense_solution",dense_error,1e-10);
    check("analytic_solution",analytic_error,1e-10);
    check("restored_field",restored,1e-10);
    check("physical_residual_vs_direct",residual_difference,1e-11);
    check("free_physical_residual",free_residual,1e-10);
    MPI_Allreduce(MPI_IN_PLACE,&reaction,1,MPI_DOUBLE,MPI_SUM,comm);
    check("support_reaction_or_flux",std::abs(reaction+(B==3 ? 1 : 2)),1e-10);
    PetscCallAbort(comm,KSPDestroy(&solver));
    PetscCallAbort(comm,VecDestroy(&solution));
}
}

int main(int argc,char** argv) {
    PetscCallAbort(PETSC_COMM_WORLD,PetscInitialize(&argc,&argv,nullptr,nullptr));
    comm=PETSC_COMM_WORLD;
    MPI_Comm_rank(comm,&rank_id);
    MPI_Comm_size(comm,&rank_count);
    sc_init(comm,0,0,nullptr,SC_LP_ERROR);
    p4est_init(nullptr,SC_LP_ERROR);
    auto* conn=p8est_connectivity_new_unitcube();
    auto* forest=p8est_new_ext(comm,conn,0,1,1,0,nullptr,nullptr);
    p8est_refine(forest,0,refine_corner,nullptr);
    p8est_balance(forest,P8EST_CONNECT_FULL,nullptr);
    p8est_partition(forest,0,nullptr);
    auto* ghost=p8est_ghost_new(forest,P8EST_CONNECT_FULL);
    auto* layout=p8est_lnodes_new(forest,ghost,1);
    const auto cells=local_cells(*forest,*layout);
    const int n=static_cast<int>(std::accumulate(layout->global_owned_count,
            layout->global_owned_count+rank_count,p4est_gloidx_t{0}));
    if(!rank_id) std::cout<<"ranks="<<rank_count<<" cells="<<forest->global_num_quadrants<<" independent_nodes="<<n<<"\n";
    check("leaf_count",std::abs(double(forest->global_num_quadrants)-15),0);
    check("independent_node_count",std::abs(n-34),0);
    // Fixture-only replicated coordinate table; production assembly uses rank-local cells.
    std::vector<Point> nodes(n);
    std::vector<int> visits(n);
    int local_hanging[2]{};
    for(const auto& cell:cells) for(int a=0;a<8;++a) {
        const auto& h=cell.corner[a];
        if(h.count==1) {
            const auto id=h.node[0];
            ++visits[id];
            for(int i=0;i<3;++i) nodes[id][i]+=cell.x[a][i];
        } else ++local_hanging[h.count==4];
    }
    MPI_Allreduce(MPI_IN_PLACE,nodes.data(),3*n,MPI_DOUBLE,MPI_SUM,comm);
    MPI_Allreduce(MPI_IN_PLACE,visits.data(),n,MPI_INT,MPI_SUM,comm);
    for(int id=0;id<n;++id) {
        if(!visits[id]) throw std::logic_error("Independent node has no physical vertex");
        for(double& v:nodes[id]) v/=visits[id];
    }
    int hanging[2];
    MPI_Allreduce(local_hanging,hanging,2,MPI_INT,MPI_SUM,comm);
    check("hanging_edges_and_faces",hanging[0]==0 || hanging[1]==0,0);
    verify<1>(cells,layout->owned_count,nodes);
    verify<3>(cells,layout->owned_count,nodes);
    p8est_lnodes_destroy(layout);
    p8est_ghost_destroy(ghost);
    p8est_destroy(forest);
    p8est_connectivity_destroy(conn);
    sc_finalize();
    if(!rank_id) std::cout<<(passed?"PASS":"FAIL")<<"\n";
    PetscCallAbort(comm,PetscFinalize());
    return passed ? 0 : 1;
}
