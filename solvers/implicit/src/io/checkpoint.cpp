#include "io/collective_io.hpp"
#include "io/checkpoint.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>

/**
 * @file checkpoint.cpp
 * @brief 滚动重启检查点（场向量、积分点材料历史及时间步控制器）的二进制分片与清单读写实现。
 */
#include <iomanip>
#include <stdexcept>

namespace softwall {
namespace fs=std::filesystem;
namespace {
template<class T> void put(std::ostream& out,const T& v) {out.write(reinterpret_cast<const char*>(&v),sizeof(v));}
template<class T> T get(std::istream& in) {T v; in.read(reinterpret_cast<char*>(&v),sizeof(v)); return v;}
// Identify the association between PETSc row numbers and geometric cell corners.
uint64_t nodal_layout(const std::vector<Cell>& cells) {
    uint64_t hash=14695981039346656037ULL;
    for(const auto& cell:cells) for(const auto& corner:cell.corner) {
        hash=(hash^static_cast<uint64_t>(corner.count))*1099511628211ULL;
        for(int j=0;j<corner.count;++j) hash=(hash^static_cast<uint64_t>(corner.node[j]))*1099511628211ULL;
    }
    return hash;
}
void put_field(std::ostream& out,Vec field) {
    const PetscScalar* a; PetscInt lo,hi;
    MPI_Comm comm=PetscObjectComm((PetscObject)field);
    PetscCallAbort(comm,VecGetOwnershipRange(field,&lo,&hi)); put(out,int64_t(lo)); put(out,int64_t(hi));
    PetscCallAbort(comm,VecGetArrayRead(field,&a));
    // Restore PETSc access even on a short write.
    out.write(reinterpret_cast<const char*>(a),sizeof(*a)*(hi-lo));
    PetscCallAbort(comm,VecRestoreArrayRead(field,&a));
}
std::vector<double> get_field(std::istream& in,Vec field) {
    PetscInt lo,hi; PetscCallAbort(PetscObjectComm((PetscObject)field),VecGetOwnershipRange(field,&lo,&hi));
    if(get<int64_t>(in)!=lo || get<int64_t>(in)!=hi) throw std::runtime_error("Nodal partition mismatch");
    std::vector<double> a(hi-lo);
    in.read(reinterpret_cast<char*>(a.data()),sizeof(double)*a.size()); return a;
}
void assign(Vec field,const std::vector<double>& a) {
    MPI_Comm comm=PetscObjectComm((PetscObject)field);
    PetscScalar* out; PetscCallAbort(comm,VecGetArrayWrite(field,&out));
    std::copy(a.begin(),a.end(),out); PetscCallAbort(comm,VecRestoreArrayWrite(field,&out));
}
template<class T> void key(std::ostream& out,T value) {put(out,int64_t(value));}
void put_history(std::ostream& out,const jc03::History& h) {
    for(auto m:{&h.F,&h.elastic_dev,&h.plastic_strain}) for(int i=0;i<3;++i) for(int j=0;j<3;++j) put(out,(*m)(i,j));
    put(out,h.peeq); put(out,h.temperature); put(out,h.expansion_temperature);
    for(int i=0;i<9;++i) put(out,h.normalized_backstress.data()[i]);
    put(out,h.normalized_backstress_mean);
}
void get_history(std::istream& in,jc03::History& h,bool has_backstress) {
    for(auto m:{&h.F,&h.elastic_dev,&h.plastic_strain}) for(int i=0;i<3;++i) for(int j=0;j<3;++j) (*m)(i,j)=get<double>(in);
    h.peeq=get<double>(in); h.temperature=get<double>(in); h.expansion_temperature=get<double>(in);
    if(has_backstress) {
        for(int i=0;i<9;++i) h.normalized_backstress.data()[i]=get<double>(in);
        h.normalized_backstress_mean=get<double>(in);
    }
}
}
void save_checkpoint(const fs::path& dir,const std::string& mesh,StepCursor cursor,Vec t,Vec u,
                     const std::vector<Cell>& cells,const std::vector<jc03::History>& history) {
    MPI_Comm comm=PetscObjectComm((PetscObject)t); int rank,ranks; MPI_Comm_rank(comm,&rank); MPI_Comm_size(comm,&ranks);
    const fs::path pending=dir.string()+".partial";
    collective_io(comm,[&]{
        if(!rank && (fs::exists(dir) || !fs::create_directory(pending))) throw std::runtime_error("Checkpoint destination exists");
    });
    collective_io(comm,[&]{
        if(history.size()!=8*cells.size()) throw std::runtime_error("History layout mismatch");
        std::ofstream out(pending/("rank-"+std::to_string(rank)+".bin"),std::ios::binary);
        put(out,nodal_layout(cells)); put_field(out,t); put_field(out,u); put(out,int64_t(cells.size()));
        for(size_t e=0;e<cells.size();++e) {
            const auto& c=cells[e]; key(out,c.tree); key(out,c.level); for(auto x:c.origin) key(out,x);
            for(int q=0;q<8;++q) put_history(out,history[8*e+q]);
        }
        out.close(); if(!out) throw std::runtime_error("Incomplete checkpoint shard");
    });
    collective_io(comm,[&]{if(!rank) {
        std::ofstream manifest(pending/"manifest.txt");
        manifest<<"R19-FIXED 2\n"<<mesh<<"\n"<<ranks<<" "<<cursor.accepted<<" "<<cursor.attempts<<" "
                <<std::setprecision(17)<<cursor.time<<" "<<cursor.next_dt<<"\n";
        manifest.close(); if(!manifest) throw std::runtime_error("Incomplete checkpoint manifest");
        fs::rename(pending,dir);
    }});
}
StepCursor load_checkpoint(const fs::path& dir,const std::string& mesh,Vec t,Vec u,
                           const std::vector<Cell>& cells,std::vector<jc03::History>& history) {
    MPI_Comm comm=PetscObjectComm((PetscObject)t); int rank,ranks; MPI_Comm_rank(comm,&rank); MPI_Comm_size(comm,&ranks);
    std::vector<double> temp,disp;
    std::vector<jc03::History> h(8*cells.size()); StepCursor cursor{};
    collective_io(comm,[&]{
        std::ifstream manifest(dir/"manifest.txt"); std::string version,id; int parts;
        std::getline(manifest,version); std::getline(manifest,id);
        if(!(manifest>>parts>>cursor.accepted>>cursor.attempts>>cursor.time>>cursor.next_dt) ||
           (version!="R19-FIXED 1" && version!="R19-FIXED 2") || mesh!=id || ranks!=parts) throw std::runtime_error("Checkpoint mesh, format or rank count mismatch");
        std::ifstream in(dir/("rank-"+std::to_string(rank)+".bin"),std::ios::binary);
        in.exceptions(std::ios::badbit|std::ios::failbit);
        if(get<uint64_t>(in)!=nodal_layout(cells)) throw std::runtime_error("Nodal numbering mismatch");
        temp=get_field(in,t); disp=get_field(in,u);
        if(get<int64_t>(in)!=int64_t(cells.size())) throw std::runtime_error("Cell count mismatch");
        for(size_t e=0;e<cells.size();++e) {
            const auto& c=cells[e];
            if(get<int64_t>(in)!=c.tree || get<int64_t>(in)!=c.level) throw std::runtime_error("Cell key mismatch");
            for(auto x:c.origin) if(get<int64_t>(in)!=x) throw std::runtime_error("Cell origin mismatch");
            for(int q=0;q<8;++q) get_history(in,h[8*e+q],version=="R19-FIXED 2");
        }
        if(in.rdbuf()->sgetc()!=std::char_traits<char>::eof()) throw std::runtime_error("Unexpected checkpoint tail");
    });
    assign(t,temp); assign(u,disp); history.swap(h); return cursor;
}
}
