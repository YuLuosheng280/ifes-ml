#include "io/collective_io.hpp"
#include "io/fixed_output.hpp"
#include <fstream>
#include <iomanip>

/**
 * @file fixed_output.cpp
 * @brief 固定网格运行产物写出实现：参考网格、表面温度时程曲线、终态三维场及滚动检查点轮换。
 */
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace softwall {
namespace fs=std::filesystem;
namespace {
template<class T> void put(std::ostream& stream,const T& value) {
    stream.write(reinterpret_cast<const char*>(&value),sizeof(value));
}
void check(std::ofstream& file) {
    file.close();
    if(!file) throw std::runtime_error("Incomplete fixed-grid output file");
}
uint64_t allocated(const fs::path& f) {
#ifdef _WIN32
    HANDLE h=CreateFileW(f.c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                         nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    FILE_STANDARD_INFO info{};
    const bool ok=h!=INVALID_HANDLE_VALUE && GetFileInformationByHandleEx(h,FileStandardInfo,&info,sizeof(info));
    if(h!=INVALID_HANDLE_VALUE) CloseHandle(h);
    if(!ok) throw std::runtime_error("Cannot measure allocated bytes");
    return static_cast<uint64_t>(info.AllocationSize.QuadPart);
#else
    struct stat st{};
    if(stat(f.c_str(),&st)) throw std::runtime_error("Cannot measure allocated bytes");
    return static_cast<uint64_t>(st.st_blocks)*512;
#endif
}
uint64_t bytes(const fs::path& path,bool physical) {
    if(fs::is_regular_file(path)) return physical?allocated(path):fs::file_size(path);
    uint64_t total=0;
    for(const auto& entry:fs::recursive_directory_iterator(path))
        if(entry.is_regular_file()) total+=physical?allocated(entry.path()):entry.file_size();
    return total;
}
}
FixedOutput::FixedOutput(const fs::path& directory,const fs::path& source_mesh,const std::string& id,
                         Vec temperature,const std::vector<Point>& owned,const std::vector<Cell>& cells)
    : comm(PetscObjectComm((PetscObject)temperature)),dir(directory),mesh(id) {
    MPI_Comm_rank(comm,&rank);
    const double start=MPI_Wtime();
    collective_io(comm,[&]{ if(!rank && !fs::create_directories(dir)) throw std::runtime_error("Output directory already exists"); });
    mesh_path=source_mesh.empty()?dir/"mesh":fs::absolute(source_mesh);
    if(source_mesh.empty()) {
        collective_io(comm,[&]{ if(!rank) fs::create_directory(mesh_path); });
        collective_io(comm,[&]{
        PetscInt lo,hi; PetscCallAbort(comm,VecGetOwnershipRange(temperature,&lo,&hi));
        std::ofstream file(mesh_path/("rank-"+std::to_string(rank)+".bin"),std::ios::binary);
        put(file,int64_t(lo)); put(file,int64_t(hi));
        for(const auto& xyz:owned) for(double x:xyz) put(file,x);
        put(file,int64_t(cells.size()));
        for(const auto& cell:cells) {
            put(file,int64_t(cell.tree)); put(file,int64_t(cell.level));
            for(auto x:cell.origin) put(file,int64_t(x));
            for(const auto& corner:cell.corner) {
                put(file,int64_t(corner.count));
                for(int j=0;j<corner.count;++j) put(file,int64_t(corner.node[j]));
            }
        }
        check(file);
        if(!rank) {std::ofstream idfile(mesh_path/"id.txt"); idfile<<mesh<<"\n";check(idfile);}
        });
        record("mesh",mesh_path,start);
    } else {
        collective_io(comm,[&]{
        std::ifstream idfile(mesh_path/"id.txt"); std::string actual; std::getline(idfile,actual);
        if(actual!=mesh) throw std::runtime_error("Reference mesh identifier mismatch");
        });
    }
    const double stamp=MPI_Wtime();
    collective_io(comm,[&]{ if(!rank) {
        std::ofstream manifest(dir/"mesh-reference.txt"); manifest<<mesh<<"\n"<<fs::relative(mesh_path,dir).generic_string()<<"\n"; check(manifest);
    }});
    record("metadata",dir/"mesh-reference.txt",stamp);
}
void FixedOutput::record(const char* category,const fs::path& path,double start) {
    PetscCallAbort(comm,MPI_Barrier(comm));
    double wall=MPI_Wtime()-start;
    PetscCallAbort(comm,MPI_Reduce(rank?&wall:MPI_IN_PLACE,&wall,1,MPI_DOUBLE,MPI_MAX,0,comm));
    collective_io(comm,[&]{ if(!rank) {
        const auto size=bytes(path,false);
        written+=size; write_seconds+=wall; peak=std::max(peak,bytes(dir,true));
        PetscCallAbort(PETSC_COMM_SELF,PetscPrintf(PETSC_COMM_SELF,
            "IO category=%s bytes=%llu cumulative=%llu peak_allocated=%llu write_s=%.9g cumulative_write_s=%.9g\n",
            category,(unsigned long long)size,(unsigned long long)written,(unsigned long long)peak,wall,write_seconds));
    }});
}
void FixedOutput::accepted(StepCursor cursor,Vec t,Vec u,const std::vector<Cell>& cells,
                           const std::vector<jc03::History>& history,const SolidMaterial& material,
                           double curve_temperature,bool full_frame) {
    double start=MPI_Wtime();
    const auto suffix=std::to_string(cursor.accepted);
    auto curve=dir/("curve-"+suffix+".csv");
    collective_io(comm,[&]{ if(!rank) {
        std::ofstream f(curve); f<<"time_s,mean_surface_temperature_C\n"<<std::setprecision(17)<<cursor.time<<","<<curve_temperature<<"\n"; check(f);
    }});
    record("curve",curve,start);
    if(full_frame) {
        start=MPI_Wtime();
        auto frame=dir/("field-"+suffix);
        collective_io(comm,[&]{ if(!rank) fs::create_directory(frame); });
        collective_io(comm,[&]{
        // Owned nodes in mesh order: T, ux, uy, uz. Then Q1 Gauss points in mesh cell order.
        std::ofstream f(frame/("rank-"+std::to_string(rank)+".bin"),std::ios::binary);
        PetscInt n; PetscCallAbort(comm,VecGetLocalSize(t,&n));
        const PetscScalar *temp,*disp;
        PetscCallAbort(comm,VecGetArrayRead(t,&temp)); PetscCallAbort(comm,VecGetArrayRead(u,&disp));
        for(PetscInt i=0;i<n;++i) {put(f,temp[i]); for(int j=0;j<3;++j) put(f,disp[3*i+j]);}
        PetscCallAbort(comm,VecRestoreArrayRead(u,&disp)); PetscCallAbort(comm,VecRestoreArrayRead(t,&temp));
        for(const auto& h:history) {
            const auto sigma=material.cauchy(h);
            for(int i=0;i<3;++i) put(f,sigma(i,i));
            put(f,sigma(0,1)); put(f,sigma(1,2)); put(f,sigma(0,2)); put(f,h.peeq);
        }
        check(f);
        });
        record("field",frame,start);
    }
    start=MPI_Wtime();
    auto ck=dir/("step-"+suffix);
    save_checkpoint(ck,mesh,cursor,t,u,cells,history);
    record("checkpoint",ck,start);
    written_checkpoints.push_back(ck);
    if(written_checkpoints.size()>2) {
        collective_io(comm,[&]{
            if(!rank) {
                const auto old=fs::canonical(written_checkpoints.front());
                if(old.parent_path()!=fs::canonical(dir)) throw std::runtime_error("Checkpoint parent mismatch");
                fs::remove_all(old);
            }
        });
        written_checkpoints.pop_front();
        PetscCallAbort(comm,MPI_Barrier(comm));
    }
}
}
