#include "execution/device_grid.hpp"
#include "execution/device_assembly.cuh"
#include "execution/hex8_volume.cuh"
#include "app/analytic_surface.hpp"
#include "physics/jc03_point.hpp"
#include "physics/jc03_thermal.hpp"
#include "physics/legacy_af_thermal.hpp"
#include "fem/mean_dilatation.hpp"
#include "fem/heat_element.hpp"
#include <petscdevice.h>
#include <algorithm>
#include <numeric>
#include <type_traits>

/**
 * @file device_grid.cu
 * @brief CUDA 设备端单元计算与装配协调器实现：包含几何、材料、热/力单元核函数及计时/历史管理。
 */
namespace softwall {
namespace {
using Rule=DeviceGrid::Rule;
using CornerMap=detail::CornerMap;
using UValues=std::array<double,24>;
using Range=detail::NvtxRange;
using detail::copy_vector;
template<int B> using Assembly=detail::DeviceAssembly<B>;
constexpr int threads=detail::kThreads, batch_size=detail::kBatchSize;
constexpr int hex8_default_width=64;
int blocks(int n) { return detail::cuda_blocks(n); }
template<int B> __global__ void interpolate_nodes(int n,const CornerMap* map,const double* nodes,
                                                   std::array<double,8*B>* values) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*8*B) return;
    const int e=i/(8*B),a=(i/B)%8,c=i%B;
    const auto& corner=map[e][a];
    double value=0;
    for(int j=0;j<corner.count;++j) value+=(1./corner.count)*nodes[B*corner.node[j]+c];
    values[e][B*a+c]=value;
}
__global__ void geometry(int n,const Corners* x,const Rule* reference,const UValues* displacement,
                         const Temperature* temperature,const std::array<int,8>* nearest,double dt,
                         Corners* current,MeanDilatation* mixed,jc03::Input* inputs,unsigned char* valid,int* invalid) {
    const int e=blockIdx.x*blockDim.x+threadIdx.x;
    if(e>=n) return;
    Corners du{};
    for(int a=0;a<8;++a) for(int j=0;j<3;++j) {
        du[a][j]=displacement[e][3*a+j];
        current[e][a][j]=x[e][a][j]+du[a][j];
    }
    const auto F=deformation_gradients(reference[e],du);
    valid[e]=mixed[e].project(reference[e],F);
    if(!valid[e]) {atomicExch(invalid,1);return;}
    double mean=0;
    for(int a=0;a<8;++a) mean+=temperature[e][a];
    for(int q=0;q<8;++q)
        inputs[8*e+q]={mixed[e].projected[q],temperature[e][nearest[e][q]],mean/8,dt};
}
template<bool Tangent> __global__ void material(int first,int count,double t0,bool legacy_af,const jc03::History* old,
        const jc03::Input* input,jc03::History* trial,jc03::Response* response,jc03::Tangent* tangent,
        const unsigned char* valid,int* invalid,bool reuse) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=8*count || !valid[first+k/8]) return;
    const int i=8*first+k;
    if(legacy_af) {
        const auto result=af::point<Tangent>(old[i],input[i],t0,trial[i],response[i],Tangent?&tangent[k]:nullptr);
        if(result!=af::Status::ok) atomicExch(invalid,1);
        return;
    }
    const bool reused=reuse && jc03::matches_trial(trial[i],input[i]);
    auto status=jc03::Status::ok;
    if(!reused) {
        status=jc03::point<Tangent>(old[i],input[i],t0,trial[i],response[i],Tangent?&tangent[k]:nullptr);
    } else if constexpr(Tangent) {
        status=jc03::complete_tangent(old[i],input[i],t0,trial[i],response[i],tangent[k],true);
    }
    if(status!=jc03::Status::ok) atomicExch(invalid,1);
}
struct TractionAt {
    AnalyticSurfaceLoad surface;
    EIGEN_DEVICE_FUNC Point operator()(const Point& p) const { return surface.traction(p); }
};
template<int Width, bool Tangent>
__global__ void mechanical_volume(int first,int count,const Rule* reference,const MeanDilatation* mixed,
        const jc03::Input* inputs,const jc03::Response* response,const jc03::Tangent* tangent,
        UValues* rhs,StiffnessMatrix* K,const UValues* old_u,const UValues* u,
        double* work,const int* invalid,bool legacy_af) {
    const int j=Width==1 ? blockIdx.x*blockDim.x+threadIdx.x : blockIdx.x;
    if(j>=count || *invalid) return;
    const int e=first+j;
    auto* k=Tangent?K+j:nullptr;
    if constexpr(Width==1) {
        Corners internal{};
        if constexpr(Tangent) *k={};
        mixed[e].assemble(reference[e],inputs+8*e,response+8*e,Tangent?tangent+8*j:nullptr,internal,k,legacy_af);
        double wi=0;
        for(int a=0;a<8;++a) for(int d=0;d<3;++d) {
            const int row=3*a+d;
            if(rhs) rhs[j][row]=-internal[a][d];
            if(work) wi+=internal[a][d]*(u[e][row]-old_u[e][row]);
        }
        if(work) atomicAdd(work,wi);
    } else {
        __shared__ double internal[24];
        Hex8VolumeKernel::integrate<Width,Tangent>(reference[e],mixed[e],inputs+8*e,response+8*e,
                                    Tangent?tangent+8*j:nullptr,legacy_af,internal,k);
        if(rhs && threadIdx.x<24) rhs[j][threadIdx.x]=-internal[threadIdx.x];
        if(work) {
            __syncthreads();
            if(threadIdx.x==0) {
                double wi=0;
                for(int row=0;row<24;++row) wi+=internal[row]*(u[e][row]-old_u[e][row]);
                atomicAdd(work,wi);
            }
        }
    }
}

__device__ void sum_face_warp(GridTraction::Load load,double* sum) {
    for(int row=0;row<12;++row) {
        for(int offset=16;offset>0;offset/=2)
            load[row]+=__shfl_down_sync(0xffffffff,load[row],offset);
        if(threadIdx.x%32==0) sum[row]=load[row];
    }
}

template<int Width, bool Tangent>
__global__ void mechanical_face(int first,int count,const int* surface_cells,const Corners* current,
        AnalyticSurfaceLoad surface,GridTraction grid,UValues* rhs,StiffnessMatrix* K,
        const UValues* old_u,const UValues* u,double* work,const int* invalid) {
    const int face=Width==1 ? blockIdx.x*blockDim.x+threadIdx.x : blockIdx.x;
    if(face>=count || *invalid) return;
    const int e=surface_cells[face],j=e-first;
    auto* k=Tangent?K+j:nullptr;
    if constexpr(Width==1) {
        Corners external{};
        if(grid.values) external=grid.integrate(current[e],k);
        else {
            external=hex8::traction(current[e],5,TractionAt{surface});
            if constexpr(Tangent) surface.traction_tangent(current[e],*k);
        }
        double we=0;
        for(int a=4;a<8;++a) for(int d=0;d<3;++d) {
            const int row=3*a+d;
            if(rhs) rhs[j][row]+=external[a][d];
            if(work) we+=external[a][d]*(u[e][row]-old_u[e][row]);
        }
        if(work) atomicAdd(work+1,we);
    } else {
        static_assert(Width==64);
        const int lane=threadIdx.x;
        __shared__ GridTraction::Region region;
        if(lane==0) region=grid.region(current[e]);
        __syncthreads();
        if(region.empty()) return;

        __shared__ double external[12];
        if(region.full()) {
            __shared__ GridTraction::FacePoint points[GridTraction::samples];
            grid.quadrature<Tangent>(current[e],lane,points[lane]);
            __syncthreads();
            if(lane<12) {
                double f=0;
                for(const auto& p:points) f+=grid.force_entry(p,lane);
                external[lane]=f;
            }
            if constexpr(Tangent) {
                for(int i=lane;i<144;i+=Width) {
                    const int row=i/12,column=i%12;
                    double value=0;
                    for(const auto& p:points) value+=grid.tangent_entry(p,row,column);
                    (*k)[12+row][12+column]-=value;
                }
            }
        } else {
            const int warp=lane/32,worker=lane%32;
            __shared__ double warp_load[2][12];
            sum_face_warp(grid.force_part(current[e],region,lane,Width),warp_load[warp]);
            __syncthreads();
            if(lane<12) external[lane]=warp_load[0][lane]+warp_load[1][lane];
            if constexpr(Tangent) {
                __shared__ Corners trial[2];
                __shared__ GridTraction::Region trial_region[2];
                for(int column=0;column<12;++column) {
                    if(worker==0) {
                        trial[warp]=grid.displaced(current[e],column,warp==0?1.:-1.);
                        trial_region[warp]=grid.region(trial[warp]);
                    }
                    __syncthreads();
                    sum_face_warp(grid.force_part(trial[warp],trial_region[warp],worker,32),warp_load[warp]);
                    __syncthreads();
                    if(lane<12)
                        (*k)[12+lane][12+column]-=(warp_load[0][lane]-warp_load[1][lane])/(2*grid.h);
                    __syncthreads();
                }
            }
        }
        if(rhs && lane<12) rhs[j][12+lane]+=external[lane];
        if(work) {
            __syncthreads();
            if(lane==0) {
                double we=0;
                for(int i=0;i<12;++i) we+=external[i]*(u[e][12+i]-old_u[e][12+i]);
                atomicAdd(work+1,we);
            }
        }
    }
}
__global__ void heat_rates(int n,const jc03::Response* response,double dt,Temperature* rates) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<8*n) rates[k/8][k%8]=response[k].heat/dt;
}
__device__ void add_block_heat(std::array<double,5>& energy,double* totals) {
    constexpr int warp_width=32;
    constexpr int warps=threads/warp_width;
    __shared__ double partial[4][warps];
    const int lane=threadIdx.x%warp_width,warp=threadIdx.x/warp_width;
    for(int i=0;i<4;++i) {
        double value=energy[i];
        for(int offset=warp_width/2;offset;offset/=2)
            value+=__shfl_down_sync(0xffffffff,value,offset);
        if(lane==0) partial[i][warp]=value;
    }
    __syncthreads();
    if(threadIdx.x<4) {
        double value=0;
        for(int i=0;i<warps;++i) value+=partial[threadIdx.x][i];
        atomicAdd(totals+threadIdx.x,value);
    }
}
constexpr int heat_width=8;
__device__ double sum_heat_nodes(double value,unsigned group) {
    for(int offset=heat_width/2;offset;offset/=2)
        value+=__shfl_xor_sync(group,value,offset,heat_width);
    return value;
}
template<bool Tangent,class ThermalLaw> __global__ void thermal_element(int first,int count,const Corners* x,const Corners* current,
        const Rule* reference,const MeanDilatation* mixed,const Temperature* vertices,const Temperature* t,const Temperature* old,
        const Temperature* power,AnalyticSurfaceLoad surface,ThermalSurface boundary,double dt,Temperature* rhs,ConductivityMatrix* K,
        double* totals) {
    const int j=(blockIdx.x*blockDim.x+threadIdx.x)/heat_width;
    const int row=threadIdx.x%heat_width;
    const unsigned group=0xffu<<((threadIdx.x%32)-row);
    std::array<double,5> energy{};
    if(j<count) {
        const int e=first+j;
        const double nodal_t=t[e][row];
        double external=0,film=0,film_diag=0;
        if(x[e][7][2]==0) {
            if(boundary.moving_flux) {
                Temperature face_load{};
                if(row==0) face_load=surface.heat(current[e]);
                for(int a=0;a<8;++a) {
                    const double value=__shfl_sync(group,face_load[a],0,heat_width);
                    if(row==a) external=value;
                }
            }
            if(row>=4) {
                film_diag=boundary.film*nodal_area(current[e],row);
                film=film_diag*(boundary.ambient-nodal_t);
            }
        }
        double load=external+film;
        Temperature matrix_row{};
        if constexpr(Tangent) {
            matrix_row[row]=film_diag;
            energy[1]=external;
            energy[3]=-film;
        }
        const ThermalLaw law;
        const double previous=old[e][row],vertex_weight=vertices[e][row];
        const double stored=heat_storage(law,nodal_t,previous,vertex_weight);
        for(int q=0;q<8;++q) {
            const auto& ref=reference[e][q];
            const Point spatial=mixed[e].current_gradient(ref.gradient[row],q);
            const double weight=mixed[e].current_weight(ref.weight,q);
            const double tq=sum_heat_nodes(nodal_t*ref.shape[row],group);
            Point grad{};
            for(int d=0;d<3;++d) grad[d]=sum_heat_nodes(nodal_t*spatial[d],group);
            const double k=law.conductivity(tq);
            const double projection=hex8::dot(spatial,grad);
            const double source=ref.weight*power[e][q];
            const double at_vertex=row==q?stored:0.;
            load+=ref.shape[row]*source-at_vertex/dt-weight*k*projection;
            if constexpr(Tangent) {
                if(row==q) energy[2]+=source;
                const double dk=law.conductivity_derivative(tq);
                const double mass=row==q?heat_mass_tangent(law,nodal_t,previous,vertex_weight,dt):0.;
                for(int b=0;b<8;++b) {
                    Point spatial_b{};
                    for(int d=0;d<3;++d) spatial_b[d]=__shfl_sync(group,spatial[d],b,heat_width);
                    matrix_row[b]+=(b==row?mass:0.)+heat_diffusion_entry(k,dk,projection,spatial,spatial_b,ref.shape[b],weight);
                }
            }
        }
        rhs[j][row]=load;
        if constexpr(Tangent) {
            K[j][row]=matrix_row;
            energy[0]=stored;
        }
    }
    if constexpr(Tangent) add_block_heat(energy,totals);
}
cudaStream_t petsc_stream(MPI_Comm comm) {
    PetscDeviceContext context;
    void* handle;
    PetscCallAbort(comm,PetscDeviceContextGetCurrentContext(&context));
    PetscCallAbort(comm,PetscDeviceContextGetStreamHandle(context,&handle));
    return *static_cast<cudaStream_t*>(handle);
}
}

struct DeviceGrid::State {
    MPI_Comm comm;
    cudaStream_t stream;
    int n;
    double t0;
    bool legacy_af;
    NodalRead<1>& read_t;
    NodalRead<3>& read_u;
    Assembly<1> thermal;
    Assembly<3> mechanics;
    AnalyticSurfaceLoad surface{};
    GridTraction grid{};
    DeviceStorage<Point> grid_values;
    DeviceStorage<Corners> x,current;
    DeviceStorage<int> surface_cells;
    std::vector<int> surface_offsets;
    bool response_valid=false;
    double response_dt=0;
    DeviceStorage<CornerMap> corners;
    DeviceStorage<Rule> reference;
    DeviceStorage<Temperature> weights,previous_t,t,power;
    DeviceStorage<UValues> previous_u,u;
    DeviceStorage<std::array<int,8>> nearest;
    DeviceStorage<MeanDilatation> mixed;
    DeviceStorage<jc03::Input> inputs;
    DeviceStorage<jc03::Response> responses;
    DeviceStorage<jc03::History> committed,trial;
    DeviceStorage<jc03::Tangent> tangents;
    DeviceStorage<int> invalid;
    DeviceStorage<unsigned char> valid;
    DeviceStorage<double> totals;
    mutable std::vector<jc03::History> snapshot;
    mutable bool snapshot_current=false;
    struct Interval { cudaEvent_t first,last;int category; };
    std::vector<Interval> intervals;
    size_t used=0;
    std::array<double,9> measured{};
    bool profile=false;
    void start(int category) {
        if(!profile) return;
        if(used==intervals.size()) {
            Interval v{};
            cuda_check(cudaEventCreate(&v.first),comm);
            cuda_check(cudaEventCreate(&v.last),comm);
            intervals.push_back(v);
        }
        intervals[used].category=category;
        cuda_check(cudaEventRecord(intervals[used].first,stream),comm);
    }
    void stop() {
        if(profile) cuda_check(cudaEventRecord(intervals[used++].last,stream),comm);
    }
    void collect() {
        if(!used) return;
        cuda_check(cudaEventSynchronize(intervals[used-1].last),comm);
        for(size_t i=0;i<used;++i) {
            float ms;
            const auto& v=intervals[i];
            cuda_check(cudaEventElapsedTime(&ms,v.first,v.last),comm);
            measured[v.category]+=ms*1e-3;
        }
        used=0;
    }
    ~State() {
        for(const auto& v:intervals) {
            cuda_check(cudaEventDestroy(v.first),comm);
            cuda_check(cudaEventDestroy(v.last),comm);
        }
    }
    State(MPI_Comm c,const std::vector<Cell>& cells,const std::vector<Rule>& rules,
          const std::vector<Temperature>& vertex,const std::vector<std::array<int,8>>& closest,
          NodalRead<1>& rt,NodalRead<3>& ru,CooSystem<1>& at,CooSystem<3>& au,double initial_t,bool legacy)
        : comm(c),stream(petsc_stream(c)),n(static_cast<int>(cells.size())),t0(initial_t),legacy_af(legacy),
          read_t(rt),read_u(ru),thermal(c,at,rt,stream),mechanics(c,au,ru,stream) {
        std::vector<Corners> positions;
        positions.reserve(n);
        std::vector<int> surface_indices;
        for(int e=0;e<n;++e) {
            if(e%batch_size==0) surface_offsets.push_back(int(surface_indices.size()));
            positions.push_back(cells[e].x);
            if(cells[e].x[7][2]==0) surface_indices.push_back(e);
        }
        surface_offsets.push_back(int(surface_indices.size()));
        copy_vector(surface_cells,c,surface_indices,stream);
        copy_vector(x,c,positions,stream);
        copy_vector(reference,c,rules,stream);
        copy_vector(weights,c,vertex,stream);
        copy_vector(nearest,c,closest,stream);
        copy_vector(corners,c,rt.corner_map(),stream);
        current.allocate(c,n);mixed.allocate(c,n);
        previous_t.allocate(c,n);previous_u.allocate(c,n);
        t.allocate(c,n);u.allocate(c,n);power.allocate(c,n);
        inputs.allocate(c,8*n);responses.allocate(c,8*n);
        trial.allocate(c,8*n);committed.allocate(c,8*n);
        tangents.allocate(c,8*std::min(batch_size,n));
        valid.allocate(c,n);invalid.allocate(c,1);totals.allocate(c,5);
        jc03::History initial;
        initial.temperature=initial.expansion_temperature=t0;
        snapshot.assign(8*n,initial);
        committed.upload(snapshot.data(),snapshot.size(),stream);
        cuda_check(cudaStreamSynchronize(stream),comm);
        snapshot_current=true;
        PetscInt steps=0;
        PetscCallAbort(comm,PetscOptionsGetInt(nullptr,nullptr,"-profile_steps",&steps,nullptr));
        profile=steps>0;
    }
    template<int B> void gather(NodalRead<B>& reader,Vec field,DeviceStorage<std::array<double,8*B>>& dest) {
        Range range(B==1?"R19/temperature_nodes":"R19/displacement_nodes");
        Vec masters=reader.gather_masters(field);
        const double* data;
        PetscCallAbort(comm,VecCUDAGetArrayRead(masters,&data));
        if(n) interpolate_nodes<B><<<blocks(n*8*B),threads,0,stream>>>(n,corners.data(),data,dest.data());
        PetscCallAbort(comm,VecCUDARestoreArrayRead(masters,&data));
    }
    bool admissible() {
        int bad=0;
        cuda_check(cudaMemcpyAsync(&bad,invalid.data(),sizeof(int),cudaMemcpyDeviceToHost,stream),comm);
        cuda_check(cudaStreamSynchronize(stream),comm);
        PetscCallAbort(comm,MPI_Allreduce(MPI_IN_PLACE,&bad,1,MPI_INT,MPI_MAX,comm));
        return bad==0;
    }
    template<int Width,bool Tangent>
    void volume_batch(int first,int count,UValues* rhs,StiffnessMatrix* matrix,double* work) {
        mechanical_volume<Width,Tangent><<<Width==1?blocks(count):count,Width==1?threads:Width,0,stream>>>(
            first,count,reference.data(),mixed.data(),inputs.data(),responses.data(),tangents.data(),
            rhs,matrix,previous_u.data(),u.data(),work,invalid.data(),legacy_af);
    }
    template<int Width,bool Tangent>
    void face_batch(int first,UValues* rhs,StiffnessMatrix* matrix,double* work) {
        const int batch=first/batch_size,begin=surface_offsets[batch],count=surface_offsets[batch+1]-begin;
        if(!count || (grid.values && !grid.active)) return;
        const auto* faces=surface_cells.data()+begin;
        if(Width==1 || !grid.values)
            mechanical_face<1,Tangent><<<blocks(count),threads,0,stream>>>(first,count,faces,current.data(),
                surface,grid,rhs,matrix,previous_u.data(),u.data(),work,invalid.data());
        else
            mechanical_face<Width,Tangent><<<count,Width,0,stream>>>(first,count,faces,current.data(),
                surface,grid,rhs,matrix,previous_u.data(),u.data(),work,invalid.data());
    }
    template<int Width,bool Tangent>
    void integrate_batch(int first,int count,bool balance) {
        auto* rhs=balance?nullptr:mechanics.loads.data()+first;
        auto* matrix=Tangent?mechanics.matrix.data():nullptr;
        auto* work=balance?totals.data():nullptr;
        start(Tangent?7:2);
        volume_batch<Width,Tangent>(first,count,rhs,matrix,work);
        stop();
        start(5);
        face_batch<Width,Tangent>(first,rhs,matrix,work);
        stop();
    }
    template<bool Tangent>
    void dispatch_force(int first,int count,bool balance) {
        integrate_batch<hex8_default_width,Tangent>(first,count,balance);
    }
    void force_batch(int first,int count,bool tangent,bool balance) {
        if(tangent) dispatch_force<true>(first,count,balance);
        else dispatch_force<false>(first,count,balance);
        if(!balance) {
            start(4);
            mechanics.reduce(first,count,tangent,corners.data(),stream);
            stop();
        }
    }
    void download_totals(double* dest,int count) {
        cuda_check(cudaMemcpyAsync(dest,totals.data(),count*sizeof(double),cudaMemcpyDeviceToHost,stream),comm);
        cuda_check(cudaStreamSynchronize(stream),comm);
    }
};
DeviceGrid::DeviceGrid(MPI_Comm c,const std::vector<Cell>& cells,const std::vector<Rule>& rules,
          const std::vector<Temperature>& vertex,const std::vector<std::array<int,8>>& closest,
          NodalRead<1>& rt,NodalRead<3>& ru,CooSystem<1>& at,CooSystem<3>& au,double t0,bool legacy)
    : state(std::make_unique<State>(c,cells,rules,vertex,closest,rt,ru,at,au,t0,legacy)) {}
DeviceGrid::~DeviceGrid()=default;
void DeviceGrid::configure_grid(GridTraction frame,const std::vector<Point>& values) {
    auto& s=*state;
    if(!s.grid_values.data()) copy_vector(s.grid_values,s.comm,values,s.stream);
    frame.values=s.grid_values.data();
    s.grid=frame;
}
void DeviceGrid::begin(Vec t,Vec u,Vec fixed_t,Vec fixed_u,double begin,double end,AnalyticParameters parameters) {
    auto& s=*state;
    s.response_valid=false;
    s.surface={begin,end,parameters};
    s.thermal.set_mask(s.read_t.gather_masters(fixed_t),s.stream);
    s.mechanics.set_mask(s.read_u.gather_masters(fixed_u),s.stream);
    s.gather(s.read_t,t,s.previous_t);
    s.gather(s.read_u,u,s.previous_u);
    s.power.zero(s.n,s.stream);
}
bool DeviceGrid::evaluate(Vec t,Vec u,double dt,bool tangent) {
    Range range("R19/device_geometry_material");
    auto& s=*state;
    s.start(0);
    s.gather(s.read_t,t,s.t);
    s.gather(s.read_u,u,s.u);
    s.invalid.zero(1,s.stream);
    if(s.n) geometry<<<blocks(s.n),threads,0,s.stream>>>(s.n,s.x.data(),s.reference.data(),s.u.data(),s.t.data(),
                  s.nearest.data(),dt,s.current.data(),s.mixed.data(),s.inputs.data(),s.valid.data(),s.invalid.data());
    s.stop();
    // Both material buffers refer to the last successful trial from this committed history.
    // Each point must still match F and both temperatures, and the whole input must match dt.
    const bool reuse=s.response_valid && s.response_dt==dt;
    if(tangent) s.mechanics.clear(true,s.stream);
    if(tangent) {
        for(int first=0;first<s.n;first+=batch_size) {
            const int count=std::min(batch_size,s.n-first);
            s.start(8);
            material<true><<<blocks(8*count),threads,0,s.stream>>>(first,count,s.t0,s.legacy_af,s.committed.data(),s.inputs.data(),
                                 s.trial.data(),s.responses.data(),s.tangents.data(),s.valid.data(),s.invalid.data(),reuse);
            s.stop();
            s.force_batch(first,count,true,false);
        }
    } else if(s.n) {
        s.start(6);
        material<false><<<blocks(8*s.n),threads,0,s.stream>>>(0,s.n,s.t0,s.legacy_af,s.committed.data(),s.inputs.data(),
                                s.trial.data(),s.responses.data(),nullptr,s.valid.data(),s.invalid.data(),reuse);
        s.stop();
    }
    const bool ok=s.admissible();
    s.response_valid=ok;
    s.response_dt=dt;
    s.collect();
    return ok;
}
void DeviceGrid::force(double,double,bool tangent,CooTiming* timing) {
    auto& s=*state;
    Range range("R19/device_force_submit");
    const double start=timing?MPI_Wtime():0;
    if(!tangent) {
        s.mechanics.clear(false,s.stream);
        for(int first=0;first<s.n;first+=batch_size)
            s.force_batch(first,std::min(batch_size,s.n-first),false,false);
    }
    s.mechanics.submit(tangent,s.stream);
    if(timing) timing->submission+=MPI_Wtime()-start;
}
void DeviceGrid::heat(Vec t,double dt,double begin,double end,bool tangent,std::array<double,5>& energy,ThermalSurface boundary) {
    Range range("R19/device_heat");
    auto& s=*state;
    s.gather(s.read_t,t,s.t);
    s.thermal.clear(tangent,s.stream);
    s.totals.zero(5,s.stream);
    for(int first=0;first<s.n;first+=batch_size) {
        const int count=std::min(batch_size,s.n-first);
        s.start(1);
        auto integrate=[&](auto mode,auto law) {
            constexpr bool tangent_mode=decltype(mode)::value;
            thermal_element<tangent_mode,decltype(law)><<<blocks(count*heat_width),threads,0,s.stream>>>(
                first,count,s.x.data(),s.current.data(),s.reference.data(),s.mixed.data(),s.weights.data(),s.t.data(),
                s.previous_t.data(),s.power.data(),s.surface,boundary,dt,s.thermal.loads.data()+first,
                tangent_mode?s.thermal.matrix.data():nullptr,s.totals.data());
        };
        auto dispatch=[&](auto law) {
            if(tangent) integrate(std::true_type{},law);
            else integrate(std::false_type{},law);
        };
        if(s.legacy_af) dispatch(legacy_af::ThermalLaw{});
        else dispatch(jc03::ThermalLaw{});
        s.stop();
        s.start(3);
        s.thermal.reduce(first,count,tangent,s.corners.data(),s.stream);
        s.stop();
    }
    s.thermal.submit(tangent,s.stream);
    if(tangent) s.download_totals(energy.data(),4);
    s.collect();
}
std::array<double,9> DeviceGrid::finish_timing() {
    state->collect();
    auto result=state->measured;
    result[2]+=result[7];
    result[6]+=result[8];
    state->measured={};
    return result;
}
void DeviceGrid::update_heat(double dt) {
    update_heat(state->responses.data(),dt);
}
void DeviceGrid::update_heat(const jc03::Response* device_response,double dt) {
    auto& s=*state;
    if(s.n) heat_rates<<<blocks(8*s.n),threads,0,s.stream>>>(s.n,device_response,dt,s.power.data());
}
void DeviceGrid::set_temperature_mask(Vec mask) {
    auto& s=*state;
    s.thermal.set_mask(s.read_t.gather_masters(mask),s.stream);
}
std::array<double,2> DeviceGrid::work(double,double) {
    auto& s=*state;
    s.totals.zero(2,s.stream);
    for(int first=0;first<s.n;first+=batch_size)
        s.force_batch(first,std::min(batch_size,s.n-first),false,true);
    std::array<double,2> result;
    s.download_totals(result.data(),2);
    return result;
}
void DeviceGrid::accept() {
    state->response_valid=false;
    state->committed.swap(state->trial);
    state->snapshot_current=false;
}
void DeviceGrid::restore(const std::vector<jc03::History>& h) {
    auto& s=*state;
    PetscCheckAbort(h.size()==size_t(8)*s.n,s.comm,PETSC_ERR_ARG_SIZ,"Checkpoint material layout mismatch");
    s.response_valid=false;
    s.snapshot=h;
    s.committed.upload(s.snapshot.data(),h.size(),s.stream);
    cuda_check(cudaStreamSynchronize(s.stream),s.comm);
    s.snapshot_current=true;
}
const std::vector<jc03::History>& DeviceGrid::history() const {
    auto& s=*state;
    if(!s.snapshot_current) {
        if(s.n) cuda_check(cudaMemcpyAsync(s.snapshot.data(),s.committed.data(),s.snapshot.size()*sizeof(jc03::History),
                                            cudaMemcpyDeviceToHost,s.stream),s.comm);
        cuda_check(cudaStreamSynchronize(s.stream),s.comm);
        s.snapshot_current=true;
    }
    return s.snapshot;
}
}

