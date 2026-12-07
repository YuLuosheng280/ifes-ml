#include "execution/material_batch.hpp"
#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#endif

using namespace softwall;
using namespace softwall::jc03;
namespace {
constexpr size_t count=4096;
using Path=std::array<std::vector<Input>,4>;
Path workload() {
    Path path;
    const double amplitudes[]={.027,.018,.020,.037};
    for(size_t step=0;step<path.size();++step) {
        path[step].reserve(count);
        for(size_t i=0;i<count;++i) {
            const double a=amplitudes[step]*(.9+.2*(i%97)/96.);
            Matrix F=Matrix::Identity();
            F(0,0)=std::exp(a); F(1,1)=std::exp(-.45*a); F(2,2)=std::exp(-.55*a);
            F(0,1)=.004*(1.+step)*(i%41)/40.;
            F(2,0)=.002*(i%67)/66.;
            path[step].push_back({F,100.+35*step+(i%19),85.+20*step,.1});
        }
    }
    return path;
}
void bind_workers(int threads,bool report=false) {
    omp_set_num_threads(threads);
    int observed=0,errors=0;
    std::array<int,6> actual{};
    #pragma omp parallel reduction(+:errors)
    {
        const int worker=omp_get_thread_num();
        #pragma omp single
        observed=omp_get_num_threads();
#ifdef _WIN32
        const DWORD id=2*worker;
        if(!SetThreadAffinityMask(GetCurrentThread(),DWORD_PTR{1}<<id)) ++errors;
        actual[worker]=static_cast<int>(GetCurrentProcessorNumber());
        if(actual[worker]!=static_cast<int>(id)) ++errors;
#else
        actual[worker]=-1;
#endif
    }
    if(observed!=threads || errors) throw std::runtime_error("Worker placement mismatch");
    if(report) {
        std::cout<<"threads="<<threads<<" logical_cpus=";
        for(int i=0;i<threads;++i) std::cout<<(i?",":"")<<actual[i];
        std::cout<<"\n";
    }
}
void measure(double& maximum,double difference) {
    maximum=std::isfinite(difference) ? std::max(maximum,std::abs(difference)) : INFINITY;
}
template<class A,class B> void compare_array(double& error,const A& a,const B& b) {
    for(Eigen::Index i=0;i<a.size();++i) measure(error,a.data()[i]-b.data()[i]);
}
void compare_history(double& error,const History& a,const History& b) {
    compare_array(error,a.F,b.F);
    compare_array(error,a.elastic_dev,b.elastic_dev);
    compare_array(error,a.plastic_strain,b.plastic_strain);
    measure(error,a.peeq-b.peeq);
    measure(error,a.temperature-b.temperature);
    measure(error,a.expansion_temperature-b.expansion_temperature);
}
void verify_equal(const Path& path) {
    MaterialBatch single(count,Material{}),multi(count,Material{});
    for(size_t k=0;k<path.size();++k) {
        bind_workers(1);
        single.evaluate(path[k],true);
        bind_workers(6);
        multi.evaluate(path[k],true);
        double error=0;
        for(size_t i=0;i<count;++i) {
            compare_history(error,single.accepted()[i],multi.accepted()[i]);
            compare_history(error,single.trials()[i],multi.trials()[i]);
            const auto& a=single.responses()[i];
            const auto& b=multi.responses()[i];
            compare_array(error,a.piola,b.piola);
            compare_array(error,a.cauchy,b.cauchy);
            compare_array(error,single.tangents()[i],multi.tangents()[i]);
            measure(error,a.heat-b.heat);
            measure(error,a.delta_peeq-b.delta_peeq);
        }
        single.accept();
        multi.accept();
        for(size_t i=0;i<count;++i) compare_history(error,single.accepted()[i],multi.accepted()[i]);
        std::cout<<"step="<<k+1<<" points="<<count<<" per_field_max_difference="<<error<<"\n";
        if(error!=0) throw std::runtime_error("Single/multi-core result mismatch");
    }
}
double sample(const Path& path,int threads) {
    bind_workers(threads);
    MaterialBatch batch(count,Material{});
    // Populate and touch the tangent output buffer prior to timing. No step is accepted.
    batch.evaluate(path.front(),true);
    batch.reject();
    const auto start=std::chrono::steady_clock::now();
    for(const auto& inputs:path) {
        batch.evaluate(inputs,true);
        batch.accept();
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}
}
int main() {
    omp_set_dynamic(0);
    const auto path=workload();
    std::cout<<std::setprecision(10);
    bind_workers(1,true); bind_workers(6,true);
    verify_equal(path);
    std::array<double,5> serial{},parallel{};
    for(size_t i=0;i<serial.size();++i) {
        if(i%2==0) { serial[i]=sample(path,1); parallel[i]=sample(path,6); }
        else { parallel[i]=sample(path,6); serial[i]=sample(path,1); }
        std::cout<<"pair="<<i+1<<" wall_1_s="<<serial[i]<<" wall_6_s="<<parallel[i]<<std::endl;
    }
    std::sort(serial.begin(),serial.end());
    std::sort(parallel.begin(),parallel.end());
    const double speedup=serial[2]/parallel[2];
    std::cout<<"point_updates="<<count*path.size()<<" median_1_s="<<serial[2]
             <<" median_6_s="<<parallel[2]<<" speedup="<<speedup<<" efficiency="<<speedup/6
             <<" updates_s_1="<<count*path.size()/serial[2]<<" updates_s_6="<<count*path.size()/parallel[2]<<"\n";
}
