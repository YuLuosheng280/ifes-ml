#pragma once
#include "fem/hex8_mapping.hpp"

/**
 * @file heat_element.hpp
 * @brief 瞬态热传导 Hex8 单元积分：集总/一致热容、热导率矩阵、塑性生热及表面对流/热流组装（CPU/CUDA 共用）。
 */
namespace softwall {
EIGEN_DEVICE_FUNC inline double interpolate(const Temperature& shape,const Temperature& t) {
    double value=0;
    for(int a=0;a<8;++a) value+=shape[a]*t[a];
    return value;
}
template<class Law>
EIGEN_DEVICE_FUNC inline double heat_storage(const Law& law,double t,double old,double w) {
    return w*law.capacity(t)*(t-old);
}
template<class Law>
EIGEN_DEVICE_FUNC inline double heat_mass_tangent(const Law& law,double t,double old,double w,double dt) {
    return w*(law.capacity(t)+law.capacity_derivative(t)*(t-old))/dt;
}
EIGEN_DEVICE_FUNC inline double heat_diffusion_entry(double k,double dk,double projection,
        const Point& a,const Point& b,double shape_b,double weight) {
    return weight*(k*hex8::dot(a,b)+dk*projection*shape_b);
}
template<class Law>
EIGEN_DEVICE_FUNC inline void heat_element(const std::array<VolumePoint,8>& geometry,
        const std::array<VolumePoint,8>& reference,const Temperature& temperature,
        const Temperature& previous,const Temperature& vertex_weights,const Temperature& power,
        const Temperature& ext,const Temperature& film,const Temperature& film_diag,
        double dt,bool lump,const Law& law,Temperature& rhs,ConductivityMatrix* matrix,
        std::array<double,5>& energy) {
    rhs=ext;
    for(int a=0;a<8;++a) {
        energy[1]+=ext[a];energy[3]-=film[a];rhs[a]+=film[a];
        if(matrix) (*matrix)[a][a]+=film_diag[a];
    }
    for(int q=0;q<8;++q) {
        const auto& p=geometry[q];const auto& ref=reference[q];
        const double T=interpolate(p.shape,temperature);
        const double Tc=lump?temperature[q]:T;
        const double old=lump?previous[q]:interpolate(ref.shape,previous);
        const double wc=lump?vertex_weights[q]:ref.weight;
        const double k=law.conductivity(T);
        const double dk=law.conductivity_derivative(T);
        const double stored=heat_storage(law,Tc,old,wc),mass=heat_mass_tangent(law,Tc,old,wc,dt);
        Point grad{};
        for(int a=0;a<8;++a) for(int d=0;d<3;++d) grad[d]+=temperature[a]*p.gradient[a][d];
        energy[0]+=stored;energy[2]+=ref.weight*power[q];
        for(int a=0;a<8;++a) {
            const double Na=lump?double(a==q):ref.shape[a],projection=hex8::dot(p.gradient[a],grad);
            rhs[a]+=ref.shape[a]*ref.weight*power[q]-Na*stored/dt-p.weight*k*projection;
            if(matrix) for(int b=0;b<8;++b) {
                const double Nb=lump?double(b==q):ref.shape[b];
                (*matrix)[a][b]+=Na*mass*Nb+heat_diffusion_entry(k,dk,projection,p.gradient[a],p.gradient[b],p.shape[b],p.weight);
            }
        }
    }
}
}
