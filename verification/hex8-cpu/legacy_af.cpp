#include "physics/material.hpp"
#include <Eigen/LU>
#include <iostream>
#include <stdexcept>
#include <cmath>
using namespace softwall;
using namespace jc03;
int main() {
    LegacyAF af(20);
    const double mu=197000./(2*1.272),C=421405,gamma=730,sy=530;
    auto start=af.initial();
    double maximum=0;
    for(double shear:{.01,.009,.018}) {
        Input x{Matrix::Identity(),20,20,5e-7};
        x.F(0,1)=shear;
        History trial,scratch; Tangent D;
        const auto r=af.evaluate(start,x,trial,&D);
        for(int k=0;k<3;++k) for(int l=0;l<3;++l) {
            const double h=1e-7;
            auto plus=x,minus=x; plus.F(k,l)+=h; minus.F(k,l)-=h;
            const Matrix a=af.evaluate(start,plus,scratch).piola;
            const Matrix b=af.evaluate(start,minus,scratch).piola;
            const Matrix fd=(a-b)/(2*h);
            const Eigen::Matrix<double,3,3,Eigen::RowMajor> analytic=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(Eigen::Matrix<double,9,1>(D.col(3*k+l)).data());
            maximum=std::max(maximum,(fd-analytic).norm()/std::max(1.,fd.norm()));
        }
        const bool yields=shear!=.009;
        if(yields!=(trial.peeq>start.peeq) || r.heat!=0 || (af.cauchy(trial)-r.cauchy).norm()>1e-8)
            throw std::runtime_error("AF branch or history mismatch");
        if(yields && std::abs(std::sqrt(1.5)*(r.cauchy-r.cauchy.trace()/3*Matrix::Identity()-C*trial.normalized_backstress).norm()-sy)>1e-7)
            throw std::runtime_error("AF endpoint violates yield surface");
        if(shear==.01) {
            const double residual=std::sqrt(3.)*mu*shear-3*mu*trial.peeq-(C/gamma)*(-std::expm1(-gamma*trial.peeq))-sy;
            if(std::abs(residual)>1e-7) throw std::runtime_error("First shear increment violates analytic scalar equation");
        }
        std::cout<<"AF shear="<<shear<<" dp="<<r.delta_peeq<<" peeq="<<trial.peeq<<" backstress="<<C*trial.normalized_backstress.norm()<<" tangent_rel="<<maximum<<std::endl;
        start=trial;
    }
    Input thermal{Matrix::Identity(),300,200,1e-6};
    const auto response=af.evaluate(af.initial(),thermal,start);
    double log_stretch=200*(1.04e-5+(1.45e-5-1.04e-5)*273/1273.)-20*(1.04e-5+(1.45e-5-1.04e-5)*93/1273.);
    if(std::abs(response.cauchy.trace()/3+3*LegacyAF::bulk(300)*log_stretch)>1e-8 || maximum>3e-6)
        throw std::runtime_error("AF temperature sampling or tangent mismatch");
}

