#include "fem/mean_dilatation.hpp"
#include "physics/material.hpp"
#include <iostream>
#include <cmath>
#include <stdexcept>
using namespace softwall;
int main() {
    Corners x{},u{};
    for(int a=0;a<8;++a) for(int d=0;d<3;++d) x[a][d]=(a>>d)&1;
    x[7][0]+=.13;x[7][2]+=.21;
    u[7]={.02,.009,-.005};u[5]={-.006,.001,.005};
    const auto rule=volume_rule(x);
    LegacyAF af;
    StiffnessMatrix K{};
    auto assemble=[&](const Corners& displacement,StiffnessMatrix* k) {
        MeanDilatation mix(rule,deformation_gradients(rule,displacement));
        jc03::Input inputs[8];
        jc03::Response r[8];jc03::Tangent D[8];jc03::History trial;
        for(int q=0;q<8;++q) {
            inputs[q]={mix.projected[q],20.+3*q,30.5,1e-6};
            r[q]=af.evaluate(af.initial(),inputs[q],trial,k?&D[q]:nullptr);
        }
        Corners f{};mix.assemble(rule,inputs,r,k?D:nullptr,f,k);return f;
    };
    assemble(u,&K);
    double diff=0,scale=0;
    for(int j=0;j<24;++j) {
        auto lo=u,hi=u;
        const double h=1e-7;
        lo[j/3][j%3]-=h;hi[j/3][j%3]+=h;
        auto a=assemble(lo,nullptr),b=assemble(hi,nullptr);
        for(int i=0;i<24;++i) {
            double fd=(b[i/3][i%3]-a[i/3][i%3])/(2*h);
            diff+=std::pow(fd-K[i][j],2);scale+=fd*fd;
        }
    }
    const double relative=std::sqrt(diff/scale);
    std::cout<<"AF distorted full Hex8 element tangent rel="<<relative<<std::endl;
    if(!(relative<2e-6)) throw std::runtime_error("Mixed Hex8 tangent mismatch");
    const auto vertices=volume_rule(x,1.);
    // At corner 7 the physical tangents in [0,1]^3 are x7-x6,x7-x5,x7-x3.
    const double w=(1+.13+.21)/8;
    if(std::abs(vertices[7].weight-w)>1e-14 || vertices[7].shape[7]!=1.)
        throw std::runtime_error("Wrong distorted Hex8 trapezoid weight");
}

