#include "execution/material_batch.hpp"
#include "fem/finite_hex8.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace softwall;
using namespace softwall::jc03;
namespace {
constexpr double G=210000./2.6, K=175000;
bool passed=true;
void check(const char* name,double error,double limit) {
    const bool ok=std::isfinite(error) && error<=limit;
    std::cout<<name<<" error="<<error<<" limit="<<limit<<(ok?" PASS":" FAIL")<<"\n";
    passed &= ok;
}
void accumulate(double& maximum,double value) {
    maximum=std::isfinite(value) ? std::max(maximum,std::abs(value)) : INFINITY;
}
template<class Derived>
double norm(const Eigen::MatrixBase<Derived>& a) {
    return a.allFinite() ? a.cwiseAbs().maxCoeff() : INFINITY;
}
double history_error(const History& a,const History& b) {
    double error=0;
    for(double v:{norm(a.F-b.F),norm(a.plastic_strain-b.plastic_strain),norm(a.elastic_dev-b.elastic_dev),
                  a.peeq-b.peeq,a.temperature-b.temperature,a.expansion_temperature-b.expansion_temperature})
        accumulate(error,v);
    return error;
}
struct Step {
    const char* name;
    double dp;           // Prescribed forward plastic increment.
    double elastic;      // Prescribed axial elastic log strain for an elastic step.
    double temp,expansion,dt,volume,angle;
};
void material_test() {
    const Step path[]={
        {"elastic_load",0,.002,25,25,.1,.0003,0},
        {"plastic_load",.012,0,140,110,.04,.0009,.18},
        {"elastic_unload",0,-.001,95,83,.1,-.0002,-.12},
        {"elastic_reload",0,.0025,105,125,.1,.0003,.27},
        {"plastic_reload",.008,0,320,275,20.,.0011,.49}
    };
    const Eigen::Vector3d direction(1,-.5,-.5);
    Material model;
    MaterialBatch batch(1,model);
    double p=0;
    for(const auto& s:path) {
        const History start=batch.accepted().front();
        const auto axis=Eigen::Vector3d(1,2,3).normalized();
        const Matrix Q=Eigen::AngleAxisd(s.angle,axis).toRotationMatrix();
        const Matrix N=Q*direction.asDiagonal()*Q.transpose();
        p+=s.dp;
        double elastic=s.elastic, de_daxial=1;
        if(s.dp>0) {
            const double temp=1-std::pow((s.temp-25)/1331,1.2);
            const double hard=1200+1284*std::pow(p,.54);
            const double rate=1+.006*std::log(std::max(1.,s.dp/(s.dt*.001)));
            elastic=hard*rate*temp/(3*G);
            const double slope=temp*(1284*.54*std::pow(p,-.46)*rate+
                    (s.dp>s.dt*.001 ? hard*.006/s.dp : 0));
            de_daxial=slope/(3*G+slope);
        }
        const Eigen::Vector3d stretch=((p+elastic)*direction.array()+s.volume/3).exp();
        const Input in{Q*stretch.asDiagonal(),s.temp,s.expansion,s.dt};
        const double J=std::exp(s.volume);
        const Matrix sigma=2*G*elastic*N+K*(s.volume-3*1.2e-5*(s.expansion-25))*Matrix::Identity();
        const Matrix invT=Q*stretch.cwiseInverse().asDiagonal();
        const Matrix exactP=J*sigma*invT;
        const double heat=.9*J*3*G*elastic*s.dp;
        History expected;
        expected.F=in.F;
        expected.elastic_dev=elastic*N;
        expected.plastic_strain=p*N;
        expected.peeq=p;
        expected.temperature=s.temp;
        expected.expansion_temperature=s.expansion;
        std::cout<<"step="<<s.name<<" expected_dp="<<s.dp<<" expected_peeq="<<p<<"\n";
        batch.evaluate({in},true);
        const auto response=batch.responses()[0];
        const auto tangent=batch.tangents()[0];
        const auto trial=batch.trials()[0];
        check("prescribed_plastic_branch",(response.delta_peeq>0)!=(s.dp>0),0);
        check("start_after_evaluate",history_error(batch.accepted()[0],start),0);
        check("trial_all_fields",history_error(trial,expected),2e-12);
        check("dp",std::abs(response.delta_peeq-s.dp),2e-12);
        check("cauchy_MPa",norm(response.cauchy-sigma),2e-7);
        check("piola_MPa",norm(response.piola-exactP),2e-7);
        check("plastic_heat_MJ_per_m3",std::abs(response.heat-heat),2e-8);

        const Matrix dF=Q*(stretch.array()*direction.array()).matrix().asDiagonal();
        const Matrix dstress=2*G*de_daxial*N;
        const Matrix dP=J*(dstress*invT-sigma*invT*dF.transpose()*invT);
        Matrix action=Matrix::Zero();
        for(int i=0;i<3;++i) for(int j=0;j<3;++j)
            for(int k=0;k<3;++k) for(int l=0;l<3;++l) action(i,j)+=tangent(3*i+j,3*k+l)*dF(k,l);
        check("analytic_axial_tangent_MPa",norm(action-dP),.03);

        // A four-sample derivative of the complete residual, using a distinct step.
        double error=0;
        constexpr double h=8e-6;
        for(int col=0;col<9;++col) {
            Matrix samples[4];
            int index=0;
            for(int offset:{-2,-1,1,2}) {
                auto shifted=in;
                shifted.F(col/3,col%3)+=offset*h;
                History discarded;
                samples[index++]=model.evaluate(start,shifted,discarded).piola;
            }
            const Matrix fd=(samples[0]-8*samples[1]+8*samples[2]-samples[3])/(12*h);
            for(int row=0;row<9;++row) accumulate(error,tangent(row,col)-fd(row/3,row%3));
        }
        check("all_81_tangent_entries_MPa",error,.03);

        auto alternate=in;
        alternate.F(0,1)+=.017;
        batch.evaluate({alternate},false);
        const double changed=norm(batch.trials()[0].elastic_dev-trial.elastic_dev);
        check("alternate_trial_distinct",changed>1e-6 ? 0 : 1,0);
        batch.reject();
        bool blocked=false;
        try {batch.accept();} catch(const std::logic_error&) {blocked=true;}
        check("rejected_trial_ineligible",!blocked,0);
        check("start_after_reject",history_error(batch.accepted()[0],start),0);
        batch.evaluate({in},false);
        check("retry_all_fields",history_error(batch.trials()[0],trial),0);
        check("retry_piola",norm(batch.responses()[0].piola-response.piola),0);
        check("retry_heat",std::abs(batch.responses()[0].heat-response.heat),0);
        batch.accept();
        check("committed_all_fields",history_error(batch.accepted()[0],trial),0);
    }

    MaterialBatch pair(2,model);
    Input valid{Matrix::Identity(),25,25,.1};
    valid.F(0,0)=1.02;
    auto invalid=valid;
    invalid.temperature=1356;
    bool failed=false,blocked=false;
    try {pair.evaluate({valid,invalid},true);} catch(const std::domain_error&) {failed=true;}
    try {pair.accept();} catch(const std::logic_error&) {blocked=true;}
    check("failed_batch_uncommitted",!failed || !blocked,0);
    for(const auto& old:pair.accepted()) check("failed_batch_start",history_error(old,model.initial()),0);
    pair.evaluate({valid,valid},true);
    pair.accept();
    check("failed_batch_retry",pair.accepted()[0].peeq>0 && pair.accepted()[1].peeq==pair.accepted()[0].peeq ? 0 : 1,0);
}

void element_test() {
    Corners x{},u{};
    for(int a=0;a<8;++a) {
        x[a]={double(a&1),double((a>>1)&1),double((a>>2)&1)};
        const auto& p=x[a];
        u[a]={.035*p[0]+.009*p[1]*p[2],-.013*p[1]+.005*p[0]*p[2],-.009*p[2]};
    }
    const auto rule=volume_rule(x);
    MaterialBatch batch(8,Material{});
    auto evaluate=[&](const Corners& disp,bool stiffness) {
        const auto gradients=deformation_gradients(rule,disp);
        std::vector<Input> values;
        for(int q=0;q<8;++q) values.push_back({gradients[q],140.+q,100.+q,.07});
        batch.evaluate(values,stiffness);
        return reference_internal_force(rule,batch.responses().data());
    };
    Corners preload=u;
    for(auto& v:preload) for(double& component:v) component*=.5;
    evaluate(preload,false);
    batch.accept();
    evaluate(u,true);
    for(const auto& v:batch.responses()) check("element_plastic_point",v.delta_peeq>0 ? 0 : 1,0);
    const auto tangent=reference_material_tangent(rule,batch.tangents().data());
    double error=0;
    constexpr double h=2e-6;
    for(int col=0;col<24;++col) {
        auto plus=u,minus=u;
        plus[col/3][col%3]+=h;
        minus[col/3][col%3]-=h;
        const auto fplus=evaluate(plus,false),fminus=evaluate(minus,false);
        for(int row=0;row<24;++row)
            accumulate(error,tangent[row][col]-(fplus[row/3][row%3]-fminus[row/3][row%3])/(2*h));
    }
    check("hex8_all_576_tangent_entries_N_per_mm",error,.03);
}
}
int main() {
    std::cout<<std::setprecision(14);
    material_test();
    element_test();
    return passed ? 0 : 1;
}
