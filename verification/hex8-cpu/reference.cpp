#include "fem/hex8.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

using namespace softwall;

namespace {
bool passed=true;
void check(const char* name,double error,double limit) {
    const bool ok=std::isfinite(error) && error<=limit;
    std::cout<<name<<" max_error="<<std::setprecision(15)<<error<<" limit="<<limit
             <<" "<<(ok?"PASS":"FAIL")<<"\n";
    passed=passed && ok;
}
void measure(double& maximum,double difference) {
    maximum=std::isfinite(difference) ? std::max(maximum,std::abs(difference)) : INFINITY;
}
}

int main() {
    // Skew affine brick: x=1+2s+t/2, y=-1+3t, z=2+4v. Volume=24.
    Corners x{},u{},direction{};
    Temperature temperature{};
    for (unsigned a=0; a<8; ++a) {
        const double s=a&1, t=(a>>1)&1, v=(a>>2)&1;
        x[a]={1+2*s+t/2,-1+3*t,2+4*v};
        const auto& p=x[a];
        u[a]={0.1*p[0]+0.3*p[1],0.2*p[1],-0.05*p[2]};
        temperature[a]=5+p[0]-2*p[1]+3*p[2];
        for (unsigned i=0; i<3; ++i) direction[a][i]=std::sin(double(3*a+i+1));
    }
    const auto rule=volume_rule(x);
    double volume=0, affine_error=0;
    for (const auto& p : rule) {
        volume+=p.weight;
        const Tensor grad_u={Point{0.1,0.3,0},Point{0,0.2,0},Point{0,0,-0.05}};
        for (unsigned i=0; i<3; ++i) {
            double g=0;
            for (unsigned a=0; a<8; ++a) g+=temperature[a]*p.gradient[a][i];
            measure(affine_error,g-Point{1,-2,3}[i]);
            for (unsigned j=0; j<3; ++j) {
                double du=0;
                for (unsigned a=0; a<8; ++a) du+=u[a][i]*p.gradient[a][j];
                measure(affine_error,du-grad_u[i][j]);
            }
        }
    }
    check("volume",std::abs(volume-24),1e-12);
    check("affine_fields",affine_error,1e-12);
    const ElasticMaterial material{4,3};
    const auto tangent=elastic_tangent(rule,material);
    double rigid_error=0;
    for (unsigned mode=0; mode<6; ++mode) {
        Corners rigid{};
        for (unsigned a=0; a<8; ++a) {
            const unsigned axis=mode%3;
            if (mode<3) rigid[a][axis]=1;
            else {
                rigid[a][(axis+1)%3]=-x[a][(axis+2)%3];
                rigid[a][(axis+2)%3]= x[a][(axis+1)%3];
            }
        }
        for (const auto& row:tangent) {
            double product=0;
            for (unsigned j=0; j<24; ++j) product+=row[j]*rigid[j/3][j%3];
            measure(rigid_error,product);
        }
    }
    check("six_rigid_modes",rigid_error,1e-12);
    const auto force=internal_force(rule,material,u);
    double elastic_work=0;
    for(unsigned a=0;a<8;++a)
        for(unsigned i=0;i<3;++i) elastic_work+=force[a][i]*u[a][i];
    // Analytic sigma=(1.6,2.2,0.7,0.9_xy); integral sigma:grad(u).
    check("elastic_virtual_work",std::abs(elastic_work-24*(.16+.44-.035+.27)),1e-12);

    constexpr double h=1e-5;
    Corners plus=u,minus=u;
    for(unsigned i=0;i<24;++i) {
        plus[i/3][i%3]+=h*direction[i/3][i%3];
        minus[i/3][i%3]-=h*direction[i/3][i%3];
    }
    const auto fplus=internal_force(rule,material,plus), fminus=internal_force(rule,material,minus);
    double fd_error=0;
    for(unsigned i=0;i<24;++i) {
        double kd=0;
        for(unsigned j=0;j<24;++j) kd+=tangent[i][j]*direction[j/3][j%3];
        measure(fd_error,(fplus[i/3][i%3]-fminus[i/3][i%3])/(2*h)-kd);
    }
    check("force_directional_derivative",fd_error,1e-8);
    const auto heat=conduction(rule,2,temperature);
    const auto thermal_matrix=conductivity_matrix(rule,2);
    double heat_work=0, thermal_error=0;
    for(unsigned a=0;a<8;++a) {
        heat_work+=temperature[a]*heat[a];
        double ax=0;
        for(unsigned b=0;b<8;++b) ax+=thermal_matrix[a][b]*temperature[b];
        measure(thermal_error,ax-heat[a]);
    }
    check("thermal_energy",std::abs(heat_work-2*24*14),1e-10);
    check("thermal_operator",thermal_error,1e-12);
    const Point traction{2,-3,4};
    const auto load=face_load(x,5,traction);
    double face_error=0;
    for(unsigned a=0;a<8;++a)
        for(unsigned i=0;i<3;++i)
            measure(face_error,load[a][i]-(a>=4 ? 1.5*traction[i] : 0));
    check("consistent_face_load",face_error,1e-12);
    return passed ? 0 : 1;
}
