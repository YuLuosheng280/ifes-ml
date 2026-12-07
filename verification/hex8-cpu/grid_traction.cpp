#include "app/grid_traction.hpp"
#include <iostream>
#include <stdexcept>

using namespace softwall;

namespace {
void check(double actual,double expected,double tolerance,const char* quantity) {
    if(std::abs(actual-expected)<=tolerance) return;
    std::cerr.precision(17);
    std::cerr<<quantity<<" expected "<<expected<<", got "<<actual<<'\n';
    throw std::runtime_error(quantity);
}

double normal_force(const Corners& force) {
    return force[4][2]+force[5][2]+force[6][2]+force[7][2];
}
}

int main() {
    std::array<Point,4> pressure{{{0,0,-2},{0,0,-2},{0,0,-2},{0,0,-2}}};
    GridTraction grid;
    grid.values=pressure.data();
    grid.nx=grid.ny=2;
    grid.dx=grid.dy=4;
    grid.limits={-4,4,-4,4};
    grid.ymin=-2;
    grid.active=true;

    Corners face{};
    face[5]={1,0,0}; face[6]={0,1,0}; face[7]={1,1,0};
    for(double edge:{-.25,GridTraction::node(0)-1e-8,GridTraction::node(0)+1e-8,.37,.99,1.,1.25}) {
        grid.ox=edge;
        const double a=std::clamp(edge,0.,1.);
        StiffnessMatrix stiffness{};
        const auto force=grid.integrate(face,&stiffness);
        const auto residual_only=grid.integrate(face,nullptr);
        check(normal_force(force),-2*(1-a),2e-13,"covered area force");
        check(force[4][2],-.5+a-.5*a*a,2e-13,"left nodal force");
        check(force[5][2],-.5*(1-a*a),2e-13,"right nodal force");
        check(normal_force(residual_only),normal_force(force),2e-13,"residual/tangent force");
        if(edge>0 && edge<1) {
            double action=0;
            for(int row=14;row<24;row+=3) for(int column=12;column<24;column+=3)
                action+=stiffness[row][column];
            check(action,2,1e-7,"cut face rigid translation tangent");
        }
    }

    // x+y >= 1 clips the unit square, then the world limit x <= 0.75 clips the triangle.
    grid.ox=1;
    grid.cosine=grid.sine=std::sqrt(.5);
    grid.limits[1]=.75;
    check(normal_force(grid.integrate(face,nullptr)),-.5625,2e-13,"rotated support and world limit");

    // Curved boundary in the bilinear face chart. The physical area is 1.25 - 0.6.
    grid.cosine=1;
    grid.sine=0;
    grid.ox=-1;
    grid.oy=.6;
    grid.ymin=0;
    grid.limits[1]=4;
    auto bilinear=face;
    bilinear[7][1]=1.5;
    check(normal_force(grid.integrate(bilinear,nullptr)),-1.3,2e-10,"bilinear face support");

    grid.oy=0;
    grid.ymin=-1;
    auto warped=face;
    warped[7][2]=.27;
    pressure[1]={.2,.7,-1.8};
    pressure[2]={.4,.3,-2.2};
    pressure[3]={.6,.9,-2.1};
    StiffnessMatrix tangent{};
    grid.integrate(warped,&tangent);
    for(int column=0;column<12;++column) {
        const auto fp=grid.integrate(grid.displaced(warped,column,1),nullptr);
        const auto fm=grid.integrate(grid.displaced(warped,column,-1),nullptr);
        for(int row=0;row<12;++row) {
            const double expected=-(fp[4+row/3][row%3]-fm[4+row/3][row%3])/(2*grid.h);
            check(tangent[row+12][column+12],expected,1e-8,"full face tangent");
        }
    }
    std::cout<<"Grid traction covered area, rotated support and face tangents passed\n";
}
