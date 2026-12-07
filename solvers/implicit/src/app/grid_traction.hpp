#pragma once
#include "fem/hex8.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

/**
 * @file grid_traction.hpp
 * @brief 移动表载荷的受载区域积分和随形面力切线（CPU/CUDA 共用）。
 */
namespace softwall {
struct GridTraction {
    const Point* values=nullptr;
    int nx=0,ny=0;
    double dx=0,dy=0,ymin=0,ox=0,oy=0,cosine=1,sine=0,h=1e-7;
    std::array<double,4> limits{};
    bool active=false;

    using Load=std::array<double,12>;
    static constexpr int order=8;
    static constexpr int samples=order*order;

    struct Edge {
        // The inside of an edge is a(t) + b(t)*s >= 0 on the reference face.
        double a,at,b,bt;
    };
    struct Region {
        static constexpr int max_edges=8;
        // Endpoints, three roots per edge and two roots per pair of edges.
        std::array<double,2+3*max_edges+max_edges*(max_edges-1)> breaks;
        std::array<Edge,max_edges> edges;
        int count,size;

        EIGEN_DEVICE_FUNC bool empty() const { return size==0; }
        EIGEN_DEVICE_FUNC bool full() const { return count==0; }

        EIGEN_DEVICE_FUNC void split(double t) {
            if(!(t>0 && t<1)) return;
            int i=0;
            while(i<size && breaks[i]<t) ++i;
            if(breaks[i]==t) return;
            for(int j=size;j>i;--j) breaks[j]=breaks[j-1];
            breaks[i]=t;
            ++size;
        }

        EIGEN_DEVICE_FUNC void split_at_roots(double c,double b,double a) {
            if(a==0) {
                if(b!=0) split(-c/b);
                return;
            }
            const double disc=b*b-4*a*c;
            if(disc<0) return;
            const double q=-.5*(b+std::copysign(std::sqrt(disc),b));
            if(q!=0) {
                split(q/a);
                split(c/q);
            } else split(-b/(2*a));
        }

        EIGEN_DEVICE_FUNC void bounds(double t,double& lo,double& hi) const {
            lo=0;
            hi=1;
            for(int i=0;i<count;++i) {
                const auto& e=edges[i];
                const double a=e.a+e.at*t,b=e.b+e.bt*t;
                if(b>0) lo=std::max(lo,-a/b);
                else if(b<0) hi=std::min(hi,-a/b);
                else if(a<0) {
                    hi=lo;
                    return;
                }
            }
        }
    };

    EIGEN_DEVICE_FUNC Region region(const Corners& x) const {
        Region r{};
        if(!active) return r;
        double signed_distance[Region::max_edges][4];
        for(int i=0;i<4;++i) {
            const auto& p=x[i+4];
            const double tx=cosine*(p[0]-ox)+sine*(p[1]-oy);
            const double ty=-sine*(p[0]-ox)+cosine*(p[1]-oy)-ymin;
            signed_distance[0][i]=tx;
            signed_distance[1][i]=(nx-1)*dx-tx;
            signed_distance[2][i]=ty;
            signed_distance[3][i]=(ny-1)*dy-ty;
            signed_distance[4][i]=p[0]-limits[0];
            signed_distance[5][i]=limits[1]-p[0];
            signed_distance[6][i]=p[1]-limits[2];
            signed_distance[7][i]=limits[3]-p[1];
        }
        for(const auto& d:signed_distance) {
            const double lo=std::min(std::min(d[0],d[1]),std::min(d[2],d[3]));
            const double hi=std::max(std::max(d[0],d[1]),std::max(d[2],d[3]));
            if(lo>0 || (lo==0 && hi==0)) continue;
            if(hi<=0) return r;
            const double at=d[2]-d[0],b=d[1]-d[0];
            r.edges[r.count++]={d[0],at,b,(d[3]-d[2])-b};
        }
        r.breaks[0]=0;
        r.breaks[1]=1;
        r.size=2;
        for(int i=0;i<r.count;++i) {
            const auto& e=r.edges[i];
            r.split_at_roots(e.a,e.at,0);
            r.split_at_roots(e.a+e.b,e.at+e.bt,0);
            r.split_at_roots(e.b,e.bt,0);
            for(int j=0;j<i;++j) {
                const auto& f=r.edges[j];
                // Bounds exchange their order where their s coordinates coincide.
                r.split_at_roots(e.a*f.b-f.a*e.b,
                    e.a*f.bt+e.at*f.b-f.a*e.bt-f.at*e.b,e.at*f.bt-f.at*e.bt);
            }
        }
        return r;
    }

    EIGEN_DEVICE_FUNC static double node(int n) {
        constexpr double nodes[order]={.0198550717512319,.101666761293187,.237233795041836,.408282678752175,
                                       .591717321247825,.762766204958164,.898333238706813,.980144928248768};
        return nodes[n];
    }

    EIGEN_DEVICE_FUNC static double weight(int n) {
        constexpr double weights[order]={.0506142681451881,.111190517226687,.156853322938944,.181341891689181,
                                         .181341891689181,.156853322938944,.111190517226687,.0506142681451881};
        return weights[n];
    }

    EIGEN_DEVICE_FUNC Point interpolate(const Point& p,Point* gradient) const {
        // Quadrature points are inside the support. The clamp bounds table indices at roundoff.
        const double x=std::clamp((cosine*(p[0]-ox)+sine*(p[1]-oy))/dx,0.,double(nx-1));
        const double y=std::clamp((-sine*(p[0]-ox)+cosine*(p[1]-oy)-ymin)/dy,0.,double(ny-1));
        const int i=std::min(int(x),nx-2),j=std::min(int(y),ny-2);
        const double a=x-i,b=y-j;
        const auto* q=values+i*ny+j;
        Point v{};
        for(int d=0;d<3;++d)
            v[d]=(1-a)*((1-b)*q[0][d]+b*q[1][d])+a*((1-b)*q[ny][d]+b*q[ny+1][d]);
        if(gradient) {
            Point tx{},ty{};
            for(int d=0;d<3;++d) {
                tx[d]=((1-b)*(q[ny][d]-q[0][d])+b*(q[ny+1][d]-q[1][d]))/dx;
                ty[d]=((1-a)*(q[1][d]-q[0][d])+a*(q[ny+1][d]-q[ny][d]))/dy;
            }
            for(int d=0;d<2;++d) {
                const double cx=d==0?cosine:sine,cy=d==0?-sine:cosine;
                const double gx=cx*tx[0]+cy*ty[0],gy=cx*tx[1]+cy*ty[1];
                gradient[d]={cosine*gx-sine*gy,sine*gx+cosine*gy,cx*tx[2]+cy*ty[2]};
            }
            gradient[2]={};
        }
        return {cosine*v[0]-sine*v[1],sine*v[0]+cosine*v[1],v[2]};
    }

    struct FacePoint {
        double shape[4], weight, jac;
        Point traction;
        double area_derivative[12];
        Point gradient[3];
    };

    template<bool Tangent>
    EIGEN_DEVICE_FUNC void quadrature(const Corners& x,double s,double t,double w,FacePoint& point) const {
        using V=Eigen::Vector3d;
        point.weight=w;
        const double N[]={(1-s)*(1-t),s*(1-t),(1-s)*t,s*t};
        const double Ns[]={t-1,1-t,-t,t},Nt[]={s-1,-s,1-s,s};
        V gs=V::Zero(),gt=V::Zero();
        Point pos{};
        for(int a=0;a<4;++a) {
            point.shape[a]=N[a];
            const Eigen::Map<const V> vertex(x[a+4].data());
            gs+=Ns[a]*vertex;
            gt+=Nt[a]*vertex;
            for(int d=0;d<3;++d) pos[d]+=N[a]*vertex[d];
        }
        const V area=gs.cross(gt);
        point.jac=area.norm();
        point.traction=interpolate(pos,Tangent?point.gradient:nullptr);
        if constexpr(Tangent) {
            const V normal=area/point.jac;
            for(int d=0;d<3;++d) {
                const V axis=V::Unit(d);
                for(int b=0;b<4;++b)
                    point.area_derivative[3*b+d]=normal.dot(Ns[b]*axis.cross(gt)+Nt[b]*gs.cross(axis));
            }
        }
    }

    template<bool Tangent>
    EIGEN_DEVICE_FUNC void quadrature(const Corners& x,int q,FacePoint& point) const {
        const int i=q%order,j=q/order;
        quadrature<Tangent>(x,node(i),node(j),weight(i)*weight(j),point);
    }

    EIGEN_DEVICE_FUNC static double force_entry(const FacePoint& p,int row) {
        return p.weight*p.shape[row/3]*p.jac*p.traction[row%3];
    }

    EIGEN_DEVICE_FUNC static double tangent_entry(const FacePoint& p,int row,int column) {
        const int a=row/3,c=row%3,b=column/3,d=column%3;
        return p.weight*p.shape[a]*(p.area_derivative[column]*p.traction[c]+
                   p.jac*p.shape[b]*p.gradient[d][c]);
    }

    EIGEN_DEVICE_FUNC Load force_part(const Corners& x,const Region& r,int first,int stride) const {
        Load load{};
        for(int k=0;k+1<r.size;++k) {
            const double t0=r.breaks[k],dt=r.breaks[k+1]-t0;
            for(int q=first;q<samples;q+=stride) {
                const int i=q%order,j=q/order;
                const double t=t0+dt*node(j);
                double lo,hi;
                r.bounds(t,lo,hi);
                if(hi<=lo) continue;
                const double ds=hi-lo;
                FacePoint p;
                quadrature<false>(x,lo+ds*node(i),t,ds*dt*weight(i)*weight(j),p);
                for(int row=0;row<12;++row) load[row]+=force_entry(p,row);
            }
        }
        return load;
    }

    EIGEN_DEVICE_FUNC Corners displaced(const Corners& x,int column,double sign) const {
        auto trial=x;
        trial[4+column/3][column%3]+=sign*h;
        return trial;
    }

    EIGEN_DEVICE_FUNC Corners integrate(const Corners& x,StiffnessMatrix* k) const {
        Corners force{};
        const auto r=region(x);
        if(r.empty()) return force;
        if(!k || !r.full()) {
            const auto load=force_part(x,r,0,1);
            for(int row=0;row<12;++row) force[4+row/3][row%3]=load[row];
            if(k) for(int column=0;column<12;++column) {
                const auto plus=displaced(x,column,1),minus=displaced(x,column,-1);
                const auto fp=force_part(plus,region(plus),0,1),fm=force_part(minus,region(minus),0,1);
                for(int row=0;row<12;++row) (*k)[12+row][12+column]-=(fp[row]-fm[row])/(2*h);
            }
            return force;
        }

        for(int q=0;q<samples;++q) {
            FacePoint p;
            quadrature<true>(x,q,p);
            for(int row=0;row<12;++row) {
                force[4+row/3][row%3]+=force_entry(p,row);
                for(int column=0;column<12;++column)
                    (*k)[12+row][12+column]-=tangent_entry(p,row,column);
            }
        }
        return force;
    }
};
}
