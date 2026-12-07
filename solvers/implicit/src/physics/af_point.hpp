#pragma once
#include "physics/jc03.hpp"
#include <Eigen/LU>
#include <algorithm>
#include <cmath>

/**
 * @file af_point.hpp
 * @brief Legacy AF（Armstrong-Frederick 非线性随动硬化 + 热膨胀）单积分点积分算法，CPU/CUDA 共用。
 */
namespace softwall::af {
using namespace jc03;
enum class Status { ok, invalid_kinematics, return_mapping_failed };

EIGEN_DEVICE_FUNC inline double interp(double t,double lo,double hi,double a,double b) {
    return a+(b-a)*std::clamp((t-lo)/(hi-lo),0.,1.);
}
EIGEN_DEVICE_FUNC inline double table(double t,double a,double b,double c) {
    return t<300?interp(t,20,300,a,b):interp(t,300,600,b,c);
}
EIGEN_DEVICE_FUNC inline double young(double t) { return interp(t,20,1200,197000,128600); }
inline constexpr double nu=.272;
EIGEN_DEVICE_FUNC inline Matrix sym(const Matrix& x) {return .5*(x+x.transpose());}
EIGEN_DEVICE_FUNC inline Matrix dev(const Matrix& x) {return x-(x.trace()/3)*Matrix::Identity();}
EIGEN_DEVICE_FUNC inline double inner(const Matrix& x,const Matrix& y) {return x.cwiseProduct(y).sum();}
EIGEN_DEVICE_FUNC inline double mises(const Matrix& x) {return std::sqrt(1.5)*dev(x).norm();}
EIGEN_DEVICE_FUNC inline double bulk(double t) {return young(t)/(3*(1-2*nu));}
EIGEN_DEVICE_FUNC inline double log_thermal_stretch(double t, double reference) {
    auto total=[](double x){return x*interp(x,-73,1200,1.04e-5,1.45e-5);};
    return total(t)-total(reference);
}

template<bool WithTangent>
EIGEN_DEVICE_FUNC inline Status point(const History& old,const Input& x,double reference,
                                      History& trial,Response& response,Tangent* tangent) {
    const Matrix& F=x.F;
    const Matrix I=Matrix::Identity(), mid=F+old.F;
    const double J=F.determinant(),t=x.temperature;
    if(!(J>.15 && old.F.determinant()>.15 && std::abs(mid.determinant())>=1e-12))
        return Status::invalid_kinematics;
    const Matrix H=mid.inverse(), A=2*(F-old.F)*H, W=.5*(A-A.transpose());
    const Matrix R=(I-.5*W).inverse(), Q=R*(I+.5*W);
    const Matrix elastic=dev(sym(Q*old.elastic_dev*Q.transpose()+A));
    const double C=table(t,421405,284420,120000), sy=table(t,530,382,197);
    const double gamma=.5*(table(t,730,508,600)+table(old.temperature,730,508,600));
    const double mu=young(t)/(2*(1+nu)),K=bulk(t);
    Matrix alpha=Matrix::Zero();
    const bool has_alpha=old.normalized_backstress.norm()>1e-16;
    if(has_alpha) alpha=C*sym(Q*old.normalized_backstress*Q.transpose());
    const Matrix s=2*mu*elastic;
    const double pressure=K*(std::log(J)-3*log_thermal_stretch(x.expansion_temperature,reference));
    Matrix normal=Matrix::Zero();
    double dp=0,decay=1,hard=0,q=0,denom=0;
    const double trial_q=mises(s-alpha);
    const bool plastic=trial_q>sy*(1+1e-10);
    if(plastic) {
        double lo=0,hi=(mises(s)+mises(alpha)+sy)/(3*mu)+1e-8;
        dp=std::clamp((trial_q-sy)/(3*mu+C),lo,hi);
        for(int it=0;it<60;++it) {
            decay=std::exp(-gamma*dp);
            hard=-(C/gamma)*std::expm1(-gamma*dp);
            const Matrix eta=s-decay*alpha;
            q=mises(eta);
            const double f=q-3*mu*dp-hard-sy;
            if(std::abs(f)<1e-11*std::max(1.,sy)) { normal=1.5*eta/q; break; }
            if(it==59) return Status::return_mapping_failed;
            if(f>0) lo=dp; else hi=dp;
            const double df=1.5*inner(eta,alpha)*gamma*decay/std::max(q,1e-20)-3*mu-C*decay;
            const double candidate=dp-f/df;
            dp=candidate>lo && candidate<hi?candidate:.5*(lo+hi);
        }
        denom=3*mu+C*decay-gamma*decay*inner(normal,alpha);
    }
    trial=old;
    trial.F=F; trial.temperature=t; trial.expansion_temperature=x.expansion_temperature;
    trial.elastic_dev=dev(elastic-dp*normal);
    trial.plastic_strain=dev(sym(Q*old.plastic_strain*Q.transpose())+dp*normal);
    trial.normalized_backstress=dev(decay*alpha+(2./3)*hard*normal)/C;
    trial.normalized_backstress_mean=(decay*C*old.normalized_backstress_mean+(hard/sy)*pressure)/((1+hard/sy)*C);
    trial.peeq+=dp;
    const Matrix sigma=2*mu*(elastic-dp*normal)+pressure*I;
    const Matrix inverse=F.inverse();
    const Matrix invT=inverse.transpose(),P=J*sigma*invT;
    if constexpr (WithTangent) for(int k=0;k<3;++k) for(int l=0;l<3;++l) {
        Matrix dF=Matrix::Zero(), dP;
        dF(k,l)=1;
        if(plastic && (!(denom>1e-10*mu) || !std::isfinite(denom) || !(q>0))) {
            const double h=2e-7*std::max(1.,std::abs(F(k,l)));
            Input plus=x,minus=x; plus.F+=h*dF; minus.F-=h*dF;
            History scratch;
            Response positive,negative;
            auto status=af::point<false>(old,plus,reference,scratch,positive,nullptr);
            if(status!=Status::ok) return status;
            status=af::point<false>(old,minus,reference,scratch,negative,nullptr);
            if(status!=Status::ok) return status;
            dP=(positive.piola-negative.piola)/(2*h);
        } else {
            const Matrix dA=(2*I-A)*dF*H;
            const Matrix dQ=.25*R*(dA-dA.transpose())*(I+Q);
            const Matrix ds=2*mu*dev(sym(dA+2*dQ*old.elastic_dev*Q.transpose()));
            Matrix dsigma=ds+K*invT(k,l)*I;
            if(plastic) {
                Matrix da=Matrix::Zero();
                if(has_alpha) da=2*C*sym(dQ*old.normalized_backstress*Q.transpose());
                const Matrix partial=ds-decay*da;
                const double dg=inner(normal,partial)/denom;
                const Matrix deta=partial+gamma*decay*dg*alpha;
                const Matrix dn=(1.5*deta-inner(normal,deta)*normal)/q;
                dsigma-=2*mu*(dg*normal+dp*dn);
            }
            dP=J*dsigma*invT+invT(k,l)*P-P*dF.transpose()*invT;
        }
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) (*tangent)(3*i+j,3*k+l)=dP(i,j);
    }
    response={sigma,P,dp,0};
    return Status::ok;
}
}
