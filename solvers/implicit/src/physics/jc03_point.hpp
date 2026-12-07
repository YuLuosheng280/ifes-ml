#pragma once
#include "physics/jc03.hpp"
#include <limits>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>

/**
 * @file jc03_point.hpp
 * @brief JC03 单积分点有限变形弹塑性本构积分（CPU/CUDA 共用，纯设备端可内联实现）。
 *
 * 包含弹性试算、对数应变谱分解、Johnson-Cook 屈服面径向返回迭代、
 * 第一 Piola-Kirchhoff 应力及解析/差分材料切线 dP/dF 计算。
 */
namespace softwall::jc03 {
enum class Status {ok,kinematics,temperature,stretch,damage,radial_return};
constexpr double shear=210000./2.6;
constexpr double bulk=210000./1.2;
EIGEN_DEVICE_FUNC inline double strength(double peeq,double rate,double thermal_factor) {
    return (1200+1284*std::pow(peeq,.54))*(1+.006*std::log(std::max(1.,rate/.001)))*thermal_factor;
}
EIGEN_DEVICE_FUNC inline double plastic_step(double q,double p,double dt,double thermal_factor) {
    if (dt==0 || q<=strength(p,0,thermal_factor)+1e-9) return 0;
    double lower=0,upper=q/(3*shear);
    for(int it=0;it<80;++it) {
        const double dp=.5*(lower+upper);
        const double residual=q-3*shear*dp-strength(p+dp,dp/dt,thermal_factor);
        if(std::abs(residual)<1e-9 || upper-lower<2e-16) return dp;
        if(residual>0) lower=dp;
        else upper=dp;
    }
    return -1.;
}
EIGEN_DEVICE_FUNC inline Matrix stress(const History& h,double reference) {
    Matrix sigma=2*shear*h.elastic_dev;
    sigma.diagonal().array()+=bulk*(std::log(h.F.determinant())-3*1.2e-5*(h.expansion_temperature-reference));
    return sigma;
}
// Cyclic Jacobi rotations for the real, symmetric 3x3 left stretch tensor.
EIGEN_DEVICE_FUNC inline bool diagonalize(Matrix& a,Matrix& axes) {
    const double threshold=4*std::numeric_limits<double>::epsilon()*a.cwiseAbs().maxCoeff();
    for(int sweep=0;sweep<16;++sweep) {
        bool converged=true;
        for(int p=0;p<2;++p) for(int q=p+1;q<3;++q) {
            const double off=a(p,q);
            if(std::abs(off)<=threshold) continue;
            converged=false;
            const double tau=(a(q,q)-a(p,p))/(2*off);
            const double t=std::copysign(1.,tau)/(std::abs(tau)+std::hypot(1.,tau));
            const double c=1/std::sqrt(1+t*t),s=t*c;
            a(p,p)-=t*off;
            a(q,q)+=t*off;
            a(p,q)=a(q,p)=0;
            const int k=3-p-q;
            const double first=a(k,p),second=a(k,q);
            a(k,p)=a(p,k)=c*first-s*second;
            a(k,q)=a(q,k)=s*first+c*second;
            for(int row=0;row<3;++row) {
                const double u=axes(row,p),v=axes(row,q);
                axes(row,p)=c*u-s*v;
                axes(row,q)=s*u+c*v;
            }
        }
        if(converged) return true;
    }
    return false;
}
struct StretchFrame {
    Matrix axes;
    Eigen::Array3d stretches;
};
EIGEN_DEVICE_FUNC inline bool stretch_frame(const Matrix& relative,StretchFrame& frame) {
    Matrix left_square=relative*relative.transpose();
    frame.axes.setIdentity();
    if(!diagonalize(left_square,frame.axes)) return false;
    const auto eigenvalues=left_square.diagonal().eval();
    if(!(eigenvalues.minCoeff()>0)) return false;
    frame.stretches=eigenvalues.array().sqrt();
    return true;
}
EIGEN_DEVICE_FUNC inline Status integrate(const History& start,const Input& in,double reference,History& trial,Response& result,
                                         StretchFrame* tangent_frame=nullptr,bool plastic_frame=false) {
    const double J=in.F.determinant();
    if(!(J>.15) || !(start.F.determinant()>.15))
        return Status::kinematics;
    if(!(in.temperature<1356) || !(in.dt>=0) || !std::isfinite(in.expansion_temperature))
        return Status::temperature;
    const Matrix inverse_start=start.F.inverse();
    const Matrix relative=in.F*inverse_start;
    StretchFrame frame;
    if(!stretch_frame(relative,frame)) return Status::stretch;
    const auto& axes=frame.axes;
    const auto& stretches=frame.stretches;
    const Matrix rotation=axes*stretches.inverse().matrix().asDiagonal()*axes.transpose()*relative;
    Matrix increment=axes*stretches.log().matrix().asDiagonal()*axes.transpose();
    increment.diagonal().array()-=increment.trace()/3;
    const Matrix predictor=rotation*start.elastic_dev*rotation.transpose()+increment;
    const double q=2*shear*std::sqrt(1.5*predictor.squaredNorm());
    const double theta=std::clamp((in.temperature-25)/1331.,0.,1.);
    const double dp=plastic_step(q,start.peeq,in.dt,1-std::pow(theta,1.2));
    if(dp<0) return Status::radial_return;
    if(start.peeq+dp>=.7) return Status::damage;
    Matrix plastic_increment=Matrix::Zero();
    if(dp>0) plastic_increment=(3*shear*dp/q)*predictor;
    trial.F=in.F;
    trial.temperature=in.temperature;
    trial.expansion_temperature=in.expansion_temperature;
    trial.peeq=start.peeq+dp;
    trial.elastic_dev=predictor-plastic_increment;
    trial.plastic_strain=rotation*start.plastic_strain*rotation.transpose()+plastic_increment;
    result.delta_peeq=dp;
    result.cauchy=stress(trial,reference);
    const Matrix inverse=in.F.inverse();
    result.piola=J*result.cauchy*inverse.transpose();
    result.heat=.9*J*result.cauchy.cwiseProduct(plastic_increment).sum();
    if(tangent_frame && (dp==0 || plastic_frame)) *tangent_frame=frame;
    return Status::ok;
}
// 固定温度与步初历史，对 JC03 弹性或已收敛径向返回方程求一致解析切线 dP/dF（CPU/CUDA 共用）。
template<bool Plastic>
EIGEN_DEVICE_FUNC inline void point_tangent(const Input& in,const History& trial,const Response& response,
                                           const StretchFrame& frame,Tangent& tangent,const History* start) {
    const auto& Q=frame.axes;
    const auto& stretches=frame.stretches;
    const auto lambda=stretches.square().eval();
    const auto log_stretches=stretches.log().eval();
    Matrix rotated_history;
    Matrix rotated_predictor;
    double radial=1.,radial_slope=0.;
    if constexpr(Plastic) {
        const Matrix relative=in.F*start->F.inverse();
        const Matrix local_rotation=stretches.inverse().matrix().asDiagonal()*Q.transpose()*relative;
        rotated_history=local_rotation*start->elastic_dev*local_rotation.transpose();
        rotated_predictor=rotated_history;
        rotated_predictor.diagonal().array()+=log_stretches-log_stretches.mean();
        const double q=2*shear*std::sqrt(1.5*rotated_predictor.squaredNorm());
        const double dp=response.delta_peeq;
        const double end_peeq=start->peeq+dp;
        const double rate=dp/in.dt;
        const double theta=std::clamp((in.temperature-25)/1331.,0.,1.);
        const double thermal=1-std::pow(theta,1.2);
        const double rate_factor=1+.006*std::log(std::max(1.,rate/.001));
        const double hard=1200+1284*std::pow(end_peeq,.54);
        // 应变率不高于下限 0.001 时速率强化项导数为 0。
        const double dstrength=thermal*(1284*.54*std::pow(end_peeq,-.46)*rate_factor+
                               (rate>.001?hard*.006/dp:0.));
        const double dp_dq=1/(3*shear+dstrength);
        radial=1-3*shear*dp/q;
        // 乘以 dq = (6 G^2 / q) B:dB 所需的径向缩放导数因子。
        radial_slope=-18*shear*shear*shear*(dp_dq-dp/q)/(q*q);
    } else {
        rotated_history=Q.transpose()*trial.elastic_dev*Q;
        rotated_history.diagonal().array()-=log_stretches-log_stretches.mean();
    }
    const double J=in.F.determinant();
    const Matrix inverse=in.F.inverse();
    const Matrix inverse_axes=inverse*Q;
    Matrix log_divided_difference;
    for(int i=0;i<3;++i) for(int j=i+1;j<3;++j) {
        const double lo=std::min(lambda[i],lambda[j]),hi=std::max(lambda[i],lambda[j]);
        const double gap=hi-lo;
        const double quotient=gap==0?1/lo:std::log1p(gap/lo)/gap;
        log_divided_difference(i,j)=log_divided_difference(j,i)=.5*quotient;
    }
    for(int k=0;k<3;++k) for(int l=0;l<3;++l) {
        const Matrix L=Q.row(k).transpose()*inverse_axes.row(l);
        const double tr=inverse(l,k);
        Matrix log_increment,spin;
        for(int i=0;i<3;++i) {
            log_increment(i,i)=L(i,i)-tr/3;
            spin(i,i)=0;
            for(int j=i+1;j<3;++j) {
                const double a=L(i,j),b=L(j,i);
                log_increment(i,j)=log_increment(j,i)=log_divided_difference(i,j)*(lambda[j]*a+lambda[i]*b);
                spin(i,j)=(stretches[j]*a-stretches[i]*b)/(stretches[i]+stretches[j]);
                spin(j,i)=-spin(i,j);
            }
        }
        const Matrix transport=spin*rotated_history;
        Matrix delta_sigma;
        if constexpr(Plastic) {
            const Matrix d_predictor=log_increment+transport+transport.transpose();
            const double contraction=rotated_predictor.cwiseProduct(d_predictor).sum();
            delta_sigma=2*shear*(radial*d_predictor+radial_slope*contraction*rotated_predictor);
        } else delta_sigma=2*shear*(log_increment+transport+transport.transpose());
        delta_sigma.diagonal().array()+=bulk*tr;
        const Matrix delta_p=J*Q*delta_sigma*inverse_axes.transpose()+tr*response.piola
                            -response.piola.col(l)*inverse.col(k).transpose();
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) tangent(3*i+j,3*k+l)=delta_p(i,j);
    }
}
EIGEN_DEVICE_FUNC inline Status difference_tangent(const History& start,const Input& in,double reference,
                                                 Tangent& tangent,int* evaluations=nullptr) {
    History scratch;
    for(int k=0;k<3;++k) for(int l=0;l<3;++l) {
        const double h=2e-7*std::max(1.,std::abs(in.F(k,l)));
        Input plus=in,minus=in;
        plus.F(k,l)+=h;
        minus.F(k,l)-=h;
        Response forward,backward;
        if(evaluations) ++*evaluations;
        auto status=integrate(start,plus,reference,scratch,forward);
        if(status!=Status::ok) return status;
        if(evaluations) ++*evaluations;
        status=integrate(start,minus,reference,scratch,backward);
        if(status!=Status::ok) return status;
        for(int i=0;i<3;++i) for(int j=0;j<3;++j)
            tangent(3*i+j,3*k+l)=(forward.piola(i,j)-backward.piola(i,j))/(2*h);
    }
    return Status::ok;
}
EIGEN_DEVICE_FUNC inline bool matches_trial(const History& trial,const Input& input) {
    return trial.temperature==input.temperature && trial.expansion_temperature==input.expansion_temperature &&
           (trial.F.array()==input.F.array()).all();
}
EIGEN_DEVICE_FUNC inline Status complete_tangent(const History& start,const Input& in,double reference,
                                                const History& trial,const Response& response,Tangent& tangent,
                                                bool analytic=true,int* evaluations=nullptr) {
    if(!analytic) return difference_tangent(start,in,reference,tangent,evaluations);
    StretchFrame frame;
    if(!stretch_frame(in.F*start.F.inverse(),frame)) return Status::stretch;
    if(response.delta_peeq>0) point_tangent<true>(in,trial,response,frame,tangent,&start);
    else point_tangent<false>(in,trial,response,frame,tangent,nullptr);
    return Status::ok;
}
template<bool WithTangent>
EIGEN_DEVICE_FUNC inline Status point(const History& start,const Input& in,double reference,History& trial,Response& response,
                                    Tangent* tangent,bool analytic=true,int* evaluations=nullptr) {
    History next;
    StretchFrame frame;
    const auto status=integrate(start,in,reference,next,response,WithTangent && analytic?&frame:nullptr,WithTangent && analytic);
    if(status!=Status::ok) return status;
    if constexpr(WithTangent) {
        if(analytic) {
            if(response.delta_peeq>0) point_tangent<true>(in,next,response,frame,*tangent,&start);
            else point_tangent<false>(in,next,response,frame,*tangent,nullptr);
        } else {
            const auto differentiated=difference_tangent(start,in,reference,*tangent,evaluations);
            if(differentiated!=Status::ok) return differentiated;
        }
    }
    trial=next;
    return Status::ok;
}
}
