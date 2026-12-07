#pragma once
#include "fem/finite_hex8.hpp"
#include "physics/af_point.hpp"

/**
 * @file mean_dilatation.hpp
 * @brief F-bar（平均体积膨胀 / Mean Dilatation）混合单元投影与切线组装，消除不可压缩体积锁死（CPU/CUDA 共用）。
 */
namespace softwall {
struct MeanDilatation {
    using Matrix=jc03::Matrix;
    MeanDilatation(const std::array<VolumePoint,8>& rule,const std::array<Matrix,8>& physical);
    EIGEN_DEVICE_FUNC MeanDilatation() = default;
    EIGEN_DEVICE_FUNC bool project(const std::array<VolumePoint,8>& rule,const std::array<Matrix,8>& F);
    std::array<Matrix,8> projected;
    EIGEN_DEVICE_FUNC void assemble(const std::array<VolumePoint,8>& rule,const jc03::Input* input,
                  const jc03::Response* response,const jc03::Tangent* tangent,
                  Corners& force,StiffnessMatrix* stiffness,bool legacy_af=true) const;
    /// 复用力学投影阶段已计算的物理 F^{-1} 与 det(F)，将参考积分点映射为当前构形积分点（CPU/CUDA 共用）。
    EIGEN_DEVICE_FUNC Point current_gradient(const Point& gradient,int q) const {
        const Eigen::Vector3d spatial=inverse[q].transpose()*
            Eigen::Map<const Eigen::Vector3d>(gradient.data());
        return {spatial[0],spatial[1],spatial[2]};
    }
    EIGEN_DEVICE_FUNC double current_weight(double weight,int q) const {return weight*jac[q];}
    EIGEN_DEVICE_FUNC VolumePoint current_point(const VolumePoint& reference,int q) const {
        VolumePoint point;
        point.shape=reference.shape;
        point.weight=current_weight(reference.weight,q);
        for(int a=0;a<8;++a) point.gradient[a]=current_gradient(reference.gradient[a],q);
        return point;
    }
    /// 复用力学物理 F^{-1} 与 det(F) 生成当前构形的全部 8 个体积积分点。
    EIGEN_DEVICE_FUNC std::array<VolumePoint,8> current_rule(const std::array<VolumePoint,8>& reference) const {
        std::array<VolumePoint,8> rule;
        for(int q=0;q<8;++q) rule[q]=current_point(reference[q],q);
        return rule;
    }
private:
    friend struct Hex8VolumeKernel;
    std::array<Matrix,8> inverse,physical;
    std::array<double,8> jac,scale;
    double volume=0,mean=0;
};

EIGEN_DEVICE_FUNC inline bool MeanDilatation::project(const std::array<VolumePoint,8>& rule,const std::array<Matrix,8>& F) {
    physical=F;
    volume=0;
    mean=0;
    for(int q=0;q<8;++q) {
        jac[q]=F[q].determinant();
        if(!(jac[q]>.15)) return false;
        inverse[q]=F[q].inverse();
        volume+=rule[q].weight;
        mean+=rule[q].weight*jac[q];
    }
    mean/=volume;
    for(int q=0;q<8;++q) {scale[q]=std::cbrt(mean/jac[q]); projected[q]=scale[q]*F[q];}
    return true;
}

EIGEN_DEVICE_FUNC inline void MeanDilatation::assemble(const std::array<VolumePoint,8>& rule,const jc03::Input* input,
                             const jc03::Response* r,const jc03::Tangent* tangent,
                             Corners& force,StiffnessMatrix* stiffness,bool legacy_af) const {
    using V=Eigen::Vector3d;
    std::array<std::array<V,8>,8> spatial;
    double pressure=0,derivative=0;
    std::array<V,8> mean_gradient;
    for(auto& g:mean_gradient) g.setZero();
    for(int q=0;q<8;++q) {
        const double w=rule[q].weight/volume;
        pressure+=w*r[q].cauchy.trace()/3;
        derivative+=w*(legacy_af ? af::bulk(input[q].temperature) : 210000./1.2)/mean;
        for(int a=0;a<8;++a) {
            spatial[q][a]=inverse[q].transpose()*Eigen::Map<const V>(rule[q].gradient[a].data());
            mean_gradient[a]+=w*jac[q]*spatial[q][a];
        }
    }
    const Matrix I=Matrix::Identity();
    for(int q=0;q<8;++q) {
        Matrix stress=r[q].piola*projected[q].transpose();
        stress.diagonal().array()+=jac[q]*pressure-stress.trace()/3;
        for(int a=0;a<8;++a) {
            const V f=rule[q].weight*stress*spatial[q][a];
            for(int i=0;i<3;++i) force[a][i]+=f[i];
        }
        if(!stiffness) continue;
        using Flat=Eigen::Matrix<double,3,3,Eigen::RowMajor>;
        for(int b=0;b<8;++b) for(int k=0;k<3;++k) {
            const double sj=spatial[q][b][k],dm=mean_gradient[b][k];
            Flat dF=((dm/mean-sj)/3)*physical[q];
            dF.row(k)+=Eigen::Map<const V>(rule[q].gradient[b].data()).transpose();
            dF*=scale[q];
            Eigen::Matrix<double,9,1> dP=tangent[q]*Eigen::Map<const Eigen::Matrix<double,9,1>>(dF.data());
            Matrix ds=Eigen::Map<const Flat>(dP.data())*projected[q].transpose()+r[q].piola*dF.transpose();
            ds.diagonal().array()+=jac[q]*(derivative*dm+pressure*sj)-ds.trace()/3;
            for(int a=0;a<8;++a) {
                const V column=rule[q].weight*(ds*spatial[q][a]-spatial[q][a][k]*stress*spatial[q][b]);
                for(int i=0;i<3;++i) (*stiffness)[3*a+i][3*b+k]+=column[i];
            }
        }
    }
}
}
