#pragma once
#include "fem/mean_dilatation.hpp"

/**
 * @file hex8_volume.cuh
 * @brief 多线程协同（Warp/Block 级归约）的 Hex8 体积内力与一致切线矩阵 CUDA 核函数。
 */
namespace softwall {
struct Hex8VolumeKernel {
    struct Quadrature {
        double weights[8], spatial[8][24], stress[8][9], mean_gradient[24];
        double pressure, derivative;
    };
    template<int Width>
    static __device__ void reference_gradient(const std::array<VolumePoint,8>& rule,
            const MeanDilatation& geometry,const jc03::Response* response,
            const jc03::Tangent* material_tangent,const Quadrature& data,
            const double (&tangent_f)[8][9],StiffnessMatrix& stiffness) {
        using V=Eigen::Vector3d;
        using Flat=Eigen::Matrix<double,3,3,Eigen::RowMajor>;
        __shared__ double point_operator[8][9][9], mean_operator[8][9], mean_force[24], columns[24][8][9];
        const int lane=threadIdx.x;
        // Differentiate the first Piola force operator in nine reference-gradient directions
        // plus the independent derivative of average volume.
        for(int task=lane;task<80;task+=Width) {
            const int q=task/10,direction=task%10;
            const bool mean=direction==9;
            const Flat inverse=geometry.inverse[q];
            const Flat projected=geometry.projected[q];
            const double trace=mean?0:inverse(direction%3,direction/3);
            const double beta=mean?1/(3*geometry.mean):-trace/3;
            Flat dF=beta*projected;
            if(!mean) dF.data()[direction]+=(geometry.scale[q]);
            Flat dP;
            for(int i=0;i<9;++i)
                dP.data()[i]=(geometry.scale[q])*(beta*(tangent_f[q][i])+(mean?0:(material_tangent[q](i,direction))));
            Flat dS=dP*projected.transpose()+response[q].piola*dF.transpose();
            dS.diagonal().array()+=(geometry.jac[q])*(mean?(data.derivative):(data.pressure)*trace)-dS.trace()/(3);
            Flat reference=dS*inverse.transpose();
            if(mean) {
                for(int i=0;i<9;++i) mean_operator[q][i]=reference.data()[i];
            } else {
                const Eigen::Map<const Flat> stress(data.stress[q]);
                const V geometric=stress*inverse.row(direction%3).transpose();
                for(int i=0;i<3;++i) for(int a=0;a<3;++a)
                    point_operator[q][3*i+a][direction]=reference(i,a)-geometric[i]*inverse(a,direction/3);
            }
        }
        __syncthreads();
        if(lane<24) {
            const int row=lane/3,component=lane%3;
            double value=0;
            for(int q=0;q<8;++q)
                for(int a=0;a<3;++a) value+=(data.weights[q])*mean_operator[q][3*component+a]*(rule[q].gradient[row][a]);
            mean_force[lane]=value;
        }
        for(int task=lane;task<192;task+=Width) {
            const int q=task/24,column=task%24,node=column/3,component=column%3;
            for(int i=0;i<9;++i) {
                double value=0;
                for(int a=0;a<3;++a) value+=point_operator[q][i][3*component+a]*(rule[q].gradient[node][a]);
                columns[column][q][i]=value;
            }
        }
        __syncthreads();
        for(int entry=lane;entry<576;entry+=Width) {
            const int row=entry/24,column=entry%24,node=row/3,component=row%3;
            double value=0;
            for(int q=0;q<8;++q) {
                double point=0;
                for(int a=0;a<3;++a) point+=columns[column][q][3*component+a]*(rule[q].gradient[node][a]);
                value+=(data.weights[q])*point;
            }
            stiffness[row][column]=value+mean_force[row]*(data.mean_gradient[column]);
        }
    }

    template<int Width, bool WithTangent>
    static __device__ void integrate(const std::array<VolumePoint,8>& rule, const MeanDilatation& geometry,
                      const jc03::Input* input, const jc03::Response* response,
                      const jc03::Tangent* material_tangent, const bool legacy,
                      double* force, StiffnessMatrix* stiffness) {
        using V=Eigen::Vector3d;
        using Flat=Eigen::Matrix<double,3,3,Eigen::RowMajor>;
        const int lane=threadIdx.x;
        __shared__ Quadrature data;
        // Gradient preparation is shared across all rows and columns.
        for(int task=lane;task<64;task+=Width) {
            const int q=task/8,a=task%8;
            const V g=geometry.inverse[q].transpose()*Eigen::Map<const V>(rule[q].gradient[a].data());
            for(int i=0;i<3;++i) data.spatial[q][3*a+i]=g[i];
        }
        if(lane==0) {
            data.pressure=0;
            data.derivative=0;
            for(int q=0;q<8;++q) {
                data.weights[q]=rule[q].weight;
                const double w=rule[q].weight/geometry.volume;
                data.pressure+=w*response[q].cauchy.trace()/3;
                if constexpr(WithTangent)
                    data.derivative+=w*(legacy?af::bulk(input[q].temperature):210000./1.2)/geometry.mean;
            }
        }
        __syncthreads();
        if constexpr(WithTangent) {
            if(lane<24) {
                double mean_gradient=0;
                for(int q=0;q<8;++q)
                    mean_gradient+=(data.weights[q]/geometry.volume)*geometry.jac[q]*data.spatial[q][lane];
                data.mean_gradient[lane]=mean_gradient;
            }
        }
        if(lane<8) {
            const int q=lane;
            Flat stress=response[q].piola*geometry.projected[q].transpose();
            stress.diagonal().array()+=geometry.jac[q]*data.pressure-stress.trace()/3;
            for(int i=0;i<9;++i) data.stress[q][i]=stress.data()[i];
        }
        __syncthreads();
        if(lane<24) {
            const int a=lane/3,i=lane%3;
            double value=0;
            for(int q=0;q<8;++q) {
                const Eigen::Map<const Flat> stress(data.stress[q]);
                const V f=data.weights[q]*stress*Eigen::Map<const V>(data.spatial[q]+3*a);
                value+=f[i];
            }
            force[lane]=value;
        }
        if constexpr(WithTangent) {
            __shared__ double tangent_f[8][9];
            for(int task=lane;task<72;task+=Width) {
                const int q=task/9,i=task%9;
                const auto& f=geometry.physical[q];
                double value=0;
                for(int c=0;c<9;++c) value+=material_tangent[q](i,c)*f(c/3,c%3);
                tangent_f[q][i]=value;
            }
            __syncthreads();
            reference_gradient<Width>(rule,geometry,response,material_tangent,data,tangent_f,*stiffness);
        }
    }
};
}
