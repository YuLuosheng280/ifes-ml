#pragma once
#include "physics/jc03.hpp"
#include <variant>

/**
 * @file material.hpp
 * @brief 固体本构模型统一接口：封装 LegacyAF（Armstrong-Frederick 随动硬化）与 JC03 模型。
 */
namespace softwall {
/// CPU 端 Legacy AF（含热膨胀与随动硬化）本构模型包装类。
class LegacyAF {
public:
    explicit LegacyAF(double reference_temperature=20) : reference(reference_temperature) {}
    jc03::History initial() const;
    jc03::Matrix cauchy(const jc03::History&) const;
    jc03::Response evaluate(const jc03::History&,const jc03::Input&,jc03::History&,jc03::Tangent* =nullptr) const;
    static double bulk(double temperature);
private:
    double reference;
    double log_thermal_stretch(double temperature) const;
};
class SolidMaterial {
public:
    SolidMaterial(jc03::Material m) : model(m) {}
    SolidMaterial(LegacyAF m) : model(m) {}
    const LegacyAF* legacy_af() const { return std::get_if<LegacyAF>(&model); }
    jc03::History initial() const { return std::visit([](const auto& m){return m.initial();},model); }
    jc03::Matrix cauchy(const jc03::History& h) const { return std::visit([&](const auto& m){return m.cauchy(h);},model); }
    jc03::Response evaluate(const jc03::History& h,const jc03::Input& x,jc03::History& trial,jc03::Tangent* tangent) const {
        return std::visit([&](const auto& m){return m.evaluate(h,x,trial,tangent);},model);
    }
private:
    std::variant<jc03::Material,LegacyAF> model;
};
}

