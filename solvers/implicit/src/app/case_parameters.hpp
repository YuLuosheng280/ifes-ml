#pragma once
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

/**
 * @file case_parameters.hpp
 * @brief 工况参数文件（parameters.prm）解析器，读取 `set key = value` 格式的物理与数值配置。
 */
namespace softwall {
/// 解析并查询 parameters.prm 中的字符串、数值、整数及输入文件路径。
class CaseParameters {
public:
    explicit CaseParameters(const std::filesystem::path& path) {
        std::ifstream f(path);
        if(!f) throw std::runtime_error("Cannot open "+path.string());
        std::string line;
        while(std::getline(f,line)) {
            line=trim(line.substr(0,line.find('#')));
            if(line.compare(0,4,"set ")!=0) continue;
            const auto eq=line.find('=');
            if(eq==std::string::npos) throw std::runtime_error("Missing '=' in "+line);
            entries[trim(line.substr(4,eq-4))]=trim(line.substr(eq+1));
        }
    }
    std::filesystem::path input_file(const std::filesystem::path& directory,const char* key) const {
        auto text=at(key);
        std::replace(text.begin(),text.end(),char(92),'/');
        const std::filesystem::path declared(text);
        if(!declared.is_absolute() && !(text.size()>1 && text[1]==':')) return directory/declared;
        // Original decks retain the author's absolute paths when moved with their tables.
        const auto relocated=directory/declared.filename();
        if(std::filesystem::is_regular_file(relocated)) return relocated;
        return declared;
    }
    const std::string& at(const char* key) const {return entries.at(key);}
    bool has(const char* key) const {return entries.count(key)!=0;}
    double number(const char* key) const {return std::stod(at(key));}
    int integer(const char* key) const {return std::stoi(at(key));}
    template<size_t N> std::array<double,N> range(const char* key) const {
        auto text=at(key);
        std::replace(text.begin(),text.end(),',',' ');
        std::istringstream stream(text);
        std::array<double,N> values;
        for(auto& v:values) if(!(stream>>v)) throw std::runtime_error(key);
        return values;
    }
private:
    std::map<std::string,std::string> entries;
    static std::string trim(const std::string& s) {
        const auto i=s.find_first_not_of(" \t\r\n");
        return i==std::string::npos ? std::string{} : s.substr(i,s.find_last_not_of(" \t\r\n")-i+1);
    }
};
}
