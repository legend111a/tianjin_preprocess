#pragma once
#include <fstream>
#include <string>
#include <unordered_map>

inline std::unordered_map<std::string, std::string> load_config(const std::string& file_name) {
    std::unordered_map<std::string, std::string> kv;
    std::ifstream ifs(file_name);
    if (!ifs) throw std::runtime_error("cannot open " + file_name);
    std::string line;
    while (std::getline(ifs, line)) {
        // 去掉注释、前后空格
        if (auto pos = line.find('#'); pos != std::string::npos) line.erase(pos);
        while (!line.empty() && std::isspace(line.front())) line.erase(line.begin());
        while (!line.empty() && std::isspace(line.back())) line.pop_back();
        if (line.empty()) continue;
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        // 去掉 key/val 内多余空格
        key.erase(std::remove_if(key.begin(), key.end(), ::isspace), key.end());
        while (!val.empty() && std::isspace(val.front())) val.erase(val.begin());
        while (!val.empty() && std::isspace(val.back())) val.pop_back();
        kv[key] = val;
    }
    return kv;
}