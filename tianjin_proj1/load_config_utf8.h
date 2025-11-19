// load_config_utf8.h
#pragma once

#include <string>
#include <unordered_map>
#include <filesystem>
#include <fstream>
#include <vector>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

static inline void trim_inplace(std::string& s) {
    while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
    while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
}

// convert wide -> utf8
static std::string wstring_to_utf8(const std::wstring& w) {
#ifdef _WIN32
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string out;
    out.resize(n);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &out[0], n, nullptr, nullptr);
    return out;
#else
    return std::string(w.begin(), w.end());
#endif
}

// convert ansi (ACP) bytes -> utf8 string (used when no BOM and file likely in system ANSI)
static std::string ansi_bytes_to_utf8(const std::string& bytes) {
#ifdef _WIN32
    if (bytes.empty()) return {};
    // first convert multi-byte (ACP) -> wide
    int wlen = MultiByteToWideChar(CP_ACP, 0, bytes.data(), (int)bytes.size(), nullptr, 0);
    if (wlen == 0) return {};
    std::wstring w;
    w.resize(wlen);
    MultiByteToWideChar(CP_ACP, 0, bytes.data(), (int)bytes.size(), &w[0], wlen);
    return wstring_to_utf8(w);
#else
    return bytes;
#endif
}

// helper: strip UTF-8 BOM if present
static inline void strip_utf8_bom(std::string& s) {
    if (s.size() >= 3 &&
        (unsigned char)s[0] == 0xEF &&
        (unsigned char)s[1] == 0xBB &&
        (unsigned char)s[2] == 0xBF) {
        s.erase(0, 3);
    }
}

// parse whole content (UTF-8) into map
static std::unordered_map<std::string, std::string> parse_config_from_utf8(const std::string& content_utf8) {
    std::unordered_map<std::string, std::string> kv;
    std::istringstream iss(content_utf8);
    std::string line;
    while (std::getline(iss, line)) {
        if (auto pos = line.find('#'); pos != std::string::npos) line.erase(pos);
        trim_inplace(line);
        if (line.empty()) continue;
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        key.erase(std::remove_if(key.begin(), key.end(), [](unsigned char c) { return std::isspace(c); }), key.end());
        trim_inplace(val);
        kv[key] = val;
    }
    return kv;
}

inline std::unordered_map<std::string, std::string> load_config_utf8(const std::string& file_name_utf8) {
    namespace fs = std::filesystem;
    fs::path p = fs::u8path(file_name_utf8);

    // Read raw bytes from file
    std::vector<char> buf;
    {
        std::ifstream ifs(p, std::ios::binary);
        if (ifs) {
            ifs.seekg(0, std::ios::end);
            std::streampos sz = ifs.tellg();
            ifs.seekg(0, std::ios::beg);
            if (sz > 0) {
                buf.resize((size_t)sz);
                ifs.read(buf.data(), sz);
            }
            else {
                // empty or small file, read via streambuf
                ifs.clear();
                ifs.seekg(0);
                std::ostringstream oss;
                oss << ifs.rdbuf();
                std::string tmp = oss.str();
                buf.assign(tmp.begin(), tmp.end());
            }
        }
    }

    if (!buf.empty()) {
        // Decide encoding:
        //  - If starts with UTF-8 BOM -> treat as UTF-8
        //  - else if starts with UTF-16 LE/BE BOM -> convert from UTF-16
        //  - else -> assume system ANSI (CP_ACP) and convert to UTF-8.
        std::string content_utf8;
        if (buf.size() >= 3 &&
            (unsigned char)buf[0] == 0xEF &&
            (unsigned char)buf[1] == 0xBB &&
            (unsigned char)buf[2] == 0xBF) {
            // UTF-8 BOM
            content_utf8.assign(buf.begin() + 3, buf.end());
        }
#ifdef _WIN32
        else if (buf.size() >= 2 &&
            (unsigned char)buf[0] == 0xFF && (unsigned char)buf[1] == 0xFE) {
            // UTF-16 LE BOM
            int wchars = (int)(buf.size() / 2);
            std::wstring w;
            w.resize(wchars);
            // interpret as wchar_t (assume little endian)
            for (size_t i = 0; i + 1 < buf.size(); i += 2) {
                wchar_t wc = (wchar_t)((unsigned char)buf[i] | ((unsigned char)buf[i + 1] << 8));
                w[i / 2] = wc;
            }
            // if BOM present, skip first
            if (!w.empty() && w[0] == 0xFEFF) w.erase(w.begin());
            content_utf8 = wstring_to_utf8(w);
        }
        else if (buf.size() >= 2 &&
            (unsigned char)buf[0] == 0xFE && (unsigned char)buf[1] == 0xFF) {
            // UTF-16 BE BOM
            std::wstring w;
            w.resize(buf.size() / 2);
            for (size_t i = 0; i + 1 < buf.size(); i += 2) {
                wchar_t wc = (wchar_t)(((unsigned char)buf[i] << 8) | (unsigned char)buf[i + 1]);
                w[i / 2] = wc;
            }
            if (!w.empty() && w[0] == 0xFEFF) w.erase(w.begin());
            content_utf8 = wstring_to_utf8(w);
        }
        else {
            // No BOM -> assume ANSI (CP_ACP). Convert to UTF-8
            std::string bytes(buf.begin(), buf.end());
            content_utf8 = ansi_bytes_to_utf8(bytes);
        }
#else
        else {
            // Non Windows: assume UTF-8 bytes (if not BOM it's likely UTF-8)
            content_utf8.assign(buf.begin(), buf.end());
        }
#endif
        // parse
        strip_utf8_bom(content_utf8);
        return parse_config_from_utf8(content_utf8);
    }
    else {
        // empty or failed to read via ifstream attempt fallback: try ifstream w/ path directly
        std::ifstream ifs2(p);
        if (ifs2) {
            std::ostringstream oss;
            oss << ifs2.rdbuf();
            std::string content = oss.str();
            strip_utf8_bom(content);
            return parse_config_from_utf8(content);
        }
    }

    // cannot open -> throw with absolute path
    std::error_code ec;
    std::string abs = fs::absolute(p, ec).u8string();
    if (ec) abs = "<cannot form absolute path>";
    throw std::runtime_error(std::string("cannot open ") + abs);
}
