#define NOMINMAX
#include <iostream>
#include <fstream>
#include <filesystem>
#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <memory>
#include <stdexcept>
#include <algorithm>

#ifdef _WIN32
#include <windows.h>
#else
#include <limits.h>
#include <unistd.h>
#endif

// 使用您实际的头文件
#include "D:\\yan1\\tianjin\\tianjin_proj1\\external\\CSF-master\\src\\CSF.h"
#include "WallDetector.h"
#include "sampling.h"  // 假设Downsampler和PointWithLabel在这里定义
#include "config_loader.h"

namespace fs = std::filesystem;

class PipelineProcessor {
private:
    struct Config {
        std::string orig_las_dir;
        std::string down_las_dir;
        std::string processed_las_dir;
        std::string output_dir;
        double resolution;
        double cloth_resolution;
        double time_step;
        double class_threshold;
        double normal_threshold;
        double min_area;
        double min_fill_ratio;
        double search_radius;
        double min_extent;
        double min_ceil_height;
        int min_cluster_points;
        double height_tolerance;
    };

    Config config_;
    std::shared_ptr<WallDetector> detector_;
    std::shared_ptr<Downsampler> downsampler_;
    std::string config_path_;

public:
    PipelineProcessor(const std::string& config_path) : config_path_(config_path) {
        loadConfiguration(config_path);
        initializeComponents();
    }

    bool run() {
        try {
            std::cout << "开始预处理..." << std::endl;

            if (!step1_downsample()) {
                std::cerr << "降采样步骤失败" << std::endl;
                return false;
            }

            if (!step2_plane_extraction()) {
                std::cerr << "平面提取步骤失败" << std::endl;
                return false;
            }

            if (!step3_map_to_original()) {
                std::cerr << "映射回原始点云步骤失败" << std::endl;
                return false;
            }

            std::cout << "所有处理步骤完成！" << std::endl;
            return true;
        }
        catch (const std::exception& e) {
            std::cerr << "处理过程中发生未预期错误: " << e.what() << std::endl;
            return false;
        }
    }

private:
    // 获取可执行文件所在目录
    std::string getExecutableDirectory() {
#ifdef _WIN32
        char path[MAX_PATH];
        GetModuleFileNameA(NULL, path, MAX_PATH);
#else
        char path[PATH_MAX];
        ssize_t count = readlink("/proc/self/exe", path, PATH_MAX);
        if (count == -1) return "";
        path[count] = '\0';
#endif
        fs::path exe_path(path);
        return exe_path.parent_path().string();
    }

    // 查找配置文件
    std::string findConfigFile() {
        // 首先尝试与exe同目录下的config.txt
        std::string exe_dir = getExecutableDirectory();
        std::string config_in_exe_dir = exe_dir + "/config.txt";

        if (fs::exists(config_in_exe_dir)) {
            std::cout << "找到配置文件: " << config_in_exe_dir << std::endl;
            return config_in_exe_dir;
        }

        // 如果不存在，尝试当前工作目录
        std::string config_in_cwd = "config.txt";
        if (fs::exists(config_in_cwd)) {
            std::cout << "找到配置文件: " << config_in_cwd << std::endl;
            return config_in_cwd;
        }

        // 如果都不存在，返回原始路径（可能是用户指定的）
        return config_path_;
    }

    std::string normalizePath(const std::string& path) {
        try {
            fs::path p(path);

            // 如果路径是相对路径，将其转换为绝对路径
            if (p.is_relative()) {
                // 相对于配置文件所在目录
                fs::path config_dir = fs::path(config_path_).parent_path();
                p = config_dir / p;
            }

            // 规范化路径（移除 .. 和 .）
            p = p.lexically_normal();

            // 确保目录路径以分隔符结尾
            if (fs::is_directory(p) && p.string().back() != '/' && p.string().back() != '\\') {
                p /= "";
            }

            std::string result = p.string();

            // 在Windows上，确保使用反斜杠
#ifdef _WIN32
            std::replace(result.begin(), result.end(), '/', '\\');
#endif

            std::cout << "调试信息 - 规范化路径: " << path << " -> " << result << std::endl;
            return result;
        }
        catch (const std::exception& e) {
            std::cerr << "路径规范化错误: " << path << " - " << e.what() << std::endl;
            return path; // 返回原始路径
        }
    }

    void loadConfiguration(const std::string& config_path) {
        std::string actual_config_path = findConfigFile();
        std::cout << "正在加载配置文件: " << actual_config_path << std::endl;

        if (!fs::exists(actual_config_path)) {
            throw std::runtime_error("配置文件不存在: " + actual_config_path +
                "\n请确保config.txt与可执行文件在同一目录下");
        }

        try {
            // 使用 unordered_map 而不是 map
            std::unordered_map<std::string, std::string> cfg_map = load_config(actual_config_path);

            // 读取配置参数
            config_.orig_las_dir = getConfigValue(cfg_map, "orig_las_dir");
            config_.down_las_dir = getConfigValue(cfg_map, "down_las_dir");
            config_.processed_las_dir = getConfigValue(cfg_map, "processed_las_dir");
            config_.output_dir = getConfigValue(cfg_map, "output_dir");

            config_.resolution = std::stod(getConfigValue(cfg_map, "resolution"));
            config_.cloth_resolution = std::stod(getConfigValue(cfg_map, "cloth_resolution"));
            config_.time_step = std::stod(getConfigValue(cfg_map, "time_step"));
            config_.class_threshold = std::stod(getConfigValue(cfg_map, "class_threshold"));
            config_.normal_threshold = std::stod(getConfigValue(cfg_map, "normal_threshold"));
            config_.min_area = std::stod(getConfigValue(cfg_map, "min_area"));
            config_.min_fill_ratio = std::stod(getConfigValue(cfg_map, "min_fill_ratio"));
            config_.search_radius = std::stod(getConfigValue(cfg_map, "search_radius"));
            config_.min_extent = std::stod(getConfigValue(cfg_map, "min_extent"));
            config_.min_ceil_height = std::stod(getConfigValue(cfg_map, "min_ceil_height"));
            config_.min_cluster_points = std::stoi(getConfigValue(cfg_map, "min_cluster_points"));
            config_.height_tolerance = std::stod(getConfigValue(cfg_map, "height_tolerance"));

            // 创建必要的目录 - 如果失败则抛出异常
            std::cout << "\n正在创建必要的目录..." << std::endl;
            if (!createDirectory(config_.down_las_dir)) {
                throw std::runtime_error("无法创建降采样目录: " + config_.down_las_dir);
            }
            if (!createDirectory(config_.processed_las_dir)) {
                throw std::runtime_error("无法创建处理结果目录: " + config_.processed_las_dir);
            }
            if (!createDirectory(config_.output_dir)) {
                throw std::runtime_error("无法创建输出目录: " + config_.output_dir);
            }
            std::cout << "所有目录创建成功!" << std::endl;
        }
        catch (const std::exception& e) {
            std::cerr << "配置处理错误: " << e.what() << std::endl;
            throw;
        }
    }

    void initializeComponents() {
        detector_ = std::make_shared<WallDetector>(
            config_.normal_threshold, config_.min_area, config_.min_fill_ratio,
            config_.search_radius, config_.min_extent, config_.min_ceil_height,
            config_.min_cluster_points, config_.height_tolerance
            );

        downsampler_ = std::make_shared<Downsampler>(config_.resolution);
    }

    // 修改为接受 unordered_map
    std::string getConfigValue(const std::unordered_map<std::string, std::string>& cfg,
        const std::string& key) {
        auto it = cfg.find(key);
        if (it == cfg.end()) {
            throw std::runtime_error("配置文件中缺少必需的键: " + key);
        }
        return it->second;
    }

    bool createDirectory(const std::string& path) {
        try {
            fs::path dir_path(path);

            // 规范化路径并移除末尾分隔符
            dir_path = dir_path.lexically_normal();

            // 在Windows上确保使用反斜杠并移除末尾分隔符
#ifdef _WIN32
            std::string normalized_path = dir_path.string();
            std::replace(normalized_path.begin(), normalized_path.end(), '/', '\\');
            // 移除末尾反斜杠（如果不是根目录）
            if (!normalized_path.empty() && normalized_path.back() == '\\' && normalized_path.length() > 3) {
                normalized_path.pop_back();
            }
            dir_path = fs::path(normalized_path);
#endif

            std::cout << "尝试创建目录: " << dir_path.string() << std::endl;

            // 检查目录是否已存在
            if (fs::exists(dir_path)) {
                if (fs::is_directory(dir_path)) {
                    std::cout << "目录已存在: " << dir_path.string() << std::endl;
                    return true;
                }
                else {
                    std::cerr << "错误: 路径已存在但不是目录: " << dir_path.string() << std::endl;
                    return false;
                }
            }

            // 直接使用 create_directories 创建整个路径
            std::cout << "使用 create_directories 创建目录..." << std::endl;
            if (fs::create_directories(dir_path)) {
                std::cout << "成功创建目录: " << dir_path.string() << std::endl;
                return true;
            }
            else {
                std::cerr << "错误: 创建目录失败: " << dir_path.string() << std::endl;
                return false;
            }
        }
        catch (const std::filesystem::filesystem_error& e) {
            std::cerr << "文件系统错误: " << e.what() << std::endl;
            std::cerr << "路径: " << e.path1() << std::endl;
            if (!e.path2().empty()) {
                std::cerr << "路径2: " << e.path2() << std::endl;
            }
            std::cerr << "错误码: " << e.code() << std::endl;
            return false;
        }
        catch (const std::exception& e) {
            std::cerr << "创建目录异常 " << path << ": " << e.what() << std::endl;
            return false;
        }
    }

    // 获取目录中的LAS文件
    std::vector<std::string> getLasFilesInDir(const std::string& dir) {
        std::vector<std::string> las_files;
        try {
            for (const auto& entry : fs::directory_iterator(dir)) {
                if (entry.is_regular_file()) {
                    std::string ext = entry.path().extension().string();
                    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                    if (ext == ".las") {
                        las_files.push_back(entry.path().string());
                    }
                }
            }
        }
        catch (const std::exception& e) {
            std::cerr << "读取目录失败 " << dir << ": " << e.what() << std::endl;
        }
        return las_files;
    }

    bool step1_downsample() {
        std::cout << "\n========== 步骤1: 降采样处理 ==========" << std::endl;

        auto las_files = getLasFilesInDir(config_.orig_las_dir);
        if (las_files.empty()) {
            std::cerr << "在目录 " << config_.orig_las_dir << " 中未找到LAS文件" << std::endl;
            return false;
        }

        int processed_count = 0;
        int skipped_count = 0;
        bool has_errors = false;

        for (const auto& in_file : las_files) {
            std::string base_name = fs::path(in_file).stem().string();
            std::string output_dir = config_.down_las_dir + base_name + "/";
            std::string output_file = output_dir + base_name + "_downsampled.las";
            std::string bin_file = output_dir + base_name + "_voxel_map.bin";

            // 检查是否已经处理过
            if (fs::exists(output_file)) {
                std::cout << "已存在降采样结果，跳过: " << output_file << std::endl;
                skipped_count++;
                continue;
            }

            if (!processSingleFileForDownsampling(in_file, output_dir, output_file, bin_file, base_name)) {
                std::cerr << "文件处理失败: " << in_file << std::endl;
                has_errors = true;
                continue;
            }

            processed_count++;
        }

        std::cout << "降采样处理完成 - 已处理: " << processed_count
            << ", 跳过: " << skipped_count << std::endl;

        // 如果没有处理新文件但没有错误，应该返回true
        return !has_errors;
    }

    bool processSingleFileForDownsampling(const std::string& input_file,
        const std::string& output_dir,
        const std::string& output_file,
        const std::string& bin_file,
        const std::string& base_name) {
        try {
            std::cout << "正在处理: " << input_file << std::endl;

            // 读取点云 - 使用您原来的LAS读取函数
            PointWithLabel point_cloud;
            if (!cl::geometry::io::read_LAS<int>(input_file, point_cloud)) {
                std::cerr << "读取LAS文件失败: " << input_file << std::endl;
                return false;
            }

            // 创建输出目录
            if (!createDirectory(output_dir)) {
                return false;
            }

            // 执行降采样
            PointWithLabel sampled_cloud;
            downsampler_->downsample(point_cloud, sampled_cloud, bin_file);

            // 保存结果 - 使用您原来的LAS写入函数
            if (!cl::geometry::io::write_LAS<int>(output_file, sampled_cloud)) {
                std::cerr << "保存降采样结果失败: " << output_file << std::endl;
                return false;
            }

            std::cout << "降采样完成: " << output_file << std::endl;
            return true;
        }
        catch (const std::exception& e) {
            std::cerr << "处理文件时发生错误 " << input_file << ": " << e.what() << std::endl;
            return false;
        }
    }

    bool step2_plane_extraction() {
        std::cout << "\n========== 步骤2: 平面提取处理 ==========" << std::endl;

        int processed_count = 0;
        int skipped_count = 0;
        bool has_errors = false;

        for (const auto& dir_entry : fs::directory_iterator(config_.down_las_dir)) {
            if (!dir_entry.is_directory()) continue;

            const fs::path& sub_dir = dir_entry.path();
            std::string prefix = sub_dir.filename().string();
            std::string las_file = (sub_dir / (prefix + "_downsampled.las")).string();
            std::string output_file = (fs::path(config_.processed_las_dir) /
                (prefix + "_downsampled_points_withwalls.las")).string();

            // 检查是否已经处理过
            if (fs::exists(output_file)) {
                std::cout << "已存在平面提取结果，跳过: " << output_file << std::endl;
                skipped_count++;
                continue;
            }

            if (!fs::exists(las_file)) {
                std::cerr << "降采样文件不存在: " << las_file << std::endl;
                has_errors = true;
                continue;
            }

            if (!processSingleFileForPlaneExtraction(las_file, output_file, prefix)) {
                std::cerr << "平面提取失败: " << las_file << std::endl;
                has_errors = true;
                continue;
            }

            processed_count++;
        }

        std::cout << "平面提取完成 - 已处理: " << processed_count
            << ", 跳过: " << skipped_count << std::endl;

        // 如果没有处理新文件但没有错误，应该返回true
        // 只有当有实际错误时才返回false
        return !has_errors;
    }

    bool processSingleFileForPlaneExtraction(const std::string& input_file,
        const std::string& output_file,
        const std::string& prefix) {
        try {
            std::cout << "\n============================" << std::endl;
            std::cout << "处理平面提取: " << prefix << std::endl;
            std::cout << "============================" << std::endl;

            // 读取点云 - 使用WallDetector的读取函数
            std::vector<PointData> points;
            // 根据WallDetector的实际方法调整调用方式
            // 如果read_las没有返回值，直接调用
            detector_->read_las(input_file, points);
            if (points.empty()) {
                std::cerr << "点云为空: " << input_file << std::endl;
                return false;
            }

            // CSF地面过滤
            auto [groundIdx, nonGroundIdx] = applyCSFFilter(points);

            // 初始化标签
            initializeLabels(points, groundIdx, nonGroundIdx);

            if (nonGroundIdx.empty()) {
                std::cout << "警告: 无非地面点，仅输出地面点" << std::endl;
                // 如果write_las没有返回值，直接调用并返回true
                detector_->write_las(output_file, points, true);
                return true;
            }

            // 墙面检测
            std::vector<PointData> non_ground_points;
            non_ground_points.reserve(nonGroundIdx.size());
            for (int idx : nonGroundIdx) {
                non_ground_points.push_back(points[idx]);
            }

            // 如果detect_walls_from_las没有返回值，直接调用并返回true
            detector_->detect_walls_from_las(
                points, non_ground_points, nonGroundIdx, output_file
            );
            return true;
        }
        catch (const std::exception& e) {
            std::cerr << "平面提取处理失败 " << input_file << ": " << e.what() << std::endl;
            return false;
        }
    }

    std::pair<std::vector<int>, std::vector<int>> applyCSFFilter(const std::vector<PointData>& points) {
        std::vector<csf::Point> csf_points;
        csf_points.reserve(points.size());

        for (const auto& pt : points) {
            csf_points.push_back(csf::Point{ pt.x, pt.y, pt.z });
        }

        CSF csf;
        csf.params.bSloopSmooth = true;
        csf.params.cloth_resolution = config_.cloth_resolution;
        csf.params.time_step = config_.time_step;
        csf.params.class_threshold = config_.class_threshold;
        csf.setPointCloud(csf_points);

        std::vector<int> groundIdx, nonGroundIdx;
        csf.do_filtering(groundIdx, nonGroundIdx, true);

        return { groundIdx, nonGroundIdx };
    }

    void initializeLabels(std::vector<PointData>& points,
        const std::vector<int>& groundIdx,
        const std::vector<int>& nonGroundIdx) {
        // 初始化所有点为非墙非地面
        for (auto& pt : points) {
            pt.wall_label = 2;
        }

        // 标记地面点
        for (int idx : groundIdx) {
            points[idx].wall_label = 0;
        }
    }

    bool step3_map_to_original() {
        std::cout << "\n========== 步骤3: 映射回原始点云 ==========" << std::endl;

        int processed_count = 0;
        int skipped_count = 0;
        bool has_errors = false;

        auto las_files = getLasFilesInDir(config_.orig_las_dir);
        if (las_files.empty()) {
            std::cerr << "在目录 " << config_.orig_las_dir << " 中未找到LAS文件" << std::endl;
            return false;
        }

        for (const auto& orig_path : las_files) {
            std::string filename = fs::path(orig_path).filename().string();
            std::string prefix = filename.substr(0, filename.find(".las"));
            std::string output_file = config_.output_dir + prefix + "_classified.las";

            // 检查是否已经处理过
            if (fs::exists(output_file)) {
                std::cout << "已存在分类结果，跳过: " << output_file << std::endl;
                skipped_count++;
                continue;
            }

            if (!processSingleFileForMapping(orig_path, prefix, output_file)) {
                std::cerr << "映射处理失败: " << orig_path << std::endl;
                has_errors = true;
                continue;
            }

            processed_count++;
        }

        std::cout << "映射处理完成 - 已处理: " << processed_count
            << ", 跳过: " << skipped_count << std::endl;

        // 如果没有处理新文件但没有错误，应该返回true
        return !has_errors;
    }

    bool processSingleFileForMapping(const std::string& orig_path,
        const std::string& prefix,
        const std::string& output_file) {
        try {
            std::cout << "=== 处理映射 " << prefix << " ===" << std::endl;

            // 1. 读取原始点云
            PointWithLabel orig_cloud;
            if (!cl::geometry::io::read_LAS<int>(orig_path, orig_cloud)) {
                std::cerr << "读取原始点云失败: " << orig_path << std::endl;
                return false;
            }

            // 2. 读取voxel映射文件
            std::string voxel_map_path = config_.down_las_dir + prefix + "/" +
                prefix + "_voxel_map.bin";
            auto orig_to_down = readVoxelMap(voxel_map_path, orig_cloud.points.size());
            if (orig_to_down.empty()) {
                return false;
            }

            // 3. 读取处理后的标签
            std::string processed_path = config_.processed_las_dir + prefix +
                "_downsampled_points_withwalls.las";
            auto down_user_data = readProcessedLabels(processed_path);
            if (down_user_data.empty()) {
                return false;
            }

            // 4. 映射标签到原始点云
            auto class_orig = mapLabelsToOriginal(orig_cloud, orig_to_down, down_user_data);

            // 5. 保存结果
            return saveClassifiedPointCloud(orig_path, output_file, orig_cloud, class_orig);
        }
        catch (const std::exception& e) {
            std::cerr << "映射处理失败 " << orig_path << ": " << e.what() << std::endl;
            return false;
        }
    }

    std::vector<int> readVoxelMap(const std::string& voxel_map_path, size_t expected_size) {
        if (!fs::exists(voxel_map_path)) {
            std::cerr << "voxel映射文件不存在: " << voxel_map_path << std::endl;
            return {};
        }

        std::ifstream fin(voxel_map_path, std::ios::binary);
        if (!fin) {
            std::cerr << "无法打开voxel映射文件: " << voxel_map_path << std::endl;
            return {};
        }

        std::vector<int> orig_to_down(expected_size, -1);
        fin.read(reinterpret_cast<char*>(orig_to_down.data()), expected_size * sizeof(int));

        if (!fin) {
            std::cerr << "读取voxel映射文件失败: " << voxel_map_path << std::endl;
            return {};
        }

        fin.close();
        return orig_to_down;
    }

    std::vector<uint8_t> readProcessedLabels(const std::string& processed_path) {
        if (!fs::exists(processed_path)) {
            std::cerr << "处理后的LAS文件不存在: " << processed_path << std::endl;
            return {};
        }

        LASreadOpener opener;
        opener.set_file_name(processed_path.c_str());
        LASreader* reader = opener.open();
        if (!reader) {
            std::cerr << "无法打开处理后的LAS文件: " << processed_path << std::endl;
            return {};
        }

        std::vector<uint8_t> down_classifications;
        down_classifications.reserve(reader->npoints);

        while (reader->read_point()) {
            down_classifications.push_back(reader->point.get_classification());
        }

        reader->close();
        delete reader;
        return down_classifications;
    }


    std::vector<uint8_t> mapLabelsToOriginal(const PointWithLabel& orig_cloud,
        const std::vector<int>& orig_to_down,
        const std::vector<uint8_t>& down_user_data) {
        std::vector<uint8_t> class_orig(orig_cloud.points.size(), 0);

        for (size_t i = 0; i < orig_cloud.points.size(); ++i) {
            int down_idx = orig_to_down[i];
            if (down_idx >= 0 && down_idx < static_cast<int>(down_user_data.size())) {
                class_orig[i] = down_user_data[down_idx];
            }
        }

        return class_orig;
    }

    bool saveClassifiedPointCloud(const std::string& orig_path,
        const std::string& output_path,
        const PointWithLabel& orig_cloud,
        const std::vector<uint8_t>& class_orig) {
        // 使用您原来的LAS写入方法
        LASreadOpener read_opener;
        read_opener.set_file_name(orig_path.c_str());
        LASreader* reader = read_opener.open();
        if (!reader) {
            return false;
        }

        LASheader header = reader->header;

        // —— 2) 读取原始的 user_data（按点） —— 
        std::vector<uint8_t> orig_user_data;
        orig_user_data.reserve(reader->npoints);
        while (reader->read_point()) {
            orig_user_data.push_back(reader->point.get_user_data());
        }

        reader->close();
        delete reader;

        // 确保支持classification
        if (header.point_data_format < 1) {
            header.point_data_format = 1;
            header.point_data_record_length = 28;
        }

        // 写入分类结果
        LASwriteOpener write_opener;
        write_opener.set_file_name(output_path.c_str());
        LASwriter* writer = write_opener.open(&header);
        if (!writer) {
            return false;
        }

        LASpoint out_point;
        out_point.init(&header, header.point_data_format,
            header.point_data_record_length, nullptr);

        int saved_count = 0;
        for (size_t i = 0; i < orig_cloud.points.size(); ++i) {
            const auto& p = orig_cloud.points[i];
            out_point.set_x(p.x);
            out_point.set_y(p.y);
            out_point.set_z(p.z);
            out_point.set_classification(class_orig[i]);
            // 恢复原始 user_data（如果存在）
            out_point.set_user_data(orig_user_data[i]);

            // 保留RGB信息
            if (i < orig_cloud.R.size()) {
                out_point.rgb[0] = static_cast<uint16_t>(orig_cloud.R[i]);
                out_point.rgb[1] = static_cast<uint16_t>(orig_cloud.G[i]);
                out_point.rgb[2] = static_cast<uint16_t>(orig_cloud.B[i]);
            }

            writer->write_point(&out_point);
            saved_count++;
        }

        writer->update_header(&header, TRUE);
        writer->close();
        delete writer;

        std::cout << "已保存 " << saved_count << " 个点到: " << output_path << std::endl;
        std::cout << "分类说明: 0=地面, 1=墙面, 2=其他, 3=天花板" << std::endl;
        return true;
    }
};

int main(int argc, char* argv[]) {
    int return_code = 0;

    try {
        std::string config_path;

        // 如果有命令行参数，使用第一个参数作为配置文件路径
        if (argc > 1) {
            config_path = argv[1];
        }
        else {
            // 否则默认使用与exe同目录下的config.txt
            config_path = "config.txt";
        }

        std::cout << "开始点云预处理..." << std::endl;
        std::cout << "尝试查找配置文件..." << std::endl;

        PipelineProcessor processor(config_path);

        if (processor.run()) {
            std::cout << "处理管道执行成功!" << std::endl;
            return_code = 0;
        }
        else {
            std::cerr << "处理管道执行失败!" << std::endl;
            return_code = 1;
        }
    }
    catch (const std::exception& e) {
        std::cerr << "程序运行错误: " << e.what() << std::endl;
        return_code = 1;
    }
    // 总是暂停，无论是否通过双击运行
    std::cout << std::endl;
    std::cout << "程序执行完毕，按任意键退出..." << std::endl;

    // 清除输入缓冲区
    std::cin.clear();
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::cin.get();

    return return_code;
}