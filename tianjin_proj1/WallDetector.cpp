#define NOMINMAX
#include "WallDetector.h"
#include <open3d/Open3D.h>
#include <laslib/lasreader.hpp>
#include <laslib/laswriter.hpp>
#include <Eigen/Dense>
#include <iostream>
#include <cmath>
#include <unordered_map>
#include <set>
#include <filesystem>
#include <fstream>
#include <set>
#include <memory>
#include <chrono>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct PointDataWithNormal {
    double x, y, z;
    uint16_t r, g, b;
    uint8_t wall_label;
    Eigen::Vector3d normal; // 新增
};
struct PN { float x, y, z, nx, ny, nz; };

WallDetector::WallDetector(double normal_threshold, double min_area,
    double min_fill_ratio, double search_radius, double min_extent,
    double min_ceil_height,
    int min_cluster_points,
    double height_tolerance)
    : normal_threshold_(normal_threshold), min_area_(min_area),
    min_fill_ratio_(min_fill_ratio), search_radius_(search_radius),
    min_extent_(min_extent), min_ceil_height_(min_ceil_height),
    min_cluster_points_(min_cluster_points), height_tolerance_(height_tolerance) {}

// ------------------ 读取 LAS ------------------
void WallDetector::read_las(const std::string& path, std::vector<PointData>& points) {
    std::cout << "Reading LAS: " << path << std::endl;

    LASreadOpener lasreadopener;
    lasreadopener.set_file_name(path.c_str());

    LASreader* las = lasreadopener.open();
    if (!las) {
        std::cerr << "Failed to open LAS file: " << path << std::endl;
        return;
    }

    points.clear();
    points.reserve(las->npoints);  // 预分配空间提高效率

    while (las->read_point()) {
        PointData pt;
        pt.x = las->get_x();
        pt.y = las->get_y();
        pt.z = las->get_z();

        // ✅ 读取 RGB（若存在）
        if (las->point.have_rgb) {
            pt.r = las->point.get_R();
            pt.g = las->point.get_G();
            pt.b = las->point.get_B();
        }
        else {
            pt.r = pt.g = pt.b = 0;
        }

        pt.wall_label = 0;
        points.push_back(pt);
    }

    las->close();
    delete las;

    std::cout << "Loaded points: " << points.size() << std::endl;
}

// ------------------ 写 LAS ------------------
void WallDetector::write_las(
    const std::string& path,
    const std::vector<PointData>& points,
    bool write_label = true)
{
    std::cout << "Writing LAS (with RGB & label): " << path << std::endl;

    LASwriteOpener write_opener;
    write_opener.set_file_name(path.c_str());

    LASheader header;
    header.x_scale_factor = 0.01;
    header.y_scale_factor = 0.01;
    header.z_scale_factor = 0.01;
    header.x_offset = 0.0;
    header.y_offset = 0.0;
    header.z_offset = 0.0;

    // ✅ 使用 point format 3：支持 RGB + user_data
    header.point_data_format = 3;
    header.point_data_record_length = 34;
    header.number_of_point_records = points.size();

    LASwriter* writer = write_opener.open(&header);
    if (!writer) {
        std::cerr << "Failed to open LAS file for writing: " << path << std::endl;
        return;
    }

    LASpoint laspoint;
    laspoint.init(&header, header.point_data_format, header.point_data_record_length, nullptr);

    for (const auto& p : points) {
        laspoint.set_x(p.x);
        laspoint.set_y(p.y);
        laspoint.set_z(p.z);

        // ✅ RGB 写入（0~65535）
        laspoint.set_R(p.r);
        laspoint.set_G(p.g);
        laspoint.set_B(p.b);

        // ✅ 写 wall_label
        if (write_label)
            laspoint.set_classification(p.wall_label);

        writer->write_point(&laspoint);
    }

    writer->close();
    delete writer;

    std::cout << "LAS 写入完成，点数: " << points.size()
        << "，包含 RGB + Label" << std::endl;
}

// ------------------ 计算法向量（仅统一 nx, ny 方向） ------------------
void WallDetector::compute_normals_open3d(const std::vector<PointData>& points,
    std::vector<Eigen::Vector3d>& normals,
    int k, double radius)
{
    std::cout << "Estimating normals with Open3D..." << std::endl;

    // 构建点云
    open3d::geometry::PointCloud pcd;
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(points.size());
    for (auto& p : points) {
        pts.emplace_back(p.x, p.y, p.z);
    }
    pcd.points_ = pts;

    // 设置 KDTree 参数
    open3d::geometry::KDTreeSearchParamHybrid param(radius, k);
    std::cout << "[debug] KDTreeSearchParamHybrid ready: radius="
        << param.radius_ << " max_nn=" << param.max_nn_ << std::endl;

    // 计算法向量
    pcd.EstimateNormals(param);
    normals = pcd.normals_;

    // ---- 归一化 ----
    for (auto& n : normals) {
        if (n.norm() > 1e-6)
            n.normalize();
    }

    // ---- 仅统一 nx, ny 的方向 ----
    Eigen::Vector2d mean_xy(0.0, 0.0);
    for (auto& n : normals) {
        mean_xy += n.head<2>();
    }
    if (mean_xy.norm() > 1e-6)
        mean_xy.normalize();

    int flipped_count = 0;
    for (auto& n : normals) {
        Eigen::Vector2d xy = n.head<2>();
        if (xy.dot(mean_xy) < 0) {
            n = -n;
            flipped_count++;
        }
    }

    std::cout << "Normals estimated and unified (xy-direction). Flipped count = "
        << flipped_count << " / " << normals.size() << std::endl;
}

// ------------------ DBSCAN ------------------
void WallDetector::run_dbscan(
    const std::vector<Eigen::Vector2d>& xy_points,
    std::vector<int>& labels,
    double eps,
    int min_samples)
{
    // 将 2D 点转成 3D 点（Z=0）构造 Open3D 点云
    open3d::geometry::PointCloud xy_pcd;
    xy_pcd.points_.reserve(xy_points.size());
    for (const auto& xy : xy_points)
        xy_pcd.points_.emplace_back(xy.x(), xy.y(), 0.0);

    // 调用 Open3D 的 DBSCAN
    labels = xy_pcd.ClusterDBSCAN(eps, min_samples);
}

void WallDetector::run_dbscan_3d_open3d(const std::vector<Eigen::Vector3d>& points,
    std::vector<int>& labels,
    double eps,
    int min_samples) {
    // 创建Open3D点云
    open3d::geometry::PointCloud pcd;
    pcd.points_ = points;

    // 使用Open3D的DBSCAN聚类
    auto result = pcd.ClusterDBSCAN(eps, min_samples);
    labels = result; // result是std::vector<int>
}

void run_dbscan_deterministic(
    const std::vector<Eigen::Vector2d>& points,
    std::vector<int>& labels,
    double eps,
    int min_samples)
{
    labels.resize(points.size(), -1);
    if (points.empty()) return;

    // 构建确定性的KD树
    open3d::geometry::PointCloud pcd;
    pcd.points_.reserve(points.size());
    for (const auto& p : points) {
        pcd.points_.emplace_back(p.x(), p.y(), 0.0);
    }

    open3d::geometry::KDTreeFlann kdtree(pcd);

    int cluster_id = 0;
    std::vector<bool> visited(points.size(), false);

    // 按固定顺序处理点（确保确定性）
    for (size_t i = 0; i < points.size(); ++i) {
        if (visited[i]) continue;

        visited[i] = true;

        // 寻找邻域
        std::vector<int> indices;
        std::vector<double> distances;
        kdtree.SearchRadius(pcd.points_[i], eps, indices, distances);

        if (indices.size() < min_samples) {
            labels[i] = -1; // 噪声
            continue;
        }

        // 开始新簇
        labels[i] = cluster_id;
        std::vector<int> cluster_seeds(indices.begin(), indices.end());

        // 处理簇种子
        for (size_t j = 0; j < cluster_seeds.size(); ++j) {
            int idx = cluster_seeds[j];

            if (!visited[idx]) {
                visited[idx] = true;

                // 扩展邻域
                std::vector<int> new_indices;
                std::vector<double> new_distances;
                kdtree.SearchRadius(pcd.points_[idx], eps, new_indices, new_distances);

                if (new_indices.size() >= min_samples) {
                    // 按索引排序新点以确保确定性
                    std::sort(new_indices.begin(), new_indices.end());
                    for (int new_idx : new_indices) {
                        if (!visited[new_idx]) {
                            cluster_seeds.push_back(new_idx);
                        }
                    }
                }
            }

            if (labels[idx] == -1) {
                labels[idx] = cluster_id;
            }
        }

        cluster_id++;
    }
}

// ---------- 工具：计算簇的 voxel 填充度 ----------
double cluster_fill_ratio(const std::vector<PointData>& points,
    const std::vector<int>& idx,
    int grid = 5)   // 5×5×5 快速网格
{
    if (idx.empty()) return 0.0;
    // 包围盒
    double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9,
        min_z = 1e9, max_z = -1e9;
    for (int i : idx) {
        const auto& p = points[i];
        min_x = (std::min)(min_x, p.x); max_x = (std::max)(max_x, p.x);
        min_y = (std::min)(min_y, p.y); max_y = (std::max)(max_y, p.y);
        min_z = (std::min)(min_z, p.z); max_z = (std::max)(max_z, p.z);
    }
    double ex = max_x - min_x, ey = max_y - min_y, ez = max_z - min_z;
    if (ex <= 0 || ey <= 0 || ez <= 0) return 0.0;

    // voxel 尺寸
    double vx = ex / grid, vy = ey / grid, vz = ez / grid;
    struct VoxKey {
        int x, y, z;
        VoxKey(int _x, int _y, int _z) : x(_x), y(_y), z(_z) {}   // 新增
        bool operator==(const VoxKey& o) const {
            return x == o.x && y == o.y && z == o.z;
        }
    };
    struct VoxHash {
        size_t operator()(const VoxKey& k) const {
            return std::hash<int>()(k.x) ^ (std::hash<int>()(k.y) << 1) ^ (std::hash<int>()(k.z) << 2);
        }
    };
    std::unordered_set<VoxKey, VoxHash> occupied;
    for (int i : idx) {
        const auto& p = points[i];
        int ix = static_cast<int>((p.x - min_x) / vx);
        int iy = static_cast<int>((p.y - min_y) / vy);
        int iz = static_cast<int>((p.z - min_z) / vz);
        ix = std::clamp(ix, 0, grid - 1);
        iy = std::clamp(iy, 0, grid - 1);
        iz = std::clamp(iz, 0, grid - 1);
        occupied.emplace(ix, iy, iz);
    }
    return static_cast<double>(occupied.size()) / (grid * grid * grid);
}

// 返回两个簇的最近 3-D 距离（米）
double cluster_distance_3d(const std::vector<PointData>& pts,
    const std::vector<int>& a,
    const std::vector<int>& b)
{
    double d2min = (std::numeric_limits<double>::max)();
    for (int ia : a) {
        const auto& pa = pts[ia];
        for (int ib : b) {
            const auto& pb = pts[ib];
            double dx = pa.x - pb.x;
            double dy = pa.y - pb.y;
            double dz = pa.z - pb.z;
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < d2min) d2min = d2;
            if (d2min < 1e-6) return 0.0;   // 提前退出
        }
    }
    return std::sqrt(d2min);
}

void WallDetector::extract_ceiling_points_by_height_distribution(
    const std::vector<PointData>& points,
    std::vector<uint8_t>& ceiling_labels)
{
    std::cout << "[CeilingExtractor] 开始相邻扩张屋顶提取..." << std::endl;
    ceiling_labels.assign(points.size(), 0);
    if (points.empty()) {
        std::cout << "[CeilingExtractor] 输入点云为空" << std::endl;
        return;
    }

    /* --------- 1. 地面高度 & 净高阈值 --------- */
    double ground_z = [&points]() {
        std::vector<double> zs; zs.reserve(points.size());
        for (const auto& p : points) zs.push_back(p.z);
        std::sort(zs.begin(), zs.end());
        return zs[std::max<size_t>(1, zs.size()) * 0.01];   // 1% 分位
    }();
    //const double MIN_CEILING_HEIGHT = 3.0;          // 可调

    /* --------- 2. 高度直方图 --------- */
    std::vector<double> heights;
    for (const auto& p : points) heights.push_back(p.z);
    std::sort(heights.begin(), heights.end());

    double min_h = std::floor(heights.front());
    double max_h = std::ceil(heights.back());
    int    num_bins = 75;
    double bin_width = (max_h - min_h) / num_bins;

    std::vector<int> histogram(num_bins, 0);
    for (double h : heights) {
        int bin = static_cast<int>((h - min_h) / bin_width);
        bin = std::clamp(bin, 0, num_bins - 1);
        histogram[bin]++;
    }

    /* --------- 3. 显著峰值 (高→低) --------- */
    std::vector<std::pair<int, int>> peaks;
    int max_peak = *std::max_element(histogram.begin(), histogram.end());
    for (int i = 1; i < num_bins - 1; ++i)
        if (histogram[i] > histogram[i - 1] && histogram[i] > histogram[i + 1] &&
            histogram[i] >= max_peak * 0.2)
            peaks.emplace_back(i, histogram[i]);
    std::sort(peaks.begin(), peaks.end(),
        [](auto& a, auto& b) { return a.first > b.first; });

    /* --------- 4. 相邻扩张收集 --------- */
    std::vector<int> all_roof_idx;
    all_roof_idx.reserve(points.size() / 4);

    // 种子簇信息
    bool   seed_found = false;
    double seed_min_x = 0, seed_max_x = 0, seed_min_y = 0, seed_max_y = 0;

    for (const auto& peak : peaks) {
        int    peak_bin = peak.first;
        double peak_h = min_h + (peak_bin + 0.5) * bin_width;
        double tol = bin_width * 2.0;

        // 峰值附近点
        std::vector<int> cand;
        for (size_t i = 0; i < points.size(); ++i)
            if (std::abs(points[i].z - peak_h) <= tol) cand.push_back(i);
        if (cand.size() < min_cluster_points_) continue;

        // 2-D 聚类
        std::vector<Eigen::Vector2d> pts2; pts2.reserve(cand.size());
        for (int idx : cand) pts2.emplace_back(points[idx].x, points[idx].y);
        std::vector<int> labels;
        run_dbscan(pts2, labels, 0.3, 15);

        // 簇 → 索引表
        std::map<int, std::vector<int>> clusters;
        for (size_t i = 0; i < labels.size(); ++i)
            if (labels[i] != -1) clusters[labels[i]].push_back(cand[i]);

        for (const auto& [cid, idcs] : clusters) {
            if (idcs.size() < min_cluster_points_) continue;

            // 包围盒 & 净高
            double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9,
                min_z = 1e9, max_z = -1e9;
            for (int idx : idcs) {
                const auto& p = points[idx];
                min_x = (std::min)(min_x, p.x); max_x = (std::max)(max_x, p.x);
                min_y = (std::min)(min_y, p.y); max_y = (std::max)(max_y, p.y);
                min_z = (std::min)(min_z, p.z); max_z = (std::max)(max_z, p.z);
            }
            double ex = max_x - min_x, ey = max_y - min_y, hz = max_z - min_z;
            double avg_z = 0.5 * (min_z + max_z);
            double ceil_height = avg_z - ground_z;
            double fill = cluster_fill_ratio(points, idcs);
            const double MIN_FILL_RATIO = 0.5;
            bool pass = ex >= min_extent_ && ey >= min_extent_ && hz <= 2.0 &&
                ceil_height >= min_ceil_height_ &&
                fill >= MIN_FILL_RATIO;

            if (!seed_found && pass) {                       // 种子簇
                seed_found = true;
                seed_min_x = min_x; seed_max_x = max_x;
                seed_min_y = min_y; seed_max_y = max_y;
                all_roof_idx.insert(all_roof_idx.end(), idcs.begin(), idcs.end());
            }
            const double MAX_DIST = 0.0;   // 米，可按场景调
            if (seed_found && pass &&
                cluster_distance_3d(points, all_roof_idx, idcs) <= MAX_DIST) {
                all_roof_idx.insert(all_roof_idx.end(), idcs.begin(), idcs.end());
            }
        } // for clusters
    }     // for peaks

    /* --------- 6. 后处理：移除离群小簇 --------- */
    if (!all_roof_idx.empty()) {
        // 对提取的屋顶点再次聚类，移除小簇
        std::vector<Eigen::Vector2d> roof_pts;
        std::vector<int> original_indices;
        for (int idx : all_roof_idx) {
            roof_pts.emplace_back(points[idx].x, points[idx].y);
            original_indices.push_back(idx);
        }

        std::vector<int> final_labels;
        run_dbscan(roof_pts, final_labels, 0.3, 30);  // 使用更严格的参数

        // 统计每个簇的大小
        std::map<int, int> cluster_sizes;
        for (int label : final_labels) {
            if (label != -1) cluster_sizes[label]++;
        }

        // 找出主簇（最大的簇）
        int main_cluster = -1;
        int max_size = 0;
        for (const auto& [label, size] : cluster_sizes) {
            if (size > max_size) {
                max_size = size;
                main_cluster = label;
            }
        }

        // 只保留主簇的点
        std::vector<int> filtered_roof_idx;
        for (size_t i = 0; i < final_labels.size(); ++i) {
            if (final_labels[i] == main_cluster) {
                filtered_roof_idx.push_back(original_indices[i]);
            }
        }

        all_roof_idx = std::move(filtered_roof_idx);

        std::cout << "[CeilingExtractor] 后处理移除 "
            << original_indices.size() - all_roof_idx.size()
            << " 个离群点" << std::endl;
    }

    /* --------- 5. 去重并标记 --------- */
    if (!all_roof_idx.empty()) {
        std::sort(all_roof_idx.begin(), all_roof_idx.end());
        all_roof_idx.erase(std::unique(all_roof_idx.begin(), all_roof_idx.end()),
            all_roof_idx.end());
        for (int idx : all_roof_idx) ceiling_labels[idx] = 1;
        std::cout << "[CeilingExtractor] ✓ 相邻屋顶标记完成，净高 ≥ "
            << min_ceil_height_
            << " m, 总屋顶点数: " << all_roof_idx.size() << std::endl;
    }
    else {
        std::cout << "[CeilingExtractor] 未找到符合条件的屋顶" << std::endl;
    }

}

void WallDetector::complete_ceiling_points_with_contour(
    const std::vector<PointData>& points,
    std::vector<uint8_t>& ceiling_labels,
    double search_radius,
    double contour_expansion)
{
    std::cout << "[CeilingCompleter] 开始基于轮廓的激进屋顶补全..." << std::endl;

    // 保存初始状态
    int initial_ceiling_count = std::count(ceiling_labels.begin(), ceiling_labels.end(), 1);
    std::cout << "[CeilingCompleter] 初始屋顶点数: " << initial_ceiling_count << std::endl;

    if (initial_ceiling_count == 0) {
        std::cout << "[CeilingCompleter] 没有已识别的屋顶点" << std::endl;
        return;
    }

    // Step 1: 计算屋顶轮廓
    RoofContour contour = compute_roof_contour(points, ceiling_labels, contour_expansion);

    std::cout << "[CeilingCompleter] 屋顶轮廓: 边界框["
        << contour.min_x << ", " << contour.max_x << "] x ["
        << contour.min_y << ", " << contour.max_y << "], 扩展: "
        << contour_expansion << "米" << std::endl;

    // Step 2: 计算稳健高度（使用中位数）
    std::vector<double> ceiling_heights;
    for (size_t i = 0; i < points.size(); ++i) {
        if (ceiling_labels[i] == 1) {
            ceiling_heights.push_back(points[i].z);
        }
    }

    std::sort(ceiling_heights.begin(), ceiling_heights.end());
    double median_z = ceiling_heights[ceiling_heights.size() / 2];

    std::cout << "[CeilingCompleter] 稳健屋顶高度: " << median_z << std::endl;

    // Step 3: 在轮廓范围内进行激进补全
    int completed_count = 0;

#pragma omp parallel for reduction(+:completed_count)
    for (size_t i = 0; i < points.size(); ++i) {
        if (ceiling_labels[i] == 1) continue; // 跳过已标记点

        // 检查是否在轮廓范围内
        if (!is_point_in_contour(points[i], contour)) {
            continue;
        }

        // 激进高度检查：只检查下限，不检查上限
        if (points[i].z < median_z - height_tolerance_) {
            continue;
        }

        // 在轮廓内且高于下限的点，直接标记为屋顶
        ceiling_labels[i] = 1;
        completed_count++;
    }

    int final_ceiling_count = std::count(ceiling_labels.begin(), ceiling_labels.end(), 1);
    std::cout << "[CeilingCompleter] 基于轮廓补全了 " << completed_count << " 个点" << std::endl;
    std::cout << "[CeilingCompleter] 最终屋顶点数: " << final_ceiling_count << std::endl;
}

RoofContour WallDetector::compute_roof_contour(
    const std::vector<PointData>& points,
    const std::vector<uint8_t>& ceiling_labels,
    double expansion)
{
    RoofContour contour;

    // 初始化边界
    contour.min_x = (std::numeric_limits<double>::max)();
    contour.max_x = std::numeric_limits<double>::lowest();
    contour.min_y = (std::numeric_limits<double>::max)();
    contour.max_y = std::numeric_limits<double>::lowest();

    // 计算所有屋顶点的边界
    for (size_t i = 0; i < points.size(); ++i) {
        if (ceiling_labels[i] == 1) {
            contour.min_x = (std::min)(contour.min_x, points[i].x);
            contour.max_x = (std::max)(contour.max_x, points[i].x);
            contour.min_y = (std::min)(contour.min_y, points[i].y);
            contour.max_y = (std::max)(contour.max_y, points[i].y);
        }
    }

    // 扩展边界
    contour.min_x -= expansion;
    contour.max_x += expansion;
    contour.min_y -= expansion;
    contour.max_y += expansion;

    return contour;
}

bool WallDetector::is_point_in_contour(
    const PointData& point,
    const RoofContour& contour)
{
    // 简单的边界框检查
    return (point.x >= contour.min_x && point.x <= contour.max_x &&
        point.y >= contour.min_y && point.y <= contour.max_y);
}

/// <summary>
/// new wall detection
/// </summary>
bool WallDetector::is_wall_cluster(const WallClusterFeatures& f,
    double min_height,
    double min_aspect_ratio,
    double min_fill_ratio)
{
    // 常规墙体通道
    bool normal_wall =
        (f.height >= min_height) &&
        (f.aspect_ratio >= min_aspect_ratio) &&
        (f.area >= min_area_) &&
        (f.fill_ratio >= min_fill_ratio) &&
        (f.point_count >= 50);

    // 小面积致密通道（面积<min_area 也能过）
    bool small_but_solid =
        (f.height >= min_height) &&
        (f.aspect_ratio >= min_aspect_ratio) &&
        (f.area < min_area_) &&                      // 明确“小”
        (f.fill_ratio >= 0.5) &&                   // 足够致密
        (f.point_count >= 150);                    // 点数别太少

    return normal_wall || small_but_solid;
}

void WallDetector::detect_walls_in_direction(
    const std::vector<PointData>& points,
    const std::vector<Eigen::Vector3d>& normals,
    std::vector<uint8_t>& wall_labels,
    int top_n,
    double min_height,
    double min_aspect_ratio,
    double min_fill_ratio,
    bool is_x_direction)
{
    const char* DIR_STR = is_x_direction ? "X" : "Y";
    std::cout << "\n===== " << DIR_STR << " 方向开始检测 =====" << std::endl;
    std::cout << "  法向量阈值: " << normal_threshold_
        << " | 最少点数: 100"
        << " | 取TopN: " << top_n
        << " | 高/宽/面积/填充阈值: "
        << min_height << "/" << min_aspect_ratio << "/"
        << min_area_ << "/" << min_fill_ratio << std::endl;

    /* ---------- Step 1: 按法向量提取候选点 ---------- */
    std::vector<int> candidate_indices;
    for (size_t i = 0; i < points.size(); ++i) {
        if (is_x_direction) {
            if (std::fabs(normals[i].x()) > normal_threshold_ && normals[i].y() < 0.2) {
                candidate_indices.push_back(i);
            }
        }
        else {
            if (std::fabs(normals[i].y()) > normal_threshold_ && normals[i].x() < 0.5) {
                candidate_indices.push_back(i);
            }
        }
    }
    std::cout << "[Step-1] " << DIR_STR << " 方向候选点数: "
        << candidate_indices.size() << std::endl;
    if (candidate_indices.size() < 100) {
        std::cout << "[Step-1] 点数不足，提前退出。" << std::endl;
        return;
    }

    /* ---------- Step 2: 三维连通域 ---------- */
    std::vector<Eigen::Vector3d> candidate_points;
    candidate_points.reserve(candidate_indices.size());
    for (int idx : candidate_indices) {
        candidate_points.emplace_back(points[idx].x, points[idx].y, points[idx].z);
    }
    std::cout << "[Step-2] 开始 DBSCAN，输入点数: " << candidate_points.size() << std::endl;

    std::vector<int> cluster_labels;
    run_dbscan_3d_open3d(candidate_points, cluster_labels, 0.35, 10);

    /* ---------- Step 3: 统计聚类并按大小排序 ---------- */
    std::map<int, std::vector<int>> clusters;  // label -> 原始索引列表
    for (size_t i = 0; i < cluster_labels.size(); ++i) {
        if (cluster_labels[i] != -1) clusters[cluster_labels[i]].push_back(candidate_indices[i]);
    }
    std::cout << "[Step-3] DBSCAN 后有效簇个数: " << clusters.size()
        << " (噪声点已剔除)" << std::endl;

    std::vector<std::pair<int, size_t>> cluster_sizes;  // {label, size}
    for (const auto& kv : clusters) {
        cluster_sizes.emplace_back(kv.first, kv.second.size());
    }
    std::sort(cluster_sizes.begin(), cluster_sizes.end(),
        [](const auto& a, const auto& b) { return a.second > b.second; });

    std::cout << "[Step-3] 簇大小排序结果: ";
    for (size_t i = 0; i < std::min<size_t>(5, cluster_sizes.size()); ++i) {
        std::cout << "[" << cluster_sizes[i].first << ":" << cluster_sizes[i].second << "] ";
    }
    if (cluster_sizes.size() > 5) std::cout << "...";
    std::cout << std::endl;

    /* ---------- Step 4: 分析 TopN 个簇 ---------- */
    int processed_count = 0;
    for (const auto& cluster_info : cluster_sizes) {
        if (processed_count >= top_n) break;

        int                     cluster_id = cluster_info.first;
        const auto& idx_in_cloud = clusters[cluster_id];
        WallClusterFeatures features = compute_cluster_features(points, idx_in_cloud);

        bool pass = is_wall_cluster(features, min_height, min_aspect_ratio,
            min_fill_ratio);

        std::cout << "[Step-4] 簇 " << cluster_id
            << " 点数=" << idx_in_cloud.size()
            << " 高=" << features.height
            << " 长宽比=" << features.aspect_ratio
            << " 面积=" << features.area
            << " 填充度=" << features.fill_ratio
            << " -> " << (pass ? "墙体 ✔" : "非墙体 ✘") << std::endl;

        if (pass) {
            for (int idx : idx_in_cloud) wall_labels[idx] = 1;
        }
        ++processed_count;
    }
    std::cout << "===== " << DIR_STR << " 方向检测结束，共处理 "
        << processed_count << " 个簇 =====\n" << std::endl;
}

void WallDetector::fill_wall_points_by_coplanarity(
    const std::vector<PointData>& points,
    std::vector<uint8_t>& wall_labels,
    double plane_distance_threshold,
    double min_plane_score,
    int min_plane_points)
{
    std::cout << "[WallFiller] 开始基于共面性补全墙体点..." << std::endl;

    // 构建已识别墙体点的KD树
    std::vector<Eigen::Vector3d> wall_points;
    std::vector<int> wall_indices;

    for (size_t i = 0; i < points.size(); ++i) {
        if (wall_labels[i] == 1) {
            wall_points.push_back(Eigen::Vector3d(points[i].x, points[i].y, points[i].z));
            wall_indices.push_back(i);
        }
    }

    if (wall_points.empty()) {
        std::cout << "[WallFiller] 没有已识别的墙体点" << std::endl;
        return;
    }

    open3d::geometry::PointCloud wall_pcd;
    wall_pcd.points_ = wall_points;
    open3d::geometry::KDTreeFlann wall_kdtree(wall_pcd);

    // 构建所有点的KD树用于快速搜索
    std::vector<Eigen::Vector3d> all_points;
    for (const auto& p : points) {
        all_points.push_back(Eigen::Vector3d(p.x, p.y, p.z));
    }
    open3d::geometry::PointCloud all_pcd;
    all_pcd.points_ = all_points;
    open3d::geometry::KDTreeFlann all_kdtree(all_pcd);

    int filled_count = 0;

    // 对每个已识别的墙体点，在其周围寻找共面的未标记点
#pragma omp parallel for reduction(+:filled_count)
    for (size_t i = 0; i < wall_indices.size(); i += 10) { // 采样处理，避免重复计算
        int wall_idx = wall_indices[i];
        Eigen::Vector3d wall_point(points[wall_idx].x, points[wall_idx].y, points[wall_idx].z);

        // 寻找该墙体点附近的未标记点
        std::vector<int> candidate_indices;
        std::vector<double> candidate_distances;

        all_kdtree.SearchRadius(wall_point, search_radius_ * 2, // 扩大搜索范围
            candidate_indices, candidate_distances);

        // 过滤出未标记的点
        std::vector<int> unlabeled_indices;
        for (int idx : candidate_indices) {
            if (wall_labels[idx] == 0) { // 未标记的点
                unlabeled_indices.push_back(idx);
            }
        }

        if (unlabeled_indices.empty()) continue;

        // 构建局部点集（包含墙体点和候选点）
        std::vector<Eigen::Vector3d> local_points;
        std::vector<int> local_indices;

        // 添加已知墙体点
        std::vector<int> wall_neighbor_indices;
        std::vector<double> wall_neighbor_distances;
        wall_kdtree.SearchRadius(wall_point, search_radius_,
            wall_neighbor_indices, wall_neighbor_distances);

        for (int idx : wall_neighbor_indices) {
            local_points.push_back(wall_points[idx]);
            local_indices.push_back(wall_indices[idx]); // 原始索引
        }

        // 添加候选未标记点
        for (int idx : unlabeled_indices) {
            local_points.push_back(Eigen::Vector3d(points[idx].x, points[idx].y, points[idx].z));
            local_indices.push_back(idx);
        }

        if (local_points.size() < min_plane_points) continue;

        // 拟合平面并评估共面性
        PlaneFitResult plane_result = fit_plane_and_evaluate(local_points);

        // 如果平面拟合质量足够好，将共面的未标记点补全
        if (plane_result.score >= min_plane_score) {
            for (size_t j = wall_neighbor_indices.size(); j < local_indices.size(); ++j) {
                int candidate_idx = local_indices[j];
                Eigen::Vector3d candidate_point = local_points[j];

                // 计算点到平面的距离
                double distance = point_to_plane_distance(candidate_point,
                    plane_result.plane_point,
                    plane_result.plane_normal);

                if (distance <= plane_distance_threshold) {
#pragma omp critical
                    {
                        if (wall_labels[candidate_idx] == 0) { // 双重检查
                            wall_labels[candidate_idx] = 1;
                            filled_count++;
                        }
                    }
                }
            }
        }
    }

    std::cout << "[WallFiller] 基于共面性补全了 " << filled_count << " 个墙体点" << std::endl;
}

PlaneFitResult WallDetector::fit_plane_and_evaluate(
    const std::vector<Eigen::Vector3d>& points)
{
    PlaneFitResult result;

    if (points.size() < 3) {
        result.score = 0.0;
        return result;
    }

    // 计算质心
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (const auto& p : points) {
        centroid += p;
    }
    centroid /= points.size();
    result.plane_point = centroid;

    // 计算协方差矩阵
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const auto& p : points) {
        Eigen::Vector3d centered = p - centroid;
        covariance += centered * centered.transpose();
    }

    // 特征分解
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen_solver(covariance);
    Eigen::Vector3d eigenvalues = eigen_solver.eigenvalues();
    Eigen::Matrix3d eigenvectors = eigen_solver.eigenvectors();

    // 最小特征值对应的特征向量即为平面法向量
    result.plane_normal = eigenvectors.col(0);

    // 计算平面拟合质量得分
    // 基于特征值的比率：最小特征值越小，平面拟合越好
    double total_variance = eigenvalues.sum();
    double planar_variance = eigenvalues(0); // 最小特征值
    result.score = 1.0 - (planar_variance / total_variance);

    // 计算内点数量（距离平面小于阈值的点）
    result.inlier_count = 0;
    for (const auto& p : points) {
        double distance = point_to_plane_distance(p, centroid, result.plane_normal);
        if (distance <= 0.1) { // 内点阈值
            result.inlier_count++;
        }
    }

    return result;
}

double WallDetector::point_to_plane_distance(
    const Eigen::Vector3d& point,
    const Eigen::Vector3d& plane_point,
    const Eigen::Vector3d& plane_normal)
{
    return std::fabs(plane_normal.dot(point - plane_point));
}

// ----------  写 ply 工具  ----------
//struct PN { float x, y, z, nx, ny, nz; };

static bool writePN_ascii(const std::string& path, const std::vector<PN>& v)
{
    FILE* fp = nullptr;
    fopen_s(&fp, path.c_str(), "w");
    if (!fp) return false;
    fprintf(fp, "ply\nformat ascii 1.0\nelement vertex %zu\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "end_header\n", v.size());
    for (auto& p : v) fprintf(fp, "%f %f %f %f %f %f\n", p.x, p.y, p.z, p.nx, p.ny, p.nz);
    fclose(fp); return true;
}

static bool readLabel_txt(const std::string& path, std::vector<int>& lbl)
{
    lbl.clear();

    FILE* fp = nullptr;
#ifdef _MSC_VER
    fopen_s(&fp, path.c_str(), "r");  // ✅ Windows 安全函数
#else
    fp = fopen(path.c_str(), "r");    // ✅ Linux/macOS 原版
#endif

    if (!fp) return false;

    int v;
    while (fscanf(fp, "%d", &v) == 1)
        lbl.push_back(v);

    fclose(fp);
    return !lbl.empty();
}

void WallDetector::detect_walls_from_las(
    std::vector<PointData>& points,
    const std::vector<PointData>& non_ground_pts,
    const std::vector<int>& nonGroundIdx,
    const std::string& las_output_path)
{
    std::cout << "[WallDetector] 非地面点数: " << non_ground_pts.size() << std::endl;
    // Step1: 计算法向量
    std::vector<Eigen::Vector3d> normals;
    compute_normals_open3d(non_ground_pts, normals, 30, 1.0);

    // Step2: 构造 PN 数据
    std::vector<PN> pn_points;
    pn_points.reserve(non_ground_pts.size());
    for (size_t i = 0; i < non_ground_pts.size(); ++i) {
        PN p;
        p.x = non_ground_pts[i].x;
        p.y = non_ground_pts[i].y;
        p.z = non_ground_pts[i].z;
        p.nx = normals[i].x();
        p.ny = normals[i].y();
        p.nz = normals[i].z();
        pn_points.push_back(p);
    }

    //// Step3: 写 PLY
    //if (writePN_ascii(ply_output_path, pn_points))
    //    std::cout << "[WallDetector] PLY 写入成功: " << ply_output_path << std::endl;
    //else
    //    std::cerr << "[WallDetector] PLY 写入失败: " << ply_output_path << std::endl;

    // Step4: 标记墙面
    std::vector<uint8_t> wall_labels;
    detect_walls_by_orientation(
        non_ground_pts,
        normals,
        wall_labels,
        20,         // top_n 
        2.0,        // min_height 
        1.5,        // min_aspect_ratio 
        0.3        // min_fill_ratio 
    );

    fill_wall_points_by_coplanarity(non_ground_pts, wall_labels,
        0.5,  // 严格平面距离
        0.7,   // 高平面质量要求
        15     // 较多内点要求
    );

    // Step5: 提取天花板点（改进版本，避免高度干扰）
    std::vector<uint8_t> ceiling_labels;
    extract_ceiling_points_by_height_distribution(non_ground_pts, ceiling_labels);
    complete_ceiling_points_with_contour(non_ground_pts, ceiling_labels,
        0.2,   // search_radius 
        0.0    // contour_expansion
    );
    // Step3: 映射回原始点云
    for (size_t i = 0; i < nonGroundIdx.size(); ++i) {
        if (wall_labels[i] == 1) {           // 墙
            points[nonGroundIdx[i]].wall_label = 1;
        }
        else if (ceiling_labels[i] == 1) {    // 天花板
            points[nonGroundIdx[i]].wall_label = 3;
        }
    }

    // Step4: 输出 LAS
    write_las(las_output_path, points);
    std::cout << "[WallDetector] 墙面检测完成, 输出文件: " << las_output_path << std::endl;
}
