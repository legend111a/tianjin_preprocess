#pragma once
#define NOMINMAX
#include <vector>
#include <string>
#include <cstdint>
#include <Eigen/Dense>
#include <unordered_set>   

struct PointData {
    double x, y, z;
    uint16_t r = 0, g = 0, b = 0;
    uint8_t wall_label = 0;
};

struct PlaneFitResult {
    Eigen::Vector3d plane_point;    // 平面上的一点
    Eigen::Vector3d plane_normal;   // 平面法向量
    double score;                   // 平面拟合质量得分 (0-1)
    int inlier_count;               // 内点数量
};

struct RoofContour {
    double min_x, max_x, min_y, max_y;
    std::vector<Eigen::Vector2d> convex_hull; // 凸包点（可选，用于更精确的轮廓）
};

struct WallClusterFeatures {
    double min_x, max_x, min_y, max_y, min_z, max_z;
    double height;          // 高度
    double aspect_ratio;    // 长宽比
    double area;            // 投影面积
    double fill_ratio;      // 填充度
    int point_count;        // 点数
};

struct VoxelIndex {
    int ix, iy, iz;
    bool operator==(const VoxelIndex& o) const {
        return ix == o.ix && iy == o.iy && iz == o.iz;
    }
};

namespace std {
    template<> struct hash<VoxelIndex> {
        size_t operator()(const VoxelIndex& v) const {
            return std::hash<int>()(v.ix) ^ (std::hash<int>()(v.iy) << 1) ^ (std::hash<int>()(v.iz) << 2);
        }
    };
};

inline WallClusterFeatures compute_cluster_features(
    const std::vector<PointData>& points,
    const std::vector<int>& indices)
{
    WallClusterFeatures f;

    /* ---------- 1. 包围盒 ---------- */
    f.min_x = f.min_y = f.min_z = (std::numeric_limits<double>::max)();
    f.max_x = f.max_y = f.max_z = -(std::numeric_limits<double>::max)();
    for (int idx : indices) {
        const auto& p = points[idx];
        f.min_x = (std::min)(f.min_x, p.x);  f.max_x = (std::max)(f.max_x, p.x);
        f.min_y = (std::min)(f.min_y, p.y);  f.max_y = (std::max)(f.max_y, p.y);
        f.min_z = (std::min)(f.min_z, p.z);  f.max_z = (std::max)(f.max_z, p.z);
    }
    double ex = f.max_x - f.min_x;
    double ey = f.max_y - f.min_y;
    double ez = f.max_z - f.min_z;
    f.height = ez;
    f.aspect_ratio = (std::max)(ex, ey) / (std::max)((std::min)(ex, ey), 0.1);
    f.area = ex * ey;
    f.point_count = indices.size();

    /* ---------- 2. voxel 投票 ---------- */
    const int GRID = 5;                 // 每维格子数，可调
    const double vx = ex / GRID;         // voxel 尺寸
    const double vy = ey / GRID;
    const double vz = ez / GRID;
    if (vx <= 0 || vy <= 0 || vz <= 0) { // 退化
        f.fill_ratio = 0;
        return f;
    }
    std::unordered_set<VoxelIndex> occupied;
    for (int idx : indices) {
        const auto& p = points[idx];
        int ix = static_cast<int>((p.x - f.min_x) / vx);
        int iy = static_cast<int>((p.y - f.min_y) / vy);
        int iz = static_cast<int>((p.z - f.min_z) / vz);
        ix = std::clamp(ix, 0, GRID - 1);
        iy = std::clamp(iy, 0, GRID - 1);
        iz = std::clamp(iz, 0, GRID - 1);
        occupied.emplace(VoxelIndex{ ix, iy, iz });
    }
    int total_voxels = GRID * GRID * GRID;
    f.fill_ratio = static_cast<double>(occupied.size()) / total_voxels;
    return f;
};

class WallDetector {
public:
    WallDetector(double normal_threshold = 0.75,
        double min_area = 50,
        double min_fill_ratio = 0.5,
        double search_radius = 0.6,
        double min_extent = 2,
        double min_ceil_height = 3,
        int min_cluster_points = 200,
        double height_tolerance = 0.5);

    // 核心接口：输入 LAS，输出 LAS
    void detect_walls_from_las(
        std::vector<PointData>& points,
        const std::vector<PointData>& non_ground_pts,
        const std::vector<int>& nonGroundIdx,
        const std::string& las_output_path);

    // 读取 LAS
    void read_las(const std::string& path, std::vector<PointData>& points);

    // 写 LAS
    void write_las(const std::string& path, const std::vector<PointData>& points, bool write_label);

public:
    // 使用 Open3D 计算法向量
    void compute_normals_open3d(const std::vector<PointData>& points,
        std::vector<Eigen::Vector3d>& normals,
        int k, double radius);

    // DBSCAN 聚类
    void run_dbscan(
        const std::vector<Eigen::Vector2d>& xy_points,
        std::vector<int>& labels,
        double eps,
        int min_samples);

    void run_dbscan_3d_open3d(const std::vector<Eigen::Vector3d>& points,
        std::vector<int>& labels,
        double eps,
        int min_samples);

    // 检测墙点新版，不使用pdpc
    void extract_ceiling_points_by_height_distribution(
        const std::vector<PointData>& points,
        std::vector<uint8_t>& ceiling_labels);

    void complete_ceiling_points_with_contour(
        const std::vector<PointData>& points,
        std::vector<uint8_t>& ceiling_labels,
        double search_radius,
        double contour_expansion = 1.0);

    RoofContour compute_roof_contour(
        const std::vector<PointData>& points,
        const std::vector<uint8_t>& ceiling_labels,
        double expansion);

    bool is_point_in_contour(
        const PointData& point,
        const RoofContour& contour);

public:
    bool is_wall_cluster(const WallClusterFeatures& f,
        double min_height,
        double min_aspect_ratio,
        double min_fill_ratio);

    void detect_walls_by_orientation(
        const std::vector<PointData>& points,
        const std::vector<Eigen::Vector3d>& normals,
        std::vector<uint8_t>& wall_labels,
        int top_n,
        double min_height,
        double min_aspect_ratio,
        double min_fill_ratio)
    {
        wall_labels.resize(points.size(), 0);

        // 分别处理X方向和Y方向的墙体
        detect_walls_in_direction(points, normals, wall_labels,
            top_n, min_height, min_aspect_ratio, min_fill_ratio, true); // X方向

        detect_walls_in_direction(points, normals, wall_labels,
            top_n, min_height, min_aspect_ratio, min_fill_ratio, false); // Y方向
    };

    void detect_walls_in_direction(
        const std::vector<PointData>& points,
        const std::vector<Eigen::Vector3d>& normals,
        std::vector<uint8_t>& wall_labels,
        int top_n,
        double min_height,
        double min_aspect_ratio,
        double min_fill_ratio,
        bool is_x_direction);

    double point_to_plane_distance(
        const Eigen::Vector3d& point,
        const Eigen::Vector3d& plane_point,
        const Eigen::Vector3d& plane_normal);

    PlaneFitResult fit_plane_and_evaluate(
        const std::vector<Eigen::Vector3d>& points);

    void fill_wall_points_by_coplanarity(
        const std::vector<PointData>& points,
        std::vector<uint8_t>& wall_labels,
        double plane_distance_threshold,
        double min_plane_score,
        int min_plane_points);

    bool is_point_near_wall_plane(
        const Eigen::Vector3d& point,
        const std::vector<Eigen::Vector3d>& wall_points,
        const std::vector<int>& neighbor_indices,
        double max_distance)
    {
        if (neighbor_indices.size() < 3) return false;

        // 使用RANSAC拟合局部平面
        std::vector<Eigen::Vector3d> local_points;
        for (int idx : neighbor_indices) {
            local_points.push_back(wall_points[idx]);
        }

        // 简化的平面拟合：使用PCA
        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        for (const auto& p : local_points) {
            centroid += p;
        }
        centroid /= local_points.size();

        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (const auto& p : local_points) {
            Eigen::Vector3d centered = p - centroid;
            covariance += centered * centered.transpose();
        }

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen_solver(covariance);
        Eigen::Vector3d plane_normal = eigen_solver.eigenvectors().col(0); // 最小特征值对应的特征向量

        // 计算点到平面的距离
        double distance = std::fabs(plane_normal.dot(point - centroid));
        return distance <= max_distance;
    }


private:
    double normal_threshold_;
    double min_area_;
    double min_fill_ratio_;
    double search_radius_;
    double min_extent_;
    double min_ceil_height_;
    int min_cluster_points_;
    double height_tolerance_;
};
