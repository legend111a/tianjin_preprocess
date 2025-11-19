#pragma once
#include <algorithm>
#include <iostream>
#include <unordered_map>
#include <fstream>
#include "codelibrary/geometry/io/las_io.h"
#include "codelibrary/geometry/point_cloud/grid_sample_cgal.h"

typedef cl::geometry::io::Point_Cloud_LAS PointWithLabel;

// ---- 格网索引结构 ----
struct GridIndex
{
	long long x, y, z;

	bool operator==(const GridIndex& other) const
	{
		return x == other.x && y == other.y && z == other.z;
	}
};

// ---- 为unordered_map定义哈希函数 ----
namespace std
{
	template<>
	struct hash<GridIndex>
	{
		size_t operator()(const GridIndex& index) const
		{
			size_t h1 = hash<long long>()(index.x);
			size_t h2 = hash<long long>()(index.y);
			size_t h3 = hash<long long>()(index.z);
			return h1 ^ (h2 << 1) ^ (h3 << 2);
		}
	};
}



//点云分块
class Splitter
{
public:

	Splitter() {}
	~Splitter() {}

	int min_value(int a, int b) {
		return (a < b) ? a : b;
	}

	int max_value(int a, int b) {
		return (a > b) ? a : b;
	}
	// 简单分块函数
	bool splitPointCloud(const PointWithLabel& points,
		int num_blocks_x, int num_blocks_y,
		const std::string& output_dir)
	{

		// 计算边界
		double min_x = points.points[0].x, max_x = points.points[0].x;
		double min_y = points.points[0].y, max_y = points.points[0].y;

		for (const auto& p : points.points)
		{
			min_x = min_value(min_x, p.x);
			max_x = max_value(max_x, p.x);
			min_y = min_value(min_y, p.y);
			max_y = max_value(max_y, p.y);
		}

		// 创建分块
		double block_size_x = (max_x - min_x) / num_blocks_x;
		double block_size_y = (max_y - min_y) / num_blocks_y;

		std::vector<std::vector<size_t>> blocks(num_blocks_x * num_blocks_y);

		// 分配点到块
		size_t i = 0;
		for (const auto& point : points.points) {
			int block_x = min_value(static_cast<int>((point.x - min_x) / block_size_x), num_blocks_x - 1);
			int block_y = min_value(static_cast<int>((point.y - min_y) / block_size_y), num_blocks_y - 1);
			int block_index = block_y * num_blocks_x + block_x;
			blocks[block_index].push_back(i);
			++i;
		}

		// 保存块
		for (int y = 0; y < num_blocks_y; ++y)
		{
			for (int x = 0; x < num_blocks_x; ++x)
			{
				int index = y * num_blocks_x + x;
				if (!blocks[index].empty())
				{
					std::string filename = output_dir + "block_" + std::to_string(index) + ".las";

					PointWithLabel sampled_points;
					sampled_points.header.minimum = points.header.minimum;
					sampled_points.header.maximum = points.header.maximum;
					sampled_points.header.offset = points.header.offset;
					sampled_points.header.scale = points.header.scale;
					sampled_points.header.point_data_format = points.header.point_data_format;
					sampled_points.header.point_data_record_length = points.header.point_data_record_length;
					sampled_points.header.version_major = points.header.version_major;
					sampled_points.header.version_minor = points.header.version_minor;
					sampled_points.header.number_of_point_records = blocks[index].size();

					for (auto& i : blocks[index])
					{
						sampled_points.points.push_back(points.points.at(i));
						sampled_points.classifications.push_back(points.classifications.at(i));
						sampled_points.R.push_back(points.R.at(i));
						sampled_points.G.push_back(points.G.at(i));
						sampled_points.B.push_back(points.B.at(i));
					}


					cl::geometry::io::write_LAS<int>(filename, sampled_points);
				}
			}
		}

		return true;
	}

};

// ---- Downsampler类定义 ----
class Downsampler
{
public:
	Downsampler(double resolution = 0.02) : resolution_(resolution) {}
	Downsampler() {}

	// ✅ 降采样 + 输出原始点映射
	void downsample(const PointWithLabel& points, PointWithLabel& downsampled_points,
		const std::string& mapping_output_path = "")
	{
		std::unordered_map<GridIndex, std::vector<size_t>> grid_map;
		shift_ = points.points[0];

		// 原始点数
		const size_t N = points.points.size();

		// 每个原始点对应的降采样点索引（初始化为-1）
		std::vector<int> orig_to_down_idx(N, -1);

		// ---- 1️⃣ 建立格网 ----
		size_t i = 0;
		for (const auto& point : points.points)
		{
			GridIndex index = calculateGridIndex(point);
			grid_map[index].push_back(i);
			++i;
		}

		// ---- 2️⃣ 生成降采样点 ----
		downsampled_points.points.reserve(grid_map.size());
		downsampled_points.classifications.reserve(grid_map.size());
		downsampled_points.R.reserve(grid_map.size());
		downsampled_points.G.reserve(grid_map.size());
		downsampled_points.B.reserve(grid_map.size());

		// 记录每个格网对应的降采样点序号
		std::unordered_map<GridIndex, int> grid_to_down_idx;
		grid_to_down_idx.reserve(grid_map.size());

		int down_idx = 0;
		for (const auto& [index, grid_points] : grid_map)
		{
			if (!grid_points.empty())
			{
				size_t s_id = calculateGridCenter(points, grid_points, index);
				downsampled_points.points.push_back(points.points[s_id]);
				downsampled_points.classifications.push_back(points.classifications[s_id]);
				downsampled_points.R.push_back(points.R[s_id]);
				downsampled_points.G.push_back(points.G[s_id]);
				downsampled_points.B.push_back(points.B[s_id]);

				grid_to_down_idx[index] = down_idx;

				// 原始点索引 → 降采样点索引
				for (size_t pid : grid_points)
					orig_to_down_idx[pid] = down_idx;

				++down_idx;
			}
		}

		// ---- 3️⃣ 设置LAS头 ----
		downsampled_points.header = points.header;
		downsampled_points.header.number_of_point_records = downsampled_points.points.size();

		// ---- 4️⃣ 可选：保存映射 ----
		if (!mapping_output_path.empty())
		{
			std::ofstream fout(mapping_output_path, std::ios::binary);
			if (!fout)
			{
				std::cerr << "❌ 无法写入映射文件：" << mapping_output_path << std::endl;
			}
			else
			{
				fout.write(reinterpret_cast<const char*>(orig_to_down_idx.data()),
					orig_to_down_idx.size() * sizeof(int));
				fout.close();
				std::cout << "✅ 映射文件已保存：" << mapping_output_path
					<< " （原始点数：" << orig_to_down_idx.size() << "）" << std::endl;
			}
		}
	}

private:
	GridIndex calculateGridIndex(const cl::RPoint3D& point) const
	{
		long long grid_x = static_cast<long long>(std::floor((point.x - shift_.x) / resolution_));
		long long grid_y = static_cast<long long>(std::floor((point.y - shift_.y) / resolution_));
		long long grid_z = static_cast<long long>(std::floor((point.z - shift_.z) / resolution_));
		return { grid_x, grid_y, grid_z };
	}

	size_t calculateGridCenter(const PointWithLabel& points,
		const std::vector<size_t>& grid_points,
		const GridIndex& index) const
	{
		double center_x = (index.x + 0.5) * resolution_;
		double center_y = (index.y + 0.5) * resolution_;
		double center_z = (index.z + 0.5) * resolution_;

		double min_dist = 1e12;
		size_t closest_id = grid_points[0];
		for (size_t pid : grid_points)
		{
			double dx = points.points[pid].x - shift_.x - center_x;
			double dy = points.points[pid].y - shift_.y - center_y;
			double dz = points.points[pid].z - shift_.z - center_z;
			double d2 = dx * dx + dy * dy + dz * dz;
			if (d2 < min_dist)
			{
				min_dist = d2;
				closest_id = pid;
			}
		}
		return closest_id;
	}

private:
	double resolution_;
	cl::RPoint3D shift_;
};
