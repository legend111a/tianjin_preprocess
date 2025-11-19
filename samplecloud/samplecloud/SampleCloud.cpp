// SampleCloud.cpp : 此文件包含 "main" 函数。程序执行将在此处开始并结束。
//


#include <cstdint>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <cmath>
#include <Eigen/Dense>

#include "sampling.h"




int main()
{
	std::string in_file = "E:\\Project\\Data\\Data\\1.las";
	// Read the input las file.
	PointWithLabel point_cloud;
	if (!cl::geometry::io::read_LAS<int>(in_file, point_cloud))
	{
		return 1;
		//continue;
	}
	

    // The sampling interval.
	double resolution = 0.02;
	//std::string ou_dir = "E:\\Project\\Data\\Data\\";

	//Splitter sspliter;
	//sspliter.splitPointCloud(point_cloud, 2, 2, ou_dir);

	std::string out_file = "E:\\Project\\Data\\Data\\1-0.02.las";
	PointWithLabel sampled_cloud;
	Downsampler dsampler(0.02);
	dsampler.downsample(point_cloud, sampled_cloud);
	cl::geometry::io::write_LAS<int>(out_file, sampled_cloud);

}

// 运行程序: Ctrl + F5 或调试 >“开始执行(不调试)”菜单
// 调试程序: F5 或调试 >“开始调试”菜单

// 入门使用技巧: 
//   1. 使用解决方案资源管理器窗口添加/管理文件
//   2. 使用团队资源管理器窗口连接到源代码管理
//   3. 使用输出窗口查看生成输出和其他消息
//   4. 使用错误列表窗口查看错误
//   5. 转到“项目”>“添加新项”以创建新的代码文件，或转到“项目”>“添加现有项”以将现有代码文件添加到项目
//   6. 将来，若要再次打开此项目，请转到“文件”>“打开”>“项目”并选择 .sln 文件
