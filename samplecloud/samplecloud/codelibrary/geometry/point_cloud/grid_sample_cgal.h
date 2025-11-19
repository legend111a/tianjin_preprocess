
#pragma once
#include "codelibrary/geometry/kernel/point_3d.h"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Point_set_3.h>
#include <CGAL/grid_simplify_point_set.h>

// types
typedef CGAL::Exact_predicates_inexact_constructions_kernel Kernel;
typedef Kernel::Point_3 Point_3;
typedef Kernel::Vector_3 Vector_3;

namespace cl
{
	namespace geometry
	{
		namespace point_cloud
		{  /**
            * Grid sampling using CGAL.
            */
			template<typename PointT>
			void GridSampling(Array<PointT>& points, Array<PointT>& sampled_points, double epsilon)
			{
				const uint32_t point_number = points.size();
				std::vector<Point_3> cgal_points;

				// Grid sampling using CGAL.
				for (uint32_t i = 0; i < point_number; ++i)
				{
					cgal_points.emplace_back(Point_3(points[i].x, points[i].y, points[i].z));
				}

				auto gsim_it = CGAL::grid_simplify_point_set(cgal_points, epsilon);

				cgal_points.erase(gsim_it, cgal_points.end());

				for (uint32_t i = 0; i < cgal_points.size(); ++i)
				{
					sampled_points.push_back(RPoint3D(cgal_points[i].x(), cgal_points[i].y(), cgal_points[i].z()));
				}
			}
		}
	}
}
