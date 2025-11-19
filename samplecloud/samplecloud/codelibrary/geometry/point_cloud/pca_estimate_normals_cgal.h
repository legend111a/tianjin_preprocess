#ifndef PCA_ESTIMATE_NORMALS_CGAL_H_
#define PCA_ESTIMATE_NORMALS_CGAL_H_
#pragma once

#include "codelibrary/geometry/kernel/point_3d.h"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/pca_estimate_normals.h>
#include <CGAL/mst_orient_normals.h>
// Types
typedef CGAL::Exact_predicates_inexact_constructions_kernel Kernel;
typedef Kernel::Point_3 cgal_point;
typedef Kernel::Vector_3 cgal_vector;
// Point with normal vector stored in a std::pair.
typedef std::pair<cgal_point, cgal_vector> PointVectorPair;
// Concurrency
typedef CGAL::Parallel_if_available_tag Concurrency_tag;

namespace cl
{
	// Estimate normal using PCA.
	void generate_smooth_normals(cl::Array<cl::RPoint3D>& V, cl::Array<cl::RPoint3D>& N, int nn = 10, bool is_orient = true)
	{
		// Initialize normal.
		N.resize(V.size(), cl::RPoint3D(0.0, 0.0, 0.0));

		// Transform to CGAL points.
		std::list<PointVectorPair> points;
		for (uint32_t i = 0; i < V.size(); ++i)
		{
			PointVectorPair pt(cgal_point(V[i].x, V[i].y, V[i].z), cgal_vector(0, 0, 0));
			points.push_back(pt);
		}

		// Estimates normals with PCA.
		CGAL::pca_estimate_normals<Concurrency_tag>
			(points, nn,
				CGAL::parameters::point_map(CGAL::First_of_pair_property_map<PointVectorPair>())
				.normal_map(CGAL::Second_of_pair_property_map<PointVectorPair>()));

		// Orients normals.
		if (is_orient)
		{
			CGAL::mst_orient_normals(points, nn,
				CGAL::parameters::point_map(CGAL::First_of_pair_property_map<PointVectorPair>())
				.normal_map(CGAL::Second_of_pair_property_map<PointVectorPair>()));
		}

		int32_t i = 0;
		std::list<PointVectorPair>::iterator iter;
		for (iter = points.begin(); iter != points.end(); ++iter, ++i)
		{
			const float normal_x = iter->second.x();
			const float normal_y = iter->second.y();
			const float normal_z = iter->second.z();
			//Filter invalid normals.
			if (std::isnan(normal_x) || std::isnan(normal_y) || std::isnan(normal_z))
			{
				continue;
			}

			N[i].x = normal_x;
			N[i].y = normal_y;
			N[i].z = normal_z;
		}
	}
}

#endif
