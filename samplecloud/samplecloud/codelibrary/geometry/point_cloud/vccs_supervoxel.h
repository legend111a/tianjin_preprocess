//
// Copyright 2016 Yangbin Lin. All Rights Reserved.
//
// Author: yblin@jmu.edu.cn (Yangbin Lin),
//
// This code is slightly modified by dumeng21@mails.ucas.ac.cn (Meng Du). 
//

#ifndef VCCS_SUPERVOXEL_H_
#define VCCS_SUPERVOXEL_H_

#include <algorithm>
#include <map>

#include "codelibrary/base/algorithm.h"
#include "codelibrary/base/macros.h"
#include "codelibrary/geometry/kernel/point_3d.h"
#include "codelibrary/geometry/point_cloud/pca_estimate_normals.h"
#include "codelibrary/geometry/util/distance_3d.h"
#include "codelibrary/util/tree/kd_tree.h"
#include "codelibrary/util/tree/octree.h"

namespace cl
{
	namespace geometry
	{
		namespace point_cloud
		{
			/// VCCS Supervoxel Segmentation for 3D Point Cloud.
			/**
			 * Reference:
			 *   Papon J, Abramov A, Schoeler M, et al. Voxel cloud connectivity
			 *   segmentation-supervoxels for point clouds[C]. Computer Vision and Pattern
			 *   Recognition (CVPR), 2013 IEEE Conference on. IEEE, 2013: 2027-2034.
			 */
			class VCCSSupervoxel {
			public:
				/**
				 * A voxel represents a subset of point cloud, in a regularly spaced,
				 * three-dimensional grid.
				 */
				struct Voxel {
					int id;                       /// ID of this voxel.
					int key_x, key_y, key_z;      /// Index of this voxel in the octree.
					int            supervoxel_id; /// ID of supervoxel that owns this voxel.
					cl::RPoint3D   centroid;      /// Centroid point of this voxel.
					cl::RVector3D  normal;        /// Normal vector of this voxel.
					cl::Array<int> indices;       /// Indices of points in this voxel.
					cl::Array<int> neighbors;     /// Neigbor voxels.
					double         distance;      /// Distance to the supervoxel.
				};

				/**
				 * The supervoxel is represented by a pair (point, normal).
				 */
				struct Supervoxel {
					Supervoxel() {}

					Supervoxel(const cl::RPoint3D& p, const cl::RVector3D& n)
						: point(p), normal(n) {}

					cl::RPoint3D   point;        /// The supervoxel centroid.
					cl::RVector3D  normal;       /// The supervoxel normal.
					cl::Array<int> indices;      /// The indices of points in a supervoxel.
					cl::Array<int> neighbors;    /// The neighboring supervoxels of this supervoxel.
				};

				/**
				 * Construct the supervoxel.
				 */
				VCCSSupervoxel(cl::Array<cl::RPoint3D>& input, cl::Array<cl::RPoint3D>& normals, double resolution,
					double seed_resolution) :
					resolution_(resolution),
					seed_resolution_(seed_resolution),
					spatial_importance_(0.4),
					normal_importance_(1.0),
					input_(input),
					normals_(normals) {
					assert(resolution_ > 0.0);
					assert(seed_resolution_ >= 2.0 * resolution_);
					size_points_ = input_.size();
					assert(size_points_ > 0);
				}

				void setSpatialImportance(double spatial_importance) {
					assert(spatial_importance >= 0.0);

					spatial_importance_ = spatial_importance;
				}

				void setNormalImportance(double normal_importance) {
					assert(normal_importance >= 0.0);

					normal_importance_ = normal_importance;
				}

				/**
				 * Segment the given point cloud. It returns an array 'labels' and
				 * supervoxels.
				 * labels[i] denotes the id of supervoxel that owns the i-th point.
				 */
				bool Segment(cl::Array<int>* labels,
					cl::Array<Supervoxel>* supervoxels) {
					assert(labels);
					assert(supervoxels);

					// Preparaion for segmentation.
					bool is_valid = prepareForSegmentation();

					if (!is_valid) return false;
					// Indicater.
					is_accessible_.resize(input_.size(), 1);
					// Spatial seeding.
					InitialSupervoxelSeeds();

					// Initialize the supervoxel size.
					supervoxels->resize(seed_supervoxels_.size());

					for (Voxel& v : voxels_) {
						v.supervoxel_id = -1;
						v.distance = DBL_MAX;
					}

					// Initial supervoxels.
					cl::Array<Voxel*> queue = seed_supervoxels_;
					for (int i = 0; i < seed_supervoxels_.size(); ++i) {
						Voxel* v = seed_supervoxels_[i];
						v->supervoxel_id = i;
						v->distance = 0.0;
						(*supervoxels)[i] = Supervoxel(v->centroid, v->normal);
					}

					// Expand supervoxels.
					const int depth = 1.8 * seed_resolution_ / resolution_;

					for (int i = 1; i < depth; ++i) {
						cl::Array<Voxel*> new_queue;
						for (Voxel* cur : queue) {
							const Supervoxel& s = (*supervoxels)[cur->supervoxel_id];

							for (int neighbor : cur->neighbors) {
								Voxel& v1 = voxels_[neighbor];
								//If the voxel has an owner skip it.
								if (v1.supervoxel_id == cur->supervoxel_id || v1.supervoxel_id != -1) continue;

								double dis = VoxelDistance(v1, s);
								if (dis < v1.distance) {
									v1.distance = dis;
									v1.supervoxel_id = cur->supervoxel_id;
									new_queue.push_back(&v1);
								}
							}
						}
						queue = new_queue;

						// Update supervoxels.
						UpdateSupervoxels(supervoxels);
					}

					labels->resize(size_points_);
					std::fill(labels->begin(), labels->end(), -1);
					for (const Voxel& v : voxels_) {
						for (int index : v.indices) {
							(*labels)[index] = v.supervoxel_id;
						}
					}

					return true;
				}

				/**
				 * Get a multimap which gives supervoxel adjacency.
				 * label_adjacency Multi-Map which maps a supervoxel label to all adjacent supervoxel labels
				 */
				void getSupervoxelAdjacency(std::multimap<int, int>& label_adjacency) {
					label_adjacency.clear();
					//Obtain the voxels in each supervoxel.
					cl::Array<cl::Array<int>> clusters(seed_supervoxels_.size());
					for (auto& v : voxels_) {
						if (v.supervoxel_id != -1) {
							clusters[v.supervoxel_id].push_back(v.id);
						}
					}

					//Obtian the neighboring supervoxels for each supervoxel.
					cl::Array<cl::Array<int>> neighbors(seed_supervoxels_.size());
					for (int i = 0; i < neighbors.size(); ++i) {
						neighbors[i].push_back(i);
					}

					for (auto& c : clusters) {
						for (auto& v_id : c) {
							int cur_supervoxel_id = voxels_[v_id].supervoxel_id;

							if (cur_supervoxel_id == -1) continue;

							for (auto& nv_id : voxels_[v_id].neighbors) {
								if (voxels_[nv_id].supervoxel_id != cur_supervoxel_id && voxels_[nv_id].supervoxel_id != -1) {
									auto iter = std::find(neighbors[cur_supervoxel_id].begin(), neighbors[cur_supervoxel_id].end(), voxels_[nv_id].supervoxel_id);

									if (iter == neighbors[cur_supervoxel_id].end()) {
										neighbors[cur_supervoxel_id].push_back(voxels_[nv_id].supervoxel_id);
									}
								}
							}
						}
					}

					//Create a map recording the supervoxel adjacency.
					for (int i = 0; i < neighbors.size(); ++i) {
						for (auto& sv_id : neighbors[i]) {
							label_adjacency.insert(std::pair<int, int>(i, sv_id));
						}
					}
				}

				// Return point cloud of voxels.
				const cl::Array<Voxel>& voxels() const { return voxels_; }

				// Return bounding box.
				const cl::Box3D<double>& box() const { return box_; }
			private:
				/**
				 * This method simply checks if it is possible to execute the segmentation algorithm with
				 * the current settings. If it is possible then it returns true.
				 */
				bool prepareForSegmentation()
				{
					if (input_.empty()) return false;

					//Here the param is_compute_neighbors is true for create the adjacency graph.
					Voxelize(input_.begin(), input_.end(), resolution_, true, &voxels_);

					// Compute the normals.
					if (!normals_.empty()) {
						for (Voxel& v : voxels_) {
							v.normal = cl::RVector3D(0, 0, 0);

							for (int index : v.indices) {
								v.normal += normals_[index].ToVector();
							}
							v.normal /= static_cast<double>(v.indices.size());
						}
					}
					else {
						for (Voxel& v : voxels_) {
							cl::Array<cl::RPoint3D> points;
							for (int index : v.indices) {
								points.push_back(input_[index]);
							}
							for (int neighbor : v.neighbors) {
								const Voxel& v1 = voxels_[neighbor];
								for (int index : v1.indices) {
									points.push_back(input_[index]);
								}
							}

							cl::geometry::point_cloud::PCAEstimateNormal(points.begin(),
								points.end(),
								&v.normal);
						}
					}

					return true;
				}
				/**
				 * Initial supervoxel seeds.
				 */
				void InitialSupervoxelSeeds() {
					cl::Array<cl::RPoint3D> voxel_points;
					voxel_points.reserve(voxels_.size());
					for (const Voxel& v : voxels_) {
						voxel_points.push_back(v.centroid);
					}

					cl::Array<Voxel> seed_points;
					Voxelize(voxel_points.begin(), voxel_points.end(), seed_resolution_,
						false, &seed_points);
					cl::KDTree<cl::RPoint3D> kd_tree(voxel_points.begin(),
						voxel_points.end());

					cl::Array<int> voxel_indices(seed_points.size());
					for (int i = 0; i < seed_points.size(); ++i) {
						kd_tree.FindNearestPoint(seed_points[i].centroid,
							&voxel_indices[i]);
					}

					seed_supervoxels_.reserve(seed_points.size());

					double search_radius = 0.5 * seed_resolution_;
					double sqr_search_radius = search_radius * search_radius;

					// Compute the minimum number of voxels which fit in a planar slice
					// through search volume.
					cl::Array<int> neighbors;
					for (int voxel_id : voxel_indices) {
						Voxel& v = voxels_[voxel_id];
						kd_tree.FindRadiusNeighbors(v.centroid, sqr_search_radius,
							&neighbors);
						seed_supervoxels_.push_back(&v);
					}
				}

				/**
				 * Compute the distance from voxel to supervoxel.
				 */
				double VoxelDistance(const Voxel& v, const Supervoxel& s) const {
					double n_dist = 1.0 - std::fabs(v.normal * s.normal);
					double s_dist = cl::geometry::Distance(v.centroid, s.point) /
						seed_resolution_;
					return normal_importance_ * n_dist + spatial_importance_ * s_dist;
				}

				/**
				 * Update the supervoxels.
				 */
				void UpdateSupervoxels(cl::Array<Supervoxel>* supervoxels) {
					cl::Array<cl::Array<Voxel*>> clusters(supervoxels->size());
					for (Voxel& v : voxels_) {
						if (v.supervoxel_id != -1) {
							clusters[v.supervoxel_id].push_back(&v);
						}
					}

					for (int i = 0; i < clusters.size(); ++i) {
						cl::Array<Voxel*>& cluster = clusters[i];
						if (cluster.empty()) continue;

						Supervoxel& s = (*supervoxels)[i];

						cl::RPoint3D centroid;
						for (Voxel* voxel : cluster) {
							centroid.x += voxel->centroid.x;
							centroid.y += voxel->centroid.y;
							centroid.z += voxel->centroid.z;

							if (s.normal * voxel->normal < 0.0) {
								s.normal += -voxel->normal;
							}
							else {
								s.normal += voxel->normal;
							}
							//Record the indices of points in the supervoxel.
							for (auto& pi : voxel->indices) {
								if (is_accessible_.at(pi)) {
									s.indices.push_back(pi);
								
									is_accessible_.at(pi) = 0;
								}
							}
						}
						s.normal *= 1.0 / s.normal.norm();
						centroid.x /= cluster.size();
						centroid.y /= cluster.size();
						centroid.z /= cluster.size();

						double distance = DBL_MAX;
						Voxel* nearest_voxel = NULL;
						for (Voxel* voxel : cluster) {
							double d = cl::geometry::Distance(voxel->centroid, centroid);
							if (d < distance) {
								distance = d;
								nearest_voxel = voxel;
							}
						}

						assert(nearest_voxel);
						//The supervoxel position is the centroid of the nearest voxel.
						s.point = nearest_voxel->centroid;
					}
				}

				/**
				 * Convert point cloud into voxels.
				 */
				template <typename Iterator>
				void Voxelize(Iterator first, Iterator last, double resolution,
					bool is_compute_neighbors, cl::Array<Voxel>* voxels) {
					voxels->clear();

					cl::RBox3D box(first, last);
					int size1 = box.x_length() / resolution + 1;
					int size2 = box.y_length() / resolution + 1;
					int size3 = box.z_length() / resolution + 1;
					// Save the bounding box.
					box_.Intersect(box);

					cl::Octree<int> octree(size1, size2, size3);
					typedef typename cl::Octree<int>::LeafNode LeafNode;

					// Add the voxels into the octree.
					int index = 0;
					for (Iterator p = first; p != last; ++p, ++index) {
						int x = (p->x - box.x_min()) / resolution;
						int y = (p->y - box.y_min()) / resolution;
						int z = (p->z - box.z_min()) / resolution;
						x = cl::Clamp(x, 0, size1 - 1);
						y = cl::Clamp(y, 0, size2 - 1);
						z = cl::Clamp(z, 0, size3 - 1);

						std::pair<LeafNode*, bool> pair = octree.Insert(x, y, z,
							voxels->size());
						if (pair.second) {
							Voxel v;
							v.key_x = x;
							v.key_y = y;
							v.key_z = z;
							v.id = voxels->size();
							voxels->push_back(v);
						}
						Voxel& voxel = (*voxels)[pair.first->data()];
						voxel.indices.push_back(index);
						voxel.centroid.x += p->x;
						voxel.centroid.y += p->y;
						voxel.centroid.z += p->z;
					}

					// Compute the adjacent voxels for each voxel in the Octree.
					for (Voxel& v : *voxels) {
						v.centroid.x /= v.indices.size();
						v.centroid.y /= v.indices.size();
						v.centroid.z /= v.indices.size();
					}

					if (is_compute_neighbors) {
						// Compute the neighbors for each voxel.
						for (Voxel& v : *voxels) {
							for (int x1 = -1; x1 <= 1; ++x1) {
								for (int y1 = -1; y1 <= 1; ++y1) {
									for (int z1 = -1; z1 <= 1; ++z1) {
										int x = v.key_x + x1;
										int y = v.key_y + y1;
										int z = v.key_z + z1;

										if (x < 0 || x >= octree.size1()) continue;
										if (y < 0 || y >= octree.size2()) continue;
										if (z < 0 || z >= octree.size3()) continue;

										LeafNode* leaf = octree.Find(x, y, z);
										if (!leaf) continue;

										v.neighbors.push_back(leaf->data());
									}
								}
							}
						}
					}
				}

				// Number of points in the input point cloud.
				int size_points_;

				// Resolution used in the octree.
				double resolution_;

				// Resolution used to seed the supervoxels.
				double seed_resolution_;

				// Importance of distance from seed center in clustering.
				double spatial_importance_;

				// Importance of similarity in normals for clustering.
				double normal_importance_;

				// Bounding box.
				cl::Box3D<double> box_;

				// Voxels.
				cl::Array<Voxel> voxels_;

				// The seed supervoxels.
				cl::Array<Voxel*> seed_supervoxels_;

				// The input point cloud.
				cl::Array<cl::RPoint3D>& input_;

				// The input normals.
				cl::Array<cl::RPoint3D>& normals_;

				// Indicating whether a voxel is accessible.
				cl::Array<int>           is_accessible_;
			};
		}
	}
}

#endif // VCCS_SUPERVOXEL_H_
