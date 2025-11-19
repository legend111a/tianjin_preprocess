//
// Copyright 2024 PCL. All Rights Reserved.
//
// Author: PCL, dumeng21@mails.ucas.ac.cn (Meng Du)
//
#pragma once

#ifdef __SSE__
#include <xmmintrin.h> // for __m128
#endif // ifdef __SSE__
#ifdef __AVX__
#include <immintrin.h> // for __m256
#endif // ifdef __AVX__

#include <unsupported/Eigen/NonLinearOptimization>
#include "codelibrary/sample_consensus/sac_model.h"

namespace cl
{
	/** \brief SampleConsensusModelCircle2D defines a model for 2D circle segmentation on the X-Y plane.
	  *
	  * The model coefficients are defined as:
	  *   - \b center.x : the X coordinate of the circle's center
	  *   - \b center.y : the Y coordinate of the circle's center
	  *   - \b radius   : the circle's radius
	  *
	  * \ingroup sample_consensus
	 */

	class SampleConsensusModelCircle2D : public SampleConsensusModel
	{
	public:
		using SampleConsensusModel::model_name_;
		using SampleConsensusModel::input_;
		using SampleConsensusModel::indices_;
		using SampleConsensusModel::radius_min_;
		using SampleConsensusModel::radius_max_;
		using SampleConsensusModel::error_sqr_dists_;

		using PointCloud = SampleConsensusModel::PointCloud;
		using PointCloudPtr = SampleConsensusModel::PointCloudPtr;
		using PointCloudConstPtr = SampleConsensusModel::PointCloudConstPtr;

		using Ptr = std::shared_ptr<SampleConsensusModelCircle2D>;
		using ConstPtr = std::shared_ptr<const SampleConsensusModelCircle2D>;

		/** \brief Constructor for base SampleConsensusModelCircle2D.
		  * \param[in] cloud the input point cloud dataset
		  * \param[in] random if true set the random seed to the current time, else set to 12345 (default: false)
		  */
		SampleConsensusModelCircle2D(const PointCloudConstPtr& cloud, bool random = false)
			: SampleConsensusModel(cloud, random)
		{
			model_name_ = "SampleConsensusModelCircle2D";
			sample_size_ = 3;
			model_size_ = 3;
		}

		/** \brief Constructor for base SampleConsensusModelCircle2D.
		  * \param[in] cloud the input point cloud dataset
		  * \param[in] indices a vector of point indices to be used from \a cloud
		  * \param[in] random if true set the random seed to the current time, else set to 12345 (default: false)
		  */
		SampleConsensusModelCircle2D(const PointCloudConstPtr& cloud,
			const Indices& indices,
			bool random = false)
			: SampleConsensusModel(cloud, indices, random)
		{
			model_name_ = "SampleConsensusModelCircle2D";
			sample_size_ = 3;
			model_size_ = 3;
		}

		/** \brief Copy constructor.
		  * \param[in] source the model to copy into this
		  */
		SampleConsensusModelCircle2D(const SampleConsensusModelCircle2D& source) :
			SampleConsensusModel()
		{
			*this = source;
			model_name_ = "SampleConsensusModelCircle2D";
		}

		/** \brief Empty destructor */
		~SampleConsensusModelCircle2D() {}

		/** \brief Copy constructor.
		  * \param[in] source the model to copy into this
		  */
		inline SampleConsensusModelCircle2D&
			operator = (const SampleConsensusModelCircle2D& source)
		{
			SampleConsensusModel::operator=(source);
			return (*this);
		}

		/** \brief Check whether the given index samples can form a valid 2D circle model, compute the model coefficients
		  * from these samples and store them in model_coefficients. The circle coefficients are: x, y, R.
		  * \param[in] samples the point indices found as possible good candidates for creating a valid model
		  * \param[out] model_coefficients the resultant model coefficients
		  */
		bool
			computeModelCoefficients(const Indices& samples,
				Eigen::VectorXf& model_coefficients) const override
		{
			// Need 3 samples
			if (samples.size() != static_cast<int>(sample_size_))
			{
				std::cout << "[cl::SampleConsensusModelCircle2D::computeModelCoefficients] Invalid set of samples given! 3 samples are needed." << std::endl;
				return (false);
			}

			model_coefficients.resize(model_size_);

			Eigen::Vector2d p0((*input_)[samples[0]].x, (*input_)[samples[0]].y);
			Eigen::Vector2d p1((*input_)[samples[1]].x, (*input_)[samples[1]].y);
			Eigen::Vector2d p2((*input_)[samples[2]].x, (*input_)[samples[2]].y);

			Eigen::Vector2d u = (p0 + p1) / 2.0;
			Eigen::Vector2d v = (p1 + p2) / 2.0;

			Eigen::Vector2d p1p0dif = p1 - p0;
			Eigen::Vector2d p2p1dif = p2 - p1;
			Eigen::Vector2d uvdif = u - v;

			Eigen::Vector2d m(-p1p0dif[0] / p1p0dif[1], -p2p1dif[0] / p2p1dif[1]);

			// Center (x, y)
			model_coefficients[0] = static_cast<float> ((m[0] * u[0] - m[1] * v[0] - uvdif[1]) / (m[0] - m[1]));
			model_coefficients[1] = static_cast<float> ((m[0] * m[1] * uvdif[0] + m[0] * v[1] - m[1] * u[1]) / (m[0] - m[1]));

			// Radius
			model_coefficients[2] = static_cast<float> (sqrt((model_coefficients[0] - p0[0]) * (model_coefficients[0] - p0[0]) +
				(model_coefficients[1] - p0[1]) * (model_coefficients[1] - p0[1])));

			return (true);
		}

		/** \brief Compute all distances from the cloud data to a given 2D circle model.
		  * \param[in] model_coefficients the coefficients of a 2D circle model that we need to compute distances to
		  * \param[out] distances the resultant estimated distances
		  */
		void
			getDistancesToModel(const Eigen::VectorXf& model_coefficients,
				std::vector<double>& distances) const override
		{
			// Check if the model is valid given the user constraints
			if (!isModelValid(model_coefficients))
			{
				distances.clear();
				return;
			}
			distances.resize(indices_->size());

			// Iterate through the 3d points and calculate the distances from them to the circle
			for (std::size_t i = 0; i < indices_->size(); ++i)
				// Calculate the distance from the point to the circle as the difference between
				// dist(point,circle_origin) and circle_radius
				distances[i] = std::abs(std::sqrt(
					((*input_)[(*indices_)[i]].x - model_coefficients[0]) *
					((*input_)[(*indices_)[i]].x - model_coefficients[0]) +

					((*input_)[(*indices_)[i]].y - model_coefficients[1]) *
					((*input_)[(*indices_)[i]].y - model_coefficients[1])
				) - model_coefficients[2]);
		}

		/** \brief Compute all distances from the cloud data to a given 2D circle model.
		  * \param[in] model_coefficients the coefficients of a 2D circle model that we need to compute distances to
		  * \param[in] threshold a maximum admissible distance threshold for determining the inliers from the outliers
		  * \param[out] inliers the resultant model inliers
		  */
		void
			selectWithinDistance(const Eigen::VectorXf& model_coefficients,
				const double threshold,
				Indices& inliers) override
		{
			// Check if the model is valid given the user constraints
			if (!isModelValid(model_coefficients))
			{
				inliers.clear();
				return;
			}
			inliers.clear();
			error_sqr_dists_.clear();
			inliers.reserve(indices_->size());
			error_sqr_dists_.reserve(indices_->size());

			const float sqr_inner_radius = (model_coefficients[2] <= threshold ? 0.0f : (model_coefficients[2] - threshold) * (model_coefficients[2] - threshold));
			const float sqr_outer_radius = (model_coefficients[2] + threshold) * (model_coefficients[2] + threshold);
			// Iterate through the 3d points and calculate the distances from them to the circle
			for (std::size_t i = 0; i < indices_->size(); ++i)
			{
				// To avoid sqrt computation: consider one larger circle (radius + threshold) and one smaller circle (radius - threshold).
				// Valid if point is in larger circle, but not in smaller circle.
				const float sqr_dist = ((*input_)[(*indices_)[i]].x - model_coefficients[0]) *
					((*input_)[(*indices_)[i]].x - model_coefficients[0]) +
					((*input_)[(*indices_)[i]].y - model_coefficients[1]) *
					((*input_)[(*indices_)[i]].y - model_coefficients[1]);
				if ((sqr_dist <= sqr_outer_radius) && (sqr_dist >= sqr_inner_radius))
				{
					// Returns the indices of the points whose distances are smaller than the threshold
					inliers.push_back((*indices_)[i]);
					// Only compute exact distance if necessary (if point is inlier)
					error_sqr_dists_.push_back(static_cast<double> (std::abs(std::sqrt(sqr_dist) - model_coefficients[2])));
				}
			}
		}

		/** \brief Count all the points which respect the given model coefficients as inliers.
		  *
		  * \param[in] model_coefficients the coefficients of a model that we need to compute distances to
		  * \param[in] threshold maximum admissible distance threshold for determining the inliers from the outliers
		  * \return the resultant number of inliers
		  */
		std::size_t
			countWithinDistance(const Eigen::VectorXf& model_coefficients,
				const double threshold) const override
		{
			// Check if the model is valid given the user constraints
			if (!isModelValid(model_coefficients))
				return (0);

#if defined (__AVX__) && defined (__AVX2__)
			return countWithinDistanceAVX(model_coefficients, threshold);
#elif defined (__SSE__) && defined (__SSE2__) && defined (__SSE4_1__)
			return countWithinDistanceSSE(model_coefficients, threshold);
#else
			return countWithinDistanceStandard(model_coefficients, threshold);
#endif
		}

		/** \brief Recompute the 2d circle coefficients using the given inlier set and return them to the user.
		 * @note: these are the coefficients of the 2d circle model after refinement (e.g. after SVD)
		 * \param[in] inliers the data inliers found as supporting the model
		 * \param[in] model_coefficients the initial guess for the optimization
		 * \param[out] optimized_coefficients the resultant recomputed coefficients after non-linear optimization
		 */
		void
			optimizeModelCoefficients(const Indices& inliers,
				const Eigen::VectorXf& model_coefficients,
				Eigen::VectorXf& optimized_coefficients) const override
		{
			optimized_coefficients = model_coefficients;

			// Needs a set of valid model coefficients
			if (!isModelValid(model_coefficients))
			{
				std::cout << "[cl::SampleConsensusModelCircle2D::optimizeModelCoefficients] Given model is invalid!" << std::endl;
				return;
			}

			// Need more than the minimum sample size to make a difference
			if (inliers.size() <= sample_size_)
			{
				std::cout << "[cl::SampleConsensusModelCircle2D::optimizeModelCoefficients] Not enough inliers to refine/optimize the model's coefficients! Returning the same coefficients." << std::endl;
				return;
			}

			OptimizationFunctor functor(this, inliers);
			Eigen::NumericalDiff<OptimizationFunctor> num_diff(functor);
			Eigen::LevenbergMarquardt<Eigen::NumericalDiff<OptimizationFunctor>, float> lm(num_diff);
			int info = lm.minimize(optimized_coefficients);
		}

		/** \brief Create a new point cloud with inliers projected onto the 2d circle model.
		  * \param[in] inliers the data inliers that we want to project on the 2d circle model
		  * \param[in] model_coefficients the coefficients of a 2d circle model
		  * \param[out] projected_points the resultant projected points
		  * \param[in] copy_data_fields set to true if we need to copy the other data fields
		  */
		void
			projectPoints(const Indices& inliers,
				const Eigen::VectorXf& model_coefficients,
				PointCloud& projected_points) const override
		{
			// Needs a valid set of model coefficients
			if (!isModelValid(model_coefficients))
			{
				std::cout << "[cl::SampleConsensusModelCircle2D::projectPoints] Given model is invalid!" << std::endl;
				return;
			}

			// Allocate enough space and copy the basics
			projected_points.resize(inliers.size());

			// Iterate over each point
			for (std::size_t i = 0; i < inliers.size(); ++i)
			{
				projected_points[i] = (*input_)[inliers[i]];
			}

			// Iterate through the points and project them to the circle
			for (std::size_t i = 0; i < inliers.size(); ++i)
			{
				float dx = (*input_)[inliers[i]].x - model_coefficients[0];
				float dy = (*input_)[inliers[i]].y - model_coefficients[1];
				float a = std::sqrt((model_coefficients[2] * model_coefficients[2]) / (dx * dx + dy * dy));

				projected_points[i].x = a * dx + model_coefficients[0];
				projected_points[i].y = a * dy + model_coefficients[1];
			}
		}

		/** \brief Verify whether a subset of indices verifies the given 2d circle model coefficients.
		  * \param[in] indices the data indices that need to be tested against the 2d circle model
		  * \param[in] model_coefficients the 2d circle model coefficients
		  * \param[in] threshold a maximum admissible distance threshold for determining the inliers from the outliers
		  */
		bool
			doSamplesVerifyModel(const std::set<int>& indices,
				const Eigen::VectorXf& model_coefficients,
				const double threshold) const override
		{
			// Needs a valid model coefficients
			if (!isModelValid(model_coefficients))
			{
				std::cout << "[cl::SampleConsensusModelCircle2D::doSamplesVerifyModel] Given model is invalid!" << std::endl;
				return (false);
			}

			const float sqr_inner_radius = (model_coefficients[2] <= threshold ? 0.0f : (model_coefficients[2] - threshold) * (model_coefficients[2] - threshold));
			const float sqr_outer_radius = (model_coefficients[2] + threshold) * (model_coefficients[2] + threshold);
			for (const auto& index : indices)
			{
				// To avoid sqrt computation: consider one larger circle (radius + threshold) and one smaller circle (radius - threshold).
				// Valid if point is in larger circle, but not in smaller circle.
				const float sqr_dist = ((*input_)[index].x - model_coefficients[0]) *
					((*input_)[index].x - model_coefficients[0]) +
					((*input_)[index].y - model_coefficients[1]) *
					((*input_)[index].y - model_coefficients[1]);
				if ((sqr_dist > sqr_outer_radius) || (sqr_dist < sqr_inner_radius))
					return (false);
			}
			return (true);
		}

		/** \brief Return a unique id for this model (SACMODEL_CIRCLE2D). */
		inline SacModel
			getModelType() const override { return (SACMODEL_CIRCLE2D); }

	protected:
		using SampleConsensusModel::sample_size_;
		using SampleConsensusModel::model_size_;

		/** \brief Check whether a model is valid given the user constraints.
		  * \param[in] model_coefficients the set of model coefficients
		  */
		bool
			isModelValid(const Eigen::VectorXf& model_coefficients) const override
		{
			if (!SampleConsensusModel::isModelValid(model_coefficients))
				return (false);

			if (radius_min_ != -std::numeric_limits<double>::max() && model_coefficients[2] < radius_min_)
			{
				std::cout << "[cl::SampleConsensusModelCircle2D::isModelValid] Radius of circle is too small." << std::endl;
				return (false);
			}
			if (radius_max_ != std::numeric_limits<double>::max() && model_coefficients[2] > radius_max_)
			{
				std::cout << "[cl::SampleConsensusModelCircle2D::isModelValid] Radius of circle is too big." << std::endl;
				return (false);
			}

			return (true);
		}

		/** \brief Check if a sample of indices results in a good sample of points indices.
		  * \param[in] samples the resultant index samples
		  */
		bool
			isSampleGood(const Indices& samples) const override
		{
			if (samples.size() != sample_size_)
			{
				std::cout << "[cl::SampleConsensusModelCircle2D::isSampleGood] Wrong number of samples." << std::endl;
				return (false);
			}
			// Get the values at the two points
			Eigen::Array2d p0((*input_)[samples[0]].x, (*input_)[samples[0]].y);
			Eigen::Array2d p1((*input_)[samples[1]].x, (*input_)[samples[1]].y);
			Eigen::Array2d p2((*input_)[samples[2]].x, (*input_)[samples[2]].y);

			// Compute the segment values (in 2d) between p1 and p0
			p1 -= p0;
			// Compute the segment values (in 2d) between p2 and p0
			p2 -= p0;

			Eigen::Array2d dy1dy2 = p1 / p2;

			return (dy1dy2[0] != dy1dy2[1]);
		}

		/** This implementation uses no SIMD instructions. It is not intended for normal use.
		  * See countWithinDistance which automatically uses the fastest implementation.
		  */
		std::size_t
			countWithinDistanceStandard(const Eigen::VectorXf& model_coefficients,
				const double threshold,
				std::size_t i = 0) const
		{
			std::size_t nr_p = 0;
			const float sqr_inner_radius = (model_coefficients[2] <= threshold ? 0.0f : (model_coefficients[2] - threshold) * (model_coefficients[2] - threshold));
			const float sqr_outer_radius = (model_coefficients[2] + threshold) * (model_coefficients[2] + threshold);
			// Iterate through the 3d points and calculate the distances from them to the circle
			for (; i < indices_->size(); ++i)
			{
				// To avoid sqrt computation: consider one larger circle (radius + threshold) and one smaller circle (radius - threshold).
				// Valid if point is in larger circle, but not in smaller circle.
				const float sqr_dist = ((*input_)[(*indices_)[i]].x - model_coefficients[0]) *
					((*input_)[(*indices_)[i]].x - model_coefficients[0]) +
					((*input_)[(*indices_)[i]].y - model_coefficients[1]) *
					((*input_)[(*indices_)[i]].y - model_coefficients[1]);
				if ((sqr_dist <= sqr_outer_radius) && (sqr_dist >= sqr_inner_radius))
					nr_p++;
			}
			return (nr_p);
		}

#if defined (__SSE__) && defined (__SSE2__) && defined (__SSE4_1__)
		/** This implementation uses SSE, SSE2, and SSE4.1 instructions. It is not intended for normal use.
		  * See countWithinDistance which automatically uses the fastest implementation.
		  */
		std::size_t
			countWithinDistanceSSE(const Eigen::VectorXf& model_coefficients,
				const double threshold,
				std::size_t i = 0) const
		{
			std::size_t nr_p = 0;
			const __m128 a_vec = _mm_set1_ps(model_coefficients[0]);
			const __m128 b_vec = _mm_set1_ps(model_coefficients[1]);
			// To avoid sqrt computation: consider one larger circle (radius + threshold) and one smaller circle (radius - threshold). Valid if point is in larger circle, but not in smaller circle.
			const __m128 sqr_inner_radius = _mm_set1_ps((model_coefficients[2] <= threshold ? 0.0 : (model_coefficients[2] - threshold) * (model_coefficients[2] - threshold)));
			const __m128 sqr_outer_radius = _mm_set1_ps((model_coefficients[2] + threshold) * (model_coefficients[2] + threshold));
			__m128i res = _mm_set1_epi32(0); // This corresponds to nr_p: 4 32bit integers that, summed together, hold the number of inliers
			for (; (i + 4) <= indices_->size(); i += 4)
			{
				const __m128 sqr_dist = sqr_dist4(i, a_vec, b_vec);
				const __m128 mask = _mm_and_ps(_mm_cmplt_ps(sqr_inner_radius, sqr_dist), _mm_cmplt_ps(sqr_dist, sqr_outer_radius)); // The mask contains 1 bits if the corresponding points are inliers, else 0 bits
				res = _mm_add_epi32(res, _mm_and_si128(_mm_set1_epi32(1), _mm_castps_si128(mask))); // The latter part creates a vector with ones (as 32bit integers) where the points are inliers
				//const int res = _mm_movemask_ps (mask);
				//if (res & 1) nr_p++;
				//if (res & 2) nr_p++;
				//if (res & 4) nr_p++;
				//if (res & 8) nr_p++;
			}
			nr_p += _mm_extract_epi32(res, 0);
			nr_p += _mm_extract_epi32(res, 1);
			nr_p += _mm_extract_epi32(res, 2);
			nr_p += _mm_extract_epi32(res, 3);

			// Process the remaining points (at most 3)
			nr_p += countWithinDistanceStandard(model_coefficients, threshold, i);
			return (nr_p);
		}
#endif

#if defined (__AVX__) && defined (__AVX2__)
		/** This implementation uses AVX and AVX2 instructions. It is not intended for normal use.
		  * See countWithinDistance which automatically uses the fastest implementation.
		  */
		std::size_t
			countWithinDistanceAVX(const Eigen::VectorXf& model_coefficients,
				const double threshold,
				std::size_t i = 0) const
		{
			std::size_t nr_p = 0;
			const __m256 a_vec = _mm256_set1_ps(model_coefficients[0]);
			const __m256 b_vec = _mm256_set1_ps(model_coefficients[1]);
			// To avoid sqrt computation: consider one larger circle (radius + threshold) and one smaller circle (radius - threshold). Valid if point is in larger circle, but not in smaller circle.
			const __m256 sqr_inner_radius = _mm256_set1_ps((model_coefficients[2] <= threshold ? 0.0 : (model_coefficients[2] - threshold) * (model_coefficients[2] - threshold)));
			const __m256 sqr_outer_radius = _mm256_set1_ps((model_coefficients[2] + threshold) * (model_coefficients[2] + threshold));
			__m256i res = _mm256_set1_epi32(0); // This corresponds to nr_p: 8 32bit integers that, summed together, hold the number of inliers
			for (; (i + 8) <= indices_->size(); i += 8)
			{
				const __m256 sqr_dist = sqr_dist8(i, a_vec, b_vec);
				const __m256 mask = _mm256_and_ps(_mm256_cmp_ps(sqr_inner_radius, sqr_dist, _CMP_LT_OQ), _mm256_cmp_ps(sqr_dist, sqr_outer_radius, _CMP_LT_OQ)); // The mask contains 1 bits if the corresponding points are inliers, else 0 bits
				res = _mm256_add_epi32(res, _mm256_and_si256(_mm256_set1_epi32(1), _mm256_castps_si256(mask))); // The latter part creates a vector with ones (as 32bit integers) where the points are inliers
				//const int res = _mm256_movemask_ps (mask);
				//if (res &   1) nr_p++;
				//if (res &   2) nr_p++;
				//if (res &   4) nr_p++;
				//if (res &   8) nr_p++;
				//if (res &  16) nr_p++;
				//if (res &  32) nr_p++;
				//if (res &  64) nr_p++;
				//if (res & 128) nr_p++;
			}
			nr_p += _mm256_extract_epi32(res, 0);
			nr_p += _mm256_extract_epi32(res, 1);
			nr_p += _mm256_extract_epi32(res, 2);
			nr_p += _mm256_extract_epi32(res, 3);
			nr_p += _mm256_extract_epi32(res, 4);
			nr_p += _mm256_extract_epi32(res, 5);
			nr_p += _mm256_extract_epi32(res, 6);
			nr_p += _mm256_extract_epi32(res, 7);

			// Process the remaining points (at most 7)
			nr_p += countWithinDistanceStandard(model_coefficients, threshold, i);
			return (nr_p);
		}
#endif

	private:
		/** \brief Functor for the optimization function */
		struct OptimizationFunctor : Functor<float>
		{
			/** \brief Functor constructor
			  * \param[in] indices the indices of data points to evaluate
			  * \param[in] estimator pointer to the estimator object
			  */
			OptimizationFunctor(const SampleConsensusModelCircle2D* model, const Indices& indices) :
				Functor<float>(indices.size()), model_(model), indices_(indices) {}

			/** Cost function to be minimized
			  * \param[in] x the variables array
			  * \param[out] fvec the resultant functions evaluations
			  * \return 0
			  */
			int
				operator() (const Eigen::VectorXf& x, Eigen::VectorXf& fvec) const
			{
				for (int i = 0; i < values(); ++i)
				{
					// Compute the difference between the center of the circle and the datapoint X_i
					float xt = (*model_->input_)[indices_[i]].x - x[0];
					float yt = (*model_->input_)[indices_[i]].y - x[1];

					// g = sqrt ((x-a)^2 + (y-b)^2) - R
					fvec[i] = std::sqrt(xt * xt + yt * yt) - x[2];
				}
				return (0);
			}

			const SampleConsensusModelCircle2D* model_;
			const Indices& indices_;
		};

#ifdef __AVX__
		inline __m256 sqr_dist8(const std::size_t i, const __m256 a_vec, const __m256 b_vec) const;
#endif

#ifdef __SSE__
		inline __m128 sqr_dist4(const std::size_t i, const __m128 a_vec, const __m128 b_vec) const;
#endif
	};
}
