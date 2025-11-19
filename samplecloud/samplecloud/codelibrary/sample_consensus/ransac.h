//
// Copyright 2024 PCL. All Rights Reserved.
//
// Author: PCL, dumeng21@mails.ucas.ac.cn (Meng Du)
//
#ifndef SAMPLE_CONSENSUS_IMPL_RANSAC_H_
#define SAMPLE_CONSENSUS_IMPL_RANSAC_H_

#pragma once

#include "codelibrary/sample_consensus/sac.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined _OPENMP && _OPENMP >= 201107 // We need OpenMP 3.1 for the atomic constructs
#define OPENMP_AVAILABLE_RANSAC true
#else
#define OPENMP_AVAILABLE_RANSAC false
#endif

namespace cl
{
	/** \brief @b RandomSampleConsensus represents an implementation of the RANSAC (RANdom SAmple Consensus) algorithm, as
	  * described in: "Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and
	  * Automated Cartography", Martin A. Fischler and Robert C. Bolles, Comm. Of the ACM 24: 381¨C395, June 1981.
	  * A parallel variant is available, enable with setNumberOfThreads. Default is non-parallel.
	  *
	  * The algorithm works as follows:
	  * <ol>
	  *   <li> randomly select samples from the cloud, just as many as needed to determine a model
	  *   <li> compute the coefficients of the model from the samples
	  *   <li> count how many points of the cloud belong to the model, given a threshold. These are called inliers
	  *   <li> repeat until a good model has been found or a max number of iterations has been reached
	  *   <li> return the model with the most inliers
	  * </ol>
	  * \ingroup sample_consensus
	  */
	class RandomSampleConsensus : public SampleConsensus
	{
		using SampleConsensusModelPtr = SampleConsensusModel::Ptr;

	public:
		using Ptr = std::shared_ptr<RandomSampleConsensus>;
		using ConstPtr = std::shared_ptr<const RandomSampleConsensus>;

		using SampleConsensus::max_iterations_;
		using SampleConsensus::threshold_;
		using SampleConsensus::iterations_;
		using SampleConsensus::sac_model_;
		using SampleConsensus::model_;
		using SampleConsensus::model_coefficients_;
		using SampleConsensus::inliers_;
		using SampleConsensus::probability_;
		using SampleConsensus::threads_;

		/** \brief RANSAC (RANdom SAmple Consensus) main constructor
		  * \param[in] model a Sample Consensus model
		  */
		RandomSampleConsensus(const SampleConsensusModelPtr& model)
			: SampleConsensus(model)
		{
			// Maximum number of trials before we give up.
			max_iterations_ = 10000;
		}

		/** \brief RANSAC (RANdom SAmple Consensus) main constructor
		  * \param[in] model a Sample Consensus model
		  * \param[in] threshold distance to model threshold
		  */
		RandomSampleConsensus(const SampleConsensusModelPtr& model, double threshold)
			: SampleConsensus(model, threshold)
		{
			// Maximum number of trials before we give up.
			max_iterations_ = 10000;
		}

		/** \brief Compute the actual model and find the inliers
		  * \param[in] debug_verbosity_level enable/disable on-screen debug information and set the verbosity level
		  */
		bool
			computeModel(int debug_verbosity_level = 0) override
		{
			// Warn and exit if no threshold was set
			if (threshold_ == std::numeric_limits<double>::max())
			{
				std::cout << "[cl::RandomSampleConsensus::computeModel] No threshold set!" << std::endl;
				return (false);
			}

			iterations_ = 0;
			std::size_t n_best_inliers_count = 0;
			double k = std::numeric_limits<double>::max();

			Indices selection;
			Eigen::VectorXf model_coefficients(sac_model_->getModelSize());

			const double log_probability = std::log(1.0 - probability_);
			const double one_over_indices = 1.0 / static_cast<double> (sac_model_->getIndices()->size());

			unsigned skipped_count = 0;

			// suppress infinite loops by just allowing 10 x maximum allowed iterations for invalid model parameters!
			const unsigned max_skip = max_iterations_ * 10;

			int threads = threads_;
			if (threads >= 0)
			{
#if OPENMP_AVAILABLE_RANSAC
				if (threads == 0)
				{
					threads = omp_get_num_procs();
					std::cout << "[cl::RandomSampleConsensus::computeModel] Automatic number of threads requested." << std::endl;
				}
#else
				// Parallelization desired, but not available
				std::cout << "[cl::RandomSampleConsensus::computeModel] Parallelization is requested, but OpenMP 3.1 is not available! Continuing without parallelization." << std::endl;
				threads = -1;
#endif
			}

#if OPENMP_AVAILABLE_RANSAC
#pragma omp parallel if(threads > 0) num_threads(threads) shared(k, skipped_count, n_best_inliers_count) firstprivate(selection, model_coefficients) // would be nice to have a default(none)-clause here, but then some compilers complain about the shared const variables
#endif
			{
#if OPENMP_AVAILABLE_RANSAC
				if (omp_in_parallel())
#pragma omp master
					CL_LOG(INFO) << "[cl::RandomSampleConsensus::computeModel] Computing in parallel.";
				else
#endif
#ifdef DEBUG
					CL_LOG(WARNING) << "[cl::RandomSampleConsensus::computeModel] Computing not parallel.";
#endif // DEBUG
				// Iterate
				while (true) // infinite loop with four possible breaks
				{
					// Get X samples which satisfy the model criteria
#if OPENMP_AVAILABLE_RANSAC
#pragma omp critical(samples)
#endif
					{
						sac_model_->getSamples(iterations_, selection); // The random number generator used when choosing the samples should not be called in parallel
					}

					if (selection.empty())
					{
						std::cout << "[cl::RandomSampleConsensus::computeModel] No samples could be selected!" << std::endl;
						break;
					}

					// Search for inliers in the point cloud for the current plane model M
					if (!sac_model_->computeModelCoefficients(selection, model_coefficients)) // This function has to be thread-safe
					{
						//++iterations_;
						unsigned skipped_count_tmp;
#if OPENMP_AVAILABLE_RANSAC
#pragma omp atomic capture
#endif
						skipped_count_tmp = ++skipped_count;
						if (skipped_count_tmp < max_skip)
							continue;
						else
							break;
					}

					// Select the inliers that are within threshold_ from the model
					//sac_model_->selectWithinDistance (model_coefficients, threshold_, inliers);
					//if (inliers.empty () && k > 1.0)
					//  continue;

					std::size_t n_inliers_count = sac_model_->countWithinDistance(model_coefficients, threshold_); // This functions has to be thread-safe. Most work is done here

					std::size_t n_best_inliers_count_tmp;
#if OPENMP_AVAILABLE_RANSAC
#pragma omp atomic read
#endif
					n_best_inliers_count_tmp = n_best_inliers_count;

					if (n_inliers_count > n_best_inliers_count_tmp) // This condition is false most of the time, and the critical region is not entered, hopefully leading to more efficient concurrency
					{
#if OPENMP_AVAILABLE_RANSAC
#pragma omp critical(update) // n_best_inliers_count, model_, model_coefficients_, k are shared and read/write must be protected
#endif
						{
							// Better match ?
							if (n_inliers_count > n_best_inliers_count)
							{
								n_best_inliers_count = n_inliers_count; // This write and the previous read of n_best_inliers_count must be consecutive and must not be interrupted!
								n_best_inliers_count_tmp = n_best_inliers_count;

								// Save the current model/inlier/coefficients selection as being the best so far
								model_ = selection;
								model_coefficients_ = model_coefficients;

								// Compute the k parameter (k=std::log(z)/std::log(1-w^n))
								const double w = static_cast<double> (n_best_inliers_count) * one_over_indices;
								double p_no_outliers = 1.0 - std::pow(w, static_cast<double> (selection.size()));
								p_no_outliers = (std::max)(std::numeric_limits<double>::epsilon(), p_no_outliers);       // Avoid division by -Inf
								p_no_outliers = (std::min)(1.0 - std::numeric_limits<double>::epsilon(), p_no_outliers);   // Avoid division by 0.
								k = log_probability / std::log(p_no_outliers);
							}
						} // omp critical
					}

					int iterations_tmp;
					double k_tmp;
#if OPENMP_AVAILABLE_RANSAC
#pragma omp atomic capture
#endif
					iterations_tmp = ++iterations_;
#if OPENMP_AVAILABLE_RANSAC
#pragma omp atomic read
#endif
					k_tmp = k;

					if (iterations_tmp > k_tmp)
						break;
					if (iterations_tmp > max_iterations_)
					{
#ifdef DEBUG
						std::cout << "[cl::RandomSampleConsensus::computeModel] RANSAC reached the maximum number of trials." << std::endl;
#endif // DEBUG
						break;
					}
				} // while
			} // omp parallel

			if (model_.empty())
			{
				std::cout << "[cl::RandomSampleConsensus::computeModel] RANSAC found no model." << std::endl;
				inliers_.clear();
				return (false);
			}

			// Get the set of inliers that correspond to the best model found so far
			sac_model_->selectWithinDistance(model_coefficients_, threshold_, inliers_);
			return (true);
		}
	};
}
#endif
