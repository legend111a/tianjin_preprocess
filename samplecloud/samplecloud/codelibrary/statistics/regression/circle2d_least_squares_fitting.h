#ifndef STATISTICS_REGRESSION_CIRCLE2D_LEAST_SQUARES_FITTING_H_
#define STATISTICS_REGRESSION_CIRCLE2D_LEAST_SQUARES_FITTING_H_

#include "codelibrary/geometry/kernel/circle_2d.h"

namespace cl
{
	namespace statistics
	{
		template <typename Iterator>
		bool LinearLeastSquaresFitting(Iterator first, Iterator last, RCircle2D* circle2d)
		{
			uint32_t count = 0;

			double X1 = 0;
			double Y1 = 0;
			double X2 = 0;
			double Y2 = 0;
			double X3 = 0;
			double Y3 = 0;
			double X1Y1 = 0;
			double X1Y2 = 0;
			double X2Y1 = 0;

			for (Iterator iter = first; iter != last; ++iter)
			{
				X1 = X1 + iter->x;
				Y1 = Y1 + iter->y;
				X2 = X2 + iter->x * iter->x;
				Y2 = Y2 + iter->y * iter->y;
				X3 = X3 + iter->x * iter->x * iter->x;
				Y3 = Y3 + iter->y * iter->y * iter->y;
				X1Y1 = X1Y1 + iter->x * iter->y;
				X1Y2 = X1Y2 + iter->x * iter->y * iter->y;
				X2Y1 = X2Y1 + iter->x * iter->x * iter->y;
				count++;
			}

			if (count < 3) return false;

			const double N = count;
			const double C = N * X2 - X1 * X1;
			const double D = N * X1Y1 - X1 * Y1;
			const double E = N * X3 + N * X1Y2 - (X2 + Y2) * X1;
			const double G = N * Y2 - Y1 * Y1;
			const double H = N * X2Y1 + N * Y3 - (X2 + Y2) * Y1;
			const double a = (H * D - E * G) / (C * G - D * D);
			const double b = (H * C - E * D) / (D * D - G * C);
			const double c = -(a * X1 + b * Y1 + X2 + Y2) / N;

			// X, Y and radius.
			const double A = a / (-2);
			const double B = b / (-2);
			const double R = sqrt(a * a + b * b - 4 * c) / 2;

			RPoint2D center(A, B);
			circle2d->set_radius(R);
			circle2d->set_center(center);
			
			return true;
		}
	}
}

#endif