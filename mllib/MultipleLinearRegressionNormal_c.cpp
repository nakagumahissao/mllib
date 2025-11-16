#include "MultipleLinearRegressionNormal_c.h"
#include "MultipleLinearRegressionNormal.h"

#include <stdexcept>
#include <vector>
#include <cstring>
#include <iostream>

using namespace mllib::regression;

MultipleLinearRegressionNormalHandle MultipleLinearRegressionNormal_Create() {
	return new MultipleLinearRegressionNormal();
}

void MultipleLinearRegressionNormal_Destroy(MultipleLinearRegressionNormalHandle handle) {
	delete static_cast<MultipleLinearRegressionNormal*>(handle);
}

void MultipleLinearRegressionNormal_Fit(
	MultipleLinearRegressionNormalHandle handle,
	const double* X,
	const double* y,
	int m,
	int n
) {
	try
	{
		// Convert flattened X to 2D vector
		std::vector<std::vector<double>> X_vec(m, std::vector<double>(n));

		for (int i = 0; i < m; ++i) {
			std::memcpy(X_vec[i].data(), X + i * n, n * sizeof(double));
		}

		// Convert y to vector
		std::vector<double> y_vec(y, y + m);
		static_cast<MultipleLinearRegressionNormal*>(handle)->fit(X_vec, y_vec);
	}
	catch (const std::exception& e)
	{
		// Errors during fitting that cannot be propagated can be logged here
		std::cout << "Exception in Fit: " << e.what() << std::endl;
	}
}

void MultipleLinearRegressionNormal_Predict(
	MultipleLinearRegressionNormalHandle handle,
	const double* X_new,
	int m,
	int n,
	double* out_y
) {
	try
	{
		// Convert flattened X_new to 2D vector
		std::vector<std::vector<double>> X_new_vec(m, std::vector<double>(n));

		for (int i = 0; i < m; ++i) {
			std::memcpy(X_new_vec[i].data(), X_new + i * n, n * sizeof(double));
		}

		// Get predictions
		std::vector<double> predictions = static_cast<MultipleLinearRegressionNormal*>(handle)->predict(X_new_vec);

		// Copy predictions to output
		std::memcpy(out_y, predictions.data(), m * sizeof(double));
	}
	catch (const std::exception& e)
	{
		// Errors during prediction that cannot be propagated can be logged here
		std::cout << "Exception in Predict: " << e.what() << std::endl;
	}
}

double MultipleLinearRegressionNormal_Score(
	MultipleLinearRegressionNormalHandle handle,
	const double* X,
	const double* y,
	int m,
	int n
) {
	try
	{
		// Convert flattened X to 2D vector
		std::vector<std::vector<double>> X_vec(m, std::vector<double>(n));

		for (int i = 0; i < m; ++i) {
			std::memcpy(X_vec[i].data(), X + i * n, n * sizeof(double));
		}

		// Convert y to vector
		std::vector<double> y_vec(y, y + m);
		return static_cast<MultipleLinearRegressionNormal*>(handle)->score(X_vec, y_vec);
	}
	catch (const std::exception& e)
	{
		// Errors during scoring that cannot be propagated can be logged here
		std::cout << "Exception in Score: " << e.what() << std::endl;
		return -1.0; // or some sentinel value indicating failure
	}
}

