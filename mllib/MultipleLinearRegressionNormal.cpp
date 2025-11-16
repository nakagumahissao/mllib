#include "MultipleLinearRegressionNormal.h"

void mllib::regression::MultipleLinearRegressionNormal::fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) 
{
	auto X_b = addIntercept(X);
	auto X_b_T = transpose(X_b);
	auto X_b_T_X_b = multiply(X_b_T, X_b);
	auto X_b_T_X_b_inv = inverse(X_b_T_X_b);
	auto X_b_T_y = multiply(X_b_T, y);
	theta_ = multiply(X_b_T_X_b_inv, X_b_T_y);

	fitted_ = true;
}

std::vector<double> mllib::regression::MultipleLinearRegressionNormal::predict(const std::vector<std::vector<double>>& X_new) const 
{
	if (!fitted_) 
	{
		throw std::runtime_error("Model is not fitted yet.");
	}

	auto X_new_b = addIntercept(X_new);

	return multiply(X_new_b, theta_);
}

double mllib::regression::MultipleLinearRegressionNormal::score(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const 
{
	if (!fitted_) 
	{
		throw std::runtime_error("Model is not fitted yet.");
	}

	auto y_pred = predict(X);
	double ss_total = 0.0;
	double ss_residual = 0.0;
	double y_mean = 0.0;

	for (const auto& val : y) 
	{
		y_mean += val;
	}

	y_mean /= y.size();

	for (size_t i = 0; i < y.size(); ++i) 
	{
		ss_total += (y[i] - y_mean) * (y[i] - y_mean);
		ss_residual += (y[i] - y_pred[i]) * (y[i] - y_pred[i]);
	}

	return 1.0 - (ss_residual / ss_total);
}

std::vector<std::vector<double>> mllib::regression::MultipleLinearRegressionNormal::addIntercept(const std::vector<std::vector<double>>& X) 
{
	std::vector<std::vector<double>> X_b(X.size(), std::vector<double>(X[0].size() + 1, 1.0));

	for (size_t i = 0; i < X.size(); ++i) 
	{
		for (size_t j = 0; j < X[0].size(); ++j) 
		{
			X_b[i][j + 1] = X[i][j];
		}
	}

	return X_b;
}

std::vector<std::vector<double>> mllib::regression::MultipleLinearRegressionNormal::transpose(const std::vector<std::vector<double>>& mat) 
{
	std::vector<std::vector<double>> transposed(mat[0].size(), std::vector<double>(mat.size()));

	for (size_t i = 0; i < mat.size(); ++i) 
	{
		for (size_t j = 0; j < mat[0].size(); ++j) 
		{
			transposed[j][i] = mat[i][j];
		}
	}

	return transposed;
}

std::vector<std::vector<double>> mllib::regression::MultipleLinearRegressionNormal::multiply(const std::vector<std::vector<double>>& A,
	const std::vector<std::vector<double>>& B) 
{
	std::vector<std::vector<double>> result(A.size(), std::vector<double>(B[0].size(), 0.0));

	for (size_t i = 0; i < A.size(); ++i) 
	{
		for (size_t j = 0; j < B[0].size(); ++j) 
		{
			for (size_t k = 0; k < A[0].size(); ++k) 
			{
				result[i][j] += A[i][k] * B[k][j];
			}
		}
	}

	return result;
}

std::vector<double> mllib::regression::MultipleLinearRegressionNormal::multiply(const std::vector<std::vector<double>>& A, const std::vector<double>& v) 
{
	std::vector<double> result(A.size(), 0.0);

	for (size_t i = 0; i < A.size(); ++i) 
	{
		for (size_t j = 0; j < A[0].size(); ++j) 
		{
			result[i] += A[i][j] * v[j];
		}
	}

	return result;
}

std::vector<std::vector<double>> mllib::regression::MultipleLinearRegressionNormal::inverse(const std::vector<std::vector<double>>& mat) 
{
	size_t n = mat.size();
	std::vector<std::vector<double>> augmented(n, std::vector<double>(2 * n, 0.0));

	for (size_t i = 0; i < n; ++i) 
	{
		for (size_t j = 0; j < n; ++j) 
		{
			augmented[i][j] = mat[i][j];
		}

		augmented[i][i + n] = 1.0;
	}

	for (size_t i = 0; i < n; ++i) 
	{
		double diag_elem = augmented[i][i];

		if (diag_elem == 0.0) 
		{
			throw std::runtime_error("Matrix is singular and cannot be inverted.");
		}

		for (size_t j = 0; j < 2 * n; ++j) 
		{
			augmented[i][j] /= diag_elem;
		}

		for (size_t k = 0; k < n; ++k) 
		{
			if (k != i) 
			{
				double factor = augmented[k][i];
				for (size_t j = 0; j < 2 * n; ++j) 
				{
					augmented[k][j] -= factor * augmented[i][j];
				}
			}
		}
	}

	std::vector<std::vector<double>> inv(n, std::vector<double>(n, 0.0));

	for (size_t i = 0; i < n; ++i) 
	{
		for (size_t j = 0; j < n; ++j) 
		{
			inv[i][j] = augmented[i][j + n];
		}
	}

	return inv;
}

