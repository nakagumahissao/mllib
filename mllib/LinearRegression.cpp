#include "LinearRegression.h"

void mllib::regression::LinearRegression::fit(const std::vector<double>& x, const std::vector<double>& y) {
	if (x.size() != y.size() || x.empty()) {
		throw std::invalid_argument("Input vectors must have the same non-zero length.");
	}

	size_t n = x.size();
	double sum_x = std::accumulate(x.begin(), x.end(), 0.0);
	double sum_y = std::accumulate(y.begin(), y.end(), 0.0);
	double sum_xy = 0.0;
	double sum_x2 = 0.0;

	for (size_t i = 0; i < n; ++i) {
		sum_xy += x[i] * y[i];
		sum_x2 += x[i] * x[i];
	}

	double denominator = n * sum_x2 - sum_x * sum_x;

	if (denominator == 0) {
		throw std::runtime_error("Denominator in coefficient calculation is zero.");
	}

	a = (n * sum_xy - sum_x * sum_y) / denominator;
	b = (sum_y - a * sum_x) / n;

	fitted = true;
}

double mllib::regression::LinearRegression::predict(double x_val) const {
	if (!fitted) {
		throw std::runtime_error("Model not fitted yet.");
	}

	return a * x_val + b;
}

std::vector<double> mllib::regression::LinearRegression::predict(const std::vector<double>& x_vals) const {
	if (!fitted) {
		throw std::runtime_error("Model not fitted yet.");
	}

	std::vector<double> predictions;
	predictions.reserve(x_vals.size());

	for (const auto& x_val : x_vals) {
		predictions.push_back(predict(x_val));
	}

	return predictions;
}

double mllib::regression::LinearRegression::mean_squared_error(const std::vector<double>& x, const std::vector<double>& y) const {
	if (!fitted) {
		throw std::runtime_error("Model not fitted yet.");
	}

	if (x.size() != y.size() || x.empty()) {
		throw std::invalid_argument("Input vectors must have the same non-zero length.");
	}

	size_t n = x.size();
	double mse = 0.0;

	for (size_t i = 0; i < n; ++i) {
		double y_pred = predict(x[i]);
		mse += (y[i] - y_pred) * (y[i] - y_pred);
	}

	return mse / n;
}

// R² Score implementation
// Purpose: To evaluate the goodness of fit of the linear regression model.
// Methodology: Calculate the R² score using the formula R² = 1 - (SS_residual / SS_total),
// where SS_residual is the sum of squares of residuals and SS_total is the total sum of squares.
double mllib::regression::LinearRegression::score(const std::vector<double>& x, const std::vector<double>& y) const {
	if (!fitted) {
		throw std::runtime_error("Model not fitted yet.");
	}

	if (x.size() != y.size() || x.empty()) {
		throw std::invalid_argument("Input vectors must have the same non-zero length.");
	}

	size_t n = x.size();
	double ss_total = 0.0;
	double ss_residual = 0.0;

	double mean_y = std::accumulate(y.begin(), y.end(), 0.0) / n;

	for (size_t i = 0; i < n; ++i) {
		double y_pred = predict(x[i]);

		ss_residual += (y[i] - y_pred) * (y[i] - y_pred);
		ss_total += (y[i] - mean_y) * (y[i] - mean_y);
	}

	if (ss_total == 0) {
		return 1.0; // Perfect fit
	}

	return 1.0 - (ss_residual / ss_total);
}

std::pair<double, double> mllib::regression::LinearRegression::get_coefficients() const {
	if (!fitted) {
		throw std::runtime_error("Model not fitted yet.");
	}

	return { a, b };
}

std::string mllib::regression::LinearRegression::summary() const {
	if (!fitted) {
		throw std::runtime_error("Model not fitted yet.");
	}

	return std::format("Linear Regression Model:\nSlope (a): {:.4f}\nIntercept (b): {:.4f}", a, b);
}

