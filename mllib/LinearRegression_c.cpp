#include "LinearRegression_c.h"
#include "LinearRegression.h"

#include <stdexcept>
#include <cstring>
#include <vector>

using namespace mllib::regression;

LinearRegressionHandle LinearRegression_Create() {
	return new LinearRegression();
}

void LinearRegression_Destroy(LinearRegressionHandle handle) {
	delete static_cast<LinearRegression*>(handle);
}

void LinearRegression_Fit(
	LinearRegressionHandle handle,
	const double* x,
	const double* y,
	int count
)
{
	auto* model = static_cast<LinearRegression*>(handle);
	std::vector<double> x_vec(x, x + count);
	std::vector<double> y_vec(y, y + count);
	model->fit(x_vec, y_vec);
}

double LinearRegression_PredictSingle(
	LinearRegressionHandle handle,
	double x_val
) {
	auto* model = static_cast<LinearRegression*>(handle);
	return model->predict(x_val);
}

void LinearRegression_PredictMultiple(
	LinearRegressionHandle handle,
	const double* x_vals,
	int count,
	double* out_y_vals
) {
	auto* model = static_cast<LinearRegression*>(handle);
	std::vector<double> x_vec(x_vals, x_vals + count);
	std::vector<double> y_vec = model->predict(x_vec);
	std::memcpy(out_y_vals, y_vec.data(), count * sizeof(double));
}

void LinearRegression_GetCoefficients(
	LinearRegressionHandle handle,
	double* out_a,
	double* out_b
) {
	auto* model = static_cast<LinearRegression*>(handle);
	auto [a, b] = model->get_coefficients();
	*out_a = a;
	*out_b = b;
}

double LinearRegression_MeanSquaredError(
	LinearRegressionHandle handle,
	const double* x,
	const double* y,
	int count
) {
	auto* model = static_cast<LinearRegression*>(handle);
	std::vector<double> x_vec(x, x + count);
	std::vector<double> y_vec(y, y + count);
	return model->mean_squared_error(x_vec, y_vec);
}

double LinearRegression_Score(
	LinearRegressionHandle handle,
	const double* x,
	const double* y,
	int count
) {
	auto* model = static_cast<LinearRegression*>(handle);
	std::vector<double> x_vec(x, x + count);
	std::vector<double> y_vec(y, y + count);
	return model->score(x_vec, y_vec);
}

const char* LinearRegression_Summary(
	LinearRegressionHandle handle
) {
	auto* model = static_cast<LinearRegression*>(handle);
	std::string summary = model->summary();

	// Allocate buffer (+1 for null terminator)
	char* cstr = new char[summary.size() + 1];

	// Copy safely
	errno_t err = strcpy_s(cstr, summary.size() + 1, summary.c_str());

	if (err != 0)
	{
		// Fallback on error
		cstr[0] = '\0';
	}

	return cstr;
}

void LinearRegression_FreeString(const char* str) {
	delete[] str;
}

