#include "LogisticRegression_c.h"
#include "LogisticRegression.h"
#include <stdexcept>
#include <cstring>
#include <vector>

using namespace mllib::classification;

LogisticRegressionHandle LogisticRegression_Create() {
	return new LogisticRegression();
}

void LogisticRegression_Destroy(LogisticRegressionHandle handle) {
	delete static_cast<LogisticRegression*>(handle);
}

void LogisticRegression_Fit(
	LogisticRegressionHandle handle,
	const double* X,
	const int* y,
	int m,
	int n,
	double alpha,
	size_t epochs
)
{
	auto* model = static_cast<LogisticRegression*>(handle);

	// Convert flattened X to 2D vector
	std::vector<std::vector<double>> X_vec(m, std::vector<double>(n));

	for (int i = 0; i < m; ++i) {
		for (int j = 0; j < n; ++j) {
			X_vec[i][j] = X[i * n + j];
		}
	}

	// Convert y to vector
	std::vector<int> y_vec(y, y + m);
	model->fit(X_vec, y_vec, alpha, epochs);
}

double LogisticRegression_PredictProbability(
	LogisticRegressionHandle handle,
	const double* x,
	int n
) {
	auto* model = static_cast<LogisticRegression*>(handle);
	std::vector<double> x_vec(x, x + n);
	return model->predict_probability(x_vec);
}

int LogisticRegression_PredictSingle(
	LogisticRegressionHandle handle,
	const double* x,
	int n
) {
	auto* model = static_cast<LogisticRegression*>(handle);
	std::vector<double> x_vec(x, x + n);
	return model->predict(x_vec);
}

void LogisticRegression_PredictMultiple(
	LogisticRegressionHandle handle,
	const double* X,
	int m,
	int n,
	int* out_y
) {
	auto* model = static_cast<LogisticRegression*>(handle);

	// Convert flattened X to 2D vector
	std::vector<std::vector<double>> X_vec(m, std::vector<double>(n));

	for (int i = 0; i < m; ++i) {
		for (int j = 0; j < n; ++j) {
			X_vec[i][j] = X[i * n + j];
		}
	}

	std::vector<int> y_vec = model->predict(X_vec);
	std::memcpy(out_y, y_vec.data(), m * sizeof(int));
}

void LogisticRegression_Reset(LogisticRegressionHandle handle)
{
	auto* model = static_cast<LogisticRegression*>(handle);
	model->reset();
}

const char* LogisticRegression_Summary(LogisticRegressionHandle handle)
{
	auto* model = static_cast<LogisticRegression*>(handle);
	std::string summary = model->summary();

	// Allocate C string
	// Allocate memory for C string (+1 for null terminator)
	char* cstr = (char*)std::malloc(summary.size() + 1);

	if (!cstr)
		return nullptr; // malloc failed

	// Copy safely using strcpy_s
	errno_t err = strcpy_s(cstr, summary.size() + 1, summary.c_str());

	if (err != 0)
	{
		cstr[0] = '\0'; // Ensure null-termination on error
	}

	return cstr;
}

void LogisticRegression_FreeString(const char* str)
{
	delete[] str;
}
