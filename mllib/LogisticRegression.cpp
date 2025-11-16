#include "LogisticRegression.h"

namespace mllib::classification
{
	void LogisticRegression::fit(const std::vector<std::vector<double>>& X,
		const std::vector<int>& y,
		double alpha,
		size_t epochs)
	{
		if (X.empty() || X.size() != y.size())
		{
			throw std::invalid_argument("Invalid input data.");
		}

		auto X_b = add_intercept(X);
		size_t m = X_b.size();
		size_t n = X_b[0].size();
		theta_.assign(n, 0.0);

		for (size_t epoch = 0; epoch < epochs; ++epoch)
		{
			auto gradients = compute_gradient(X_b, y);

			for (size_t j = 0; j < n; ++j)
			{
				theta_[j] -= alpha * gradients[j];
			}
		}

		fitted_ = true;
	}

	double LogisticRegression::predict_probability(const std::vector<double>& x) const
	{
		if (!fitted_)
		{
			throw std::runtime_error("Model is not fitted yet.");
		}

		std::vector<double> x_b = { 1.0 };
		x_b.insert(x_b.end(), x.begin(), x.end());
		double z = std::inner_product(theta_.begin(), theta_.end(), x_b.begin(), 0.0);

		return sigmoid(z);
	}

	int LogisticRegression::predict(const std::vector<double>& x) const
	{
		return predict_probability(x) >= 0.5 ? 1 : 0;
	}

	std::vector<int> LogisticRegression::predict(const std::vector<std::vector<double>>& X) const
	{
		std::vector<int> predictions;

		for (const auto& x : X)
		{
			predictions.push_back(predict(x));
		}

		return predictions;
	}

	void LogisticRegression::reset() noexcept
	{
		theta_.clear();
		fitted_ = false;
	}

	std::string LogisticRegression::summary() const
	{
		if (!fitted_)
		{
			return "Model is not fitted yet.";
		}

		std::string result = "Logistic Regression Model Summary:\n";
		result += std::format("Number of coefficients: {}\n", theta_.size());
		result += "Coefficients:\n";

		for (size_t i = 0; i < theta_.size(); ++i)
		{
			result += std::format("Theta[{}]: {:.4f}\n", i, theta_[i]);
		}

		return result;
	}

	double LogisticRegression::sigmoid(double z)
	{
		return 1.0 / (1.0 + std::exp(-z));
	}

	std::vector<double> LogisticRegression::compute_gradient(const std::vector<std::vector<double>>& X,
		const std::vector<int>& y) const
	{
		size_t m = X.size();
		size_t n = X[0].size();
		std::vector<double> gradients(n, 0.0);

		auto predictions = matrixvector_multiply(X, theta_);

		for (size_t i = 0; i < m; ++i)
		{
			double error = sigmoid(predictions[i]) - y[i];

			for (size_t j = 0; j < n; ++j)
			{
				gradients[j] += error * X[i][j];
			}
		}

		for (size_t j = 0; j < n; ++j)
		{
			gradients[j] /= m;
		}

		return gradients;
	}

	std::vector<double> LogisticRegression::matrixvector_multiply(const std::vector<std::vector<double>>& X,
		const std::vector<double>& v)
	{
		size_t m = X.size();
		size_t n = X[0].size();

		std::vector<double> result(m, 0.0);

		for (size_t i = 0; i < m; ++i)
		{
			result[i] = std::inner_product(X[i].begin(), X[i].end(), v.begin(), 0.0);
		}

		return result;
	}

	std::vector<std::vector<double>> LogisticRegression::add_intercept(const std::vector<std::vector<double>>& X)
	{
		size_t m = X.size();
		size_t n = X[0].size();
		std::vector<std::vector<double>> X_b(m, std::vector<double>(n + 1, 1.0));

		for (size_t i = 0; i < m; ++i)
		{
			for (size_t j = 0; j < n; ++j)
			{
				X_b[i][j + 1] = X[i][j];
			}
		}

		return X_b;
	}

} // namespace mllib::classification