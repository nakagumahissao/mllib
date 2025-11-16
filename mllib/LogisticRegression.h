#pragma once

#include <vector>
#include <string>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <format>

namespace mllib::classification
{
    class LogisticRegression
    {
    public:

        LogisticRegression() = default;

        // Fit the model using gradient descent
        // X: feature matrix (m x n)
        // y: target vector (0 or 1)
        // alpha: learning rate
        // epochs: number of iterations
        void fit(const std::vector<std::vector<double>>& X,
            const std::vector<int>& y,
            double alpha = 0.01,
            size_t epochs = 1000);

        // Predict probability for a single feature vector
        double predict_probability(const std::vector<double>& x) const;

        // Predict class (0 or 1) for a single feature vector
        int predict(const std::vector<double>& x) const;

        // Predict classes for multiple feature vectors
        std::vector<int> predict(const std::vector<std::vector<double>>& X) const;

        // Reset model parameters
        void reset() noexcept;

        // Summary of model
        std::string summary() const;

    private:

        std::vector<double> theta_; // Model coefficients
        bool fitted_ = false;

        // Sigmoid function
        static double sigmoid(double z);

        // Compute gradient of cost function
        std::vector<double> compute_gradient(const std::vector<std::vector<double>>& X,
            const std::vector<int>& y) const;

        // Multiply matrix X (m x n) by vector v (n)
        static std::vector<double> matrixvector_multiply(const std::vector<std::vector<double>>& X,
            const std::vector<double>& v);

        // Add intercept term (column of 1s) to X
        static std::vector<std::vector<double>> add_intercept(const std::vector<std::vector<double>>& X);
    };

} // namespace mllib::classification
