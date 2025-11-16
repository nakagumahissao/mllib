#pragma once

#include <vector>
#include <stdexcept>
#include <numeric>
#include <cmath>

namespace mllib::regression
{

    class MultipleLinearRegressionNormal
    {
    public:

        MultipleLinearRegressionNormal() : fitted_(false)
        {
        }

        // Train the model using Normal Equation theta = (X^T X)^-1 X^T y
        void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y);

        // Predict for new data
        std::vector<double> predict(const std::vector<std::vector<double>>& X_new) const;

        // R^2 score
        double score(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const;

    private:

        std::vector<double> theta_;
        bool fitted_;

        // Helper methods
        static std::vector<std::vector<double>> addIntercept(const std::vector<std::vector<double>>& X);
        static std::vector<std::vector<double>> transpose(const std::vector<std::vector<double>>& mat);
        static std::vector<std::vector<double>> multiply(const std::vector<std::vector<double>>& A,
            const std::vector<std::vector<double>>& B);
        static std::vector<double> multiply(const std::vector<std::vector<double>>& A, const std::vector<double>& v);
        static std::vector<std::vector<double>> inverse(const std::vector<std::vector<double>>& mat);
    };

} // namespace mllib::regression
