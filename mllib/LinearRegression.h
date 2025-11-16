#pragma once

#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <format>

namespace mllib::regression
{
    class LinearRegression
    {
    public:

        LinearRegression()
            : a(0.0), b(0.0), fitted(false)
        {
        }

        // Fit the model to training data
        void fit(const std::vector<double>& x, const std::vector<double>& y);

        // Predict single or multiple points
        double predict(double x_val) const;
        std::vector<double> predict(const std::vector<double>& x_vals) const;

        // Get coefficients
        std::pair<double, double> get_coefficients() const;

        // Metrics
        double mean_squared_error(const std::vector<double>& x, const std::vector<double>& y) const;
        double score(const std::vector<double>& x, const std::vector<double>& y) const;

        // Summary of model
        std::string summary() const;

    private:

        double a;
        double b;
        bool fitted;
    };

} // namespace mllib::regression