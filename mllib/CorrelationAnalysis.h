#pragma once

#include <vector>          // std::vector
#include <string>          // std::string
#include <unordered_map>   // std::unordered_map
#include <cmath>           // std::fabs, std::sqrt
#include <iostream>        // std::cout, std::endl
#include <stdexcept>       // std::out_of_range

namespace mllib::correlation
{
    class CorrelationAnalysis
    {
    public:

        CorrelationAnalysis() = default;

        ~CorrelationAnalysis() = default;

        // Fit the model: analyze relationships between features
        void fit(const std::vector<std::vector<double>>& features,
            const std::vector<std::string>& featureNames);

        // Predict correlation between two feature indices
        double predict(int featureIdx1, int featureIdx2) const;

        // Get all pairwise correlations
        std::unordered_map<std::string, double> getCorrelations() const;

        // Detect micro-behavior patterns based on fitted correlations
        void detectMicroBehavior();

    private:

        std::vector<std::vector<double>> _features;
        std::vector<std::string> _featureNames;
        std::unordered_map<std::string, double> _correlations;

        // Utility: compute Pearson correlation between two vectors
        double pearsonCorrelation(const std::vector<double>& x, const std::vector<double>& y) const;

        // Utility: mean of a vector
        double mean(const std::vector<double>& data) const;

        // Utility: variance of a vector
        double variance(const std::vector<double>& data) const;

        // Utility: covariance between two vectors
        double covariance(const std::vector<double>& x, const std::vector<double>& y) const;
    };

} // namespace mllib::correlation
