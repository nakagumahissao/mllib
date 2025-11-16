#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <optional>
#include <cmath>
#include <stdexcept>
#include <format>

namespace mllib::classification
{
    class NaiveBayes
    {
    public:

        NaiveBayes() = default;

        // Fit the model with training data
        // X: features (categorical or discretized numeric)
        // y: class labels
        void fit(const std::vector<std::vector<int>>& X, const std::vector<int>& y);

        // Predict class for a single feature vector
        int predict(const std::vector<int>& x) const;

        // Predict classes for multiple feature vectors
        std::vector<int> predict(const std::vector<std::vector<int>>& X) const;

        // Get probabilities for a single feature vector (optional)
        std::unordered_map<int, double> predict_proba(const std::vector<int>& x) const;

        // Reset model
        void reset() noexcept;

        // Summary of model
        std::string summary() const;

    private:

        std::vector<int> classes_;   // List of observed classes
        std::unordered_map<int, double> class_probs_;  // P(Class)
        std::vector<std::unordered_map<int, std::unordered_map<int, double>>> feature_probs_;
        // feature_probs_[feature_idx][feature_value][class] = P(feature_value | class)

        bool fitted_ = false;

        // Utility to compute probabilities with Laplace smoothing
        double compute_probability(int feature_idx, int feature_value, int class_label) const;
    };

} // namespace mllib::classification

