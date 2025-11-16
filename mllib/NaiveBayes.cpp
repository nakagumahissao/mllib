#include "NaiveBayes.h"

namespace mllib::classification
{
	void NaiveBayes::fit(const std::vector<std::vector<int>>& X, const std::vector<int>& y)
	{
		if (X.empty() || y.empty() || X.size() != y.size())
		{
			throw std::invalid_argument("Invalid training data.");
		}

		size_t n_samples = X.size();
		size_t n_features = X[0].size();

		// Count class occurrences
		std::unordered_map<int, int> class_counts;

		for (const auto& label : y)
		{
			class_counts[label]++;
		}

		// Calculate class probabilities P(Class)
		for (const auto& [label, count] : class_counts)
		{
			class_probs_[label] = static_cast<double>(count) / n_samples;
			classes_.push_back(label);
		}

		// Initialize feature probabilities
		feature_probs_.resize(n_features);

		// Count feature occurrences given class
		for (size_t i = 0; i < n_samples; ++i)
		{
			const auto& features = X[i];
			int label = y[i];

			for (size_t j = 0; j < n_features; ++j)
			{
				feature_probs_[j][features[j]][label]++;
			}
		}

		// Convert counts to probabilities with Laplace smoothing
		for (size_t j = 0; j < n_features; ++j)
		{
			for (const auto& [feature_value, class_count_map] : feature_probs_[j])
			{
				for (const auto& [class_label, count] : class_count_map)
				{
					feature_probs_[j][feature_value][class_label] =
						(count + 1.0) / (class_counts[class_label] + feature_probs_[j].size());
				}
			}
		}

		fitted_ = true;
	}

	int NaiveBayes::predict(const std::vector<int>& x) const
	{
		if (!fitted_)
		{
			throw std::runtime_error("Model is not fitted.");
		}

		std::unordered_map<int, double> log_probs;

		for (const auto& class_label : classes_)
		{
			log_probs[class_label] = std::log(class_probs_.at(class_label));

			for (size_t j = 0; j < x.size(); ++j)
			{
				double prob = compute_probability((int) j, x[(int) j], class_label);
				log_probs[class_label] += std::log(prob);
			}
		}

		// Find class with max log probability
		int best_class = classes_[0];
		double best_log_prob = log_probs[best_class];

		for (const auto& [class_label, log_prob] : log_probs)
		{
			if (log_prob > best_log_prob)
			{
				best_log_prob = log_prob;
				best_class = class_label;
			}
		}

		return best_class;
	}

	std::vector<int> NaiveBayes::predict(const std::vector<std::vector<int>>& X) const
	{
		std::vector<int> predictions;

		for (const auto& x : X)
		{
			predictions.push_back(predict(x));
		}

		return predictions;
	}

	std::unordered_map<int, double> NaiveBayes::predict_proba(const std::vector<int>& x) const
	{
		if (!fitted_)
		{
			throw std::runtime_error("Model is not fitted.");
		}

		std::unordered_map<int, double> log_probs;

		for (const auto& class_label : classes_)
		{
			log_probs[class_label] = std::log(class_probs_.at(class_label));

			for (size_t j = 0; j < x.size(); ++j)
			{
				double prob = compute_probability((int) j, x[(int) j], class_label);
				log_probs[class_label] += std::log(prob);
			}
		}

		// Convert log probabilities to normal probabilities
		std::unordered_map<int, double> probs;

		double sum_exp = 0.0;

		for (const auto& [class_label, log_prob] : log_probs)
		{
			double exp_prob = std::exp(log_prob);
			probs[class_label] = exp_prob;
			sum_exp += exp_prob;
		}

		for (auto& [class_label, prob] : probs)
		{
			prob /= sum_exp;
		}

		return probs;
	}

	void NaiveBayes::reset() noexcept
	{
		classes_.clear();
		class_probs_.clear();
		feature_probs_.clear();
		fitted_ = false;
	}

	std::string NaiveBayes::summary() const
	{
		if (!fitted_)
		{
			return "Model is not fitted.";
		}

		return std::format("NaiveBayes Model: {} classes, {} features",
			classes_.size(), feature_probs_.size());
	}

	double NaiveBayes::compute_probability(int feature_idx, int feature_value, int class_label) const
	{
		auto it_feature = feature_probs_[feature_idx].find(feature_value);

		if (it_feature != feature_probs_[feature_idx].end())
		{
			auto it_class = it_feature->second.find(class_label);
			if (it_class != it_feature->second.end())
			{
				return it_class->second;
			}
		}

		// If feature value not seen for this class, return smoothed probability
		return 1.0 / (class_probs_.at(class_label) * feature_probs_[feature_idx].size());
	}

} // namespace mllib::classification