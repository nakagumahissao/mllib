#include "CorrelationAnalysis.h"

namespace mllib::correlation {
	double CorrelationAnalysis::mean(const std::vector<double>& data) const {
		double sum = 0.0;

		for (double val : data) {
			sum += val;
		}

		return sum / data.size();
	}

	double CorrelationAnalysis::variance(const std::vector<double>& data) const {
		double m = mean(data);
		double var = 0.0;

		for (double val : data) {
			var += (val - m) * (val - m);
		}

		return var / data.size();
	}
	double CorrelationAnalysis::covariance(const std::vector<double>& x, const std::vector<double>& y) const {
		double meanX = mean(x);
		double meanY = mean(y);
		double cov = 0.0;

		for (size_t i = 0; i < x.size(); ++i) {
			cov += (x[i] - meanX) * (y[i] - meanY);
		}

		return cov / x.size();
	}
	double CorrelationAnalysis::pearsonCorrelation(const std::vector<double>& x, const std::vector<double>& y) const {
		double cov = covariance(x, y);
		double stdDevX = sqrt(variance(x));
		double stdDevY = sqrt(variance(y));

		if (stdDevX == 0 || stdDevY == 0) {
			return 0.0; // Avoid division by zero
		}

		return cov / (stdDevX * stdDevY);
	}
	void CorrelationAnalysis::fit(const std::vector<std::vector<double>>& features,
		const std::vector<std::string>& featureNames) {
		_features = features;
		_featureNames = featureNames;

		size_t numFeatures = features.size();

		for (size_t i = 0; i < numFeatures; ++i) {
			for (size_t j = i + 1; j < numFeatures; ++j) {
				double corr = pearsonCorrelation(features[i], features[j]);
				std::string key = featureNames[i] + "-" + featureNames[j];
				_correlations[key] = corr;
			}
		}
	}

	double CorrelationAnalysis::predict(int featureIdx1, int featureIdx2) const {
		if (featureIdx1 < 0 || featureIdx2 < 0 ||
			featureIdx1 >= _featureNames.size() || featureIdx2 >= _featureNames.size()) {
			throw std::out_of_range("Feature index out of range");
		}

		std::string key = _featureNames[featureIdx1] + "-" + _featureNames[featureIdx2];
		auto it = _correlations.find(key);

		if (it != _correlations.end()) {
			return it->second;
		}

		return 0.0; // or throw an exception if preferred
	}

	std::unordered_map<std::string, double> CorrelationAnalysis::getCorrelations() const {
		return _correlations;
	}

	void CorrelationAnalysis::detectMicroBehavior() {
		// Threshold for detecting strong correlation
		const double strongThreshold = 0.7;

		std::cout << "Detected micro-behavior patterns:\n";

		for (const auto& pair : _correlations) {
			double corr = pair.second;

			if (std::fabs(corr) >= strongThreshold) {
				std::string behaviorType = (corr > 0) ? "Positive correlation" : "Negative correlation";
				std::cout << behaviorType << " between " << pair.first
					<< " with correlation = " << corr << "\n";
			}
		}
	}
} // namespace mllib::correlation