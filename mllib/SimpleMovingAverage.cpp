#include "SimpleMovingAverage.h"

void mllib::timeseries::SimpleMovingAverage::fit(const std::vector<double>& data) 
{
	history = data;
}

double mllib::timeseries::SimpleMovingAverage::predict(size_t period) const 
{
	if (history.size() < period || period == 0) 
	{
		throw std::invalid_argument("Not enough data to predict or invalid period.");
	}

	double sum = 0.0;

	for (size_t i = history.size() - period; i < history.size(); ++i) 
	{
		sum += history[i];
	}

	return sum / static_cast<double>(period);
}

std::vector<double> mllib::timeseries::SimpleMovingAverage::predict(size_t period, size_t n) const 
{
	if (history.size() < period || period == 0) 
	{
		throw std::invalid_argument("Not enough data to predict or invalid period.");
	}

	std::vector<double> predictions;

	predictions.reserve(n);

	double sum = 0.0;

	// Calculate the initial sum for the last 'period' points
	for (size_t i = history.size() - period; i < history.size(); ++i) 
	{
		sum += history[i];
	}

	for (size_t i = 0; i < n; ++i) 
	{
		double next_value = sum / static_cast<double>(period);
		predictions.push_back(next_value);

		// Update the sum for the next prediction
		sum = sum - history[history.size() - period + i % period] + next_value;
	}

	return predictions;
}

const std::vector<double>& mllib::timeseries::SimpleMovingAverage::get_data() const 
{
	return history;
}


