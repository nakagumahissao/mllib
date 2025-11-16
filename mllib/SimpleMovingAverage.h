#pragma once

#include <vector>
#include <stdexcept>

namespace mllib::timeseries
{
    class SimpleMovingAverage
    {
    public:

        SimpleMovingAverage() = default;

        // Fit the model with historical data
        void fit(const std::vector<double>& data);

        // Predict the next value based on the last 'period' points
        double predict(size_t period) const;

        // Predict the next 'n' values as a vector
        std::vector<double> predict(size_t period, size_t n) const;

        // Optional: get the fitted data
        const std::vector<double>& get_data() const;

    private:

        std::vector<double> history; // stores the fitted time series
    };

} // namespace mllib::timeseries
