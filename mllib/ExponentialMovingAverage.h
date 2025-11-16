#pragma once

#include <optional>
#include <vector>
#include <stdexcept>
#include <string>

namespace mllib::timeseries
{
    class ExponentialMovingAverage
    {
    public:

        // Constructor with smoothing factor alpha (0 < alpha <= 1)
        explicit ExponentialMovingAverage(double alpha)
        {
            if (alpha <= 0.0 || alpha > 1.0)
                throw std::out_of_range("Alpha must be in (0,1]");
            m_alpha = alpha;
        }

        // Fit the model with historical data
        void fit(const std::vector<double>& data) noexcept;

        // Add a new value (update EMA)
        void add(double value) noexcept;

        // Predict current EMA (returns std::nullopt if no data yet)
        std::optional<double> predict() const noexcept;

        // Reset EMA
        void reset() noexcept;

        // Summary of EMA state
        std::string summary() const;

    private:

        double m_alpha;                // Smoothing factor
        std::optional<double> m_ema;   // Current EMA, empty if no values yet
        std::vector<double> m_history; // Optional: store history for fit/predict
    };

} // namespace mllib::timeseries
