#include "ExponentialMovingAverage.h"

namespace mllib::timeseries
{
	void ExponentialMovingAverage::fit(const std::vector<double>& data) noexcept
	{
		if (data.empty())
		{
			return;
		}

		m_history = data;
		m_ema = data[0];

		for (size_t i = 1; i < data.size(); ++i)
		{
			m_ema = m_alpha * data[i] + (1 - m_alpha) * (*m_ema);
		}
	}

	void ExponentialMovingAverage::add(double value) noexcept
	{
		if (!m_ema.has_value())
		{
			m_ema = value;
		}
		else
		{
			m_ema = m_alpha * value + (1 - m_alpha) * (*m_ema);
		}
	}

	std::optional<double> ExponentialMovingAverage::predict() const noexcept
	{
		return m_ema;
	}

	void ExponentialMovingAverage::reset() noexcept
	{
		m_ema.reset();
		m_history.clear();
	}

	std::string ExponentialMovingAverage::summary() const
	{
		if (m_ema.has_value())
		{
			return "Current EMA: " + std::to_string(*m_ema);
		}
		else
		{
			return "EMA not initialized.";
		}
	}
} // namespace mllib::timeseries