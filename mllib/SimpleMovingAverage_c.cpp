#include "SimpleMovingAverage_c.h"
#include "SimpleMovingAverage.h"

using namespace mllib::timeseries;

// C-style interface implementations
SimpleMovingAverageHandle SimpleMovingAverage_Create()
{
	return new SimpleMovingAverage();
}

void SimpleMovingAverage_Destroy(SimpleMovingAverageHandle handle)
{
	delete static_cast<SimpleMovingAverage*>(handle);
}

void SimpleMovingAverage_Fit(
	SimpleMovingAverageHandle handle,
	const double* data,
	int count)
{
	std::vector<double> vec(data, data + count);
	static_cast<SimpleMovingAverage*>(handle)->fit(vec);
}

double SimpleMovingAverage_PredictSingle(
	SimpleMovingAverageHandle handle,
	size_t period)
{
	return static_cast<SimpleMovingAverage*>(handle)->predict(period);
}

void SimpleMovingAverage_PredictMultiple(
	SimpleMovingAverageHandle handle,
	size_t period,
	size_t n,
	double* out_values)
{
	std::vector<double> predictions = static_cast<SimpleMovingAverage*>(handle)->predict(period, n);

	for (size_t i = 0; i < n; ++i)
	{
		out_values[i] = predictions[i];
	}
}

const double* SimpleMovingAverage_GetData(
	SimpleMovingAverageHandle handle,
	int* out_count)
{
	const std::vector<double>& data = static_cast<SimpleMovingAverage*>(handle)->get_data();
	*out_count = static_cast<int>(data.size());
	double* arr = new double[data.size()];

	for (size_t i = 0; i < data.size(); ++i)
	{
		arr[i] = data[i];
	}

	return arr;
}

void SimpleMovingAverage_FreeArray(const double* arr)
{
	delete[] arr;
}

