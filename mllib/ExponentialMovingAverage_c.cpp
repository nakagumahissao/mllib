#include "ExponentialMovingAverage_c.h"
#include "ExponentialMovingAverage.h"  // Your original header

#include <vector>
#include <string>

using namespace mllib::timeseries;

ExponentialMovingAverageHandle ExponentialMovingAverage_Create(double alpha) {
	return new ExponentialMovingAverage(alpha);
}

void ExponentialMovingAverage_Destroy(ExponentialMovingAverageHandle handle) {
	delete static_cast<ExponentialMovingAverage*>(handle);
}

void ExponentialMovingAverage_Fit(ExponentialMovingAverageHandle handle,
	const double* data, int length)
{
	auto* obj = static_cast<ExponentialMovingAverage*>(handle);

	// Convert C array to std::vector
	std::vector<double> vecData(data, data + length);
	obj->fit(vecData);
}

void ExponentialMovingAverage_Add(ExponentialMovingAverageHandle handle,
	double value)
{
	auto* obj = static_cast<ExponentialMovingAverage*>(handle);
	obj->add(value);
}

bool ExponentialMovingAverage_Predict(
	ExponentialMovingAverageHandle handle,
	double* outValue
)
{
	if (!handle || !outValue)
		return false;

	auto* obj = static_cast<ExponentialMovingAverage*>(handle);
	std::optional<double> result = obj->predict();

	if (result.has_value())
	{
		*outValue = result.value();
		return true; // EMA available
	}
	else
	{
		*outValue = 0.0; // optional default
		return false;    // No EMA yet
	}
}


void ExponentialMovingAverage_Reset(ExponentialMovingAverageHandle handle)
{
	auto* obj = static_cast<ExponentialMovingAverage*>(handle);
	obj->reset();
}

const char* ExponentialMovingAverage_Summary(ExponentialMovingAverageHandle handle)
{
	auto* obj = static_cast<ExponentialMovingAverage*>(handle);
	std::string summaryStr = obj->summary();

	// Allocate memory for C string (+1 for null terminator)
	char* cstr = (char*)std::malloc(summaryStr.size() + 1);
	if (!cstr)
		return nullptr; // malloc failed

	// Copy safely using strcpy_s
	errno_t err = strcpy_s(cstr, summaryStr.size() + 1, summaryStr.c_str());

	if (err != 0)
	{
		cstr[0] = '\0'; // Ensure null-termination on error
	}

	return cstr;
}

void ExponentialMovingAverage_FreeString(const char* str)
{
	std::free((void*)str);
}



