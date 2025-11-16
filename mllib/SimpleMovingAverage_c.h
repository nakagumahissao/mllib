#pragma once

#include <vector>

#ifdef _WIN32
#define API_EXPORT __declspec(dllexport)
#else
#define API_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

    // Opaque pointer to the C++ object
    typedef void* SimpleMovingAverageHandle;

    // Create and destroy
    API_EXPORT SimpleMovingAverageHandle SimpleMovingAverage_Create();
    API_EXPORT void SimpleMovingAverage_Destroy(SimpleMovingAverageHandle handle);

    // Fit the model with historical data
    API_EXPORT void SimpleMovingAverage_Fit(
        SimpleMovingAverageHandle handle,
        const double* data, // Array of historical values
        int count           // Number of data points
    );

    // Predict the next value based on the last 'period' points
    API_EXPORT double SimpleMovingAverage_PredictSingle(
        SimpleMovingAverageHandle handle,
        size_t period
    );

    // Predict the next 'n' values as an array
    API_EXPORT void SimpleMovingAverage_PredictMultiple(
        SimpleMovingAverageHandle handle,
        size_t period,
        size_t n,
        double* out_values  // Preallocated array of size n
    );

    // Get the fitted data (caller must free with SimpleMovingAverage_FreeArray)
    API_EXPORT const double* SimpleMovingAverage_GetData(
        SimpleMovingAverageHandle handle,
        int* out_count      // Returns the size of the array
    );
    API_EXPORT void SimpleMovingAverage_FreeArray(const double* arr);

#ifdef __cplusplus
}
#endif
