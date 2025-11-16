#pragma once

#include <optional>
#include <vector>
#include <string>

#ifdef _WIN32
#define API_EXPORT __declspec(dllexport)
#else
#define API_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

    // Opaque pointer to the C++ object
    typedef void* ExponentialMovingAverageHandle;

    // Create and destroy
    API_EXPORT ExponentialMovingAverageHandle ExponentialMovingAverage_Create(double alpha);
    API_EXPORT void ExponentialMovingAverage_Destroy(ExponentialMovingAverageHandle handle);

    // Fit the model with historical data
    API_EXPORT void ExponentialMovingAverage_Fit(
        ExponentialMovingAverageHandle handle,
        const double* data,
        int count
    );

    // Add a new value (update EMA)
    API_EXPORT void ExponentialMovingAverage_Add(
        ExponentialMovingAverageHandle handle,
        double value
    );

    // Predict current EMA (returns false if no value yet, EMA in outValue)
    API_EXPORT bool ExponentialMovingAverage_Predict(
        ExponentialMovingAverageHandle handle,
        double* outValue
    );

    // Reset EMA
    API_EXPORT void ExponentialMovingAverage_Reset(ExponentialMovingAverageHandle handle);

    // Get summary as C string (caller must free returned string with FreeString)
    API_EXPORT const char* ExponentialMovingAverage_Summary(ExponentialMovingAverageHandle handle);

    // Free string returned by Summary
    API_EXPORT void ExponentialMovingAverage_FreeString(const char* str);

#ifdef __cplusplus
}
#endif
