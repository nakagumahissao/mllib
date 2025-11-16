#pragma once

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
    typedef void* LinearRegressionHandle;

    // Create and destroy
    API_EXPORT LinearRegressionHandle LinearRegression_Create();
    API_EXPORT void LinearRegression_Destroy(LinearRegressionHandle handle);

    // Fit the model
    API_EXPORT void LinearRegression_Fit(
        LinearRegressionHandle handle,
        const double* x,
        const double* y,
        int count
    );

    // Predict single point
    API_EXPORT double LinearRegression_PredictSingle(
        LinearRegressionHandle handle,
        double x_val
    );

    // Predict multiple points
    API_EXPORT void LinearRegression_PredictMultiple(
        LinearRegressionHandle handle,
        const double* x_vals,
        int count,
        double* out_y_vals
    );

    // Get coefficients (a, b)
    API_EXPORT void LinearRegression_GetCoefficients(
        LinearRegressionHandle handle,
        double* out_a,
        double* out_b
    );

    // Metrics
    API_EXPORT double LinearRegression_MeanSquaredError(
        LinearRegressionHandle handle,
        const double* x,
        const double* y,
        int count
    );

    API_EXPORT double LinearRegression_Score(
        LinearRegressionHandle handle,
        const double* x,
        const double* y,
        int count
    );

    // Summary as C string (caller must free with LinearRegression_FreeString)
    API_EXPORT const char* LinearRegression_Summary(LinearRegressionHandle handle);
    API_EXPORT void LinearRegression_FreeString(const char* str);

#ifdef __cplusplus
}
#endif
