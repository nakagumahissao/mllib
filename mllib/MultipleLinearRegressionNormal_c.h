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
    typedef void* MultipleLinearRegressionNormalHandle;

    // Create and destroy
    API_EXPORT MultipleLinearRegressionNormalHandle MultipleLinearRegressionNormal_Create();
    API_EXPORT void MultipleLinearRegressionNormal_Destroy(MultipleLinearRegressionNormalHandle handle);

    // Fit the model using normal equation
    API_EXPORT void MultipleLinearRegressionNormal_Fit(
        MultipleLinearRegressionNormalHandle handle,
        const double* X,   // Flattened m x n matrix (row-major)
        const double* y,   // Target vector
        int m,             // Number of samples
        int n              // Number of features
    );

    // Predict for new data
    API_EXPORT void MultipleLinearRegressionNormal_Predict(
        MultipleLinearRegressionNormalHandle handle,
        const double* X_new, // Flattened m x n matrix
        int m,               // Number of samples
        int n,               // Number of features
        double* out_y        // Output predictions (size m)
    );

    // R^2 score
    API_EXPORT double MultipleLinearRegressionNormal_Score(
        MultipleLinearRegressionNormalHandle handle,
        const double* X,
        const double* y,
        int m,
        int n
    );

#ifdef __cplusplus
}
#endif
