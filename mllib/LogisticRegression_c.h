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
    typedef void* LogisticRegressionHandle;

    // Create and destroy
    API_EXPORT LogisticRegressionHandle LogisticRegression_Create();
    API_EXPORT void LogisticRegression_Destroy(LogisticRegressionHandle handle);

    // Fit the model
    API_EXPORT void LogisticRegression_Fit(
        LogisticRegressionHandle handle,
        const double* X,      // Flattened m x n matrix in row-major order
        const int* y,         // Target vector
        int m,                // Number of samples
        int n,                // Number of features
        double alpha,         // Learning rate
        size_t epochs         // Number of iterations
    );

    // Predict probability for a single feature vector
    API_EXPORT double LogisticRegression_PredictProbability(
        LogisticRegressionHandle handle,
        const double* x,      // Feature vector
        int n                 // Number of features
    );

    // Predict class (0 or 1) for a single feature vector
    API_EXPORT int LogisticRegression_PredictSingle(
        LogisticRegressionHandle handle,
        const double* x,
        int n
    );

    // Predict classes for multiple feature vectors
    API_EXPORT void LogisticRegression_PredictMultiple(
        LogisticRegressionHandle handle,
        const double* X,      // Flattened m x n matrix
        int m,                // Number of samples
        int n,                // Number of features
        int* out_y            // Output class array (size m)
    );

    // Reset model parameters
    API_EXPORT void LogisticRegression_Reset(LogisticRegressionHandle handle);

    // Summary as C string (caller must free with LogisticRegression_FreeString)
    API_EXPORT const char* LogisticRegression_Summary(LogisticRegressionHandle handle);
    API_EXPORT void LogisticRegression_FreeString(const char* str);

#ifdef __cplusplus
}
#endif
