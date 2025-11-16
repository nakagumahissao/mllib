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
    typedef void* NaiveBayesHandle;

    // Create and destroy
    API_EXPORT NaiveBayesHandle NaiveBayes_Create();
    API_EXPORT void NaiveBayes_Destroy(NaiveBayesHandle handle);

    // Fit the model
    API_EXPORT void NaiveBayes_Fit(
        NaiveBayesHandle handle,
        const int* X,       // Flattened m x n matrix (row-major)
        const int* y,       // Class labels
        int m,              // Number of samples
        int n               // Number of features
    );

    // Predict class for a single feature vector
    API_EXPORT int NaiveBayes_PredictSingle(
        NaiveBayesHandle handle,
        const int* x,       // Feature vector
        int n               // Number of features
    );

    // Predict classes for multiple feature vectors
    API_EXPORT void NaiveBayes_PredictMultiple(
        NaiveBayesHandle handle,
        const int* X,       // Flattened m x n matrix
        int m,              // Number of samples
        int n,              // Number of features
        int* out_y          // Output array of class predictions (size m)
    );

    // Reset model
    API_EXPORT void NaiveBayes_Reset(NaiveBayesHandle handle);

    // Summary as C string (caller must free with NaiveBayes_FreeString)
    API_EXPORT const char* NaiveBayes_Summary(NaiveBayesHandle handle);
    API_EXPORT void NaiveBayes_FreeString(const char* str);

#ifdef __cplusplus
}
#endif
