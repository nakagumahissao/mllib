#pragma once

#ifdef _WIN32
#define API_EXPORT __declspec(dllexport)
#else
#define API_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

    // Opaque pointer to the C++ object
    typedef void* CorrelationAnalysisHandle;

    // Create and destroy
    API_EXPORT CorrelationAnalysisHandle CorrelationAnalysis_Create();
    API_EXPORT void CorrelationAnalysis_Destroy(CorrelationAnalysisHandle handle);

    // Fit the model
    API_EXPORT void CorrelationAnalysis_Fit(CorrelationAnalysisHandle handle,
        const double* data, int rows, int cols,
        const char** featureNames, int featureCount);

    // Predict correlation between two features
    API_EXPORT double CorrelationAnalysis_Predict(CorrelationAnalysisHandle handle,
        int featureIdx1, int featureIdx2);

#ifdef __cplusplus
}
#endif
