#include "CorrelationAnalysis_c.h"
#include "CorrelationAnalysis.h"  // Your original header
#include <vector>
#include <string>

using namespace mllib::correlation;

CorrelationAnalysisHandle CorrelationAnalysis_Create() {
    return new CorrelationAnalysis();
}

void CorrelationAnalysis_Destroy(CorrelationAnalysisHandle handle) {
    delete static_cast<CorrelationAnalysis*>(handle);
}

void CorrelationAnalysis_Fit(CorrelationAnalysisHandle handle,
    const double* data, int rows, int cols,
    const char** featureNames, int featureCount)
{
    auto* obj = static_cast<CorrelationAnalysis*>(handle);

    // Convert C arrays to std::vector
    std::vector<std::vector<double>> features(rows, std::vector<double>(cols));
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            features[i][j] = data[i * cols + j];

    std::vector<std::string> names(featureNames, featureNames + featureCount);

    obj->fit(features, names);
}

double CorrelationAnalysis_Predict(CorrelationAnalysisHandle handle,
    int featureIdx1, int featureIdx2)
{
    auto* obj = static_cast<CorrelationAnalysis*>(handle);
    return obj->predict(featureIdx1, featureIdx2);
}
