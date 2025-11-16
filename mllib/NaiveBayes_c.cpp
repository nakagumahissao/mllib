#include "NaiveBayes_c.h"
#include "NaiveBayes.h"

#include <cstring>
#include <string>
#include <stdexcept>
#include <memory>
#include <iostream>

using namespace mllib::classification;

NaiveBayesHandle NaiveBayes_Create()
{
	return new NaiveBayes();
}

void NaiveBayes_Destroy(NaiveBayesHandle handle)
{
	delete static_cast<NaiveBayes*>(handle);
}

void NaiveBayes_Fit(
	NaiveBayesHandle handle,
	const int* X,
	const int* y,
	int m,
	int n
)
{
	try
	{
		NaiveBayes* model = static_cast<NaiveBayes*>(handle);
		std::vector<std::vector<int>> X_vec(m, std::vector<int>(n));
		std::vector<int> y_vec(m);

		for (int i = 0; i < m; ++i)
		{
			for (int j = 0; j < n; ++j)
			{
				X_vec[i][j] = X[i * n + j];
			}
			y_vec[i] = y[i];
		}

		model->fit(X_vec, y_vec);
	}
	catch (const std::exception& e)
	{
		// Cannot throw exceptions across C boundary; handle error appropriately
		std::cout << "Error in NaiveBayes_Fit: " << e.what() << std::endl;
	}
}

int NaiveBayes_PredictSingle(
	NaiveBayesHandle handle,
	const int* x,
	int n
)
{
	try
	{
		NaiveBayes* model = static_cast<NaiveBayes*>(handle);
		std::vector<int> x_vec(n);

		for (int j = 0; j < n; ++j)
		{
			x_vec[j] = x[j];
		}

		return model->predict(x_vec);
	}
	catch (const std::exception& e)
	{
		std::cout << "Error in NaiveBayes_PredictSingle: " << e.what() << std::endl;
		return -1; // Indicate error
	}
}

void NaiveBayes_PredictMultiple(
	NaiveBayesHandle handle,
	const int* X,
	int m,
	int n,
	int* out_y
)
{
	try
	{
		NaiveBayes* model = static_cast<NaiveBayes*>(handle);
		std::vector<std::vector<int>> X_vec(m, std::vector<int>(n));

		for (int i = 0; i < m; ++i)
		{
			for (int j = 0; j < n; ++j)
			{
				X_vec[i][j] = X[i * n + j];
			}
		}

		std::vector<int> predictions = model->predict(X_vec);

		for (int i = 0; i < m; ++i)
		{
			out_y[i] = predictions[i];
		}
	}
	catch (const std::exception& e)
	{
		std::cout << "Error in NaiveBayes_PredictMultiple: " << e.what() << std::endl;
	}
}

void NaiveBayes_Reset(NaiveBayesHandle handle)
{
	try
	{
		NaiveBayes* model = static_cast<NaiveBayes*>(handle);
		model->reset();
	}
	catch (const std::exception& e)
	{
		std::cout << "Error in NaiveBayes_Reset: " << e.what() << std::endl;
	}
}

const char* NaiveBayes_Summary(NaiveBayesHandle handle)
{
	try
	{
		NaiveBayes* model = static_cast<NaiveBayes*>(handle);
		std::string summary_str = model->summary();

		// Allocate memory for C string (+1 for null terminator)
		char* cstr = (char*)std::malloc(summary_str.size() + 1);

		if (!cstr)
			return nullptr; // malloc failed

		// Copy safely using strcpy_s
		errno_t err = strcpy_s(cstr, summary_str.size() + 1, summary_str.c_str());

		if (err != 0)
		{
			cstr[0] = '\0'; // Ensure null-termination on error
		}

		return cstr;
	}
	catch (const std::exception& e)
	{
		std::cout << "Error in NaiveBayes_Summary: " << e.what() << std::endl;
		return nullptr;
	}
}

void NaiveBayes_FreeString(const char* str)
{
	delete[] str;
}
