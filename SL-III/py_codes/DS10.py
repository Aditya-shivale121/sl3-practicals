# Auto-generated from DS10.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 10 </h1>
# </center>

# %% [markdown] cell 2
# ## Problem Statement:
# Download the Iris flower dataset or any other dataset into a DataFrame. (e.g., https://archive.ics.uci.edu/ml/datasets/Iris ). Scan the dataset and give the inference as:
#
# List down the features and their types (e.g., numeric, nominal) available in the dataset.
# Create a histogram for each feature in the dataset to illustrate the feature distributions.
# Create a boxplot for each feature in the dataset.
# Compare distributions and identify outliers.

# %% [markdown] cell 3
# ## Implementation:

# %% cell 4
# Importing Packages
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %% cell 5
# Load Iris dataset from seaborn for convenience
iris = sns.load_dataset('iris')

# Verify load
print('Dataset shape:', iris.shape)
iris.head()

# %% cell 6
# 1. Feature list and types
feature_types = iris.dtypes
print('\nFeature types:')
print(feature_types)

numeric_features = iris.select_dtypes(include=['float64', 'int64']).columns.tolist()
categorical_features = iris.select_dtypes(include=['object', 'category']).columns.tolist()
print('\nNumeric features:', numeric_features)
print('Categorical features:', categorical_features)

# %% cell 7
# 2. Histogram for each feature
plt.figure(figsize=(10, 6))
for i, col in enumerate(numeric_features, 1):
    plt.subplot(2, 2, i)
    sns.histplot(iris[col], kde=True, bins=20, color='steelblue')
    plt.title(f'Histogram of {col}')
    plt.xlabel(col)
    plt.ylabel('Count')

plt.tight_layout()
plt.show()

# %% cell 8
# 3. Boxplot for each feature
plt.figure(figsize=(10, 6))
for i, col in enumerate(numeric_features, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(x=iris[col], color='lightgreen')
    plt.title(f'Boxplot of {col}')
    plt.xlabel(col)

plt.tight_layout()
plt.show()

# %% cell 9
# 4. Compare distributions and identify outliers using IQR
outlier_summary = {}
for col in numeric_features:
    q1 = iris[col].quantile(0.25)
    q3 = iris[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = iris[(iris[col] < lower) | (iris[col] > upper)][col]
    outlier_summary[col] = {
        'q1': q1,
        'q3': q3,
        'iqr': iqr,
        'lower_fence': lower,
        'upper_fence': upper,
        'outlier_count': outliers.count(),
    }

# Display as DataFrame
outlier_df = pd.DataFrame(outlier_summary).T
print('Outlier summary (IQR method):\n')
outlier_df
