# Auto-generated from DS03.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 3 </h1>
# </center>

# %% [markdown] cell 2
# ## Title:
# Descriptive Statistics - Measures of Central Tendency and variability

# %% [markdown] cell 3
# ## Problem Statement:
# Descriptive Statistics - Measures of Central Tendency and variability.
# Perform the following operations on any open source dataset (e.g., data.csv)
# 1. Provide summary statistics (mean, median, minimum, maximum, standard deviation) for a dataset (age, income etc.) with numeric variables grouped by one of the qualitative (categorical) variables. For example, if your categorical variable is age groups and quantitative variable is income, then provide summary statistics of income grouped by the age groups. Create a list that contains a numeric value for each response to the categorical variable.
# 2. Write a Python program to display some basic statistical details like percentile, mean, standard deviation etc. of the species of ‘Iris-setosa’, ‘Iris-versicolor’ and ‘Iris-versicolor’ of iris.csv dataset.

# %% [markdown] cell 4
# ## Implementation:

# %% [markdown] cell 5
# ### Part 1: 

# %% cell 6
# importing necessary libraries
import pandas as pd

# %% cell 7
# Reading the dataset
adult_df = pd.read_csv(r"D:\prac_codes\SL-III\datasets\adult.csv", skipinitialspace=True)
adult_df.head()

# %% cell 8
# Rename columns for easy access
adult_df.columns = [
    "age","workclass","fnlwgt","education","education-num",
    "marital-status","occupation","relationship","race","gender",
    "capital-gain","capital-loss","hours-per-week","native-country","income"
]

# %% cell 9
# Display overall statistics
print("\nOverall Statistics:\n")
print(adult_df.describe())

# %% cell 10
# Convert 'age' column to numeric and drop rows with NA values
adult_df['age'] = pd.to_numeric(adult_df['age'], errors='coerce')
adult_df.dropna(inplace=True)

# %% cell 11
# plotting covariance matrix for numerical features
import seaborn as sns
import matplotlib.pyplot as plt

newdf = adult_df.select_dtypes(include=['number'])
plt.figure(figsize=(10, 6))
sns.heatmap(newdf.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap of Numeric Features")
plt.show()

# %% cell 12
# Overall summary statistics
print("\n=== Overall Statistics ===\n")
print(adult_df.describe())

# %% cell 13
# Grouped summary statistics

# %% cell 14
print("\nMean age grouped by gender:\n")
print(adult_df.groupby("gender")["age"].mean())

# %% cell 15
print("\nMedian age grouped by marital-status:\n")
print(adult_df.groupby("marital-status")["age"].median())

# %% cell 16
print("\nStandard deviation of age grouped by gender and marital-status:\n")
print(adult_df.groupby(["gender", "marital-status"])["age"].std())

# %% cell 17
print("\nMean age grouped by income:\n")
print(adult_df.groupby("income")["age"].mean())

# %% cell 18
print("\nMean age grouped by income and gender:\n")
print(adult_df.groupby(["income", "gender"])["age"].mean())

# %% cell 19
print("\nCount of marital-status:\n")
print(adult_df["marital-status"].value_counts())

# %% cell 20
print("\nMin age by gender:\n")
print(adult_df.groupby("gender")["age"].min())

print("\nMax age by gender:\n")
print(adult_df.groupby("gender")["age"].max())

# %% [markdown] cell 21
# ### Part 2:

# %% cell 22
# Import library
import pandas as pd

# load Iris dataset
iris_df = pd.read_csv("datasets\iris.csv")

# Preview the dataset
print("\nIris dataset preview:\n", iris_df.head(), "\n", sep="")

# Confirm species list
print("Unique species:", iris_df['Species'].unique())

# Grouped summary statistics by species
grouped = iris_df.groupby('Species')

# Summary statistics for each species
print("\nSummary statistics for Iris species:")
print(grouped.describe())

# Specific statistics for each species
for species in ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']:
    if species not in grouped.groups:
        print(f"\nSpecies {species} not found in dataset")
        continue
    
    sp = grouped.get_group(species)
    
    print(f"\n=== {species} ===")
    print("\nMean:\n", sp.mean(numeric_only=True))
    print("\nStandard deviation:\n", sp.std(numeric_only=True))
    print("\n25th percentile:\n", sp.quantile(0.25, numeric_only=True))
    print("\n50th percentile (median):\n", sp.quantile(0.5, numeric_only=True))
    print("\n75th percentile:\n", sp.quantile(0.75, numeric_only=True))

# Quantile for whole dataset by feature
print("\nOverall percentiles for numeric features:\n", iris_df.quantile([0.25, 0.5, 0.75], numeric_only=True))

# %% cell 23
