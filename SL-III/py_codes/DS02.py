# Auto-generated from DS02.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 2 </h1>
# </center>

# %% [markdown] cell 2
# ## Title:
# Data Wrangling II

# %% [markdown] cell 3
# ## Problem Statement:
# Create an “Academic performance” dataset ofstudents and perform the following operations using Python.
# 1. Scan all variables for missing values and inconsistencies. If there are missing values and/or
# inconsistencies, use any of the suitable techniques to deal with them.
# 2. Scan all numeric variables for outliers. If there are outliers, use any of the suitable techniques to deal with
# them.
# 3. Apply data transformations on at least one of the variables. The purpose of this transformation should be one of the following reasons: to change the scale for better understanding of the variable, to convert a non-linear relation into a linear one, or to decrease the skewness and convert the distribution into a normal distribution.

# %% [markdown] cell 4
# ## Implementation:

# %% cell 5
# importing necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# %% cell 6
import pandas as pd
import numpy as np

np.random.seed(42)

# Possible categorical values
genders = ["male", "female"]
race_groups = ["group A", "group B", "group C", "group D", "group E"]
parent_education = [
    "some high school", "high school", "some college",
    "associate's degree", "bachelor's degree", "master's degree"
]
lunch_types = ["standard", "free/reduced"]
test_prep = ["none", "completed"]

# Generate 20 records
n = 30
data = {
    "gender": np.random.choice(genders, n),
    "race/ethnicity": np.random.choice(race_groups, n),
    "parental level of education": np.random.choice(parent_education, n),
    "lunch": np.random.choice(lunch_types, n),
    "test preparation course": np.random.choice(test_prep, n),
    "math score": np.random.randint(40, 100, n).astype(float),
    "reading score": np.random.randint(40, 100, n).astype(float),
    "writing score": np.random.randint(40, 100, n).astype(float)
}
df = pd.DataFrame(data)

# Inject outliers
outlier_indices = np.random.choice(df.index, size=5, replace=False)

# Math score: low outliers
df.loc[outlier_indices, "math score"] = np.random.randint(0, 20, size=len(outlier_indices))
# Reading score: high outliers
df.loc[outlier_indices, "reading score"] = np.random.randint(120, 150, size=len(outlier_indices))
# Writing score: mix of low and high outliers
df.loc[outlier_indices, "writing score"] = np.random.choice([0, 5, 130, 150], size=len(outlier_indices))

print(df)

# %% cell 7
#Displaying the dataset information
print("\nDataset Info:\n")
df.describe()

# %% cell 8
# Printing Shapes and Size of the dataset
print("\nShape of the dataset:", df.shape)
print("Size of the dataset:", df.size)

# %% cell 9
# introduce missing values for demonstration
numeric_cols = ["math score", "reading score", "writing score"]

for col in numeric_cols:
    df.loc[df.sample(frac=0.15).index, col] = np.nan

# Check missing values
print("\nMissing Values before imputation:\n", df.isnull().sum())

# Select numeric columns
numeric_cols = df.select_dtypes(include=np.number).columns

# Fill missing values only in numeric columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Verify no missing values remain
print("\nMissing Values after imputation:\n", df.isnull().sum())

# %% cell 10
# Filling missing values with mean for numerical columns
for i in ["reading score", "writing score","math score"]:
    df[i] = df[i].fillna(df[i].mean())
print("\nMissing Values:\n", df.isnull().sum())

# %% cell 11
df.head()

# %% cell 12
# Shape of dataset before removing outliers
print("\nShape of the dataset:", df.shape)

# %% cell 13
# Creating a boxplot to visualize the distribution of 'math score'
plt.figure()
plt.boxplot(df['math score'])
plt.title("Boxplot of Math Score")
plt.xlabel("Math Score")
plt.show()

# %% cell 14
# Calculating Q1, Q3, IQR, lower limit, and upper limit for 'math score'
Q1 = df['math score'].quantile(0.25)
Q3 = df['math score'].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nQ1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

# %% cell 15
# Removing outliers from the dataset
df_clean = df[(df['math score'] >= lower_limit) & (df['math score'] <= upper_limit)]

# Shape of cleaned dataset after removing outliers
print("\nAfter Removing Outliers:\nShape of cleaned dataset", df_clean.shape)

# %% cell 16
# Scaling the 'math score' column using Min-Max Scaling
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
df_clean['math_scaled'] = scaler.fit_transform(df_clean[['math score']])

# %% cell 17
df_clean['math_zscore'] = (df_clean['math score'] - df_clean['math score'].mean()) / df_clean['math score'].std()

# %% cell 18
print("\nSkewness:\n", df_clean[['math score', 'reading score', 'writing score']].skew())

# %% cell 19
df_clean['math_log'] = np.log(df_clean['math score'])

# %% cell 20
# Creating a histogram to show the frequency distribution of 'math score'
plt.figure()
plt.hist(df_clean['math score'], bins=10)
plt.title("Histogram of Math Score")
plt.xlabel("Math Score")
plt.ylabel("Frequency")
plt.show()

# %% cell 21
# Statistical summary
print("\nStatistical Summary:\n", df_clean.describe())

# %% cell 22
df
