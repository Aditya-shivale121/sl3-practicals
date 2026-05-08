# Auto-generated from DS01.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 1 </h1>
# </center>

# %% [markdown] cell 2
# ## Title:
# Data Wrangling I

# %% [markdown] cell 3
# ## Problem Statement:
# Perform the following operations using Python on any open source dataset (e.g., data.csv)
# 1. Import all the required Python Libraries.
# 2. Locate an open source data from the web (e.g., https://www.kaggle.com). Provide a clear description of the
# data and its source (i.e., URL of the web site).
# 3. Load the Dataset into pandas dataframe.
# 4. Data Preprocessing: check for missing values in the data using pandas isnull(), describe() function to get
# some initial statistics. Provide variable descriptions. Types of variables etc. Check the dimensions of the
# data frame.
# 5. Data Formatting and Data Normalization: Summarize the types of variables by checking the data types (i.e.,
# character, numeric, integer, factor, and logical) of the variables in the data set. If variables are not in the
# correct data type, apply proper type conversions.
# 6. Turn categorical variables into quantitative variables in Python.

# %% [markdown] cell 4
# ## Implementation:

# %% cell 5
# Importing necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %% cell 6
# Reading the dataset
df = pd.read_csv("datasets\Auto.csv")
df.head()

# %% cell 7
print("\nStatistical Summary:")
#Descriptive statistics
print(df.describe())

# %% cell 8
# Printing Shapes and Size of the dataset
print("\nShape of the dataset:", df.shape)
print("Size of the dataset:", df.size)

# %% cell 9
# Checking for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# %% cell 10
# Handling missing values by filling them with the mean of the respective columns
df.fillna(df.mean(numeric_only=True), inplace=True)
print(df.isnull().sum())

# %% cell 11
print("\nShape of Data:", df.shape)
print("Total Elements:", df.size)

# %% cell 12
# Displaying the data types of each column
print(df.dtypes)

# %% cell 13
# Converting categorical variables to numerical variables
if 'horsepower' in df.columns:
    df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce').round().fillna(0).astype(int) 

# %% cell 14
# Displaying the data types of each column
print(df.dtypes)

# %% cell 15
numeric_cols = df.select_dtypes(include=np.number).columns

# %% cell 16
# Normalizing the numeric columns using Min-Max scaling
for col in numeric_cols:
    if df[col].max() != df[col].min():
        df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

# %% cell 17
print("\nAfter Normalization:")
print(df.head())

# %% cell 18
# Converting categorical variables to numerical variables
df_encoded = pd.get_dummies(df)
df_encoded.head()

# %% cell 19
print("\nAfter Encoding:")
print(df_encoded.head())

# %% cell 20
# Visualizing the distribution of the data
df_encoded.hist(figsize=(10,8))
plt.suptitle("Data Distribution")
plt.show()

# %% cell 21
# plotting heatmap for numerical columns
plt.figure(figsize=(10,8))
new_df = df_encoded.select_dtypes(include=np.number)
sns.heatmap(new_df.corr(), annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()
