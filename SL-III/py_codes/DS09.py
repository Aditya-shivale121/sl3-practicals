# Auto-generated from DS09.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 9 </h1>
# </center>

# %% [markdown] cell 2
# ## Problem Statement:
# 1. Use the inbuilt dataset 'titanic' as used in the above problem. Plot a box plot for distribution of age with respect to each gender along with the information about whether they survived or not. (Column names : 'sex' and 'age')
# 2. Write observations on the inference from the above statistics.

# %% [markdown] cell 3
# ## Implementation:

# %% cell 4
# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

pd.options.display.max_columns = None
sns.set(style='whitegrid', palette='Set2')

# %% cell 5
# Load dataset
titanic = sns.load_dataset('titanic')
print('Dataset loaded successfully')
titanic.head()

# %% cell 6
# EDA:
print('Shape:', titanic.shape)
print('Size:', titanic.size)
print('Info:')
titanic.info()

print('Describe (numeric columns):')
titanic.describe()

# %% cell 7
print('Null counts before removal:')
print(titanic.isnull().sum())

# %% cell 8
# Remove null values
titanic_clean = titanic.dropna(subset=['survived', 'age', 'fare', 'embarked', 'embark_town']).reset_index(drop=True)
print('Shape after cleanup:', titanic_clean.shape)
print('Null counts after cleanup (key columns):\n', titanic_clean[['survived', 'age', 'fare']].isnull().sum(), sep="")

# %% cell 9
# Outlier detection and removal using IQR
titanic_final = titanic_clean.copy()

# Age outliers
q1_age = titanic_final['age'].quantile(0.25)
q3_age = titanic_final['age'].quantile(0.75)
iqr_age = q3_age - q1_age
lower_age = q1_age - 1.5 * iqr_age
upper_age = q3_age + 1.5 * iqr_age

# Fare outliers
q1_fare = titanic_final['fare'].quantile(0.25)
q3_fare = titanic_final['fare'].quantile(0.75)
iqr_fare = q3_fare - q1_fare
lower_fare = q1_fare - 1.5 * iqr_fare
upper_fare = q3_fare + 1.5 * iqr_fare

titanic_final = titanic_final[(titanic_final['age'] >= lower_age) & (titanic_final['age'] <= upper_age)]
titanic_final = titanic_final[(titanic_final['fare'] >= lower_fare) & (titanic_final['fare'] <= upper_fare)]

print('Shape after outlier cleanup:', titanic_final.shape)

# %% cell 10
plt.figure(figsize=(10, 8))

# Get common y-limits
age_min = min(titanic_clean['age'].min(), titanic_final['age'].min())
age_max = max(titanic_clean['age'].max(), titanic_final['age'].max())

fare_min = min(titanic_clean['fare'].min(), titanic_final['fare'].min())
fare_max = max(titanic_clean['fare'].max(), titanic_final['fare'].max())

# Before outlier removal boxplots
plt.subplot(2, 2, 1)
sns.boxplot(data=titanic_clean, y='age', color='skyblue')
plt.title('Age (Before Outlier Removal)')
plt.ylim(age_min, age_max)

plt.subplot(2, 2, 2)
sns.boxplot(data=titanic_clean, y='fare', color='lightcoral')
plt.title('Fare (Before Outlier Removal)')
plt.ylim(fare_min, fare_max)

# After outlier removal boxplots
plt.subplot(2, 2, 3)
sns.boxplot(data=titanic_final, y='age', color='skyblue')
plt.title('Age (After Outlier Removal)')
plt.ylim(age_min, age_max)

plt.subplot(2, 2, 4)
sns.boxplot(data=titanic_final, y='fare', color='lightcoral')
plt.title('Fare (After Outlier Removal)')
plt.ylim(fare_min, fare_max)

plt.tight_layout()
plt.show()

# %% cell 11
# Titanic age distribution by sex and survival status
plt.figure(figsize=(10, 6))
palette_survived = {0: '#FF9999', 1: '#99CC99'}  # keep colors explicit for No/Yes
sns.boxplot(data=titanic_final, x='sex', y='age', hue='survived', palette=palette_survived)
plt.title('Titanic Age Distribution by Sex and Survival Status')
plt.xlabel('Sex')
plt.ylabel('Age')
handles, labels = plt.gca().get_legend_handles_labels()
plt.legend(handles, ['No', 'Yes'], title='Survived')
plt.grid(alpha=0.2)
plt.show()
