# Auto-generated from DS08.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 8 </h1>
# </center>

# %% [markdown] cell 2
# ## Problem Statement:
# 1. Use the inbuilt dataset 'titanic'. The dataset contains 891 rows and contains information about the passengers who boarded the unfortunate Titanic ship. Use the Seaborn library to see if we can find any patterns in the data.
# 2. Write a code to check how the price of the ticket (column name: 'fare') for each passenger is distributed by plotting a histogram.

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
# EDA
print("Shape:", titanic.shape)
print("\nInfo:")
titanic.info()

print("\nSummary Statistics:")
print(titanic.describe())

print("\nNull Values:")
print(titanic.isnull().sum())

# %% cell 7
print('\nSurvival distribution:')
print(titanic['survived'].value_counts())
print('\nClass distribution:')
print(titanic['pclass'].value_counts())
print('\nSex distribution:')
print(titanic['sex'].value_counts())

# %% cell 8
# Remove null values
titanic_clean = titanic.dropna(subset=['survived', 'age', 'fare', 'embarked', 'embark_town']).reset_index(drop=True)
print('Shape after cleanup:', titanic_clean.shape)
print('Null counts after cleanup (key columns):\n', titanic_clean[['survived', 'age', 'fare']].isnull().sum(), sep="")

# %% cell 9
titanic_clean.isnull().sum()

# %% cell 10
# Visualizations: distributions and relationships
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
sns.countplot(data=titanic_clean, x='survived', palette='Set2')
plt.title('Survival Distribution')
plt.xlabel('Survived (0=No, 1=Yes)')

plt.subplot(1, 3, 2)
sns.countplot(data=titanic_clean, x='pclass', palette='Set2')
plt.title('Passenger Class Distribution')
plt.xlabel('Class')

plt.subplot(1, 3, 3)
sns.countplot(data=titanic_clean, x='sex', palette='Set2')
plt.title('Sex Distribution')
plt.xlabel('Sex')

plt.tight_layout()
plt.show()

# %% cell 11
# Age and Fare distributions
print('Shape before outlier cleanup:', titanic_clean.shape)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.hist(titanic_clean['age'], bins=30, edgecolor='black', color='skyblue')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
plt.hist(titanic_clean['fare'], bins=30, edgecolor='black', color='lightcoral')
plt.title('Fare Distribution')
plt.xlabel('Fare ($)')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# %% cell 12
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

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.hist(titanic_final['age'], bins=30, edgecolor='black', color='skyblue')
plt.title('Age Distribution after Outlier Removal')
plt.xlabel('Age')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
plt.hist(titanic_final['fare'], bins=30, edgecolor='black', color='lightcoral')
plt.title('Fare Distribution after Outlier Removal')
plt.xlabel('Fare ($)')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# %% cell 13
# Category checks and conversion to numeric
le_sex = LabelEncoder()
titanic_final['sex_num'] = le_sex.fit_transform(titanic_final['sex'])
print('Sex mapping:', dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_))))

le_class = LabelEncoder()
titanic_final['class_num'] = le_class.fit_transform(titanic_final['pclass'].astype(str))
print('Class mapping:', dict(zip(le_class.classes_, le_class.transform(le_class.classes_))))

titanic_final.head()

# %% cell 14
# Task 1: find patterns in the data using Seaborn
print('TASK 1: Finding patterns in Titanic data')

# Survival by Sex
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.countplot(data=titanic_final, x='sex', hue='survived', palette='husl')
plt.title('Survival by Sex')
plt.xlabel('Sex')
plt.ylabel('Count')

# Survival by Class
plt.subplot(1, 2, 2)
sns.countplot(data=titanic_final, x='pclass', hue='survived', palette='husl')
plt.title('Survival by Passenger Class')
plt.xlabel('Class')
plt.ylabel('Count')

plt.tight_layout()
plt.show()

# Survival rate by Sex and Class
print('\nSurvival Rate by Sex:')
print(titanic_final.groupby('sex')['survived'].agg(['sum', 'count', 'mean']))

print('\nSurvival Rate by Class:')
print(titanic_final.groupby('pclass')['survived'].agg(['sum', 'count', 'mean']))

# %% cell 15
# Age vs Survival
sns.boxplot(x='survived', y='age', data=titanic_clean)
plt.title("Age Distribution by Survival")
plt.show()

# %% cell 16
# Fare vs Survival
sns.boxplot(x='survived', y='fare', data=titanic_clean)
plt.title("Fare Distribution by Survival")
plt.show()

# %% cell 17
# correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(titanic_clean.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# %% cell 18
# Task 2: Fare distribution histogram
plt.figure(figsize=(8,5))

plt.hist(titanic_clean['fare'], bins=30, edgecolor='black')

plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")

plt.show()

# %% cell 19
sns.histplot(data=titanic_clean, x='fare', hue='survived', bins=30)
plt.title("Fare Distribution by Survival")
plt.show()
