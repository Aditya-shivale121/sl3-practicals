# Auto-generated from DS04.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 4 </h1>
# </center>

# %% [markdown] cell 2
# ## Title:
# Data Analytics I

# %% [markdown] cell 3
# ## Problem Statement:
# Create a Linear Regression Model using Python/R to predict home prices using Boston Housing Dataset
# (https://www.kaggle.com/c/boston-housing). The Boston Housing dataset contains information about various
# houses in Boston through different parameters. There are 506 samples and 14 feature variables in this dataset.

# %% [markdown] cell 4
# ## Implementation:

# %% cell 5
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# %% cell 6
# Load dataset
housing_df = pd.read_csv("datasets\housing.csv", skipinitialspace=True)

# Rename target column MEDV to PRICE
housing_df.rename(columns={'MEDV': 'PRICE'}, inplace=True)

# %% cell 7
housing_df.head()

# %% cell 8
# Check basic info
print("Shape and Size: ", housing_df.shape, housing_df.size)
print("\nColumns:\n", housing_df.columns)
print("\nSummary:\n", housing_df.describe())

# %% cell 9
# introduce missing values for demonstration
housing_df.loc[housing_df.sample(frac=0.05, random_state=42).index, 'RM'] = np.nan

# Check missing values
print("\nMissing Values before imputation:\n", housing_df.isnull().sum())

# Fill missing values with column mean
housing_df.fillna(housing_df.mean(), inplace=True)

# Verify no missing values remain
print("\nMissing Values after imputation:\n", housing_df.isnull().sum())

# %% cell 10
housing_df.head()

# %% cell 11
# Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(housing_df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# %% cell 12
# Outlier Detection and Removal using IQR method
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers, lower_bound, upper_bound

# %% cell 13
# Detect outliers in the PRICE column
outliers_price, lower_bound, upper_bound = detect_outliers_iqr(housing_df, 'PRICE')
print("Number of outliers in PRICE:", len(outliers_price))
print("Outliers in PRICE:")
print(outliers_price.head())  # Show first few outliers
print(f"Lower bound: {lower_bound}, Upper bound: {upper_bound}")

# %% cell 14
# Visualize outliers using boxplot
housing_df.boxplot(column='PRICE')
plt.title('Boxplot of PRICE to visualize outliers')
plt.show()

# %% cell 15
# Feature & Target split
X = housing_df.drop("PRICE", axis=1)
y = housing_df["PRICE"]

# Splitting data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=10
)

# Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Training
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# %% cell 16
# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n==============================")
print("Model Performance")
print("==============================")
print("RMSE:", rmse)
print("R2 Score:", round(r2, 2))

# %% cell 17
# Remove outliers
housing_df_clean = housing_df[(housing_df['PRICE'] >= lower_bound) & (housing_df['PRICE'] <= upper_bound)]
print("Original dataset shape:", housing_df.shape)
print("Cleaned dataset shape:", housing_df_clean.shape)
print("Removed", len(housing_df) - len(housing_df_clean), "outliers")

# %% cell 18
# Update variables for cleaned data
X_clean = housing_df_clean.drop("PRICE", axis=1)
y_clean = housing_df_clean["PRICE"]

# Split cleaned data
X_train_clean, X_test_clean, y_train_clean, y_test_clean = train_test_split(
    X_clean, y_clean, test_size=0.2, random_state=10
)

# Scale cleaned data
scaler = StandardScaler()
X_train_clean_scaled = scaler.fit_transform(X_train_clean)
X_test_clean_scaled = scaler.transform(X_test_clean)

# Retrain model on cleaned data
model_clean = LinearRegression()
model_clean.fit(X_train_clean_scaled, y_train_clean)

# Predictions on cleaned data
y_pred_clean = model_clean.predict(X_test_clean_scaled)

# %% cell 19
# Evaluation on cleaned data
rmse_clean = np.sqrt(mean_squared_error(y_test_clean, y_pred_clean))
r2_clean = r2_score(y_test_clean, y_pred_clean)

print("\n==============================")
print("Model Performance on Cleaned Data")
print("==============================")
print("RMSE:", rmse_clean)
print("R2 Score:", round(r2_clean, 2))

# %% cell 20
# Compare with original
print("\n==============================")
print("Comparison")
print("==============================")
print("Original RMSE:", rmse, "Cleaned RMSE:", rmse_clean)
print("Original R2:", round(r2, 2), "Cleaned R2:", round(r2_clean, 2))

# %% cell 21
# Visualize
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
plt.show()

# %% cell 22
# Visualize
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.plot([min(y_test), max(y_test_clean)], [min(y_test_clean), max(y_test_clean)], 'r--')
plt.show()
