# Auto-generated from DS05.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 5 </h1>
# </center>

# %% [markdown] cell 2
# ## Title:
# Data Analytics II

# %% [markdown] cell 3
# ## Problem Statement
# 1. Implement logistic regression using Python/R to perform classification on Social_Network_Ads.csv
# dataset.
# 2. Compute Confusion matrix to find TP, FP, TN, FN, Accuracy, Error rate, Precision, Recall on the given
# dataset.

# %% cell 4
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# %% cell 5
# Load dataset
df = pd.read_csv("datasets\Social_Network_Ads.csv")

# %% cell 6
# Basic info
print("Shape:", df.shape)
print("\nColumns:\n", df.columns)
print("\nData Types:\n", df.dtypes)

# %% cell 7
# insert missing values for demonstration

numeric_cols = ["Age", "EstimatedSalary"]

for col in numeric_cols:
    df.loc[df.sample(frac=0.05, random_state=42).index, col] = np.nan

print("\nMissing Values After Injection:\n", df.isnull().sum())

# %% cell 8
# Summary statistics
print("\nStatistical Summary:\n", df.describe())
print("\nGender Distribution:\n", df["Gender"].value_counts())
print("\nTarget Distribution:\n", df["Purchased"].value_counts())

# %% cell 9
# Histograms
df.hist(figsize=(10, 6))
plt.tight_layout()
plt.show()

# %% cell 10
# Correlation matrix
corr = df.corr(numeric_only=True)

plt.figure()
plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar()
plt.title("Correlation Matrix")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.show()

# %% cell 11
# Outlier Detection and Removal using IQR method
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)].index
    return outliers


# Detect outliers in numeric columns
outlier_indices = set()
for col in ['Age', 'EstimatedSalary']:
    outliers = detect_outliers_iqr(df, col)
    outlier_indices.update(outliers)

print(f"Number of outliers detected: {len(outlier_indices)}")

# Visualize outliers with boxplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
df.boxplot(column='Age', ax=axes[0])
axes[0].set_title('Boxplot of Age (with outliers)')
df.boxplot(column='EstimatedSalary', ax=axes[1])
axes[1].set_title('Boxplot of EstimatedSalary (with outliers)')
plt.tight_layout()
plt.show()

# %% cell 12
df.describe()

# %% cell 13
# Remove outliers
df_clean = df.drop(outlier_indices)
print(f"Original dataset shape: {df.shape}")
print(f"Cleaned dataset shape: {df_clean.shape}")
print(f"Removed {len(outlier_indices)} outliers")

# %% cell 14
# Features and target
X = df_clean[["Age", "EstimatedSalary"]]  # Only numeric features
y = df_clean["Purchased"]

# %% cell 15
# Handle missing values (mean imputation)
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# %% cell 16
# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# %% cell 17
#Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nPreprocessing Completed Successfully!")

# %% cell 18
# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# %% cell 19
# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Extract values
TN, FP, FN, TP = cm.ravel()

print("\nTP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)

# %% cell 20
# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
error_rate = 1 - accuracy

print("\nAccuracy:", accuracy)
print("Error Rate:", error_rate)
print("Precision:", precision)
print("Recall:", recall)
