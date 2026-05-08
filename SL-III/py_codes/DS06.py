# Auto-generated from DS06.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 6 </h1>
# </center>

# %% [markdown] cell 2
# ## Problem Statement:
# 1. Implement Simple Naïve Bayes classification algorithm using Python on iris.csv dataset.
# 2. Compute Confusion matrix to find TP, FP, TN, FN, Accuracy, Error rate, Precision, Recall on the given dataset.

# %% [markdown] cell 3
# ## Implementation:

# %% cell 4
# import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, multilabel_confusion_matrix

# %% cell 5
df = pd.read_csv("datasets\Iris.csv")

# Drop Id column if present
if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

print(df.head())
df = df.dropna()

# %% cell 6
# Feature & Target Separation
X = df[['SepalLengthCm','SepalWidthCm','PetalLengthCm','PetalWidthCm']]
y = df['Species']

# %% cell 7
# encoding target veriables
le = LabelEncoder()
y = le.fit_transform(y)

print("Class Mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# %% cell 8
# scale input
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# %% cell 9
# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# %% cell 10
# Apply naive bayes
model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# %% cell 11
# confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# %% cell 12
# plot heatmap
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# %% cell 13
# TP, FP, TN, FN Calculation
mcm = multilabel_confusion_matrix(y_test, y_pred)

for i, label in enumerate(le.classes_):
    tn, fp, fn, tp = mcm[i].ravel()
    print(f"\nClass: {label}")
    print("TP:", tp, "FP:", fp, "FN:", fn, "TN:", tn)

# %% cell 14
# performance matrix
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')

print("\nAccuracy:", accuracy)
print("Error Rate:", error_rate)
print("Precision:", precision)
print("Recall:", recall)
