# Auto-generated from DS07.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 7 </h1>
# </center>

# %% [markdown] cell 2
# ## Problem Statement:
# 1. Extract Sample document and apply following document preprocessing methods: Tokenization, POS Tagging, stop words removal, Stemming and Lemmatization.
# 2. Create representation of documents by calculating Term Frequency and Inverse DocumentFrequency.

# %% [markdown] cell 3
# ## Implementation:

# %% cell 4
# import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

from sklearn.feature_extraction.text import TfidfVectorizer

# %% cell 5
# Download NLTK Data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# %% cell 6
# Create Sample Dataset
documents = [
    "Natural language processing is a field of artificial intelligence.",
    "Machine learning improves automatically through experience.",
    "Data science extracts knowledge from data.",
    "Artificial intelligence simulates human intelligence.",
    "Text mining extracts useful information from text."
]

df = pd.DataFrame({'Document': documents})
df.head()

# %% cell 7
# Exploratory Data Analysis (
print("Shape:", df.shape)
print("\nSample Data:")
print(df.head())

# %% cell 8
df['Text_Length'] = df['Document'].apply(len)
df['Word_Count'] = df['Document'].apply(lambda x: len(x.split()))

print("\nStatistics:")
print(df[['Text_Length','Word_Count']].describe())

# %% cell 9
# Visualization
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.hist(df['Text_Length'])
plt.title("Text Length Distribution")

plt.subplot(1,2,2)
plt.hist(df['Word_Count'])
plt.title("Word Count Distribution")

plt.show()

# %% cell 10
# Text Preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

df['Clean_Text'] = df['Document'].apply(clean_text)

# %% cell 11
text = "Natural language processing is interesting"

# Step 1: Tokenization
tokens = word_tokenize(text)

# Step 2: Stopword Removal
stop_words = set(stopwords.words('english'))
filtered_tokens = [word for word in tokens if word.lower() not in stop_words]

print("Filtered Tokens:", filtered_tokens)

# Step 3: Stemming
stemmer = PorterStemmer()
stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]

print("Stemmed Tokens:", stemmed_tokens)

# Step 4: Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]

print("Lemmatized Tokens:", lemmatized_tokens)

# %% cell 12
# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

df['cleaned_text'] = df['Document'].apply(clean_text)

# Define df_clean
df_clean = df.copy()

print(df_clean.head())
