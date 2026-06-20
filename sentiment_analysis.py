import os
import pandas as pd
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Download NLTK data
nltk.download('stopwords')

# Sample dataset
data = {
    "review": [
        "I loved this movie",
        "Amazing acting and story",
        "Best film ever",
        "Fantastic experience",
        "Great movie",
        "I hated this movie",
        "Terrible acting",
        "Worst film ever",
        "Very boring movie",
        "Not worth watching",
        "Excellent performance",
        "Superb direction",
        "Awful storyline",
        "Bad experience",
        "Highly recommended",
        "Disappointing movie"
    ],
    "sentiment": [
        "positive","positive","positive","positive","positive",
        "negative","negative","negative","negative","negative",
        "positive","positive","negative","negative","positive","negative"
    ]
}

df = pd.DataFrame(data)

# Stopwords removal
stop_words = set(stopwords.words('english'))

def preprocess(text):
    words = text.lower().split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df["review"] = df["review"].apply(preprocess)

# TF-IDF Vectorization (Bonus)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["review"])

y = df["sentiment"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42
)

# Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.2f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Negative', 'Positive'],
    yticklabels=['Negative', 'Positive']
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")
plt.close()

print("Confusion matrix saved in outputs folder.")

# Test prediction
sample_review = "This movie was amazing and wonderful"

processed = preprocess(sample_review)
sample_vector = vectorizer.transform([processed])

prediction = model.predict(sample_vector)

print(f"\nSample Review: {sample_review}")
print(f"Prediction: {prediction[0]}")