import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Load data
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real])
data = data.sample(frac=1).reset_index(drop=True)

# Combine title + text for stronger signal
data["content"] = data["title"] + " " + data["text"]
data = data[["content", "label"]]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    data["content"], data["label"], test_size=0.2, random_state=42
)

# Vectorize with unigrams + bigrams
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train a Passive Aggressive Classifier (often stronger for text)
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train_vec, y_train)

# Evaluate
predictions = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions)

print(f"Model accuracy: {accuracy * 100:.2f}%")
print("\nConfusion Matrix:")
print(cm)

# Save model + vectorizer
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("\nModel saved successfully!")