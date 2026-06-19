# train.py

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score



df = pd.read_csv("data/IMDB Dataset.csv")

X = df["review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LogisticRegression())
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

import os

print("Accuracy:", accuracy_score(y_test, predictions))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sentiment_model.pkl")

print("Model saved successfully!")

