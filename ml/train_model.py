import json
import pickle
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

base_dir = os.path.dirname(__file__)
dataset_path = os.path.join(base_dir, "dataset.json")

with open(dataset_path) as file:
    data = json.load(file)

patterns = []
tags = []
responses = {}

for intent in data["intents"]:
    responses[intent["tag"]] = intent["responses"]
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    stop_words="english",
    max_features=3000
)
X = vectorizer.fit_transform(patterns)
y = np.array(tags)

model = LinearSVC()
model.fit(X, y)

with open("intent_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("responses.pkl", "wb") as f:
    pickle.dump(responses, f)

print("Improved model trained successfully.")