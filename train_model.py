"""
Spam Detection Model Training
------------------------------
Loads the SMS Spam Collection dataset, cleans/preprocesses the text,
extracts TF-IDF features, trains several classifiers, evaluates them,
and saves the best-performing pipeline (vectorizer + model) to disk
for use in the Streamlit app.
"""

import re
import string
import pickle

import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ---------------------------------------------------------------------------
# 1. Setup: download NLTK resources (only needed once)
# ---------------------------------------------------------------------------
nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()

DATA_PATH = "/mnt/user-data/uploads/spam.csv"


# ---------------------------------------------------------------------------
# 2. Text preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers, remove stopwords, and stem."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
    text = re.sub(r"\S+@\S+", " ", text)                  # emails
    text = re.sub(r"\d+", " ", text)                       # numbers
    text = text.translate(str.maketrans("", "", string.punctuation))  # punctuation
    tokens = text.split()
    tokens = [STEMMER.stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    # Keep only the relevant columns, handle either naming convention
    cols = {c.lower(): c for c in df.columns}
    label_col = cols.get("category") or cols.get("v1")
    text_col = cols.get("message") or cols.get("v2")
    df = df[[label_col, text_col]].rename(columns={label_col: "label", text_col: "message"})
    df = df.dropna(subset=["label", "message"]).drop_duplicates()
    df["label"] = df["label"].str.lower().map({"ham": 0, "spam": 1})
    return df


# ---------------------------------------------------------------------------
# 3. Main pipeline
# ---------------------------------------------------------------------------
def main():
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"Dataset shape after cleaning: {df.shape}")
    print(df["label"].value_counts().rename({0: "ham", 1: "spam"}))

    print("\nPreprocessing text (stopword removal + stemming)...")
    df["clean_message"] = df["message"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("\nExtracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(),
    }

    results = []
    best_model = None
    best_model_name = None
    best_f1 = -1

    print("\nTraining and evaluating models...\n")
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        preds = model.predict(X_test_tfidf)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        results.append(
            {"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-score": f1}
        )

        print(f"--- {name} ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print(classification_report(y_test, preds, target_names=["ham", "spam"]))
        print()

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name

    results_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
    print("Summary of all models:")
    print(results_df.to_string(index=False))

    print(f"\nBest model: {best_model_name} (F1-score: {best_f1:.4f})")

    # Confusion matrix for the best model
    best_preds = best_model.predict(X_test_tfidf)
    cm = confusion_matrix(y_test, best_preds)
    print("\nConfusion matrix (rows=actual, cols=predicted) [ham, spam]:")
    print(cm)

    # Save vectorizer, model, and metadata for the Streamlit app
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open("model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("model_info.pkl", "wb") as f:
        pickle.dump(
            {
                "model_name": best_model_name,
                "metrics": results_df.to_dict(orient="records"),
                "confusion_matrix": cm.tolist(),
            },
            f,
        )

    print("\nSaved vectorizer.pkl, model.pkl, and model_info.pkl")


if __name__ == "__main__":
    main()
