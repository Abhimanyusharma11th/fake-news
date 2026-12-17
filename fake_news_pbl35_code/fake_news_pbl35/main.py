"""
Fake News Detection (PBL 35)

Loads the Kaggle Fake News dataset (Fake.csv and True.csv), preprocesses the text,
builds Bag-of-Words and TF-IDF features, trains Naive Bayes, Logistic Regression and
Random Forest classifiers, and compares them using accuracy, precision, recall,
F1-score and confusion matrices.

Usage:
    python main.py                      # uses ./data and writes to ./results
    python main.py --sample-size 5000   # quick run on a random subset
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")  # save plots without opening windows
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402

from src.preprocess import clean_text  # noqa: E402

RANDOM_STATE = 42
MAX_FEATURES = 50000
NGRAM_RANGE = (1, 2)


def load_data(data_dir: str) -> pd.DataFrame:
    """Read Fake.csv (label 1) and True.csv (label 0) and combine them."""
    fake = pd.read_csv(os.path.join(data_dir, "Fake.csv"))
    real = pd.read_csv(os.path.join(data_dir, "True.csv"))
    fake["label"] = 1
    real["label"] = 0

    df = pd.concat([fake, real], ignore_index=True)
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df = df.drop_duplicates(subset=["title", "text"])
    df["content"] = df["title"] + " " + df["text"]
    return df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def build_features(kind: str):
    """Return an unfitted vectorizer for 'bow' (Bag-of-Words) or 'tfidf'."""
    if kind == "bow":
        return CountVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE)
    return TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE)


def get_models():
    return {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
        ),
    }


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def save_confusion_matrix(y_true, y_pred, title: str, path: str) -> None:
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Real", "Fake"], cmap="Blues"
    )
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fake news detection with NLP models")
    parser.add_argument("--data-dir", default="data", help="folder containing Fake.csv and True.csv")
    parser.add_argument("--out-dir", default="results", help="folder for tables and plots")
    parser.add_argument("--sample-size", type=int, default=None, help="use a random subset for quick runs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading data...")
    df = load_data(args.data_dir)
    if args.sample_size:
        df = df.sample(n=min(args.sample_size, len(df)), random_state=RANDOM_STATE)
    print(f"Articles: {len(df)} | Fake: {(df['label'] == 1).sum()} | Real: {(df['label'] == 0).sum()}")

    print("Preprocessing text...")
    df["clean"] = df["content"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=RANDOM_STATE
    )

    rows = []
    for feat_kind, feat_name in [("bow", "Bag-of-Words"), ("tfidf", "TF-IDF")]:
        vectorizer = build_features(feat_kind)
        Xtr = vectorizer.fit_transform(X_train)
        Xte = vectorizer.transform(X_test)

        for model_name, model in get_models().items():
            print(f"Training {model_name} on {feat_name}...")
            model.fit(Xtr, y_train)
            pred = model.predict(Xte)
            scores = evaluate(y_test, pred)
            rows.append({"features": feat_name, "model": model_name, **scores})

            safe = f"{feat_kind}_{model_name.lower().replace(' ', '_')}"
            save_confusion_matrix(
                y_test, pred, f"{model_name} ({feat_name})",
                os.path.join(args.out_dir, f"confusion_{safe}.png"),
            )

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out_dir, "model_comparison.csv"), index=False)

    print("\nModel comparison (test set):")
    print(results.round(4).to_string(index=False))

    best = results.sort_values("f1", ascending=False).iloc[0]
    print(
        f"\nBest model: {best['model']} with {best['features']} features "
        f"(F1 = {best['f1']:.4f}, accuracy = {best['accuracy']:.4f})"
    )
    print(f"Tables and plots saved to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
