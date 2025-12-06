"""
Fake vs Real News Classification Project
----------------------------------------

This script:
  1. Loads Fake.csv and True.csv from ./data/
  2. Cleans and combines the data
  3. Performs EDA and saves plots to ./figures/
  4. Vectorizes text using TF-IDF
  5. Trains Multinomial Naive Bayes and Logistic Regression
  6. Evaluates models and saves result plots (confusion matrices, ROC, accuracy)

Make sure you have:
  - data/Fake.csv
  - data/True.csv
in the same directory structure.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_recall_fscore_support,
)

# -------------------------
# Helper: ensure folders
# -------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


# -------------------------
# 1. Load and Clean Data
# -------------------------

def load_and_clean_data():
    fake_path = DATA_DIR / "Fake.csv"
    true_path = DATA_DIR / "True.csv"

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # Add label: 0 = FAKE, 1 = REAL
    fake_df["label"] = 0
    true_df["label"] = 1

    # Combine
    df = pd.concat([fake_df, true_df], ignore_index=True)

    # Basic cleaning
    # Drop rows with missing text
    df = df.dropna(subset=["text"])

    # Remove duplicates based on text
    df = df.drop_duplicates(subset=["text"])

    # Reset index
    df = df.reset_index(drop=True)

    return df


# -------------------------
# 2. Exploratory Data Analysis (EDA)
# -------------------------

def plot_label_distribution(df):
    counts = df["label"].value_counts().sort_index()
    labels = ["FAKE (0)", "REAL (1)"]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, counts.values)
    plt.title("Label Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    outpath = FIG_DIR / "label_distribution.png"
    plt.savefig(outpath)
    plt.close()


def plot_word_count_hist(df):
    # compute word counts
    df["word_count"] = df["text"].astype(str).apply(lambda x: len(x.split()))
    fake = df[df["label"] == 0]["word_count"]
    real = df[df["label"] == 1]["word_count"]

    plt.figure(figsize=(8, 5))
    plt.hist(real, bins=60, alpha=0.6, label="REAL")
    plt.hist(fake, bins=60, alpha=0.6, label="FAKE")
    plt.title("Word Count Distribution (Real vs Fake News)")
    plt.xlabel("Word Count")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    outpath = FIG_DIR / "wordcount_hist.png"
    plt.savefig(outpath)
    plt.close()


def plot_subject_frequency(df):
    plt.figure(figsize=(10, 5))
    df["subject"].value_counts().plot(kind="bar")
    plt.title("Subject Frequency Distribution")
    plt.xlabel("Subject")
    plt.ylabel("Count")
    plt.tight_layout()
    outpath = FIG_DIR / "subject_frequency.png"
    plt.savefig(outpath)
    plt.close()


# -------------------------
# 3. Train/Test Split + TF-IDF
# -------------------------

def prepare_features(df):
    X = df["text"].astype(str)
    y = df["label"]

    # stratified split to keep label balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    return X_train_vec, X_test_vec, y_train, y_test, vectorizer


# -------------------------
# 4. Train Models
# -------------------------

def train_naive_bayes(X_train_vec, y_train):
    nb = MultinomialNB()
    nb.fit(X_train_vec, y_train)
    return nb


def train_logistic_regression(X_train_vec, y_train):
    lr = LogisticRegression(max_iter=2000)
    lr.fit(X_train_vec, y_train)
    return lr


# -------------------------
# 5. Evaluation & Plots
# -------------------------

def evaluate_model(model, X_test_vec, y_test, name):
    preds = model.predict(X_test_vec)
    probs = model.predict_proba(X_test_vec)[:, 1]

    acc = accuracy_score(y_test, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, average="binary", pos_label=1
    )

    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    return preds, probs, acc


def plot_confusion_matrix(y_test, preds, name, filename):
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    outpath = FIG_DIR / filename
    plt.savefig(outpath)
    plt.close()


def plot_roc_curves(y_test, nb_prob, lr_prob):
    fpr_nb, tpr_nb, _ = roc_curve(y_test, nb_prob)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_prob)

    auc_nb = auc(fpr_nb, tpr_nb)
    auc_lr = auc(fpr_lr, tpr_lr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr_nb, tpr_nb, label=f"Naive Bayes (AUC={auc_nb:.3f})")
    plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC={auc_lr:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    outpath = FIG_DIR / "roc_curves.png"
    plt.savefig(outpath)
    plt.close()


def plot_accuracy_comparison(acc_nb, acc_lr):
    plt.figure(figsize=(6, 5))
    plt.bar(["Naive Bayes", "Logistic Regression"], [acc_nb, acc_lr])
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    outpath = FIG_DIR / "accuracy_comparison.png"
    plt.savefig(outpath)
    plt.close()


def plot_top_tfidf_words(vectorizer, lr_model, top_n=20):
    feature_names = np.array(vectorizer.get_feature_names_out())
    weights = lr_model.coef_[0]

    # top REAL (positive weights)
    top_real_idx = np.argsort(weights)[-top_n:]
    top_real_words = feature_names[top_real_idx]
    top_real_values = weights[top_real_idx]

    # top FAKE (negative weights)
    top_fake_idx = np.argsort(weights)[:top_n]
    top_fake_words = feature_names[top_fake_idx]
    top_fake_values = weights[top_fake_idx]

    # REAL
    plt.figure(figsize=(8, 6))
    plt.barh(top_real_words, top_real_values)
    plt.title("Top TF-IDF Weighted Words Associated with REAL News")
    plt.xlabel("Weight")
    plt.tight_layout()
    outpath = FIG_DIR / "top_real_words.png"
    plt.savefig(outpath)
    plt.close()

    # FAKE
    plt.figure(figsize=(8, 6))
    plt.barh(top_fake_words, top_fake_values)
    plt.title("Top TF-IDF Weighted Words Associated with FAKE News")
    plt.xlabel("Weight (more negative = stronger fake association)")
    plt.tight_layout()
    outpath = FIG_DIR / "top_fake_words.png"
    plt.savefig(outpath)
    plt.close()


# -------------------------
# Main pipeline
# -------------------------

def main():
    print("Loading and cleaning data...")
    df = load_and_clean_data()

    print("Running exploratory data analysis (EDA)...")
    plot_label_distribution(df)
    plot_word_count_hist(df)
    plot_subject_frequency(df)

    print("Preparing features (TF-IDF)...")
    X_train_vec, X_test_vec, y_train, y_test, vectorizer = prepare_features(df)

    print("Training models...")
    nb_model = train_naive_bayes(X_train_vec, y_train)
    lr_model = train_logistic_regression(X_train_vec, y_train)

    print("Evaluating models...")
    nb_preds, nb_prob, acc_nb = evaluate_model(nb_model, X_test_vec, y_test, "Naive Bayes")
    lr_preds, lr_prob, acc_lr = evaluate_model(lr_model, X_test_vec, y_test, "Logistic Regression")

    print("Saving evaluation plots...")
    plot_confusion_matrix(y_test, nb_preds, "Naive Bayes", "nb_confusion.png")
    plot_confusion_matrix(y_test, lr_preds, "Logistic Regression", "lr_confusion.png")
    plot_roc_curves(y_test, nb_prob, lr_prob)
    plot_accuracy_comparison(acc_nb, acc_lr)
    plot_top_tfidf_words(vectorizer, lr_model)

    print("\nAll figures saved to ./figures/")
    print("Done.")


if __name__ == "__main__":
    main()
