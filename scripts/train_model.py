"""Train, evaluate, visualize, and persist CareerAI ML models.

Models trained on dataset/resume_dataset.csv using a leak-free stratified split:
  - TF-IDF Vectorizer (fit strictly on training split)
  - Benchmark comparison of:
      1. Logistic Regression (class_weight='balanced')
      2. Linear SVM / CalibratedClassifierCV
      3. Multinomial Naive Bayes
      4. Random Forest Classifier (class_weight='balanced')
  - Best model selected by weighted F1-score on the held-out test set.

Also fits and persists a separate TF-IDF vectorizer for dataset/jobs.csv.
Saves:
  - models/resume_classifier.pkl
  - models/tfidf_vectorizer.pkl
  - models/job_tfidf_vectorizer.pkl
  - models/model_metrics.json
  - static/images/confusion_matrix.png
  - static/images/model_comparison.png
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config
from modules.text_preprocessing import normalize_for_ml

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    n = len(labels)
    fig_size = max(8, min(16, int(n * 0.65)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap="PuBu")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=labels,
        yticklabels=labels,
        title="CareerAI Resume Classifier — Confusion Matrix (Test Set)",
        ylabel="Actual Category",
        xlabel="Predicted Category",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    if n <= 25:
        for i in range(n):
            for j in range(n):
                val = cm[i, j]
                if val > 0:
                    ax.text(
                        j,
                        i,
                        format(val, "d"),
                        ha="center",
                        va="center",
                        fontsize=7 if n > 14 else 9,
                        color="white" if val > thresh else "#1e293b",
                    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_model_comparison(comparison: list[dict[str, Any]], out_path: Path) -> None:
    names = [m["model_name"] for m in comparison]
    accuracy = [m["accuracy"] * 100 for m in comparison]
    f1_weighted = [m["f1_weighted"] * 100 for m in comparison]
    precision = [m["precision_weighted"] * 100 for m in comparison]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
    b1 = ax.bar(x - width, accuracy, width, label="Accuracy (%)", color="#6366f1")
    b2 = ax.bar(x, precision, width, label="Precision (%)", color="#8b5cf6")
    b3 = ax.bar(x + width, f1_weighted, width, label="F1-Score (%)", color="#3b82f6")

    ax.set_ylabel("Score (%)")
    ax.set_title("Model Benchmark Comparison on Held-Out Test Split")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def train_job_vectorizer() -> int:
    jobs_path = Path(Config.JOBS_DATASET_PATH)
    if not jobs_path.exists():
        logger.warning("jobs.csv not found; skipping job TF-IDF vectorizer fitting.")
        return 0

    df_jobs = pd.read_csv(jobs_path).fillna("")
    docs = [
        normalize_for_ml(
            f"{r.get('title', '')} {r.get('title', '')} {r.get('category', '')} "
            f"{r.get('required_skills', '')} {r.get('required_skills', '')} {r.get('description', '')}"
        )
        for _, r in df_jobs.iterrows()
    ]
    vec = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
    )
    vec.fit(docs)
    Path(Config.JOB_VECTORIZER_PATH).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, Config.JOB_VECTORIZER_PATH)
    logger.info("Saved job TF-IDF vectorizer (%d terms) to %s", len(vec.vocabulary_), Config.JOB_VECTORIZER_PATH)
    return len(vec.vocabulary_)


def main() -> None:
    resume_path = Path(Config.RESUME_DATASET_PATH)
    if not resume_path.exists():
        logger.error("Resume dataset missing at %s. Run scripts/prepare_dataset.py first.", resume_path)
        sys.exit(1)

    df = pd.read_csv(resume_path)
    logger.info("Loaded %s | rows=%d | cols=%s", resume_path.name, len(df), list(df.columns))
    df = df.dropna(subset=["resume_text", "category"]).drop_duplicates(subset=["resume_text"]).copy()

    # Ensure every class has enough samples for stratified split
    counts = df["category"].value_counts()
    valid_classes = counts[counts >= 5].index
    df = df[df["category"].isin(valid_classes)].reset_index(drop=True)

    logger.info("Preprocessing %d resumes with NLP pipeline (cleaning, stopwords, lemmatization)...", len(df))
    df["cleaned_text"] = df["resume_text"].astype(str).apply(lambda s: normalize_for_ml(s, use_spacy=False))
    df = df[df["cleaned_text"].str.len() >= 20].reset_index(drop=True)

    X_raw = df["cleaned_text"]
    y = df["category"].astype(str)

    # Leak-free stratified split BEFORE fitting TF-IDF vectorizer
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    logger.info("Train size: %d | Test size: %d | Classes: %d", len(X_train_text), len(X_test_text), y.nunique())

    vectorizer = TfidfVectorizer(
        max_features=12000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.90,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=2.0,
            random_state=42,
        ),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", C=1.0, random_state=42),
            cv=3,
        ),
        "Multinomial NB": MultinomialNB(alpha=0.5),
    }

    comparison: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, clf in candidates.items():
        logger.info("Training %s...", name)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec_w = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec_w = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_m = f1_score(y_test, y_pred, average="macro", zero_division=0)

        comparison.append({
            "model_name": name,
            "accuracy": round(float(acc), 4),
            "precision_weighted": round(float(prec_w), 4),
            "recall_weighted": round(float(rec_w), 4),
            "f1_weighted": round(float(f1_w), 4),
            "f1_macro": round(float(f1_m), 4),
        })
        trained_models[name] = clf
        predictions[name] = y_pred
        logger.info(
            "  %s -> Acc: %.2f%% | Precision: %.2f%% | Recall: %.2f%% | F1(w): %.2f%%",
            name, acc * 100, prec_w * 100, rec_w * 100, f1_w * 100,
        )

    # Select best model strictly by measured held-out weighted F1-score
    comparison.sort(key=lambda m: (m["f1_weighted"], m["accuracy"]), reverse=True)
    best_entry = comparison[0]
    best_name = best_entry["model_name"]
    best_model = trained_models[best_name]
    best_pred = predictions[best_name]

    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, best_pred, labels=labels)
    report_dict = classification_report(y_test, best_pred, labels=labels, output_dict=True, zero_division=0)

    # Persist artifacts
    Path(Config.MODELS_DIR).mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, Config.CLASSIFIER_MODEL_PATH)
    joblib.dump(vectorizer, Config.VECTORIZER_MODEL_PATH)

    job_vocab_size = train_job_vectorizer()

    # Save real matplotlib visualizations
    cm_path = Path(Config.STATIC_IMAGES_DIR) / "confusion_matrix.png"
    cmp_path = Path(Config.STATIC_IMAGES_DIR) / "model_comparison.png"
    _plot_confusion_matrix(cm, labels, cm_path)
    _plot_model_comparison(comparison, cmp_path)

    metrics_payload = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model_name": best_name,
        "dataset_rows_used": int(len(df)),
        "train_samples": int(len(X_train_text)),
        "test_samples": int(len(X_test_text)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "job_vocabulary_size": int(job_vocab_size),
        "num_classes": int(len(labels)),
        "classes": labels,
        "accuracy": best_entry["accuracy"],
        "precision_weighted": best_entry["precision_weighted"],
        "recall_weighted": best_entry["recall_weighted"],
        "f1_weighted": best_entry["f1_weighted"],
        "f1_macro": best_entry["f1_macro"],
        "model_comparison": comparison,
        "per_class_report": {
            lbl: {
                "precision": round(float(report_dict[lbl]["precision"]), 4),
                "recall": round(float(report_dict[lbl]["recall"]), 4),
                "f1_score": round(float(report_dict[lbl]["f1-score"]), 4),
                "support": int(report_dict[lbl]["support"]),
            }
            for lbl in labels
            if lbl in report_dict
        },
        "confusion_matrix": cm.tolist(),
        "plots": {
            "confusion_matrix": "images/confusion_matrix.png",
            "model_comparison": "images/model_comparison.png",
        },
        "methodology": (
            "Stratified 80/20 train/test split performed prior to fitting TfidfVectorizer "
            "to prevent data leakage. Best model selected solely on held-out weighted F1-score."
        ),
    }

    Path(Config.MODEL_METRICS_PATH).write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("=== Selected Best Model: %s (Acc=%.2f%%, F1=%.2f%%) ===", best_name, best_entry["accuracy"] * 100, best_entry["f1_weighted"] * 100)
    logger.info("Saved model metrics to %s", Config.MODEL_METRICS_PATH)


if __name__ == "__main__":
    main()
