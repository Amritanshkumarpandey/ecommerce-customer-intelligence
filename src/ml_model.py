"""Scikit-learn TF-IDF sentiment classification baseline and comparison with Phase 4 HF model."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SENTIMENT_CLASSES = ["negative", "neutral", "positive"]


def score_to_proxy_sentiment(score: float | int) -> str:
    """Map 1-5 customer review stars to rating-derived proxy sentiment labels.

    IMPORTANT LIMITATION:
    These are proxy labels derived from star ratings (1-2: negative, 3: neutral,
    4-5: positive), NOT independent human-annotated text sentiment labels.
    """
    if pd.isna(score):
        raise ValueError("review_score cannot be NaN when generating proxy labels.")
    val = int(score)
    if val <= 2:
        return "negative"
    if val == 3:
        return "neutral"
    return "positive"


def clean_text_for_ml(text: Any) -> str:
    """Normalize review text while preserving Portuguese accents and negation words."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def prepare_ml_dataset(
    reviews_path: Path | str = Path("data/processed/reviews_clean.parquet"),
) -> pd.DataFrame:
    """Load cleaned reviews, filter missing/empty texts, and attach proxy labels."""
    path = Path(reviews_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned reviews not found at {path}. Run Phase 2 (`python -m src.data_processing`) first."
        )

    df = pd.read_parquet(path)
    df = df.dropna(subset=["review_score", "full_review_text"]).copy()
    df["clean_text"] = df["full_review_text"].apply(clean_text_for_ml)
    df = df[df["clean_text"].str.len() > 0].copy()
    df["proxy_sentiment"] = df["review_score"].apply(score_to_proxy_sentiment)
    return df.reset_index(drop=True)


def build_candidate_pipelines(
    max_features: int = 20000,
    ngram_range: tuple[int, int] = (1, 2),
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Build Scikit-learn TF-IDF + classifier pipelines to prevent data leakage."""
    tfidf_params = {
        "max_features": max_features,
        "ngram_range": ngram_range,
        "min_df": 3,
        "sublinear_tf": True,
    }
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "multinomial_nb": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                ("clf", MultinomialNB(alpha=1.0)),
            ]
        ),
        "linear_svc": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                (
                    "clf",
                    LinearSVC(
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def evaluate_predictions(
    y_true: pd.Series | list[str],
    y_pred: np.ndarray | list[str],
    labels: list[str] = SENTIMENT_CLASSES,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted precision, recall, F1, confusion matrix, and report."""
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "labels": labels,
        "confusion_matrix": cm,
        "classification_report": report_dict,
    }


def compare_with_huggingface(
    best_pipeline: Pipeline,
    hf_path: Path | str = Path("data/processed/reviews_sentiment.parquet"),
) -> dict[str, Any] | None:
    """Compare Scikit-learn predictions against Phase 4 Hugging Face predictions.

    Note: Proxy-label metrics on this subset reflect agreement with star ratings,
    not independent human sentiment ground truth.
    """
    path = Path(hf_path)
    if not path.exists():
        return None

    hf_df = pd.read_parquet(path)
    hf_df = hf_df[hf_df["sentiment_label"] != "no_text"].copy()
    if hf_df.empty:
        return None

    hf_df["clean_text"] = hf_df["full_review_text"].apply(clean_text_for_ml)
    hf_df["proxy_sentiment"] = hf_df["review_score"].apply(score_to_proxy_sentiment)

    t0 = time.perf_counter()
    sk_preds = best_pipeline.predict(hf_df["clean_text"])
    sk_runtime_sec = round(time.perf_counter() - t0, 4)

    hf_preds = hf_df["sentiment_label"].tolist()
    agreement = float(np.mean(np.array(sk_preds) == np.array(hf_preds)))

    sk_vs_proxy = evaluate_predictions(hf_df["proxy_sentiment"], sk_preds)
    hf_vs_proxy = evaluate_predictions(hf_df["proxy_sentiment"], hf_preds)

    return {
        "sample_size": int(len(hf_df)),
        "model_agreement_pct": round(agreement * 100.0, 2),
        "sklearn_inference_seconds": sk_runtime_sec,
        "sklearn_vs_proxy_labels": {
            "accuracy": sk_vs_proxy["accuracy"],
            "macro_f1": sk_vs_proxy["macro_f1"],
        },
        "huggingface_vs_proxy_labels": {
            "accuracy": hf_vs_proxy["accuracy"],
            "macro_f1": hf_vs_proxy["macro_f1"],
        },
        "caveat": (
            "Proxy labels come from 1-5 star ratings. Scikit-learn was trained on Olist "
            "proxy labels, whereas Hugging Face was not; independent human annotation is "
            "required to measure true text-sentiment accuracy."
        ),
    }


def save_ml_artifacts(
    best_pipeline: Pipeline,
    report: dict[str, Any],
    models_dir: Path | str = Path("models"),
) -> dict[str, Path]:
    """Persist trained pipeline, standalone TF-IDF vectorizer, and evaluation JSON."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = out_dir / "sentiment_ml_pipeline.joblib"
    vectorizer_path = out_dir / "tfidf_vectorizer.joblib"
    report_path = out_dir / "ml_evaluation_report.json"

    joblib.dump(best_pipeline, pipeline_path)
    joblib.dump(best_pipeline.named_steps["tfidf"], vectorizer_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return {
        "pipeline_path": pipeline_path,
        "vectorizer_path": vectorizer_path,
        "report_path": report_path,
    }


def load_ml_pipeline(
    pipeline_path: Path | str = Path("models/sentiment_ml_pipeline.joblib"),
) -> Pipeline:
    """Load a persisted Scikit-learn sentiment pipeline from disk."""
    path = Path(pipeline_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved ML pipeline not found at {path}. Run `python -m src.ml_model` first."
        )
    return joblib.load(path)


def predict_reviews_ml(
    texts: list[str | None],
    pipeline: Pipeline,
) -> list[dict[str, Any]]:
    """Predict sentiment labels (and probabilities when available) for new texts."""
    results: list[dict[str, Any]] = [
        {"sentiment_label": "no_text", "confidence_score": 0.0} for _ in texts
    ]
    valid_indices: list[int] = []
    valid_texts: list[str] = []

    for idx, raw_text in enumerate(texts):
        cleaned = clean_text_for_ml(raw_text)
        if cleaned:
            valid_indices.append(idx)
            valid_texts.append(cleaned)

    if not valid_texts:
        return results

    preds = pipeline.predict(valid_texts)
    clf = pipeline.named_steps["clf"]
    probs = clf.predict_proba(pipeline.named_steps["tfidf"].transform(valid_texts)) if hasattr(clf, "predict_proba") else None

    for pos, idx in enumerate(valid_indices):
        conf = float(np.max(probs[pos])) if probs is not None else None
        results[idx] = {
            "sentiment_label": str(preds[pos]),
            "confidence_score": round(conf, 4) if conf is not None else None,
        }
    return results


def train_and_evaluate(
    reviews_path: Path | str = Path("data/processed/reviews_clean.parquet"),
    hf_path: Path | str = Path("data/processed/reviews_sentiment.parquet"),
    models_dir: Path | str = Path("models"),
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train candidate ML models, select best by Macro-F1, compare with HF, and save."""
    df = prepare_ml_dataset(reviews_path)
    X = df["clean_text"]
    y = df["proxy_sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipelines = build_candidate_pipelines(random_state=random_state)
    model_results: dict[str, Any] = {}
    best_name = ""
    best_macro_f1 = -1.0
    best_pipeline: Pipeline | None = None

    for name, pipe in pipelines.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        infer_sec = round(time.perf_counter() - t1, 4)

        metrics = evaluate_predictions(y_test, y_pred)
        metrics["train_seconds"] = train_sec
        metrics["test_inference_seconds"] = infer_sec
        model_results[name] = metrics

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_name = name
            best_pipeline = pipe

    assert best_pipeline is not None
    hf_comparison = compare_with_huggingface(best_pipeline, hf_path=hf_path)

    report = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_distribution": y.value_counts().to_dict(),
        "selection_metric": "macro_f1",
        "best_model": best_name,
        "models": model_results,
        "huggingface_comparison": hf_comparison,
        "proxy_label_note": (
            "Labels derived from review_score (1-2: negative, 3: neutral, 4-5: positive). "
            "Not independent human sentiment annotations."
        ),
    }

    artifact_paths = save_ml_artifacts(best_pipeline, report, models_dir=models_dir)
    report["artifacts"] = {k: str(v) for k, v in artifact_paths.items()}
    return report


if __name__ == "__main__":
    summary = train_and_evaluate()
    print("=== DATASET & SPLIT ===")
    print(
        f"Total: {summary['dataset_rows']:,} | Train: {summary['train_rows']:,} | Test: {summary['test_rows']:,}"
    )
    print("Class distribution:", summary["class_distribution"])
    print(f"\nBest Model (by Macro-F1): {summary['best_model']}")
    print("\n=== MODEL COMPARISON ON UNSEEN TEST SET ===")
    for m_name, m_data in summary["models"].items():
        print(
            f"- {m_name}: accuracy={m_data['accuracy']:.4f}, "
            f"macro_precision={m_data['macro_precision']:.4f}, "
            f"macro_recall={m_data['macro_recall']:.4f}, "
            f"macro_f1={m_data['macro_f1']:.4f}, "
            f"train={m_data['train_seconds']}s"
        )
    best_cm = summary["models"][summary["best_model"]]["confusion_matrix"]
    print("\n=== BEST MODEL CONFUSION MATRIX (rows=true, cols=pred: neg, neu, pos) ===")
    print(best_cm)
    print("\n=== COMPARISON WITH PHASE 4 HUGGING FACE MODEL ===")
    print(json.dumps(summary["huggingface_comparison"], indent=2))
    print("\nSaved artifacts:", summary["artifacts"])
