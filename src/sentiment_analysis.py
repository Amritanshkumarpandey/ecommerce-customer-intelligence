"""Pretrained multilingual Hugging Face sentiment analysis for Olist Portuguese reviews."""

from __future__ import annotations

from pathlib import Path
import logging
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from transformers import pipeline

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"


def load_sentiment_pipeline(
    model_name: str = DEFAULT_MODEL_NAME,
    device: int = -1,
):
    """Load the pretrained Hugging Face sentiment-analysis pipeline once.

    Args:
        model_name: Hugging Face Hub model identifier.
        device: -1 for CPU, >= 0 for CUDA GPU.

    Raises:
        RuntimeError: If the model cannot be downloaded or initialized.
    """
    try:
        clf = pipeline(
            task="sentiment-analysis",
            model=model_name,
            tokenizer=model_name,
            device=device,
            truncation=True,
            max_length=512,
        )
        return clf
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Hugging Face sentiment model '{model_name}'. "
            "Check your internet connection or local Hugging Face cache."
        ) from exc


def predict_sentiment_batch(
    texts: list[str | None],
    classifier: Any,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Predict sentiment labels and confidence scores in batches.

    Missing or whitespace-only reviews are assigned label 'no_text' and score 0.0
    without invoking the transformer model.
    """
    results: list[dict[str, Any]] = [
        {"sentiment_label": "no_text", "confidence_score": 0.0} for _ in texts
    ]

    valid_indices: list[int] = []
    valid_texts: list[str] = []
    for idx, text in enumerate(texts):
        if isinstance(text, str) and text.strip():
            valid_indices.append(idx)
            valid_texts.append(text.strip())

    if not valid_texts:
        return results

    for start in range(0, len(valid_texts), batch_size):
        batch_texts = valid_texts[start : start + batch_size]
        batch_indices = valid_indices[start : start + batch_size]
        preds = classifier(batch_texts, truncation=True, max_length=512)
        for idx, pred in zip(batch_indices, preds):
            results[idx] = {
                "sentiment_label": str(pred["label"]).lower(),
                "confidence_score": round(float(pred["score"]), 4),
            }

    return results


def compute_sentiment_summary(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute overall sentiment percentages and average confidence score."""
    analysed = df[df["sentiment_label"] != "no_text"]
    total = len(analysed)
    if total == 0:
        return {
            "total_analysed": 0,
            "positive_pct": 0.0,
            "neutral_pct": 0.0,
            "negative_pct": 0.0,
            "avg_confidence": 0.0,
        }

    counts = analysed["sentiment_label"].value_counts(normalize=True) * 100.0
    return {
        "total_analysed": int(total),
        "positive_pct": round(float(counts.get("positive", 0.0)), 2),
        "neutral_pct": round(float(counts.get("neutral", 0.0)), 2),
        "negative_pct": round(float(counts.get("negative", 0.0)), 2),
        "avg_confidence": round(float(analysed["confidence_score"].mean()), 4),
    }


def _attach_primary_category(
    reviews_df: pd.DataFrame, items_path: Path
) -> pd.DataFrame:
    """Attach the primary English product category per order_id if available."""
    if not items_path.exists():
        out = reviews_df.copy()
        out["product_category_name_english"] = "Unknown"
        return out

    items = pd.read_parquet(
        items_path, columns=["order_id", "product_category_name_english"]
    )
    order_cat = items.drop_duplicates(subset=["order_id"])
    merged = reviews_df.merge(order_cat, on="order_id", how="left")
    merged["product_category_name_english"] = merged[
        "product_category_name_english"
    ].fillna("Unknown")
    return merged


def run_sentiment_analysis(
    processed_dir: Path | str = Path("data/processed"),
    model_name: str = DEFAULT_MODEL_NAME,
    max_reviews: int | None = 1500,
    batch_size: int = 32,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run batch sentiment analysis on cleaned Olist reviews and save Parquet output."""
    base = Path(processed_dir)
    reviews_path = base / "reviews_clean.parquet"
    if not reviews_path.exists():
        raise FileNotFoundError(
            f"Cleaned reviews not found at {reviews_path}. Run Phase 2 first."
        )

    reviews = pd.read_parquet(reviews_path)
    reviews_text = reviews[reviews["has_comment"]].copy()

    if max_reviews is not None and len(reviews_text) > max_reviews:
        # Stratified sample across review_score to preserve star-rating proportions
        frac = max_reviews / len(reviews_text)
        reviews_text = (
            reviews_text.groupby("review_score", group_keys=False)
            .sample(frac=frac, random_state=random_state)
            .reset_index(drop=True)
        )
    else:
        reviews_text = reviews_text.reset_index(drop=True)

    reviews_text = _attach_primary_category(
        reviews_text, base / "order_items_enriched.parquet"
    )

    logger.info(
        "Running sentiment analysis on %d reviews using %s",
        len(reviews_text),
        model_name,
    )
    classifier = load_sentiment_pipeline(model_name=model_name)
    preds = predict_sentiment_batch(
        reviews_text["full_review_text"].tolist(),
        classifier=classifier,
        batch_size=batch_size,
    )
    pred_df = pd.DataFrame(preds)
    result_df = pd.concat([reviews_text, pred_df], axis=1)

    output_path = base / "reviews_sentiment.parquet"
    result_df.to_parquet(output_path, index=False)

    summary = compute_sentiment_summary(result_df)
    by_score = pd.crosstab(
        result_df["review_score"],
        result_df["sentiment_label"],
        normalize="index",
    ).mul(100).round(2)

    top_cats = (
        result_df["product_category_name_english"].value_counts().head(10).index
    )
    by_category = pd.crosstab(
        result_df.loc[
            result_df["product_category_name_english"].isin(top_cats),
            "product_category_name_english",
        ],
        result_df["sentiment_label"],
        normalize="index",
    ).mul(100).round(2)

    analytics = {
        "output_path": str(output_path),
        "model_name": model_name,
        "summary": summary,
        "by_review_score_pct": by_score,
        "by_top_category_pct": by_category,
    }
    return result_df, analytics


# --- Reusable Plotly Visualizations (for Phase 6 Streamlit integration) ---

SENTIMENT_COLORS = {
    "positive": "#2ca02c",
    "neutral": "#7f7f7f",
    "negative": "#d62728",
}


def plot_sentiment_distribution(df: pd.DataFrame) -> go.Figure:
    """Bar chart of predicted sentiment counts."""
    counts = (
        df[df["sentiment_label"] != "no_text"]["sentiment_label"]
        .value_counts()
        .reset_index()
    )
    counts.columns = ["sentiment_label", "count"]
    return px.bar(
        counts,
        x="sentiment_label",
        y="count",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        title="Predicted Customer Sentiment Distribution",
        labels={"sentiment_label": "Predicted Sentiment", "count": "Number of Reviews"},
    )


def plot_sentiment_vs_review_score(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing predicted sentiment against star review scores."""
    analysed = df[df["sentiment_label"] != "no_text"]
    grouped = (
        analysed.groupby(["review_score", "sentiment_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    return px.bar(
        grouped,
        x="review_score",
        y="count",
        color="sentiment_label",
        barmode="group",
        color_discrete_map=SENTIMENT_COLORS,
        title="Predicted Sentiment vs. Customer Star Rating",
        labels={"review_score": "Star Rating (1-5)", "count": "Reviews"},
    )


def plot_category_sentiment(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Stacked horizontal bar chart of sentiment share across top product categories."""
    analysed = df[df["sentiment_label"] != "no_text"]
    top_cats = analysed["product_category_name_english"].value_counts().head(top_n).index
    sub = analysed[analysed["product_category_name_english"].isin(top_cats)]
    ct = (
        pd.crosstab(
            sub["product_category_name_english"],
            sub["sentiment_label"],
            normalize="index",
        )
        .mul(100)
        .reset_index()
        .melt(
            id_vars="product_category_name_english",
            var_name="sentiment_label",
            value_name="percentage",
        )
    )
    return px.bar(
        ct,
        x="percentage",
        y="product_category_name_english",
        color="sentiment_label",
        orientation="h",
        color_discrete_map=SENTIMENT_COLORS,
        title=f"Sentiment Share Across Top {top_n} Product Categories (%)",
        labels={
            "product_category_name_english": "Category",
            "percentage": "Share (%)",
        },
    )


def plot_confidence_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of model confidence scores by predicted sentiment."""
    analysed = df[df["sentiment_label"] != "no_text"]
    return px.histogram(
        analysed,
        x="confidence_score",
        color="sentiment_label",
        nbins=25,
        barmode="overlay",
        color_discrete_map=SENTIMENT_COLORS,
        title="Model Confidence Score Distribution",
        labels={"confidence_score": "Confidence Score", "count": "Reviews"},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df_res, report = run_sentiment_analysis(max_reviews=1500)
    print("\n=== SENTIMENT ANALYSIS SUMMARY ===")
    print("Model:", report["model_name"])
    print("Saved to:", report["output_path"])
    print("Summary:", report["summary"])
    print("\n=== SENTIMENT VS REVIEW SCORE (%) ===")
    print(report["by_review_score_pct"].to_string())
    print("\n=== TOP CATEGORIES SENTIMENT (%) ===")
    print(report["by_top_category_pct"].to_string())
