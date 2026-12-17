"""Unit tests for the Hugging Face sentiment analysis module."""

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.sentiment_analysis import (
    compute_sentiment_summary,
    plot_category_sentiment,
    plot_confidence_distribution,
    plot_sentiment_distribution,
    plot_sentiment_vs_review_score,
    predict_sentiment_batch,
    run_sentiment_analysis,
)


class _DummyClassifier:
    """Deterministic mock matching Hugging Face pipeline output format."""

    def __call__(self, texts: list[str], truncation: bool = True, max_length: int = 512):
        outputs = []
        for t in texts:
            if "ótimo" in t.lower() or "adorei" in t.lower():
                outputs.append({"label": "positive", "score": 0.95})
            elif "péssimo" in t.lower() or "ruim" in t.lower():
                outputs.append({"label": "negative", "score": 0.90})
            else:
                outputs.append({"label": "neutral", "score": 0.65})
        return outputs


def test_predict_sentiment_handles_missing_and_empty() -> None:
    """Missing or whitespace-only reviews return 'no_text' without calling model."""
    clf = _DummyClassifier()
    texts = [None, "", "   ", "Produto ótimo!", "Péssimo atendimento"]
    preds = predict_sentiment_batch(texts, classifier=clf, batch_size=2)

    assert len(preds) == 5
    assert preds[0]["sentiment_label"] == "no_text"
    assert preds[1]["sentiment_label"] == "no_text"
    assert preds[2]["sentiment_label"] == "no_text"
    assert preds[3] == {"sentiment_label": "positive", "confidence_score": 0.95}
    assert preds[4] == {"sentiment_label": "negative", "confidence_score": 0.9}


def test_compute_sentiment_summary_excludes_no_text() -> None:
    """Summary percentages and confidence ignore 'no_text' rows."""
    df = pd.DataFrame(
        {
            "sentiment_label": ["positive", "negative", "neutral", "positive", "no_text"],
            "confidence_score": [0.9, 0.8, 0.7, 0.8, 0.0],
        }
    )
    summary = compute_sentiment_summary(df)
    assert summary["total_analysed"] == 4
    assert summary["positive_pct"] == pytest.approx(50.0)
    assert summary["negative_pct"] == pytest.approx(25.0)
    assert summary["neutral_pct"] == pytest.approx(25.0)
    assert summary["avg_confidence"] == pytest.approx(0.8)


def test_run_sentiment_analysis_missing_file_raises(tmp_path: Path) -> None:
    """Missing reviews_clean.parquet raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        run_sentiment_analysis(processed_dir=tmp_path)


def test_plotly_figures_created() -> None:
    """All four sentiment chart helpers return Plotly Figure objects."""
    df = pd.DataFrame(
        {
            "review_score": [5, 1, 3, 4],
            "sentiment_label": ["positive", "negative", "neutral", "positive"],
            "confidence_score": [0.92, 0.88, 0.61, 0.84],
            "product_category_name_english": [
                "Health Beauty",
                "Bed Bath Table",
                "Health Beauty",
                "Watches Gifts",
            ],
        }
    )
    for fig in [
        plot_sentiment_distribution(df),
        plot_sentiment_vs_review_score(df),
        plot_category_sentiment(df, top_n=5),
        plot_confidence_distribution(df),
    ]:
        assert isinstance(fig, go.Figure)
