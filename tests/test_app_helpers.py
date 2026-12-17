"""Tests for Streamlit dashboard helper functions and missing-file guards."""

from pathlib import Path
import pandas as pd

from app import (
    check_required_artifacts,
    filter_orders_dataframe,
    filter_sentiment_dataframe,
)


def test_check_required_artifacts_detects_missing(tmp_path: Path) -> None:
    """Missing processed/model files are reported cleanly."""
    missing = check_required_artifacts(
        processed_dir=tmp_path / "processed", models_dir=tmp_path / "models"
    )
    assert len(missing) == 6


def test_filter_orders_dataframe() -> None:
    """Order filtering respects date range, order status, and payment type."""
    df = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-01-10", "2018-02-15", "2018-03-20"]
            ),
            "order_status": ["delivered", "canceled", "delivered"],
            "primary_payment_type": ["credit_card", "boleto", "boleto"],
            "total_payment_value": [100.0, 50.0, 75.0],
        }
    )
    filtered = filter_orders_dataframe(
        df,
        date_range=(pd.Timestamp("2018-01-01"), pd.Timestamp("2018-03-01")),
        order_status="delivered",
        payment_types=["credit_card"],
    )
    assert list(filtered["order_id"]) == ["o1"]


def test_filter_sentiment_dataframe() -> None:
    """Sentiment filtering respects category, sentiment_label, and review_score."""
    df = pd.DataFrame(
        {
            "product_category_name_english": ["Health Beauty", "Auto"],
            "sentiment_label": ["positive", "negative"],
            "review_score": [5, 1],
        }
    )
    filtered = filter_sentiment_dataframe(
        df, categories=["Health Beauty"], sentiments=["positive"], scores=[5]
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["product_category_name_english"] == "Health Beauty"
