"""Unit tests for the Olist data processing pipeline."""

from pathlib import Path
import pandas as pd
import pytest

from src.data_processing import (
    aggregate_payments,
    clean_products,
    clean_reviews,
    load_raw_datasets,
)


def test_load_raw_datasets_missing_dir(tmp_path: Path) -> None:
    """Missing raw directory should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_raw_datasets(tmp_path / "nonexistent")


def test_clean_products_fills_missing_and_translates() -> None:
    """Missing categories default to 'Unknown' and known ones translate."""
    products = pd.DataFrame(
        {
            "product_id": ["p1", "p2"],
            "product_category_name": ["beleza_saude", None],
        }
    )
    translation = pd.DataFrame(
        {
            "product_category_name": ["beleza_saude"],
            "product_category_name_english": ["health_beauty"],
        }
    )
    result = clean_products(products, translation)
    assert result.loc[0, "product_category_name_english"] == "Health Beauty"
    assert result.loc[1, "product_category_name_english"] == "Unknown"


def test_clean_reviews_combines_title_and_message() -> None:
    """Review title and message combine cleanly and flag has_comment."""
    reviews = pd.DataFrame(
        {
            "review_id": ["r1", "r2"],
            "order_id": ["o1", "o2"],
            "review_score": [5, 1],
            "review_comment_title": ["Ótimo", None],
            "review_comment_message": ["Muito bom", None],
        }
    )
    result = clean_reviews(reviews)
    assert result.loc[0, "full_review_text"] == "Ótimo Muito bom"
    assert bool(result.loc[0, "has_comment"]) is True
    assert result.loc[1, "full_review_text"] == ""
    assert bool(result.loc[1, "has_comment"]) is False


def test_aggregate_payments_prevents_fanout() -> None:
    """Multiple payments for one order collapse to a single order_id row."""
    payments = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2"],
            "payment_sequential": [1, 2, 1],
            "payment_type": ["credit_card", "voucher", "boleto"],
            "payment_installments": [3, 1, 1],
            "payment_value": [100.0, 25.0, 50.0],
        }
    )
    agg = aggregate_payments(payments)
    assert len(agg) == 2
    o1 = agg.loc[agg["order_id"] == "o1"].iloc[0]
    assert o1["total_payment_value"] == pytest.approx(125.0)
    assert o1["primary_payment_type"] == "credit_card"
