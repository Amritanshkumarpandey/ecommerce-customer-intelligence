"""Unit tests for the DuckDB SQL analytics layer."""

from pathlib import Path
import pandas as pd
import pytest

from src.sql_analytics import (
    get_connection,
    get_kpi_summary,
    get_monthly_revenue_trends,
    get_regional_sales_performance,
    get_revenue_by_payment_type,
    get_review_score_distribution,
    get_top_categories_by_order_volume,
    get_top_categories_by_revenue,
)


@pytest.fixture()
def sample_processed_dir(tmp_path: Path) -> Path:
    """Create minimal synthetic Parquet tables in tmp_path."""
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "order_status": ["delivered", "delivered", "canceled"],
            "purchase_year_month": ["2018-01", "2018-02", "2018-02"],
            "total_payment_value": [100.0, 200.0, 999.0],
            "primary_payment_type": ["credit_card", "boleto", "credit_card"],
            "customer_state": ["SP", "RJ", "SP"],
            "delivery_days": [5.0, 10.0, None],
        }
    )
    items = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2", "o3"],
            "order_item_id": [1, 2, 1, 1],
            "order_status": ["delivered", "delivered", "delivered", "canceled"],
            "product_category_name_english": [
                "Health Beauty",
                "Health Beauty",
                "Watches Gifts",
                "Health Beauty",
            ],
            "price": [40.0, 40.0, 180.0, 900.0],
            "freight_value": [10.0, 10.0, 20.0, 99.0],
            "item_total_value": [50.0, 50.0, 200.0, 999.0],
        }
    )
    reviews = pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3"],
            "order_id": ["o1", "o2", "o3"],
            "order_status": ["delivered", "delivered", "canceled"],
            "review_score": [5, 4, 1],
        }
    )

    orders.to_parquet(tmp_path / "orders_master.parquet", index=False)
    items.to_parquet(tmp_path / "order_items_enriched.parquet", index=False)
    reviews.to_parquet(tmp_path / "reviews_clean.parquet", index=False)
    return tmp_path


def test_missing_directory_raises(tmp_path: Path) -> None:
    """Missing processed directory should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        get_connection(tmp_path / "does_not_exist")


def test_kpi_summary_filters_delivered(sample_processed_dir: Path) -> None:
    """KPI summary excludes canceled orders when order_status='delivered'."""
    con = get_connection(sample_processed_dir)
    kpis = get_kpi_summary(con, order_status="delivered")
    assert kpis["total_orders"] == 2
    assert kpis["total_revenue"] == pytest.approx(300.0)
    assert kpis["avg_order_value"] == pytest.approx(150.0)
    assert kpis["avg_review_score"] == pytest.approx(4.5)
    con.close()


def test_category_order_volume_avoids_double_counting(sample_processed_dir: Path) -> None:
    """Two items from the same order_id count as 1 distinct order in order_volume."""
    con = get_connection(sample_processed_dir)
    vol = get_top_categories_by_order_volume(con, limit=5, order_status="delivered")
    hb = vol.loc[vol["category"] == "Health Beauty"].iloc[0]
    assert hb["items_sold"] == 2
    assert hb["order_volume"] == 1
    rev = get_top_categories_by_revenue(con, limit=5, order_status="delivered")
    assert rev.iloc[0]["category"] == "Watches Gifts"
    assert rev.iloc[0]["category_revenue"] == pytest.approx(180.0)
    con.close()


def test_payment_regional_and_review_distributions(sample_processed_dir: Path) -> None:
    """Verify monthly, payment, regional, and review distribution queries."""
    con = get_connection(sample_processed_dir)
    monthly = get_monthly_revenue_trends(con, order_status="delivered")
    assert list(monthly["purchase_year_month"]) == ["2018-01", "2018-02"]

    pay = get_revenue_by_payment_type(con, order_status="delivered")
    assert pay["revenue_share_pct"].sum() == pytest.approx(100.0)

    reg = get_regional_sales_performance(con, order_status="delivered")
    assert set(reg["customer_state"]) == {"SP", "RJ"}

    dist = get_review_score_distribution(con)
    assert dist["review_count"].sum() == 3
    assert dist["share_pct"].sum() == pytest.approx(100.0, abs=0.1)
    con.close()
