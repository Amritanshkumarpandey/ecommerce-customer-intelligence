"""DuckDB SQL analytics layer for the Olist E-Commerce Customer Intelligence Platform."""

from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd

REQUIRED_TABLES = {
    "orders_master": "orders_master.parquet",
    "order_items_enriched": "order_items_enriched.parquet",
    "reviews_clean": "reviews_clean.parquet",
}


def get_connection(
    processed_dir: Path | str = Path("data/processed"),
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection with views over processed Parquet tables."""
    base = Path(processed_dir)
    if not base.exists():
        raise FileNotFoundError(f"Processed data directory not found: {base}")

    missing = [
        fname for fname in REQUIRED_TABLES.values() if not (base / fname).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing processed Parquet files in {base}: {missing}. "
            "Run `python -m src.data_processing` first."
        )

    con = duckdb.connect(database=":memory:")
    for view_name, filename in REQUIRED_TABLES.items():
        parquet_path = (base / filename).resolve().as_posix()
        con.execute(
            f"CREATE OR REPLACE VIEW {view_name} AS "
            f"SELECT * FROM read_parquet('{parquet_path}')"
        )
    return con


def _status_clause(order_status: str | None) -> tuple[str, list]:
    """Build parameterized WHERE clause for optional order_status filtering."""
    if order_status:
        return "WHERE order_status = ?", [order_status]
    return "", []


def get_kpi_summary(
    con: duckdb.DuckDBPyConnection, order_status: str | None = "delivered"
) -> dict[str, float | int]:
    """Calculate Total Revenue, Total Orders, Average Order Value, and Avg Review Score.

    Revenue uses `orders_master.total_payment_value` (already aggregated per order_id
    to prevent 1-to-many payment fan-out).
    """
    where_sql, params = _status_clause(order_status)
    order_query = f"""
        SELECT
            COUNT(DISTINCT order_id) AS total_orders,
            COALESCE(SUM(total_payment_value), 0.0) AS total_revenue,
            COALESCE(AVG(total_payment_value), 0.0) AS avg_order_value
        FROM orders_master
        {where_sql}
    """
    total_orders, total_revenue, avg_order_value = con.execute(
        order_query, params
    ).fetchone()

    review_query = f"""
        SELECT COALESCE(AVG(review_score), 0.0) AS avg_review_score
        FROM reviews_clean
        {where_sql}
    """
    (avg_review_score,) = con.execute(review_query, params).fetchone()

    return {
        "total_orders": int(total_orders),
        "total_revenue": round(float(total_revenue), 2),
        "avg_order_value": round(float(avg_order_value), 2),
        "avg_review_score": round(float(avg_review_score), 2),
    }


def get_monthly_revenue_trends(
    con: duckdb.DuckDBPyConnection, order_status: str | None = "delivered"
) -> pd.DataFrame:
    """Calculate monthly order count, total revenue, and AOV ordered chronologically."""
    where_sql, params = _status_clause(order_status)
    query = f"""
        SELECT
            purchase_year_month,
            COUNT(DISTINCT order_id) AS total_orders,
            ROUND(SUM(total_payment_value), 2) AS total_revenue,
            ROUND(AVG(total_payment_value), 2) AS avg_order_value
        FROM orders_master
        {where_sql}
        GROUP BY purchase_year_month
        ORDER BY purchase_year_month ASC
    """
    return con.execute(query, params).fetchdf()


def get_top_categories_by_revenue(
    con: duckdb.DuckDBPyConnection,
    limit: int = 10,
    order_status: str | None = "delivered",
) -> pd.DataFrame:
    """Return top product categories ranked by item price revenue (`SUM(price)`)."""
    where_sql, params = _status_clause(order_status)
    query = f"""
        SELECT
            COALESCE(product_category_name_english, 'Unknown') AS category,
            ROUND(SUM(price), 2) AS category_revenue,
            ROUND(SUM(freight_value), 2) AS freight_revenue,
            ROUND(SUM(item_total_value), 2) AS total_gross_value,
            COUNT(*) AS items_sold,
            COUNT(DISTINCT order_id) AS order_volume
        FROM order_items_enriched
        {where_sql}
        GROUP BY category
        ORDER BY category_revenue DESC
        LIMIT ?
    """
    return con.execute(query, [*params, limit]).fetchdf()


def get_top_categories_by_order_volume(
    con: duckdb.DuckDBPyConnection,
    limit: int = 10,
    order_status: str | None = "delivered",
) -> pd.DataFrame:
    """Return top product categories ranked by distinct order count (`COUNT(DISTINCT order_id)`)."""
    where_sql, params = _status_clause(order_status)
    query = f"""
        SELECT
            COALESCE(product_category_name_english, 'Unknown') AS category,
            COUNT(DISTINCT order_id) AS order_volume,
            COUNT(*) AS items_sold,
            ROUND(SUM(price), 2) AS category_revenue
        FROM order_items_enriched
        {where_sql}
        GROUP BY category
        ORDER BY order_volume DESC
        LIMIT ?
    """
    return con.execute(query, [*params, limit]).fetchdf()


def get_review_score_summary(con: duckdb.DuckDBPyConnection) -> dict[str, float | int]:
    """Calculate overall review count, average score, and positive/negative shares."""
    query = """
        SELECT
            COUNT(*) AS total_reviews,
            ROUND(AVG(review_score), 2) AS avg_review_score,
            ROUND(100.0 * SUM(CASE WHEN review_score >= 4 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS pct_positive_4_5,
            ROUND(100.0 * SUM(CASE WHEN review_score <= 2 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS pct_negative_1_2
        FROM reviews_clean
        WHERE review_score IS NOT NULL
    """
    total_reviews, avg_score, pct_pos, pct_neg = con.execute(query).fetchone()
    return {
        "total_reviews": int(total_reviews),
        "avg_review_score": float(avg_score or 0.0),
        "pct_positive_4_5": float(pct_pos or 0.0),
        "pct_negative_1_2": float(pct_neg or 0.0),
    }


def get_review_score_distribution(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return count and percentage share for each review score (1 to 5)."""
    query = """
        WITH totals AS (
            SELECT COUNT(*) AS grand_total
            FROM reviews_clean
            WHERE review_score IS NOT NULL
        )
        SELECT
            r.review_score,
            COUNT(*) AS review_count,
            ROUND(100.0 * COUNT(*) / NULLIF(t.grand_total, 0), 2) AS share_pct
        FROM reviews_clean r
        CROSS JOIN totals t
        WHERE r.review_score IS NOT NULL
        GROUP BY r.review_score, t.grand_total
        ORDER BY r.review_score ASC
    """
    return con.execute(query).fetchdf()


def get_revenue_by_payment_type(
    con: duckdb.DuckDBPyConnection, order_status: str | None = "delivered"
) -> pd.DataFrame:
    """Return revenue and order count grouped by primary payment type."""
    where_sql, params = _status_clause(order_status)
    query = f"""
        WITH base AS (
            SELECT
                COALESCE(primary_payment_type, 'unknown') AS payment_type,
                order_id,
                total_payment_value
            FROM orders_master
            {where_sql}
        ),
        grand AS (
            SELECT SUM(total_payment_value) AS total_rev FROM base
        )
        SELECT
            b.payment_type,
            COUNT(DISTINCT b.order_id) AS total_orders,
            ROUND(SUM(b.total_payment_value), 2) AS total_revenue,
            ROUND(AVG(b.total_payment_value), 2) AS avg_order_value,
            ROUND(100.0 * SUM(b.total_payment_value) / NULLIF(g.total_rev, 0), 2) AS revenue_share_pct
        FROM base b
        CROSS JOIN grand g
        GROUP BY b.payment_type, g.total_rev
        ORDER BY total_revenue DESC
    """
    return con.execute(query, params).fetchdf()


def get_regional_sales_performance(
    con: duckdb.DuckDBPyConnection, order_status: str | None = "delivered"
) -> pd.DataFrame:
    """Return sales, order volume, AOV, and avg delivery days by customer state."""
    where_sql, params = _status_clause(order_status)
    query = f"""
        SELECT
            COALESCE(customer_state, 'Unknown') AS customer_state,
            COUNT(DISTINCT order_id) AS total_orders,
            ROUND(SUM(total_payment_value), 2) AS total_revenue,
            ROUND(AVG(total_payment_value), 2) AS avg_order_value,
            ROUND(AVG(delivery_days), 2) AS avg_delivery_days
        FROM orders_master
        {where_sql}
        GROUP BY customer_state
        ORDER BY total_revenue DESC
    """
    return con.execute(query, params).fetchdf()


def run_all_analytics(
    processed_dir: Path | str = Path("data/processed"),
    order_status: str | None = "delivered",
) -> dict[str, object]:
    """Run all core SQL analytics queries and return structured results."""
    con = get_connection(processed_dir)
    try:
        return {
            "kpi_summary": get_kpi_summary(con, order_status=order_status),
            "monthly_revenue": get_monthly_revenue_trends(con, order_status=order_status),
            "top_categories_revenue": get_top_categories_by_revenue(
                con, limit=10, order_status=order_status
            ),
            "top_categories_volume": get_top_categories_by_order_volume(
                con, limit=10, order_status=order_status
            ),
            "review_summary": get_review_score_summary(con),
            "review_distribution": get_review_score_distribution(con),
            "revenue_by_payment": get_revenue_by_payment_type(
                con, order_status=order_status
            ),
            "regional_performance": get_regional_sales_performance(
                con, order_status=order_status
            ),
        }
    finally:
        con.close()


if __name__ == "__main__":
    results = run_all_analytics()
    print("=== 1-3 & 7. KPI SUMMARY (Delivered Orders) ===")
    print(results["kpi_summary"])
    print("\n=== 4. MONTHLY REVENUE TRENDS (Last 6 Months) ===")
    print(results["monthly_revenue"].tail(6).to_string(index=False))
    print("\n=== 5. TOP 10 CATEGORIES BY REVENUE ===")
    print(results["top_categories_revenue"].to_string(index=False))
    print("\n=== 6. TOP 10 CATEGORIES BY ORDER VOLUME ===")
    print(results["top_categories_volume"].to_string(index=False))
    print("\n=== 7-8. REVIEW SUMMARY & DISTRIBUTION ===")
    print(results["review_summary"])
    print(results["review_distribution"].to_string(index=False))
    print("\n=== 9. REVENUE BY PAYMENT TYPE ===")
    print(results["revenue_by_payment"].to_string(index=False))
    print("\n=== 10. TOP 10 STATES BY REGIONAL SALES ===")
    print(results["regional_performance"].head(10).to_string(index=False))
