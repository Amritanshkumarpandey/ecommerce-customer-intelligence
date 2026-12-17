"""Data loading, cleaning, and feature engineering pipeline for the Olist dataset."""

from __future__ import annotations

from pathlib import Path
import logging
import pandas as pd

logger = logging.getLogger(__name__)

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

ORDER_DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def load_raw_datasets(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load required Olist CSV files from raw_dir with date parsing."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    missing = [fname for fname in RAW_FILES.values() if not (raw_dir / fname).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required Olist CSV files in {raw_dir}: {missing}"
        )

    datasets: dict[str, pd.DataFrame] = {}
    for key, filename in RAW_FILES.items():
        path = raw_dir / filename
        if key == "orders":
            df = pd.read_csv(path, parse_dates=ORDER_DATE_COLS)
        elif key == "order_items":
            df = pd.read_csv(path, parse_dates=["shipping_limit_date"])
        elif key == "order_reviews":
            df = pd.read_csv(
                path, parse_dates=["review_creation_date", "review_answer_timestamp"]
            )
        else:
            df = pd.read_csv(path)
        datasets[key] = df
        logger.info("Loaded %s: %d rows, %d cols", filename, len(df), len(df.columns))

    return datasets


def clean_products(
    products: pd.DataFrame, translation: pd.DataFrame
) -> pd.DataFrame:
    """Clean product metadata and attach English category names."""
    df = products.copy()
    df["product_category_name"] = df["product_category_name"].fillna("unknown")
    df = df.merge(translation, on="product_category_name", how="left")
    df["product_category_name_english"] = (
        df["product_category_name_english"]
        .fillna(df["product_category_name"])
        .str.replace("_", " ", regex=False)
        .str.title()
    )
    return df


def clean_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Clean customer reviews and combine title + message into full_review_text."""
    df = reviews.drop_duplicates(subset=["review_id"]).copy()
    title = df["review_comment_title"].fillna("").astype(str).str.strip()
    message = df["review_comment_message"].fillna("").astype(str).str.strip()

    combined = (title + " " + message).str.strip()
    df["full_review_text"] = combined
    df["has_comment"] = combined.str.len() > 0
    return df


def aggregate_payments(payments: pd.DataFrame) -> pd.DataFrame:
    """Aggregate payments to order_id grain to prevent 1-to-many fan-out."""
    sorted_pay = payments.sort_values(
        ["order_id", "payment_value"], ascending=[True, False]
    )
    agg = sorted_pay.groupby("order_id", as_index=False).agg(
        total_payment_value=("payment_value", "sum"),
        payment_installments_max=("payment_installments", "max"),
        payment_methods_count=("payment_sequential", "count"),
        primary_payment_type=("payment_type", "first"),
    )
    return agg


def aggregate_order_items(order_items: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order items to order_id grain."""
    return order_items.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "count"),
        items_price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
    )


def build_orders_master(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build one-row-per-order analytical table."""
    orders = datasets["orders"].drop_duplicates(subset=["order_id"]).copy()
    customers = datasets["customers"][
        ["customer_id", "customer_unique_id", "customer_city", "customer_state"]
    ].drop_duplicates(subset=["customer_id"])

    pay_agg = aggregate_payments(datasets["order_payments"])
    items_agg = aggregate_order_items(datasets["order_items"])

    reviews_clean = clean_reviews(datasets["order_reviews"])
    reviews_order = (
        reviews_clean.sort_values("review_creation_date", ascending=False)
        .drop_duplicates(subset=["order_id"])[
            ["order_id", "review_score", "has_comment", "full_review_text"]
        ]
    )

    master = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(pay_agg, on="order_id", how="left")
        .merge(items_agg, on="order_id", how="left")
        .merge(reviews_order, on="order_id", how="left")
    )

    master["total_payment_value"] = master["total_payment_value"].fillna(0.0)
    master["items_price_total"] = master["items_price_total"].fillna(0.0)
    master["freight_total"] = master["freight_total"].fillna(0.0)
    master["item_count"] = master["item_count"].fillna(0).astype(int)
    master["has_comment"] = master["has_comment"].fillna(False)
    master["full_review_text"] = master["full_review_text"].fillna("")

    master["purchase_year_month"] = (
        master["order_purchase_timestamp"].dt.to_period("M").astype(str)
    )
    master["delivery_days"] = (
        master["order_delivered_customer_date"] - master["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    master["is_late_delivery"] = (
        master["order_delivered_customer_date"] > master["order_estimated_delivery_date"]
    )
    return master


def build_order_items_enriched(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build one-row-per-order-item table with product categories, order dates, and states."""
    items = datasets["order_items"].copy()
    orders = datasets["orders"][
        ["order_id", "customer_id", "order_status", "order_purchase_timestamp"]
    ].drop_duplicates(subset=["order_id"])
    customers = datasets["customers"][
        ["customer_id", "customer_state"]
    ].drop_duplicates(subset=["customer_id"])
    sellers = datasets["sellers"][
        ["seller_id", "seller_state"]
    ].drop_duplicates(subset=["seller_id"])
    products = clean_products(datasets["products"], datasets["category_translation"])[
        ["product_id", "product_category_name", "product_category_name_english"]
    ]

    enriched = (
        items.merge(orders, on="order_id", how="left")
        .merge(customers, on="customer_id", how="left")
        .merge(sellers, on="seller_id", how="left")
        .merge(products, on="product_id", how="left")
    )
    enriched["item_total_value"] = enriched["price"] + enriched["freight_value"]
    enriched["purchase_year_month"] = (
        enriched["order_purchase_timestamp"].dt.to_period("M").astype(str)
    )
    return enriched


def build_reviews_clean(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build clean review-level table enriched with order status and purchase month."""
    reviews = clean_reviews(datasets["order_reviews"])
    orders = datasets["orders"][
        ["order_id", "order_status", "order_purchase_timestamp"]
    ].drop_duplicates(subset=["order_id"])

    enriched = reviews.merge(orders, on="order_id", how="left")
    enriched["purchase_year_month"] = (
        enriched["order_purchase_timestamp"].dt.to_period("M").astype(str)
    )
    return enriched


def run_pipeline(
    raw_dir: Path | str = Path("data/raw"),
    processed_dir: Path | str = Path("data/processed"),
) -> dict[str, Path]:
    """Execute full data processing pipeline and save Parquet outputs."""
    raw_path = Path(raw_dir)
    out_path = Path(processed_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    datasets = load_raw_datasets(raw_path)

    orders_master = build_orders_master(datasets)
    order_items_enriched = build_order_items_enriched(datasets)
    reviews_clean = build_reviews_clean(datasets)

    outputs = {
        "orders_master": out_path / "orders_master.parquet",
        "order_items_enriched": out_path / "order_items_enriched.parquet",
        "reviews_clean": out_path / "reviews_clean.parquet",
    }

    orders_master.to_parquet(outputs["orders_master"], index=False)
    order_items_enriched.to_parquet(outputs["order_items_enriched"], index=False)
    reviews_clean.to_parquet(outputs["reviews_clean"], index=False)

    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    paths = run_pipeline()
    for name, p in paths.items():
        df = pd.read_parquet(p)
        print(f"Saved {name}: {p} ({len(df):,} rows, {len(df.columns)} cols)")
