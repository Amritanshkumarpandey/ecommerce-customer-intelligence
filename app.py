"""Interactive Streamlit Dashboard — Olist E-Commerce Customer Intelligence Platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ml_model import load_ml_pipeline, predict_reviews_ml
from src.sentiment_analysis import (
    compute_sentiment_summary,
    plot_category_sentiment,
    plot_confidence_distribution,
    plot_sentiment_distribution,
    plot_sentiment_vs_review_score,
)
from src.sql_analytics import (
    get_connection,
    get_monthly_revenue_trends,
    get_regional_sales_performance,
    get_revenue_by_payment_type,
    get_top_categories_by_order_volume,
    get_top_categories_by_revenue,
)

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")


def check_required_artifacts(
    processed_dir: Path = PROCESSED_DIR, models_dir: Path = MODELS_DIR
) -> list[str]:
    """Return a list of missing required files for the dashboard."""
    required = [
        processed_dir / "orders_master.parquet",
        processed_dir / "order_items_enriched.parquet",
        processed_dir / "reviews_clean.parquet",
        processed_dir / "reviews_sentiment.parquet",
        models_dir / "sentiment_ml_pipeline.joblib",
        models_dir / "ml_evaluation_report.json",
    ]
    return [str(p) for p in required if not p.exists()]


@st.cache_data(show_spinner=False)
def load_processed_tables(
    processed_dir: str = str(PROCESSED_DIR),
) -> dict[str, pd.DataFrame]:
    """Load Phase 2 & Phase 4 Parquet outputs once and cache in memory."""
    base = Path(processed_dir)
    return {
        "orders": pd.read_parquet(base / "orders_master.parquet"),
        "items": pd.read_parquet(base / "order_items_enriched.parquet"),
        "reviews": pd.read_parquet(base / "reviews_clean.parquet"),
        "sentiment": pd.read_parquet(base / "reviews_sentiment.parquet"),
    }


@st.cache_data(show_spinner=False)
def load_sql_analytics(
    order_status: str | None = "delivered",
    processed_dir: str = str(PROCESSED_DIR),
) -> dict[str, pd.DataFrame]:
    """Run Phase 3 DuckDB SQL queries and cache results."""
    con = get_connection(processed_dir)
    try:
        return {
            "monthly": get_monthly_revenue_trends(con, order_status=order_status),
            "top_cat_rev": get_top_categories_by_revenue(
                con, limit=10, order_status=order_status
            ),
            "top_cat_vol": get_top_categories_by_order_volume(
                con, limit=10, order_status=order_status
            ),
            "payment": get_revenue_by_payment_type(con, order_status=order_status),
            "regional": get_regional_sales_performance(con, order_status=order_status),
        }
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def load_ml_report(
    report_path: str = str(MODELS_DIR / "ml_evaluation_report.json"),
) -> dict[str, Any]:
    """Load Phase 5 ML evaluation JSON report."""
    return json.loads(Path(report_path).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_cached_ml_pipeline(
    pipeline_path: str = str(MODELS_DIR / "sentiment_ml_pipeline.joblib"),
):
    """Load persisted Scikit-learn pipeline once per server session."""
    return load_ml_pipeline(pipeline_path)


def filter_orders_dataframe(
    orders: pd.DataFrame,
    date_range: tuple[pd.Timestamp, pd.Timestamp],
    order_status: str | None,
    payment_types: list[str],
) -> pd.DataFrame:
    """Apply sidebar date, status, and payment filters to orders_master."""
    df = orders.copy()
    start_dt, end_dt = date_range
    ts = pd.to_datetime(df["order_purchase_timestamp"])
    mask = (ts.dt.date >= start_dt.date()) & (ts.dt.date <= end_dt.date())
    if order_status:
        mask &= df["order_status"] == order_status
    if payment_types:
        mask &= df["primary_payment_type"].fillna("unknown").isin(payment_types)
    return df.loc[mask]


def filter_sentiment_dataframe(
    sentiment_df: pd.DataFrame,
    categories: list[str],
    sentiments: list[str],
    scores: list[int],
) -> pd.DataFrame:
    """Apply category, predicted sentiment, and star-rating filters."""
    df = sentiment_df.copy()
    if categories:
        df = df[df["product_category_name_english"].isin(categories)]
    if sentiments:
        df = df[df["sentiment_label"].isin(sentiments)]
    if scores:
        df = df[df["review_score"].isin(scores)]
    return df


def render_executive_overview(
    filtered_orders: pd.DataFrame, total_reviews_count: int
) -> None:
    """Section A: Executive Overview KPIs and monthly revenue/order trends."""
    st.header("Executive Overview")
    if filtered_orders.empty:
        st.warning("No orders match the selected filters.")
        return

    total_rev = float(filtered_orders["total_payment_value"].sum())
    total_ord = int(filtered_orders["order_id"].nunique())
    aov = total_rev / total_ord if total_ord else 0.0
    total_cust = int(filtered_orders["customer_unique_id"].nunique())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Revenue (R$)", f"R$ {total_rev:,.2f}")
    c2.metric("Total Orders", f"{total_ord:,}")
    c3.metric("Average Order Value (R$)", f"R$ {aov:,.2f}")
    c4.metric("Total Customers", f"{total_cust:,}")
    c5.metric("Total Reviews", f"{total_reviews_count:,}")

    st.caption(
        "Monetary values are in Brazilian Reais (R$). "
        "Average Order Value (AOV) = Total Payment Value / Unique Orders. "
        "Payments are pre-aggregated per order_id to prevent double-counting."
    )

    monthly = (
        filtered_orders.groupby("purchase_year_month", as_index=False)
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("total_payment_value", "sum"),
        )
        .sort_values("purchase_year_month")
    )

    col_left, col_right = st.columns(2)
    with col_left:
        fig_rev = px.area(
            monthly,
            x="purchase_year_month",
            y="total_revenue",
            title="Monthly Revenue Trend (R$)",
            markers=True,
            labels={
                "purchase_year_month": "Month",
                "total_revenue": "Revenue (R$)",
            },
        )
        fig_rev.update_yaxes(tickprefix="R$ ")
        st.plotly_chart(fig_rev, use_container_width=True)
    with col_right:
        fig_ord = px.bar(
            monthly,
            x="purchase_year_month",
            y="total_orders",
            title="Monthly Order Volume",
            labels={"purchase_year_month": "Month", "total_orders": "Orders"},
        )
        st.plotly_chart(fig_ord, use_container_width=True)


def render_sales_analytics(
    sql_data: dict[str, pd.DataFrame], status_label: str
) -> None:
    """Section B: DuckDB SQL Business Analytics."""
    st.header(f"Sales & Business Analytics (DuckDB SQL — {status_label})")

    col1, col2 = st.columns(2)
    with col1:
        top_rev = sql_data["top_cat_rev"]
        fig_cat_rev = px.bar(
            top_rev,
            x="category_revenue",
            y="category",
            orientation="h",
            title="Top 10 Product Categories by Revenue (R$)",
            labels={
                "category_revenue": "Revenue (R$)",
                "category": "Category",
            },
        )
        fig_cat_rev.update_xaxes(tickprefix="R$ ")
        fig_cat_rev.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_cat_rev, use_container_width=True)

    with col2:
        top_vol = sql_data["top_cat_vol"]
        fig_cat_vol = px.bar(
            top_vol,
            x="order_volume",
            y="category",
            orientation="h",
            title="Top 10 Product Categories by Order Volume",
            labels={"order_volume": "Distinct Orders", "category": "Category"},
        )
        fig_cat_vol.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_cat_vol, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        pay = sql_data["payment"]
        fig_pay = px.pie(
            pay,
            names="payment_type",
            values="total_revenue",
            hole=0.45,
            title="Payment Value Share by Payment Type (R$)",
            labels={"payment_type": "Payment Type", "total_revenue": "Payment Value (R$)"},
        )
        fig_pay.update_traces(
            hovertemplate="<b>%{label}</b><br>Payment Value: R$ %{value:,.2f}<br>Share: %{percent}<extra></extra>"
        )
        st.plotly_chart(fig_pay, use_container_width=True)

    with col4:
        reg = sql_data["regional"].head(10)
        fig_reg = px.bar(
            reg,
            x="customer_state",
            y="total_revenue",
            color="avg_delivery_days",
            title="Top 10 States by Revenue (R$) & Avg Delivery Days",
            labels={
                "customer_state": "State",
                "total_revenue": "Revenue (R$)",
                "avg_delivery_days": "Avg Delivery (Days)",
            },
        )
        fig_reg.update_yaxes(tickprefix="R$ ")
        st.plotly_chart(fig_reg, use_container_width=True)

    with st.expander("View Monthly SQL Analytics Table"):
        monthly_display = sql_data["monthly"].rename(
            columns={
                "purchase_year_month": "Month",
                "total_orders": "Total Orders",
                "total_revenue": "Revenue (R$)",
                "avg_order_value": "Average Order Value (R$)",
            }
        )
        st.dataframe(monthly_display, use_container_width=True)


def render_sentiment_intelligence(filtered_sentiment: pd.DataFrame) -> None:
    """Section C: Hugging Face AI Sentiment Intelligence."""
    st.header("Customer Sentiment Intelligence (Hugging Face DistilBERT)")
    st.info(
        "Predicted sentiment is generated from written Portuguese review text using "
        "`lxyuan/distilbert-base-multilingual-cased-sentiments-student` on a stratified sample "
        "of 1,501 reviews (out of 42,370 text reviews; 56,040 reviews are star-only) to keep "
        "local CPU inference fast. Average confidence is softmax probability, not model accuracy, "
        "and text sentiment is distinct from star ratings."
    )

    if filtered_sentiment.empty:
        st.warning("No sentiment-analysed reviews match the selected filters.")
        return

    summary = compute_sentiment_summary(filtered_sentiment)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Reviews Analysed", f"{summary['total_analysed']:,}")
    c2.metric("Positive %", f"{summary['positive_pct']:.1f}%")
    c3.metric("Neutral %", f"{summary['neutral_pct']:.1f}%")
    c4.metric("Negative %", f"{summary['negative_pct']:.1f}%")
    c5.metric("Avg Confidence", f"{summary['avg_confidence']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            plot_sentiment_distribution(filtered_sentiment), use_container_width=True
        )
    with col2:
        st.plotly_chart(
            plot_sentiment_vs_review_score(filtered_sentiment), use_container_width=True
        )

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(
            plot_category_sentiment(filtered_sentiment, top_n=10),
            use_container_width=True,
        )
    with col4:
        st.plotly_chart(
            plot_confidence_distribution(filtered_sentiment), use_container_width=True
        )

    monthly_sent = (
        filtered_sentiment[filtered_sentiment["sentiment_label"] != "no_text"]
        .groupby(["purchase_year_month", "sentiment_label"], as_index=False)
        .size()
        .sort_values("purchase_year_month")
    )
    fig_trend = px.line(
        monthly_sent,
        x="purchase_year_month",
        y="size",
        color="sentiment_label",
        title="Monthly Customer Sentiment Trend",
        labels={"purchase_year_month": "Month", "size": "Reviews"},
    )
    st.plotly_chart(fig_trend, use_container_width=True)


def render_ml_insights(ml_report: dict[str, Any], ml_pipeline) -> None:
    """Section D: Scikit-learn ML Baseline Evaluation & HF Comparison."""
    st.header("Machine Learning Insights (Scikit-learn TF-IDF Baseline)")
    st.caption(ml_report["proxy_label_note"])

    best_name = ml_report["best_model"]
    best_metrics = ml_report["models"][best_name]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model (Macro-F1)", best_name.replace("_", " ").title())
    c2.metric("Test Accuracy", f"{best_metrics['accuracy']:.4f}")
    c3.metric("Macro Precision / Recall", f"{best_metrics['macro_precision']:.3f} / {best_metrics['macro_recall']:.3f}")
    c4.metric("Macro-F1 Score", f"{best_metrics['macro_f1']:.4f}")

    comp_rows = [
        {
            "Model": name,
            "Accuracy": m["accuracy"],
            "Macro Precision": m["macro_precision"],
            "Macro Recall": m["macro_recall"],
            "Macro-F1": m["macro_f1"],
            "Weighted-F1": m["weighted_f1"],
            "Train Time (s)": m["train_seconds"],
        }
        for name, m in ml_report["models"].items()
    ]
    st.subheader("Model Comparison on Unseen Test Set")
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        labels = best_metrics["labels"]
        cm = best_metrics["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {best_name}",
            labels={"x": "Predicted Label", "y": "Proxy True Label", "color": "Count"},
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.subheader("Classification Report (Best Model)")
        rep_df = pd.DataFrame(best_metrics["classification_report"]).T.round(3)
        st.dataframe(rep_df, use_container_width=True)

    hf_comp = ml_report.get("huggingface_comparison")
    if hf_comp:
        st.subheader("Scikit-learn Baseline vs. Phase 4 Hugging Face Model")
        hc1, hc2, hc3 = st.columns(3)
        hc1.metric("Model Agreement", f"{hf_comp['model_agreement_pct']}%")
        hc2.metric("Sklearn Inference (1,501 reviews)", f"{hf_comp['sklearn_inference_seconds']}s")
        hc3.metric("Sklearn vs HF Macro-F1 (Proxy)", f"{hf_comp['sklearn_vs_proxy_labels']['macro_f1']} vs {hf_comp['huggingface_vs_proxy_labels']['macro_f1']}")
        st.info(hf_comp["caveat"])

    st.subheader("Live Sentiment Prediction (Cached Scikit-learn Pipeline)")
    user_review = st.text_input(
        "Enter a Portuguese (or sample) review to test the trained ML model:",
        value="Produto excelente, entrega super rápida!",
    )
    if user_review.strip():
        pred = predict_reviews_ml([user_review], ml_pipeline)[0]
        conf_txt = (
            f" (confidence: {pred['confidence_score']:.2%})"
            if pred["confidence_score"] is not None
            else ""
        )
        st.success(f"Predicted Sentiment: **{pred['sentiment_label'].upper()}**{conf_txt}")


def render_review_explorer(filtered_sentiment: pd.DataFrame) -> None:
    """Section E: Privacy-safe Customer Review Explorer."""
    st.header("Customer Review Explorer")
    if filtered_sentiment.empty:
        st.warning("No reviews match the selected filters.")
        return

    search_term = st.text_input("Search inside review text (e.g. 'entrega', 'ótimo', 'defeito'):", value="")
    df = filtered_sentiment.copy()
    if search_term.strip():
        df = df[
            df["full_review_text"].str.contains(
                search_term.strip(), case=False, na=False
            )
        ]

    st.write(f"Showing **{min(len(df), 200):,}** of **{len(df):,}** matching reviews (customer IDs hidden for privacy).")
    display_cols = [
        "purchase_year_month",
        "product_category_name_english",
        "review_score",
        "sentiment_label",
        "confidence_score",
        "full_review_text",
    ]
    st.dataframe(
        df[display_cols].head(200).rename(
            columns={
                "purchase_year_month": "Month",
                "product_category_name_english": "Category",
                "review_score": "Star Rating",
                "sentiment_label": "AI Sentiment",
                "confidence_score": "Confidence",
                "full_review_text": "Review Text",
            }
        ),
        use_container_width=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Olist E-Commerce Customer Intelligence",
        page_icon="📊",
        layout="wide",
    )
    st.title("Olist E-Commerce Customer Intelligence Platform")
    st.caption(
        "End-to-end Data Analytics, DuckDB SQL, Hugging Face NLP & Scikit-learn ML Dashboard"
    )

    missing = check_required_artifacts()
    if missing:
        st.error(
            "Required data or model files are missing:\n- "
            + "\n- ".join(missing)
            + "\n\nPlease run Phases 2, 4, and 5 pipelines first."
        )
        return

    tables = load_processed_tables()
    orders_df = tables["orders"]
    reviews_df = tables["reviews"]
    sentiment_df = tables["sentiment"]

    # Sidebar Navigation & Interactive Filters
    st.sidebar.title("Navigation & Filters")
    section = st.sidebar.radio(
        "Select Section",
        [
            "Executive Overview",
            "Sales & Business Analytics",
            "Customer Sentiment Intelligence",
            "Machine Learning Insights",
            "Customer Review Explorer",
        ],
    )

    st.sidebar.markdown("---")
    min_dt = pd.to_datetime(orders_df["order_purchase_timestamp"]).min().to_pydatetime()
    max_dt = pd.to_datetime(orders_df["order_purchase_timestamp"]).max().to_pydatetime()
    date_range = st.sidebar.date_input(
        "Purchase Date Range", value=(min_dt.date(), max_dt.date()), min_value=min_dt.date(), max_value=max_dt.date()
    )
    if not isinstance(date_range, tuple) or len(date_range) != 2:
        date_range = (min_dt.date(), max_dt.date())

    status_options = ["delivered", "All Statuses"]
    selected_status = st.sidebar.selectbox("Order Status", status_options, index=0)
    status_param = None if selected_status == "All Statuses" else selected_status

    pay_options = sorted(orders_df["primary_payment_type"].fillna("unknown").unique().tolist())
    selected_payments = st.sidebar.multiselect(
        "Payment Type", options=pay_options, default=pay_options
    )

    cat_options = sorted(sentiment_df["product_category_name_english"].dropna().unique().tolist())
    selected_cats = st.sidebar.multiselect(
        "Product Categories (Sentiment/Reviews)", options=cat_options, default=[]
    )

    sent_options = sorted(sentiment_df["sentiment_label"].dropna().unique().tolist())
    selected_sents = st.sidebar.multiselect(
        "Predicted Sentiment", options=sent_options, default=sent_options
    )

    score_options = [1, 2, 3, 4, 5]
    selected_scores = st.sidebar.multiselect(
        "Star Review Score", options=score_options, default=score_options
    )

    filtered_orders = filter_orders_dataframe(
        orders_df,
        (pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])),
        status_param,
        selected_payments,
    )
    filtered_sentiment = filter_sentiment_dataframe(
        sentiment_df, selected_cats, selected_sents, selected_scores
    )

    filtered_review_count = int(
        reviews_df["order_id"].isin(filtered_orders["order_id"]).sum()
    )

    if section == "Executive Overview":
        render_executive_overview(
            filtered_orders,
            total_reviews_count=filtered_review_count,
        )
    elif section == "Sales & Business Analytics":
        sql_data = load_sql_analytics(order_status=status_param)
        render_sales_analytics(
            sql_data, status_label=selected_status
        )
    elif section == "Customer Sentiment Intelligence":
        render_sentiment_intelligence(filtered_sentiment)
    elif section == "Machine Learning Insights":
        ml_report = load_ml_report()
        ml_pipeline = get_cached_ml_pipeline()
        render_ml_insights(ml_report, ml_pipeline)
    elif section == "Customer Review Explorer":
        render_review_explorer(filtered_sentiment)


if __name__ == "__main__":
    main()
