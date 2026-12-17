# E-Commerce Customer Intelligence Platform

An end-to-end Data Analytics, DuckDB SQL, NLP, and Machine Learning platform built on the **Brazilian Olist E-Commerce Public Dataset**. It transforms raw relational CSVs into a DuckDB SQL analytics layer, multilingual Portuguese sentiment intelligence (Hugging Face Transformers), a TF-IDF + Scikit-learn classification baseline, and an interactive Streamlit + Plotly dashboard.

---

## 1. Business Problem

E-commerce marketplaces generate massive volumes of transactional, payment, delivery, and customer review data across disconnected tables. Without a unified analytical pipeline, business teams struggle to answer core questions:
- Which product categories drive the highest revenue vs. highest order volume?
- How do delivery delays impact customer star ratings?
- What is the true emotional tone inside tens of thousands of Portuguese customer reviews?

---

## 2. Project Objectives

1. Build a clean, grain-safe ETL pipeline (`src/data_processing.py`) that avoids 1-to-many join fan-out.
2. Implement an in-process DuckDB SQL analytics layer (`src/sql_analytics.py`) for KPIs, trends, categories, payments, and regional performance.
3. Apply a pretrained multilingual Hugging Face Transformer (`src/sentiment_analysis.py`) to Portuguese customer reviews.
4. Train and evaluate a Scikit-learn TF-IDF baseline (`src/ml_model.py`) and compare it fairly against the pretrained Transformer.
5. Deliver a responsive, privacy-safe Streamlit + Plotly dashboard (`app.py`) backed by unit and integration tests (`tests/`).

---

## 3. Technology Stack

- **Language:** Python `3.12.3`
- **Data Engineering:** Pandas, NumPy, PyArrow (Parquet)
- **SQL Analytics:** DuckDB
- **NLP / AI:** Hugging Face `transformers`, PyTorch, SentencePiece
- **Machine Learning:** Scikit-learn, Joblib
- **Dashboard & Visualization:** Streamlit, Plotly
- **Testing & Exploration:** Pytest, Jupyter Notebook

---

## 4. Architecture Diagram

```mermaid
flowchart LR
    A["data/raw/*.csv\n(9 Olist CSVs)"] --> B["src/data_processing.py\nClean, Parse Dates, Aggregate"]
    B --> C["data/processed/\norders_master.parquet\norder_items_enriched.parquet\nreviews_clean.parquet"]
    C --> D["src/sql_analytics.py\nDuckDB SQL Views"]
    C --> E["src/sentiment_analysis.py\nHugging Face DistilBERT Multilingual"]
    E --> F["data/processed/reviews_sentiment.parquet"]
    C --> G["src/ml_model.py\nTF-IDF + Logistic Regression"]
    F --> G
    G --> H["models/\nsentiment_ml_pipeline.joblib\nml_evaluation_report.json"]
    D --> I["app.py\nStreamlit + Plotly Dashboard"]
    F --> I
    H --> I
```

---

## 5. Project Folder Structure

```text
ecommerce-customer-intelligence/
├── data/
│   ├── raw/                  # 9 Olist Kaggle CSVs (gitignored)
│   └── processed/            # Cleaned Parquet tables (gitignored)
├── models/                   # Persisted Scikit-learn pipeline, TF-IDF & JSON report
├── notebooks/
│   └── exploratory_analysis.ipynb
├── screenshots/              # 10 genuine Streamlit dashboard screenshots (organized by section)
├── src/
│   ├── __init__.py
│   ├── data_processing.py    # Phase 2: ETL & feature engineering
│   ├── sql_analytics.py      # Phase 3: DuckDB SQL analytics
│   ├── sentiment_analysis.py # Phase 4: Hugging Face DistilBERT sentiment
│   └── ml_model.py           # Phase 5: TF-IDF + Scikit-learn baseline
├── tests/                    # Pytest unit & AppTest integration suite
├── app.py                    # Phase 6: Streamlit + Plotly dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 6. Dataset Source & Description

- **Source:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Files Used (9 CSVs):** `olist_orders_dataset.csv` (`99,441` rows), `olist_order_items_dataset.csv` (`112,650` rows), `olist_order_payments_dataset.csv` (`103,886` rows), `olist_order_reviews_dataset.csv` (`99,224` rows), `olist_customers_dataset.csv` (`99,441` rows), `olist_products_dataset.csv` (`32,951` rows), `olist_sellers_dataset.csv` (`3,095` rows), `olist_geolocation_dataset.csv` (`1,000,163` rows), `product_category_name_translation.csv` (`71` rows).

---

## 7. Data Cleaning & Analysis Methodology

- **Grain Separation:** Payments and items are aggregated to `order_id` before joining into `orders_master.parquet` (`99,441` rows) to prevent revenue double-counting.
- **Missing Values & Deduplication:** `814` duplicate `review_id` rows removed (`98,410` unique reviews); optional review titles/messages combined into `full_review_text` without dropping star-only reviews; missing product categories mapped to `Unknown` and translated to English.
- **Feature Engineering:** `purchase_year_month`, `delivery_days`, and `is_late_delivery`.

---

## 8. DuckDB SQL Analytics

[`src/sql_analytics.py`](src/sql_analytics.py) registers zero-copy SQL views over the processed Parquet tables and computes KPIs, monthly revenue trends, top categories by revenue (`SUM(price)`) and order volume (`COUNT(DISTINCT order_id)`), payment type shares, review distributions, and state-level delivery performance.

---

## 9. Hugging Face Sentiment Analysis

- **Model:** `lxyuan/distilbert-base-multilingual-cased-sentiments-student` (supports Portuguese + 100+ languages; outputs `positive`, `neutral`, `negative`).
- **Sampling & Batch Inference (`1,501` stratified Portuguese reviews):** Out of `98,410` unique reviews, `42,370` contain written Portuguese text (`56,040` are star-only). A stratified sample of `1,501` reviews across 1★–5★ ratings was processed in batches of 32 for fast local CPU execution (full-dataset inference is supported via `max_reviews=None`).
- **Results:** `60.09%` Positive | `6.06%` Neutral | `33.84%` Negative | Avg Confidence: `0.6568` *(softmax probability, not model accuracy)*.

---

## 10. Scikit-learn ML Model & Evaluation

- **Dataset:** `42,370` non-empty Portuguese reviews (`33,896` train / `8,474` test, stratified).
- **Pipeline:** `TfidfVectorizer(ngram_range=(1, 2), max_features=20000)` + classifier inside `sklearn.pipeline.Pipeline` to prevent data leakage.
- **Test Results:**
  - **Logistic Regression (`class_weight="balanced"` — Selected):** Accuracy `0.8056`, **Macro-F1 `0.6742`**, Macro Precision `0.6658`, Macro Recall `0.7031`
  - **Linear SVC (`class_weight="balanced"`):** Accuracy `0.8344`, Macro-F1 `0.6545`
  - **Multinomial Naive Bayes:** Accuracy `0.8525`, Macro-F1 `0.5820`
- **Comparison with Phase 4 Hugging Face (`1,501` reviews):** `64.89%` label agreement; Scikit-learn inference ran in `0.0247s`.

---

## 11. Dashboard Screenshots

### Executive Overview
![Executive Overview](screenshots/01_executive_overview.png)

### Sales & Business Analytics
![Sales Analytics](screenshots/02_sales_analytics/02_01_sales_analytics.png)
![Payment and State Analysis](screenshots/02_sales_analytics/02_02_payment_and_state_analysis.png)

### Customer Sentiment Intelligence
![Customer Sentiment 1](screenshots/03_customer_sentiment/03_01_customer_sentiment.png)
![Customer Sentiment 2](screenshots/03_customer_sentiment/03_02_customer_sentiment.png)

### Machine Learning Insights
![Machine Learning 1](screenshots/04_machine_learning/04_01_machine_learning.png)
![Machine Learning 2](screenshots/04_machine_learning/04_02_machine_learning.png)

### Customer Review Explorer
![Review Explorer 1](screenshots/05_customer_review_explorer/05_01_review_explorer.png)
![Review Explorer 2](screenshots/05_customer_review_explorer/05_02_review_explorer.png)
![Review Explorer 3](screenshots/05_customer_review_explorer/05_03_review_explorer.png)

---

## 12. Installation & How to Run

```powershell
# 1. Create and activate virtual environment (Python 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place the 9 Olist Kaggle CSV files inside data/raw/

# 4. Run pipelines
python -m src.data_processing
python -m src.sql_analytics
python -m src.sentiment_analysis
python -m src.ml_model

# 5. Run tests and launch dashboard
pytest tests/ -v
streamlit run app.py --server.headless true
```

---

## 13. Actual Project Findings

- **Delivered Orders:** `96,478` | **Total Revenue:** `R$ 15,422,461.77` | **AOV:** `R$ 159.85` | **Unique Customers:** `96,096`
- **Top Revenue Category:** `Health Beauty` (`R$ 1,233,131.72`) | **Top Volume Category:** `Bed Bath Table` (`9,272` orders) *(All monetary values are in Brazilian Reais, `R$`.)*
- **Delivery Impact:** 1-star delivered orders averaged `21.36` delivery days vs. `10.67` days for 5-star orders.
- **Payment Mix:** Credit card drives `78.47%` of delivered revenue; Boleto drives `17.96%`.

---

## 14. Limitations & Future Improvements

- **Proxy-Label Limitation:** Scikit-learn models were trained on star-rating-derived proxy labels (`1–2` Neg, `3` Neu, `4–5` Pos), not independent human text annotations.
- **Sampling for CPU Speed:** Hugging Face inference was run on a stratified sample of `1,501` reviews (`max_reviews=None` runs all `42,370` reviews).
- **Future Work:** Fine-tune a Portuguese Transformer (e.g., BERTimbau) on human-labeled e-commerce reviews and add automated CI/CD via GitHub Actions.

---

## 15. Author & License

- **Author:** Amritansh Kumar Pandey
- **Professional Focus:** Data Science | Data Engineering | AI/ML
- **Technologies:** Python 3.12, Pandas, NumPy, DuckDB, Hugging Face Transformers, Scikit-learn, Streamlit, and Plotly
- **License:** MIT License — This project is open-source under the MIT License. See the [LICENSE](LICENSE) file for details.
