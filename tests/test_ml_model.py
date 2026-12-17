"""Unit tests for the Scikit-learn ML sentiment classification module."""

from pathlib import Path
import pandas as pd
import pytest

from src.ml_model import (
    clean_text_for_ml,
    evaluate_predictions,
    load_ml_pipeline,
    predict_reviews_ml,
    prepare_ml_dataset,
    score_to_proxy_sentiment,
    train_and_evaluate,
)


def test_clean_text_for_ml_handles_missing_and_urls() -> None:
    """Missing values become empty string and URLs/whitespace are normalized."""
    assert clean_text_for_ml(None) == ""
    assert clean_text_for_ml("   ") == ""
    assert clean_text_for_ml("Não gostei! https://example.com  ") == "não gostei!"


def test_score_to_proxy_sentiment_mapping() -> None:
    """Star ratings map to negative (1-2), neutral (3), positive (4-5)."""
    assert score_to_proxy_sentiment(1) == "negative"
    assert score_to_proxy_sentiment(2) == "negative"
    assert score_to_proxy_sentiment(3) == "neutral"
    assert score_to_proxy_sentiment(4) == "positive"
    assert score_to_proxy_sentiment(5) == "positive"
    with pytest.raises(ValueError):
        score_to_proxy_sentiment(float("nan"))


def test_prepare_ml_dataset_missing_file_raises(tmp_path: Path) -> None:
    """Missing reviews_clean.parquet raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        prepare_ml_dataset(tmp_path / "missing.parquet")


def test_train_save_load_and_predict(tmp_path: Path) -> None:
    """End-to-end training, saving, loading, evaluation, and prediction on synthetic data."""
    rows = []
    for _ in range(15):
        rows.append({"review_score": 5, "full_review_text": "Produto excelente adorei entrega rápida"})
        rows.append({"review_score": 1, "full_review_text": "Péssimo produto quebrado não chegou"})
        rows.append({"review_score": 3, "full_review_text": "Produto razoável entrega normal"})
    df = pd.DataFrame(rows)
    reviews_path = tmp_path / "reviews_clean.parquet"
    df.to_parquet(reviews_path, index=False)

    models_dir = tmp_path / "models"
    report = train_and_evaluate(
        reviews_path=reviews_path,
        hf_path=tmp_path / "nonexistent_hf.parquet",
        models_dir=models_dir,
        test_size=0.2,
        random_state=42,
    )

    assert report["best_model"] in {"logistic_regression", "multinomial_nb", "linear_svc"}
    assert (models_dir / "sentiment_ml_pipeline.joblib").exists()
    assert (models_dir / "tfidf_vectorizer.joblib").exists()
    assert (models_dir / "ml_evaluation_report.json").exists()

    loaded = load_ml_pipeline(models_dir / "sentiment_ml_pipeline.joblib")
    preds = predict_reviews_ml(["", None, "Produto excelente", "Péssimo"], loaded)
    assert preds[0]["sentiment_label"] == "no_text"
    assert preds[1]["sentiment_label"] == "no_text"
    assert preds[2]["sentiment_label"] in {"negative", "neutral", "positive"}
    assert preds[3]["sentiment_label"] in {"negative", "neutral", "positive"}


def test_evaluate_predictions_metrics() -> None:
    """Verify accuracy, macro-F1, and confusion matrix shapes."""
    y_true = ["negative", "neutral", "positive", "positive"]
    y_pred = ["negative", "neutral", "positive", "negative"]
    res = evaluate_predictions(y_true, y_pred)
    assert res["accuracy"] == pytest.approx(0.75)
    assert 0.0 <= res["macro_f1"] <= 1.0
    assert len(res["confusion_matrix"]) == 3
