"""Integration and Streamlit AppTest smoke tests."""

import importlib
import re
from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_all_project_modules_importable() -> None:
    """Ensure every core module and Streamlit app imports without errors."""
    module_names = [
        "src.data_processing",
        "src.sql_analytics",
        "src.sentiment_analysis",
        "src.ml_model",
        "app",
    ]
    for mod_name in module_names:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_streamlit_app_renders_without_exception() -> None:
    """Boot app.py via Streamlit AppTest and verify Executive Overview renders cleanly."""
    if not Path("data/processed/orders_master.parquet").exists():
        return
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert "Olist" in at.title[0].value


def test_dashboard_uses_brl_currency_consistently() -> None:
    """Verify app.py uses R$ consistently and does not contain misleading ₹ labels."""
    app_text = (Path(__file__).resolve().parent.parent / "app.py").read_text(
        encoding="utf-8"
    )
    assert "R$" in app_text
    assert "₹" not in app_text


def test_readme_screenshot_paths_exist() -> None:
    """Verify every screenshot image embedded in README.md exists on disk."""
    root = Path(__file__).resolve().parent.parent
    readme_text = (root / "README.md").read_text(encoding="utf-8")
    image_paths = re.findall(r"!\[[^\]]*\]\((screenshots/[^)]+)\)", readme_text)
    assert len(image_paths) == 10
    for rel_path in image_paths:
        assert (root / rel_path).is_file(), f"Missing screenshot: {rel_path}"
