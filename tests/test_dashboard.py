"""Headless smoke test of the Streamlit dashboard (needs results from a training run)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "results" / "predictions_test.csv").exists(), reason="run training first")
def test_dashboard_runs_without_errors_and_slider_changes_output():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    flagged_default = at.metric[0].value
    at.slider[0].set_value(7.0).run()
    assert not at.exception
    assert at.metric[0].value != flagged_default or flagged_default == "0"
