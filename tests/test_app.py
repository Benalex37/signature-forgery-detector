"""The Streamlit app runs end to end in demo mode (skipped until the models are trained)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _app():
    from src.predict import models_available

    if not models_available() or not (ROOT / "data" / "demo" / "demo_A_reference.png").exists():
        pytest.skip("models or demo data not available")
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)


def test_app_demo_mode_gives_a_verdict():
    at = _app().run()
    assert not at.exception
    page = " ".join(m.value for m in at.markdown)
    assert "GENUINE" in page or "FORGED" in page
    assert any("Why?" in m.value for m in at.markdown)


def test_app_warns_when_the_threshold_is_moved_next_to_the_score():
    from src.predict import predict

    at = _app().run()
    # the app's default demo pair, scored directly to know where to put the threshold
    demo = ROOT / "data" / "demo"
    prob = predict([str(demo / "demo_A_reference.png")], str(demo / "demo_A_forged.png")).probabilities["Combined"]
    at.slider(key="thr_Combined").set_value(round(min(prob + 0.05, 1.0), 2)).run()
    assert not at.exception
    assert any("Borderline" in w.value for w in at.warning)
