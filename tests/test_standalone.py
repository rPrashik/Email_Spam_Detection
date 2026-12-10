from email.message import EmailMessage
from pathlib import Path

import pytest
from pydantic import ValidationError

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
from frontend.standalone import DemoEngine, DemoLimit, DemoSession, dispatch, load_engine


def test_model_cache_reuses_fitted_model():
    assert load_engine() is load_engine()


def test_scoring_parity_and_session_isolation(predictor):
    engine = DemoEngine(predictor)
    session, other_session = DemoSession(), DemoSession()
    email = {"subject": "Synthetic subject", "body": "Test words"}
    manual = dispatch(session, engine, "POST", "/predict", json=email)
    batch = dispatch(session, engine, "POST", "/predict/batch", json={"emails": [email]})
    expected = predictor.predict(["Synthetic subject Test words"], "manual")[0]
    assert manual["decision_score"] == batch[0]["decision_score"] == expected["decision_score"]
    assert manual["predicted_class"] == expected["predicted_class"]
    assert session.analytics()["total"] == 2
    assert other_session.analytics()["total"] == 0
    assert other_session.history(1) == {"items": []}
    assert "Synthetic subject" not in repr(session.predictions)


def test_safe_eml_and_limits(predictor):
    engine, session = DemoEngine(predictor), DemoSession()

    def eml(data):
        return dispatch(session, engine, "POST", "/predict/eml", files={"file": ("demo.eml", data, "message/rfc822")})

    message = EmailMessage()
    message["Subject"] = "Synthetic EML"
    message.set_content("<p>Test body</p><script>ignored</script>", subtype="html")
    message.add_attachment("private test attachment", filename="test.txt")
    result = eml(message.as_bytes())
    assert result["body"].strip() == "Test body"
    assert "Test body" not in repr(session.predictions)
    with pytest.raises(DemoLimit, match="valid email"):
        eml(b"malformed")
    with pytest.raises(DemoLimit, match="256 KiB"):
        eml(b"x" * (256 * 1024 + 1))
    with pytest.raises(DemoLimit, match="character"):
        dispatch(session, engine, "POST", "/predict", json={"body": "x" * 10_001})
    with pytest.raises(ValidationError):
        dispatch(session, engine, "POST", "/predict", json={"body": " "})
    with pytest.raises(DemoLimit, match="between 1 and 20"):
        dispatch(session, engine, "POST", "/predict/batch", json={"emails": [{"body": "x"}] * 21})
    assert session.analytics()["total"] == 1


def test_demo_rate_limits_and_recovers(predictor):
    now = 0
    engine = DemoEngine(predictor, per_session=1, global_limit=2, clock=lambda: now)
    first, second, third = DemoSession(), DemoSession(), DemoSession()
    with engine.submission(first):
        with pytest.raises(DemoLimit, match="busy"):
            with engine.submission(second):
                pytest.fail("A second concurrent submission was admitted.")
    with pytest.raises(DemoLimit, match="limit reached"):
        with engine.submission(first):
            pytest.fail("Session quota bypassed.")
    with engine.submission(second):
        pass
    with pytest.raises(DemoLimit, match="limit reached"):
        with engine.submission(third):
            pytest.fail("Global quota bypassed.")
    now = 60
    with engine.submission(first):
        pass


def test_app_sessions_show_distinct_analytics():
    entrypoint = Path(__file__).resolve().parents[1] / "frontend" / "standalone.py"
    app = AppTest.from_file(entrypoint, default_timeout=15).run()
    assert not app.exception
    assert any("synthetic emails only" in banner.value for banner in app.warning)
    app.text_input(key="subject").set_value("Synthetic quote")
    next(button for button in app.button if button.label == "Analyze Email").click().run()
    assert not app.exception
    assert any(metric.label == "SVM decision score" for metric in app.metric)
    app.sidebar.radio[0].set_value("Analytics Dashboard").run()
    assert app.metric[0].value == "1"

    other = AppTest.from_file(entrypoint, default_timeout=15).run()
    other.sidebar.radio[0].set_value("Analytics Dashboard").run()
    assert not other.exception
    assert other.metric[0].value == "0"
