"""Unit and Streamlit UI smoke tests for the inference engine and web application."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.predictor import DigitalFatigueEngine, UserProfileInput

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def test_engine_distinguishes_low_and_high_risk_profiles():
    engine = DigitalFatigueEngine()

    low_profile = UserProfileInput(
        age=35,
        gender="Male",
        relationship_status="Married",
        occupation_status="Salaried Worker",
        daily_usage_band="Less than an Hour",
        platforms=["YouTube"],
        purposeless_use=1,
        distracted_while_busy=1,
        restless_without_sm=1,
        social_comparison_freq=1,
        social_comparison_feeling=3,
        validation_seeking=1,
    )
    high_profile = UserProfileInput(
        age=20,
        gender="Female",
        relationship_status="Single",
        occupation_status="University Student",
        daily_usage_band="More than 5 hours",
        platforms=["Instagram", "TikTok", "Snapchat", "Facebook", "YouTube"],
        purposeless_use=5,
        distracted_while_busy=5,
        restless_without_sm=5,
        social_comparison_freq=5,
        social_comparison_feeling=1,
        validation_seeking=4,
    )

    low_res = engine.predict(low_profile)
    high_res = engine.predict(high_profile)

    assert low_res["risk_probability"] < 0.35
    assert high_res["risk_probability"] > 0.70
    assert high_res["predicted_fatigue_score"] > low_res["predicted_fatigue_score"] + 1.0
    assert len(high_res["recommended_actions"]) >= 1
    assert len(high_res["matched_rules"]) >= 1
    assert len(low_res["matched_rules"]) == 0


def test_streamlit_app_renders_cleanly_without_exceptions():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3
