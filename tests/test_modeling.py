"""Unit tests for leakage prevention, feature engineering, and saved production models."""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, OUTCOME_LIKERT_COLS
from src.features import RAW_MODEL_FEATURES, HabitFeatureEngineer


def test_zero_outcome_leakage_in_model_features():
    forbidden = set(OUTCOME_LIKERT_COLS) | {
        "digital_fatigue_score",
        "high_digital_fatigue",
        "timestamp",
        "is_straight_liner",
    }
    assert forbidden.isdisjoint(set(RAW_MODEL_FEATURES))


def test_feature_engineer_stateless_transformation():
    sample = pd.DataFrame(
        [
            {
                "age": 22.0,
                "gender": "Female",
                "relationship_status": "Single",
                "occupation_status": "University Student",
                "daily_usage_hours": 4.5,
                "platform_count": 4,
                "purposeless_use": 4,
                "distracted_while_busy": 5,
                "restless_without_sm": 3,
                "social_comparison_freq": 4,
                "social_comparison_feeling": 2,
                "validation_seeking": 3,
                "platform_youtube": 1,
                "platform_facebook": 0,
                "platform_instagram": 1,
                "platform_discord": 1,
                "platform_snapchat": 0,
                "platform_pinterest": 0,
                "platform_twitter": 0,
                "platform_reddit": 0,
                "platform_tiktok": 1,
            }
        ]
    )
    fe = HabitFeatureEngineer()
    out = fe.fit_transform(sample)
    assert np.isclose(out.loc[0, "passive_habit_index"], 4.0)
    assert np.isclose(out.loc[0, "social_pressure_index"], 3.5)
    assert out.loc[0, "negative_comparison_flag"] == 1.0
    assert out.loc[0, "negative_comparison_intensity"] == 16.0
    assert out.loc[0, "shortform_visual_platform_count"] == 3.0


def test_saved_models_single_user_inference_with_missing_age():
    clf = joblib.load(MODELS_DIR / "best_classifier.joblib")
    reg = joblib.load(MODELS_DIR / "best_regressor.joblib")
    xgb_clf = joblib.load(MODELS_DIR / "xgb_classifier.joblib")
    xgb_reg = joblib.load(MODELS_DIR / "xgb_regressor.joblib")
    km_bundle = joblib.load(MODELS_DIR / "kmeans_persona.joblib")

    sample = pd.DataFrame(
        [
            {
                "age": np.nan,  # Ensure pipeline imputer handles missing values cleanly
                "gender": "Male",
                "relationship_status": "Single",
                "occupation_status": "University Student",
                "daily_usage_hours": 6.0,
                "platform_count": 5,
                "purposeless_use": 5,
                "distracted_while_busy": 5,
                "restless_without_sm": 4,
                "social_comparison_freq": 4,
                "social_comparison_feeling": 1,
                "validation_seeking": 4,
                "platform_youtube": 1,
                "platform_facebook": 1,
                "platform_instagram": 1,
                "platform_discord": 1,
                "platform_snapchat": 0,
                "platform_pinterest": 0,
                "platform_twitter": 0,
                "platform_reddit": 0,
                "platform_tiktok": 1,
            }
        ]
    )

    proba = float(clf.predict_proba(sample)[0, 1])
    score = float(np.clip(reg.predict(sample)[0], 1.0, 5.0))
    xgb_proba = float(xgb_clf.predict_proba(sample)[0, 1])
    xgb_score = float(np.clip(xgb_reg.predict(sample)[0], 1.0, 5.0))
    cluster_id = int(km_bundle["pipeline"].predict(sample[km_bundle["features"]])[0])

    assert 0.0 <= proba <= 1.0
    assert 1.0 <= score <= 5.0
    assert 0.0 <= xgb_proba <= 1.0
    assert 1.0 <= xgb_score <= 5.0
    assert cluster_id in km_bundle["persona_map"]


def test_xgboost_metrics_and_treeshap_artifacts():
    with open(MODELS_DIR / "model_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    assert "XGBoost" in metrics["classification"]["models"]
    assert "XGBoost Regressor" in metrics["regression"]["models"]
    xgb_xai = metrics["classification"]["xgboost_xai"]
    assert len(xgb_xai["global_shap_top12"]) >= 10
    assert xgb_xai["global_shap_top12"][0]["mean_abs_shap"] > 0.0


def test_association_rules_integrity():
    with open(MODELS_DIR / "association_rules.json", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_actionable_rules"] > 0
    assert len(data["top_rules"]) > 0
    for rule in data["top_rules"]:
        assert rule["lift"] >= 1.25
        assert rule["confidence"] >= 0.65
        assert rule["consequent"] not in rule["antecedents"]
