"""Leakage-free feature engineering and preprocessing pipelines for modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import HABIT_LIKERT_COLS
from src.data_loader import KNOWN_PLATFORMS

PLATFORM_COLS = [f"platform_{p.lower()}" for p in KNOWN_PLATFORMS]

# Strictly habit & demographic inputs available before knowing well-being outcomes
RAW_MODEL_FEATURES = (
    ["age", "gender", "relationship_status", "occupation_status", "daily_usage_hours", "platform_count"]
    + HABIT_LIKERT_COLS
    + PLATFORM_COLS
)

ENGINEERED_NUMERIC_FEATURES = [
    "passive_habit_index",
    "social_pressure_index",
    "negative_comparison_flag",
    "negative_comparison_intensity",
    "shortform_visual_platform_count",
    "usage_x_distraction",
    "usage_per_platform",
]

BASE_NUMERIC_FEATURES = ["age", "daily_usage_hours", "platform_count"] + HABIT_LIKERT_COLS
CATEGORICAL_FEATURES = ["gender", "relationship_status", "occupation_status"]

ALL_NUMERIC_AFTER_FE = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES


class HabitFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, row-wise domain feature engineering inside a Scikit-Learn Pipeline.

    Computes interaction and behavioral composite indices strictly from input
    features so zero statistics leak across CV folds or train/test splits.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        df = X.copy()

        # Ensure numeric types for arithmetic safety
        for col in BASE_NUMERIC_FEATURES + PLATFORM_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 1. Compulsive / passive habit composite (Q9, Q10, Q11)
        df["passive_habit_index"] = (
            df["purposeless_use"]
            + df["distracted_while_busy"]
            + df["restless_without_sm"]
        ) / 3.0

        # 2. Social comparison & validation pressure composite (Q15, Q17)
        df["social_pressure_index"] = (
            df["social_comparison_freq"] + df["validation_seeking"]
        ) / 2.0

        # 3. Non-linear signal from bipolar Q16 (1-2 = felt negative about comparisons)
        df["negative_comparison_flag"] = (df["social_comparison_feeling"] <= 2).astype(float)

        # 4. Interaction: frequent social comparison amplified by negative emotional reaction
        df["negative_comparison_intensity"] = df["social_comparison_freq"] * (
            6.0 - df["social_comparison_feeling"]
        )

        # 5. High-stimulation visual/short-form/real-time platform count (domain grouping)
        df["shortform_visual_platform_count"] = (
            df["platform_tiktok"]
            + df["platform_instagram"]
            + df["platform_snapchat"]
            + df["platform_discord"]
        )

        # 6. Exposure x distraction amplification
        df["usage_x_distraction"] = df["daily_usage_hours"] * df["distracted_while_busy"]

        # 7. Average daily hours concentrated per active platform
        df["usage_per_platform"] = df["daily_usage_hours"] / np.maximum(
            df["platform_count"], 1.0
        )

        return df


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer fitted exclusively inside training folds."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    plat_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="constant", fill_value=0))]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), ALL_NUMERIC_AFTER_FE),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
            ("plat", plat_pipeline, PLATFORM_COLS),
        ],
        remainder="drop",
    )


def build_full_pipeline(estimator, scale_numeric: bool = True) -> Pipeline:
    """Wrap feature engineering, preprocessing, and estimator in one atomic Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineer", HabitFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )


ENGINEERED_LABELS_TR: dict[str, str] = {
    "passive_habit_index": "Pasif & Kompulsif Alışkanlık İndeksi",
    "social_pressure_index": "Sosyal Baskı & Onay İndeksi",
    "negative_comparison_flag": "Olumsuz Kıyaslama Duygusu (Bayrak)",
    "negative_comparison_intensity": "Olumsuz Kıyaslama Yoğunluğu",
    "shortform_visual_platform_count": "Görsel / Kısa Video Platform Sayısı",
    "usage_x_distraction": "Ekran Süresi × Dikkat Dağılması",
    "usage_per_platform": "Platform Başına Günlük Süre",
}

CAT_VALUE_LABELS_TR: dict[str, str] = {
    "gender_Female": "Cinsiyet: Kadın",
    "gender_Male": "Cinsiyet: Erkek",
    "gender_Other / Non-binary": "Cinsiyet: Diğer",
    "relationship_status_Single": "İlişki: Bekar",
    "relationship_status_In a relationship": "İlişki: İlişkisi Var",
    "relationship_status_Married": "İlişki: Evli",
    "relationship_status_Divorced": "İlişki: Boşanmış",
    "occupation_status_University Student": "Üniversite Öğrencisi",
    "occupation_status_Salaried Worker": "Maaşlı Çalışan",
    "occupation_status_School Student": "Lise / Okul Öğrencisi",
    "occupation_status_Retired": "Emekli",
}


def label_transformed_feature_tr(raw_name: str, base_labels_tr: dict[str, str]) -> str:
    """Convert a ColumnTransformer feature name (num__/cat__/plat__) to clean Turkish."""
    clean = raw_name
    for prefix in ("num__", "cat__", "plat__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break
    if clean in base_labels_tr:
        return base_labels_tr[clean]
    if clean in ENGINEERED_LABELS_TR:
        return ENGINEERED_LABELS_TR[clean]
    if clean in CAT_VALUE_LABELS_TR:
        return CAT_VALUE_LABELS_TR[clean]
    if clean.startswith("platform_"):
        plat = clean.replace("platform_", "")
        display = "YouTube" if plat == "youtube" else "TikTok" if plat == "tiktok" else plat.capitalize()
        return f"Platform: {display}"
    return clean
