"""Data loading, raw quality auditing, and leakage-free deterministic cleaning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALL_LIKERT_COLS,
    DAILY_USAGE_ORDER,
    DAILY_USAGE_TO_HOURS,
    OUTCOME_LIKERT_COLS,
    RAW_DATA_PATH,
    RAW_TO_CLEAN_COLUMNS,
)

KNOWN_PLATFORMS = [
    "YouTube",
    "Facebook",
    "Instagram",
    "Discord",
    "Snapchat",
    "Pinterest",
    "Twitter",
    "Reddit",
    "TikTok",
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the original Kaggle survey CSV without losing literal 'N/A' tokens."""
    if not path.exists():
        raise FileNotFoundError(f"Ham veri dosyası bulunamadı: {path}")
    return pd.read_csv(path, keep_default_na=False)


def audit_raw_data(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Produce a structured quality audit report on the untouched raw survey."""
    df = df_raw.rename(columns=RAW_TO_CLEAN_COLUMNS).copy()
    age_num = pd.to_numeric(df["age"], errors="coerce")
    likert_df = df[ALL_LIKERT_COLS].apply(pd.to_numeric, errors="coerce")

    non_int_ages = df.loc[(age_num.notna()) & (age_num % 1 != 0), "age"].tolist()
    implausible_age_rows = df.loc[
        (age_num > 85) & (df["occupation_status"].str.strip() == "University Student")
    ].index.tolist()

    raw_genders = df["gender"].str.strip().value_counts().to_dict()
    non_standard_genders = {
        k: int(v) for k, v in raw_genders.items() if k not in ("Female", "Male")
    }

    org_na_only = int((df["organization_type"].str.strip() == "N/A").sum())
    org_na_any = int(
        df["organization_type"]
        .apply(lambda s: "N/A" in [x.strip() for x in str(s).split(",")])
        .sum()
    )
    org_typo_gov = int(df["organization_type"].str.contains("Goverment", na=False).sum())

    inconsistent_no_sm = int(
        (
            (df["uses_social_media"].str.strip() == "No")
            & (df["platforms"].str.strip() != "")
        ).sum()
    )

    exact_dups = int(df.duplicated().sum())
    content_dups = int(df.drop(columns=["timestamp"]).duplicated().sum())
    dup_timestamps = int(df["timestamp"].duplicated().sum())

    straight_liners = likert_df.index[likert_df.std(axis=1) == 0].tolist()

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "exact_duplicate_rows": exact_dups,
        "content_duplicate_rows_excl_timestamp": content_dups,
        "duplicate_timestamps_distinct_users": dup_timestamps,
        "missing_or_literal_na_organization_only": org_na_only,
        "missing_or_literal_na_organization_any": org_na_any,
        "organization_typo_goverment_count": org_typo_gov,
        "non_integer_age_values": non_int_ages,
        "implausible_age_row_indices": implausible_age_rows,
        "non_standard_gender_counts": non_standard_genders,
        "inconsistent_uses_sm_no_with_platforms": inconsistent_no_sm,
        "straight_lining_row_indices": straight_liners,
    }


def _standardize_gender(value: str) -> str:
    cleaned = str(value).strip().lower()
    if cleaned == "female":
        return "Female"
    if cleaned == "male":
        return "Male"
    return "Other / Non-binary"


def _clean_organization(value: str) -> str | float:
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    cleaned_parts = []
    for part in parts:
        if part == "N/A":
            continue
        if part == "Goverment":
            part = "Government"
        if part not in cleaned_parts:
            cleaned_parts.append(part)
    if not cleaned_parts:
        return np.nan
    return ", ".join(cleaned_parts)


def clean_data(
    df_raw: pd.DataFrame,
    high_fatigue_threshold: float = 3.5,
) -> pd.DataFrame:
    """Apply deterministic, leakage-free cleaning rules to the raw survey.

    Note: Statistical imputations (e.g., median imputation for implausible age=91
    and mode/constant imputation for missing organization_type) are intentionally
    NOT performed here so that Scikit-Learn Pipelines fit imputers exclusively on
    training folds without data leakage.
    """
    df = df_raw.rename(columns=RAW_TO_CLEAN_COLUMNS).copy()

    # Strip whitespace across all string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Parse timestamp cleanly
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Clean numeric Likert columns
    for col in ALL_LIKERT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # Clean age: round fractional age (26.7 -> 27), flag implausible age (>85 university student) as NaN
    age_numeric = pd.to_numeric(df["age"], errors="coerce")
    implausible_mask = (age_numeric > 85) & (
        df["occupation_status"] == "University Student"
    )
    age_numeric = age_numeric.mask(implausible_mask, np.nan)
    df["age"] = age_numeric.round().astype("Float64")

    # Standardize noisy free-text gender values
    df["gender"] = df["gender"].apply(_standardize_gender)

    # Fix 'Goverment' typo and turn literal 'N/A' into true NaN
    df["organization_type"] = df["organization_type"].apply(_clean_organization)

    # Parse primary organization for clean univariate EDA
    df["primary_organization"] = df["organization_type"].apply(
        lambda x: x.split(",")[0].strip() if pd.notna(x) else np.nan
    )

    # Track logical inconsistency where uses_social_media == 'No' despite active platforms
    df["uses_social_media_raw"] = df["uses_social_media"]
    df["uses_social_media"] = np.where(
        df["platforms"].str.len() > 0, "Yes", df["uses_social_media"]
    )

    # Ordered daily usage duration & numeric midpoint proxy
    df["daily_usage_band"] = pd.Categorical(
        df["daily_usage_band"], categories=DAILY_USAGE_ORDER, ordered=True
    )
    df["daily_usage_hours"] = (
        df["daily_usage_band"].astype(str).map(DAILY_USAGE_TO_HOURS)
    )

    # Multi-hot encode individual platforms & count total active platforms
    platform_sets = df["platforms"].apply(
        lambda s: {p.strip() for p in str(s).split(",") if p.strip()}
    )
    df["platform_count"] = platform_sets.apply(len)
    for platform in KNOWN_PLATFORMS:
        col_name = f"platform_{platform.lower()}"
        df[col_name] = platform_sets.apply(lambda ps, p=platform: int(p in ps))

    # Composite Digital Fatigue Score (mean of the 6 validated cognitive/mental/sleep items, scale 1-5)
    df["digital_fatigue_score"] = df[OUTCOME_LIKERT_COLS].astype(float).mean(axis=1)
    df["high_digital_fatigue"] = (
        df["digital_fatigue_score"] >= high_fatigue_threshold
    ).astype(int)

    # Flag straight-lining respondents (std == 0 across all 12 Likert items) for sensitivity analysis
    df["is_straight_liner"] = (
        df[ALL_LIKERT_COLS].astype(float).std(axis=1) == 0
    ).astype(int)

    return df
