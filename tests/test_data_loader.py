"""Unit tests for raw data loading, quality auditing, and leakage-free cleaning."""

import numpy as np
import pandas as pd

from src.data_loader import KNOWN_PLATFORMS, audit_raw_data, clean_data, load_raw_data


def test_raw_data_dimensions_and_audit():
    df_raw = load_raw_data()
    assert df_raw.shape == (481, 21)

    audit = audit_raw_data(df_raw)
    assert audit["exact_duplicate_rows"] == 0
    assert audit["content_duplicate_rows_excl_timestamp"] == 0
    assert audit["duplicate_timestamps_distinct_users"] == 1
    assert audit["organization_typo_goverment_count"] == 10
    assert audit["missing_or_literal_na_organization_only"] == 30
    assert audit["implausible_age_row_indices"] == [256]
    assert 26.7 in [float(x) for x in audit["non_integer_age_values"]]


def test_clean_data_fixes_and_preserves_nans_for_pipeline():
    df_raw = load_raw_data()
    df = clean_data(df_raw)

    # Row count preserved (no destructive dropping)
    assert len(df) == 481

    # Implausible age=91 university student flagged as NaN (no premature imputation!)
    assert pd.isna(df.loc[256, "age"])
    # Fractional age 26.7 cleanly rounded to 27
    assert df.loc[382, "age"] == 27.0
    # Valid older respondents preserved (not mistakenly dropped by IQR)
    assert (df["age"] >= 45).sum() >= 30

    # Gender standardized to 3 clean categories
    assert set(df["gender"].unique()) == {"Female", "Male", "Other / Non-binary"}

    # Typo 'Goverment' eliminated and literal 'N/A' turned to NaN
    org_non_null = df["organization_type"].dropna()
    assert not org_non_null.str.contains("Goverment").any()
    assert not org_non_null.str.contains("N/A").any()
    assert df["organization_type"].isna().sum() == 30

    # All 9 binary platform indicators created cleanly
    for p in KNOWN_PLATFORMS:
        col = f"platform_{p.lower()}"
        assert col in df.columns
        assert set(df[col].unique()).issubset({0, 1})

    # Digital fatigue composite score bounds & binary target
    assert df["digital_fatigue_score"].between(1.0, 5.0).all()
    assert set(df["high_digital_fatigue"].unique()) == {0, 1}
