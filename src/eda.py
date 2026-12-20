"""Stage 2: Exploratory Data Analysis (EDA), statistical tests, and visual reporting."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    ALL_LIKERT_COLS,
    CLEAN_DATA_PATH,
    COL_LABELS_TR,
    DAILY_USAGE_ORDER,
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    HABIT_LIKERT_COLS,
    OUTCOME_LIKERT_COLS,
)
from src.data_loader import KNOWN_PLATFORMS, audit_raw_data, clean_data, load_raw_data

# Publication-quality theme
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
PALETTE_PRIMARY = "#1f4e79"
PALETTE_ACCENT = "#d9534f"
PALETTE_TEAL = "#2a9d8f"
PALETTE_GOLD = "#e9c46a"
PALETTE_SLATE = "#455a64"


def compute_cronbach_alpha(df_items: pd.DataFrame) -> float:
    """Compute Cronbach's Alpha internal consistency coefficient."""
    items = df_items.astype(float).dropna()
    k = items.shape[1]
    item_vars = items.var(ddof=1).sum()
    total_var = items.sum(axis=1).var(ddof=1)
    if total_var == 0 or k <= 1:
        return 0.0
    return float((k / (k - 1)) * (1.0 - item_vars / total_var))


def run_statistical_tests(df: pd.DataFrame) -> dict[str, Any]:
    """Run non-parametric & correlation hypothesis tests on cleaned EDA data."""
    # 1. Kruskal-Wallis: Digital fatigue across daily usage bands
    usage_groups = [
        grp["digital_fatigue_score"].dropna().values
        for _, grp in df.groupby("daily_usage_band", observed=True)
    ]
    kw_usage_stat, kw_usage_p = stats.kruskal(*usage_groups)

    # 2. Kruskal-Wallis: Digital fatigue across occupation groups
    occ_groups = [
        grp["digital_fatigue_score"].dropna().values
        for _, grp in df.groupby("occupation_status")
    ]
    kw_occ_stat, kw_occ_p = stats.kruskal(*occ_groups)

    # 3. Spearman correlations of habit features with digital_fatigue_score
    spearman_results = {}
    corr_cols = ["age", "daily_usage_hours", "platform_count"] + HABIT_LIKERT_COLS
    for col in corr_cols:
        valid = df[[col, "digital_fatigue_score"]].dropna()
        rho, pval = stats.spearmanr(valid[col], valid["digital_fatigue_score"])
        spearman_results[col] = {
            "rho": round(float(rho), 4),
            "p_value": float(pval),
        }

    # 4. Mann-Whitney U for each platform (users vs non-users on fatigue & sleep)
    platform_effects = {}
    for platform in KNOWN_PLATFORMS:
        col = f"platform_{platform.lower()}"
        users = df.loc[df[col] == 1, "digital_fatigue_score"]
        non_users = df.loc[df[col] == 0, "digital_fatigue_score"]
        u_stat, p_val = stats.mannwhitneyu(users, non_users, alternative="two-sided")

        sleep_u = df.loc[df[col] == 1, "sleep_issues"].astype(float)
        sleep_nu = df.loc[df[col] == 0, "sleep_issues"].astype(float)
        _, sleep_p = stats.mannwhitneyu(sleep_u, sleep_nu, alternative="two-sided")

        platform_effects[platform] = {
            "user_count": int(len(users)),
            "user_pct": round(float(len(users) / len(df) * 100), 1),
            "mean_fatigue_users": round(float(users.mean()), 3),
            "mean_fatigue_non_users": round(float(non_users.mean()), 3),
            "fatigue_diff": round(float(users.mean() - non_users.mean()), 3),
            "fatigue_p_value": float(p_val),
            "mean_sleep_users": round(float(sleep_u.mean()), 3),
            "mean_sleep_non_users": round(float(sleep_nu.mean()), 3),
            "sleep_p_value": float(sleep_p),
        }

    return {
        "cronbach_alpha_outcome_6items": round(
            compute_cronbach_alpha(df[OUTCOME_LIKERT_COLS]), 4
        ),
        "cronbach_alpha_habit_5items_excl_q16": round(
            compute_cronbach_alpha(
                df[[c for c in HABIT_LIKERT_COLS if c != "social_comparison_feeling"]]
            ),
            4,
        ),
        "kruskal_usage_vs_fatigue": {
            "H_stat": round(float(kw_usage_stat), 3),
            "p_value": float(kw_usage_p),
        },
        "kruskal_occupation_vs_fatigue": {
            "H_stat": round(float(kw_occ_stat), 3),
            "p_value": float(kw_occ_p),
        },
        "spearman_vs_fatigue": spearman_results,
        "platform_effects": platform_effects,
    }


def _plot_demographics_and_age(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel A: Bimodal age distribution (raw age to highlight outlier=91)
    raw_age = pd.to_numeric(df_raw["1. What is your age?"], errors="coerce")
    q1, q3 = raw_age.quantile([0.25, 0.75])
    iqr_upper = q3 + 1.5 * (q3 - q1)

    sns.histplot(
        raw_age[raw_age <= 75],
        bins=24,
        kde=True,
        color=PALETTE_PRIMARY,
        alpha=0.75,
        ax=axes[0],
        label="Geçerli Katılımcılar (13–69 yaş)",
    )
    axes[0].axvline(
        iqr_upper,
        color=PALETTE_GOLD,
        linestyle="--",
        linewidth=2,
        label=f"Klasik IQR Üst Sınırı ({iqr_upper:.1f})",
    )
    axes[0].scatter(
        [91], [2], color=PALETTE_ACCENT, s=110, zorder=5, label="Hatalı Aykırı Değer (91 yaş, Öğrenci)"
    )
    axes[0].annotate(
        "91 yaş (Üniv. Öğrencisi)\n→ NaN olarak işaretlendi",
        xy=(91, 2),
        xytext=(58, 35),
        arrowprops=dict(arrowstyle="->", color=PALETTE_ACCENT, lw=1.5),
        fontsize=9,
        fontweight="bold",
        color=PALETTE_ACCENT,
    )
    axes[0].set_title("Yaş Dağılımı (Çift Modlu Yapı ve Aykırı Değer)", fontweight="bold")
    axes[0].set_xlabel("Yaş")
    axes[0].set_ylabel("Katılımcı Sayısı")
    axes[0].legend(fontsize=8.5, loc="upper right")

    # Panel B: Gender (cleaned)
    gender_counts = df_clean["gender"].value_counts()
    colors_g = [PALETTE_PRIMARY, PALETTE_TEAL, PALETTE_GOLD]
    bars = axes[1].bar(gender_counts.index, gender_counts.values, color=colors_g[: len(gender_counts)])
    for bar in bars:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 4,
            f"{int(h)}\n(%{h / len(df_clean) * 100:.1f})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_title("Cinsiyet Dağılımı (Standartlaştırılmış)", fontweight="bold")
    axes[1].set_ylabel("Katılımcı Sayısı")
    axes[1].set_ylim(0, gender_counts.max() * 1.18)
    axes[1].tick_params(axis="x", rotation=10)

    # Panel C: Occupation status
    occ_counts = df_clean["occupation_status"].value_counts()
    occ_labels_tr = {
        "University Student": "Üniversite Öğrencisi",
        "Salaried Worker": "Maaşlı Çalışan",
        "School Student": "Lise / Okul Öğrencisi",
        "Retired": "Emekli",
    }
    occ_idx = [occ_labels_tr.get(k, k) for k in occ_counts.index]
    bars_o = axes[2].barh(occ_idx[::-1], occ_counts.values[::-1], color=PALETTE_SLATE)
    for bar in bars_o:
        w = bar.get_width()
        axes[2].text(
            w + 4,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w)} (%{w / len(df_clean) * 100:.1f})",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[2].set_title("Meslek / Öğrenim Durumu Dağılımı", fontweight="bold")
    axes[2].set_xlabel("Katılımcı Sayısı")
    axes[2].set_xlim(0, occ_counts.max() * 1.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_demographics_and_age_bimodal.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_usage_and_platforms(df_clean: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))

    # Panel A: Daily usage distribution
    usage_tr = {
        "Less than an Hour": "< 1 saat",
        "Between 1 and 2 hours": "1–2 saat",
        "Between 2 and 3 hours": "2–3 saat",
        "Between 3 and 4 hours": "3–4 saat",
        "Between 4 and 5 hours": "4–5 saat",
        "More than 5 hours": "5+ saat",
    }
    usage_counts = df_clean["daily_usage_band"].value_counts().reindex(DAILY_USAGE_ORDER)
    labels = [usage_tr[k] for k in usage_counts.index]
    colors = sns.color_palette("YlOrRd", n_colors=len(usage_counts))
    bars = axes[0].bar(labels, usage_counts.values, color=colors, edgecolor="#333333", linewidth=0.5)
    for bar in bars:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 2,
            f"{int(h)}\n(%{h / len(df_clean) * 100:.1f})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_title("Günlük Ortalama Sosyal Medya Kullanım Süresi", fontweight="bold")
    axes[0].set_xlabel("Günlük Süre Aralığı")
    axes[0].set_ylabel("Katılımcı Sayısı")
    axes[0].set_ylim(0, usage_counts.max() * 1.18)

    # Panel B: Platform adoption rates
    plat_counts = {
        p: int(df_clean[f"platform_{p.lower()}"].sum()) for p in KNOWN_PLATFORMS
    }
    plat_series = pd.Series(plat_counts).sort_values(ascending=True)
    bars_p = axes[1].barh(plat_series.index, plat_series.values, color=PALETTE_TEAL, alpha=0.88)
    for bar in bars_p:
        w = bar.get_width()
        axes[1].text(
            w + 5,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w)} (%{w / len(df_clean) * 100:.1f})",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_title(
        f"Platform Kullanım Yaygınlığı (Ort. {df_clean['platform_count'].mean():.2f} platform/kişi)",
        fontweight="bold",
    )
    axes[1].set_xlabel("Aktif Kullanıcı Sayısı")
    axes[1].set_xlim(0, plat_series.max() * 1.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_usage_and_platforms.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_correlation_heatmap(df_clean: pd.DataFrame) -> None:
    cols = (
        ["age", "daily_usage_hours", "platform_count"]
        + HABIT_LIKERT_COLS
        + OUTCOME_LIKERT_COLS
        + ["digital_fatigue_score"]
    )
    corr = df_clean[cols].astype(float).corr(method="spearman")
    labels = [COL_LABELS_TR.get(c, c) for c in cols]

    fig, ax = plt.subplots(figsize=(13.5, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.6,
        vmax=0.85,
        linewidths=0.5,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"shrink": 0.8, "label": "Spearman Korelasyon Katsayısı (ρ)"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    # Visual separator between Habit/Demographic inputs (first 9) and Outcome indicators (last 7)
    ax.axhline(9, color="#111111", linewidth=2.2, linestyle="--")
    ax.axvline(9, color="#111111", linewidth=2.2, linestyle="--")
    ax.set_title(
        "Alışkanlık Girdileri ile Dijital Yorgunluk Göstergeleri Spearman Korelasyon Matrisi",
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=38, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_correlation_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_fatigue_distribution(df_clean: pd.DataFrame, alpha_val: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))

    # Panel A: Composite Digital Fatigue Score distribution & threshold
    scores = df_clean["digital_fatigue_score"]
    high_pct = df_clean["high_digital_fatigue"].mean() * 100
    low_pct = 100 - high_pct

    sns.histplot(
        scores[scores < 3.5],
        bins=15,
        color=PALETTE_TEAL,
        alpha=0.8,
        ax=axes[0],
        label=f"Düşük/Orta Risk (<3.5): {(scores < 3.5).sum()} kişi (%{low_pct:.1f})",
    )
    sns.histplot(
        scores[scores >= 3.5],
        bins=10,
        color=PALETTE_ACCENT,
        alpha=0.82,
        ax=axes[0],
        label=f"Yüksek Dijital Yorgunluk (≥3.5): {(scores >= 3.5).sum()} kişi (%{high_pct:.1f})",
    )
    axes[0].axvline(3.5, color="#111111", linestyle="--", linewidth=2, label="Sabit Risk Eşiği (3.5 / 5.0)")
    axes[0].set_title(
        f"Dijital Yorgunluk Skoru Dağılımı (Cronbach α = {alpha_val:.3f})",
        fontweight="bold",
    )
    axes[0].set_xlabel("Dijital Yorgunluk Skoru (6 Gösterge Ortalaması, 1–5)")
    axes[0].set_ylabel("Katılımcı Sayısı")
    axes[0].legend(fontsize=8.8)

    # Panel B: Mean scores across the 6 outcome sub-dimensions
    means = df_clean[OUTCOME_LIKERT_COLS].astype(float).mean().sort_values(ascending=True)
    stds = df_clean[OUTCOME_LIKERT_COLS].astype(float).std().reindex(means.index)
    y_labels = [COL_LABELS_TR[c] for c in means.index]

    ci_half = stds.values / np.sqrt(len(df_clean)) * 1.96
    bars = axes[1].barh(
        y_labels,
        means.values,
        xerr=ci_half,
        color=PALETTE_PRIMARY,
        alpha=0.88,
        capsize=4,
    )
    for bar, val, err in zip(bars, means.values, ci_half):
        axes[1].text(
            val + err + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} / 5.0",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].axvline(3.0, color="#666666", linestyle=":", linewidth=1.3, label="Ölçek Orta Noktası (3.0)")
    axes[1].set_title("Dijital Yorgunluk Alt Boyut Ortalamaları (%95 GA)", fontweight="bold")
    axes[1].set_xlabel("Ortalama Puan (1–5 Likert)")
    axes[1].set_xlim(0, 4.75)
    axes[1].legend(loc="lower right", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_fatigue_score_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_habits_vs_fatigue(df_clean: pd.DataFrame, stats_res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))

    usage_tr = {
        "Less than an Hour": "<1s",
        "Between 1 and 2 hours": "1-2s",
        "Between 2 and 3 hours": "2-3s",
        "Between 3 and 4 hours": "3-4s",
        "Between 4 and 5 hours": "4-5s",
        "More than 5 hours": "5+s",
    }
    plot_df = df_clean.copy()
    plot_df["usage_short"] = pd.Categorical(
        plot_df["daily_usage_band"].astype(str).map(usage_tr),
        categories=[usage_tr[u] for u in DAILY_USAGE_ORDER],
        ordered=True,
    )

    sns.boxplot(
        data=plot_df,
        x="usage_short",
        y="digital_fatigue_score",
        hue="usage_short",
        palette="YlOrRd",
        dodge=False,
        legend=False,
        width=0.58,
        ax=axes[0],
    )
    sns.stripplot(
        data=plot_df,
        x="usage_short",
        y="digital_fatigue_score",
        color="#222222",
        alpha=0.25,
        size=3.2,
        jitter=True,
        ax=axes[0],
    )
    axes[0].axhline(3.5, color=PALETTE_ACCENT, linestyle="--", linewidth=1.4, label="Yüksek Risk Eşiği (3.5)")
    kw_u = stats_res["kruskal_usage_vs_fatigue"]
    axes[0].set_title(
        f"Günlük Kullanım Süresine Göre Dijital Yorgunluk\n(Kruskal-Wallis H = {kw_u['H_stat']:.2f}, p = {kw_u['p_value']:.2e})",
        fontweight="bold",
    )
    axes[0].set_xlabel("Günlük Sosyal Medya Süresi")
    axes[0].set_ylabel("Dijital Yorgunluk Skoru (1–5)")
    axes[0].legend(loc="lower right", fontsize=8.8)

    # Panel B: Distracted while busy (strongest single predictor) vs Digital Fatigue
    sns.boxplot(
        data=plot_df,
        x="distracted_while_busy",
        y="digital_fatigue_score",
        hue="distracted_while_busy",
        palette="Blues",
        legend=False,
        width=0.58,
        ax=axes[1],
    )
    sns.stripplot(
        data=plot_df,
        x="distracted_while_busy",
        y="digital_fatigue_score",
        color="#111111",
        alpha=0.25,
        size=3.2,
        jitter=True,
        ax=axes[1],
    )
    axes[1].axhline(3.5, color=PALETTE_ACCENT, linestyle="--", linewidth=1.4)
    rho_d = stats_res["spearman_vs_fatigue"]["distracted_while_busy"]["rho"]
    axes[1].set_title(
        f"Meşgulken Sosyal Medyadan Dikkat Dağılması vs Yorgunluk\n(En Güçlü Girdi: Spearman ρ = {rho_d:.3f})",
        fontweight="bold",
    )
    axes[1].set_xlabel("Meşgulken Dikkat Dağılma Sıklığı (1=Hiç, 5=Her Zaman)")
    axes[1].set_ylabel("Dijital Yorgunluk Skoru (1–5)")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_habits_vs_fatigue_boxplots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_platform_comparison(stats_res: dict[str, Any]) -> None:
    pe = pd.DataFrame(stats_res["platform_effects"]).T.sort_values("fatigue_diff", ascending=True)

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    colors = [PALETTE_ACCENT if d > 0 else PALETTE_TEAL for d in pe["fatigue_diff"]]
    bars = ax.barh(pe.index, pe["fatigue_diff"], color=colors, alpha=0.88, edgecolor="#333333", linewidth=0.5)
    ax.axvline(0, color="#222222", linewidth=1.2)

    for bar, (_, row) in zip(bars, pe.iterrows()):
        diff = row["fatigue_diff"]
        p = row["fatigue_p_value"]
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
        offset = 0.018 if diff >= 0 else -0.018
        ha = "left" if diff >= 0 else "right"
        ax.text(
            diff + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{diff:+.2f} ({sig})",
            va="center",
            ha=ha,
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title(
        "Platform Kullanımına Göre Dijital Yorgunluk Skoru Farkı (Kullanan − Kullanmayan)\nMann-Whitney U Anlamlılığı: * p<0.05, ** p<0.01, *** p<0.001, n.s. anlamsız",
        fontweight="bold",
    )
    ax.set_xlabel("Ortalama Dijital Yorgunluk Skoru Farkı (1–5 ölçeği)")
    ax.set_xlim(pe["fatigue_diff"].min() - 0.18, pe["fatigue_diff"].max() + 0.22)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_platform_fatigue_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_eda() -> dict[str, Any]:
    """Execute full Stage 2 EDA pipeline, save cleaned dataset, figures, and JSON summary."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data()
    audit = audit_raw_data(df_raw)
    df_clean = clean_data(df_raw)

    # Save cleaned dataset (leakage-free: NaN values intentionally preserved for modeling Pipeline)
    df_clean.to_csv(CLEAN_DATA_PATH, index=False)

    stat_tests = run_statistical_tests(df_clean)

    # Descriptive statistics summary
    num_cols = ["age", "daily_usage_hours", "platform_count"] + ALL_LIKERT_COLS + ["digital_fatigue_score"]
    desc = df_clean[num_cols].astype(float).describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3)

    # Generate all 6 publication-quality figures
    _plot_demographics_and_age(df_raw, df_clean)
    _plot_usage_and_platforms(df_clean)
    _plot_correlation_heatmap(df_clean)
    _plot_fatigue_distribution(df_clean, stat_tests["cronbach_alpha_outcome_6items"])
    _plot_habits_vs_fatigue(df_clean, stat_tests)
    _plot_platform_comparison(stat_tests)

    # Cohort breakdowns for interactive dashboard trend charts (100% empirical)
    usage_labels_short = {
        "Less than an Hour": "< 1 saat",
        "Between 1 and 2 hours": "1–2 saat",
        "Between 2 and 3 hours": "2–3 saat",
        "Between 3 and 4 hours": "3–4 saat",
        "Between 4 and 5 hours": "4–5 saat",
        "More than 5 hours": "5+ saat",
    }
    usage_breakdown = []
    for band in DAILY_USAGE_ORDER:
        sub = df_clean[df_clean["daily_usage_band"] == band]
        if len(sub) > 0:
            usage_breakdown.append(
                {
                    "band": band,
                    "label_tr": usage_labels_short[band],
                    "count": int(len(sub)),
                    "mean_fatigue": round(float(sub["digital_fatigue_score"].mean()), 3),
                    "high_risk_pct": round(float(sub["high_digital_fatigue"].mean() * 100), 1),
                    "mean_sleep_issues": round(float(sub["sleep_issues"].mean()), 2),
                }
            )

    age_valid = df_clean.dropna(subset=["age"]).copy()
    age_bins = [0, 19, 24, 29, 39, 49, 120]
    age_labels = ["13–19", "20–24", "25–29", "30–39", "40–49", "50+"]
    age_valid["age_group"] = pd.cut(age_valid["age"], bins=age_bins, labels=age_labels)
    age_breakdown = []
    for lbl in age_labels:
        sub = age_valid[age_valid["age_group"] == lbl]
        if len(sub) > 0:
            age_breakdown.append(
                {
                    "label_tr": lbl,
                    "count": int(len(sub)),
                    "mean_fatigue": round(float(sub["digital_fatigue_score"].mean()), 3),
                    "high_risk_pct": round(float(sub["high_digital_fatigue"].mean() * 100), 1),
                    "mean_usage_hours": round(float(sub["daily_usage_hours"].mean()), 2),
                }
            )

    summary = {
        "raw_audit": audit,
        "cleaned_shape": {"rows": int(df_clean.shape[0]), "cols": int(df_clean.shape[1])},
        "missing_after_cleaning": {
            col: int(cnt)
            for col, cnt in df_clean.isna().sum().items()
            if cnt > 0
        },
        "target_distribution": {
            "threshold": 3.5,
            "high_fatigue_count": int(df_clean["high_digital_fatigue"].sum()),
            "high_fatigue_pct": round(float(df_clean["high_digital_fatigue"].mean() * 100), 2),
            "low_moderate_count": int((df_clean["high_digital_fatigue"] == 0).sum()),
            "low_moderate_pct": round(float((df_clean["high_digital_fatigue"] == 0).mean() * 100), 2),
        },
        "descriptive_stats": desc.to_dict(orient="index"),
        "cohort_breakdowns": {
            "by_usage_band": usage_breakdown,
            "by_age_group": age_breakdown,
        },
        "statistical_tests": stat_tests,
        "generated_figures": sorted([p.name for p in FIGURES_DIR.glob("*.png")]),
    }

    EDA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    result = run_eda()
    print("=== AŞAMA 2 EDA & VERİ TEMİZLEME TAMAMLANDI ===")
    print(f"Temizlenmiş veri seti: {CLEAN_DATA_PATH} ({result['cleaned_shape']['rows']}x{result['cleaned_shape']['cols']})")
    print(f"Eksik değerler (Pipeline'da doldurulmak üzere korundu): {result['missing_after_cleaning']}")
    print(f"Hedef dağılımı (>=3.5 Yüksek Risk): {result['target_distribution']}")
    print(f"Cronbach Alpha (6 çıktı): {result['statistical_tests']['cronbach_alpha_outcome_6items']}")
    print("Üretilen grafikler:", result["generated_figures"])
