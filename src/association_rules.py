"""Stage 3C: Association Rule Mining (FP-Growth / Apriori) on habits, platforms, and fatigue."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src.config import CLEAN_DATA_PATH, FIGURES_DIR, MODELS_DIR
from src.data_loader import KNOWN_PLATFORMS

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)

OUTCOME_ITEMS = {
    "Yüksek Dijital Yorgunluk",
    "Yüksek Uyku Sorunu",
    "Yüksek Odaklanma Zorluğu",
}


def build_transaction_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Convert cleaned user records into a clean boolean basket for association mining."""
    tx = pd.DataFrame(index=df.index)

    # Platforms
    for p in KNOWN_PLATFORMS:
        tx[f"Platform: {p}"] = df[f"platform_{p.lower()}"] == 1

    # High-intensity behavioral habit indicators
    tx["Günlük 4+ Saat Kullanım"] = df["daily_usage_hours"] >= 4.0
    tx["Yüksek Amaçsız Gezinme (4-5)"] = df["purposeless_use"] >= 4
    tx["Meşgulken Sık Dikkat Dağılması (4-5)"] = df["distracted_while_busy"] >= 4
    tx["Kullanmayınca Huzursuzluk (4-5)"] = df["restless_without_sm"] >= 4
    tx["Sık Sosyal Kıyaslama (4-5)"] = df["social_comparison_freq"] >= 4
    tx["Yüksek Onay Arayışı (4-5)"] = df["validation_seeking"] >= 4
    tx["Genç Yetişkin / Öğrenci (<25 Yaş)"] = df["age"].fillna(99) < 25

    # Outcome consequences (strictly used as rule consequents for actionable risk mining)
    tx["Yüksek Dijital Yorgunluk"] = df["high_digital_fatigue"] == 1
    tx["Yüksek Uyku Sorunu"] = df["sleep_issues"] >= 4
    tx["Yüksek Odaklanma Zorluğu"] = df["concentration_difficulty"] >= 4

    return tx.astype(bool)


def mine_association_rules(
    min_support: float = 0.12,
    min_confidence: float = 0.65,
    min_lift: float = 1.25,
) -> dict[str, Any]:
    """Mine actionable habit/platform -> digital fatigue risk rules using FP-Growth."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_PATH)
    tx = build_transaction_matrix(df)

    frequent_itemsets = fpgrowth(tx, min_support=min_support, use_colnames=True, max_len=4)
    all_rules = association_rules(
        frequent_itemsets, metric="confidence", min_threshold=min_confidence
    )
    all_rules = all_rules[all_rules["lift"] >= min_lift].copy()

    # Filter actionable rules: single outcome item as consequent, zero outcome items in antecedent
    actionable = all_rules[
        all_rules["consequents"].apply(lambda c: len(c) == 1 and next(iter(c)) in OUTCOME_ITEMS)
        & all_rules["antecedents"].apply(lambda a: len(a & OUTCOME_ITEMS) == 0)
    ].copy()

    actionable["antecedents_list"] = actionable["antecedents"].apply(lambda s: sorted(list(s)))
    actionable["consequent_str"] = actionable["consequents"].apply(lambda s: next(iter(s)))
    actionable["rule_str"] = (
        actionable["antecedents_list"].apply(lambda lst: " + ".join(lst))
        + "  →  "
        + actionable["consequent_str"]
    )
    actionable = actionable.sort_values(["lift", "confidence", "support"], ascending=False)

    # Deduplicate redundant subsets with identical consequent and nearly identical support/lift
    export_cols = [
        "antecedents_list",
        "consequent_str",
        "rule_str",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
    ]
    top_rules = actionable[export_cols].copy()

    # Save CSV (top 50 for concise table inspection) and JSON (all actionable rules for live matching)
    csv_df = top_rules.head(50).copy()
    csv_df["antecedents_list"] = csv_df["antecedents_list"].apply(lambda lst: " | ".join(lst))
    csv_df.to_csv(MODELS_DIR / "association_rules.csv", index=False)

    records = []
    for row in top_rules.itertuples(index=False):
        records.append(
            {
                "antecedents": row.antecedents_list,
                "consequent": row.consequent_str,
                "rule": row.rule_str,
                "support": round(float(row.support), 4),
                "confidence": round(float(row.confidence), 4),
                "lift": round(float(row.lift), 4),
                "leverage": round(float(row.leverage), 4),
            }
        )

    # --- Visualization: Support vs Confidence scatter + Top-10 Lift bar chart ---
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Support vs Confidence colored by Lift
    sc = axes[0].scatter(
        actionable["support"] * 100,
        actionable["confidence"] * 100,
        c=actionable["lift"],
        s=actionable["lift"] * 55,
        cmap="YlOrRd",
        alpha=0.82,
        edgecolor="#222222",
        linewidth=0.5,
    )
    cbar = plt.colorbar(sc, ax=axes[0], shrink=0.88)
    cbar.set_label("Lift (Kaldıraç Değeri)")
    axes[0].set_title(
        f"Birliktelik Kuralları Dağılımı (n={len(actionable)} Kural)\nSupport ≥ %{min_support*100:.0f}, Confidence ≥ %{min_confidence*100:.0f}, Lift ≥ {min_lift}",
        fontweight="bold",
    )
    axes[0].set_xlabel("Support / Destek (%)")
    axes[0].set_ylabel("Confidence / Güven (%)")

    # Panel B: Top 10 strongest distinct rules by Lift
    top10 = top_rules.head(10).iloc[::-1]
    short_labels = []
    for r in top10.itertuples(index=False):
        ant = " + ".join(
            a.replace("Platform: ", "")
            .replace(" (4-5)", "")
            .replace("Meşgulken Sık Dikkat Dağılması", "Meşgulken Bölünme")
            .replace("Kullanmayınca Huzursuzluk", "Huzursuzluk")
            .replace("Yüksek Amaçsız Gezinme", "Amaçsız Gezinme")
            .replace("Günlük 4+ Saat Kullanım", "4+ Saat")
            .replace("Genç Yetişkin / Öğrenci (<25 Yaş)", "<25 Yaş")
            for a in r.antecedents_list
        )
        cons = (
            r.consequent_str.replace("Yüksek Dijital Yorgunluk", "Yüksek Yorgunluk")
            .replace("Yüksek Odaklanma Zorluğu", "Odak Zorluğu")
            .replace("Yüksek Uyku Sorunu", "Uyku Sorunu")
        )
        short_labels.append(f"{ant}\n→ {cons}")

    colors = sns.color_palette("flare", n_colors=len(top10))
    bars = axes[1].barh(short_labels, top10["lift"], color=colors, edgecolor="#333333", linewidth=0.4)
    for bar, r in zip(bars, top10.itertuples(index=False)):
        axes[1].text(
            r.lift + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"Lift={r.lift:.2f} | Güv=%{r.confidence*100:.0f} | Des=%{r.support*100:.0f}",
            va="center",
            fontsize=8.3,
            fontweight="bold",
        )
    axes[1].axvline(1.0, color="#555555", linestyle="--", lw=1.0)
    axes[1].set_title("En Güçlü 10 Risk Birliktelik Kuralı (Lift Sıralı)", fontweight="bold")
    axes[1].set_xlabel("Lift (Rastgele Beklentiye Göre Risk Artış Katı)")
    axes[1].set_xlim(0, top10["lift"].max() * 1.48)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "10_association_rules_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "parameters": {
            "algorithm": "FP-Growth",
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
        },
        "total_frequent_itemsets": int(len(frequent_itemsets)),
        "total_actionable_rules": int(len(actionable)),
        "top_rules": records,
    }

    with open(MODELS_DIR / "association_rules.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    res = mine_association_rules()
    print("=== AŞAMA 3C: BİRLİKTELİK KURALLARI TAMAMLANDI ===")
    print(f"Sık öğe kümeleri: {res['total_frequent_itemsets']} | Eyleme dönük risk kuralları: {res['total_actionable_rules']}")
    for i, r in enumerate(res["top_rules"][:10], 1):
        print(
            f"  {i:2d}. {r['rule']}  "
            f"[Supp={r['support']*100:.1f}%, Conf={r['confidence']*100:.1f}%, Lift={r['lift']:.2f}]"
        )
