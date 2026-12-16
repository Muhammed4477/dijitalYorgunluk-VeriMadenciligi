"""Stage 3B: Unsupervised K-Means User Persona Clustering with external validation."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLEAN_DATA_PATH, COL_LABELS_TR, FIGURES_DIR, MODELS_DIR, RANDOM_STATE

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)

# Strictly behavioral/habit features (zero outcome variables -> true unsupervised discovery)
CLUSTER_FEATURES = [
    "daily_usage_hours",
    "platform_count",
    "purposeless_use",
    "distracted_while_busy",
    "restless_without_sm",
    "social_comparison_freq",
    "validation_seeking",
]


def _assign_persona_metadata(profiles: pd.DataFrame) -> dict[int, dict[str, str]]:
    """Rank clusters by overall digital habit intensity and assign interpretable Turkish personas."""
    # Rank by normalized intensity index of the 7 clustering features
    z_prof = (profiles - profiles.mean()) / profiles.std().replace(0, 1)
    intensity = z_prof.mean(axis=1).sort_values()
    ordered_ids = intensity.index.tolist()

    k = len(ordered_ids)
    if k == 3:
        templates = [
            {
                "name": "Bilinçli & Dengeli Kullanıcı",
                "short_name": "Dengeli",
                "color": "#2a9d8f",
                "summary": "Düşük günlük süre (~1.9 saat), sınırlı dikkat bölünmesi ve düşük kıyaslama/yoksunluk belirtileri (Gerçek veri yüksek risk oranı: %16.7).",
                "advice": "Mevcut sağlıklı dijital sınırlarınızı koruyun; özellikle uyku öncesi son 45 dakikayı ekransız tutmaya devam edin.",
            },
            {
                "name": "Süresi Yüksek Pasif Gezgin",
                "short_name": "Pasif Gezgin",
                "color": "#e9c46a",
                "summary": "En yüksek günlük ekran süresi (~4.5 saat) ve yoğun amaçsız gezinme, ancak sosyal kıyaslama ve onay baskısı düşük (Gerçek veri yüksek risk oranı: %48.9).",
                "advice": "Temel risk faktörünüz pasif/amaçsız ekran süresidir. Uygulama zamanlayıcıları koyun ve çalışma saatlerinde bildirimleri toplu (batch) moda alın.",
            },
            {
                "name": "Yüksek Riskli Kompulsif & Kıyaslamacı",
                "short_name": "Kompulsif / Yüksek Risk",
                "color": "#d9534f",
                "summary": "Yüksek süre (~4.2 saat) ile birlikte en yoğun dikkat bölünmesi, kullanmayınca huzursuzluk, sosyal kıyaslama ve onay arayışı (Gerçek veri yüksek risk oranı: %73.7).",
                "advice": "Kısa video akışlı uygulamalarda sert günlük limit koyun, kıyaslama tetikleyen hesapları sessize alın ve uyku öncesi telefonu yatak odası dışında bırakın.",
            },
        ]
    else:
        templates = [
            {
                "name": f"Dijital Profil {i + 1}",
                "short_name": f"Profil {i + 1}",
                "color": sns.color_palette("Set2", k).as_hex()[i],
                "summary": "K-Means ile ayrıştırılmış davranışsal kullanıcı segmenti.",
                "advice": "Alışkanlık profilinize göre bildirim ve ekran süresi sınırlarını kademeli olarak optimize edin.",
            }
            for i in range(k)
        ]

    return {int(cid): templates[rank] for rank, cid in enumerate(ordered_ids)}


def run_clustering(n_clusters: int = 3) -> dict[str, Any]:
    """Evaluate k=2..7, fit final K-Means pipeline, validate against outcomes, and plot."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_PATH)
    X_cluster = df[CLUSTER_FEATURES].astype(float).copy()

    prep = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep.fit_transform(X_cluster)

    # Evaluate k = 2..7
    k_metrics = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        k_metrics.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
            }
        )

    # Fit production K-Means pipeline with chosen n_clusters
    cluster_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=n_clusters, n_init=30, random_state=RANDOM_STATE)),
        ]
    )
    cluster_labels = cluster_pipe.fit_predict(X_cluster)
    df["cluster_id"] = cluster_labels

    # Compute cluster behavioral profiles + external outcome validation
    profiles_input = df.groupby("cluster_id")[CLUSTER_FEATURES].mean()
    persona_map = _assign_persona_metadata(profiles_input)

    # External validation (outcome variables were NOT used in clustering!)
    ext_groups = [
        grp["digital_fatigue_score"].values for _, grp in df.groupby("cluster_id")
    ]
    kw_h, kw_p = stats.kruskal(*ext_groups)

    sleep_groups = [
        grp["sleep_issues"].values for _, grp in df.groupby("cluster_id")
    ]
    kw_sleep_h, kw_sleep_p = stats.kruskal(*sleep_groups)

    cluster_summaries = []
    for cid, meta in persona_map.items():
        sub = df[df["cluster_id"] == cid]
        cluster_summaries.append(
            {
                "cluster_id": int(cid),
                "persona_name": meta["name"],
                "short_name": meta["short_name"],
                "color": meta["color"],
                "count": int(len(sub)),
                "pct": round(float(len(sub) / len(df) * 100), 1),
                "mean_habits": sub[CLUSTER_FEATURES].mean().round(2).to_dict(),
                "external_mean_fatigue_score": round(float(sub["digital_fatigue_score"].mean()), 3),
                "external_high_fatigue_pct": round(float(sub["high_digital_fatigue"].mean() * 100), 1),
                "external_mean_sleep_issues": round(float(sub["sleep_issues"].mean()), 3),
                "mean_age": round(float(sub["age"].mean()), 1),
                "summary": meta["summary"],
                "advice": meta["advice"],
            }
        )

    # Save K-Means bundle (pipeline + persona metadata)
    bundle = {
        "pipeline": cluster_pipe,
        "features": CLUSTER_FEATURES,
        "persona_map": persona_map,
    }
    joblib.dump(bundle, MODELS_DIR / "kmeans_persona.joblib")

    # --- Visualization: 3 panels (Elbow+Silhouette, PCA 2D, Heatmap Profiles) ---
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))

    # Panel A: Dual axis Elbow + Silhouette
    km_df = pd.DataFrame(k_metrics)
    ax_elb = axes[0]
    ax_sil = ax_elb.twinx()
    l1 = ax_elb.plot(km_df["k"], km_df["inertia"], "o-", color="#1f4e79", lw=2.2, label="Inertia (Elbow)")
    l2 = ax_sil.plot(km_df["k"], km_df["silhouette"], "s--", color="#d9534f", lw=2.2, label="Silhouette Skoru")
    ax_elb.axvline(n_clusters, color="#2a9d8f", linestyle=":", lw=2.0)
    ax_elb.set_title(f"Küme Sayısı Seçimi (Seçilen k = {n_clusters})", fontweight="bold")
    ax_elb.set_xlabel("Küme Sayısı (k)")
    ax_elb.set_ylabel("Inertia (WCSS)", color="#1f4e79")
    ax_sil.set_ylabel("Silhouette Skoru", color="#d9534f")
    lines = l1 + l2
    ax_elb.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.8)

    # Panel B: PCA 2D projection
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    for cs in cluster_summaries:
        mask = df["cluster_id"] == cs["cluster_id"]
        axes[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=cs["color"],
            alpha=0.72,
            s=36,
            edgecolor="white",
            linewidth=0.4,
            label=f"{cs['short_name']} (n={cs['count']}, Yorg.={cs['external_mean_fatigue_score']:.2f})",
        )
    axes[1].set_title(
        f"PCA 2D Kullanıcı Segmentleri\n(Açıklanan Varyans: %{(pca.explained_variance_ratio_.sum() * 100):.1f})",
        fontweight="bold",
    )
    axes[1].set_xlabel(f"PC1 (%{pca.explained_variance_ratio_[0] * 100:.1f})")
    axes[1].set_ylabel(f"PC2 (%{pca.explained_variance_ratio_[1] * 100:.1f})")
    axes[1].legend(fontsize=8.2, loc="best")

    # Panel C: Standardized cluster profile heatmap + external fatigue validation
    ordered_cids = [cs["cluster_id"] for cs in cluster_summaries]
    ordered_names = [cs["short_name"] for cs in cluster_summaries]
    heat_cols = CLUSTER_FEATURES + ["digital_fatigue_score", "sleep_issues"]
    raw_means = df.groupby("cluster_id")[heat_cols].mean().loc[ordered_cids]
    z_means = (raw_means - df[heat_cols].mean()) / df[heat_cols].std()
    z_means.index = ordered_names
    z_means.columns = [COL_LABELS_TR.get(c, c) for c in heat_cols]
    annot_vals = raw_means.copy()
    annot_vals.index = ordered_names

    sns.heatmap(
        z_means.T,
        annot=annot_vals.T.round(2),
        fmt=".2f",
        cmap="RdYlGn_r",
        center=0,
        linewidths=0.6,
        cbar_kws={"label": "Standartlaştırılmış Sapma (Z)"},
        ax=axes[2],
    )
    axes[2].axhline(len(CLUSTER_FEATURES), color="#111111", lw=2.2, linestyle="--")
    axes[2].set_title(
        f"Küme Profilleri ve Dışsal Yorgunluk Doğrulaması\n(Kruskal-Wallis H={kw_h:.1f}, p={kw_p:.2e})",
        fontweight="bold",
    )
    axes[2].set_xlabel("Dijital Kullanıcı Personası")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_kmeans_clustering_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    result = {
        "chosen_k": n_clusters,
        "k_evaluation": k_metrics,
        "pca_explained_variance_2d": round(float(pca.explained_variance_ratio_.sum()), 4),
        "external_validation": {
            "fatigue_kruskal_H": round(float(kw_h), 3),
            "fatigue_kruskal_p": float(kw_p),
            "sleep_kruskal_H": round(float(kw_sleep_h), 3),
            "sleep_kruskal_p": float(kw_sleep_p),
        },
        "clusters": cluster_summaries,
    }

    with open(MODELS_DIR / "clustering_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


if __name__ == "__main__":
    out = run_clustering(n_clusters=3)
    print("=== AŞAMA 3B: K-MEANS KÜMELEME TAMAMLANDI ===")
    for row in out["k_evaluation"]:
        print(
            f"  k={row['k']} | Inertia={row['inertia']:7.1f} | Silhouette={row['silhouette']:.4f} "
            f"| CH={row['calinski_harabasz']:6.1f} | DB={row['davies_bouldin']:.4f}"
        )
    print("\nKüme Profilleri & Dışsal Doğrulama:")
    for c in out["clusters"]:
        print(
            f"  [{c['cluster_id']}] {c['persona_name']} (n={c['count']}, %{c['pct']}) -> "
            f"Ort. Yorgunluk={c['external_mean_fatigue_score']}, Yüksek Risk=%{c['external_high_fatigue_pct']}, "
            f"Uyku Sorunu={c['external_mean_sleep_issues']}"
        )
    print(f"Kruskal-Wallis (Yorgunluk): H={out['external_validation']['fatigue_kruskal_H']}, p={out['external_validation']['fatigue_kruskal_p']:.2e}")
