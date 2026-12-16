"""Reproducible end-to-end training & analysis entrypoint (Stages 2 + 3)."""

from __future__ import annotations

from src.association_rules import mine_association_rules
from src.clustering import run_clustering
from src.eda import run_eda
from src.train_classifier import train_and_evaluate


def main() -> None:
    print("[1/4] Keşifsel Veri Analizi ve Temizleme (EDA)...")
    eda_res = run_eda()
    print(f"      -> Tamamlandı: {eda_res['cleaned_shape']['rows']} satır, {len(eda_res['generated_figures'])} grafik.")

    print("[2/4] Sınıflandırma & Regresyon Modellemesi...")
    cls_res = train_and_evaluate()
    best_cls = cls_res["classification"]["best_model"]
    best_cls_auc = cls_res["classification"]["models"][best_cls]["test_roc_auc"]
    best_reg = cls_res["regression"]["best_model"]
    best_reg_rmse = cls_res["regression"]["models"][best_reg]["test_rmse"]
    print(f"      -> Kazanan Sınıflandırıcı: {best_cls} (Test ROC-AUC={best_cls_auc:.4f})")
    print(f"      -> Kazanan Regresyon: {best_reg} (Test RMSE={best_reg_rmse:.4f})")

    print("[3/4] K-Means Kullanıcı Segmentasyonu...")
    km_res = run_clustering(n_clusters=3)
    print(f"      -> Tamamlandı: k={km_res['chosen_k']}, Dışsal Kruskal-Wallis p={km_res['external_validation']['fatigue_kruskal_p']:.2e}")

    print("[4/4] FP-Growth Birliktelik Kuralları Madenciliği...")
    ar_res = mine_association_rules()
    print(f"      -> Tamamlandı: {ar_res['total_actionable_rules']} eyleme dönük risk kuralı üretildi.")


if __name__ == "__main__":
    main()
