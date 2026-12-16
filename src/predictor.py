"""Production inference engine, counterfactual what-if simulator, and rule matcher."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import DAILY_USAGE_TO_HOURS, MODELS_DIR
from src.data_loader import KNOWN_PLATFORMS


@dataclass
class UserProfileInput:
    """Validated user habit input matching the training feature schema."""

    age: int
    gender: str
    relationship_status: str
    occupation_status: str
    daily_usage_band: str
    platforms: list[str]
    purposeless_use: int
    distracted_while_busy: int
    restless_without_sm: int
    social_comparison_freq: int
    social_comparison_feeling: int
    validation_seeking: int

    def to_dataframe(self) -> pd.DataFrame:
        selected = set(self.platforms)
        row: dict[str, Any] = {
            "age": float(self.age),
            "gender": self.gender,
            "relationship_status": self.relationship_status,
            "occupation_status": self.occupation_status,
            "daily_usage_hours": float(DAILY_USAGE_TO_HOURS[self.daily_usage_band]),
            "platform_count": max(len(selected), 1),
            "purposeless_use": int(self.purposeless_use),
            "distracted_while_busy": int(self.distracted_while_busy),
            "restless_without_sm": int(self.restless_without_sm),
            "social_comparison_freq": int(self.social_comparison_freq),
            "social_comparison_feeling": int(self.social_comparison_feeling),
            "validation_seeking": int(self.validation_seeking),
        }
        for p in KNOWN_PLATFORMS:
            row[f"platform_{p.lower()}"] = int(p in selected)
        return pd.DataFrame([row])


class DigitalFatigueEngine:
    """Loads saved ML artifacts and produces live risk, persona, rule, and action insights."""

    def __init__(self) -> None:
        self.classifier = joblib.load(MODELS_DIR / "best_classifier.joblib")
        self.regressor = joblib.load(MODELS_DIR / "best_regressor.joblib")
        self.kmeans_bundle = joblib.load(MODELS_DIR / "kmeans_persona.joblib")

        with open(MODELS_DIR / "model_metrics.json", encoding="utf-8") as f:
            self.model_metrics = json.load(f)
        with open(MODELS_DIR / "clustering_summary.json", encoding="utf-8") as f:
            self.clustering_summary = json.load(f)
        with open(MODELS_DIR / "association_rules.json", encoding="utf-8") as f:
            self.association_data = json.load(f)

        # Quick lookup for cluster summaries by cluster_id
        self.cluster_by_id = {
            c["cluster_id"]: c for c in self.clustering_summary["clusters"]
        }
        # Healthy benchmark cluster (lowest external fatigue score)
        self.balanced_cluster = min(
            self.clustering_summary["clusters"],
            key=lambda c: c["external_mean_fatigue_score"],
        )

    @staticmethod
    def _risk_band(probability: float) -> dict[str, str]:
        if probability < 0.35:
            return {
                "label": "Düşük Risk",
                "tone": "low",
                "color": "#2A7B6F",
                "bg": "#EAF4F2",
                "note": "Mevcut kullanım kalıplarınız dengeli bir dijital yük profiliyle örtüşüyor.",
            }
        if probability < 0.65:
            return {
                "label": "Orta Risk",
                "tone": "medium",
                "color": "#B67618",
                "bg": "#FDF5E6",
                "note": "Bazı alışkanlıklarınız odaklanma ve uyku kalitenizi zorlamaya başlamış olabilir.",
            }
        return {
            "label": "Yüksek Risk",
            "tone": "high",
            "color": "#B84038",
            "bg": "#FBECEB",
            "note": "Alışkanlık profiliniz yüksek dijital yorgunluk ve dikkat bölünmesi grubuyla güçlü biçimde örtüşüyor.",
        }

    def _user_active_items(self, df_row: pd.DataFrame) -> set[str]:
        """Map a single user row to the exact FP-Growth transaction items."""
        r = df_row.iloc[0]
        items: set[str] = set()
        for p in KNOWN_PLATFORMS:
            if int(r[f"platform_{p.lower()}"]) == 1:
                items.add(f"Platform: {p}")
        if float(r["daily_usage_hours"]) >= 4.0:
            items.add("Günlük 4+ Saat Kullanım")
        if int(r["purposeless_use"]) >= 4:
            items.add("Yüksek Amaçsız Gezinme (4-5)")
        if int(r["distracted_while_busy"]) >= 4:
            items.add("Meşgulken Sık Dikkat Dağılması (4-5)")
        if int(r["restless_without_sm"]) >= 4:
            items.add("Kullanmayınca Huzursuzluk (4-5)")
        if int(r["social_comparison_freq"]) >= 4:
            items.add("Sık Sosyal Kıyaslama (4-5)")
        if int(r["validation_seeking"]) >= 4:
            items.add("Yüksek Onay Arayışı (4-5)")
        if float(r["age"]) < 25:
            items.add("Genç Yetişkin / Öğrenci (<25 Yaş)")
        return items

    def _match_rules(self, df_row: pd.DataFrame, max_rules: int = 5) -> list[dict[str, Any]]:
        active_items = self._user_active_items(df_row)
        matched = []
        seen_antecedents = set()
        for rule in self.association_data["top_rules"]:
            ant_set = set(rule["antecedents"])
            if ant_set.issubset(active_items):
                sig = (tuple(sorted(ant_set)), rule["consequent"])
                if sig not in seen_antecedents:
                    seen_antecedents.add(sig)
                    matched.append(rule)
            if len(matched) >= max_rules:
                break
        return matched

    def _compute_counterfactual_actions(
        self, df_row: pd.DataFrame, base_proba: float, base_score: float
    ) -> list[dict[str, Any]]:
        """Simulate realistic single-habit improvements on the trained models."""
        r = df_row.iloc[0]
        candidates: list[dict[str, Any]] = []

        interventions = [
            (
                "distracted_while_busy",
                2,
                lambda val: val >= 3,
                "Çalışma ve ders bloklarında bildirimleri kapatın",
                "Odak saatlerinde telefonu görüş alanı dışına almak meşgulken bölünmeyi doğrudan azaltır.",
            ),
            (
                "social_comparison_freq",
                2,
                lambda val: val >= 3,
                "Kıyaslama tetikleyen hesapları sessize alın",
                "Akışınızı yalnızca bilgi veya doğrudan yakın çevrenizle sınırlandırmak duygusal yükü belirgin düşürür.",
            ),
            (
                "purposeless_use",
                2,
                lambda val: val >= 3,
                "Amaçsız kaydırma için uygulama süresi kilidi koyun",
                "Uygulamaları açmadan önce tek bir hedef belirlemek pasif ekran döngüsünü kırar.",
            ),
            (
                "restless_without_sm",
                2,
                lambda val: val >= 3,
                "Günde 2 saatlik ekransız mola rutinleri oluşturun",
                "Özellikle uyku öncesi son 60 dakikada cihazsız kalmak yoksunluk hissini kademeli olarak azaltır.",
            ),
            (
                "daily_usage_hours",
                max(1.5, float(r["daily_usage_hours"]) - 2.0),
                lambda val: val >= 3.5,
                "Günlük sosyal medya süresini 2 saat aşağı çekin",
                "Kısa video akışlarında 30 dakikalık sert günlük limit tanımlamak toplam süreyi kalıcı azaltır.",
            ),
            (
                "validation_seeking",
                2,
                lambda val: val >= 3,
                "Beğeni ve etkileşim sayaçlarını gizleyin",
                "Paylaşım sonrası bildirimleri kapatmak dışsal onay baskısını zayıflatır.",
            ),
        ]

        for col, target_val, condition, title, detail in interventions:
            current_val = float(r[col])
            if not condition(current_val) or current_val <= target_val:
                continue
            cf_df = df_row.copy()
            cf_df[col] = target_val
            new_proba = float(self.classifier.predict_proba(cf_df)[0, 1])
            new_score = float(np.clip(self.regressor.predict(cf_df)[0], 1.0, 5.0))
            proba_drop = (base_proba - new_proba) * 100.0
            score_drop = base_score - new_score
            if proba_drop > 0.3 or score_drop > 0.03:
                candidates.append(
                    {
                        "feature": col,
                        "title": title,
                        "detail": detail,
                        "current_value": round(current_val, 1),
                        "target_value": round(float(target_val), 1),
                        "proba_drop_pct": round(proba_drop, 1),
                        "score_drop": round(score_drop, 2),
                        "new_proba_pct": round(new_proba * 100.0, 1),
                    }
                )

        # Also check removing TikTok if active (significant high-stimulation platform in EDA + model)
        if int(r["platform_tiktok"]) == 1:
            cf_df = df_row.copy()
            cf_df["platform_tiktok"] = 0
            cf_df["platform_count"] = max(int(r["platform_count"]) - 1, 1)
            new_proba = float(self.classifier.predict_proba(cf_df)[0, 1])
            new_score = float(np.clip(self.regressor.predict(cf_df)[0], 1.0, 5.0))
            proba_drop = (base_proba - new_proba) * 100.0
            score_drop = base_score - new_score
            if proba_drop > 0.3 or score_drop > 0.03:
                candidates.append(
                    {
                        "feature": "platform_tiktok",
                        "title": "Kısa video akışlarına (TikTok) ara verin veya süre sınırı koyun",
                        "detail": "Veri setinde kısa video odaklı platform kullanımı anlamlı biçimde daha yüksek yorgunluk ve uyku sorunu ile ilişkili.",
                        "current_value": 1,
                        "target_value": 0,
                        "proba_drop_pct": round(proba_drop, 1),
                        "score_drop": round(score_drop, 2),
                        "new_proba_pct": round(new_proba * 100.0, 1),
                    }
                )

        candidates.sort(key=lambda x: (x["proba_drop_pct"], x["score_drop"]), reverse=True)
        return candidates[:3]

    def predict(self, profile: UserProfileInput) -> dict[str, Any]:
        """Run full inference: classification risk, continuous score, persona, rules, actions."""
        df_row = profile.to_dataframe()

        proba = float(self.classifier.predict_proba(df_row)[0, 1])
        score = float(np.clip(self.regressor.predict(df_row)[0], 1.0, 5.0))

        km_features = self.kmeans_bundle["features"]
        cluster_id = int(self.kmeans_bundle["pipeline"].predict(df_row[km_features])[0])
        persona = self.cluster_by_id[cluster_id]

        risk_band = self._risk_band(proba)
        matched_rules = self._match_rules(df_row)
        actions = self._compute_counterfactual_actions(df_row, proba, score)

        return {
            "risk_probability": round(proba, 4),
            "risk_probability_pct": round(proba * 100.0, 1),
            "predicted_fatigue_score": round(score, 2),
            "risk_band": risk_band,
            "persona": persona,
            "balanced_benchmark": self.balanced_cluster["mean_habits"],
            "user_habits": {
                k: float(df_row.iloc[0][k]) for k in km_features
            },
            "matched_rules": matched_rules,
            "recommended_actions": actions,
        }
