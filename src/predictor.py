"""Production inference engine (XGBoost + TreeSHAP), counterfactual simulator, and rule matcher."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from xgboost import DMatrix

from src.config import COL_LABELS_TR, DAILY_USAGE_TO_HOURS, EDA_SUMMARY_PATH, MODELS_DIR
from src.data_loader import KNOWN_PLATFORMS
from src.features import label_transformed_feature_tr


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
    """Loads saved ML artifacts (XGBoost primary + CV champions) for live inference and XAI."""

    def __init__(self) -> None:
        self.best_classifier = joblib.load(MODELS_DIR / "best_classifier.joblib")
        self.best_regressor = joblib.load(MODELS_DIR / "best_regressor.joblib")

        xgb_cls_path = MODELS_DIR / "xgb_classifier.joblib"
        xgb_reg_path = MODELS_DIR / "xgb_regressor.joblib"
        self.xgb_classifier = joblib.load(xgb_cls_path) if xgb_cls_path.exists() else self.best_classifier
        self.xgb_regressor = joblib.load(xgb_reg_path) if xgb_reg_path.exists() else self.best_regressor

        # Default active production models: XGBoost
        self.classifier = self.xgb_classifier
        self.regressor = self.xgb_regressor

        self.kmeans_bundle = joblib.load(MODELS_DIR / "kmeans_persona.joblib")

        with open(MODELS_DIR / "model_metrics.json", encoding="utf-8") as f:
            self.model_metrics = json.load(f)
        with open(MODELS_DIR / "clustering_summary.json", encoding="utf-8") as f:
            self.clustering_summary = json.load(f)
        with open(MODELS_DIR / "association_rules.json", encoding="utf-8") as f:
            self.association_data = json.load(f)
        if EDA_SUMMARY_PATH.exists():
            with open(EDA_SUMMARY_PATH, encoding="utf-8") as f:
                self.eda_summary = json.load(f)
        else:
            self.eda_summary = {}

        # Quick lookup for cluster summaries by cluster_id
        self.cluster_by_id = {
            c["cluster_id"]: c for c in self.clustering_summary["clusters"]
        }
        # Healthy benchmark cluster (lowest external fatigue score)
        self.balanced_cluster = min(
            self.clustering_summary["clusters"],
            key=lambda c: c["external_mean_fatigue_score"],
        )

    def _resolve_models(self, engine_mode: str = "xgboost") -> tuple[Any, Any, str, str]:
        if engine_mode == "champion":
            return (
                self.best_classifier,
                self.best_regressor,
                self.model_metrics["classification"]["best_model"],
                self.model_metrics["regression"]["best_model"],
            )
        return (
            self.xgb_classifier,
            self.xgb_regressor,
            "XGBoost",
            "XGBoost Regressor",
        )

    @staticmethod
    def _risk_band(probability: float) -> dict[str, str]:
        if probability < 0.35:
            return {
                "label": "Düşük Risk",
                "tone": "low",
                "color": "#059669",
                "bg": "#ECFDF5",
                "note": "Mevcut kullanım kalıplarınız dengeli bir dijital yük profiliyle örtüşüyor.",
            }
        if probability < 0.65:
            return {
                "label": "Orta Risk",
                "tone": "medium",
                "color": "#D97706",
                "bg": "#FFFBEB",
                "note": "Bazı alışkanlıklarınız odaklanma ve uyku kalitenizi zorlamaya başlamış olabilir.",
            }
        return {
            "label": "Yüksek Risk",
            "tone": "high",
            "color": "#DC2626",
            "bg": "#FEF2F2",
            "note": "Alışkanlık profiliniz yüksek dijital yorgunluk ve dikkat bölünmesi grubuyla güçlü biçimde örtüşüyor.",
        }

    def explain_user_shap(self, df_row: pd.DataFrame, top_k: int = 8) -> dict[str, Any]:
        """Compute exact per-user TreeSHAP log-odds contributions from the XGBoost classifier."""
        fe = self.xgb_classifier.named_steps["feature_engineer"]
        prep = self.xgb_classifier.named_steps["preprocessor"]
        xgb_model = self.xgb_classifier.named_steps["model"]

        X_trans = prep.transform(fe.transform(df_row))
        feat_names = list(prep.get_feature_names_out())

        dmat = DMatrix(X_trans, feature_names=feat_names)
        contribs = xgb_model.get_booster().predict(dmat, pred_contribs=True)[0]
        shap_vals = contribs[:-1]
        base_val = float(contribs[-1])

        rows = []
        for fname, val in zip(feat_names, shap_vals):
            if abs(float(val)) < 1e-4:
                continue
            rows.append(
                {
                    "feature": fname,
                    "label_tr": label_transformed_feature_tr(fname, COL_LABELS_TR),
                    "shap_value": round(float(val), 4),
                    "direction": "risk_up" if float(val) > 0 else "risk_down",
                }
            )
        rows.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return {
            "base_value_log_odds": round(base_val, 4),
            "top_factors": rows[:top_k],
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
        self,
        df_row: pd.DataFrame,
        base_proba: float,
        base_score: float,
        clf: Any,
        reg: Any,
    ) -> list[dict[str, Any]]:
        """Simulate realistic single-habit improvements on the active trained models."""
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
            new_proba = float(clf.predict_proba(cf_df)[0, 1])
            new_score = float(np.clip(reg.predict(cf_df)[0], 1.0, 5.0))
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
            new_proba = float(clf.predict_proba(cf_df)[0, 1])
            new_score = float(np.clip(reg.predict(cf_df)[0], 1.0, 5.0))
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

    def predict(self, profile: UserProfileInput, engine_mode: str = "xgboost") -> dict[str, Any]:
        """Run full inference: XGBoost/Champion risk, score, persona, TreeSHAP, rules, actions."""
        df_row = profile.to_dataframe()
        clf, reg, cls_name, reg_name = self._resolve_models(engine_mode)

        proba = float(clf.predict_proba(df_row)[0, 1])
        score = float(np.clip(reg.predict(df_row)[0], 1.0, 5.0))

        km_features = self.kmeans_bundle["features"]
        cluster_id = int(self.kmeans_bundle["pipeline"].predict(df_row[km_features])[0])
        persona = self.cluster_by_id[cluster_id]

        risk_band = self._risk_band(proba)
        matched_rules = self._match_rules(df_row)
        actions = self._compute_counterfactual_actions(df_row, proba, score, clf, reg)
        shap_info = self.explain_user_shap(df_row)

        return {
            "engine_mode": engine_mode,
            "classifier_name": cls_name,
            "regressor_name": reg_name,
            "risk_probability": round(proba, 4),
            "risk_probability_pct": round(proba * 100.0, 1),
            "predicted_fatigue_score": round(score, 2),
            "risk_band": risk_band,
            "persona": persona,
            "balanced_benchmark": self.balanced_cluster["mean_habits"],
            "user_habits": {
                k: float(df_row.iloc[0][k]) for k in km_features
            },
            "shap_explanation": shap_info,
            "matched_rules": matched_rules,
            "recommended_actions": actions,
        }
