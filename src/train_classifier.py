"""Stage 3A: Classification & Regression modeling with strict leakage prevention."""

from __future__ import annotations

import json
import warnings
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import CLEAN_DATA_PATH, COL_LABELS_TR, FIGURES_DIR, MODELS_DIR, RANDOM_STATE
from src.features import RAW_MODEL_FEATURES, build_full_pipeline

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)


def _get_classifier_specs() -> dict[str, dict[str, Any]]:
    """Define 6 diverse classification algorithms and hyperparameter search grids."""
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "scale_numeric": True,
            "param_grid": {
                "model__C": [0.05, 0.1, 0.3, 1.0, 3.0],
                "model__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "param_grid": {
                "model__max_depth": [3, 4, 5, 7, None],
                "model__min_samples_leaf": [5, 10, 15, 25],
                "model__criterion": ["gini", "entropy"],
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "param_grid": {
                "model__n_estimators": [150, 300],
                "model__max_depth": [4, 6, 8, None],
                "model__min_samples_leaf": [3, 6, 10],
                "model__max_features": ["sqrt", 0.5],
            },
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "param_grid": {
                "model__n_estimators": [60, 100, 150],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3],
                "model__subsample": [0.8, 1.0],
            },
        },
        "SVM (RBF/Linear)": {
            "estimator": SVC(probability=True, random_state=RANDOM_STATE),
            "scale_numeric": True,
            "param_grid": {
                "model__C": [0.1, 0.5, 1.0, 3.0],
                "model__kernel": ["rbf", "linear"],
                "model__gamma": ["scale", "auto"],
            },
        },
        "MLP Neural Net": {
            "estimator": MLPClassifier(max_iter=800, early_stopping=True, random_state=RANDOM_STATE),
            "scale_numeric": True,
            "param_grid": {
                "model__hidden_layer_sizes": [(32,), (64, 32), (32, 16)],
                "model__alpha": [0.01, 0.1, 1.0],
            },
        },
    }


def _get_regressor_specs() -> dict[str, dict[str, Any]]:
    """Define 3 regression algorithms to predict continuous Digital Fatigue Score (1-5)."""
    return {
        "Ridge Regression": {
            "estimator": Ridge(random_state=RANDOM_STATE),
            "scale_numeric": True,
            "param_grid": {"model__alpha": [1.0, 10.0, 30.0, 60.0, 100.0, 150.0, 250.0, 400.0]},
        },
        "Random Forest Regressor": {
            "estimator": RandomForestRegressor(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "param_grid": {
                "model__n_estimators": [150, 300],
                "model__max_depth": [4, 6, 8, None],
                "model__min_samples_leaf": [3, 6, 10],
            },
        },
        "Gradient Boosting Regressor": {
            "estimator": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "param_grid": {
                "model__n_estimators": [60, 100, 150],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        },
    }


def _label_feature_tr(col: str) -> str:
    if col in COL_LABELS_TR:
        return COL_LABELS_TR[col]
    if col.startswith("platform_"):
        return f"Platform: {col.replace('platform_', '').capitalize()}"
    mapping = {
        "gender": "Cinsiyet",
        "relationship_status": "İlişki Durumu",
        "occupation_status": "Meslek / Öğrenim",
    }
    return mapping.get(col, col)


def _plot_model_comparison(
    cls_results: dict[str, dict[str, Any]],
    y_test: pd.Series,
    probas: dict[str, np.ndarray],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))
    palette = sns.color_palette("tab10", n_colors=len(cls_results))

    # Panel A: ROC Curves
    for (name, res), color in zip(cls_results.items(), palette):
        fpr, tpr, _ = roc_curve(y_test, probas[name])
        axes[0].plot(
            fpr,
            tpr,
            lw=2.2,
            color=color,
            label=f"{name} (AUC={res['test_roc_auc']:.3f})",
        )
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Rastgele (0.500)")
    axes[0].set_title("Test Seti ROC Eğrileri", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Özgüllük)")
    axes[0].set_ylabel("True Positive Rate (Duyarlılık)")
    axes[0].legend(fontsize=8.3, loc="lower right")

    # Panel B: Precision-Recall Curves
    baseline_pr = float(y_test.mean())
    for (name, res), color in zip(cls_results.items(), palette):
        prec, rec, _ = precision_recall_curve(y_test, probas[name])
        axes[1].plot(
            rec,
            prec,
            lw=2.2,
            color=color,
            label=f"{name} (AP={res['test_pr_auc']:.3f})",
        )
    axes[1].axhline(baseline_pr, color="k", linestyle="--", lw=1.2, alpha=0.6, label=f"Taban ({baseline_pr:.2f})")
    axes[1].set_title("Test Seti Precision–Recall Eğrileri", fontweight="bold")
    axes[1].set_xlabel("Recall (Duyarlılık)")
    axes[1].set_ylabel("Precision (Kesinlik)")
    axes[1].legend(fontsize=8.3, loc="lower left")

    # Panel C: CV ROC-AUC vs Test ROC-AUC & Test F1 grouped bar chart
    df_bar = pd.DataFrame(
        [
            {
                "Model": name,
                "CV ROC-AUC": res["cv_roc_auc_mean"],
                "Test ROC-AUC": res["test_roc_auc"],
                "Test F1": res["test_f1"],
            }
            for name, res in cls_results.items()
        ]
    ).sort_values("CV ROC-AUC", ascending=True)

    y_pos = np.arange(len(df_bar))
    h = 0.26
    axes[2].barh(y_pos + h, df_bar["CV ROC-AUC"], height=h, color="#1f4e79", label="5-Fold CV ROC-AUC")
    axes[2].barh(y_pos, df_bar["Test ROC-AUC"], height=h, color="#2a9d8f", label="Test ROC-AUC")
    axes[2].barh(y_pos - h, df_bar["Test F1"], height=h, color="#e76f51", label="Test F1-Score")
    for idx, row in enumerate(df_bar.itertuples()):
        axes[2].text(row._2 + 0.008, idx + h, f"{row._2:.3f}", va="center", fontsize=8)
        axes[2].text(row._3 + 0.008, idx, f"{row._3:.3f}", va="center", fontsize=8)
        axes[2].text(row._4 + 0.008, idx - h, f"{row._4:.3f}", va="center", fontsize=8)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(df_bar["Model"])
    axes[2].set_xlim(0.5, 1.02)
    axes[2].set_title("Algoritma Performans Karşılaştırması", fontweight="bold")
    axes[2].set_xlabel("Skor")
    axes[2].legend(
        fontsize=8.3,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.15),
        ncol=3,
        frameon=True,
    )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_model_comparison_roc_pr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_best_model_diagnostics(
    best_name: str,
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    perm_df: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5))

    # Panel A: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm / cm.sum() * 100
    annot = np.array(
        [[f"{cm[i, j]}\n(%{cm_pct[i, j]:.1f})" for j in range(2)] for i in range(2)]
    )
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Düşük/Orta Risk (0)", "Yüksek Risk (1)"],
        yticklabels=["Düşük/Orta Risk (0)", "Yüksek Risk (1)"],
        annot_kws={"size": 11, "weight": "bold"},
        ax=axes[0],
    )
    axes[0].set_title(f"{best_name}\nTest Seti Karmaşıklık Matrisi (n={len(y_test)})", fontweight="bold")
    axes[0].set_xlabel("Tahmin Edilen Sınıf")
    axes[0].set_ylabel("Gerçek Sınıf")

    # Panel B: Predicted probability separation by true class
    sns.histplot(
        y_proba[y_test == 0],
        bins=12,
        color="#2a9d8f",
        alpha=0.72,
        kde=True,
        ax=axes[1],
        label="Gerçek: Düşük/Orta Risk (0)",
    )
    sns.histplot(
        y_proba[y_test == 1],
        bins=12,
        color="#d9534f",
        alpha=0.72,
        kde=True,
        ax=axes[1],
        label="Gerçek: Yüksek Risk (1)",
    )
    axes[1].axvline(0.5, color="#111111", linestyle="--", lw=1.6, label="Karar Eşiği (0.50)")
    axes[1].set_title("Sınıflara Göre Tahmin Olasılığı Ayrışımı", fontweight="bold")
    axes[1].set_xlabel("Tahmin Edilen Yüksek Risk Olasılığı")
    axes[1].set_ylabel("Katılımcı Sayısı")
    axes[1].legend(fontsize=8.5)

    # Panel C: Permutation Feature Importance (Top 10 raw inputs on Test Set)
    top_perm = perm_df.head(10).iloc[::-1]
    colors = ["#1f4e79" if v > 0 else "#9e9e9e" for v in top_perm["importance_mean"]]
    axes[2].barh(
        top_perm["label_tr"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color=colors,
        alpha=0.9,
        capsize=3,
    )
    axes[2].axvline(0, color="#222222", lw=1.0)
    axes[2].set_title("En Etkili Özellikler (Test Permütasyon Önemi)", fontweight="bold")
    axes[2].set_xlabel("ROC-AUC Düşüşü (30 Tekrar Ort. ± SD)")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_best_model_diagnostics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> dict[str, Any]:
    """Run leakage-free classification and regression model selection & evaluation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_PATH)
    X = df[RAW_MODEL_FEATURES].copy()
    y_cls = df["high_digital_fatigue"].astype(int)
    y_reg = df["digital_fatigue_score"].astype(float)

    # Split FIRST before any fitting, scaling, imputation, or hyperparameter tuning
    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X,
        y_cls,
        y_reg,
        test_size=0.20,
        stratify=y_cls,
        random_state=RANDOM_STATE,
    )

    cv_cls = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cls_specs = _get_classifier_specs()
    cls_results: dict[str, dict[str, Any]] = {}
    fitted_classifiers: dict[str, Any] = {}
    test_probas: dict[str, np.ndarray] = {}

    for name, spec in cls_specs.items():
        pipe = build_full_pipeline(spec["estimator"], scale_numeric=spec["scale_numeric"])
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=spec["param_grid"],
            scoring={"roc_auc": "roc_auc", "f1": "f1"},
            refit="roc_auc",
            cv=cv_cls,
            n_jobs=-1,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            grid.fit(X_train, y_cls_train)
        best_model = grid.best_estimator_
        fitted_classifiers[name] = best_model

        best_idx = grid.best_index_
        cv_roc_mean = float(grid.cv_results_["mean_test_roc_auc"][best_idx])
        cv_roc_std = float(grid.cv_results_["std_test_roc_auc"][best_idx])
        cv_f1_mean = float(grid.cv_results_["mean_test_f1"][best_idx])
        cv_f1_std = float(grid.cv_results_["std_test_f1"][best_idx])

        y_proba = best_model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        test_probas[name] = y_proba

        cls_results[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in grid.best_params_.items()},
            "cv_roc_auc_mean": round(cv_roc_mean, 4),
            "cv_roc_auc_std": round(cv_roc_std, 4),
            "cv_f1_mean": round(cv_f1_mean, 4),
            "cv_f1_std": round(cv_f1_std, 4),
            "test_roc_auc": round(float(roc_auc_score(y_cls_test, y_proba)), 4),
            "test_pr_auc": round(float(average_precision_score(y_cls_test, y_proba)), 4),
            "test_f1": round(float(f1_score(y_cls_test, y_pred)), 4),
            "test_accuracy": round(float(accuracy_score(y_cls_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_cls_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_cls_test, y_pred)), 4),
            "test_brier": round(float(brier_score_loss(y_cls_test, y_proba)), 4),
        }

    # Select winning classifier strictly by CV ROC-AUC (zero test-set selection bias!)
    best_cls_name = max(cls_results, key=lambda k: cls_results[k]["cv_roc_auc_mean"])
    best_cls_model = fitted_classifiers[best_cls_name]
    best_cls_proba = test_probas[best_cls_name]
    best_cls_pred = (best_cls_proba >= 0.5).astype(int)

    # Permutation importance on holdout test set (raw input feature level)
    perm = permutation_importance(
        best_cls_model,
        X_test,
        y_cls_test,
        scoring="roc_auc",
        n_repeats=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": RAW_MODEL_FEATURES,
            "label_tr": [_label_feature_tr(c) for c in RAW_MODEL_FEATURES],
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    # Sensitivity check: 5-Fold Stratified CV excluding 10 straight-liners
    non_sl_mask = df["is_straight_liner"] == 0
    X_nsl = df.loc[non_sl_mask, RAW_MODEL_FEATURES]
    y_nsl = df.loc[non_sl_mask, "high_digital_fatigue"].astype(int)
    nsl_model = clone(best_cls_model)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        nsl_cv_auc = cross_val_score(nsl_model, X_nsl, y_nsl, cv=cv_cls, scoring="roc_auc", n_jobs=-1)
        nsl_cv_f1 = cross_val_score(nsl_model, X_nsl, y_nsl, cv=cv_cls, scoring="f1", n_jobs=-1)
    nsl_sensitivity = {
        "n_without_straight_liners": int(non_sl_mask.sum()),
        "cv_roc_auc_mean": round(float(nsl_cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(nsl_cv_auc.std()), 4),
        "cv_f1_mean": round(float(nsl_cv_f1.mean()), 4),
    }

    # --- Bonus: Regression models for continuous Digital Fatigue Score (1.0 - 5.0) ---
    cv_reg = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    reg_specs = _get_regressor_specs()
    reg_results: dict[str, dict[str, Any]] = {}
    fitted_regressors: dict[str, Any] = {}

    for name, spec in reg_specs.items():
        pipe = build_full_pipeline(spec["estimator"], scale_numeric=spec["scale_numeric"])
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=spec["param_grid"],
            scoring="neg_root_mean_squared_error",
            cv=cv_reg,
            n_jobs=-1,
        )
        grid.fit(X_train, y_reg_train)
        best_reg = grid.best_estimator_
        fitted_regressors[name] = best_reg

        y_reg_pred = np.clip(best_reg.predict(X_test), 1.0, 5.0)
        reg_results[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in grid.best_params_.items()},
            "cv_rmse_mean": round(float(-grid.best_score_), 4),
            "test_rmse": round(float(root_mean_squared_error(y_reg_test, y_reg_pred)), 4),
            "test_mae": round(float(mean_absolute_error(y_reg_test, y_reg_pred)), 4),
            "test_r2": round(float(r2_score(y_reg_test, y_reg_pred)), 4),
        }

    best_reg_name = min(reg_results, key=lambda k: reg_results[k]["cv_rmse_mean"])
    best_reg_model = fitted_regressors[best_reg_name]

    # Save production artifacts
    joblib.dump(best_cls_model, MODELS_DIR / "best_classifier.joblib")
    joblib.dump(best_reg_model, MODELS_DIR / "best_regressor.joblib")

    # Generate diagnostic figures
    _plot_model_comparison(cls_results, y_cls_test, test_probas)
    _plot_best_model_diagnostics(best_cls_name, y_cls_test, best_cls_pred, best_cls_proba, perm_df)

    # Extract Logistic Regression standardized coefficients for interpretable domain insights
    lr_pipe = fitted_classifiers["Logistic Regression"]
    feature_names = lr_pipe.named_steps["preprocessor"].get_feature_names_out()
    lr_coefs = lr_pipe.named_steps["model"].coef_[0]
    lr_top_coefs = (
        pd.DataFrame({"feature": feature_names, "coef": lr_coefs, "odds_ratio": np.exp(lr_coefs)})
        .sort_values("coef", ascending=False)
    )

    summary = {
        "split_info": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive_pct": round(float(y_cls_train.mean() * 100), 2),
            "test_positive_pct": round(float(y_cls_test.mean() * 100), 2),
            "selection_criterion": "5-Fold Stratified CV ROC-AUC (zero test-set leakage)",
        },
        "classification": {
            "best_model": best_cls_name,
            "models": cls_results,
            "best_confusion_matrix": confusion_matrix(y_cls_test, best_cls_pred).tolist(),
            "permutation_importance_top12": perm_df.head(12).round(4).to_dict(orient="records"),
            "straight_liner_sensitivity": nsl_sensitivity,
            "logistic_regression_top_positive_drivers": lr_top_coefs.head(8).round(4).to_dict(orient="records"),
            "logistic_regression_top_protective_drivers": lr_top_coefs.tail(5).round(4).to_dict(orient="records"),
        },
        "regression": {
            "best_model": best_reg_name,
            "models": reg_results,
        },
    }

    with open(MODELS_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    res = train_and_evaluate()
    print("=== AŞAMA 3A: SINIFLANDIRMA & REGRESYON TAMAMLANDI ===")
    print(f"Kazanan Sınıflandırıcı (CV ROC-AUC): {res['classification']['best_model']}")
    for m, vals in res["classification"]["models"].items():
        print(
            f"  {m:22s} | CV AUC={vals['cv_roc_auc_mean']:.4f}±{vals['cv_roc_auc_std']:.4f} "
            f"| Test AUC={vals['test_roc_auc']:.4f} | Test F1={vals['test_f1']:.4f} "
            f"| Acc={vals['test_accuracy']:.4f} | Brier={vals['test_brier']:.4f}"
        )
    print(f"\nKazanan Regresyon Modeli (CV RMSE): {res['regression']['best_model']}")
    for m, vals in res["regression"]["models"].items():
        print(
            f"  {m:28s} | CV RMSE={vals['cv_rmse_mean']:.4f} "
            f"| Test RMSE={vals['test_rmse']:.4f} | MAE={vals['test_mae']:.4f} | R2={vals['test_r2']:.4f}"
        )
