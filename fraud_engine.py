"""End-to-end preprocessing, anomaly detection, evaluation, and scoring engine.

Trains unsupervised anomaly detection models (Isolation Forest, Local Outlier
Factor, and Robust Statistical Z-Score / Mahalanobis Distance) on financial
transaction records, evaluates them against held validation labels, and exports
the trained pipeline, scored dataset, and comprehensive analytics JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


NUMERIC_BASE_COLS = [
    "transaction_amount",
    "customer_avg_amount",
    "transaction_hour",
    "distance_from_home_km",
    "tx_velocity_1h",
    "device_trust_score",
    "is_international",
    "customer_age",
    "account_tenure_days",
]

ENGINEERED_NUMERIC_COLS = [
    "log_amount",
    "amount_to_avg_ratio",
    "is_night_tx",
    "velocity_distance_index",
    "trust_risk_inverse",
]

CATEGORICAL_COLS = ["merchant_category", "channel"]

MODEL_NUMERIC_COLS = NUMERIC_BASE_COLS + ENGINEERED_NUMERIC_COLS


def clean_and_engineer_features(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw transaction records and create domain-specific anomaly features."""
    stats: dict[str, Any] = {
        "raw_rows": int(len(df_raw)),
        "missing_before": {col: int(df_raw[col].isna().sum()) for col in df_raw.columns if df_raw[col].isna().sum() > 0},
    }

    df = df_raw.copy()
    # 1. Deduplicate exact transaction records
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["transaction_id"], keep="first").reset_index(drop=True)
    stats["duplicates_removed"] = int(before_dedup - len(df))

    # 2. Remove invalid non-positive transaction amounts
    invalid_mask = df["transaction_amount"].isna() | (df["transaction_amount"] <= 0)
    stats["invalid_amount_rows_removed"] = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].reset_index(drop=True)

    # 3. Missing value imputation (reported & applied cleanly)
    for col in ["distance_from_home_km", "device_trust_score", "customer_avg_amount"]:
        median_val = float(df[col].median())
        df[col] = df[col].fillna(median_val)

    mode_cat = str(df["merchant_category"].mode().iloc[0])
    df["merchant_category"] = df["merchant_category"].fillna(mode_cat)

    # 4. Feature engineering
    df = add_engineered_features(df)
    stats["clean_rows"] = int(len(df))
    stats["missing_after"] = int(df.isna().sum().sum())
    return df, stats


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add transformed & behavioral ratio features for anomaly detection."""
    out = df.copy()
    out["log_amount"] = np.log1p(np.clip(out["transaction_amount"], 0, None))
    safe_avg = np.clip(out["customer_avg_amount"], 1.0, None)
    out["amount_to_avg_ratio"] = np.round(out["transaction_amount"] / safe_avg, 4)
    out["is_night_tx"] = out["transaction_hour"].isin([0, 1, 2, 3, 4, 23]).astype(int)
    out["velocity_distance_index"] = np.round(
        out["tx_velocity_1h"] * np.log1p(np.clip(out["distance_from_home_km"], 0, None)), 4
    )
    out["trust_risk_inverse"] = np.round(1.0 - np.clip(out["device_trust_score"], 0.0, 1.0), 4)
    return out


def compute_iqr_outlier_profile(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute IQR fences and outlier percentages for key numeric features."""
    profile: dict[str, dict[str, float]] = {}
    for col in [
        "transaction_amount",
        "distance_from_home_km",
        "tx_velocity_1h",
        "device_trust_score",
        "amount_to_avg_ratio",
    ]:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        profile[col] = {
            "q1": round(q1, 3),
            "median": round(float(df[col].median()), 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),
            "lower_fence": round(lower, 3),
            "upper_fence": round(upper, 3),
            "outlier_count": outliers,
            "outlier_pct": round(100.0 * outliers / len(df), 2),
        }
    return profile


def normalize_scores(raw_scores: np.ndarray, higher_is_anomalous: bool = True) -> np.ndarray:
    """Min-max scale scores to [0, 100] using robust 1st-99th percentile bounds."""
    scores = raw_scores if higher_is_anomalous else -raw_scores
    lo = float(np.percentile(scores, 1))
    hi = float(np.percentile(scores, 99))
    if hi - lo < 1e-9:
        return np.zeros_like(scores, dtype=float)
    scaled = (scores - lo) / (hi - lo) * 100.0
    return np.clip(np.round(scaled, 2), 0.0, 100.0)


def build_preprocessor() -> ColumnTransformer:
    """Create scikit-learn preprocessing transformer with RobustScaler and OneHotEncoder."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, MODEL_NUMERIC_COLS),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    """Compute binary classification & ranking metrics for an anomaly detector."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr_rate = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))

    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_score)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)

    # Subsample curves cleanly for lightweight JSON transport
    roc_idx = np.linspace(0, len(fpr_curve) - 1, min(60, len(fpr_curve)), dtype=int)
    pr_idx = np.linspace(0, len(prec_curve) - 1, min(60, len(prec_curve)), dtype=int)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "specificity": round(specificity, 4),
        "false_positive_rate": round(fpr_rate, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr_curve[roc_idx]],
            "tpr": [round(float(x), 4) for x in tpr_curve[roc_idx]],
        },
        "pr_curve": {
            "recall": [round(float(x), 4) for x in rec_curve[pr_idx]],
            "precision": [round(float(x), 4) for x in prec_curve[pr_idx]],
        },
    }


def explain_row_anomalies(row: pd.Series) -> list[str]:
    """Generate human-readable anomaly driver tags for decision support."""
    reasons: list[str] = []
    if row["amount_to_avg_ratio"] >= 4.0:
        reasons.append(f"Spend spike ({row['amount_to_avg_ratio']:.1f}x avg)")
    if row["transaction_amount"] >= 30000:
        reasons.append("High-value transaction")
    if row["distance_from_home_km"] >= 200:
        reasons.append(f"Geolocation jump ({row['distance_from_home_km']:.0f} km)")
    if row["tx_velocity_1h"] >= 4:
        reasons.append(f"Velocity burst ({int(row['tx_velocity_1h'])} tx/hr)")
    if row["device_trust_score"] <= 0.50:
        reasons.append(f"Low device trust ({row['device_trust_score']:.2f})")
    if int(row["is_night_tx"]) == 1:
        reasons.append(f"Off-hour activity ({int(row['transaction_hour']):02d}:00)")
    if int(row["is_international"]) == 1:
        reasons.append("Cross-border transaction")
    if row["merchant_category"] in ("Crypto_Exchange", "Luxury_Goods", "Online_Gaming"):
        reasons.append(f"High-risk MCC ({row['merchant_category']})")
    if not reasons:
        reasons.append("Normal behavioral profile")
    return reasons


def assign_risk_tier(score: float) -> str:
    """Map composite anomaly score [0-100] to operational risk tier."""
    if score >= 80.0:
        return "Critical"
    if score >= 60.0:
        return "High"
    if score >= 38.0:
        return "Medium"
    return "Low"


def recommend_action(tier: str) -> str:
    """Prescriptive action recommendation for analysts and automated rules."""
    return {
        "Critical": "Block & Freeze Card + Immediate Outbound Verification",
        "High": "Hold Settlement + Trigger Step-Up 2FA / Analyst Review",
        "Medium": "Soft Alert + Monitor Subsequent Velocity Window",
        "Low": "Auto-Approve Settlement",
    }[tier]


def run_pipeline() -> dict[str, Any]:
    """Execute full cleaning, training, evaluation, and artifact generation."""
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "transactions_raw.csv"
    clean_path = project_root / "data" / "transactions_clean.csv"
    scored_path = project_root / "data" / "scored_transactions.csv"
    model_path = project_root / "models" / "fraud_pipeline.joblib"
    metrics_path = project_root / "reports" / "metrics_summary.json"

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(raw_path)
    df_clean, cleaning_stats = clean_and_engineer_features(df_raw)
    df_clean.to_csv(clean_path, index=False)

    iqr_profile = compute_iqr_outlier_profile(df_clean)

    # Fit preprocessor and transform features (unsupervised: does NOT use is_fraud)
    preprocessor = build_preprocessor()
    X_features = preprocessor.fit_transform(df_clean[MODEL_NUMERIC_COLS + CATEGORICAL_COLS])

    # Model 1: Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=250,
        max_samples="auto",
        contamination=0.035,
        random_state=42,
        n_jobs=-1,
    )
    iso_pred_raw = iso_forest.fit_predict(X_features)
    iso_raw_score = -iso_forest.decision_function(X_features)  # higher = more anomalous
    iso_pred = (iso_pred_raw == -1).astype(int)
    iso_score_100 = normalize_scores(iso_raw_score, higher_is_anomalous=True)

    # Model 2: Local Outlier Factor (novelty=True so live API scoring works!)
    lof = LocalOutlierFactor(
        n_neighbors=120,
        contamination=0.035,
        novelty=True,
    )
    lof.fit(X_features)
    lof_pred_raw = lof.predict(X_features)
    lof_raw_score = -lof.decision_function(X_features)
    lof_pred = (lof_pred_raw == -1).astype(int)
    lof_score_100 = normalize_scores(lof_raw_score, higher_is_anomalous=True)

    # Model 3: Statistical Mahalanobis / Robust Z-Score Baseline (on numeric subspace)
    num_only = X_features[:, : len(MODEL_NUMERIC_COLS)]
    mean_vec = np.mean(num_only, axis=0)
    cov_mat = np.cov(num_only, rowvar=False) + np.eye(num_only.shape[1]) * 1e-4
    inv_cov = np.linalg.pinv(cov_mat)
    maha_dists = np.array([mahalanobis(row, mean_vec, inv_cov) for row in num_only])
    maha_threshold = float(np.percentile(maha_dists, 96.5))
    maha_pred = (maha_dists >= maha_threshold).astype(int)
    maha_score_100 = normalize_scores(maha_dists, higher_is_anomalous=True)

    # Composite Ensemble Anomaly Score (weighted fusion of IF + LOF + Mahalanobis)
    ensemble_score = np.round(0.50 * iso_score_100 + 0.30 * lof_score_100 + 0.20 * maha_score_100, 2)
    ensemble_threshold = float(np.percentile(ensemble_score, 96.5))
    ensemble_pred = (ensemble_score >= ensemble_threshold).astype(int)

    # Evaluate all models against validation ground truth
    y_true = df_clean["is_fraud"].to_numpy()
    eval_results = {
        "Isolation Forest": evaluate_predictions(y_true, iso_pred, iso_score_100),
        "Local Outlier Factor (LOF)": evaluate_predictions(y_true, lof_pred, lof_score_100),
        "Mahalanobis Distance": evaluate_predictions(y_true, maha_pred, maha_score_100),
        "Hybrid Ensemble (IF + LOF + Maha)": evaluate_predictions(y_true, ensemble_pred, ensemble_score),
    }

    # Attach predictions & insights to scored dataframe
    df_scored = df_clean.copy()
    df_scored["if_score"] = iso_score_100
    df_scored["lof_score"] = lof_score_100
    df_scored["maha_score"] = maha_score_100
    df_scored["anomaly_score"] = ensemble_score
    df_scored["is_flagged"] = ensemble_pred
    df_scored["risk_tier"] = [assign_risk_tier(s) for s in ensemble_score]
    df_scored["recommended_action"] = [recommend_action(t) for t in df_scored["risk_tier"]]
    df_scored["anomaly_reasons"] = [" | ".join(explain_row_anomalies(row)) for _, row in df_scored.iterrows()]
    df_scored["analyst_status"] = np.where(df_scored["is_flagged"] == 1, "Pending Review", "Auto-Cleared")

    df_scored.to_csv(scored_path, index=False)

    # Descriptive EDA summary statistics for report and dashboard
    fraud_df = df_scored[df_scored["is_fraud"] == 1]
    normal_df = df_scored[df_scored["is_fraud"] == 0]

    eda_summary = {
        "total_transactions": int(len(df_scored)),
        "fraud_transactions": int(len(fraud_df)),
        "normal_transactions": int(len(normal_df)),
        "fraud_rate_pct": round(100.0 * len(fraud_df) / len(df_scored), 2),
        "total_volume_inr": round(float(df_scored["transaction_amount"].sum()), 2),
        "fraud_volume_inr": round(float(fraud_df["transaction_amount"].sum()), 2),
        "prevented_loss_inr": round(float(df_scored[(df_scored["is_fraud"] == 1) & (df_scored["is_flagged"] == 1)]["transaction_amount"].sum()), 2),
        "feature_comparison": {
            col: {
                "normal_mean": round(float(normal_df[col].mean()), 2),
                "normal_median": round(float(normal_df[col].median()), 2),
                "fraud_mean": round(float(fraud_df[col].mean()), 2),
                "fraud_median": round(float(fraud_df[col].median()), 2),
            }
            for col in [
                "transaction_amount",
                "distance_from_home_km",
                "tx_velocity_1h",
                "device_trust_score",
                "amount_to_avg_ratio",
            ]
        },
        "risk_tier_counts": df_scored["risk_tier"].value_counts().to_dict(),
        "hourly_stats": [
            {
                "hour": int(h),
                "total": int((df_scored["transaction_hour"] == h).sum()),
                "fraud": int(((df_scored["transaction_hour"] == h) & (df_scored["is_fraud"] == 1)).sum()),
                "flagged": int(((df_scored["transaction_hour"] == h) & (df_scored["is_flagged"] == 1)).sum()),
            }
            for h in range(24)
        ],
        "category_stats": [
            {
                "category": cat,
                "total": int(grp.shape[0]),
                "fraud": int(grp["is_fraud"].sum()),
                "fraud_rate_pct": round(100.0 * grp["is_fraud"].mean(), 2),
                "avg_amount": round(float(grp["transaction_amount"].mean()), 2),
            }
            for cat, grp in df_scored.groupby("merchant_category")
        ],
    }

    summary = {
        "cleaning_stats": cleaning_stats,
        "iqr_outlier_profile": iqr_profile,
        "eda_summary": eda_summary,
        "model_evaluation": eval_results,
        "ensemble_threshold": round(ensemble_threshold, 2),
        "maha_threshold": round(maha_threshold, 4),
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save trained artifacts for live API inference
    artifact = {
        "preprocessor": preprocessor,
        "iso_forest": iso_forest,
        "lof": lof,
        "mean_vec": mean_vec,
        "inv_cov": inv_cov,
        "score_bounds": {
            "iso_lo": float(np.percentile(iso_raw_score, 1)),
            "iso_hi": float(np.percentile(iso_raw_score, 99)),
            "lof_lo": float(np.percentile(lof_raw_score, 1)),
            "lof_hi": float(np.percentile(lof_raw_score, 99)),
            "maha_lo": float(np.percentile(maha_dists, 1)),
            "maha_hi": float(np.percentile(maha_dists, 99)),
        },
        "ensemble_threshold": ensemble_threshold,
        "medians": {
            "distance_from_home_km": float(df_clean["distance_from_home_km"].median()),
            "device_trust_score": float(df_clean["device_trust_score"].median()),
            "customer_avg_amount": float(df_clean["customer_avg_amount"].median()),
        },
    }
    joblib.dump(artifact, model_path)

    print("Pipeline complete!")
    for name, m in eval_results.items():
        print(
            f"  {name:35s} | P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1_score']:.3f} ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f}"
        )
    return summary


if __name__ == "__main__":
    run_pipeline()
