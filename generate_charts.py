"""Generate high-resolution EDA and model evaluation figures for the report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    }
)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "scored_transactions.csv")
    with open(root / "reports" / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    fig_dir = root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    normal = df[df["is_fraud"] == 0]
    fraud = df[df["is_fraud"] == 1]

    # 1. EDA Multi-Panel Figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Log-Amount Distribution
    ax = axes[0, 0]
    ax.hist(np.log10(normal["transaction_amount"]), bins=32, alpha=0.65, color="#2563eb", density=True, label="Normal")
    ax.hist(np.log10(fraud["transaction_amount"]), bins=24, alpha=0.72, color="#dc2626", density=True, label="Fraudulent")
    ax.set_title("A. Transaction Amount Distribution (Log10 INR)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("log10(Transaction Amount INR)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.6)

    # Panel B: Amount vs Distance Scatter
    ax = axes[0, 1]
    sample_norm = normal.sample(min(1200, len(normal)), random_state=42)
    ax.scatter(
        sample_norm["distance_from_home_km"],
        sample_norm["transaction_amount"] / 1000.0,
        s=14,
        alpha=0.38,
        color="#3b82f6",
        label="Normal",
    )
    ax.scatter(
        fraud["distance_from_home_km"],
        fraud["transaction_amount"] / 1000.0,
        s=26,
        alpha=0.85,
        color="#dc2626",
        edgecolors="#7f1d1d",
        linewidths=0.4,
        label="Fraudulent",
    )
    ax.set_title("B. Amount (k INR) vs. Distance from Home (km)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Distance from Home (km)")
    ax.set_ylabel("Transaction Amount (k INR)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.6)

    # Panel C: Hourly Fraud Count vs Total Transactions
    ax = axes[1, 0]
    hourly = pd.DataFrame(metrics["eda_summary"]["hourly_stats"])
    hourly["fraud_rate"] = 100.0 * hourly["fraud"] / hourly["total"].clip(lower=1)
    ax.bar(hourly["hour"], hourly["fraud_rate"], color="#f59e0b", alpha=0.88, edgecolor="#b45309", linewidth=0.5)
    ax.set_title("C. Fraud Rate (%) by Hour of Day", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Fraud Rate (%)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, axis="y", alpha=0.6)

    # Panel D: Merchant Category Fraud Rate
    ax = axes[1, 1]
    cat_df = pd.DataFrame(metrics["eda_summary"]["category_stats"]).sort_values("fraud_rate_pct", ascending=True)
    colors = ["#dc2626" if r >= 5.0 else "#2563eb" for r in cat_df["fraud_rate_pct"]]
    ax.barh(cat_df["category"], cat_df["fraud_rate_pct"], color=colors, alpha=0.85)
    ax.set_title("D. Fraud Rate (%) by Merchant Category", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Fraud Rate (%)")
    ax.grid(True, axis="x", alpha=0.6)

    plt.tight_layout(pad=2.0)
    plt.savefig(fig_dir / "fig1_eda_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Model Performance Comparison & Ensemble Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, gridspec_kw={"width_ratios": [1.45, 1]})
    fig.patch.set_facecolor("white")

    model_names = list(metrics["model_evaluation"].keys())
    short_names = ["Isolation\nForest", "LOF\n(Novelty)", "Mahalanobis\nDistance", "Hybrid\nEnsemble"]
    prec_vals = [metrics["model_evaluation"][m]["precision"] for m in model_names]
    rec_vals = [metrics["model_evaluation"][m]["recall"] for m in model_names]
    f1_vals = [metrics["model_evaluation"][m]["f1_score"] for m in model_names]
    pr_vals = [metrics["model_evaluation"][m]["pr_auc"] for m in model_names]

    x = np.arange(len(model_names))
    w = 0.19
    ax = axes[0]
    ax.bar(x - 1.5 * w, prec_vals, width=w, label="Precision", color="#3b82f6")
    ax.bar(x - 0.5 * w, rec_vals, width=w, label="Recall", color="#10b981")
    ax.bar(x + 0.5 * w, f1_vals, width=w, label="F1-Score", color="#6366f1")
    ax.bar(x + 1.5 * w, pr_vals, width=w, label="PR-AUC", color="#f59e0b")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title("Model Benchmark Comparison", fontweight="bold", fontsize=11)
    ax.legend(ncol=4, loc="upper center", frameon=True, fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.6)

    # Confusion Matrix
    ax = axes[1]
    cm = metrics["model_evaluation"]["Hybrid Ensemble (IF + LOF + Maha)"]["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Normal", "Predicted Anomaly"], fontsize=9)
    ax.set_yticklabels(["Actual Normal", "Actual Fraud"], fontsize=9)
    ax.set_title("Hybrid Ensemble Confusion Matrix", fontweight="bold", fontsize=11)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            val = mat[i, j]
            color = "white" if val > mat.max() * 0.5 else "#0f172a"
            ax.text(j, i, f"{labels[i][j]}\n{val}", ha="center", va="center", color=color, fontweight="bold", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(pad=1.8)
    plt.savefig(fig_dir / "fig2_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    fig.patch.set_facecolor("white")
    palette = {
        "Isolation Forest": "#2563eb",
        "Local Outlier Factor (LOF)": "#10b981",
        "Mahalanobis Distance": "#f59e0b",
        "Hybrid Ensemble (IF + LOF + Maha)": "#dc2626",
    }

    for m_name, m_data in metrics["model_evaluation"].items():
        lw = 2.4 if "Hybrid" in m_name else 1.6
        axes[0].plot(
            m_data["roc_curve"]["fpr"],
            m_data["roc_curve"]["tpr"],
            label=f"{m_name} (AUC={m_data['roc_auc']:.3f})",
            color=palette[m_name],
            linewidth=lw,
        )
        axes[1].plot(
            m_data["pr_curve"]["recall"],
            m_data["pr_curve"]["precision"],
            label=f"{m_name} (AP={m_data['pr_auc']:.3f})",
            color=palette[m_name],
            linewidth=lw,
        )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1.0)
    axes[0].set_title("ROC Curves Across Detectors", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(True, alpha=0.6)

    axes[1].set_title("Precision-Recall Curves Across Detectors", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(True, alpha=0.6)

    plt.tight_layout(pad=1.8)
    plt.savefig(fig_dir / "fig3_roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Anomaly Score Distribution & Threshold Zones
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.hist(normal["anomaly_score"], bins=40, alpha=0.65, color="#3b82f6", density=True, label="Normal Transactions")
    ax.hist(fraud["anomaly_score"], bins=28, alpha=0.72, color="#dc2626", density=True, label="Fraudulent Transactions")
    thresh = metrics["ensemble_threshold"]
    ax.axvline(thresh, color="#0f172a", linestyle="--", linewidth=1.8, label=f"Operational Cutoff ({thresh:.1f})")
    ax.axvline(80.0, color="#991b1b", linestyle=":", linewidth=1.6, label="Critical Auto-Block (80.0)")
    ax.set_title("Composite Anomaly Score Distribution & Decision Thresholds", fontweight="bold", fontsize=11)
    ax.set_xlabel("Composite Anomaly Risk Score (0 - 100)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, alpha=0.6)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_anomaly_score_risk.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved 4 figures to {fig_dir}")


if __name__ == "__main__":
    main()
