"""FastAPI decision-support web server for Fraudulent Transaction Anomaly Detection."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.spatial.distance import mahalanobis

from src.fraud_engine import (
    CATEGORICAL_COLS,
    MODEL_NUMERIC_COLS,
    add_engineered_features,
    assign_risk_tier,
    explain_row_anomalies,
    recommend_action,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
STATIC_DIR = PROJECT_ROOT / "static"
DECISIONS_PATH = DATA_DIR / "analyst_decisions.json"

app = FastAPI(
    title="SentinelFlow AI — Fraudulent Transaction Anomaly Detection",
    version="1.0.0",
    description="AL23311 Mini Project Decision-Support Prototype",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load artifacts at startup
ARTIFACT: dict[str, Any] = joblib.load(MODELS_DIR / "fraud_pipeline.joblib")
with open(REPORTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
    METRICS_SUMMARY: dict[str, Any] = json.load(f)

DF_SCORED: pd.DataFrame = pd.read_csv(DATA_DIR / "scored_transactions.csv")

if DECISIONS_PATH.exists():
    with open(DECISIONS_PATH, "r", encoding="utf-8") as f:
        ANALYST_DECISIONS: dict[str, dict[str, str]] = json.load(f)
else:
    ANALYST_DECISIONS = {}

for tx_id, info in ANALYST_DECISIONS.items():
    DF_SCORED.loc[DF_SCORED["transaction_id"] == tx_id, "analyst_status"] = info["status"]


class PredictRequest(BaseModel):
    transaction_amount: float = Field(..., gt=0, le=5000000)
    customer_avg_amount: float = Field(..., gt=0, le=5000000)
    transaction_hour: int = Field(..., ge=0, le=23)
    distance_from_home_km: float = Field(..., ge=0, le=20000)
    tx_velocity_1h: int = Field(..., ge=1, le=100)
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    is_international: int = Field(..., ge=0, le=1)
    merchant_category: str
    channel: str
    customer_age: int = Field(34, ge=18, le=100)
    account_tenure_days: int = Field(540, ge=1, le=10000)


class DecisionRequest(BaseModel):
    status: str = Field(..., pattern="^(Confirmed Fraud|Cleared Legitimate|Escalated|Pending Review)$")
    note: Optional[str] = ""


class BatchScoreRequest(BaseModel):
    filename: Optional[str] = "batch.csv"
    csv_content: str


def _scale_single(val: float, lo: float, hi: float) -> float:
    if hi - lo < 1e-9:
        return 0.0
    return float(np.clip(round((val - lo) / (hi - lo) * 100.0, 2), 0.0, 100.0))


def score_dataframe(df_input: pd.DataFrame) -> pd.DataFrame:
    """Apply trained preprocessor and unsupervised ensemble to any transaction DataFrame."""
    df = df_input.copy()
    medians = ARTIFACT["medians"]
    for col, med in medians.items():
        if col not in df.columns:
            df[col] = med
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)

    defaults = {
        "transaction_hour": 12,
        "tx_velocity_1h": 1,
        "is_international": 0,
        "customer_age": 35,
        "account_tenure_days": 500,
        "merchant_category": "Retail",
        "channel": "Online_Web",
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default)

    df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce").clip(lower=1.0)
    df = add_engineered_features(df)

    X = ARTIFACT["preprocessor"].transform(df[MODEL_NUMERIC_COLS + CATEGORICAL_COLS])
    bounds = ARTIFACT["score_bounds"]

    iso_raw = -ARTIFACT["iso_forest"].decision_function(X)
    lof_raw = -ARTIFACT["lof"].decision_function(X)

    num_only = X[:, : len(MODEL_NUMERIC_COLS)]
    mean_vec = ARTIFACT["mean_vec"]
    inv_cov = ARTIFACT["inv_cov"]
    maha_raw = np.array([mahalanobis(row, mean_vec, inv_cov) for row in num_only])

    df["if_score"] = [_scale_single(v, bounds["iso_lo"], bounds["iso_hi"]) for v in iso_raw]
    df["lof_score"] = [_scale_single(v, bounds["lof_lo"], bounds["lof_hi"]) for v in lof_raw]
    df["maha_score"] = [_scale_single(v, bounds["maha_lo"], bounds["maha_hi"]) for v in maha_raw]
    df["anomaly_score"] = np.round(
        0.50 * df["if_score"] + 0.30 * df["lof_score"] + 0.20 * df["maha_score"], 2
    )
    df["is_flagged"] = (df["anomaly_score"] >= ARTIFACT["ensemble_threshold"]).astype(int)
    df["risk_tier"] = [assign_risk_tier(s) for s in df["anomaly_score"]]
    df["recommended_action"] = [recommend_action(t) for t in df["risk_tier"]]
    df["anomaly_reasons"] = [" | ".join(explain_row_anomalies(row)) for _, row in df.iterrows()]
    return df


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/overview")
def get_overview() -> JSONResponse:
    # Build live scatter & score histogram data from DF_SCORED
    norm_sample = DF_SCORED[DF_SCORED["is_fraud"] == 0].sample(min(450, len(DF_SCORED)), random_state=42)
    fraud_rows = DF_SCORED[DF_SCORED["is_fraud"] == 1]

    scatter_points = []
    for _, r in pd.concat([norm_sample, fraud_rows]).iterrows():
        scatter_points.append(
            {
                "id": r["transaction_id"],
                "distance": round(float(r["distance_from_home_km"]), 2),
                "amount": round(float(r["transaction_amount"]), 2),
                "score": float(r["anomaly_score"]),
                "is_fraud": int(r["is_fraud"]),
                "is_flagged": int(r["is_flagged"]),
                "tier": r["risk_tier"],
            }
        )

    # Histogram bins (0-100 in steps of 5)
    bins = np.arange(0, 105, 5)
    norm_hist, _ = np.histogram(DF_SCORED[DF_SCORED["is_fraud"] == 0]["anomaly_score"], bins=bins)
    fraud_hist, _ = np.histogram(DF_SCORED[DF_SCORED["is_fraud"] == 1]["anomaly_score"], bins=bins)
    score_histogram = [
        {"bin": f"{int(bins[i])}-{int(bins[i+1])}", "normal": int(norm_hist[i]), "fraud": int(fraud_hist[i])}
        for i in range(len(bins) - 1)
    ]

    pending_count = int((DF_SCORED["analyst_status"] == "Pending Review").sum())
    confirmed_count = int((DF_SCORED["analyst_status"] == "Confirmed Fraud").sum())
    flagged_count = int((DF_SCORED["is_flagged"] == 1).sum())

    return JSONResponse(
        {
            "metrics": METRICS_SUMMARY,
            "live_queue": {
                "flagged_total": flagged_count,
                "pending_review": pending_count,
                "confirmed_fraud": confirmed_count,
            },
            "scatter_points": scatter_points,
            "score_histogram": score_histogram,
        }
    )


@app.get("/api/transactions")
def list_transactions(
    search: str = Query("", max_length=80),
    risk_tier: str = Query("All"),
    status: str = Query("All"),
    flagged_only: bool = Query(False),
    sort_by: str = Query("anomaly_score"),
    sort_dir: str = Query("desc"),
    page: int = Query(1, ge=1),
    page_size: int = Query(15, ge=5, le=100),
) -> JSONResponse:
    df = DF_SCORED.copy()
    if flagged_only:
        df = df[df["is_flagged"] == 1]
    if risk_tier != "All":
        df = df[df["risk_tier"] == risk_tier]
    if status != "All":
        df = df[df["analyst_status"] == status]
    if search.strip():
        q = search.strip().lower()
        mask = (
            df["transaction_id"].str.lower().str.contains(q, na=False)
            | df["customer_id"].str.lower().str.contains(q, na=False)
            | df["merchant_category"].str.lower().str.contains(q, na=False)
            | df["location"].str.lower().str.contains(q, na=False)
            | df["anomaly_reasons"].str.lower().str.contains(q, na=False)
        )
        df = df[mask]

    allowed_sorts = {"anomaly_score", "transaction_amount", "distance_from_home_km", "tx_velocity_1h", "timestamp"}
    col = sort_by if sort_by in allowed_sorts else "anomaly_score"
    df = df.sort_values(by=col, ascending=(sort_dir.lower() == "asc"))

    total = int(len(df))
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end].copy()

    records = []
    for _, row in page_df.iterrows():
        rec = row.to_dict()
        rec["analyst_note"] = ANALYST_DECISIONS.get(row["transaction_id"], {}).get("note", "")
        records.append(rec)

    return JSONResponse(
        {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, (total + page_size - 1) // page_size),
            "items": records,
        }
    )


@app.post("/api/transactions/{transaction_id}/decision")
def update_transaction_decision(transaction_id: str, payload: DecisionRequest) -> JSONResponse:
    mask = DF_SCORED["transaction_id"] == transaction_id
    if not mask.any():
        raise HTTPException(status_code=404, detail="Transaction not found")

    DF_SCORED.loc[mask, "analyst_status"] = payload.status
    ANALYST_DECISIONS[transaction_id] = {"status": payload.status, "note": payload.note or ""}
    with open(DECISIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(ANALYST_DECISIONS, f, indent=2)

    return JSONResponse(
        {
            "transaction_id": transaction_id,
            "analyst_status": payload.status,
            "note": payload.note or "",
        }
    )


@app.post("/api/predict")
def predict_single_transaction(req: PredictRequest) -> JSONResponse:
    row_dict = req.model_dump()
    row_dict["transaction_id"] = "SIM-LIVE"
    row_dict["customer_id"] = "CUST-SIM"
    df_in = pd.DataFrame([row_dict])
    scored = score_dataframe(df_in).iloc[0]

    # Factor breakdown percentages (0-100 visual diagnostic bars)
    ratio = float(scored["amount_to_avg_ratio"])
    factors = [
        {"name": "Spend Ratio Deviation", "intensity": min(100, round(ratio / 12.0 * 100, 1))},
        {"name": "Geolocation Jump", "intensity": min(100, round(float(req.distance_from_home_km) / 800.0 * 100, 1))},
        {"name": "Velocity Burst (1h)", "intensity": min(100, round(float(req.tx_velocity_1h) / 10.0 * 100, 1))},
        {"name": "Device Trust Risk", "intensity": min(100, round((1.0 - float(req.device_trust_score)) * 100, 1))},
        {
            "name": "Off-Hour / Cross-Border",
            "intensity": min(
                100,
                (50 if int(scored["is_night_tx"]) == 1 else 10) + (50 if req.is_international == 1 else 0),
            ),
        },
    ]

    return JSONResponse(
        {
            "anomaly_score": float(scored["anomaly_score"]),
            "if_score": float(scored["if_score"]),
            "lof_score": float(scored["lof_score"]),
            "maha_score": float(scored["maha_score"]),
            "is_flagged": int(scored["is_flagged"]),
            "risk_tier": str(scored["risk_tier"]),
            "recommended_action": str(scored["recommended_action"]),
            "anomaly_reasons": str(scored["anomaly_reasons"]).split(" | "),
            "amount_to_avg_ratio": round(ratio, 2),
            "threshold": round(float(ARTIFACT["ensemble_threshold"]), 2),
            "factors": factors,
        }
    )


@app.post("/api/batch-score")
def batch_score_csv(payload: BatchScoreRequest) -> JSONResponse:
    try:
        df_in = pd.read_csv(io.StringIO(payload.csv_content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc

    if "transaction_amount" not in df_in.columns:
        raise HTTPException(
            status_code=400,
            detail="CSV must include at least 'transaction_amount' column (download the sample template for full schema).",
        )

    if "transaction_id" not in df_in.columns:
        df_in["transaction_id"] = [f"BATCH-{1001 + i}" for i in range(len(df_in))]
    if "customer_id" not in df_in.columns:
        df_in["customer_id"] = [f"CUST-{500 + i}" for i in range(len(df_in))]

    scored_df = score_dataframe(df_in)
    scored_df = scored_df.sort_values(by="anomaly_score", ascending=False)

    flagged = scored_df[scored_df["is_flagged"] == 1]
    cols_to_return = [
        "transaction_id",
        "customer_id",
        "transaction_amount",
        "merchant_category",
        "channel",
        "distance_from_home_km",
        "tx_velocity_1h",
        "device_trust_score",
        "anomaly_score",
        "risk_tier",
        "is_flagged",
        "recommended_action",
        "anomaly_reasons",
    ]
    available_cols = [c for c in cols_to_return if c in scored_df.columns]

    return JSONResponse(
        {
            "total_rows": int(len(scored_df)),
            "flagged_count": int(len(flagged)),
            "flagged_pct": round(100.0 * len(flagged) / max(1, len(scored_df)), 2),
            "avg_score": round(float(scored_df["anomaly_score"].mean()), 2),
            "tier_breakdown": scored_df["risk_tier"].value_counts().to_dict(),
            "rows": scored_df[available_cols].head(100).to_dict(orient="records"),
            "csv_content": scored_df[available_cols].to_csv(index=False),
        }
    )


@app.get("/api/sample-csv")
def download_sample_csv() -> StreamingResponse:
    sample_normal = DF_SCORED[DF_SCORED["is_fraud"] == 0].sample(20, random_state=7)
    sample_fraud = DF_SCORED[DF_SCORED["is_fraud"] == 1].sample(5, random_state=7)
    sample = pd.concat([sample_normal, sample_fraud]).sample(frac=1.0, random_state=7)
    cols = [
        "transaction_id",
        "customer_id",
        "timestamp",
        "transaction_amount",
        "customer_avg_amount",
        "transaction_hour",
        "distance_from_home_km",
        "tx_velocity_1h",
        "device_trust_score",
        "is_international",
        "merchant_category",
        "channel",
        "location",
        "customer_age",
        "account_tenure_days",
    ]
    csv_buf = io.StringIO()
    sample[cols].to_csv(csv_buf, index=False)
    return StreamingResponse(
        iter([csv_buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_transactions_batch.csv"},
    )


@app.get("/api/download-report")
def download_docx_report() -> FileResponse:
    docx_path = REPORTS_DIR / "AL23311_Mini_Project_Report.docx"
    if not docx_path.exists():
        raise HTTPException(status_code=404, detail="Report DOCX has not been generated yet.")
    return FileResponse(
        docx_path,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename="AL23311_Mini_Project_Report.docx",
    )


app.mount("/figures", StaticFiles(directory=REPORTS_DIR / "figures"), name="figures")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
