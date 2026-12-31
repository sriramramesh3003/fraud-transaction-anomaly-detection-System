"""Generate a realistic sample financial transactions dataset for anomaly detection.

Produces `data/transactions_raw.csv` containing 5,020 records (5,000 unique
transactions + 20 intentional duplicate records, missing values, and malformed
negative/zero edge amounts) to demonstrate end-to-end data cleaning and
preprocessing alongside realistic fraudulent transaction patterns.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd


MERCHANT_CATEGORIES = [
    "Grocery",
    "Retail",
    "Dining",
    "Fuel",
    "Electronics",
    "Travel",
    "Luxury_Goods",
    "Online_Gaming",
    "Crypto_Exchange",
    "Utilities",
]

CHANNELS = ["POS_Chip", "Online_Web", "Mobile_App", "ATM", "Contactless"]
LOCATIONS = ["Chennai", "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Singapore", "Dubai", "London"]


def generate_transactions(seed: int = 42, n_samples: int = 5000) -> pd.DataFrame:
    """Create synthetic financial transactions with realistic normal and anomalous patterns."""
    rng = np.random.default_rng(seed)

    fraud_rate = 0.032  # 3.2% anomalous / fraudulent transactions (~160 cases)
    n_fraud = int(n_samples * fraud_rate)
    n_normal = n_samples - n_fraud

    # Normal customer behavior (including ~5% legitimate high-value / travel edge cases)
    normal_amounts = np.round(rng.lognormal(mean=7.2, sigma=0.85, size=n_normal), 2)
    legit_high_mask = rng.random(n_normal) < 0.045
    normal_amounts[legit_high_mask] = np.round(rng.uniform(25000, 68000, size=legit_high_mask.sum()), 2)
    normal_amounts = np.clip(normal_amounts, 50.0, 75000.0)
    normal_customer_avg = np.round(normal_amounts * rng.uniform(0.60, 1.45, size=n_normal), 2)
    hour_probs = np.array([
        0.010, 0.008, 0.006, 0.005, 0.006, 0.012,
        0.025, 0.040, 0.055, 0.065, 0.070, 0.072,
        0.075, 0.070, 0.068, 0.065, 0.065, 0.068,
        0.070, 0.065, 0.050, 0.035, 0.025, 0.015,
    ])
    hour_probs = hour_probs / hour_probs.sum()
    normal_hours = rng.choice(
        np.arange(24),
        size=n_normal,
        p=hour_probs,
    )
    normal_distance = np.round(rng.exponential(scale=12.0, size=n_normal), 2)
    normal_distance[legit_high_mask] = np.round(rng.uniform(40, 650, size=legit_high_mask.sum()), 2)
    normal_distance = np.clip(normal_distance, 0.1, 750.0)
    normal_velocity = rng.poisson(lam=1.4, size=n_normal) + 1
    normal_device_trust = np.round(rng.uniform(0.62, 0.99, size=n_normal), 3)
    normal_intl = rng.choice([0, 1], size=n_normal, p=[0.94, 0.06])
    normal_cat = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_normal,
        p=[0.22, 0.18, 0.16, 0.12, 0.09, 0.06, 0.02, 0.03, 0.01, 0.11],
    )
    normal_channel = rng.choice(CHANNELS, size=n_normal, p=[0.34, 0.24, 0.25, 0.06, 0.11])
    normal_loc = rng.choice(LOCATIONS[:6], size=n_normal, p=[0.28, 0.22, 0.18, 0.12, 0.12, 0.08])
    normal_age = rng.integers(18, 72, size=n_normal)
    normal_tenure_days = rng.integers(90, 3650, size=n_normal)

    # Anomalous / Fraudulent patterns (multi-archetype anomalies + stealthy edge cases)
    # Archetype A: High-value card-not-present / luxury / crypto spikes
    # Archetype B: Velocity burst + late-night odd-hour drainage
    # Archetype C: Impossible travel / cross-border distance + low device trust
    # Archetype D: Stealth moderate-amount probing fraud
    archetype = rng.choice([0, 1, 2, 3], size=n_fraud, p=[0.32, 0.28, 0.25, 0.15])
    fraud_amounts = np.where(
        archetype == 0,
        rng.uniform(32000, 185000, size=n_fraud),
        np.where(
            archetype == 1,
            rng.uniform(12000, 75000, size=n_fraud),
            np.where(archetype == 2, rng.uniform(22000, 120000, size=n_fraud), rng.uniform(5500, 19500, size=n_fraud)),
        ),
    )
    fraud_amounts = np.round(fraud_amounts, 2)
    fraud_customer_avg = np.round(rng.uniform(900, 7200, size=n_fraud), 2)
    fraud_hours = np.where(
        archetype == 1,
        rng.choice([0, 1, 2, 3, 4, 23], size=n_fraud),
        rng.choice([0, 1, 2, 3, 4, 5, 11, 14, 19, 21, 22, 23], size=n_fraud),
    )
    fraud_distance = np.where(
        archetype == 2,
        rng.uniform(450, 4800, size=n_fraud),
        np.where(archetype == 3, rng.uniform(12, 180, size=n_fraud), rng.uniform(35, 950, size=n_fraud)),
    )
    fraud_distance = np.round(fraud_distance, 2)
    fraud_velocity = np.where(
        archetype == 1,
        rng.integers(5, 16, size=n_fraud),
        np.where(archetype == 3, rng.integers(3, 6, size=n_fraud), rng.integers(3, 10, size=n_fraud)),
    )
    fraud_device_trust = np.where(
        archetype == 3,
        np.round(rng.uniform(0.40, 0.68, size=n_fraud), 3),
        np.round(rng.uniform(0.08, 0.52, size=n_fraud), 3),
    )
    fraud_intl = np.where(archetype == 2, 1, rng.choice([0, 1], size=n_fraud, p=[0.35, 0.65]))
    fraud_cat = rng.choice(
        ["Electronics", "Luxury_Goods", "Online_Gaming", "Crypto_Exchange", "Travel", "Retail"],
        size=n_fraud,
        p=[0.22, 0.24, 0.16, 0.20, 0.12, 0.06],
    )
    fraud_channel = rng.choice(["Online_Web", "Mobile_App", "ATM", "POS_Chip"], size=n_fraud, p=[0.52, 0.28, 0.14, 0.06])
    fraud_loc = rng.choice(LOCATIONS, size=n_fraud, p=[0.08, 0.07, 0.08, 0.07, 0.05, 0.05, 0.20, 0.22, 0.18])
    fraud_age = rng.integers(20, 65, size=n_fraud)
    fraud_tenure_days = rng.integers(5, 1200, size=n_fraud)

    # Combine
    df_norm = pd.DataFrame(
        {
            "transaction_amount": normal_amounts,
            "customer_avg_amount": normal_customer_avg,
            "transaction_hour": normal_hours,
            "distance_from_home_km": normal_distance,
            "tx_velocity_1h": normal_velocity,
            "device_trust_score": normal_device_trust,
            "is_international": normal_intl,
            "merchant_category": normal_cat,
            "channel": normal_channel,
            "location": normal_loc,
            "customer_age": normal_age,
            "account_tenure_days": normal_tenure_days,
            "is_fraud": 0,
        }
    )

    df_fraud = pd.DataFrame(
        {
            "transaction_amount": fraud_amounts,
            "customer_avg_amount": fraud_customer_avg,
            "transaction_hour": fraud_hours,
            "distance_from_home_km": fraud_distance,
            "tx_velocity_1h": fraud_velocity,
            "device_trust_score": fraud_device_trust,
            "is_international": fraud_intl,
            "merchant_category": fraud_cat,
            "channel": fraud_channel,
            "location": fraud_loc,
            "customer_age": fraud_age,
            "account_tenure_days": fraud_tenure_days,
            "is_fraud": 1,
        }
    )

    df = pd.concat([df_norm, df_fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Add timestamps spanning 30 days & IDs
    base_ts = pd.Timestamp("2026-11-01 00:00:00")
    day_offsets = rng.integers(0, 30, size=len(df))
    minute_offsets = rng.integers(0, 60, size=len(df))
    timestamps = [
        base_ts + pd.Timedelta(days=int(d), hours=int(h), minutes=int(m))
        for d, h, m in zip(day_offsets, df["transaction_hour"], minute_offsets)
    ]

    df.insert(0, "transaction_id", [f"TXN-{100001 + i}" for i in range(len(df))])
    df.insert(1, "customer_id", [f"CUST-{rng.integers(1001, 1850)}" for _ in range(len(df))])
    df.insert(2, "timestamp", pd.Series(timestamps).dt.strftime("%Y-%m-%d %H:%M:%S"))

    # Inject realistic data quality imperfections into raw dataset
    # 1) Missing values (~1.5% across selected columns)
    for col, frac in [
        ("distance_from_home_km", 0.012),
        ("device_trust_score", 0.014),
        ("customer_avg_amount", 0.008),
        ("merchant_category", 0.006),
    ]:
        idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
        df.loc[idx, col] = np.nan

    # 2) Corrupted negative / zero amounts (8 rows)
    corrupt_idx = rng.choice(df[df["is_fraud"] == 0].index, size=8, replace=False)
    df.loc[corrupt_idx[:5], "transaction_amount"] = -rng.uniform(10, 500, size=5).round(2)
    df.loc[corrupt_idx[5:], "transaction_amount"] = 0.0

    # 3) Duplicate rows (20 rows)
    dup_rows = df.sample(n=20, random_state=seed)
    df_raw = pd.concat([df, dup_rows], ignore_index=True)
    return df_raw


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "transactions_raw.csv"
    df_raw = generate_transactions()
    df_raw.to_csv(out_path, index=False)
    print(f"Generated {len(df_raw)} raw records -> {out_path}")
    print(f"Fraud count (raw): {int(df_raw['is_fraud'].sum())}")


if __name__ == "__main__":
    main()
