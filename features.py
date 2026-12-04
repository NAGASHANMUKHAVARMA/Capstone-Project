"""features.py -- Shared feature engineering for Part B (churn model) and Part D (copilot).

Computes recharge aggregates (n_success_6m, n_failed_6m, recency_days) as of
2026-03-31 from clean recharges and joins them onto subscriber rows while
preserving missing values as np.nan.
"""
import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_subscriber_features(subs_df: pd.DataFrame, rech_df: pd.DataFrame) -> pd.DataFrame:
    """Join recharge-derived features as of 2026-03-31 onto subscriber rows."""
    subs = subs_df.copy().replace({None: np.nan})
    rech = rech_df.copy()
    rech["recharge_date_dt"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["recharge_date_dt"] <= SNAPSHOT_DATE].copy()

    rech["is_success"] = (rech["status"].astype(str).str.lower() == "success").astype(int)
    rech["is_failed"] = (rech["status"].astype(str).str.lower() == "failed").astype(int)
    rech["success_date"] = rech["recharge_date_dt"].where(rech["is_success"] == 1)

    agg = (
        rech.groupby("subscriber_id", as_index=False)
        .agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum"),
            last_success_date=("success_date", "max"),
        )
    )

    out = subs.merge(agg, on="subscriber_id", how="left")
    out["n_success_6m"] = out["n_success_6m"].fillna(0).astype(int)
    out["n_failed_6m"] = out["n_failed_6m"].fillna(0).astype(int)
    out["recency_days"] = (SNAPSHOT_DATE - out["last_success_date"]).dt.days
    out = out.drop(columns=["last_success_date"])
    out = out.replace({None: np.nan})
    return out
