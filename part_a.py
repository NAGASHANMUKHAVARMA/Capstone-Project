"""part_a.py -- Part A: Data Foundation (Audit, Clean, Store, Query).

Reads data/raw/{subscribers,recharges,plans}.csv, audits raw quality issues,
cleans subscribers and recharges without imputing missing values, saves clean
CSVs to data/clean/, loads them into SQLite (data/tataplay.db), and executes
the four SQL queries in sql/queries.sql.
"""
import os
import shutil
import sqlite3
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")

CITY_MAP = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def audit_raw(subs_raw: pd.DataFrame, rech_raw: pd.DataFrame) -> None:
    """Print schema, missingness, and reference audit metrics for raw tables."""
    print("=== RAW AUDIT: subscribers.csv ===")
    print(f"Shape: {subs_raw.shape}")
    print("Dtypes:\n" + subs_raw.dtypes.to_string())
    miss_s = pd.DataFrame({
        "missing_count": subs_raw.isna().sum(),
        "missing_pct": (subs_raw.isna().mean() * 100).round(2),
    })
    print("Missing values:\n" + miss_s.to_string())

    exact_dups_s = int(subs_raw.duplicated().sum())
    distinct_sids = int(subs_raw["subscriber_id"].nunique())
    blank_age = int(subs_raw["age"].isna().sum())
    age_num = pd.to_numeric(subs_raw["age"], errors="coerce")
    bad_age = int(((age_num < 10) | (age_num > 100)).sum())
    blank_pay = int(subs_raw["payment_mode"].isna().sum())
    raw_cities = int(subs_raw["city"].dropna().nunique())
    raw_auto = int(subs_raw["auto_renew"].dropna().nunique())
    blank_nxt = int(subs_raw["next_cycle_recharge_inr"].isna().sum())
    print(
        f"Summary: rows={len(subs_raw)}, exact_dups={exact_dups_s}, "
        f"distinct_subscriber_id={distinct_sids}, blank_age={blank_age}, "
        f"age_outside_10_100={bad_age}, blank_payment_mode={blank_pay}, "
        f"distinct_raw_city={raw_cities}, distinct_raw_auto_renew={raw_auto}, "
        f"blank_next_cycle={blank_nxt}"
    )

    print("\n=== RAW AUDIT: recharges.csv ===")
    print(f"Shape: {rech_raw.shape}")
    print("Dtypes:\n" + rech_raw.dtypes.to_string())
    miss_r = pd.DataFrame({
        "missing_count": rech_raw.isna().sum(),
        "missing_pct": (rech_raw.isna().mean() * 100).round(2),
    })
    print("Missing values:\n" + miss_r.to_string())

    exact_dups_r = int(rech_raw.duplicated().sum())
    distinct_rids = int(rech_raw["recharge_id"].nunique())
    amt_num = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    non_num_amt = int(amt_num.isna().sum())
    raw_status = int(rech_raw["status"].dropna().nunique())
    orphan_rows = int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum())
    print(
        f"Summary: rows={len(rech_raw)}, exact_dups={exact_dups_r}, "
        f"distinct_recharge_id={distinct_rids}, non_numeric_amount={non_num_amt}, "
        f"distinct_raw_status={raw_status}, orphan_subscriber_rows={orphan_rows}"
    )


def clean_subscribers(subs_raw: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate and standardize subscribers without filling missing values."""
    df = subs_raw.drop_duplicates().copy()
    dups_removed = len(subs_raw) - len(df)

    raw_city_before = df["city"].copy()
    df["city"] = df["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    city_changed = int((raw_city_before != df["city"]).sum())

    raw_auto_before = df["auto_renew"].copy()
    df["auto_renew"] = df["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_RENEW_MAP)
    auto_changed = int((raw_auto_before != df["auto_renew"]).sum())

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    invalid_age_mask = (df["age"] < 10) | (df["age"] > 100)
    ages_nullified = int(invalid_age_mask.sum())
    df.loc[invalid_age_mask, "age"] = float("nan")

    print("\n=== CLEAN: subscribers ===")
    print(
        f"Rules applied: dropped_exact_dups={dups_removed}, "
        f"standardized_city={city_changed}, standardized_auto_renew={auto_changed}, "
        f"invalid_ages_set_nan={ages_nullified}"
    )
    print("Remaining rows:", len(df))
    print("City counts:\n" + df["city"].value_counts().to_string())
    print("Auto-renew counts:\n" + df["auto_renew"].value_counts().to_string())
    print(
        f"Remaining missing: age={int(df['age'].isna().sum())}, "
        f"payment_mode={int(df['payment_mode'].isna().sum())}"
    )
    churned_n = int(df["churned"].sum())
    print(f"Churned subscribers: {churned_n} ({churned_n / len(df) * 100:.2f}%)")
    return df


def clean_recharges(rech_raw: pd.DataFrame, subs_clean: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, drop orphans, normalize status/date, and rebuild non-numeric amounts."""
    df = rech_raw.drop_duplicates().copy()
    dups_removed = len(rech_raw) - len(df)

    valid_ids = set(subs_clean["subscriber_id"])
    orphan_mask = ~df["subscriber_id"].isin(valid_ids)
    orphans_removed = int(orphan_mask.sum())
    df = df.loc[~orphan_mask].copy()

    raw_status_before = df["status"].copy()
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    status_changed = int((raw_status_before != df["status"]).sum())

    amt_num = pd.to_numeric(df["amount_inr"], errors="coerce")
    bad_amt_mask = amt_num.isna()
    amounts_rebuilt = int(bad_amt_mask.sum())
    monthly_lookup = subs_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    rebuilt_vals = df.loc[bad_amt_mask, "subscriber_id"].map(monthly_lookup)
    df["amount_inr"] = amt_num
    df.loc[bad_amt_mask, "amount_inr"] = rebuilt_vals
    df["amount_inr"] = df["amount_inr"].astype(float)

    df["recharge_date"] = pd.to_datetime(df["recharge_date"]).dt.strftime("%Y-%m-%d")

    print("\n=== CLEAN: recharges ===")
    print(
        f"Rules applied: dropped_exact_dups={dups_removed}, "
        f"dropped_orphans={orphans_removed}, lowercased_status={status_changed}, "
        f"rebuilt_amounts={amounts_rebuilt}"
    )
    print("Remaining rows:", len(df))
    print("Status counts:\n" + df["status"].value_counts().to_string())
    succ_sum = df.loc[df["status"] == "success", "amount_inr"].sum()
    print(f"Total successful recharge amount: INR {succ_sum:,.0f}")
    return df


def store_and_query(
    subs_clean: pd.DataFrame,
    rech_clean: pd.DataFrame,
    plans_clean: pd.DataFrame,
) -> None:
    """Load clean tables into SQLite and execute the four queries in sql/queries.sql."""
    with sqlite3.connect(DB_PATH) as conn:
        subs_clean.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech_clean.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_clean.to_sql("plans", conn, if_exists="replace", index=False)

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            sql_text = f.read()
        statements = [s.strip() for s in sql_text.split(";") if s.strip()]

        print("\n=== SQL QUERIES ===")
        q1 = pd.read_sql_query(statements[0], conn)
        print("\n-- Q1: Revenue by plan --")
        print(q1.to_string(index=False))

        # Confirm one row with pandas groupby
        merged = (
            rech_clean[rech_clean["status"] == "success"]
            .merge(subs_clean[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner")
            .merge(plans_clean[["plan_id", "plan_name"]], on="plan_id", how="inner")
        )
        pd_q1 = (
            merged.groupby("plan_name", as_index=False)
            .agg(
                total_revenue_inr=("amount_inr", "sum"),
                avg_recharge_inr=("amount_inr", "mean"),
                distinct_subscribers=("subscriber_id", "nunique"),
            )
            .sort_values("total_revenue_inr", ascending=False)
        )
        pd_q1["avg_recharge_inr"] = pd_q1["avg_recharge_inr"].round(2)
        print("Pandas check (top row):", pd_q1.iloc[0].to_dict())

        q2 = pd.read_sql_query(statements[1], conn)
        tenure0 = int((q2["tenure_months"] == 0).sum())
        print("\n-- Q2: Subscribers who never successfully recharged --")
        print(f"Count={len(q2)}, tenure_months_0={tenure0}")

        q3 = pd.read_sql_query(statements[2], conn)
        rank1_counts = q3[q3["rank_val"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        row1_counts = q3[q3["row_num_val"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        kolkata_top4 = q3[q3["city"] == "Kolkata"].head(4)
        print("\n-- Q3: Ranking within a city --")
        print("RANK()=1 counts per city:", rank1_counts)
        print("ROW_NUMBER()=1 counts per city:", row1_counts)
        print("Kolkata first 4 rows:\n" + kolkata_top4.to_string(index=False))

        q4 = pd.read_sql_query(statements[3], conn)
        print("\n-- Q4: Running total for TP00010 --")
        print(q4.to_string(index=False))


def main() -> None:
    os.makedirs(CLEAN_DIR, exist_ok=True)
    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"))
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"))
    plans_raw = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))

    audit_raw(subs_raw, rech_raw)
    subs_clean = clean_subscribers(subs_raw)
    rech_clean = clean_recharges(rech_raw, subs_clean)

    subs_clean.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech_clean.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))

    store_and_query(subs_clean, rech_clean, plans_raw)


if __name__ == "__main__":
    main()
