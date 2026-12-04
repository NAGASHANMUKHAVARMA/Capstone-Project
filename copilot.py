"""copilot.py -- Part D Task 5: End-to-End Retention Brief Copilot.

Reads top-15 at-risk test subscribers from outputs/retention_priority.csv,
queries subscriber and recharge history from data/tataplay.db, re-scores with
outputs/churn_model.joblib using shared features.build_subscriber_features(),
retrieves relevant retention policies from ChromaDB, calls the LLM with
Pydantic + business-consistency validation and retry, and writes
outputs/retention_briefs.jsonl.
"""
import glob
import json
import os
import sqlite3
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import mock_llm
from features import ALL_FEATURES, build_subscriber_features
from llm_client import call_llm, reset_stats
from policy_rag import build_policy_collection, retrieve_from_collection

DB_PATH = os.path.join("data", "tataplay.db")
OUT_DIR = "outputs"
POLICY_DIR = os.path.join("data", "policies")


class RetentionBrief(BaseModel):
    """Validated JSON structure for retention-desk action briefs."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob: float) -> str:
    """Map churn probability to High (>=0.40), Medium (>=0.20), or Low (<0.20)."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def _load_resources():
    """Load model, segments, priority list, valid policy filenames, and Chroma collection."""
    model = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
    segments = pd.read_csv(os.path.join(OUT_DIR, "segments.csv"))
    priority = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))
    valid_policies = {os.path.basename(p) for p in glob.glob(os.path.join(POLICY_DIR, "*.txt"))}
    collection, _ = build_policy_collection(size=400, overlap=60, collection_name="copilot_policies")
    return model, segments, priority, valid_policies, collection


def build_brief(
    subscriber_id: str,
    conn: sqlite3.Connection,
    model,
    segments: pd.DataFrame,
    priority_row: pd.Series,
    valid_policies: set[str],
    collection,
) -> dict:
    """Build and validate a retention brief for one subscriber."""
    # (i) Query subscriber row and recharge history from SQLite as of 2026-03-31
    sub_sql = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    rech_sql = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ? AND recharge_date <= '2026-03-31'",
        conn,
        params=(subscriber_id,),
    )
    tenure_sql_df = pd.read_sql_query(
        """
        SELECT
            s.tenure_months,
            COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id
           AND r.recharge_date <= '2026-03-31'
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
        """,
        conn,
        params=(subscriber_id,),
    )

    tenure_months = int(tenure_sql_df.iloc[0]["tenure_months"])
    n_failed_6m = int(tenure_sql_df.iloc[0]["n_failed_6m"])

    # Convert SQLite None to np.nan before calling the pipeline
    feat_df = build_subscriber_features(sub_sql, rech_sql).replace({None: np.nan})
    assert int(feat_df.iloc[0]["n_failed_6m"]) == n_failed_6m

    # (ii) Re-score with saved model and assert agreement with retention_priority.csv to 4 decimals
    csv_prob = float(priority_row["churn_probability"])
    rescore_prob = float(model.predict_proba(feat_df[ALL_FEATURES])[:, 1][0])
    assert abs(csv_prob - rescore_prob) < 1e-4, (
        f"Probability mismatch for {subscriber_id}: csv={csv_prob}, rescore={rescore_prob}"
    )
    risk_band = derive_risk_band(csv_prob)

    # (iii) Segment lookup
    seg_match = segments.loc[segments["subscriber_id"] == subscriber_id, "segment_name"]
    segment_name = str(seg_match.iloc[0]) if len(seg_match) else str(priority_row["segment_name"])

    # (iv) Retrieve top-3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
    )
    hits = retrieve_from_collection(collection, query, k=3)
    ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # (v) Call LLM with exact RETENTION BRIEF prompt format
    sys_msg = (
        "RETENTION BRIEF. You are a Tata Play retention copilot. Reply with one JSON object only, "
        "and use ONLY the policy context provided below. Include fields: subscriber_id, risk_band, "
        "recommended_action, policy_source."
    )
    user_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed_6m)}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{ctx_block}"
    )

    # (vi) Pydantic validation + consistency checks with up to 2 retries
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    brief: Optional[RetentionBrief] = None
    attempts = 0
    for attempt in range(3):
        attempts = attempt + 1
        raw_reply = call_llm(messages)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: got {candidate.subscriber_id}, expected {subscriber_id}")
            if candidate.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: got {candidate.risk_band}, expected {risk_band}")
            if candidate.policy_source not in valid_policies:
                raise ValueError(f"policy_source '{candidate.policy_source}' is not a valid policy file")
            brief = candidate
            break
        except (OutputParserException, ValidationError, ValueError, Exception) as exc:
            if attempt < 2:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})
            else:
                raise RuntimeError(f"Failed to produce valid brief for {subscriber_id}: {exc}") from exc

    return {
        "subscriber_id": subscriber_id,
        "churn_probability": round(csv_prob, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed_6m,
        "segment": segment_name,
        "attempts": attempts,
        "brief": json.loads(brief.model_dump_json()),
    }


def main() -> None:
    mock_llm.reset()
    reset_stats()
    model, segments, priority, valid_policies, collection = _load_resources()

    briefs = []
    with sqlite3.connect(DB_PATH) as conn:
        for _, row in priority.iterrows():
            sid = str(row["subscriber_id"])
            briefs.append(
                build_brief(sid, conn, model, segments, row, valid_policies, collection)
            )

    out_path = os.path.join(OUT_DIR, "retention_briefs.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in briefs:
            f.write(json.dumps(item) + "\n")

    print("=== TASK 5: RETENTION COPILOT SUMMARY ===")
    print(f"Total valid & consistent briefs: {len(briefs)} / {len(priority)}")
    band_counts = pd.Series([b["risk_band"] for b in briefs]).value_counts().to_dict()
    action_counts = pd.Series([b["brief"]["recommended_action"] for b in briefs]).value_counts().to_dict()
    source_counts = pd.Series([b["brief"]["policy_source"] for b in briefs]).value_counts().to_dict()
    print("Risk band counts:", band_counts)
    print("Recommended action counts:")
    for act, cnt in action_counts.items():
        print(f"  {cnt:2d}x | {act}")
    print("Policy source counts:", source_counts)
    print(f"Wrote {out_path} ({len(briefs)} lines).")


if __name__ == "__main__":
    main()
