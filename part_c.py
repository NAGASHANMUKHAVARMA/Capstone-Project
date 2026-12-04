"""part_c.py -- Part C: Segments, Spend Model and Revenue at Risk.

Performs K-means segmentation (K=2..8 sweep, profiling at K=4, hand-computed
assignment verification), collinearity & Ridge/Lasso spend regression with
stability experiment, and computes top-15 revenue-at-risk subscribers.
Writes outputs/segments.csv and outputs/retention_priority.csv.
"""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
CHOSEN_K = 4


def run_clustering(subs: pd.DataFrame) -> pd.DataFrame:
    """Run K-means sweep K=2..8, profile K=4, verify hand assignment, save segments."""
    cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(subs[cluster_cols])

    print("=== TASK 1: K-MEANS SWEEP (K=2..8) ===")
    models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        models[k] = (km, labels)
        print(f"  K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")

    km_final, labels_final = models[CHOSEN_K]
    prof_df = subs.copy()
    prof_df["segment_id"] = labels_final

    summary = (
        prof_df.groupby("segment_id", as_index=False)
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_monthly_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
    )

    # Name segments deterministically from their business profiles
    premium_id = int(summary.loc[summary["mean_monthly_inr"].idxmax(), "segment_id"])
    at_risk_id = int(summary.loc[summary["churn_rate"].idxmax(), "segment_id"])
    remaining = [sid for sid in summary["segment_id"].tolist() if sid not in (premium_id, at_risk_id)]
    # Between the two remaining clusters, the higher-hours/higher-tenure one is Loyal Core, the other Budget Casual
    rem_sorted = summary[summary["segment_id"].isin(remaining)].sort_values("mean_monthly_inr", ascending=False)
    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
    }
    if len(rem_sorted) == 2:
        name_map[int(rem_sorted.iloc[0]["segment_id"])] = "Steady Family"
        name_map[int(rem_sorted.iloc[1]["segment_id"])] = "Budget Casual"

    summary["segment_name"] = summary["segment_id"].map(name_map)
    print(f"\n=== TASK 2: SEGMENT PROFILE (K={CHOSEN_K}) ===")
    print(summary.round({"mean_tenure": 2, "mean_hours": 2, "mean_monthly_inr": 2, "churn_rate": 4}).to_string(index=False))

    # Hand assignment of new subscriber: tenure=4, hours=15, monthly_recharge=520
    new_raw = np.array([4.0, 15.0, 520.0])
    new_scaled = (new_raw - scaler.mean_) / scaler.scale_
    dists = {
        int(cid): float(np.linalg.norm(new_scaled - km_final.cluster_centers_[cid]))
        for cid in range(CHOSEN_K)
    }
    hand_cid = min(dists, key=dists.get)
    pred_cid = int(km_final.predict(new_scaled.reshape(1, -1))[0])
    assert hand_cid == pred_cid

    print("\n=== TASK 2: HAND ASSIGNMENT FOR (4, 15, 520) ===")
    print("Scaled vector:", np.round(new_scaled, 4).tolist())
    for cid, d in sorted(dists.items(), key=lambda x: x[1]):
        print(f"  segment_id={cid} ({name_map[cid]}): distance={d:.4f}")
    print(f"Hand nearest={hand_cid} ({name_map[hand_cid]}), kmeans.predict={pred_cid} (match=True)")

    segments_out = pd.DataFrame({
        "subscriber_id": prof_df["subscriber_id"],
        "segment_id": prof_df["segment_id"],
        "segment_name": prof_df["segment_id"].map(name_map),
    })
    seg_path = os.path.join(OUT_DIR, "segments.csv")
    segments_out.to_csv(seg_path, index=False)
    print(f"Wrote {seg_path} ({len(segments_out)} rows).")
    return segments_out


def run_spend_model(subs: pd.DataFrame) -> Pipeline:
    """Analyze collinearity, train Ridge/Lasso spend models, run stability check."""
    view_cols = [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
    ]
    corr = subs[view_cols].corr()
    print("\n=== TASK 3(a): VIEWING FEATURE CORRELATION MATRIX ===")
    print(corr.round(3).to_string())
    print("Pairs with |r| > 0.9:")
    for i in range(len(view_cols)):
        for j in range(i + 1, len(view_cols)):
            r = corr.iloc[i, j]
            if abs(r) > 0.9:
                print(f"  {view_cols[i]} -- {view_cols[j]}: {r:.3f}")

    # Task 3(b): Predict next_cycle_recharge_inr on active subscribers (churned == 0)
    active = subs[subs["churned"] == 0].copy()
    reg_features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
    X = active[reg_features]
    y = active["next_cycle_recharge_inr"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n=== TASK 3(b): SPEND MODEL SPLIT ===\nTrain={len(X_train)}, Test={len(X_test)}")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    lin_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    lin_pipe.fit(X_train, y_train)
    lin_pred = lin_pipe.predict(X_test)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_train, y_train)
    ridge_pred = ridge_grid.best_estimator_.predict(X_test)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_train, y_train)
    lasso_pred = lasso_grid.best_estimator_.predict(X_test)

    def _metrics(name, y_t, y_p, cv_r2=None, alpha=None):
        r2 = r2_score(y_t, y_p)
        mae = mean_absolute_error(y_t, y_p)
        rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
        extra = f"best_alpha={alpha}, cv_r2={cv_r2:.5f}, " if alpha is not None else ""
        print(f"  {name:16s}: {extra}test_r2={r2:.5f}, MAE={mae:.2f}, RMSE={rmse:.2f}")

    print("Spend regression results:")
    _metrics("LinearRegression", y_test, lin_pred)
    _metrics("Ridge", y_test, ridge_pred, ridge_grid.best_score_, ridge_grid.best_params_["reg__alpha"])
    _metrics("Lasso", y_test, lasso_pred, lasso_grid.best_score_, lasso_grid.best_params_["reg__alpha"])

    # Task 3(c): Lasso coefficients
    lasso_coefs = pd.Series(
        lasso_grid.best_estimator_.named_steps["reg"].coef_, index=reg_features
    )
    zero_cols = lasso_coefs[lasso_coefs == 0].index.tolist()
    print("\n=== TASK 3(c): LASSO COEFFICIENTS ===")
    print(lasso_coefs.round(4).to_string())
    print("Exactly zero coefficients:", zero_cols)

    # Task 3(d): Coefficient stability across five 80% subsamples
    hours_idx = reg_features.index("hours_watched_per_week")
    lin_hours_coefs, ridge30_hours_coefs = [], []
    for k in range(5):
        X_sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[X_sub.index]
        p_lin = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(X_sub, y_sub)
        p_rid = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(X_sub, y_sub)
        lin_hours_coefs.append(float(p_lin.named_steps["reg"].coef_[hours_idx]))
        ridge30_hours_coefs.append(float(p_rid.named_steps["reg"].coef_[hours_idx]))

    print("\n=== TASK 3(d): STABILITY EXPERIMENT (hours_watched_per_week coef) ===")
    print(f"  LinearRegression coefs: {[round(c, 3) for c in lin_hours_coefs]}")
    print(f"    std(ddof=0)={np.std(lin_hours_coefs, ddof=0):.4f}, std(ddof=1)={np.std(lin_hours_coefs, ddof=1):.4f}")
    print(f"  Ridge(alpha=30) coefs : {[round(c, 3) for c in ridge30_hours_coefs]}")
    print(f"    std(ddof=0)={np.std(ridge30_hours_coefs, ddof=0):.4f}, std(ddof=1)={np.std(ridge30_hours_coefs, ddof=1):.4f}")

    return ridge_grid.best_estimator_


def run_revenue_at_risk(subs: pd.DataFrame, segments: pd.DataFrame, best_ridge: Pipeline) -> None:
    """Rank 480 Part B test subscribers by revenue at risk and save top 15."""
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))
    reg_features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
    merged = (
        test_scores
        .merge(subs[["subscriber_id"] + reg_features], on="subscriber_id", how="left")
        .merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
    )
    merged["predicted_next_recharge_inr"] = best_ridge.predict(merged[reg_features]).round(2)
    merged["revenue_at_risk_inr"] = (
        merged["churn_probability"] * merged["predicted_next_recharge_inr"]
    ).round(2)

    top15 = (
        merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[[
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned",
        ]]
        .copy()
    )
    top15["churn_probability"] = top15["churn_probability"].round(6)
    prio_path = os.path.join(OUT_DIR, "retention_priority.csv")
    top15.to_csv(prio_path, index=False)

    print("\n=== TASK 4: TOP 15 REVENUE AT RISK ===")
    print(top15.to_string(index=False))
    print(
        f"Top-15 total revenue at risk: INR {top15['revenue_at_risk_inr'].sum():,.2f} | "
        f"Actually churned: {int(top15['churned'].sum())} of 15"
    )
    assert int(top15["churned"].sum()) >= 9


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    segments = run_clustering(subs)
    best_ridge = run_spend_model(subs)
    run_revenue_at_risk(subs, segments, best_ridge)


if __name__ == "__main__":
    main()
