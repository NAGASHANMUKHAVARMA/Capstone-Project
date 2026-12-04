"""part_b.py -- Part B: Churn Prediction You Can Trust.

Builds leakage-free churn pipelines, runs the leakage experiment, compares
baselines and depth-swept trees, tunes LogisticRegression and RandomForest via
5-fold StratifiedKFold GridSearchCV, selects cost-optimal thresholds on the
validation set, evaluates once on the held-out test set, and saves
outputs/churn_model.joblib and outputs/test_scores.csv.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_subscriber_features,
)

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
COST_FN = 1200
COST_FP = 300


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Create the leakage-free ColumnTransformer for numeric and categorical columns."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def eval_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    """Compute confusion counts, metrics, and business cost at a given threshold."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cost = int(COST_FN * fn + COST_FP * fp)
    return {
        "threshold": round(float(threshold), 2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "cost": cost,
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))

    df = build_subscriber_features(subs, rech)
    n_total = len(df)
    n_churn = int(df["churned"].sum())
    print("=== TASK 1: CLASS BALANCE ===")
    print(f"Churned: {n_churn} of {n_total} ({n_churn / n_total * 100:.2f}%)")
    print(f"Missing recency_days: {int(df['recency_days'].isna().sum())}")

    # Task 2(b): 3-way stratified split (60% train / 20% val / 20% test)
    y_all = df["churned"].astype(int)
    idx_all = df.index.to_numpy()
    idx_trainval, idx_test = train_test_split(
        idx_all, test_size=0.2, stratify=y_all, random_state=42
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.25, stratify=y_all.loc[idx_trainval], random_state=42
    )

    train_df = df.loc[idx_train].copy()
    val_df = df.loc[idx_val].copy()
    test_df = df.loc[idx_test].copy()

    X_train, y_train = train_df[ALL_FEATURES], train_df["churned"].astype(int)
    X_val, y_val = val_df[ALL_FEATURES], val_df["churned"].astype(int)
    X_test, y_test = test_df[ALL_FEATURES], test_df["churned"].astype(int)

    print("\n=== TASK 2(b): SPLIT SIZES ===")
    print(
        f"Train: {len(train_df)} ({int(y_train.sum())} churners) | "
        f"Val: {len(val_df)} ({int(y_val.sum())} churners) | "
        f"Test: {len(test_df)} ({int(y_test.sum())} churners)"
    )

    # Task 2(c): Leakage experiment
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_cols = leaky_num + leaky_cat
    leaky_pipe = Pipeline([
        ("prep", make_preprocessor(leaky_num, leaky_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leaky_pipe.fit(train_df[leaky_cols], y_train)
    leaky_pred = leaky_pipe.predict(val_df[leaky_cols])

    clean_rf_pipe = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    clean_rf_pipe.fit(X_train, y_train)
    clean_pred = clean_rf_pipe.predict(X_val)

    print("\n=== TASK 2(c): LEAKAGE EXPERIMENT (VALIDATION) ===")
    print(
        f"With leakage    -> Accuracy: {accuracy_score(y_val, leaky_pred):.3f}, "
        f"Churn F1: {f1_score(y_val, leaky_pred):.3f}"
    )
    print(
        f"Without leakage -> Accuracy: {accuracy_score(y_val, clean_pred):.3f}, "
        f"Churn F1: {f1_score(y_val, clean_pred):.3f}"
    )

    # Task 3: Preprocessing inspection (fit on training rows only)
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_t = prep.fit_transform(X_train)
    X_val_t = prep.transform(X_val)
    X_test_t = prep.transform(X_test)
    assert np.isnan(X_train_t).sum() == 0
    assert np.isnan(X_val_t).sum() == 0
    assert np.isnan(X_test_t).sum() == 0

    num_pipe = prep.named_transformers_["num"]
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_median_age = float(num_pipe.named_steps["imputer"].statistics_[age_idx])
    learned_mean_tenure = float(num_pipe.named_steps["scaler"].mean_[tenure_idx])
    full_mean_tenure = float(df["tenure_months"].mean())
    print("\n=== TASK 3: PREPROCESSING STATS (TRAIN ONLY) ===")
    print(f"Output columns: {X_train_t.shape[1]}")
    print(f"Learned median age (train): {learned_median_age:.1f}")
    print(f"Scaler mean tenure (train): {learned_mean_tenure:.2f} vs full-data mean: {full_mean_tenure:.2f}")
    print("Missing values remaining after transform: 0 (verified across train/val/test)")

    # Task 4: Baselines, simple models, and overfitting
    print("\n=== TASK 4: BASELINES & OVERFITTING (VALIDATION) ===")
    maj_pred = np.zeros_like(y_val)
    print(
        f"Majority baseline -> Val Acc: {accuracy_score(y_val, maj_pred):.3f}, "
        f"Val F1: {f1_score(y_val, maj_pred):.3f}"
    )

    lr_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(X_train, y_train)
    lr_val_pred = lr_base.predict(X_val)
    print(
        f"LogisticRegression -> Val Acc: {accuracy_score(y_val, lr_val_pred):.3f}, "
        f"Prec: {precision_score(y_val, lr_val_pred):.3f}, "
        f"Rec: {recall_score(y_val, lr_val_pred):.3f}, "
        f"F1: {f1_score(y_val, lr_val_pred):.3f}"
    )

    dt_unres = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unres.fit(X_train, y_train)
    print(
        f"DecisionTree (unrestricted) -> Train Acc: {accuracy_score(y_train, dt_unres.predict(X_train)):.3f}, "
        f"Val F1: {f1_score(y_val, dt_unres.predict(X_val)):.3f}"
    )
    print(
        f"RandomForest (default)      -> Train Acc: {accuracy_score(y_train, clean_rf_pipe.predict(X_train)):.3f}, "
        f"Val F1: {f1_score(y_val, clean_pred):.3f}"
    )

    print("DecisionTree max_depth sweep (1..10):")
    for d in range(1, 11):
        dt_d = Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
        ])
        dt_d.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt_d.predict(X_train))
        va_f1 = f1_score(y_val, dt_d.predict(X_val))
        print(f"  depth={d:2d}: train_acc={tr_acc:.3f}, val_f1={va_f1:.3f}")

    # Task 5: Tune with 5-fold StratifiedKFold CV on training rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
    )
    lr_grid.fit(X_train, y_train)

    rf_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        cv=cv,
        scoring="f1",
    )
    rf_grid.fit(X_train, y_train)

    print("\n=== TASK 5: CROSS-VALIDATION GRID SEARCH ===")
    lr_best_idx = lr_grid.best_index_
    rf_best_idx = rf_grid.best_index_
    print(
        f"LR: combos={len(lr_grid.cv_results_['params'])}, fits={len(lr_grid.cv_results_['params']) * 5}, "
        f"best_params={lr_grid.best_params_}, "
        f"mean_cv_f1={lr_grid.cv_results_['mean_test_score'][lr_best_idx]:.3f}, "
        f"std_cv_f1={lr_grid.cv_results_['std_test_score'][lr_best_idx]:.3f}"
    )
    print(
        f"RF: combos={len(rf_grid.cv_results_['params'])}, fits={len(rf_grid.cv_results_['params']) * 5}, "
        f"best_params={rf_grid.best_params_}, "
        f"mean_cv_f1={rf_grid.cv_results_['mean_test_score'][rf_best_idx]:.3f}, "
        f"std_cv_f1={rf_grid.cv_results_['std_test_score'][rf_best_idx]:.3f}"
    )

    # Task 6: Threshold selection by validation cost, then single test evaluation
    thresholds = [round(0.10 + 0.05 * k, 2) for k in range(17)]
    lr_val_probs = lr_grid.best_estimator_.predict_proba(X_val)[:, 1]
    rf_val_probs = rf_grid.best_estimator_.predict_proba(X_val)[:, 1]

    lr_val_curve = [eval_threshold(y_val.to_numpy(), lr_val_probs, t) for t in thresholds]
    rf_val_curve = [eval_threshold(y_val.to_numpy(), rf_val_probs, t) for t in thresholds]

    best_lr_val = min(lr_val_curve, key=lambda r: (r["cost"], r["threshold"]))
    best_rf_val = min(rf_val_curve, key=lambda r: (r["cost"], r["threshold"]))

    print("\n=== TASK 6: COST-OPTIMAL THRESHOLDS (VALIDATION) ===")
    print(f"RF best val threshold: {best_rf_val['threshold']:.2f} -> val_cost=INR {best_rf_val['cost']:,}")
    print(f"LR best val threshold: {best_lr_val['threshold']:.2f} -> val_cost=INR {best_lr_val['cost']:,}")

    # Evaluate on test set ONCE using validation-selected thresholds
    rf_test_probs = rf_grid.best_estimator_.predict_proba(X_test)[:, 1]
    lr_test_probs = lr_grid.best_estimator_.predict_proba(X_test)[:, 1]
    rf_test_res = eval_threshold(y_test.to_numpy(), rf_test_probs, best_rf_val["threshold"])
    lr_test_res = eval_threshold(y_test.to_numpy(), lr_test_probs, best_lr_val["threshold"])

    no_action_cost = int(COST_FN * y_test.sum())
    offer_all_cost = int(COST_FP * (len(y_test) - y_test.sum()))

    print("\n=== TASK 6: TEST SET EVALUATION ===")
    print(f"No action cost: INR {no_action_cost:,} | Offer everybody cost: INR {offer_all_cost:,}")
    print(
        f"RF (thr={rf_test_res['threshold']:.2f}): TN={rf_test_res['tn']} / FP={rf_test_res['fp']} / "
        f"FN={rf_test_res['fn']} / TP={rf_test_res['tp']}, "
        f"Prec={rf_test_res['precision']:.3f}, Rec={rf_test_res['recall']:.3f}, "
        f"F1={rf_test_res['f1']:.3f}, Cost=INR {rf_test_res['cost']:,}"
    )
    print(
        f"LR (thr={lr_test_res['threshold']:.2f}): TN={lr_test_res['tn']} / FP={lr_test_res['fp']} / "
        f"FN={lr_test_res['fn']} / TP={lr_test_res['tp']}, "
        f"Prec={lr_test_res['precision']:.3f}, Rec={lr_test_res['recall']:.3f}, "
        f"F1={lr_test_res['f1']:.3f}, Cost=INR {lr_test_res['cost']:,}"
    )

    # Select winning model strictly by validation cost
    if best_rf_val["cost"] <= best_lr_val["cost"]:
        selected_name = "RandomForest"
        selected_model = rf_grid.best_estimator_
        selected_test_probs = rf_test_probs
        selected_test_res = rf_test_res
    else:
        selected_name = "LogisticRegression"
        selected_model = lr_grid.best_estimator_
        selected_test_probs = lr_test_probs
        selected_test_res = lr_test_res

    print(
        f"Selected by validation cost: {selected_name} "
        f"(test cost {selected_test_res['cost'] / no_action_cost * 100:.1f}% of no-action)"
    )
    assert selected_test_res["cost"] <= 0.60 * no_action_cost
    assert selected_test_res["recall"] >= 0.55
    assert selected_test_res["f1"] >= 0.50

    # Task 7(a): Feature importances (RF) and coefficients (LR)
    rf_best_est = rf_grid.best_estimator_
    rf_feat_names = rf_best_est.named_steps["prep"].get_feature_names_out()
    rf_imps = pd.Series(
        rf_best_est.named_steps["clf"].feature_importances_, index=rf_feat_names
    ).sort_values(ascending=False)
    print("\n=== TASK 7(a): TOP 5 RF FEATURE IMPORTANCES ===")
    print(rf_imps.head(5).round(4).to_string())

    lr_best_est = lr_grid.best_estimator_
    lr_feat_names = lr_best_est.named_steps["prep"].get_feature_names_out()
    lr_coefs = pd.Series(
        lr_best_est.named_steps["clf"].coef_[0], index=lr_feat_names
    )
    print("\n=== TASK 7(a): SAMPLE LR COEFFICIENTS ===")
    for col in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__hours_watched_per_week"]:
        print(f"  {col}: {lr_coefs[col]:+.4f}")

    # Task 7(b) & (c): Persist model, verify reload, write test_scores.csv
    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)
    reloaded_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(selected_test_probs, reloaded_probs, atol=1e-12)
    print(f"\nSaved {model_path}; reloaded predictions match exactly (max diff={np.max(np.abs(selected_test_probs - reloaded_probs)):.1e}).")

    scores_df = pd.DataFrame({
        "subscriber_id": test_df["subscriber_id"].to_numpy(),
        "churn_probability": selected_test_probs,
        "churned": y_test.to_numpy(),
    })
    scores_path = os.path.join(OUT_DIR, "test_scores.csv")
    scores_df.to_csv(scores_path, index=False)
    print(f"Wrote {scores_path} ({len(scores_df)} rows).")


if __name__ == "__main__":
    main()
