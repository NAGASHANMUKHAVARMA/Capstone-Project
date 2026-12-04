# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements an end-to-end **Subscriber Retention & Support Copilot** across four connected pipelines on synthetic, fictional household TV and broadband data (all monetary amounts are in Indian Rupees, INR):

- **Part A — Data Foundation:** Audits raw CSV exports, cleans and standardizes subscriber and recharge tables without imputing missing values, stores them in SQLite (`data/tataplay.db`), and runs analytical SQL queries (`sql/queries.sql`).
- **Part B — Churn Prediction:** Builds leakage-free scikit-learn preprocessing and classification pipelines on a 60/20/20 stratified train/validation/test split, tunes Logistic Regression and Random Forest with 5-fold cross-validation, selects cost-optimal alert thresholds on validation (`INR 1,200` FN / `INR 300` FP), and saves `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
- **Part C — Segments, Spend Model & Revenue at Risk:** Clusters subscribers with K-means (`K=4`), fits Ridge and Lasso next-cycle spend models under high viewing-feature collinearity, and ranks the top-15 test subscribers by expected revenue at risk (`outputs/retention_priority.csv`).
- **Part D — Support Copilot:** Implements a resilient chat-completion client (`llm_client.py`) wrapping the offline `mock_llm.py` (with an environment-driven `LLM_MODE=live` switch), compares weak/zero-shot/few-shot ticket classification, performs Pydantic-validated extraction with retry and `manual_review` fallback, builds a ChromaDB policy RAG assistant (`ONNXMiniLM_L6_V2`), and generates validated retention briefs (`copilot.py`).

**Runtime & Library Versions:** Python `3.11.9`, `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, `joblib==1.6.0`, `requests==2.34.2`.

---

## Reproduce

Run these numbered commands in order from the repository root (note: on Linux/macOS activate with `source .venv/bin/activate` and run `python` instead of `.venv\Scripts\python.exe`):

1. `python -m venv .venv`
2. `.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python part_d.py`
9. `python copilot.py`

> **Note on `LLM_MODE=live`:** By default, `llm_client.py` calls the offline `mock_llm.post` endpoint. Setting `LLM_MODE=live` and providing `OPENROUTER_API_KEY` (or `LLM_API_KEY`) in a gitignored `.env` file or shell environment switches `call_llm()` to `requests.post` against a live OpenAI-compatible endpoint without any code changes. Never commit `.env` or API keys.

---

## Part A

### 1. Raw Data Audit

`python generate_data.py` outputs: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

**`data/raw/subscribers.csv` — shape `(2415, 17)`:**

| Column | Dtype | Missing Count | Missing % |
| :--- | :--- | ---: | ---: |
| `subscriber_id` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `plan_id` | `str` | 0 | 0.00% |
| `tenure_months` | `int64` | 0 | 0.00% |
| `age` | `float64` | 99 | 4.10% |
| `payment_mode` | `str` | 116 | 4.80% |
| `auto_renew` | `str` | 0 | 0.00% |
| `add_on_count` | `int64` | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `channels_watched` | `int64` | 0 | 0.00% |
| `support_calls_90d` | `int64` | 0 | 0.00% |
| `closure_request_logged` | `str` | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `churned` | `int64` | 0 | 0.00% |

**`data/raw/recharges.csv` — shape `(13055, 6)`:**

| Column | Dtype | Missing Count | Missing % |
| :--- | :--- | ---: | ---: |
| `recharge_id` | `str` | 0 | 0.00% |
| `subscriber_id` | `str` | 0 | 0.00% |
| `recharge_date` | `str` | 0 | 0.00% |
| `amount_inr` | `str` | 0 | 0.00% |
| `status` | `str` | 0 | 0.00% |
| `channel` | `str` | 0 | 0.00% |

**Audit Summary Figures:**
- **Subscribers:** `2,415` rows, `15` exact duplicate rows, `2,400` distinct `subscriber_id`, `99` blank `age`, `6` `age` values outside `10–100`, `116` blank `payment_mode`, `22` distinct raw `city` spellings, `6` distinct raw `auto_renew` spellings, `516` blank `next_cycle_recharge_inr`.
- **Recharges:** `13,055` rows, `60` exact duplicate rows, `12,995` distinct `recharge_id`, `366` `amount_inr` values that are not plain numbers, `6` distinct raw `status` spellings, `10` orphan rows whose `subscriber_id` does not exist in `subscribers.csv`.

### 2. Cleaning Rules & Counts Changed

**`data/clean/subscribers.csv` (`2,400` rows):**
- Dropped `15` exact duplicate rows (`2,400` remain).
- Standardized `892` non-canonical `city` values (trimmed whitespace, lowercased, mapped `Bangalore -> Bengaluru`, `Bombay -> Mumbai`, `Madras -> Chennai`, `Calcutta -> Kolkata`, `New Delhi -> Delhi`, `Hyd -> Hyderabad`): **Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156**.
- Standardized `695` `auto_renew` values (`y`/`yes` -> `Yes`, `n`/`no` -> `No`): **No 1,355, Yes 1,045**.
- Converted `6` impossible `age` values outside `10–100` to `NaN` (leaving `104` missing `age` and `114` missing `payment_mode`).
- Churned count: **514 of 2,400 (21.42%)**.
- **No missing values were imputed in Part A.** Imputation statistics (median `age`, most-frequent `payment_mode`) must be learned exclusively from the Part B training split after splitting so that no validation or test row influences preprocessing.

**`data/clean/recharges.csv` (`12,985` rows) & `data/clean/plans.csv` (`6` rows, copied unchanged):**
- Dropped `60` exact duplicate rows and `10` orphan `subscriber_id` rows (`12,985` remain).
- Lowercased `5,099` `status` strings: **success 11,442, failed 1,422, pending 121**.
- Rebuilt `364` non-numeric `amount_inr` strings (such as `"INR 498"`) from each subscriber's `monthly_recharge_inr` (`366` raw non-numeric entries minus `2` exact duplicates dropped).
- Parsed `recharge_date` to ISO `YYYY-MM-DD`.
- Total successful recharge amount: **INR 6,457,573**.

### 3. SQLite Storage & Queries (`sql/queries.sql`)

**Q1 — Revenue by plan (successful recharges only):**

| `plan_name` | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
| :--- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas `groupby` check confirmed the `Premium` row (`total_revenue_inr = 1,471,199.0`, `avg_recharge_inr = 860.35`, `distinct_subscribers = 339`).

**Q2 — Subscribers who never successfully recharged:**
- **76** subscribers, of whom **68** have `tenure_months = 0`.
- An `INNER JOIN` keeps only subscribers who have at least one matching row in `recharges`, so anyone with zero recharge rows—or only failed/pending attempts when filtering to `status = 'success'`—is dropped from the result set. Using a `LEFT JOIN` preserves all 2,400 subscribers and exposes the 76 unmatched accounts via `WHERE r.recharge_id IS NULL`.

**Q3 — Spend ranking within a city (`RANK()`, `DENSE_RANK()`, `ROW_NUMBER()`):**
- Subscribers with `RANK() = 1` per city: **Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4** (`ROW_NUMBER() = 1` is always **1** per city).
- Kolkata first four rows:

| `subscriber_id` | `total_amount_inr` | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
| :--- | ---: | ---: | ---: | ---: |
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

- To return a single "top spender per city" (`= 1`), use `ROW_NUMBER()` with an explicit tie-breaker (`ORDER BY total_amount_inr DESC, subscriber_id ASC`), because `RANK()` and `DENSE_RANK()` both assign rank `1` to all tied top spenders and would return multiple rows per city (e.g., 10 rows for Bengaluru).

**Q4 — Running total for `TP00010`:**
- **5** successful recharge rows (`R000053` on `2025-10-15` through `R000058` on `2026-03-13`, each `INR 498`), with the running total reaching **INR 2,490**.

---

## Part B

### 1. Problem Framing & Class Balance

| Question | Answer |
| :--- | :--- |
| What decision does the prediction drive? | Whether to proactively trigger a retention intervention for a subscriber before the April 2026 billing cycle. |
| Who acts & what do they do differently? | The retention desk contacts flagged subscribers with targeted retention offers or auto-renew help instead of letting them silently churn. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed). |
| Target type | Binary category (`0` / `1`). |
| Cost of a wrong prediction | Missing a churner (FN) costs **INR 1,200** in lost revenue; making an unnecessary offer to a stayer (FP) costs **INR 300**. |

- **Class balance:** **514 of 2,400 (21.42%)** churned.

### 2. Feature Engineering, Split & Leakage Experiment

- **Recharge features joined as of `2026-03-31` (`features.py`):** `n_success_6m`, `n_failed_6m` (0 when no recharge rows), and `recency_days` (missing for **76** subscribers with no successful recharge). Total features: **12 numeric**, **4 categorical**.
- **Stratified 3-way split (`random_state=42`):**
  - **Train:** `1,440` rows (`308` churners) — used for fitting imputers, scalers, encoders, models, and 5-fold CV grid search.
  - **Validation:** `480` rows (`103` churners) — used for model comparison, depth tuning diagnostics, cost-based threshold selection, and final model selection.
  - **Test:** `480` rows (`103` churners) — held out until the very end and evaluated once to estimate out-of-sample generalization.
- **Leakage columns excluded:** `closure_request_logged` (recorded while the subscriber is leaving in the label window) and `next_cycle_recharge_inr` (known only after the next cycle completes).

| Experiment (`RandomForestClassifier(n_estimators=100, random_state=42)`) | Val Accuracy | Val Churn F1 |
| :--- | ---: | ---: |
| With leakage columns included | 0.983 | 0.961 |
| Without leakage columns (clean features) | 0.823 | 0.514 |

- Why the leaky model cannot be shipped: At prediction time on March 31, neither next month's completed recharge amount nor a future closure request exists yet, so those columns are unavailable in production. Relying on them gives an illusory 0.961 F1 offline that collapses once deployed on live pre-churn accounts.

### 3. Leakage-Free Preprocessing

- `ColumnTransformer` fit **only on `X_train`**: numeric columns (`SimpleImputer(strategy="median")` + `StandardScaler`), categorical columns (`SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`).
- **Output columns:** `31`.
- **Learned median `age` (train):** `38.0`.
- **Scaler mean `tenure_months` (train):** `22.65` vs full-data mean `22.46`. They differ because the `StandardScaler` was fitted exclusively on the 1,440 training rows rather than all 2,400 rows, keeping validation and test distributions strictly isolated.
- **Missing values after transform:** `0` across train, validation, and test (asserted in code).

### 4. Baselines, Overfitting & Cross-Validation Tuning

**Validation Baselines & Unrestricted Trees:**

| Model | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val Churn F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Majority-class baseline (always stays) | — | 0.785 | 0.000 | 0.000 | 0.000 |
| `LogisticRegression(max_iter=1000)` | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted `DecisionTreeClassifier` | 1.000 | — | — | — | 0.459 |
| Default `RandomForestClassifier(100)` | 1.000 | — | — | — | 0.514 |

**`DecisionTreeClassifier` `max_depth` Sweep (`1..10`):**

| `max_depth` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train Accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Val Churn F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.488 | 0.489 | 0.468 | 0.440 |

- The widening gap between rising training accuracy (`0.815` -> `0.957`) and peaking-then-falling validation F1 (`0.545` at depth 6 down to `0.440` at depth 10) demonstrates classic variance-driven overfitting. A greedy decision tree keeps splitting on training-set noise once genuine signal is exhausted, creating narrow leaves that fail to generalize.

**5-Fold `StratifiedKFold` `GridSearchCV(scoring="f1")` on Training Rows Only:**

| Model | Grid Combinations | Total Fits | Best Parameters | Mean CV F1 | Std CV F1 |
| :--- | ---: | ---: | :--- | ---: | ---: |
| Logistic Regression | 5 | 25 | `C=100` | 0.507 | 0.035 |
| Random Forest | 45 | 225 | `max_depth=8, max_features=5, n_estimators=100` | 0.439 | 0.061 |

- **Consistency:** Logistic Regression is more consistent across folds (`std = 0.035` vs `0.061`), meaning its performance varies less with sample shifts and is less prone to fold-specific variance.

### 5. Cost-Optimal Thresholds & Single Test-Set Evaluation

Using validation cost `1,200 * FN + 300 * FP` across thresholds `0.10..0.90` (step `0.05`):
- **Random Forest validation-optimal threshold:** `0.30` -> **INR 53,100**
- **Logistic Regression validation-optimal threshold:** `0.20` -> **INR 56,400**

**Held-Out Test Set Results (480 subscribers, 103 churners):**

| Policy / Model | Threshold | TN / FP / FN / TP | Precision | Recall | F1 | Total Cost (INR) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| No action (offer nobody) | — | 377 / 0 / 103 / 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer everybody | — | 0 / 377 / 0 / 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| Tuned Random Forest | 0.30 | 310 / 67 / 29 / 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Tuned Logistic Regression | 0.20 | 275 / 102 / 17 / 86 | 0.457 | 0.835 | 0.591 | 51,000 |

- **Model Selection & Justification:** Selected **Tuned Random Forest** because it achieved the lower validation cost (`INR 53,100` vs `INR 56,400`) without peeking at test results. On the test set it achieves **INR 54,900** (**44.4%** of the no-action cost, well below the `60%` / `INR 74,160` bar), **0.718** recall (above `0.55`), and **0.607** F1 (above `0.50`). Although Logistic Regression offers direct signed coefficients that are easier to explain to the retention desk, Random Forest captures non-linear interactions (such as high support calls combined with manual payment) that lower false positives (`67` vs `102`) while retaining strong feature-importance interpretability.

### 6. Interpretability, Persistence & Leakage Verification

**Top 5 Random Forest Feature Importances:**
- `num__support_calls_90d` (`0.1961`): Frequent recent support calls strongly signal unresolved friction preceding cancellation.
- `num__recency_days` (`0.0906`): Longer gaps since the last successful recharge indicate lapsing payment engagement.
- `num__tenure_months` (`0.0818`): Newer subscribers churn at substantially higher rates than established households.
- `num__n_success_6m` (`0.0786`): Consistent successful recharges reflect stable, habitual account retention.
- `num__hd_hours_per_week` (`0.0668`): Higher HD viewing engagement anchors subscribers to the service.

**Logistic Regression Coefficient Signs:**
- `num__support_calls_90d` (`+1.0747`): Positive — more support calls increase churn probability.
- `num__tenure_months` (`-0.5112`): Negative — longer tenure lowers churn probability.
- `num__n_failed_6m` (`+0.2111`): Positive — failed recharge attempts increase churn probability.
- `num__hours_watched_per_week` (`-0.0431`): Negative — higher weekly viewing lowers churn probability.

**Persistence & Zero Test Leakage Guarantee:**
- Saved the selected pipeline to `outputs/churn_model.joblib`, reloaded it with `joblib.load`, and confirmed identical test probabilities (`max diff = 0.0`). Wrote `outputs/test_scores.csv` (`480` rows).
- **No imputer, scaler, encoder, or threshold search ever saw test rows.** Exact data-usage order: **(1) Train (`1,440`)** fitted preprocessing and CV grid search -> **(2) Validation (`480`)** selected cost-optimal thresholds and winning model -> **(3) Test (`480`)** evaluated once at the end.

---

## Part C

### 1. K-Means Clustering (`K = 2..8`)

| `K` | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| **4** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

- Adding centroids always partitions data finer, so `K=8` guarantees lower within-cluster inertia than `K=2`. `K=2` attains the highest silhouette (`0.420`) simply by splitting high-value long-tenure viewers from everyone else, collapsing distinct operational groups together. Because neither minimum inertia nor maximum silhouette aligns with actionable retention strategy, we select **`K = 4`** at the elbow where marginal inertia drops flatten and four interpretable subscriber segments emerge.

### 2. Segment Profiles & Hand-Computed Assignment (`K = 4`)

*(Note: `segment_id` values are unordered cluster labels with no numerical ranking.)*

| `segment_id` | Segment Name | Size | Mean Tenure (mo) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate | Recommended Action |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | Budget Casual | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Offer low-cost regional add-ons and auto-renew reminders. |
| 1 | Steady Family | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Maintain service quality and pitch annual multi-month packs. |
| 2 | **Premium** | 480 | 34.20 | 33.64 | **942.32** | 10.62% | Prioritize 24-hour technician SLAs and loyalty rewards. |
| 3 | **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | **32.78%** | Proactive onboarding check-ins and targeted retention offers. |

**Hand Assignment for New Subscriber `(tenure=4, hours=15, monthly_recharge=520)`:**
- Scaled vector: `[-1.2063, -0.3226, -0.1429]`.
- Euclidean distances to centroids: **At-Risk (id 3): `0.1529`**, Budget Casual (id 0): `1.7083`, Steady Family (id 1): `2.0937`, Premium (id 2): `3.1170`.
- Nearest centroid by hand is **At-Risk (id 3)**, matching `kmeans.predict` (`3`). Saved `outputs/segments.csv` (`2,400` rows).

### 3. Collinearity, Spend Regression & Stability

**Viewing Feature Correlations (`|r| > 0.9`):**
- `hours_watched_per_week` — `hd_hours_per_week`: **0.979**
- `hours_watched_per_week` — `sports_hours_per_week`: **0.947**
- `hours_watched_per_week` — `channels_watched`: **0.938**
- `hd_hours_per_week` — `sports_hours_per_week`: **0.927**
- `hd_hours_per_week` — `channels_watched`: **0.921**
- (`sports_hours_per_week` — `channels_watched` is `0.891`, below `0.9`.)

**Next-Cycle Spend Models (`churned = 0`: `1,508` train / `378` test):**

| Model | Best Alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `LinearRegression` | — | — | 0.99300 | 20.16 | 24.70 |
| `Ridge` | 0.01 | 0.99411 | 0.99300 | 20.16 | 24.70 |
| `Lasso` | 0.1 | 0.99412 | 0.99303 | 20.11 | 24.65 |

- **Lasso zero coefficients:** `tenure_months` (`0.0`), `hours_watched_per_week` (`0.0`), `channels_watched` (`0.0`). Because `hours_watched_per_week` and `channels_watched` carry essentially the same viewing information already captured by `hd_hours_per_week` (`30.9803`) and `sports_hours_per_week` (`23.8672`), the L1 penalty shrinks the redundant correlated features cleanly to zero without hurting R².
- **5-Subsample Stability (`hours_watched_per_week` standardized coefficient):**
  - `LinearRegression`: `[-5.731, -1.712, -4.839, -7.736, -4.733]` -> `std(ddof=0) = 1.9451` (`ddof=1 = 2.1747`)
  - `Ridge(alpha=30)`: `[13.260, 15.554, 13.581, 13.024, 13.786]` -> `std(ddof=0) = 0.8955` (`ddof=1 = 1.0012`)
  - Under strong collinearity, OLS splits weights arbitrarily across correlated predictors and flips signs/magnitudes across subsamples, whereas L2 regularization stabilizes coefficients; individual unregularized coefficients should therefore not be interpreted causally when features are collinear.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)

- Scored all `480` Part B test subscribers with the best Ridge spend pipeline (`alpha=0.01`) and ranked by `churn_probability * predicted_next_recharge_inr`.
- **Top-15 total revenue at risk:** **INR 8,716.53**.
- **Actual churners among top 15:** **12 of 15 (80.0%)** vs the `21.42%` base rate (`TP00798` at `INR 795.99` down to `TP02113` at `INR 463.34`).
- *Caveat:* This priority list is constructed from held-out test-set subscribers whose April 2026 churn outcomes are already known, so it illustrates the ranking methodology rather than a prospective live-deployment evaluation.

---

## Part D

### 1. Reliable LLM Client (`llm_client.py`)

Demonstrations (each preceded by `mock_llm.reset()`):
- **(a) Auth & URL errors:** Missing `Authorization` header returns HTTP **401**; wrong endpoint URL returns HTTP **404** (both fail immediately without retry).
- **(b) Token limit:** `max_tokens=3` returns `finish_reason='length'` (reply truncated to `'I am'`), logged in client stats.
- **(c) Statelessness:** Asking `"What is my name?"` alone returns `"I do not know your name."`; passing prior `"My name is Asha."` + assistant turn in `messages` returns `"Your name is Asha."`.
- **(d) Rate-limit backoff:** `30` sequential calls trigger **3** HTTP `429` responses (every 9th call), all recovered via exponential backoff (`0.05 * 2**n`), totaling **33** calls to `post()`.

### 2. Prompt Design & Few-Shot Classification (`outputs/ticket_classification.csv`)

| Prompt Strategy | Valid Labels (of 146) | Correct (of 146) | Accuracy | Rate Limits Recovered |
| :--- | ---: | ---: | ---: | ---: |
| Weak | 0 | 0 | 0.00% | 18 |
| Strong Zero-Shot | 146 | 123 | 84.25% | 18 |
| Few-Shot (13 examples) | 146 | 142 | 97.26% | 18 |

- **Four tickets few-shot misclassified:** `T0041` (`true=plan_change`, `pred=billing`), `T0094` (`true=cancellation`, `pred=signal`), `T0110` (`true=signal`, `pred=cancellation`), `T0136` (`true=signal`, `pred=cancellation`).
- **Common pattern & fix:** All four tickets mention **two intents** in the same message (such as mentioning a past recharge before requesting a plan upgrade, or negating cancellation while reporting signal loss). Adding multi-intent conflict rules to the system prompt (instructing the model to prioritize the active request and ignore negated or historical clauses) alongside mixed-intent few-shot examples would resolve these ambiguities.
- **When Chain-of-Thought (CoT) is worth it:** CoT is worthwhile for multi-step arithmetic, policy rule composition, or complex reasoning where intermediate scratchpad steps measurably improve accuracy despite extra output tokens. It is unnecessary for short 4-class ticket triage because single-token label outputs already reach `97.26%` accuracy at minimal token cost.

### 3. Validated Extraction with Retry (`outputs/ticket_extractions.jsonl`)

**Pydantic `TicketRecord` validation demos:**
- `urgency="3"` -> coerced to integer `3` (`int`).
- `urgency=9` -> `ValidationError` on field `('urgency',)`, type `less_than_equal`.
- `category="refund"` -> `ValidationError` on field `('category',)`, type `literal_error`.

**150-ticket run outcomes:**
- **Valid on 1st attempt:** `118`
- **Valid after 1 retry:** `28`
- **Graceful `manual_review` fallback:** `4` (the four unreadable `"..."` tickets)
- **First-attempt failures (`32` total):** `16` non-JSON (`12` wrapped in chatty prose + `4` unreadable `"..."`) and `16` schema violations (`6` with `urgency=7`, `10` with invalid `category="Billing Issue"`).
- **Rate limits recovered:** `23`
- **Extracted field summary (146 valid records):** `31` with `wants_refund=True`, `75` with `subscriber_id=None`.
- In production, `manual_review` tickets would be routed to a human triage queue with raw ticket text and error metadata rather than halting the batch pipeline.

### 4. Retrieval-Augmented Policy Assistant (`outputs/rag_eval.csv`)

- **Embedding function used:** Chroma's built-in PyTorch-free `ONNXMiniLM_L6_V2()` (`all-MiniLM-L6-v2` over cosine space `hnsw:space="cosine"`).
- **Chunking at `size=400, overlap=60`:** **13 chunks** total (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2).

| Metric (12 Answerable / 4 Unanswerable) | `400 / 60` Chunks (13) | `200 / 30` Chunks (25) |
| :--- | ---: | ---: |
| Top-3 file hits (answerable) | 12 / 12 | 12 / 12 |
| Top-1 file hits (answerable) | 12 / 12 | 12 / 12 |
| Expected fact in top-3 chunks | 12 / 12 | 11 / 12 |
| Answerable top-1 similarity range | 0.334 – 0.637 (mean 0.514) | 0.417 – 0.627 (mean 0.526) |
| Unanswerable top-1 similarities | 0.069, -0.047, 0.295, 0.304 | 0.185, 0.111, 0.425, 0.304 |
| Keyword baseline top-1 accuracy | 9 / 12 | 9 / 12 |
| Grounded answers containing fact | 12 / 12 | 8 / 12 |
| Unanswerable exact fallback | 4 / 4 | 3 / 4 |

- **Why semantic search beats keywords & closest unanswerable query:** Policy questions use paraphrases (`"top-up"` vs `"recharge"`, `"cheaper pack"` vs `"downgrade"`, `"breaking up"` vs `"pixelation"`) that exact word matching misses (`9/12`), whereas dense embeddings map synonyms to nearby vectors (`12/12`). The closest unanswerable query is `"Is international roaming available on the mobile app?"` (`0.304`), because `"mobile app"` overlaps semantically with app/plan language in `plan_change_policy.txt`.
- **Rejection threshold calibration:** Set threshold to **`0.319`** (midpoint between `0.304` max unanswerable and `0.334` min answerable). The margin is very thin (**`0.030`** wide), so minor model or chunking shifts can flip borderline queries—indeed, at `200/30`, `"Does the company offer a student discount?"` jumped to `0.425` and bypassed the `0.320` gate.
- **Grounded vs ungrounded prompting:** With `400/60` and grounding + threshold, `12/12` answerable questions include the expected fact and `4/4` unanswerable questions return `"I don't have enough information to answer that."` With the ungrounded prompt (`POLICY ASSISTANT. Answer the question.`), all 16 questions receive the same confident fabricated reply (`"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."`).
- **Why smaller `200/30` chunks lost accuracy:** Splitting policies into 200-character windows frequently cuts sentences mid-clause across chunk boundaries, separating conditions from timelines or fees (`11/12` facts in top-3 and `8/12` grounded facts). Short fragments also inflate similarity for narrow phrases like `"discount"`, causing an unanswerable question to cross the rejection threshold.

### 5. Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)

- All **15 of 15** priority subscribers produced Pydantic-valid briefs passing ID, `risk_band`, and real `policy_source` consistency checks, and re-scoring from SQLite (`None` converted to `np.nan`) matched `outputs/retention_priority.csv` within `1e-4`.
- **Risk band breakdown:** **14 High** (`prob >= 0.40`, including borderline `TP01015` at `0.402137`), **1 Medium** (`TP01548` at `0.366243`), **0 Low**.
- **Policy source:** All **15** briefs cite `retention_offers_policy.txt`.
- **Rule verification & action counts:**

| Eligibility Rule (`retention_offers_policy.txt`) | Recommended Action | Count |
| :--- | :--- | ---: |
| `risk_band == High` and `failed_recharges_6m >= 3` | Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| `risk_band == High`, `< 3` failed, and `tenure_months >= 12` | Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| `risk_band == High`, `< 3` failed, and `tenure_months < 12` | Offer a free add-on pack for 2 months. | 6 |
| `risk_band` is `Medium` or `Low` | No retention offer applies; keep monitoring the account. | 1 |

---

## Limitations and Next Steps

1. **Synthetic, stationary dataset:** All 2,400 subscribers, recharges, tickets, and policies come from a deterministic generator covering one 6-month observation window ending `2026-03-31` and a single April 2026 churn label. Next step: validate the feature pipeline on real rolling multi-month production snapshots with temporal out-of-time backtesting.
2. **Offline deterministic mock LLM:** `mock_llm.py` uses keyword rules, small paraphrase tables, and deterministic hash-triggered formatting faults rather than real language understanding. Next step: benchmark prompts, retry rates, and hallucination guardrails against a real hosted model via `LLM_MODE=live`.
3. **Retrospective priority list:** `outputs/retention_priority.csv` ranks held-out test-set subscribers whose churn outcomes are already known, which demonstrates the revenue-at-risk formula but is not a prospective trial. Next step: run A/B retention campaigns on live pre-renewal cohorts and measure incremental uplift rather than offline precision/recall alone.
4. **Thin RAG rejection margin (`0.030`):** At `400/60`, only `0.030` separates the highest unanswerable similarity (`0.304`) from the lowest answerable similarity (`0.334`). Next step: expand policy metadata filtering, add a cross-encoder reranker, and introduce explicit out-of-scope classification before generation.
5. **No prior-offer eligibility history:** `retention_offers_policy.txt` bars subscribers who accepted an offer within the last 180 days, which is not yet tracked in `subscribers.csv` or `tataplay.db`. Next step: add an `offers_history` table in SQLite and enforce the 180-day cooldown inside `copilot.py` before issuing recommendations.
