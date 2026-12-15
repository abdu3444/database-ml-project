# From Table to Prediction and Back: Integrating PostgreSQL with a Machine-Learning Churn Model

*Abdurrahman Gözen · Advanced Database Systems term project*

Most machine-learning tutorials start with `pd.read_csv()`. Real companies don't keep their
customers in CSV files, though. They keep them in databases. In this project I wanted the database
to be part of the ML pipeline at both ends. The model reads its training data **directly from
PostgreSQL**, and its predictions are **written back to PostgreSQL**, where any other application
can use them.

![Architecture](architecture.png)

## The problem: who is about to leave?

Customer churn is when a customer cancels a subscription. Keeping a customer is much cheaper than
finding a new one, so telecom companies want a list of customers at risk. I used the public
**Telco Customer Churn** dataset (7,043 customers, 21 attributes, about 26.5 % churners) from
Kaggle/IBM.

## Step 1 — Design the database, not just a table

Instead of loading the CSV as one wide table, I normalised it to **3NF**:

- `customers` (demographics), `accounts` (contract and billing) and `services` (subscribed
  products), all 1:1 on `customer_id`
- `churn_labels`, kept separate so that new, unlabeled customers can still be stored
- lookup tables for contract types, payment methods and internet types
- `model_runs` and `predictions` for the ML output

Values like "No internet service" became SQL `NULL` (not applicable) instead of a third text value.
Foreign keys and `CHECK` constraints reject invalid data before it reaches the model.

![ER diagram](er_diagram.png)

A single view, `v_customer_features`, joins everything back into one row per customer. This view
is the contract between the database and the model. Training and online scoring both use it, so
the features cannot drift apart between the two.

## Step 2 — Train from SQL

```python
with connection() as conn:
    df = read_df(conn, "SELECT ... FROM v_customer_features WHERE churned IS NOT NULL")
```

Pre-processing is a scikit-learn `ColumnTransformer` (scaling plus one-hot encoding) inside a
`Pipeline`. I compared Logistic Regression, Random Forest and kNN with 5-fold stratified
cross-validation on the training split (80 %) and picked the one with the highest mean CV F1. Each
model's decision threshold was tuned on its out-of-fold predictions, so the 20 % test split was
used only once, at the end:

| Model | CV F1 (5-fold) | Threshold | Accuracy | Precision | Recall | Test F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.629 ± 0.023 | 0.57 | 0.764 | 0.541 | 0.730 | 0.621 | 0.842 |
| **Random Forest** | **0.634 ± 0.016** | 0.48 | 0.750 | 0.519 | 0.794 | 0.628 | 0.841 |
| kNN | 0.576 ± 0.016 | 0.35 | 0.741 | 0.508 | 0.722 | 0.597 | 0.807 |

Two lessons. Cross-validation showed that Random Forest and Logistic Regression are practically
tied: the gap is smaller than one standard deviation, and a single 80/20 split can move F1 by about
±0.03. Threshold tuning helped kNN most (test F1 0.545 → 0.597), because at 0.5 it missed almost
half of the churners. Random Forest's best threshold was 0.48, almost the default, so its score did
not change. On imbalanced data, F1 and recall matter more than accuracy.

## Step 3 — Write the results back

The best model's probability for every customer goes into `predictions`, together with a risk
segment (Low / Medium / High) and the `run_id` of the model that produced it, in one transaction.
The segments work in practice: **56 %** of "High"-risk test customers actually churned, compared
with **6 %** of "Low"-risk ones. A retention team can now get its call list with plain SQL:

```sql
SELECT customer_id, churn_probability FROM v_latest_predictions
WHERE risk_segment = 'High' ORDER BY churn_probability DESC LIMIT 50;
```

## Step 4 — Show it

A Flask REST API and a dashboard built only with **HTML, CSS and JavaScript** (no frameworks,
charts drawn in SVG) display the results. The "New prediction" form inserts a customer into the
database, reads it back through the same view, scores it, and stores the prediction.

![Dashboard](../report/img/ui_dashboard.png)

## Step 5 — Keep the model healthy

A model learns from a snapshot. When prices or customers change, the data it sees drifts away from
what it learned, and its accuracy can drop without anyone noticing. So the loop goes one step
further, again only through the database:

- A **health check** (`ml/monitor.py`) compares the customers added after training with the
  training data: the Population Stability Index (PSI) for each feature and for the model score, F1
  on new customers whose outcome is already known, and the model's age. The status
  (OK / WARNING / RETRAIN) is stored in a `model_monitoring` table.
- A **scheduled job** (`ml/retrain.py`, run nightly by Task Scheduler or cron) retrains when the
  status is RETRAIN. The new model replaces the old one only if it scores at least as well on
  customers that neither model has seen.

To test it, I simulated 800 new customers paying 15 % more, mostly on month-to-month contracts. The
check found a PSI of 1.14 on monthly charges (above 0.25 means a significant shift), the job
retrained, and the new model (F1 0.540) beat the old one (0.526) on unseen customers and became
active.

![Model monitoring](../report/img/ui_monitoring.png)

## Does the data structure matter?

I also stored every customer as one JSONB document, the way MongoDB would, and benchmarked both
structures:

| | Relational | JSONB document |
|---|---|---|
| Extract all features | **25 ms** | 36 ms |
| Lookup one customer | 0.75 ms | **0.11 ms** |
| Storage | **3.3 MB** | 10.1 MB |
| Model F1 | 0.640 | 0.640 |

Model quality was identical. The structure affects processing time and storage only. For bulk
training reads, the normalised design was faster and three times smaller. Documents were better
for reading a single entity by its key.

## Step 6 — Cache the dashboard inside the database

The dashboard's summary queries join six tables and aggregate every prediction, yet their results change only when the data does. So I stored them as two materialized views, a cache that lives inside PostgreSQL. Statement-level triggers on the source tables mark the cache as stale, and the API calls a small refresh function before reading, which rebuilds the views only when they are stale. Reading the dashboard dropped from 16.9 ms to 0.24 ms (about 70 times faster), and it never shows old numbers, because the cache is invalidated in the same transaction as the write that changes the data. No Redis server needed.

## Takeaways

- Keep the features in a view, so training and serving use the same definition.
- Store predictions with the model version, so you get history and can audit each prediction.
- Database constraints are a free data-quality check for ML.
- Choose models with cross-validation, and treat the decision threshold as a tuned, stored
  parameter instead of a constant.
- Log model health in the database too, so drift checks and retraining decisions become queryable
  history.
- A materialized view refreshed by triggers is a cache with built-in invalidation.

Code, diagrams and setup instructions: **GitHub → https://github.com/abdu3444/database-ml-project**
