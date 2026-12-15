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
`Pipeline`. I compared Logistic Regression, Random Forest and kNN on a stratified 80/20 split:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |
| **Random Forest** | 0.755 | 0.526 | 0.781 | **0.629** | 0.841 |
| kNN | 0.763 | 0.556 | 0.535 | 0.545 | 0.807 |

kNN has the best *accuracy* but misses almost half of the churners. On imbalanced data, F1 and
recall matter more than accuracy.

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

## Takeaways

- Keep the features in a view, so training and serving use the same definition.
- Store predictions with the model version, so you get history and can audit each prediction.
- Database constraints are a free data-quality check for ML.

Code, diagrams and setup instructions: **GitHub → https://github.com/abdu3444/database-ml-project**
