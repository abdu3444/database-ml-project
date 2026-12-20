# Customer Churn Risk Classification — PostgreSQL ⇄ Machine Learning Integration

This project builds a two-way pipeline between **PostgreSQL 16** and a **scikit-learn** classifier.
Customer data lives in a normalised relational schema. The model reads its training data **directly
from the database with SQL** (no CSV), and every prediction and metric is **written back to the
database**. A plain **HTML / CSS / JavaScript** dashboard shows the results through a Flask REST API.

![Architecture](docs/architecture.png)

## Repository layout

```
├── data/Telco-Customer-Churn.csv   Kaggle / IBM dataset (used ONCE by the ETL step)
├── db/schema.sql                   tables, constraints, indexes, views, materialized-view cache
├── db/benchmark_cache.py           live query vs materialized-view cache benchmark
├── db/setup_db.py                  creates role + database + schema (local install)
├── docker-compose.yml              optional: PostgreSQL 16 in Docker
├── common/db.py                    connection helper (reads .env)
├── etl/load_data.py                CSV → normalised tables (+ JSONB copy for benchmark)
├── ml/features.py                  feature SQL + preprocessing pipeline
├── ml/train.py                     DB → 5-fold CV + threshold tuning → test → model_runs + predictions
├── ml/monitor.py                   health check: PSI data drift, F1 on new labels, model age
├── ml/retrain.py                   scheduled job: check → retrain → champion/challenger
├── ml/simulate_new_data.py         drift simulation for demos (--clear removes it)
├── ml/benchmark.py                 relational vs JSONB document benchmark
├── api/app.py                      Flask REST API + static file server
├── frontend/                       index.html · style.css · app.js (no libraries)
├── docs/                           architecture + ER diagrams (SVG/PNG), benchmark.json
└── report/                         project report (HTML source + PDF)
```

## Requirements

| Software    | Version used |
|-------------|--------------|
| Python      | 3.13         |
| PostgreSQL  | 16.16        |
| scikit-learn| 1.10.0       |
| pandas      | 3.1.2        |
| Flask       | 3.1.3        |
| psycopg2    | 2.9.13       |

## Setup

### 1. Start PostgreSQL. Choose one option.

**Option A: Docker**
```bash
docker compose up -d          # creates churn_db + churn_user and runs db/schema.sql automatically
```

**Option B: Local installation (Windows)**
```powershell
winget install -e --id PostgreSQL.PostgreSQL.16
# if the installer cannot register the Windows service, run the server manually:
& "C:\Program Files\PostgreSQL\16\bin\initdb.exe" -D "$HOME\pgdata16" -U postgres -W -E UTF8 --locale=C
& "C:\Program Files\PostgreSQL\16\bin\pg_ctl.exe" -D "$HOME\pgdata16" -l "$HOME\pgdata16.log" start   # keep the log OUTSIDE the data folder
```

### 2. Python environment
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

### 3. Create the database (Option B only), load the data, train
```powershell
python db/setup_db.py --superuser postgres --superpassword <your-postgres-password>
python etl/load_data.py      # 7,043 customers → PostgreSQL
python ml/train.py           # trains 3 models, writes model_runs + predictions
python ml/benchmark.py       # relational vs JSONB timing → docs/benchmark.json
python db/benchmark_cache.py # dashboard cache timing → docs/benchmark.json
```

### 4. Run the application
```powershell
python api/app.py            # http://localhost:5000
```

### 5. Monitoring and scheduled retraining
```powershell
python ml/monitor.py         # one health check → model_monitoring table
python ml/retrain.py         # the scheduled job: retrains only if the check says RETRAIN
python ml/retrain.py --force # retrain now
# run it every night at 03:00 (Windows Task Scheduler)
schtasks /Create /SC DAILY /ST 03:00 /TN ChurnRetrain /TR "<project>\.venv\Scripts\python.exe <project>\ml\retrain.py"
```
Drift demo: `python ml/simulate_new_data.py --n 800 --drift`, then `python ml/retrain.py`
(or the **Run scheduled job** button in the Models tab). `python ml/simulate_new_data.py --clear`
removes the simulated customers and the models trained on them.

An existing database is upgraded by running `db/schema.sql` again (all statements are idempotent).

## Results

Model selection uses 5-fold stratified cross-validation on the training split; each model's
decision threshold is the one that maximises F1 on out-of-fold predictions. The test split
(1,409 customers) is used once, at the end.

| Model               | CV F1 (5-fold)  | Threshold | Accuracy | Precision | Recall | Test F1 | ROC-AUC |
|---------------------|-----------------|-----------|----------|-----------|--------|---------|---------|
| Logistic Regression | 0.629 ± 0.023   | 0.57      | 0.764    | 0.541     | 0.730  | 0.621   | 0.842   |
| **Random Forest**   | **0.634 ± 0.016** | 0.48    | 0.750    | 0.519     | 0.794  | **0.628** | 0.841 |
| kNN (k=25)          | 0.576 ± 0.016   | 0.35      | 0.741    | 0.508     | 0.722  | 0.597   | 0.807   |

Test F1 at the default threshold 0.5 was 0.614 / 0.629 / 0.545: tuning helped kNN most.

### Cache layer (materialized views)

The dashboard aggregates (`/api/summary`, `/api/segments`) are served from two materialized views,
`mv_dashboard_summary` and `mv_segment_stats`. Statement-level triggers on `predictions`, `model_runs`,
`customers` and `churn_labels` mark the cache as stale (`cache_state`), and the API calls
`refresh_dashboard_cache()` before reading, which refreshes the views only when they are stale.

| Measure (median of 25)            | Live query | Materialized view |
|-----------------------------------|-----------:|------------------:|
| KPI summary, server time          | 5.31 ms    | 0.005 ms          |
| Risk segments, server time        | 12.58 ms   | 0.007 ms          |
| Both, round trip from Python      | 16.93 ms   | 0.24 ms (~70×)    |
| One refresh (both views)          | 32.5 ms    |                   |

## Useful SQL

```sql
-- highest-risk customers of the active model
SELECT customer_id, churn_probability, contract_type, tenure_months
FROM v_latest_predictions WHERE risk_segment = 'High'
ORDER BY churn_probability DESC LIMIT 20;

-- compare training runs
SELECT run_id, algorithm, accuracy, precision_score, recall, f1_score, roc_auc, is_active
FROM model_runs ORDER BY run_id;

-- model health history
SELECT check_id, run_id, current_rows, max_psi, current_f1, status, action FROM model_monitoring;
```

Demo video: https://youtu.be/GbIqqkt5cEk

Medium article: https://medium.com/@abdurrahman.gzn3444/from-table-to-prediction-and-back-integrating-postgresql-with-a-machine-learning-churn-model-cb93106fecd3

Dataset: *Telco Customer Churn*, IBM sample data, published on Kaggle by BlastChar.
