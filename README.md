# Customer Churn Risk Classification — PostgreSQL ⇄ Machine Learning Integration

This project builds a two-way pipeline between **PostgreSQL 16** and a **scikit-learn** classifier.
Customer data lives in a normalised relational schema. The model reads its training data **directly
from the database with SQL** (no CSV), and every prediction and metric is **written back to the
database**. A plain **HTML / CSS / JavaScript** dashboard shows the results through a Flask REST API.

![Architecture](docs/architecture.png)

## Repository layout

```
├── data/Telco-Customer-Churn.csv   Kaggle / IBM dataset (used ONCE by the ETL step)
├── db/schema.sql                   tables, constraints, indexes, views
├── db/setup_db.py                  creates role + database + schema (local install)
├── docker-compose.yml              optional: PostgreSQL 16 in Docker
├── common/db.py                    connection helper (reads .env)
├── etl/load_data.py                CSV → normalised tables (+ JSONB copy for benchmark)
├── ml/features.py                  feature SQL + preprocessing pipeline
├── ml/train.py                     DB → train/test → metrics → model_runs + predictions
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
```

### 4. Run the application
```powershell
python api/app.py            # http://localhost:5000
```

## Results (test set: 1,409 customers)

| Model               | Accuracy | Precision | Recall | F1    | ROC-AUC |
|---------------------|----------|-----------|--------|-------|---------|
| Logistic Regression | 0.738    | 0.504     | 0.783  | 0.614 | 0.842   |
| **Random Forest**   | 0.755    | 0.526     | 0.781  | **0.629** | 0.841 |
| kNN (k=25)          | 0.763    | 0.556     | 0.535  | 0.545 | 0.807   |

## Useful SQL

```sql
-- highest-risk customers of the active model
SELECT customer_id, churn_probability, contract_type, tenure_months
FROM v_latest_predictions WHERE risk_segment = 'High'
ORDER BY churn_probability DESC LIMIT 20;

-- compare training runs
SELECT run_id, algorithm, accuracy, precision_score, recall, f1_score, roc_auc, is_active
FROM model_runs ORDER BY run_id;
```

Medium article: https://medium.com/@abdurrahman.gzn3444/from-table-to-prediction-and-back-integrating-postgresql-with-a-machine-learning-churn-model-cb93106fecd3

Dataset: *Telco Customer Churn*, IBM sample data, published on Kaggle by BlastChar.
