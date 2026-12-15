"""
ETL: imports the Kaggle "Telco Customer Churn" CSV into the normalised
PostgreSQL schema (one-time data source creation).

From this point on the CSV is NOT used again: the ML pipeline reads
exclusively from PostgreSQL.

Usage:
    python etl/load_data.py [--csv data/Telco-Customer-Churn.csv]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from psycopg2.extras import execute_values

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import connection, ROOT  # noqa: E402

YES_NO = {"Yes": True, "No": False}


def tri_state(v):
    """'Yes' -> True, 'No' -> False, 'No internet/phone service' -> None."""
    return YES_NO.get(v, None)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:  # every column was read as text (dtype=str)
        df[c] = df[c].astype(str).str.strip()
    # TotalCharges is blank for 11 customers with tenure = 0 -> NULL
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace("", None), errors="coerce")
    df = df.drop_duplicates(subset="customerID")
    return df


def upsert_lookup(cur, table, id_col, values, extra=None):
    for v in sorted(values):
        if extra:
            cur.execute(f"INSERT INTO {table} (name, is_automatic) VALUES (%s, %s) "
                        f"ON CONFLICT (name) DO NOTHING", (v, extra(v)))
        else:
            cur.execute(f"INSERT INTO {table} (name) VALUES (%s) ON CONFLICT (name) DO NOTHING", (v,))
    cur.execute(f"SELECT name, {id_col} FROM {table}")
    return dict(cur.fetchall())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "Telco-Customer-Churn.csv"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    df = clean(pd.read_csv(args.csv, dtype=str, keep_default_na=False))
    print(f"read {len(df)} rows from CSV")

    with connection() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE predictions, model_runs, churn_labels, services, accounts, "
                    "customers, customer_documents RESTART IDENTITY CASCADE")

        contract_ids = upsert_lookup(cur, "contract_types", "contract_type_id", set(df["Contract"]))
        payment_ids = upsert_lookup(cur, "payment_methods", "payment_method_id", set(df["PaymentMethod"]),
                                    extra=lambda v: "automatic" in v.lower())
        internet_ids = upsert_lookup(cur, "internet_service_types", "internet_service_id",
                                     set(df["InternetService"]))

        customers, accounts, services, labels, docs = [], [], [], [], []
        for r in df.itertuples(index=False):
            cid = r.customerID
            customers.append((cid, r.gender, r.SeniorCitizen == "1",
                              YES_NO[r.Partner], YES_NO[r.Dependents]))
            total = None if pd.isna(r.TotalCharges) else float(r.TotalCharges)
            accounts.append((cid, int(r.tenure), contract_ids[r.Contract],
                             payment_ids[r.PaymentMethod], YES_NO[r.PaperlessBilling],
                             float(r.MonthlyCharges), total))
            services.append((cid, YES_NO[r.PhoneService], tri_state(r.MultipleLines),
                             internet_ids[r.InternetService], tri_state(r.OnlineSecurity),
                             tri_state(r.OnlineBackup), tri_state(r.DeviceProtection),
                             tri_state(r.TechSupport), tri_state(r.StreamingTV),
                             tri_state(r.StreamingMovies)))
            labels.append((cid, YES_NO[r.Churn]))

            # Same customer as ONE nested JSON document (for the structure benchmark)
            docs.append((cid, json.dumps({
                "customer_id": cid,
                "demographics": {"gender": r.gender, "senior_citizen": r.SeniorCitizen == "1",
                                 "partner": YES_NO[r.Partner], "dependents": YES_NO[r.Dependents]},
                "account": {"tenure_months": int(r.tenure), "contract_type": r.Contract,
                            "payment_method": r.PaymentMethod,
                            "paperless_billing": YES_NO[r.PaperlessBilling],
                            "monthly_charges": float(r.MonthlyCharges), "total_charges": total},
                "services": {"phone_service": YES_NO[r.PhoneService],
                             "multiple_lines": tri_state(r.MultipleLines),
                             "internet_service": r.InternetService,
                             "online_security": tri_state(r.OnlineSecurity),
                             "online_backup": tri_state(r.OnlineBackup),
                             "device_protection": tri_state(r.DeviceProtection),
                             "tech_support": tri_state(r.TechSupport),
                             "streaming_tv": tri_state(r.StreamingTV),
                             "streaming_movies": tri_state(r.StreamingMovies)},
                "churned": YES_NO[r.Churn],
            })))

        execute_values(cur, "INSERT INTO customers (customer_id, gender, senior_citizen, partner, "
                            "dependents) VALUES %s", customers)
        execute_values(cur, "INSERT INTO accounts (customer_id, tenure_months, contract_type_id, "
                            "payment_method_id, paperless_billing, monthly_charges, total_charges) "
                            "VALUES %s", accounts)
        execute_values(cur, "INSERT INTO services (customer_id, phone_service, multiple_lines, "
                            "internet_service_id, online_security, online_backup, device_protection, "
                            "tech_support, streaming_tv, streaming_movies) VALUES %s", services)
        execute_values(cur, "INSERT INTO churn_labels (customer_id, churned) VALUES %s", labels)
        execute_values(cur, "INSERT INTO customer_documents (customer_id, doc) VALUES %s",
                       docs, template="(%s, %s::jsonb)")
        cur.execute("ANALYZE")

    print(f"loaded {len(customers)} customers into PostgreSQL in "
          f"{(time.perf_counter() - t0):.2f}s")


if __name__ == "__main__":
    main()
