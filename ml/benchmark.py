"""
Data-structure benchmark: relational (normalised tables + JOINs through
v_customer_features) vs. document (one JSONB document per customer).

Measures, for each structure:
  1. full feature extraction time (what the training job needs)
  2. a filtered analytic query (month-to-month fiber customers, avg charges)
  3. single-customer lookup by primary key
and checks that the model trained on either source gives identical metrics.

Results are printed and saved to docs/benchmark.json.

Usage:
    python ml/benchmark.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import connection, read_df, ROOT  # noqa: E402
from ml.features import FEATURE_SQL, FEATURES, build_preprocessor, prepare_frame  # noqa: E402

REPEAT = 15

DOC_FEATURE_SQL = """
SELECT customer_id,
       doc->'demographics'->>'gender'                       AS gender,
       (doc->'demographics'->>'senior_citizen')::boolean    AS senior_citizen,
       (doc->'demographics'->>'partner')::boolean           AS partner,
       (doc->'demographics'->>'dependents')::boolean        AS dependents,
       (doc->'account'->>'tenure_months')::int              AS tenure_months,
       doc->'account'->>'contract_type'                     AS contract_type,
       doc->'account'->>'payment_method'                    AS payment_method,
       (doc->'account'->>'paperless_billing')::boolean      AS paperless_billing,
       (doc->'account'->>'monthly_charges')::numeric        AS monthly_charges,
       (doc->'account'->>'total_charges')::numeric          AS total_charges,
       (doc->'services'->>'phone_service')::boolean         AS phone_service,
       (doc->'services'->>'multiple_lines')::boolean        AS multiple_lines,
       doc->'services'->>'internet_service'                 AS internet_service,
       (doc->'services'->>'online_security')::boolean       AS online_security,
       (doc->'services'->>'online_backup')::boolean         AS online_backup,
       (doc->'services'->>'device_protection')::boolean     AS device_protection,
       (doc->'services'->>'tech_support')::boolean          AS tech_support,
       (doc->'services'->>'streaming_tv')::boolean          AS streaming_tv,
       (doc->'services'->>'streaming_movies')::boolean      AS streaming_movies,
       (doc->>'churned')::boolean                           AS churned
FROM customer_documents
"""

QUERIES = {
    "filtered_aggregate": {
        "relational": """SELECT avg(a.monthly_charges), count(*)
                         FROM accounts a
                         JOIN contract_types ct ON ct.contract_type_id = a.contract_type_id
                         JOIN services s ON s.customer_id = a.customer_id
                         JOIN internet_service_types i ON i.internet_service_id = s.internet_service_id
                         WHERE ct.name = 'Month-to-month' AND i.name = 'Fiber optic'""",
        "document": """SELECT avg((doc->'account'->>'monthly_charges')::numeric), count(*)
                       FROM customer_documents
                       WHERE doc @> '{"account":{"contract_type":"Month-to-month"},
                                      "services":{"internet_service":"Fiber optic"}}'""",
    },
    "pk_lookup": {
        "relational": "SELECT * FROM v_customer_features WHERE customer_id = '7590-VHVEG'",
        "document": "SELECT doc FROM customer_documents WHERE customer_id = '7590-VHVEG'",
    },
}


def timed(conn, sql, repeat=REPEAT):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        with conn.cursor() as cur:
            cur.execute(sql)
            cur.fetchall()
        times.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times), 3)


def f1_from(df):
    df = prepare_frame(df)
    X, y = df[FEATURES], df["churned"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = Pipeline([("pre", build_preprocessor()),
                     ("model", RandomForestClassifier(n_estimators=300, max_depth=10,
                                                      min_samples_leaf=5, class_weight="balanced",
                                                      random_state=42, n_jobs=-1))])
    pipe.fit(X_tr, y_tr)
    return round(f1_score(y_te, pipe.predict(X_te)), 4)


def table_size(conn, sql):
    with conn.cursor() as cur:
        cur.execute(sql)
        return cur.fetchone()[0]


def main():
    out = {}
    with connection() as conn:
        rel_sql = FEATURE_SQL + " ORDER BY customer_id"
        doc_sql = DOC_FEATURE_SQL + " ORDER BY customer_id"
        out["feature_extraction_ms"] = {"relational": timed(conn, rel_sql),
                                        "document": timed(conn, doc_sql)}
        for qname, q in QUERIES.items():
            out[qname + "_ms"] = {k: timed(conn, v) for k, v in q.items()}

        out["storage_size"] = {
            "relational": table_size(conn, """SELECT pg_size_pretty(
                pg_total_relation_size('customers') + pg_total_relation_size('accounts') +
                pg_total_relation_size('services') + pg_total_relation_size('churn_labels') +
                pg_total_relation_size('contract_types') + pg_total_relation_size('payment_methods') +
                pg_total_relation_size('internet_service_types'))"""),
            "document": table_size(conn, "SELECT pg_size_pretty(pg_total_relation_size('customer_documents'))"),
        }

        rel_df = read_df(conn, rel_sql)
        doc_df = read_df(conn, doc_sql)
    out["model_f1_random_forest"] = {"relational": f1_from(rel_df), "document": f1_from(doc_df)}

    print(json.dumps(out, indent=2))
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
