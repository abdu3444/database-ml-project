"""
Simulates customers arriving after the model was trained, so monitoring and
retraining can be demonstrated. New customers are re-sampled from the real
labelled customers (bootstrap) and inserted with the prefix SIM-.

  --drift         new customers are mostly month-to-month / fibre and pay ~15 % more
                  (e.g. after a price increase), which the drift check should detect
  --label-share   share of new customers whose real outcome is already known
  --clear         delete all simulated customers (ON DELETE CASCADE removes their
                  accounts, services, labels and predictions)

Usage:
    python ml/simulate_new_data.py --n 800 --drift
    python ml/simulate_new_data.py --clear
"""
import argparse
import sys
import uuid
from pathlib import Path

import joblib
import numpy as np
from psycopg2.extras import execute_values

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import ROOT, connection, read_df  # noqa: E402
from ml.features import FEATURE_SQL, FEATURES, prepare_frame, risk_segment  # noqa: E402

PREFIX = "SIM-"


def clear():
    """Remove simulated customers AND every model run that was trained on them, then
    re-activate the best model of the latest remaining training batch."""
    with connection() as conn, conn.cursor() as cur:
        # every run trained after the first simulated customer appeared may contain them
        # (non-promoted challengers have no predictions, so time is the reliable marker)
        cur.execute("""DELETE FROM model_runs WHERE trained_at >= (
                           SELECT min(created_at) FROM customers WHERE customer_id LIKE %s)""",
                    (PREFIX + "%",))
        runs = cur.rowcount
        cur.execute("DELETE FROM customers WHERE customer_id LIKE %s", (PREFIX + "%",))
        print(f"deleted {cur.rowcount} simulated customers and {runs} model runs trained on them")
        cur.execute("SELECT 1 FROM model_runs WHERE is_active")
        if not cur.fetchone():
            cur.execute("""UPDATE model_runs SET is_active = TRUE WHERE run_id = (
                               SELECT run_id FROM model_runs WHERE cv_scores IS NOT NULL
                               ORDER BY trained_at DESC, (cv_scores->'f1'->>'mean')::numeric DESC
                               LIMIT 1) RETURNING run_id, algorithm""")
            row = cur.fetchone()
            if row:
                print(f"re-activated run #{row[0]} ({row[1]})")


def simulate(n, drift, label_share, seed):
    rng = np.random.default_rng(seed)
    with connection() as conn, conn.cursor() as cur:
        base = read_df(conn, """
            SELECT c.customer_id, c.gender, c.senior_citizen, c.partner, c.dependents,
                   a.tenure_months, a.contract_type_id, a.payment_method_id,
                   a.paperless_billing, a.monthly_charges, a.total_charges,
                   s.phone_service, s.multiple_lines, s.internet_service_id, s.online_security,
                   s.online_backup, s.device_protection, s.tech_support, s.streaming_tv,
                   s.streaming_movies, l.churned, ct.name AS contract, it.name AS internet
            FROM customers c
            JOIN accounts a USING (customer_id) JOIN services s USING (customer_id)
            JOIN churn_labels l USING (customer_id)
            JOIN contract_types ct ON ct.contract_type_id = a.contract_type_id
            JOIN internet_service_types it ON it.internet_service_id = s.internet_service_id
            WHERE c.customer_id NOT LIKE 'NEW-%%' AND c.customer_id NOT LIKE 'SIM-%%'""")
        w = np.ones(len(base))
        if drift:
            w[base["contract"].eq("Month-to-month").to_numpy()] *= 4
            w[base["internet"].eq("Fiber optic").to_numpy()] *= 2
        sample = base.iloc[rng.choice(len(base), size=n, replace=True, p=w / w.sum())].copy()
        if drift:
            sample["monthly_charges"] = (sample["monthly_charges"].astype(float) * 1.15).round(2)
            sample["total_charges"] = (sample["monthly_charges"] * sample["tenure_months"]).round(2)
        sample["customer_id"] = [PREFIX + uuid.uuid4().hex[:8].upper() for _ in range(n)]
        known = rng.random(n) < label_share

        rows = lambda cols: [tuple(None if v is None or v != v else v for v in r)  # noqa: E731
                             for r in sample[cols].itertuples(index=False)]
        execute_values(cur, "INSERT INTO customers (customer_id, gender, senior_citizen, partner, "
                       "dependents) VALUES %s",
                       rows(["customer_id", "gender", "senior_citizen", "partner", "dependents"]))
        execute_values(cur, "INSERT INTO accounts VALUES %s",
                       rows(["customer_id", "tenure_months", "contract_type_id", "payment_method_id",
                             "paperless_billing", "monthly_charges", "total_charges"]))
        execute_values(cur, "INSERT INTO services VALUES %s",
                       rows(["customer_id", "phone_service", "multiple_lines", "internet_service_id",
                             "online_security", "online_backup", "device_protection",
                             "tech_support", "streaming_tv", "streaming_movies"]))
        execute_values(cur, "INSERT INTO churn_labels (customer_id, churned) VALUES %s",
                       [(c, bool(y)) for c, y, k in
                        zip(sample["customer_id"], sample["churned"], known) if k])

        # batch-score the new customers with the active model (read back via the view)
        cur.execute("SELECT run_id, model_path, decision_threshold FROM model_runs WHERE is_active")
        run_id, path, thr = cur.fetchone()
        new = prepare_frame(read_df(conn, FEATURE_SQL + " WHERE customer_id LIKE 'SIM-%%'"))
        new = new[new["customer_id"].isin(set(sample["customer_id"]))]
        proba = joblib.load(ROOT / path).predict_proba(new[FEATURES])[:, 1]
        execute_values(cur, """INSERT INTO predictions (customer_id, run_id, churn_probability,
                               predicted_churn, risk_segment, data_split) VALUES %s""",
                       [(c, run_id, round(float(p), 4), bool(p >= float(thr)), risk_segment(p),
                         "scoring") for c, p in zip(new["customer_id"], proba)])
    print(f"inserted {n} simulated customers ({int(known.sum())} with known outcome, "
          f"drift={'on' if drift else 'off'}) and scored them with run #{run_id}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--drift", action="store_true")
    ap.add_argument("--label-share", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--clear", action="store_true")
    a = ap.parse_args()
    clear() if a.clear else simulate(a.n, a.drift, a.label_share, a.seed)
