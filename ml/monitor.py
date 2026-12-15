"""
Model monitoring - checks whether the active model is still healthy and logs the
result to the model_monitoring table.

Reference data = customers the active model was trained/tested on
                 (predictions of that run with data_split 'train' / 'test').
Current data   = customers created after that training run
                 (live form entries, batch-loaded new customers, ...).

Checks
  1. Data drift      Population Stability Index (PSI) per feature and on the model score.
                     PSI < 0.10 stable, 0.10-0.25 moderate shift, >= 0.25 significant shift.
  2. Performance     F1 on current customers whose real outcome is already known.
  3. New labels      enough newly labelled customers to make retraining worthwhile.
  4. Model age       older than MAX_AGE_DAYS -> scheduled refresh.

Usage:
    python ml/monitor.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import ROOT, connection, read_df  # noqa: E402
from ml.features import FEATURE_SQL, FEATURES, prepare_frame  # noqa: E402

NUMERIC_DRIFT = ["tenure_months", "monthly_charges", "total_charges"]
CATEGORICAL_DRIFT = ["contract_type", "internet_service", "payment_method"]
PSI_WARN, PSI_ALERT = 0.10, 0.25
MIN_CURRENT_ROWS = 100      # below this the drift test is not reliable
MIN_LABELS_FOR_F1 = 50
F1_TOLERANCE = 0.05         # retrain if F1 drops more than this below the training F1
NEW_LABEL_SHARE = 0.10      # retrain when new labels >= 10 % of the training data
MAX_AGE_DAYS = 30


def psi_numeric(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi(r, c)


def psi_categorical(ref, cur):
    cats = sorted(set(ref) | set(cur))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(r, c)


def _psi(r, c, eps=1e-4):
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def check(write=True, log=print):
    """Run all checks for the active model; returns the result dict (and check_id)."""
    with connection() as conn, conn.cursor() as cur:
        cur.execute("""SELECT run_id, algorithm, model_path, decision_threshold, f1_score,
                              trained_at FROM model_runs WHERE is_active""")
        run = cur.fetchone()
        if not run:
            raise SystemExit("no active model - run ml/train.py first")
        run_id, algo, path, thr, train_f1, trained_at = run
        thr, train_f1 = float(thr), float(train_f1)

        # one SQL query: every customer, whether the active run was trained on it,
        # and whether it arrived after that run was trained
        df = read_df(conn, f"""
            SELECT f.*, (p.data_split IN ('train','test')) AS in_reference,
                   (c.created_at > %s) AS is_new
            FROM ({FEATURE_SQL}) f
            JOIN customers c ON c.customer_id = f.customer_id
            LEFT JOIN predictions p ON p.customer_id = f.customer_id AND p.run_id = %s""",
                     (trained_at, run_id))
        for col in ("in_reference", "is_new"):
            df[col] = df[col].fillna(False).astype(bool)
        df = prepare_frame(df)
        ref, curr = df[df["in_reference"]], df[df["is_new"]]

        model = joblib.load(ROOT / path)
        ref_score = model.predict_proba(ref[FEATURES])[:, 1]
        cur_score = model.predict_proba(curr[FEATURES])[:, 1] if len(curr) else np.array([])

        psi = {}
        if len(curr) >= MIN_CURRENT_ROWS:   # PSI on a handful of rows is meaningless
            for c in NUMERIC_DRIFT:
                psi[c] = round(psi_numeric(ref[c].to_numpy(), curr[c].to_numpy()), 4)
            for c in CATEGORICAL_DRIFT:
                psi[c] = round(psi_categorical(ref[c], curr[c]), 4)
            psi["churn_score"] = round(psi_numeric(ref_score, cur_score), 4)
        max_feature, max_psi = (max(psi.items(), key=lambda kv: kv[1]) if psi else (None, None))

        labelled = curr["churned"].notna().to_numpy()
        new_labels = int(labelled.sum())
        current_f1 = None
        if new_labels >= MIN_LABELS_FOR_F1:
            y = curr.loc[labelled, "churned"].astype(int)
            current_f1 = round(float(f1_score(y, (cur_score[labelled] >= thr).astype(int))), 4)

        age_days = (datetime.now(timezone.utc) - trained_at).total_seconds() / 86400

        status, reasons = "OK", []
        if len(curr) < MIN_CURRENT_ROWS:
            reasons.append(f"only {len(curr)} new customers since training "
                           f"(drift test needs >= {MIN_CURRENT_ROWS})")
        elif max_psi >= PSI_ALERT:
            status = "RETRAIN"
            reasons.append(f"significant data drift: {max_feature} PSI={max_psi:.3f} >= {PSI_ALERT}")
        elif max_psi >= PSI_WARN:
            status = "WARNING"
            reasons.append(f"moderate data drift: {max_feature} PSI={max_psi:.3f}")
        if current_f1 is not None and current_f1 < train_f1 - F1_TOLERANCE:
            status = "RETRAIN"
            reasons.append(f"performance drop: F1 on new customers {current_f1:.3f} "
                           f"vs {train_f1:.3f} at training")
        if new_labels >= NEW_LABEL_SHARE * len(ref):
            status = "RETRAIN"
            reasons.append(f"{new_labels} newly labelled customers "
                           f"(>= {NEW_LABEL_SHARE:.0%} of training data)")
        if age_days > MAX_AGE_DAYS:
            status = "RETRAIN"
            reasons.append(f"model is {age_days:.0f} days old (limit {MAX_AGE_DAYS})")
        if not reasons:
            reasons.append("no drift, no performance drop")

        result = {"run_id": run_id, "algorithm": algo, "reference_rows": len(ref),
                  "current_rows": len(curr), "new_labels": new_labels, "psi": psi,
                  "max_psi": max_psi, "current_f1": current_f1, "training_f1": train_f1,
                  "model_age_days": round(age_days, 1), "status": status, "reasons": reasons}
        if write:
            cur.execute("""
                INSERT INTO model_monitoring (run_id, reference_rows, current_rows, new_labels,
                    psi, max_psi, current_f1, model_age_days, status, reasons)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING check_id, checked_at""",
                (run_id, len(ref), len(curr), new_labels, json.dumps(psi), max_psi, current_f1,
                 round(age_days, 1), status, json.dumps(reasons)))
            result["check_id"], checked_at = cur.fetchone()
            result["checked_at"] = checked_at.isoformat()

    log(f"run #{run_id} {algo}: {status} | reference={len(ref)} current={len(curr)} "
        f"new_labels={new_labels} max_psi={max_psi} current_f1={current_f1}")
    for r in reasons:
        log("  - " + r)
    return result


if __name__ == "__main__":
    check()
