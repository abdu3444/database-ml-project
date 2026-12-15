"""
Training pipeline - two-way data flow between PostgreSQL and the model:

  PostgreSQL --(SQL: v_customer_features)--> pandas --> preprocessing -->
  Logistic Regression / Random Forest / kNN --> evaluation -->
  model_runs (metrics)  +  predictions (probability, segment)  --> PostgreSQL

Usage:
    python ml/train.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import connection, read_df, ROOT  # noqa: E402
from ml.features import (FEATURE_SQL, FEATURES, build_preprocessor,  # noqa: E402
                         prepare_frame, risk_segment)

MODEL_DIR = ROOT / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42


def load_from_db():
    """Step 2: retrieve data for the model directly with SQL (no CSV)."""
    t0 = time.perf_counter()
    with connection() as conn:
        df = read_df(conn, FEATURE_SQL + " WHERE churned IS NOT NULL")
    return df, (time.perf_counter() - t0) * 1000


def candidates():
    return {
        "LogisticRegression": (LogisticRegression(max_iter=2000, class_weight="balanced",
                                                  random_state=SEED),
                               {"C": 1.0, "class_weight": "balanced", "max_iter": 2000}),
        "RandomForest": (RandomForestClassifier(n_estimators=300, max_depth=10,
                                                min_samples_leaf=5, class_weight="balanced",
                                                random_state=SEED, n_jobs=-1),
                         {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 5,
                          "class_weight": "balanced"}),
        "kNN": (KNeighborsClassifier(n_neighbors=25, weights="distance"),
                {"n_neighbors": 25, "weights": "distance"}),
    }


def feature_importance(pipe, top=12):
    pre = pipe.named_steps["pre"]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        vals = np.abs(model.coef_[0])
    else:
        return None
    order = np.argsort(vals)[::-1][:top]
    return [{"feature": names[i], "importance": round(float(vals[i]), 4)} for i in order]


def main():
    raw, fetch_ms = load_from_db()
    print(f"fetched {len(raw)} labelled rows from PostgreSQL in {fetch_ms:.1f} ms")

    df = prepare_frame(raw)                                    # Step 3: preprocessing
    X, y, ids = df[FEATURES], df["churned"].astype(int), df["customer_id"]
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, ids, test_size=0.2, stratify=y, random_state=SEED)

    results = []
    for name, (model, params) in candidates().items():       # Step 4-5
        pipe = Pipeline([("pre", build_preprocessor()), ("model", model)])
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_ms = (time.perf_counter() - t0) * 1000
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        m = {
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
            "cm": confusion_matrix(y_te, pred).tolist(),
        }
        print(f"{name:20s} acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
              f"rec={m['recall']:.3f} f1={m['f1']:.3f} auc={m['roc_auc']:.3f} "
              f"({train_ms:.0f} ms)")
        results.append((name, pipe, params, m, train_ms))

    best = max(results, key=lambda r: r[3]["f1"])
    print(f"best model by F1: {best[0]}")

    with connection() as conn, conn.cursor() as cur:
        cur.execute("UPDATE model_runs SET is_active = FALSE WHERE is_active")
        best_run_id = None
        for name, pipe, params, m, train_ms in results:
            is_best = name == best[0]
            path = MODEL_DIR / f"{name}.joblib"
            joblib.dump(pipe, path)
            cur.execute("""
                INSERT INTO model_runs (algorithm, hyperparameters, train_size, test_size,
                    accuracy, precision_score, recall, f1_score, roc_auc, confusion_matrix,
                    feature_importance, fetch_time_ms, train_time_ms, is_active, model_path)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING run_id""",
                (name, json.dumps(params), len(X_tr), len(X_te), m["accuracy"], m["precision"],
                 m["recall"], m["f1"], m["roc_auc"], json.dumps(m["cm"]),
                 json.dumps(feature_importance(pipe)), fetch_ms, train_ms, is_best,
                 str(path.relative_to(ROOT))))
            run_id = cur.fetchone()[0]
            if is_best:
                best_run_id = run_id

        # Step 6: write the best model's output for EVERY customer back to the DB
        pipe = best[1]
        proba_all = pipe.predict_proba(X)[:, 1]
        test_set = set(id_te)
        rows = [(cid, best_run_id, round(float(p), 4), bool(p >= 0.5), risk_segment(p),
                 "test" if cid in test_set else "train")
                for cid, p in zip(ids, proba_all)]
        execute_values(cur, """INSERT INTO predictions (customer_id, run_id, churn_probability,
                               predicted_churn, risk_segment, data_split) VALUES %s""", rows)
    print(f"wrote {len(rows)} predictions (run_id={best_run_id}) back to PostgreSQL")


if __name__ == "__main__":
    main()
