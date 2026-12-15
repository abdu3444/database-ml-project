"""
Training pipeline - two-way data flow between PostgreSQL and the model:

  PostgreSQL --(SQL: v_customer_features)--> pandas --> preprocessing -->
  5-fold stratified cross-validation + decision-threshold tuning -->
  Logistic Regression / Random Forest / kNN --> hold-out test evaluation -->
  model_runs (metrics, CV scores, threshold)  +  predictions  --> PostgreSQL

Usage:
    python ml/train.py                 # initial training, best model becomes active
    (ml/retrain.py calls run_training() with promote="if_better")
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from psycopg2.extras import execute_values
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import connection, read_df, ROOT  # noqa: E402
from ml.features import (FEATURE_SQL, FEATURES, build_preprocessor,  # noqa: E402
                         prepare_frame, risk_segment)

MODEL_DIR = ROOT / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
CV_FOLDS = 5
THRESHOLD_GRID = np.round(np.arange(0.20, 0.801, 0.01), 2)


def load_from_db():
    """Step 2: retrieve data for the model directly with SQL (no CSV).
    Returns every customer; rows with churned IS NULL are unlabelled (scored only)."""
    t0 = time.perf_counter()
    with connection() as conn:
        df = read_df(conn, FEATURE_SQL)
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


def metrics(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "cm": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def cross_validate(pipe, X, y):
    """5-fold stratified CV on the training split only (the test split stays unseen).
    Returns per-metric mean/std and the out-of-fold probabilities."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    folds = []
    for tr_idx, va_idx in skf.split(X, y):
        m = clone(pipe).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        p = m.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = p
        folds.append(metrics(y.iloc[va_idx], p, 0.5))
    summary = {"folds": CV_FOLDS}
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        vals = [f[k] for f in folds]
        summary[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
                      "per_fold": [round(float(v), 4) for v in vals]}
    return summary, oof


def tune_threshold(y, oof):
    """Pick the probability cut-off that maximises F1 on out-of-fold predictions,
    so the test set is never used to choose it."""
    scores = [f1_score(y, (oof >= t).astype(int)) for t in THRESHOLD_GRID]
    best = int(np.argmax(scores))
    return float(THRESHOLD_GRID[best]), float(scores[best])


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


def load_champion(cur):
    cur.execute("SELECT run_id, algorithm, model_path, decision_threshold "
                "FROM model_runs WHERE is_active")
    row = cur.fetchone()
    if not row:
        return None
    run_id, algo, path, thr = row
    return {"run_id": run_id, "algorithm": algo, "threshold": float(thr),
            "model": joblib.load(ROOT / path)}


def run_training(reason="initial", promote="always", log=print):
    """Train all candidates, register them in model_runs and (optionally) promote the best.

    promote="always":    the best challenger becomes the active model.
    promote="if_better": champion/challenger - the challenger replaces the active
                         model only if its test F1 is at least as good on the SAME split.
    """
    raw, fetch_ms = load_from_db()
    df = prepare_frame(raw)                                    # Step 3: preprocessing
    labelled = df[df["churned"].notna()].reset_index(drop=True)
    log(f"fetched {len(df)} customers ({len(labelled)} labelled) from PostgreSQL "
        f"in {fetch_ms:.1f} ms")

    X, y, ids = labelled[FEATURES], labelled["churned"].astype(int), labelled["customer_id"]
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, ids, test_size=0.2, stratify=y, random_state=SEED)

    results = []
    for name, (model, params) in candidates().items():       # Step 4-5
        pipe = Pipeline([("pre", build_preprocessor()), ("model", model)])
        t0 = time.perf_counter()
        cv, oof = cross_validate(pipe, X_tr, y_tr)
        threshold, oof_f1 = tune_threshold(y_tr, oof)
        cv["oof_f1_at_threshold"] = round(oof_f1, 4)
        pipe.fit(X_tr, y_tr)
        train_ms = (time.perf_counter() - t0) * 1000
        proba = pipe.predict_proba(X_te)[:, 1]
        m = metrics(y_te, proba, threshold)
        m05 = metrics(y_te, proba, 0.5)
        log(f"{name:20s} CV F1={cv['f1']['mean']:.3f}±{cv['f1']['std']:.3f}  "
            f"thr={threshold:.2f}  test: acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
            f"rec={m['recall']:.3f} f1={m['f1']:.3f} auc={m['roc_auc']:.3f}  "
            f"(f1@0.5={m05['f1']:.3f}, {train_ms:.0f} ms)")
        results.append({"name": name, "pipe": pipe, "params": params, "m": m, "m05": m05,
                        "cv": cv, "threshold": threshold, "train_ms": train_ms})

    # model selection uses cross-validation only, never the test split
    best = max(results, key=lambda r: r["cv"]["f1"]["mean"])
    log(f"best challenger by cross-validated F1: {best['name']}")

    with connection() as conn, conn.cursor() as cur:
        champion = load_champion(cur)
        decision = {"promoted": True, "challenger": best["name"],
                    "challenger_f1": round(best["m"]["f1"], 4)}
        if promote == "if_better" and champion:
            # fair comparison: only test customers that NEITHER model was trained on
            cur.execute("SELECT customer_id FROM predictions WHERE run_id=%s AND data_split='train'",
                        (champion["run_id"],))
            seen_by_champion = {r[0] for r in cur.fetchall()}
            mask = ~id_te.isin(seen_by_champion).to_numpy()
            Xe, ye = X_te[mask], y_te[mask]
            thr_of = lambda p, t: (p >= t).astype(int)  # noqa: E731
            champ_f1 = f1_score(ye, thr_of(champion["model"].predict_proba(Xe)[:, 1],
                                           champion["threshold"]))
            chall_f1 = f1_score(ye, thr_of(best["pipe"].predict_proba(Xe)[:, 1], best["threshold"]))
            decision.update(champion_run_id=champion["run_id"], champion_f1=round(champ_f1, 4),
                            challenger_f1=round(chall_f1, 4), compared_on=int(mask.sum()),
                            promoted=bool(chall_f1 >= champ_f1))
            log(f"champion run #{champion['run_id']} F1={champ_f1:.4f} vs challenger "
                f"F1={chall_f1:.4f} on {mask.sum()} unseen test customers -> "
                f"{'promote' if decision['promoted'] else 'keep champion'}")

        if decision["promoted"]:
            cur.execute("UPDATE model_runs SET is_active = FALSE WHERE is_active")

        best_run_id = None
        for r in results:
            activate = decision["promoted"] and r is best
            m = r["m"]
            cur.execute("""
                INSERT INTO model_runs (algorithm, hyperparameters, train_size, test_size,
                    accuracy, precision_score, recall, f1_score, roc_auc, confusion_matrix,
                    feature_importance, fetch_time_ms, train_time_ms, is_active,
                    cv_scores, decision_threshold, metrics_at_default, training_reason)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING run_id""",
                (r["name"], json.dumps(r["params"]), len(X_tr), len(X_te), m["accuracy"],
                 m["precision"], m["recall"], m["f1"], m["roc_auc"], json.dumps(m["cm"]),
                 json.dumps(feature_importance(r["pipe"])), fetch_ms, r["train_ms"], activate,
                 json.dumps(r["cv"]), r["threshold"],
                 json.dumps({k: (round(v, 4) if k != "cm" else v) for k, v in r["m05"].items()}),
                 reason))
            run_id = cur.fetchone()[0]
            # one file per run, so an older champion's model is never overwritten
            path = MODEL_DIR / f"{r['name']}_run{run_id}.joblib"
            joblib.dump(r["pipe"], path)
            cur.execute("UPDATE model_runs SET model_path=%s WHERE run_id=%s",
                        (path.relative_to(ROOT).as_posix(), run_id))
            if r is best:
                best_run_id = run_id
        decision["challenger_run_id"] = best_run_id

        if decision["promoted"]:
            # Step 6: write the new model's output for EVERY customer back to the DB
            pipe, thr = best["pipe"], best["threshold"]
            proba_all = pipe.predict_proba(df[FEATURES])[:, 1]
            test_set, train_set = set(id_te), set(id_tr)
            split = lambda c: "test" if c in test_set else "train" if c in train_set else "scoring"  # noqa: E731
            rows = [(cid, best_run_id, round(float(p), 4), bool(p >= thr), risk_segment(p), split(cid))
                    for cid, p in zip(df["customer_id"], proba_all)]
            execute_values(cur, """INSERT INTO predictions (customer_id, run_id, churn_probability,
                                   predicted_churn, risk_segment, data_split) VALUES %s""", rows)
            log(f"wrote {len(rows)} predictions (run_id={best_run_id}, threshold={thr:.2f}) "
                "back to PostgreSQL")
    return decision


if __name__ == "__main__":
    run_training(reason="initial", promote="always")
