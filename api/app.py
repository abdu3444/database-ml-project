"""
REST API (Flask) - sits between the HTML/CSS/JS client and PostgreSQL.

Endpoints
  GET  /api/summary                 KPIs of the active model
  GET  /api/model-runs              all training runs + metrics (model_runs)
  GET  /api/segments                customer count / churn rate per risk segment
  GET  /api/predictions             paginated, filterable prediction list
  GET  /api/customers/<id>          full customer profile + prediction history
  GET  /api/lookups                 contract / payment / internet values for forms
  POST /api/predict                 store a NEW customer, score it with the active
                                    model and save the prediction back to the DB
  GET  /api/monitoring              health-check history of the models (model_monitoring)
  POST /api/monitoring/check        run a health check now (drift, performance, age)
  POST /api/retrain                 run the scheduled job now: check -> retrain if needed
The static client (frontend/) is served from "/".

Usage:
    python api/app.py      ->  http://localhost:5000
"""
import json
import sys
import threading
import uuid
from decimal import Decimal
from pathlib import Path

import joblib
from flask import Flask, jsonify, request, send_from_directory
from flask.json.provider import DefaultJSONProvider

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import ROOT, connection, fetch_all, fetch_one, read_df  # noqa: E402
from ml.features import FEATURE_SQL, FEATURES, prepare_frame, risk_segment  # noqa: E402
from ml import monitor, retrain  # noqa: E402

FRONTEND = ROOT / "frontend"


class JSONProvider(DefaultJSONProvider):
    def default(self, o):
        if isinstance(o, Decimal):
            return float(o)
        return super().default(o)


app = Flask(__name__, static_folder=None)
app.json = JSONProvider(app)

_model_cache = {}


def active_model():
    run = fetch_one("SELECT run_id, algorithm, model_path, decision_threshold "
                    "FROM model_runs WHERE is_active")
    if not run:
        return None, None
    if run["run_id"] not in _model_cache:
        _model_cache.clear()
        _model_cache[run["run_id"]] = joblib.load(ROOT / run["model_path"])
    return run, _model_cache[run["run_id"]]


# ------------------------------------------------------------------ static
@app.get("/")
def index():
    return send_from_directory(FRONTEND, "index.html")


@app.get("/<path:path>")
def static_files(path):
    return send_from_directory(FRONTEND, path)


# ------------------------------------------------------------------ API
@app.get("/api/summary")
def summary():
    row = fetch_one("""
        SELECT mr.run_id, mr.algorithm, mr.accuracy, mr.precision_score, mr.recall,
               mr.f1_score, mr.roc_auc, mr.trained_at, mr.decision_threshold, mr.cv_scores,
               (SELECT count(*) FROM customers)                          AS total_customers,
               (SELECT count(*) FROM churn_labels WHERE churned)         AS actual_churned,
               count(p.*)                                                AS scored,
               count(*) FILTER (WHERE p.risk_segment = 'High')           AS high_risk,
               round(avg(p.churn_probability)::numeric, 4)               AS avg_probability
        FROM model_runs mr
        LEFT JOIN predictions p ON p.run_id = mr.run_id
        WHERE mr.is_active
        GROUP BY mr.run_id""")
    return jsonify(row or {})


@app.get("/api/model-runs")
def model_runs():
    return jsonify(fetch_all("""
        SELECT run_id, algorithm, hyperparameters, train_size, test_size, accuracy,
               precision_score, recall, f1_score, roc_auc, confusion_matrix,
               feature_importance, fetch_time_ms, train_time_ms, is_active, trained_at,
               cv_scores, decision_threshold, metrics_at_default, training_reason
        FROM model_runs ORDER BY run_id DESC"""))


@app.get("/api/segments")
def segments():
    return jsonify(fetch_all("""
        SELECT risk_segment,
               count(*)                                          AS customers,
               round(avg(churn_probability)::numeric, 4)         AS avg_probability,
               round(avg(monthly_charges)::numeric, 2)           AS avg_monthly_charges,
               round(avg(CASE WHEN actual_churn THEN 1 ELSE 0 END)::numeric, 4) AS actual_churn_rate
        FROM v_latest_predictions
        GROUP BY risk_segment
        ORDER BY CASE risk_segment WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END"""))


@app.get("/api/predictions")
def predictions():
    segment = request.args.get("segment")
    contract = request.args.get("contract")
    search = request.args.get("q", "").strip()
    limit = min(int(request.args.get("limit", 25)), 200)
    offset = max(int(request.args.get("offset", 0)), 0)

    where, params = [], []
    if segment in ("High", "Medium", "Low"):
        where.append("risk_segment = %s")
        params.append(segment)
    if contract:
        where.append("contract_type = %s")
        params.append(contract)
    if search:
        where.append("customer_id ILIKE %s")
        params.append(f"%{search}%")
    clause = ("WHERE " + " AND ".join(where)) if where else ""

    total = fetch_one(f"SELECT count(*) AS n FROM v_latest_predictions {clause}", params)["n"]
    rows = fetch_all(f"""
        SELECT customer_id, churn_probability, predicted_churn, risk_segment, data_split,
               tenure_months, contract_type, monthly_charges, internet_service, actual_churn,
               predicted_at
        FROM v_latest_predictions {clause}
        ORDER BY churn_probability DESC, customer_id
        LIMIT %s OFFSET %s""", params + [limit, offset])
    return jsonify({"total": total, "rows": rows})


@app.get("/api/customers/<cid>")
def customer(cid):
    profile = fetch_one("SELECT * FROM v_customer_features WHERE customer_id = %s", (cid,))
    if not profile:
        return jsonify({"error": "customer not found"}), 404
    history = fetch_all("""
        SELECT p.run_id, mr.algorithm, p.churn_probability, p.predicted_churn,
               p.risk_segment, p.data_split, p.predicted_at
        FROM predictions p JOIN model_runs mr ON mr.run_id = p.run_id
        WHERE p.customer_id = %s ORDER BY p.predicted_at DESC""", (cid,))
    return jsonify({"profile": profile, "predictions": history})


@app.get("/api/lookups")
def lookups():
    return jsonify({
        "contract_types": [r["name"] for r in fetch_all("SELECT name FROM contract_types ORDER BY 1")],
        "payment_methods": [r["name"] for r in fetch_all("SELECT name FROM payment_methods ORDER BY 1")],
        "internet_services": [r["name"] for r in
                              fetch_all("SELECT name FROM internet_service_types ORDER BY 1")],
    })


def _bool(v):
    return str(v).lower() in ("true", "1", "yes", "on")


def _tri(v):
    if v in (None, "", "NoService"):
        return None
    return _bool(v)


@app.post("/api/predict")
def predict():
    """New customer -> INSERT into normalised tables -> read back through the SAME
    feature view -> model -> INSERT prediction. Fully DB-integrated round trip."""
    run, model = active_model()
    if not model:
        return jsonify({"error": "no trained model - run ml/train.py first"}), 503
    d = request.get_json(force=True)
    try:
        tenure = int(d["tenure_months"])
        monthly = float(d["monthly_charges"])
        total = float(d["total_charges"]) if d.get("total_charges") not in (None, "") else monthly * tenure
        if tenure < 0 or monthly < 0:
            raise ValueError("negative values")
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"invalid input: {e}"}), 400

    cid = "NEW-" + uuid.uuid4().hex[:8].upper()
    no_internet = d.get("internet_service") == "No"
    no_phone = not _bool(d.get("phone_service", True))

    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT contract_type_id FROM contract_types WHERE name=%s", (d.get("contract_type"),))
        ct = cur.fetchone()
        cur.execute("SELECT payment_method_id FROM payment_methods WHERE name=%s", (d.get("payment_method"),))
        pm = cur.fetchone()
        cur.execute("SELECT internet_service_id FROM internet_service_types WHERE name=%s",
                    (d.get("internet_service"),))
        it = cur.fetchone()
        if not (ct and pm and it):
            return jsonify({"error": "unknown contract / payment / internet value"}), 400

        cur.execute("INSERT INTO customers VALUES (%s,%s,%s,%s,%s)",
                    (cid, d.get("gender", "Male"), _bool(d.get("senior_citizen")),
                     _bool(d.get("partner")), _bool(d.get("dependents"))))
        cur.execute("""INSERT INTO accounts (customer_id, tenure_months, contract_type_id,
                       payment_method_id, paperless_billing, monthly_charges, total_charges)
                       VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                    (cid, tenure, ct[0], pm[0], _bool(d.get("paperless_billing")), monthly, total))
        svc = lambda k: None if no_internet else _tri(d.get(k))  # noqa: E731
        cur.execute("""INSERT INTO services VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (cid, not no_phone, None if no_phone else _tri(d.get("multiple_lines")), it[0],
                     svc("online_security"), svc("online_backup"), svc("device_protection"),
                     svc("tech_support"), svc("streaming_tv"), svc("streaming_movies")))

        # read the customer back through the same SQL view used in training
        df = read_df(conn, FEATURE_SQL + " WHERE customer_id = %s", (cid,))
        proba = float(model.predict_proba(prepare_frame(df)[FEATURES])[:, 1][0])
        seg = risk_segment(proba)
        churn = proba >= float(run["decision_threshold"])   # tuned threshold, not 0.5
        cur.execute("""INSERT INTO predictions (customer_id, run_id, churn_probability,
                       predicted_churn, risk_segment, data_split)
                       VALUES (%s,%s,%s,%s,%s,'live') RETURNING prediction_id, predicted_at""",
                    (cid, run["run_id"], round(proba, 4), churn, seg))
        pid, at = cur.fetchone()

    return jsonify({"customer_id": cid, "prediction_id": pid, "run_id": run["run_id"],
                    "algorithm": run["algorithm"], "churn_probability": round(proba, 4),
                    "predicted_churn": churn, "risk_segment": seg,
                    "threshold": float(run["decision_threshold"]),
                    "predicted_at": at.isoformat()}), 201


@app.get("/api/monitoring")
def monitoring():
    return jsonify(fetch_all("""
        SELECT m.check_id, m.run_id, mr.algorithm, m.checked_at, m.reference_rows,
               m.current_rows, m.new_labels, m.psi, m.max_psi, m.current_f1,
               m.model_age_days, m.status, m.reasons, m.action, m.new_run_id
        FROM model_monitoring m JOIN model_runs mr ON mr.run_id = m.run_id
        ORDER BY m.check_id DESC LIMIT 20"""))


_job_lock = threading.Lock()   # one monitoring / retraining job at a time


@app.post("/api/monitoring/check")
def monitoring_check():
    if not _job_lock.acquire(blocking=False):
        return jsonify({"error": "a monitoring or retraining job is already running"}), 409
    try:
        return jsonify(monitor.check(log=lambda *_: None)), 201
    finally:
        _job_lock.release()


@app.post("/api/retrain")
def retrain_now():
    """Same job the scheduler runs: retrains only if the health check says RETRAIN."""
    if not _job_lock.acquire(blocking=False):
        return jsonify({"error": "a monitoring or retraining job is already running"}), 409
    try:
        out = retrain.main(force=False, log=lambda *_: None)
        return jsonify({"status": out["monitoring"]["status"], "retrained": out["retrained"],
                        "action": out.get("action", "none"),
                        "decision": out.get("decision")}), 201
    finally:
        _job_lock.release()


@app.get("/api/benchmark")
def benchmark():
    f = ROOT / "docs" / "benchmark.json"
    return jsonify(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
