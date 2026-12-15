"""
Measures the materialized-view cache used by the dashboard.

For the two dashboard queries (KPI summary and risk segments) it compares
  live    : the original aggregate query over the views (6-way join + GROUP BY)
  cached  : SELECT from the materialized view
using the server-side execution time reported by EXPLAIN ANALYZE (median of N
runs), and it measures the cost of one cache refresh. The result is merged into
docs/benchmark.json under "dashboard_cache" and shown on the dashboard.

Usage:
    python db/benchmark_cache.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import ROOT, connection  # noqa: E402

REPEAT = 25

LIVE_SUMMARY = """
SELECT mr.run_id, mr.algorithm, mr.accuracy, mr.precision_score, mr.recall,
       mr.f1_score, mr.roc_auc, mr.trained_at, mr.decision_threshold, mr.cv_scores,
       (SELECT count(*) FROM customers)                  AS total_customers,
       (SELECT count(*) FROM churn_labels WHERE churned) AS actual_churned,
       count(p.*) AS scored,
       count(*) FILTER (WHERE p.risk_segment = 'High')   AS high_risk,
       round(avg(p.churn_probability)::numeric, 4)       AS avg_probability
FROM model_runs mr LEFT JOIN predictions p ON p.run_id = mr.run_id
WHERE mr.is_active GROUP BY mr.run_id"""

LIVE_SEGMENTS = """
SELECT risk_segment, count(*) AS customers,
       round(avg(churn_probability)::numeric, 4) AS avg_probability,
       round(avg(monthly_charges)::numeric, 2) AS avg_monthly_charges,
       round(avg(CASE WHEN actual_churn THEN 1 ELSE 0 END)::numeric, 4) AS actual_churn_rate
FROM v_latest_predictions GROUP BY risk_segment"""


def exec_ms(cur, sql):
    """Median server-side execution time (ms) of a query, from EXPLAIN ANALYZE."""
    times = []
    for _ in range(REPEAT):
        cur.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + sql)
        times.append(cur.fetchone()[0][0]["Execution Time"])
    return round(statistics.median(times), 3)


def roundtrip_ms(cur, sql):
    """Median client-side time (ms) to execute a query and fetch its rows."""
    times = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        cur.execute(sql)
        cur.fetchall()
        times.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times), 3)


def main():
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT refresh_dashboard_cache(TRUE)")     # start from a fresh cache
        result = {
            "summary_live_ms": exec_ms(cur, LIVE_SUMMARY),
            "summary_cached_ms": exec_ms(cur, "SELECT * FROM mv_dashboard_summary"),
            "segments_live_ms": exec_ms(cur, LIVE_SEGMENTS),
            "segments_cached_ms": exec_ms(cur, "SELECT * FROM mv_segment_stats"),
        }
        result["roundtrip_live_ms"] = round(roundtrip_ms(cur, LIVE_SUMMARY)
                                            + roundtrip_ms(cur, LIVE_SEGMENTS), 3)
        result["roundtrip_cached_ms"] = round(roundtrip_ms(cur, "SELECT * FROM mv_dashboard_summary")
                                              + roundtrip_ms(cur, "SELECT * FROM mv_segment_stats"), 3)
        refresh = []
        for _ in range(10):
            t0 = time.perf_counter()
            cur.execute("SELECT refresh_dashboard_cache(TRUE)")
            refresh.append((time.perf_counter() - t0) * 1000)
        result["refresh_ms"] = round(statistics.median(refresh), 2)
        conn.commit()

    live = result["summary_live_ms"] + result["segments_live_ms"]
    cached = result["summary_cached_ms"] + result["segments_cached_ms"]
    result["dashboard_live_ms"] = round(live, 3)
    result["dashboard_cached_ms"] = round(cached, 3)
    result["speedup"] = round(live / cached, 1) if cached else None
    result["roundtrip_speedup"] = round(result["roundtrip_live_ms"] / result["roundtrip_cached_ms"], 1)
    result["runs"] = REPEAT

    out = ROOT / "docs" / "benchmark.json"
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data["dashboard_cache"] = result
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for k, v in result.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
