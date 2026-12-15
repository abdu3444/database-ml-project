"""
Scheduled retraining job (monitor -> decide -> retrain -> champion/challenger).

  1. ml/monitor.py checks the active model and logs the result in model_monitoring.
  2. If the status is RETRAIN (or --force is given) all candidate models are
     retrained on the CURRENT labelled data, pulled from PostgreSQL again.
  3. The new best model (challenger) replaces the active one (champion) only if
     its F1 on the same hold-out split is at least as good; otherwise the champion
     stays active. Either way, every run is stored in model_runs.
  4. The decision is written back to the monitoring row (action, new_run_id).

Run it on a schedule, e.g. every night at 03:00 with Windows Task Scheduler:
    schtasks /Create /SC DAILY /ST 03:00 /TN ChurnRetrain ^
      /TR "\"<project>\\.venv\\Scripts\\python.exe\" \"<project>\\ml\\retrain.py\""
or with cron on Linux:
    0 3 * * *  cd /path/to/project && .venv/bin/python ml/retrain.py

Usage:
    python ml/retrain.py            # retrain only if monitoring says so
    python ml/retrain.py --force    # retrain now (manual trigger)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.db import connection  # noqa: E402
from ml import monitor, train  # noqa: E402


def main(force=False, log=print):
    result = monitor.check(log=log)
    if result["status"] != "RETRAIN" and not force:
        log("model is healthy - no retraining needed")
        return {"monitoring": result, "retrained": False}

    reason = "manual" if force and result["status"] != "RETRAIN" else "monitoring"
    log(f"retraining ({reason}) ...")
    decision = train.run_training(reason=reason, promote="if_better", log=log)
    action = "retrained" if decision["promoted"] else "kept_champion"
    with connection() as conn, conn.cursor() as cur:
        cur.execute("UPDATE model_monitoring SET action=%s, new_run_id=%s WHERE check_id=%s",
                    (action, decision["challenger_run_id"], result["check_id"]))
    log(f"done: {action} (challenger run #{decision['challenger_run_id']})")
    return {"monitoring": result, "retrained": True, "decision": decision, "action": action}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--force", action="store_true", help="retrain even if the model is healthy")
    main(force=ap.parse_args().force)
