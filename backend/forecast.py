"""Keeps the live village forecast fresh for as long as the site is running.

start() runs scripts/live_forecast.py at once and then every 3 hours, as a separate
program so the website never waits for it. Without internet the last saved
forecast stays on the site, with the time it was made, and it tries again in 5 minutes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

from core.data import PROJECT_ROOT
from core.hybrid import LIVE, MODEL_DIR

SCRIPT = PROJECT_ROOT / "scripts" / "live_forecast.py"
REFRESH, RETRY = 3 * 3600, 5 * 60  # seconds
status = {"updating": False, "problem": None}


def run_once() -> bool:
    status["updating"] = True
    run = subprocess.run([sys.executable, str(SCRIPT)], cwd=PROJECT_ROOT, capture_output=True,
                         text=True, errors="replace")
    ok = run.returncode == 0
    lines = (run.stdout if ok else run.stderr).strip().splitlines()
    print("Live forecast:", lines[-1] if lines else f"stopped with code {run.returncode}", flush=True)
    status.update(updating=False, problem=None if ok else "The last update failed. Trying again in 5 minutes.")
    return ok


def _keep_fresh() -> None:
    due = 0.0
    while True:
        if time.time() >= due:  # clock time, so a laptop that was asleep catches up
            due = time.time() + (REFRESH if run_once() else RETRY)
        time.sleep(20)


def start() -> None:
    threading.Thread(target=_keep_fresh, daemon=True).start()


def latest() -> dict | None:
    """The newest saved forecast, or None before the first one is ready."""
    saved = sorted(LIVE.glob("forecast_*.json"))
    found = json.loads(saved[-1].read_text(encoding="utf-8")) if saved else None
    # files made before 27 December 2026 do not count "expected" villages; the site would read that as "no flooding"
    return found if found and "expected" in found["counts"][0] else None


def _metrics() -> dict:
    return json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))


def test_scores() -> dict:
    """How the same model did on 2024 onward, using only what was known 1-3 days ahead."""
    return _metrics()["forecast_test"]


def test_details() -> dict:
    """Everything the methodology page says about the early-warning model."""
    m = _metrics()
    keep = ("flood_pr_auc", "csi_flood", "auc_ovr_macro", "f1_macro")
    return {"rows": m["rows"], "test": m["forecast_test"],
            "models": [{"model": name, "chosen_on": r["chosen_on_2019_2023"]["flood_pr_auc"],
                        **{k: r["test_2024_on"][k] for k in keep}} for name, r in m["results"].items()],
            "importance": [{"input": k, "skill_lost": v} for k, v in m["hybrid_permutation_importance"].items()]}
