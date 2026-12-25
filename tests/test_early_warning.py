"""The live early warning: no peeking at the future, same inputs as in testing, honest checks."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import forecast
from backend.app import create_app
from core import hybrid
from scripts import live_forecast


@pytest.fixture(scope="module")
def obs():
    return hybrid.observations()


def picture(day, share, gn=1):
    return {"date": pd.Timestamp(day), "gn_id": gn, "share": share, "flood_rate": 0.5,
            "flooded_cells": share * 100, "observed_cells": 100}


def test_history_stops_before_the_cut_day():
    looks = pd.DataFrame([picture("2026-12-01", 0.1), picture("2026-12-10", 0.9), picture("2026-12-20", 0.4)])
    looks["date"] = looks["date"].astype("datetime64[ns]")  # as observations() returns it
    asked = pd.DataFrame({"gn_id": [1, 1], "date": pd.to_datetime(["2026-12-13", "2026-12-13"]),
                          "cut": pd.to_datetime(["2026-12-10", "2026-12-11"])})
    known = hybrid.known_before(asked, looks, pd.Series({1: "Kalmunai"}))
    assert known["last_share"].tolist() == [0.1, 0.9]  # the picture of the 10th counts only from the 11th on
    assert known["ds_last_share"].tolist() == [0.1, 0.9]
    assert known["last_age_days"].tolist() == [12, 5]  # 3 days old, raised to the youngest age seen in training


def test_villages_the_radar_cannot_judge_are_left_out(obs):
    typical = obs.groupby("gn_id")["observed_cells"].median()
    assert typical.min() >= 20
    villages = pd.read_csv(hybrid.MODEL_DIR / "village_factors.csv")
    assert set(villages["gn_id"]) <= set(obs["gn_id"])
    # the two dates in 2026 whose scenes came without the usual mask
    assert obs["date"].isin(pd.to_datetime(["2026-01-25", "2026-06-25"])).sum() < 0.01 * len(obs)


def test_chance_grows_with_the_flood_scores():
    bundle = {"class_weights": np.array([0.6, 4.0, 8.0]), "calibration": (1.0, 0.0)}
    dry_to_wet = np.array([[0.98, 0.01, 0.01], [0.6, 0.3, 0.1], [0.1, 0.3, 0.6]])
    chance = hybrid.chances(dry_to_wet, bundle)
    assert (np.diff(chance) > 0).all() and chance.min() > 0 and chance.max() < 1


def test_live_script_forecasts_every_village_from_real_weather(obs):
    """The live path end to end without internet: the saved models on the recorded weather of December 2026."""
    from scripts.train_real_hybrid import daily_weather

    issue = date(2026, 12, 7)
    days = [issue + timedelta(days=n) for n in range(-hybrid.LOOKBACK, live_forecast.DAYS_AHEAD + 1)]
    conditions = {town: w.reindex(pd.to_datetime(days)).set_axis(["rain", "flow", "upstream"], axis=1).set_axis(days)
                  for town, w in daily_weather().items()}
    rows = live_forecast.predict(issue, conditions, obs[obs["date"] <= pd.Timestamp(issue)])
    villages = pd.read_csv(hybrid.MODEL_DIR / "village_factors.csv")["gn_id"]
    assert len(rows) == len(villages) * 4 and set(rows["gn_id"]) == set(villages)
    assert rows["chance"].between(0, 1).all() and set(rows["level"]) <= {0, 1, 2}
    # 10 December 2026 really was a flood day: the villages it warned must be the likelier ones
    truth = obs[obs["date"] == "2026-12-10"].set_index("gn_id")["severity"] > 0
    chance = rows[rows["lead"] == 3].set_index("gn_id")["chance"]
    assert chance[truth[truth].index].median() > 5 * chance[truth[~truth].index].median()


def test_earlier_forecasts_are_scored_against_later_pictures(tmp_path, monkeypatch):
    monkeypatch.setattr(live_forecast, "LIVE", tmp_path)
    said = {1: ["High", "High"], 2: ["Low", "Medium"], 3: ["Low", "Low"]}
    (tmp_path / "forecast_2026-12-20.json").write_text(json.dumps({
        "days": ["2026-12-20", "2026-12-21"],
        "villages": [{"gn_id": gn, "days": [{"level": level} for level in levels]} for gn, levels in said.items()]}))
    looks = pd.DataFrame({"date": pd.to_datetime(["2026-12-21"] * 3), "gn_id": [1, 2, 3], "severity": [1, 0, 2]})
    assert live_forecast.check_past(looks) == [{"issued": "2026-12-20", "day": "2026-12-21", "days_ahead": 1,
                                                "villages": 3, "flooded": 2, "found": 1, "false_alarms": 1}]


def test_site_answers_before_the_first_forecast_and_after(tmp_path, monkeypatch):
    monkeypatch.setattr(forecast, "LIVE", tmp_path)
    client = TestClient(create_app())  # without "with", so no live update starts
    body = client.get("/api/village-forecast").json()
    assert body["forecast"] is None and body["today"] == date.today().isoformat()
    assert {"1_days_ahead", "2_days_ahead", "3_days_ahead", "simple_guess"} <= set(body["test"]["all"])
    for day in ("2026-12-24", "2026-12-25"):
        (tmp_path / f"forecast_{day}.json").write_text(json.dumps({"days": [day]}))
    assert client.get("/api/village-forecast").json()["forecast"] == {"days": ["2026-12-25"]}


def test_a_failed_update_is_reported_and_the_old_forecast_stays(monkeypatch):
    monkeypatch.setattr(forecast, "SCRIPT", forecast.SCRIPT.with_name("no_such_script.py"))
    assert forecast.run_once() is False
    assert forecast.status["updating"] is False and "failed" in forecast.status["problem"]


def test_the_hybrid_was_chosen_on_the_validation_years():
    results = json.loads((hybrid.MODEL_DIR / "metrics.json").read_text())["results"]
    # the stacked model learned on these years, so it is not a fair rival here
    rivals = {name: r["validation_2022_2023"]["csi_flood"] for name, r in results.items() if "stacked" not in name}
    assert max(rivals, key=rivals.get) == "Hybrid: LightGBM + two-branch network"
