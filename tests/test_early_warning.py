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
    looks = pd.DataFrame([picture("2026-12-01", 0.1), picture("2026-12-10", 0.9), picture("2026-12-20", 0.4),
                          picture("2026-11-01", 0.8, gn=2), picture("2026-12-10", 0.3, gn=2)])
    looks["date"] = looks["date"].astype("datetime64[ns]")  # as observations() returns it
    places = pd.DataFrame({"ds": ["Kalmunai", "Kalmunai"], "latitude": [7.41, 7.42], "longitude": [81.8, 81.8]}, index=[1, 2])
    asked = pd.DataFrame({"gn_id": [1, 1, 1], "date": pd.to_datetime(["2026-12-13"] * 3),
                          "cut": pd.to_datetime(["2026-12-10", "2026-12-11", "2026-10-01"])})
    known = hybrid.known_before(asked, looks, places).round(3)
    assert known["last_share"].tolist() == [0.1, 0.9, 0]  # the picture of the 10th counts only from the 11th on
    assert known["second_last_share"].tolist() == [0, 0.1, 0]
    assert known["highest_in_60_days"].tolist() == [0.1, 0.9, 0]
    assert known["last_age_days"].tolist() == [12, 5, 60]  # 3 days old, raised to the youngest age seen in training
    assert known["days_since_flooded"].tolist() == [12, 5, 2000]
    assert known["ds_last_share"].tolist() == [0.1, 0.6, 0]
    # the neighbour's picture of 1 November is too old to say anything about 13 December
    assert known["neighbours_share"].tolist() == [0, 0.3, 0]
    assert known["region_share"].tolist() == [0.1, 0.6, 0]
    assert known["region_flooded"].tolist() == [1, 1, 0]


def test_villages_the_radar_cannot_judge_are_left_out(obs):
    typical = obs.groupby("gn_id")["observed_cells"].median()
    assert typical.min() >= 20
    villages = pd.read_csv(hybrid.MODEL_DIR / "village_factors.csv")
    assert set(villages["gn_id"]) <= set(obs["gn_id"])
    # the two dates in 2026 whose scenes came without the usual mask
    assert obs["date"].isin(pd.to_datetime(["2026-01-25", "2026-06-25"])).sum() < 0.01 * len(obs)


def test_a_list_of_new_pictures_without_any_picture_changes_nothing(obs, tmp_path, monkeypatch):
    monkeypatch.setattr(hybrid, "PASSES_CSV", tmp_path / "satellite_passes.csv")
    hybrid.PASSES_CSV.write_text("date,gn_id,observed_cells,flooded_cells,scenes\n")
    alone = hybrid.observations()
    assert alone.dtypes.equals(obs.dtypes) and alone["share"].dtype == float
    assert alone["date"].max() == pd.read_csv(hybrid.RECORD_CSV, parse_dates=["date"])["date"].max()


def test_a_village_gets_a_level_only_from_the_warning_line_on():
    p = np.array([[0.76, 0.04, 0.2], [0.74, 0.16, 0.1], [0.74, 0.1, 0.16], [0.1, 0.3, 0.6]])
    assert hybrid.levels(p).tolist() == [0, 1, 2, 2]


def test_weather_totals_end_on_the_last_day():
    raw = np.zeros((1, hybrid.LOOKBACK, 3))
    raw[0, -1] = [50, 200, 900]  # yesterday
    raw[0, -8] = [30, 300, 999]  # eight days ago
    totals = dict(zip(hybrid.WEATHER, hybrid.weather_totals(raw)[0], strict=True))
    assert (totals["rain_1_days"], totals["rain_7_days"], totals["rain_10_days"], totals["rain_30_days"]) == (50, 50, 80, 80)
    assert (totals["wettest_of_7_days"], totals["river"], totals["mahaweli_peak"]) == (50, 200, 900)
    assert totals["wet_ground"] == pytest.approx(50 + 30 * 0.9 ** 7)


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
    assert ((rows["status"] > 0) == (rows["level"] > 0)).all() and (rows["chance"][rows["status"] == 2] >= 0.5).all()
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
    (tmp_path / "forecast_2026-12-25.json").write_text(json.dumps({"counts": [{"day": "2026-12-25", "High": 12}]}))
    assert client.get("/api/village-forecast").json()["forecast"] is None  # the old format would read as "no flooding"
    for day in ("2026-12-29", "2026-12-30"):
        (tmp_path / f"forecast_{day}.json").write_text(json.dumps({"counts": [{"day": day, "expected": 3}], "weather": {}}))
    assert client.get("/api/village-forecast").json()["forecast"]["counts"][0]["day"] == "2026-12-30"


def test_a_failed_update_is_reported_and_the_old_forecast_stays(monkeypatch):
    monkeypatch.setattr(forecast, "SCRIPT", forecast.SCRIPT.with_name("no_such_script.py"))
    monkeypatch.setattr(forecast, "status", {"updating": False, "problem": None})
    assert forecast.run_once() is False
    assert forecast.status["updating"] is False and "failed" in forecast.status["problem"]


def test_a_stuck_update_is_stopped(tmp_path, monkeypatch):
    (tmp_path / "stuck.py").write_text("import time; time.sleep(60)")
    monkeypatch.setattr(forecast, "SCRIPT", tmp_path / "stuck.py")
    monkeypatch.setattr(forecast, "STUCK", 0.5)
    monkeypatch.setattr(forecast, "status", {"updating": False, "problem": None})
    assert forecast.run_once() is False
    assert forecast.status["updating"] is False and "failed" in forecast.status["problem"]


def test_the_hybrid_was_chosen_on_the_years_before_the_test():
    results = json.loads((hybrid.MODEL_DIR / "metrics.json").read_text())["results"]
    rivals = {name: r["chosen_on_2019_2023"]["flood_pr_auc"] for name, r in results.items()}
    assert max(rivals, key=rivals.get) == "Hybrid: LightGBM + two-branch network"


def test_only_days_with_an_archived_rain_forecast_are_tested():
    # the network gives an answer even when the rain is missing, so such days must be left out before scoring
    tested = json.loads((hybrid.MODEL_DIR / "metrics.json").read_text())["forecast_test"]
    archived = pd.read_csv(hybrid.PROJECT_ROOT / "data" / "daily" / "openmeteo_rain_forecasts.csv", parse_dates=["date"])
    assert pd.Timestamp(tested["from"]) - pd.Timedelta(days=3) >= archived["date"].min()
