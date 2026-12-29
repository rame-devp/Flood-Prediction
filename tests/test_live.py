"""The live system: rain pictures read right, rain that starts is noticed, alerts say what is new and nothing twice."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import alerts, forecast
from backend.app import create_app
from core import hybrid, rain
from scripts import live_forecast


@pytest.fixture
def live_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(rain, "FOLDER", tmp_path / "rain")
    monkeypatch.setattr(alerts, "FILE", tmp_path / "alerts.json")
    monkeypatch.setattr(alerts, "SETTINGS", tmp_path / ".env")
    monkeypatch.setattr(forecast, "LIVE", tmp_path)
    rain.FOLDER.mkdir()
    forecast._sky.cache_clear()
    return tmp_path


def picture(taken: str, mm: float = 0, missing: bool = False) -> None:
    east = np.full(rain.SHAPE, -9990 if missing else round(mm * 10), dtype="int16")
    np.save(rain.FOLDER / f"{taken}.npy", east)


# ------------------------------------------------------------------ rain
def test_the_picture_joined_from_most_satellites_is_used(monkeypatch):
    name = "BLEND/x/RRQPE-INST-GLB-{}_v1r1_blend_s202612290230000_e2_c3.nc"
    page = "".join(f"<Key>{name.format(n)}</Key>" for n in (5, 3, 4))
    monkeypatch.setattr(httpx, "get", lambda *a, **k: SimpleNamespace(text=page, raise_for_status=lambda: None))
    assert rain.listed(datetime(2026, 12, 29, 2)) == {"202612290230": name.format(5)}


def test_the_newest_picture_that_shows_the_east_is_taken(live_folder, monkeypatch):
    picture("202612290230")
    asked = []
    monkeypatch.setattr(rain, "listed", lambda hour: {"202612290230": "a", "202612290240": "b", "202612290250": "c"})
    monkeypatch.setattr(rain, "fetch", lambda taken, key: asked.append(taken) or key == "b")
    assert rain.newest() is True and asked == ["202612290250", "202612290240"]
    picture("202612290250")
    assert rain.newest() is False and len(asked) == 2  # nothing newer, nothing downloaded


def test_a_picture_that_misses_one_town_still_shows_the_others(live_folder):
    picture(f"{datetime.now(timezone.utc):%Y%m%d%H%M}", mm=4)
    path = next(rain.FOLDER.glob("*.npy"))
    east = np.load(path)
    east[:26] = -9990  # north of 8.5 N: all villages of Trincomalee Town
    np.save(path, east)
    towns = TestClient(create_app()).get("/api/live").json()["rain"]["towns"]
    assert "Trincomalee Town" not in towns and towns["Batticaloa Town"]["now"] == 4


def test_rain_is_read_at_the_right_place_and_time(live_folder):
    east = np.zeros(rain.SHAPE, dtype="int16")
    east[64, 55] = 125  # 9.0 - 64 x 0.02 = 7.72 N, 80.6 + 55 x 0.02 = 81.70 E: Batticaloa, in tenths of a mm
    np.save(rain.FOLDER / "202612282200.npy", east)
    picture("202612282300", missing=True)
    places = pd.DataFrame({"latitude": [7.7201, 8.58], "longitude": [81.6995, 81.25], "town": ["Batticaloa", "Trinco"]}, index=[7, 8])
    rates = rain.rates(places)
    assert rates.index[0] == pd.Timestamp("2026-12-29 03:30")  # 22:00 UTC is 03:30 the next morning in Sri Lanka
    assert rates.iloc[0].tolist() == [12.5, 0] and rates.iloc[1].isna().all()
    assert rain.rates(places, since=datetime(2027, 1, 1)).empty and rain.hourly(places).iloc[0].tolist() == [12.5, 0]


def test_measured_rain_joins_the_models_rain_on_the_models_scale():
    hours = pd.date_range("2026-12-28", periods=4, freq="h")
    model = pd.DataFrame({"A": [2.0, 0, 4, 9], "B": [0.0, 2, 0, 9]}, index=hours)
    seen = pd.DataFrame({"A": [0.0, 0, 10, np.nan], "B": [0.0, 6, 0, np.nan]}, index=hours)  # twice the model's 8 mm
    joined = live_forecast.join_measured(model, seen)
    assert joined["A"].tolist() == [1, 0, 4.5, 9] and joined["B"].tolist() == [0, 2.5, 0, 9]  # the last hour is still to come
    assert live_forecast.join_measured(model, seen.iloc[:0]).equals(model)  # no pictures at all


@pytest.mark.parametrize("hours_ago,begins", [
    ({0: 5}, True), ({0: 5, 1: 5}, False), ({0: 5, 7: 5}, True), ({0: 0.4}, False), ({2: 5}, False)])
def test_rain_starts_once_after_six_dry_hours(live_folder, hours_ago, begins):
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    for ago in range(9):
        picture(f"{now - timedelta(hours=ago):%Y%m%d%H%M}", hours_ago.get(ago, 0))
    sky = forecast.rain_now()
    assert sky["started"] == (["Ampara", "Batticaloa", "Trincomalee"] if begins else [])
    assert all(d["raining"] == (hours_ago.get(0, 0) >= 1) for d in sky["districts"])


def test_forecasts_come_faster_in_rain_and_at_once_when_it_starts(live_folder, monkeypatch):
    assert forecast.pause() == 3 * 3600
    picture(f"{datetime.now(timezone.utc):%Y%m%d%H%M}", 5)
    assert forecast.pause() == 30 * 60
    monkeypatch.setattr(forecast, "rain_started", {"Ampara"})
    assert forecast.pause() == 0
    monkeypatch.setitem(forecast.status, "problem", "no internet")
    assert forecast.pause() == 5 * 60


def test_an_old_picture_says_nothing_about_now(live_folder):
    assert forecast.rain_now() is None
    picture(f"{datetime.now(timezone.utc) - timedelta(hours=3):%Y%m%d%H%M}", 20)
    assert forecast.rain_now() is None


# ------------------------------------------------------------------ alerts
def made(*villages) -> dict:
    """A forecast of four days, today first. villages: (gn_id, name, district, the four statuses)."""
    days = [str(date.today() + timedelta(days=n)) for n in range(4)]
    return {"issued_at": datetime.now().astimezone().isoformat(timespec="minutes"), "days": days, "weather": {},
            "counts": [{"day": d, "expected": 0, "alert": 0} for d in days],
            "villages": [{"gn_id": gn, "name": name, "ds_division": "Koralai Pattu", "district": district,
                          "days": [{"status": s, "chance": 0.9 - gn / 100} for s in statuses]}
                         for gn, name, district, statuses in villages]}


DRY = ["none"] * 4
SOON = ["none", "expected", "expected", "none"]


def test_an_alert_names_the_villages_once(live_folder):
    first = made((1, "Kiran West", "Batticaloa", SOON), (2, "Eravur 4", "Batticaloa", SOON), (3, "Addalaichenai", "Ampara", DRY))
    (alert,) = alerts.check(first, [])
    assert alert["title"] == "Flooding expected in 2 villages of Batticaloa district"
    assert alert["text"] == "The AI expects flooding tomorrow in Kiran West, Eravur 4."
    assert alerts.check(first, []) == []  # nothing new, so nobody is told again
    grown = made((1, "Kiran West", "Batticaloa", SOON), (2, "Eravur 4", "Batticaloa", SOON), (3, "Addalaichenai", "Ampara", SOON))
    assert [a["district"] for a in alerts.check(grown, [])] == ["Ampara"]
    assert [a["district"] for a in alerts.recent()] == ["Ampara", "Batticaloa"]


def test_rain_that_starts_is_answered_by_the_ai(live_folder):
    (dry,) = alerts.check(made((1, "Kiran West", "Batticaloa", DRY)), ["Batticaloa"])
    assert dry["title"] == "Rain has started in Batticaloa district" and "expects no flooding" in dry["text"]
    (nameless,) = alerts.check(made((9, "Unnamed GN (LK5109021)", "Batticaloa", SOON)), [])
    assert "tomorrow in an unnamed village in Koralai Pattu." in nameless["text"]
    (near,) = alerts.check(made((1, "Kiran West", "Batticaloa", ["none", "alert", "none", "none"])), ["Batticaloa"])
    assert "1 village on flood alert" in near["text"]
    (wet,) = alerts.check(made((1, "Kiran West", "Batticaloa", SOON)), ["Batticaloa"])
    assert wet["kind"] == "flood" and wet["text"].startswith("Rain has started. The AI expects flooding tomorrow in Kiran West")
    assert not {"may", "might", "could"} & set(f"{dry} {wet}".lower().split())


def test_phones_get_the_alert_and_the_token_stays_secret(live_folder, monkeypatch, capsys):
    posted = []
    seen_by_bot = [{"my_chat_member": {"chat": {"id": -100123, "type": "channel", "title": "Flood alerts"}}}, {"message": {}}]

    def post(url, json, timeout):
        posted.append((url, json))
        return SimpleNamespace(is_success=True, json=lambda: {"result": seen_by_bot})

    monkeypatch.setattr(httpx, "post", post)
    assert "TELEGRAM_BOT_TOKEN" in alerts.set_up() and alerts.SETTINGS.exists()  # it makes the file to fill in
    assert alerts.phones_connected() is False and not posted
    alerts.SETTINGS.write_text('# our channel\nTELEGRAM_BOT_TOKEN="123:SECRET"\n')
    assert alerts.phones_connected() is False and "-100123   (Flood alerts)" in alerts.set_up()
    alerts.SETTINGS.write_text('TELEGRAM_BOT_TOKEN="123:SECRET"\nTELEGRAM_CHAT=@floodguard_test\n')
    posted.clear()
    alerts.check(made((1, "Kiran West", "Batticaloa", SOON)), [])
    url, message = posted[0]
    assert url == "https://api.telegram.org/bot123:SECRET/sendMessage" and message["chat_id"] == "@floodguard_test"
    assert "Kiran West" in message["text"] and "Not an official warning" in message["text"] and "117" in message["text"]

    def broken(url, **_):
        raise httpx.ConnectError(f"cannot reach {url}")

    monkeypatch.setattr(httpx, "post", broken)
    alerts.check(made((2, "Eravur 4", "Batticaloa", SOON)), [])
    assert "SECRET" not in capsys.readouterr().out + json.dumps(alerts.recent())


# ------------------------------------------------------------------ what the page asks for
def test_live_answer_with_and_without_rain_pictures(live_folder):
    client = TestClient(create_app())  # without "with", so no live update starts
    body = client.get("/api/live").json()
    assert (body["rain"], body["alerts"], body["forecast_made"], body["phones_connected"]) == (None, [], None, False)
    picture(f"{datetime.now(timezone.utc):%Y%m%d%H%M}", 12)
    assert client.get("/api/live").json()["rain"]["towns"]["Kinniya"] == {"now": 12, "today": 12}


def test_every_forecast_village_has_the_land_side_of_the_13_factors():
    client = TestClient(create_app())
    villages = pd.read_csv(hybrid.MODEL_DIR / "village_factors.csv", index_col="gn_id")
    land = {gn: forecast.land_factors(gn) for gn in villages.index}
    assert all({"elevation_m", "distance_to_river_m", "ndvi", "land_cover", "soil"} <= set(found) for found in land.values())
    assert client.get(f"/api/village-factors/{villages.index[0]}").json() == land[villages.index[0]]
    assert client.get("/api/village-factors/999999").status_code == 404
