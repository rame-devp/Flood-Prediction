from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest

from backend import weather


def test_rolling_daily_rainfall_uses_exact_7_and_30_day_windows():
    current_day = date(2026, 10, 17)
    dates = [
        (current_day - timedelta(days=29 - index)).isoformat()
        for index in range(30)
    ]
    daily = {"time": dates, "precipitation_sum": [float(index + 1) for index in range(30)]}

    total_7d, total_30d = weather._rolling_daily_rainfall(
        daily, f"{current_day.isoformat()}T12:00"
    )

    assert total_7d == sum(range(24, 31))
    assert total_30d == sum(range(1, 31))


def test_rolling_daily_rainfall_rejects_missing_observation():
    current_day = date(2026, 10, 17)
    dates = [
        (current_day - timedelta(days=29 - index)).isoformat()
        for index in range(30)
    ]
    dates.remove((current_day - timedelta(days=2)).isoformat())

    with pytest.raises(weather.WeatherError, match="missing daily rainfall"):
        weather._rolling_daily_rainfall(
            {"time": dates, "precipitation_sum": [1.0] * len(dates)},
            f"{current_day.isoformat()}T12:00",
        )


def test_fetch_current_conditions_reports_zero_current_rain_and_rolling_sums(monkeypatch):
    current_day = date.today()
    dates = [
        (current_day - timedelta(days=29 - index)).isoformat()
        for index in range(30)
    ]
    weather_response: dict[str, Any] = {
        "current": {
            "time": f"{current_day.isoformat()}T12:00",
            "precipitation": 0,
            "temperature_2m": 28,
            "wind_speed_10m": 12,
        },
        "daily": {"time": dates, "precipitation_sum": [1.0] * 30},
    }
    responses = iter((weather_response, {"daily": {"river_discharge": [2.0]}}))

    class MockResponse:
        def __init__(self, body):
            self.body = body

        def raise_for_status(self):
            return None

        def json(self):
            return self.body

    calls = []

    def mock_get(url, **kwargs):
        calls.append((url, kwargs))
        return MockResponse(next(responses))

    monkeypatch.setattr(weather.httpx, "get", mock_get)
    result = weather.fetch_current_conditions("Batticaloa Town")

    assert result["current_rainfall_mm"] == 0.0
    assert result["rainfall_7d_mm"] == 7.0
    assert result["rainfall_30d_mm"] == 30.0
    assert "proxy" in result["monthly_rainfall_note"]
    assert calls[0][1]["params"]["past_days"] == 30
