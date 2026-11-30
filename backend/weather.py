"""Open-Meteo current-conditions helper (rainfall + river discharge).

Open-Meteo needs no API key. Its rainfall comes from weather models (forecast
and recent model analysis), not rain gauges, and river discharge is GloFAS model
output. Values are for context only - they are NOT official flood warnings.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Any

import httpx

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"


class WeatherError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _town_coords(location: str) -> tuple[float, float, str]:
    from core import risk_index as risk

    config = risk.load_config()
    towns = config.get("towns", {})
    if location not in towns:
        raise WeatherError(
            400,
            f"Unknown location {location!r}. Valid: {', '.join(towns)}",
        )
    cfg = towns[location]
    return float(cfg["latitude"]), float(cfg["longitude"]), str(cfg["district"])


def _classify_scenario(rainfall_7d: float) -> str:
    """Map an observed 7-day rainfall total to the nearest scenario."""
    from core import risk_index as risk

    refs = risk.load_config().get("scenario_percentiles_reference", {})
    p50 = float(refs.get("p50", 69.1))
    p75 = float(refs.get("p75", 113.3))
    p90 = float(refs.get("p90", 159.79))
    p99 = float(refs.get("p99", 241.411))
    if rainfall_7d >= p99:
        return "Extreme"
    if rainfall_7d >= p90:
        return "Heavy"
    if rainfall_7d >= p75:
        return "Moderate"
    return "Normal"


def _rolling_daily_rainfall(daily: dict[str, Any], current_time: str) -> tuple[float, float]:
    dates = daily.get("time")
    amounts = daily.get("precipitation_sum")
    if not isinstance(dates, list) or not isinstance(amounts, list) or len(dates) != len(amounts):
        raise WeatherError(502, "Open-Meteo returned incomplete daily rainfall history.")

    try:
        current_day = datetime.fromisoformat(current_time).date()
        parsed_dates = [date.fromisoformat(str(value)) for value in dates]
    except (TypeError, ValueError) as exc:
        raise WeatherError(502, "Open-Meteo returned invalid rainfall dates.") from exc

    totals: dict[date, float] = {}
    for day, amount in zip(parsed_dates, amounts, strict=True):
        if amount is None:
            continue
        try:
            value = float(amount)
        except (TypeError, ValueError) as exc:
            raise WeatherError(502, "Open-Meteo returned invalid daily rainfall.") from exc
        if not math.isfinite(value) or value < 0:
            raise WeatherError(502, "Open-Meteo returned invalid daily rainfall.")
        totals[day] = value

    def total_for(days: int) -> float:
        start_day = current_day - timedelta(days=days - 1)
        requested_days = [start_day + timedelta(days=index) for index in range(days)]
        missing = [day.isoformat() for day in requested_days if day not in totals]
        if missing:
            raise WeatherError(
                502,
                f"Open-Meteo is missing daily rainfall for {len(missing)} day(s).",
            )
        return sum(totals[day] for day in requested_days)

    return total_for(7), total_for(30)


def fetch_current_conditions(location: str) -> dict[str, Any]:
    lat, lon, district = _town_coords(location)

    # --- current weather (rainfall) -------------------------------------
    try:
        w_resp = httpx.get(
            WEATHER_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "precipitation,temperature_2m,wind_speed_10m",
                "daily": "precipitation_sum",
                "past_days": 30,
                "timezone": "auto",
            },
            timeout=10.0,
        )
        w_resp.raise_for_status()
        w_data = w_resp.json()
    except httpx.TimeoutException as exc:
        raise WeatherError(504, "Timed out while contacting Open-Meteo (weather).") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise WeatherError(502, "Open-Meteo weather request failed.") from exc

    if not isinstance(w_data, dict):
        raise WeatherError(502, "Open-Meteo returned an invalid weather response.")

    current = w_data.get("current") or {}
    rainfall = current.get("precipitation")
    if rainfall is None:
        raise WeatherError(502, "Open-Meteo did not return current rainfall.")
    try:
        rainfall = float(rainfall)
    except (TypeError, ValueError) as exc:
        raise WeatherError(502, "Open-Meteo returned invalid rainfall data.") from exc
    if not math.isfinite(rainfall) or rainfall < 0:
        raise WeatherError(502, "Open-Meteo returned invalid rainfall data.")

    # Rolling 7-day and 30-day totals for the current date in the API timezone.
    daily = w_data.get("daily") or {}
    current_time = current.get("time")
    if not isinstance(current_time, str):
        raise WeatherError(502, "Open-Meteo did not return the current local date.")
    rainfall_7d, rainfall_30d = _rolling_daily_rainfall(daily, current_time)

    current_scenario = _classify_scenario(rainfall_7d)

    # --- river discharge (GloFAS) ---------------------------------------
    discharge = None
    try:
        f_resp = httpx.get(
            FLOOD_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "river_discharge",
            },
            timeout=10.0,
        )
        f_resp.raise_for_status()
        f_data = f_resp.json()
        daily_f = f_data.get("daily") or {}
        series_f = daily_f.get("river_discharge") or []
        if series_f:
            discharge = float(series_f[0])
            if not math.isfinite(discharge) or discharge < 0:
                discharge = None
    except (httpx.HTTPError, ValueError, TypeError):
        discharge = None  # discharge is optional; rainfall still useful

    return {
        "location": location,
        "district": district,
        "latitude": lat,
        "longitude": lon,
        "observation_time_local": current_time,
        "current_rainfall_mm": rainfall,
        "rainfall_7d_mm": rainfall_7d,
        "rainfall_30d_mm": rainfall_30d,
        "monthly_rainfall_note": (
            "Rolling 30-day total used as a proxy for the synthetic model's "
            "calendar-month rainfall feature."
        ),
        "current_scenario": current_scenario,
        "river_discharge_m3s": discharge,
        "source": "Open-Meteo (weather + GloFAS flood forecast)",
        "note": (
            "Rainfall is a weather-model estimate, not a rain-gauge reading. "
            "The 7-day total is classified against the scenario "
            "rainfall thresholds (p50/p75/p90/p99) for context only. "
            "Forecast, not an official flood warning. Not an emergency feed."
        ),
        "placeholder": False,
    }
