from __future__ import annotations

import json

import pandas as pd
import pytest

from core import chirps_forecast


def test_forecast_for_location_marks_archive_stale_and_baseline_failure(
    tmp_path, monkeypatch
):
    forecast_path = tmp_path / "forecast.csv"
    metrics_path = tmp_path / "metrics.json"
    pd.DataFrame(
        [
            {
                "site": "Batticaloa Town",
                "forecast_month": "2026-01",
                "last_observed_month": "2025-12",
                "forecast_rainfall_mm": 221.0,
            }
        ]
    ).to_csv(forecast_path, index=False)
    metrics_path.write_text(
        json.dumps(
            {
                "temporal_holdout": {
                    "model_mae_mm": 84.04,
                    "model_rmse_mm": 122.822,
                    "seasonal_naive_lag12_mae_mm": 77.378,
                    "seasonal_naive_lag12_rmse_mm": 108.91,
                },
                "limitations": ["archived forecast"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(chirps_forecast, "FORECAST_PATH", forecast_path)
    monkeypatch.setattr(chirps_forecast, "METRICS_PATH", metrics_path)

    response = chirps_forecast.forecast_for_location("Batticaloa Town")

    assert response["forecast_rainfall_mm"] == 221.0
    assert response["archive_stale"] is True
    assert response["beats_seasonal_naive_baseline"] is False
    assert "did not outperform" in response["validation_note"]
    assert response["active_flood_model_uses_chirps"] is False


def test_forecast_for_location_rejects_unknown_town(tmp_path, monkeypatch):
    forecast_path = tmp_path / "forecast.csv"
    metrics_path = tmp_path / "metrics.json"
    pd.DataFrame(
        [{"site": "Kinniya", "forecast_month": "2026-01"}]
    ).to_csv(forecast_path, index=False)
    metrics_path.write_text(
        json.dumps({"temporal_holdout": {}, "limitations": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(chirps_forecast, "FORECAST_PATH", forecast_path)
    monkeypatch.setattr(chirps_forecast, "METRICS_PATH", metrics_path)

    with pytest.raises(ValueError, match="Unknown CHIRPS forecast location"):
        chirps_forecast.forecast_for_location("Unknown Town")
