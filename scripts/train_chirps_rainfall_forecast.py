"""Train and backtest a one-month CHIRPS rainfall forecaster for six Eastern towns.

Real (non-synthetic) data: CHIRPS v2.0 monthly rainfall sampled at the six
town pixels in risk_config.yaml, for every monthly raster in
data/chc/chirps-monthly/. The script also writes the sampled series to
data/chc/eastern_sri_lanka_chirps_monthly_<start>_<end>.csv, which the
temporal deep-learning script reuses.

Run with --overwrite to replace previous outputs (they are moved to an
archive folder first, never deleted).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import risk_index
from scripts.train_chirps_exploratory import RASTER_DIR, sample_monthly_raster


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "chirps_rainfall_forecast"
LAG_COUNT = 12
TEST_START = pd.Period("2023-01", freq="M")
RANDOM_STATE = 42


def nash_sutcliffe(observed, simulated) -> float:
    """Nash-Sutcliffe Efficiency: 1 is perfect, 0 equals predicting the mean."""
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    denominator = np.sum((observed - observed.mean()) ** 2)
    if denominator == 0:
        return float("nan")
    return float(1.0 - np.sum((observed - simulated) ** 2) / denominator)


def build_supervised(
    monthly: pd.DataFrame, lag_count: int = LAG_COUNT
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    required = {"site", "month", "rainfall_mm"}
    missing = sorted(required.difference(monthly.columns))
    if missing:
        raise ValueError(f"Monthly series is missing columns: {missing}")
    if lag_count < 1:
        raise ValueError("lag_count must be positive.")

    features: list[dict[str, float | str]] = []
    targets: list[float] = []
    metadata: list[dict[str, object]] = []

    for site, group in monthly.groupby("site", sort=True):
        ordered = group.sort_values("month")
        periods = pd.PeriodIndex(ordered["month"], freq="M")
        values = pd.to_numeric(ordered["rainfall_mm"], errors="coerce").to_numpy()
        for index in range(lag_count, len(ordered)):
            history = values[index - lag_count : index]
            target = values[index]
            if not np.isfinite(history).all() or not np.isfinite(target):
                continue
            target_period = periods[index]
            angle = 2.0 * np.pi * (target_period.month - 1) / 12.0
            feature_row: dict[str, float | str] = {
                f"lag_{lag:02d}_mm": float(history[-lag])
                for lag in range(1, lag_count + 1)
            }
            feature_row["target_month_sin"] = float(np.sin(angle))
            feature_row["target_month_cos"] = float(np.cos(angle))
            feature_row["site"] = str(site)
            features.append(feature_row)
            targets.append(float(target))
            metadata.append({"site": str(site), "target_month": str(target_period)})

    if not features:
        raise ValueError("No complete lagged CHIRPS sequences are available.")
    X = pd.get_dummies(pd.DataFrame(features), columns=["site"], dtype=float)
    y = pd.Series(targets, name="rainfall_mm", dtype=float)
    info = pd.DataFrame(metadata)
    return X, y, info


def sample_town_monthly_series(raster_dir: Path = RASTER_DIR) -> pd.DataFrame:
    towns = risk_index.load_config()["towns"]
    sites = pd.DataFrame(
        [
            {
                "site": name,
                "latitude": float(config["latitude"]),
                "longitude": float(config["longitude"]),
            }
            for name, config in towns.items()
        ]
    )
    monthly_rows: list[dict[str, object]] = []
    for raster_path in sorted(raster_dir.glob("chirps-v2.0.*.tif.gz")):
        name = raster_path.name
        date_token = name.removeprefix("chirps-v2.0.").removesuffix(".tif.gz")
        try:
            period = pd.Period(date_token.replace(".", "-"), freq="M")
        except ValueError as exc:
            raise ValueError(f"Unrecognized CHIRPS monthly filename: {name}") from exc
        values = sample_monthly_raster(raster_path, sites)
        for row, value in zip(sites.to_dict("records"), values, strict=True):
            monthly_rows.append(
                {
                    "site": row["site"],
                    "month": period,
                    "rainfall_mm": float(value) if np.isfinite(value) else np.nan,
                }
            )
        print(f"Sampled {len(sites)} town pixels from {name}", flush=True)

    if not monthly_rows:
        raise FileNotFoundError(f"No CHIRPS monthly rasters found in {raster_dir}")
    result = pd.DataFrame(monthly_rows)
    result = result.dropna(subset=["rainfall_mm"]).sort_values(["site", "month"])
    if result.empty:
        raise ValueError("All town/month CHIRPS samples were NoData.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and temporally backtest CHIRPS next-month rainfall forecasts."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"New output directory; refuses to overwrite (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Archive the existing output directory and retrain.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing forecast outputs: {output_dir} "
                "(pass --overwrite to archive them and retrain)"
            )
        old = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        archive = output_dir.with_name(
            f"{output_dir.name}_archive_through_{old.get('forecast_data_through', 'unknown')}"
        )
        output_dir.rename(archive)
        print(f"Archived previous outputs to {archive}")

    monthly = sample_town_monthly_series()
    X, y, metadata = build_supervised(monthly)
    periods = pd.PeriodIndex(metadata["target_month"], freq="M")
    train_mask = periods < TEST_START
    test_mask = periods >= TEST_START
    if not train_mask.any() or not test_mask.any():
        raise ValueError(
            f"Need train and test samples around temporal cutoff {TEST_START}."
        )

    X_train = X.loc[train_mask].copy()
    X_test = X.loc[test_mask].copy()
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)
    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predicted = np.maximum(model.predict(X_test), 0.0)
    baseline = X_test["lag_12_mm"].to_numpy()
    metrics = {
        "train_start": str(min(pd.PeriodIndex(metadata.loc[train_mask, "target_month"], freq="M"))),
        "train_end": str(max(pd.PeriodIndex(metadata.loc[train_mask, "target_month"], freq="M"))),
        "test_start": str(min(periods[test_mask])),
        "test_end": str(max(periods[test_mask])),
        "model_mae_mm": round(float(mean_absolute_error(y_test, predicted)), 3),
        "model_rmse_mm": round(
            float(np.sqrt(mean_squared_error(y_test, predicted))), 3
        ),
        "seasonal_naive_lag12_mae_mm": round(
            float(mean_absolute_error(y_test, baseline)), 3
        ),
        "seasonal_naive_lag12_rmse_mm": round(
            float(np.sqrt(mean_squared_error(y_test, baseline))), 3
        ),
        "model_nse": round(nash_sutcliffe(y_test.to_numpy(), predicted), 3),
        "seasonal_naive_lag12_nse": round(nash_sutcliffe(y_test.to_numpy(), baseline), 3),
        "training_samples": int(train_mask.sum()),
        "test_samples": int(test_mask.sum()),
    }
    test_predictions = metadata.loc[test_mask].copy()
    test_predictions["actual_rainfall_mm"] = y_test.to_numpy()
    test_predictions["predicted_rainfall_mm"] = predicted
    test_predictions["seasonal_naive_lag12_mm"] = baseline
    test_predictions["absolute_error_mm"] = np.abs(
        test_predictions["actual_rainfall_mm"]
        - test_predictions["predicted_rainfall_mm"]
    )

    all_sites = sorted(monthly["site"].unique())
    latest_period = pd.PeriodIndex(monthly["month"], freq="M").max()
    forecast_rows: list[dict[str, object]] = []
    for site in all_sites:
        site_series = monthly[monthly["site"] == site].sort_values("month")
        site_series = site_series.set_index(
            pd.PeriodIndex(site_series["month"], freq="M")
        )
        expected_history = pd.period_range(
            end=latest_period, periods=LAG_COUNT, freq="M"
        )
        if not expected_history.isin(site_series.index).all():
            continue
        history = site_series.loc[expected_history, "rainfall_mm"].to_numpy(
            dtype=float
        )
        target_period = latest_period + 1
        angle = 2.0 * np.pi * (target_period.month - 1) / 12.0
        row: dict[str, float] = {
            f"lag_{lag:02d}_mm": float(history[-lag])
            for lag in range(1, LAG_COUNT + 1)
        }
        row["target_month_sin"] = float(np.sin(angle))
        row["target_month_cos"] = float(np.cos(angle))
        for candidate in all_sites:
            row[f"site_{candidate}"] = float(candidate == site)
        forecast_rows.append(
            {
                "site": site,
                "forecast_month": str(target_period),
                "last_observed_month": str(latest_period),
                "forecast_rainfall_mm": float(
                    max(
                        0.0,
                        model.predict(
                            pd.DataFrame([row]).reindex(
                                columns=X_train.columns, fill_value=0.0
                            )
                        )[0],
                    )
                ),
            }
        )
    if not forecast_rows:
        raise ValueError("No site has a complete 12-month sequence for forecasting.")

    output_dir.mkdir(parents=True, exist_ok=False)
    towns = risk_index.load_config()["towns"]
    shared = monthly.assign(
        month=monthly["month"].astype(str),
        latitude=monthly["site"].map(lambda s: float(towns[s]["latitude"])),
        longitude=monthly["site"].map(lambda s: float(towns[s]["longitude"])),
        source="CHIRPS v2.0 global monthly rainfall estimate",
    )[["site", "latitude", "longitude", "month", "rainfall_mm", "source"]]
    first_month = str(pd.PeriodIndex(monthly["month"], freq="M").min())
    chc_dir = PROJECT_ROOT / "data" / "chc"
    for stale in chc_dir.glob("eastern_sri_lanka_chirps_monthly_*.csv"):
        stale.unlink()
    shared.to_csv(
        chc_dir / f"eastern_sri_lanka_chirps_monthly_{first_month[:4]}_{latest_period}.csv",
        index=False,
    )
    monthly.assign(month=monthly["month"].astype(str)).to_csv(
        output_dir / "town_monthly_chirps.csv", index=False
    )
    test_predictions.to_csv(output_dir / "temporal_test_predictions.csv", index=False)
    pd.DataFrame(forecast_rows).to_csv(
        output_dir / "next_month_forecast.csv", index=False
    )
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X_train.columns),
            "lags": LAG_COUNT,
            "sites": all_sites,
            "trained_through_month": str(latest_period),
            "next_forecast_month": str(latest_period + 1),
            "experiment_only": True,
        },
        output_dir / "model.joblib",
    )
    result = {
        "model": "RandomForestRegressor",
        "target": "next-month CHIRPS precipitation (mm)",
        "sites": all_sites,
        "lags": LAG_COUNT,
        "temporal_holdout": metrics,
        "forecast_data_through": str(latest_period),
        "forecast_month": str(latest_period + 1),
        "forecast_values": forecast_rows,
        "limitations": [
            f"CHIRPS monthly archive ends at {latest_period}; the forecast is for {latest_period + 1}. Rerun after downloading newer rasters to stay current.",
            "Backtest holds out future months but reuses the same six town locations; it does not establish geographic transfer.",
            "This predicts gridded rainfall, not flood occurrence or severity.",
            "This forecast artifact is isolated from the active FloodGuard flood classifier.",
        ],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    print(f"Saved isolated CHIRPS rainfall forecast experiment to {output_dir}")


if __name__ == "__main__":
    main()
