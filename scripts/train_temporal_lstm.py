"""Temporal deep learning: LSTM and Bi-LSTM forecasts at 1-3 day lead times
(proposal Section 12.11, Table 7, FR-09, FR-12, FR-13, FR-14).

REAL data (not synthetic):
    * data/daily/chirps_daily_rainfall.csv - CHIRPS v2.0 daily rainfall
    * data/daily/glofas_daily_discharge.csv - GloFAS modelled river discharge,
      used as the water-level stand-in because no gauge records are available

Targets (one model per target and architecture):
    * rainfall_mm     for days t+1, t+2, t+3
    * discharge_m3s   for days t+1, t+2, t+3

Inputs: 14-day look-back of log rainfall, log discharge and day-of-year
(sin/cos) for one town.

Evaluation:
    * Temporal hold-out: train to 2022-12-31, validate 2023 (early stopping),
      test 2024-01-01 onward.
    * Spatial hold-out: Bi-LSTM retrained on 5 towns, tested on the 6th.
    * RMSE, MAE, NSE and event CSI at each lead time, against persistence
      and day-of-year climatology baselines.

Usage:
    .venv\\Scripts\\python.exe scripts\\train_temporal_lstm.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import evaluation

DAILY_DIR = PROJECT_ROOT / "data" / "daily"
RAIN_CSV = DAILY_DIR / "chirps_daily_rainfall.csv"
DISCHARGE_CSV = DAILY_DIR / "glofas_daily_discharge.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "temporal_lstm"

LOOKBACK = 14
HORIZON = 3
TRAIN_END = pd.Timestamp("2022-12-31")
VAL_END = pd.Timestamp("2023-12-31")
RAIN_EVENT_MM = 25.0  # heavy-rain day used for event CSI
RANDOM_STATE = 42
TARGETS = {"rainfall_mm": "Rainfall (mm/day)", "discharge_m3s": "River discharge (m3/s, modelled)"}


def load_daily() -> pd.DataFrame:
    if not RAIN_CSV.is_file() or not DISCHARGE_CSV.is_file():
        raise FileNotFoundError("Run scripts/fetch_daily_hydrology.py first.")
    rain = pd.read_csv(RAIN_CSV, parse_dates=["date"])[["site", "date", "rainfall_mm"]]
    discharge = pd.read_csv(DISCHARGE_CSV, parse_dates=["date"])[["site", "date", "discharge_m3s"]]
    frames = []
    for site, group in rain.merge(discharge, on=["site", "date"], how="inner").groupby("site"):
        group = group.set_index("date").sort_index()
        full = group.reindex(pd.date_range(group.index.min(), group.index.max(), freq="D"))
        full["site"] = site
        # Short gaps (<= 3 days) are interpolated; longer gaps stay missing and
        # any window touching them is skipped (NFR-10).
        full[["rainfall_mm", "discharge_m3s"]] = full[["rainfall_mm", "discharge_m3s"]].interpolate(limit=3)
        frames.append(full.rename_axis("date").reset_index())
    data = pd.concat(frames, ignore_index=True)
    data["rainfall_mm"] = data["rainfall_mm"].clip(lower=0)
    data["discharge_m3s"] = data["discharge_m3s"].clip(lower=0)
    return data


def make_sequences(data: pd.DataFrame, target: str):
    """Return X (n, LOOKBACK, 4), y (n, HORIZON), and metadata."""
    xs, ys, meta = [], [], []
    for site, group in data.groupby("site"):
        group = group.sort_values("date").reset_index(drop=True)
        doy = group["date"].dt.dayofyear.to_numpy()
        features = np.column_stack([
            np.log1p(group["rainfall_mm"].to_numpy()),
            np.log1p(group["discharge_m3s"].to_numpy()),
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
        ])
        values = group[target].to_numpy()
        dates = group["date"].to_numpy()
        for end in range(LOOKBACK, len(group) - HORIZON + 1):
            window = features[end - LOOKBACK:end]
            future = values[end:end + HORIZON]
            if not (np.isfinite(window).all() and np.isfinite(future).all()):
                continue
            xs.append(window)
            ys.append(future)
            meta.append({"site": site, "issue_date": dates[end - 1], "first_target_date": dates[end],
                         "persistence": values[end - 1]})
    return np.asarray(xs, dtype="float32"), np.asarray(ys, dtype="float32"), pd.DataFrame(meta)


def build_model(kind: str):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    inputs = tf.keras.layers.Input(shape=(LOOKBACK, 4))
    if kind == "LSTM":
        x = tf.keras.layers.LSTM(64, return_sequences=True)(inputs)
        x = tf.keras.layers.Dropout(0.2)(x)
        x = tf.keras.layers.LSTM(64)(x)
        x = tf.keras.layers.Dropout(0.2)(x)
    else:  # Bi-LSTM, as in proposal Appendix 2(b)
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64))(inputs)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(HORIZON)(x)
    model = tf.keras.Model(inputs, outputs, name=kind.replace("-", "_"))
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


class Scaler:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Scaler":
        flat = X.reshape(-1, X.shape[-1])
        self.x_mean, self.x_std = flat.mean(0), flat.std(0) + 1e-6
        logy = np.log1p(y)
        self.y_mean, self.y_std = logy.mean(), logy.std() + 1e-6
        return self

    def x(self, X):
        return (X - self.x_mean) / self.x_std

    def y(self, y):
        return (np.log1p(y) - self.y_mean) / self.y_std

    def y_inverse(self, scaled):
        return np.clip(np.expm1(scaled * self.y_std + self.y_mean), 0, None)


def train_one(kind, X_tr, y_tr, X_va, y_va, epochs):
    import tensorflow as tf

    scaler = Scaler().fit(X_tr, y_tr)
    model = build_model(kind)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
    history = model.fit(scaler.x(X_tr), scaler.y(y_tr), validation_data=(scaler.x(X_va), scaler.y(y_va)),
                        epochs=epochs, batch_size=32, callbacks=[stop], verbose=0)
    return model, scaler, len(history.history["loss"])


def climatology(train_data: pd.DataFrame, target: str) -> pd.DataFrame:
    frame = train_data.assign(doy=train_data["date"].dt.dayofyear)
    table = frame.groupby(["site", "doy"])[target].mean().unstack("site")
    table = table.reindex(range(1, 367)).interpolate().bfill().ffill()
    # +/- 7 day smoothing, wrapping around the year
    padded = pd.concat([table.iloc[-7:], table, table.iloc[:7]])
    return padded.rolling(15, center=True).mean().iloc[7:-7]


def lead_metrics(observed, predicted, event_mask_fn) -> list[dict]:
    rows = []
    for lead in range(HORIZON):
        obs, pred = observed[:, lead], predicted[:, lead]
        row = {"lead_day": lead + 1, **evaluation.forecast_metrics(obs, pred)}
        event_true, event_pred = event_mask_fn(obs, lead), event_mask_fn(pred, lead)
        row["event_csi"] = round(evaluation.csi(event_true, event_pred), 4)
        row["observed_events"] = int(event_true.sum())
        rows.append(row)
    return rows


def plot_flood_window(site: str = "Batticaloa Town", start: str = "2024-01-01", end: str = "2024-02-29") -> None:
    """Bi-LSTM vs observed rainfall and discharge around the January 2024 floods."""
    panels = []
    for target, label in TARGETS.items():
        path = OUTPUT_DIR / f"test_predictions_{target}.csv"
        if path.is_file():
            frame = pd.read_csv(path, parse_dates=["first_target_date"])
            frame = frame[(frame["site"] == site) & frame["first_target_date"].between(start, end)]
            if not frame.empty:
                panels.append((target, label, frame))
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 3.2 * len(panels)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (target, label, frame) in zip(axes, panels):
        dates = frame["first_target_date"]
        if target == "rainfall_mm":
            ax.bar(dates, frame["observed_t+1"], color="#9cc3e6", label="Observed (CHIRPS)")
        else:
            ax.plot(dates, frame["observed_t+1"], color="#176b78", lw=2, label="GloFAS (modelled)")
            # A 3-day-ahead forecast is plotted at the day it is valid for.
            ax.plot(dates + pd.Timedelta(days=2), frame["bilstm_t+3"], color="#c0392b", ls=":",
                    label="Bi-LSTM, 3 days ahead")
        ax.plot(dates, frame["bilstm_t+1"], color="#c0392b", label="Bi-LSTM, 1 day ahead")
        ax.plot(dates, frame["climatology_t+1"], color="#555", ls="--", label="Climatology")
        ax.set_ylabel(label)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_title(f"{site}, January–February 2024 floods (test period, real data)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "batticaloa_jan2024_forecast.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="few epochs, for smoke tests")
    parser.add_argument("--plots-only", action="store_true", help="redraw figures from saved predictions")
    args = parser.parse_args()
    if args.plots_only:
        plot_flood_window()
        return
    epochs = 3 if args.quick else 100
    loto_epochs = 2 if args.quick else 60

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_daily()
    train_data = data[data["date"] <= TRAIN_END]
    sites = sorted(data["site"].unique())
    discharge_p95 = train_data.groupby("site")["discharge_m3s"].quantile(0.95).to_dict()

    summary: dict = {
        "data": {
            "rainfall": "CHIRPS v2.0 daily (NASA SERVIR ClimateSERV) - real satellite+station estimate",
            "discharge": "GloFAS river discharge reanalysis (Open-Meteo) - MODELLED, stand-in for gauge water level",
            "sites": sites, "first_date": str(data["date"].min().date()), "last_date": str(data["date"].max().date()),
            "days": int(data["date"].nunique()),
        },
        "setup": {"lookback_days": LOOKBACK, "lead_days": HORIZON, "train_end": str(TRAIN_END.date()),
                  "validation": "2023 (early stopping)", "test_start": "2024-01-01",
                  "optimizer": "Adam", "loss": "MSE on scaled log1p target", "batch_size": 32,
                  "early_stopping_patience": 20, "max_epochs": epochs,
                  "rain_event_threshold_mm": RAIN_EVENT_MM,
                  "discharge_event_threshold": "site 95th percentile of 2015-2022 discharge"},
        "targets": {},
    }
    lead_rows, latest_rows = [], []
    feature_frames = []

    for target, label in TARGETS.items():
        print(f"== {label}", flush=True)
        X, y, meta = make_sequences(data, target)
        first = pd.to_datetime(meta["first_target_date"])
        tr, va, te = (first <= TRAIN_END).to_numpy(), ((first > TRAIN_END) & (first <= VAL_END)).to_numpy(), (first > VAL_END).to_numpy()
        test_meta = meta[te].reset_index(drop=True)

        if target == "rainfall_mm":
            def events(values, lead, _meta=test_meta):
                return values >= RAIN_EVENT_MM
        else:
            def events(values, lead, _meta=test_meta):
                return values >= _meta["site"].map(discharge_p95).to_numpy()

        clim = climatology(train_data, target)
        clim_pred = np.column_stack([
            [clim.loc[(pd.Timestamp(d) + pd.Timedelta(days=k)).dayofyear, s]
             for s, d in zip(test_meta["site"], test_meta["first_target_date"])]
            for k in range(HORIZON)
        ])
        persist_pred = np.repeat(test_meta["persistence"].to_numpy()[:, None], HORIZON, axis=1)
        result = {"sequences": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
                  "models": {}}
        for name, pred in (("Persistence baseline", persist_pred), ("Climatology baseline", clim_pred)):
            rows = lead_metrics(y[te], pred, events)
            result["models"][name] = {"temporal_holdout": rows}
            lead_rows += [{"target": target, "model": name, **r} for r in rows]

        fitted = {}
        for kind in ("LSTM", "Bi-LSTM"):
            print(f"  training {kind}", flush=True)
            model, scaler, n_epochs = train_one(kind, X[tr], y[tr], X[va], y[va], epochs)
            pred = scaler.y_inverse(model.predict(scaler.x(X[te]), verbose=0))
            rows = lead_metrics(y[te], pred, events)
            result["models"][kind] = {"epochs_trained": n_epochs, "temporal_holdout": rows}
            lead_rows += [{"target": target, "model": kind, **r} for r in rows]
            fitted[kind] = (model, scaler)
            model.save(OUTPUT_DIR / f"{kind.lower().replace('-', '')}_{target}.keras")
            if kind == "Bi-LSTM":
                test_out = test_meta.assign(**{f"observed_t+{k+1}": y[te][:, k] for k in range(HORIZON)},
                                            **{f"bilstm_t+{k+1}": pred[:, k] for k in range(HORIZON)},
                                            **{f"climatology_t+{k+1}": clim_pred[:, k] for k in range(HORIZON)})
                test_out.to_csv(OUTPUT_DIR / f"test_predictions_{target}.csv", index=False)

        # Spatial hold-out: Bi-LSTM, leave one town out.
        print("  leave-one-town-out (Bi-LSTM)", flush=True)
        loto = {}
        site_arr = meta["site"].to_numpy()
        for held in sites:
            keep = site_arr != held
            model, scaler, _ = train_one("Bi-LSTM", X[tr & keep], y[tr & keep], X[va & keep], y[va & keep], loto_epochs)
            mask = te & ~keep
            held_meta = meta[mask].reset_index(drop=True)
            pred = scaler.y_inverse(model.predict(scaler.x(X[mask]), verbose=0))
            if target == "rainfall_mm":
                ev = lambda v, lead: v >= RAIN_EVENT_MM  # noqa: E731
            else:
                ev = lambda v, lead, m=held_meta: v >= m["site"].map(discharge_p95).to_numpy()  # noqa: E731
            loto[held] = lead_metrics(y[mask], pred, ev)
        result["spatial_holdout_leave_one_town_out_bilstm"] = loto

        # Latest 3-day forecast per town (forecast viewer) and per-date
        # forecasts for the hybrid model.
        model, scaler = fitted["Bi-LSTM"]
        all_pred = scaler.y_inverse(model.predict(scaler.x(X), verbose=0))
        per_date = meta[["site", "issue_date"]].copy()
        per_date[f"forecast_{target}_3d"] = all_pred.sum(axis=1) if target == "rainfall_mm" else all_pred.max(axis=1)
        feature_frames.append(per_date.set_index(["site", "issue_date"]))
        for site in sites:
            g = data[data["site"] == site].sort_values("date").dropna(subset=["rainfall_mm", "discharge_m3s"]).tail(LOOKBACK)
            if len(g) < LOOKBACK:
                continue
            doy = g["date"].dt.dayofyear.to_numpy()
            window = np.column_stack([np.log1p(g["rainfall_mm"]), np.log1p(g["discharge_m3s"]),
                                      np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)])[None].astype("float32")
            forecast = scaler.y_inverse(model.predict(scaler.x(window), verbose=0))[0]
            last = g["date"].max()
            for k in range(HORIZON):
                latest_rows.append({"site": site, "target": target, "issued_from_data_through": str(last.date()),
                                    "forecast_date": str((last + pd.Timedelta(days=k + 1)).date()),
                                    "lead_day": k + 1, "forecast": round(float(forecast[k]), 3)})
        summary["targets"][target] = result

    pd.DataFrame(lead_rows).to_csv(OUTPUT_DIR / "lead_time_metrics.csv", index=False)
    pd.DataFrame(latest_rows).to_csv(OUTPUT_DIR / "latest_forecast.csv", index=False)

    # Daily temporal features for the hybrid model.
    features = pd.concat(feature_frames, axis=1).reset_index().rename(columns={"issue_date": "date"})
    obs = data.sort_values(["site", "date"]).copy()
    obs["observed_rain_7d_mm"] = obs.groupby("site")["rainfall_mm"].transform(lambda s: s.rolling(7, min_periods=5).sum())
    obs["observed_rain_30d_mm"] = obs.groupby("site")["rainfall_mm"].transform(lambda s: s.rolling(30, min_periods=25).sum())
    features = obs[["site", "date", "observed_rain_7d_mm", "observed_rain_30d_mm", "discharge_m3s"]].merge(
        features, on=["site", "date"], how="left")
    features.to_csv(OUTPUT_DIR / "temporal_daily_features.csv", index=False)

    plot_flood_window()

    lead = pd.DataFrame(lead_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, target in zip(axes, TARGETS):
        sub = lead[lead["target"] == target]
        for model_name, g in sub.groupby("model"):
            ax.plot(g["lead_day"], g["nse"], marker="o", label=model_name)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Lead time (days)")
        ax.set_ylabel("NSE (higher is better)")
        ax.set_title(TARGETS[target])
        ax.legend(fontsize=8)
    fig.suptitle("Temporal hold-out (2024 onward) - real data")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "lead_time_nse.png", dpi=150)
    plt.close(fig)

    summary["limitations"] = [
        "Discharge is GloFAS model output, not an Irrigation Department gauge reading.",
        "Six town locations only; no basin boundary or flood-event inventory is linked.",
        "Daily rainfall is hard to forecast from rainfall history alone; compare against the baselines before using any number.",
        "Research forecast only - not an operational or official warning.",
    ]
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(lead.to_string(index=False))
    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
