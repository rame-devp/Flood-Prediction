"""Train a separate exploratory CHIRPS model against synthetic occurrence labels.

This experiment uses each synthetic row's generation_date as a month-matching
proxy, not as a verified flood-event date. It never replaces the active model.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "eastern_sl_flood_data.csv"
RASTER_DIR = PROJECT_ROOT / "data" / "chc" / "chirps-monthly"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "chirps_synthetic_exploratory"
TARGET_COLUMN = "flood_occurrence_current_event"
FEATURE_COLUMN = "chirps_monthly_precip_mm"
RANDOM_STATE = 42
NODATA_VALUE = -9999.0


def pixel_indices(
    latitudes: Sequence[float],
    longitudes: Sequence[float],
    *,
    width: int,
    height: int,
    pixel_width: float,
    pixel_height: float,
    west: float,
    north: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map EPSG:4326 coordinates to pixel rows/columns for north-up grids."""
    latitude = np.asarray(latitudes, dtype=np.float64)
    longitude = np.asarray(longitudes, dtype=np.float64)
    if latitude.shape != longitude.shape:
        raise ValueError("Latitude and longitude arrays must have equal shapes.")
    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError("Coordinates must be finite.")
    if pixel_width <= 0 or pixel_height <= 0:
        raise ValueError("Pixel dimensions must be positive.")

    columns = np.floor((longitude - west) / pixel_width).astype(np.int64)
    rows = np.floor((north - latitude) / pixel_height).astype(np.int64)
    if (
        np.any(columns < 0)
        or np.any(columns >= width)
        or np.any(rows < 0)
        or np.any(rows >= height)
    ):
        raise ValueError("At least one coordinate falls outside the CHIRPS raster.")
    return rows, columns


def _require_tag(page, tag_id: int):
    tag = page.tags.get(tag_id)
    if tag is None:
        raise ValueError(f"CHIRPS GeoTIFF is missing required tag {tag_id}.")
    return tag.value


def _validate_geotiff(page) -> tuple[int, int, float, float, float, float]:
    width = int(_require_tag(page, 256))
    height = int(_require_tag(page, 257))
    bits_per_sample = int(_require_tag(page, 258))
    compression = int(_require_tag(page, 259))
    pixel_scale = _require_tag(page, 33550)
    tiepoint = _require_tag(page, 33922)
    geo_keys = _require_tag(page, 34735)

    if page.dtype != np.dtype("float32") or bits_per_sample != 32:
        raise ValueError(
            f"Expected a 32-bit float CHIRPS raster, found {page.dtype}."
        )
    if compression != 1:
        raise ValueError(
            f"Expected the inspected uncompressed GeoTIFF layout; "
            f"found TIFF compression code {compression}."
        )
    if width != 7200 or height != 2000:
        raise ValueError(
            f"Unexpected CHIRPS dimensions: {width}x{height}; expected 7200x2000."
        )
    if len(pixel_scale) < 2 or len(tiepoint) < 6:
        raise ValueError("CHIRPS georeferencing tags have an invalid shape.")

    pixel_width = float(pixel_scale[0])
    pixel_height = float(pixel_scale[1])
    west = float(tiepoint[3])
    north = float(tiepoint[4])
    if not math.isclose(pixel_width, 0.05, abs_tol=1e-6) or not math.isclose(
        pixel_height, 0.05, abs_tol=1e-6
    ):
        raise ValueError("Unexpected CHIRPS pixel resolution; expected 0.05 degrees.")

    keys = tuple(int(value) for value in geo_keys)
    if len(keys) < 4:
        raise ValueError("CHIRPS GeoKeyDirectoryTag is malformed.")
    key_count = keys[3]
    geographic_epsg = None
    for index in range(key_count):
        offset = 4 + index * 4
        if offset + 3 >= len(keys):
            raise ValueError("CHIRPS GeoKeyDirectoryTag is truncated.")
        key_id, location, count, value_offset = keys[offset : offset + 4]
        if key_id == 2048 and location == 0 and count == 1:
            geographic_epsg = value_offset
            break
    if geographic_epsg != 4326:
        raise ValueError(
            f"Expected CHIRPS coordinates in EPSG:4326, found {geographic_epsg}."
        )

    return width, height, pixel_width, pixel_height, west, north


def sample_monthly_raster(raster_path: Path, rows: pd.DataFrame) -> np.ndarray:
    """Sample coordinates from one externally gzipped monthly CHIRPS GeoTIFF."""
    try:
        import tifffile
    except ImportError as exc:
        raise RuntimeError(
            "CHIRPS extraction requires tifffile. Install it with "
            ".venv\\Scripts\\python.exe -m pip install -r requirements-chirps.txt"
        ) from exc

    if not raster_path.is_file():
        raise FileNotFoundError(f"CHIRPS monthly raster not found: {raster_path}")

    with tempfile.TemporaryDirectory(prefix="chirps-sample-") as temp_dir:
        unpacked_path = Path(temp_dir) / raster_path.name.removesuffix(".gz")
        with gzip.open(raster_path, "rb") as compressed, unpacked_path.open("wb") as raw:
            shutil.copyfileobj(compressed, raw, length=1024 * 1024)

        with tifffile.TiffFile(unpacked_path) as tif:
            if len(tif.pages) != 1:
                raise ValueError(
                    f"Expected one raster page in {raster_path.name}, found {len(tif.pages)}."
                )
            page = tif.pages[0]
            width, height, dx, dy, west, north = _validate_geotiff(page)
            pixel_rows, pixel_columns = pixel_indices(
                rows["latitude"].to_numpy(),
                rows["longitude"].to_numpy(),
                width=width,
                height=height,
                pixel_width=dx,
                pixel_height=dy,
                west=west,
                north=north,
            )

        raster = tifffile.memmap(unpacked_path, mode="r")
        try:
            values = np.asarray(raster[pixel_rows, pixel_columns], dtype=np.float64)
        finally:
            del raster

    nodata = values == NODATA_VALUE
    invalid = ~np.isfinite(values) | ((values < 0) & ~nodata)
    if invalid.any():
        bad_rows = rows.index[invalid].tolist()[:10]
        raise ValueError(
            f"Invalid CHIRPS values in {raster_path.name}; "
            f"dataset row indices include {bad_rows}."
        )
    values[nodata] = np.nan
    return values


def extract_chirps_features(data: pd.DataFrame, raster_dir: Path) -> pd.DataFrame:
    required = {
        "record_id",
        "latitude",
        "longitude",
        "generation_date",
        "is_synthetic",
        TARGET_COLUMN,
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if not data["is_synthetic"].fillna(False).astype(bool).all():
        raise ValueError("This explicitly synthetic exploratory run expects synthetic rows.")

    result = data.copy()
    result["generation_date"] = pd.to_datetime(
        result["generation_date"], errors="raise"
    )
    if result["generation_date"].isna().any():
        raise ValueError("generation_date contains missing values.")

    result[FEATURE_COLUMN] = np.nan
    month_groups = result.groupby(result["generation_date"].dt.to_period("M"), sort=True)
    for period, group in month_groups:
        raster_path = raster_dir / f"chirps-v2.0.{period.year}.{period.month:02d}.tif.gz"
        sampled = sample_monthly_raster(raster_path, group)
        result.loc[group.index, FEATURE_COLUMN] = sampled
        print(f"Sampled {len(group):,} rows from {raster_path.name}", flush=True)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run a separate CHIRPS-only LightGBM experiment on synthetic labels. "
            "This does not update the active FloodGuard model."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"New output directory (must not already exist; default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing experiment outputs: {output_dir}"
        )

    data = pd.read_csv(DATASET_PATH)
    extracted = extract_chirps_features(data, RASTER_DIR)
    excluded_nodata = extracted[extracted[FEATURE_COLUMN].isna()].copy()
    extracted = extracted.dropna(subset=[FEATURE_COLUMN]).copy()
    if extracted.empty:
        raise ValueError("No valid CHIRPS samples remain after excluding nodata pixels.")
    target = (extracted[TARGET_COLUMN] == "Yes").astype("int8")
    if target.nunique() != 2:
        raise ValueError("Exploratory binary training requires both Yes and No labels.")

    features = extracted[[FEATURE_COLUMN]].astype("float64")
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    model = LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(train_x, train_y)
    predicted = model.predict(test_x)
    probabilities = model.predict_proba(test_x)[:, 1]
    matrix = confusion_matrix(test_y, predicted, labels=[0, 1])

    prediction_rows = extracted.loc[
        test_x.index, ["record_id", "generation_date", "district", TARGET_COLUMN]
    ].copy()
    prediction_rows["split"] = "test"
    prediction_rows["actual"] = test_y.astype(int)
    prediction_rows["predicted"] = predicted.astype(int)
    prediction_rows["probability_flood_occurrence"] = probabilities
    output_data = extracted[
        [
            "record_id",
            "district",
            "latitude",
            "longitude",
            "generation_date",
            "is_synthetic",
            TARGET_COLUMN,
            FEATURE_COLUMN,
        ]
    ].copy()
    output_data["generation_date_month_used_as_proxy"] = (
        output_data["generation_date"].astype(str).str.slice(0, 7)
    )

    metrics = {
        "experiment_type": "exploratory_only",
        "target": TARGET_COLUMN,
        "target_is_synthetic": True,
        "model": "LightGBM binary classifier",
        "model_inputs": [FEATURE_COLUMN],
        "training_rows": int(len(train_x)),
        "test_rows": int(len(test_x)),
        "source_rows": int(len(data)),
        "excluded_nodata_rows": int(len(excluded_nodata)),
        "random_state": RANDOM_STATE,
        "split": "stratified random 70/30; not a temporal or spatial holdout",
        "hyperparameters": {
            "n_estimators": 250,
            "learning_rate": 0.05,
            "random_state": RANDOM_STATE,
            "n_jobs": 1,
            "class_weight": None,
        },
        "metrics": {
            "accuracy": round(float(accuracy_score(test_y, predicted)), 4),
            "precision": round(float(precision_score(test_y, predicted, zero_division=0)), 4),
            "recall": round(float(recall_score(test_y, predicted, zero_division=0)), 4),
            "f1": round(float(f1_score(test_y, predicted, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(test_y, probabilities)), 4),
            "confusion_matrix_actual_rows_predicted_columns": matrix.tolist(),
        },
        "label_counts": {
            str(key): int(value)
            for key, value in extracted[TARGET_COLUMN].value_counts().items()
        },
        "chirps_feature_summary": {
            "minimum_mm": float(extracted[FEATURE_COLUMN].min()),
            "median_mm": float(extracted[FEATURE_COLUMN].median()),
            "maximum_mm": float(extracted[FEATURE_COLUMN].max()),
        },
        "temporal_alignment_warning": (
            "generation_date is synthetic dataset-generation metadata, not a "
            "verified flood-event date. It was used only to choose a CHIRPS month."
        ),
        "nodata_warning": (
            "Rows whose CHIRPS sample equals the raster nodata sentinel (-9999) "
            "were excluded from this exploratory training run."
        ),
        "generalization_warning": (
            "All target labels are synthetic. Scores are exploratory software "
            "evidence only and do not estimate real-world flood performance."
        ),
        "deployment_warning": (
            "This artifact is isolated from artifacts/model.joblib and is not used "
            "by the active API or dashboard."
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    output_data.to_csv(output_dir / "training_features.csv", index=False)
    excluded_nodata[
        [
            "record_id",
            "district",
            "latitude",
            "longitude",
            "generation_date",
            TARGET_COLUMN,
        ]
    ].to_csv(output_dir / "excluded_nodata_rows.csv", index=False)
    prediction_rows.to_csv(output_dir / "test_predictions.csv", index=False)
    joblib.dump(
        {
            "model": model,
            "feature_columns": [FEATURE_COLUMN],
            "training_data": DATASET_PATH.name,
            "experiment_only": True,
        },
        output_dir / "model.joblib",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print(f"Exploratory-only model and evidence saved to {output_dir}")


if __name__ == "__main__":
    main()
