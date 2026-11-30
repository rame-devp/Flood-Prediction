from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.train_chirps_rainfall_forecast import build_supervised


def test_build_supervised_uses_prior_months_and_target_month():
    monthly = pd.DataFrame(
        [
            {
                "site": site,
                "month": pd.Period("2020-01", freq="M") + index,
                "rainfall_mm": float(index + (100 if site == "North" else 0)),
            }
            for site in ("North", "South")
            for index in range(14)
        ]
    )

    features, targets, metadata = build_supervised(monthly, lag_count=12)

    assert len(features) == len(targets) == len(metadata) == 4
    north_jan = metadata.index[
        (metadata["site"] == "North") & (metadata["target_month"] == "2021-01")
    ][0]
    assert features.loc[north_jan, "lag_01_mm"] == 111.0
    assert features.loc[north_jan, "lag_12_mm"] == 100.0
    assert targets.loc[north_jan] == 112.0
    assert features.loc[north_jan, "target_month_sin"] == pytest.approx(0.0)
    assert features.loc[north_jan, "target_month_cos"] == pytest.approx(1.0)
    assert features.loc[north_jan, "site_North"] == 1.0
    assert np.isfinite(features.select_dtypes(include="number")).all().all()


def test_build_supervised_skips_nonfinite_windows():
    monthly = pd.DataFrame(
        {
            "site": ["A"] * 14,
            "month": pd.period_range("2020-01", periods=14, freq="M"),
            "rainfall_mm": [1.0] * 14,
        }
    )
    monthly.loc[0, "rainfall_mm"] = np.nan

    features, targets, metadata = build_supervised(monthly, lag_count=12)

    assert metadata["target_month"].tolist() == ["2021-02"]
    assert len(features) == len(targets) == 1


def test_build_supervised_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        build_supervised(pd.DataFrame({"site": ["A"]}))
