import numpy as np
import pytest

from scripts.train_chirps_exploratory import pixel_indices


def test_pixel_indices_map_north_west_origin_and_half_degree_coordinate():
    rows, columns = pixel_indices(
        [50.0, 49.949, 8.0],
        [-180.0, -179.949, 80.0],
        width=7200,
        height=2000,
        pixel_width=0.05,
        pixel_height=0.05,
        west=-180.0,
        north=50.0,
    )

    np.testing.assert_array_equal(rows, [0, 1, 840])
    np.testing.assert_array_equal(columns, [0, 1, 5200])


def test_pixel_indices_reject_coordinates_outside_grid():
    with pytest.raises(ValueError, match="outside the CHIRPS raster"):
        pixel_indices(
            [50.0, -50.0],
            [-180.0, 0.0],
            width=7200,
            height=2000,
            pixel_width=0.05,
            pixel_height=0.05,
            west=-180.0,
            north=50.0,
        )


def test_pixel_indices_reject_nonfinite_coordinates():
    with pytest.raises(ValueError, match="must be finite"):
        pixel_indices(
            [np.nan],
            [80.0],
            width=7200,
            height=2000,
            pixel_width=0.05,
            pixel_height=0.05,
            west=-180.0,
            north=50.0,
        )
