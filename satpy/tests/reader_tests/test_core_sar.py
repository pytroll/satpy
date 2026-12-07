# Copyright (c) 2026 Satpy developers
#
# This file is part of satpy.
#
# satpy is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# satpy is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE.  See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# satpy.  If not, see <http://www.gnu.org/licenses/>.
"""Tests for the utilities shared by the SAR readers."""

import datetime as dt
from functools import partial

import numpy as np
import pytest

pytest.importorskip("geotiepoints")
pytest.importorskip("rasterio")

from satpy.readers.core.sar import (  # noqa: E402
    ProductPartFileHandler,
    calibrate_with_factors,
    digital_numbers_to_intensity,
    full_width_chunks,
    get_units,
    grid_tie_points,
    parse_time,
)


class _FakeProductFileHandler:
    start_time = dt.datetime(2026, 12, 2, 4, 48, 2)
    end_time = dt.datetime(2026, 12, 2, 4, 49, 17)


def test_product_part_file_handler_has_the_times_of_the_product():
    """Test that the times of a file of a product are the ones of the product."""
    file_handler = ProductPartFileHandler("imagery_HH.tif", {}, {}, _FakeProductFileHandler())
    assert file_handler.start_time == _FakeProductFileHandler.start_time
    assert file_handler.end_time == _FakeProductFileHandler.end_time


@pytest.mark.parametrize("time_string", ["2026-12-02T04:48:02.500000Z", " 2026-12-02T04:48:02.500000+00:00\n"])
def test_parse_time_returns_naive_utc_times(time_string):
    """Test parsing times with different ways of stating UTC."""
    assert parse_time(time_string) == dt.datetime(2026, 12, 2, 4, 48, 2, 500000)


def test_full_width_chunks_do_not_split_the_lines():
    """Test that the chunks for images in strips cover the full lines."""
    chunks = full_width_chunks((5000, 3000))
    assert chunks[1] == (3000,)
    assert sum(chunks[0]) == 5000


def test_calibrate_with_factors():
    """Test calibrating digital numbers with factors along the columns, with and without conversion to decibels."""
    digital_numbers = np.array([[0, 10], [20, 100]], dtype=np.uint16)
    factors = np.array([0.5, 0.1], dtype=np.float32)
    expected = np.array([[np.nan, 10], [200, 1000]], dtype=np.float32)

    calibrated = calibrate_with_factors(digital_numbers, factors, digital_numbers_to_intensity, to_db=False)
    assert calibrated.dtype == np.float32
    np.testing.assert_allclose(calibrated, expected)

    calibrated = calibrate_with_factors(digital_numbers, factors, digital_numbers_to_intensity, to_db=True)
    np.testing.assert_allclose(calibrated, 10 * np.log10(expected), rtol=1e-6)


def test_calibrate_with_factors_uses_the_intensity_conversion():
    """Test that the conversion to intensity is the one provided."""
    digital_numbers = np.array([[65535, 10]], dtype=np.uint16)
    to_intensity = partial(digital_numbers_to_intensity, invalid_value=65535, exponent=1)
    calibrated = calibrate_with_factors(digital_numbers, np.float32(2), to_intensity, to_db=False)
    np.testing.assert_allclose(calibrated, [[np.nan, 20]])


@pytest.mark.parametrize(("quantity", "units"), [("natural", "1"), ("dB", "dB")])
def test_units_of_the_quantities(quantity, units):
    """Test the units of the quantities."""
    assert get_units(quantity) == units


def test_grid_tie_points_sorts_the_tie_points_on_their_grid():
    """Test arranging unordered tie points on their grid."""
    tie_points = [(line, pixel, pixel / 10, 60 + line / 100, line + pixel)
                  for pixel in (30.0, 0.0, 15.0) for line in (20.0, 0.0)]
    (lines, pixels), (lons, lats, alts) = grid_tie_points(tie_points)
    np.testing.assert_array_equal(lines, [0, 20])
    np.testing.assert_array_equal(pixels, [0, 15, 30])
    np.testing.assert_allclose(lons, [[0, 1.5, 3], [0, 1.5, 3]])
    np.testing.assert_allclose(lats, [[60, 60, 60], [60.2, 60.2, 60.2]])
    np.testing.assert_allclose(alts, [[0, 15, 30], [20, 35, 50]])


def test_grid_tie_points_fails_on_irregular_grids():
    """Test that tie points that are not on a regular grid are refused."""
    tie_points = [(0, 0, 0, 60, 0), (0, 10, 1, 60, 0), (10, 0, 0, 61, 0), (10, 12, 1, 61, 0)]
    with pytest.raises(ValueError, match="not on a regular grid"):
        grid_tie_points(tie_points)
