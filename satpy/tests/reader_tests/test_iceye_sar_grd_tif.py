#!/usr/bin/env python
# -*- coding: utf-8 -*-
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
"""Tests for the ICEYE GRD reader."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path
# - tmp_path_factory

import datetime as dt
import json
from zipfile import ZIP_DEFLATED, ZipFile

import dask
import numpy as np
import pytest

from satpy import Scene
from satpy.dataset import DataQuery
from satpy.readers.core.remote import FSFile
from satpy.tests.utils import CustomScheduler

pytest.importorskip("geotiepoints")
rasterio = pytest.importorskip("rasterio")
pytest.importorskip("rioxarray")

FILENAME = "ICEYE_KVBEC5_20260922T100945Z_10545622_X47_SC_GRD.tif"
SHAPE = (30, 20)
PIXEL_SPACING = 6
CALIBRATION_FACTOR = 1.2e-6
INCIDENCE_ANGLE_COEFFS = [20.5, 0.3, -0.002]
TIE_LINES = [0, 14.5, 29]
TIE_PIXELS = [0, 9.5, 19]
SCENE_HEIGHT = 1070.0


def _properties(range_size=SHAPE[0], amplitude_mapping=None):
    return {"start_datetime": "2026-09-22T10:09:45.552Z",
            "end_datetime": "2026-09-22T10:10:03.207Z",
            "platform": "ICEYE-X47",
            "sar:instrument_mode": "scan",
            "sar:polarizations": ["VV"],
            "sar:product_type": "GRD-COG",
            "sar:pixel_spacing_range": PIXEL_SPACING,
            "sar:pixel_spacing_azimuth": PIXEL_SPACING,
            "sar:observation_direction": "right",
            "sat:orbit_state": "ascending",
            "proj:shape": list(SHAPE),
            "iceye:orientation": "shadows-down",
            "iceye:incidence_angle_coeffs": INCIDENCE_ANGLE_COEFFS,
            "iceye:extent_range": range_size * PIXEL_SPACING,
            "iceye:calibration_factor": CALIBRATION_FACTOR,
            "iceye:amplitude_mapping": amplitude_mapping or {"function": "clip",
                                                             "parameters": {"scale": 1, "exponent": 1}}}


def _tie_point_lonlat(line, pixel):
    return 33.8 + 0.004 * line + 0.005 * pixel, -12.0 + 0.005 * line - 0.004 * pixel


def _digital_numbers():
    digital_numbers = np.arange(SHAPE[0] * SHAPE[1], dtype=np.uint16).reshape(SHAPE) * 3 + 100
    digital_numbers[:2, :3] = 0
    return digital_numbers


def _write_product(filename, tags=None, **properties_kwargs):
    gcps = [rasterio.control.GroundControlPoint(line, pixel, *_tie_point_lonlat(line, pixel), SCENE_HEIGHT)
            for line in TIE_LINES for pixel in TIE_PIXELS]
    with rasterio.open(filename, "w", driver="GTiff", height=SHAPE[0], width=SHAPE[1], count=1, dtype=np.uint16,
                       compress="lzw", gcps=gcps, crs=rasterio.crs.CRS.from_epsg(4326)) as tiff_file:
        tiff_file.write(_digital_numbers(), 1)
        if tags is None:
            tags = {"ICEYE_PROPERTIES": json.dumps(_properties(**properties_kwargs)), "PRODUCT_TYPE": "GRD-COG"}
        tiff_file.update_tags(**tags)
    return filename


@pytest.fixture(scope="module")
def product_file(tmp_path_factory):
    """Create a fake ICEYE GRD product, with the range along the lines."""
    return _write_product(tmp_path_factory.mktemp("iceye") / FILENAME)


@pytest.fixture(scope="module")
def zipped_product_file(product_file, tmp_path_factory):
    """Get the fake ICEYE GRD product inside a zip file."""
    import fsspec

    zip_path = tmp_path_factory.mktemp("iceye_zip") / "iceye.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zip_file:
        zip_file.write(product_file, f"product/{FILENAME}")
    return FSFile(f"product/{FILENAME}", fs=fsspec.filesystem("zip", fo=str(zip_path)))


def _query(calibration="sigma_nought", quantity="natural"):
    return DataQuery(name="measurement", polarization="vv", calibration=calibration, quantity=quantity)


def _load(filename, *queries):
    scn = Scene(filenames=[filename], reader="iceye_sar_grd_tif")
    scn.load(queries)
    return scn


def _expected_sigma_nought():
    amplitudes = _digital_numbers().astype(np.float64)
    amplitudes[amplitudes == 0] = np.nan
    return CALIBRATION_FACTOR * amplitudes ** 2


def _incidence_angles(size):
    return np.deg2rad(np.polynomial.polynomial.polyval(np.arange(size), INCIDENCE_ANGLE_COEFFS))


def test_sigma_nought_is_the_squared_amplitude_times_the_calibration_factor(product_file):
    """Test the calibration to sigma nought."""
    query = _query()
    data = _load(product_file, query)[query]
    assert data.dtype == np.float32
    assert data.dims == ("y", "x")
    assert data.attrs["units"] == "1"
    values = data.values
    assert np.isnan(values[:2, :3]).all()
    np.testing.assert_allclose(values, _expected_sigma_nought(), rtol=1e-6)


@pytest.mark.parametrize(("calibration", "function"), [("gamma", np.cos), ("beta_nought", np.sin)])
def test_gamma_and_beta_nought_are_derived_with_the_incidence_angle(product_file, calibration, function):
    """Test the calibration to gamma and beta nought, for an image with the range along the lines."""
    query = _query(calibration)
    data = _load(product_file, query)[query]
    expected = _expected_sigma_nought() / function(_incidence_angles(SHAPE[0]))[:, np.newaxis]
    assert data.dtype == np.float32
    np.testing.assert_allclose(data.values, expected, rtol=1e-5)


def test_incidence_angle_is_along_the_columns_when_the_range_is(tmp_path):
    """Test the calibration to gamma for an image with the range along the columns, as from older processors."""
    filename = _write_product(tmp_path / FILENAME, range_size=SHAPE[1])
    query = _query("gamma")
    data = _load(filename, query)[query]
    expected = _expected_sigma_nought() / np.cos(_incidence_angles(SHAPE[1]))
    np.testing.assert_allclose(data.values, expected, rtol=1e-5)


def test_power_amplitude_mapping_is_reverted(tmp_path):
    """Test that the amplitude is recovered when it was mapped with a power function."""
    mapping = {"function": "power", "parameters": {"exponent": 0.25, "scale": 2}}
    filename = _write_product(tmp_path / FILENAME, amplitude_mapping=mapping)
    query = _query()
    data = _load(filename, query)[query]
    stored = _digital_numbers().astype(np.float64)
    stored[stored == 0] = np.nan
    amplitudes = stored ** 4 / 2
    np.testing.assert_allclose(data.values, CALIBRATION_FACTOR * amplitudes ** 2, rtol=1e-5)


def test_decibels(product_file):
    """Test the conversion to decibels."""
    query = _query(quantity="dB")
    data = _load(product_file, query)[query]
    assert data.dtype == np.float32
    assert data.attrs["units"] == "dB"
    np.testing.assert_allclose(data.values, 10 * np.log10(_expected_sigma_nought()), rtol=1e-5, atol=1e-5)


def test_metadata(product_file):
    """Test the metadata of the data."""
    query = _query()
    data = _load(product_file, query)[query]
    assert data.attrs["platform_name"] == "ICEYE-X47"
    assert data.attrs["sensor"] == "sar"
    assert data.attrs["orbit_direction"] == "Ascending"
    assert data.attrs["start_time"] == dt.datetime(2026, 9, 22, 10, 9, 45, 552000)
    assert data.attrs["end_time"] == dt.datetime(2026, 9, 22, 10, 10, 3, 207000)
    assert data.attrs["resolution"] == PIXEL_SPACING


def test_only_the_polarization_of_the_product_is_available(product_file):
    """Test that the available datasets match the content of the product."""
    scn = _load(product_file)
    assert scn.available_dataset_names() == ["latitude", "longitude", "measurement"]
    assert {data_id["polarization"] for data_id in scn.available_dataset_ids()} == {"vv"}
    assert {data_id["resolution"] for data_id in scn.available_dataset_ids()} == {PIXEL_SPACING}


def test_geolocation(product_file):
    """Test that the longitudes and latitudes are interpolated from the ground control points."""
    query = _query()
    area = _load(product_file, query)[query].attrs["area"]
    lons, lats = area.get_lonlats()
    assert lons.shape == SHAPE
    lines, pixels = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
    expected_lons, expected_lats = _tie_point_lonlat(lines, pixels)
    np.testing.assert_allclose(lons, expected_lons, atol=1e-6)
    np.testing.assert_allclose(lats, expected_lats, atol=1e-6)


def test_ground_control_points(product_file):
    """Test that the area carries the ground control points needed to save the data without resampling."""
    query = _query()
    area = _load(product_file, query)[query].attrs["area"]
    gcps = area.lons.attrs["gcps"]
    assert area.lons.attrs["crs"] == rasterio.crs.CRS.from_epsg(4326)
    assert len(gcps) == 9
    expected = sorted((line + 0.5, pixel + 0.5, *_tie_point_lonlat(line, pixel), SCENE_HEIGHT)
                      for line in TIE_LINES for pixel in TIE_PIXELS)
    np.testing.assert_allclose(sorted((gcp.row, gcp.col, gcp.x, gcp.y, gcp.z) for gcp in gcps), expected)


def test_loading_is_lazy(product_file):
    """Test that nothing is computed at load time."""
    with dask.config.set(scheduler=CustomScheduler(max_computes=0)):
        scn = _load(product_file, _query(quantity="dB"))
    assert scn[_query(quantity="dB")].shape == SHAPE


def test_legacy_products_are_not_supported(tmp_path):
    """Test that a file without the properties of the product is refused."""
    filename = _write_product(tmp_path / FILENAME, tags={"PRODUCT_TYPE": "GRD"})
    with pytest.raises(ValueError, match="ICEYE_PROPERTIES"):
        _load(filename)


def test_reading_from_a_zip_file(zipped_product_file, product_file):
    """Test that the product can be read from an archive through fsspec."""
    query = _query("gamma", "dB")
    data = _load(zipped_product_file, query)[query]
    expected = _load(product_file, query)[query]
    np.testing.assert_array_equal(data.values, expected.values)
    np.testing.assert_array_equal(data.attrs["area"].lons, expected.attrs["area"].lons)
    assert data.attrs["start_time"] == expected.attrs["start_time"]
