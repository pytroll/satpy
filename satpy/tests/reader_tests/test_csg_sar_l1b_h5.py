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
"""Tests for the COSMO-SkyMed Second Generation reader."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path_factory

import datetime as dt
from zipfile import ZIP_STORED, ZipFile

import dask
import numpy as np
import pytest
from pyproj import Transformer

from satpy import Scene
from satpy.dataset import DataQuery
from satpy.readers.core.remote import FSFile
from satpy.tests.utils import CustomScheduler

h5py = pytest.importorskip("h5py")
pytest.importorskip("geotiepoints")
pytest.importorskip("rasterio")

from satpy.readers.core.sar import zero_doppler_geolocation  # noqa: E402

FILENAME = "CSG_SSAR1_DGM_B_0401_SC2_002_HH_RA_P_20261201033900_20261201033930_1_F_65N_Z34_N00.h5"
SHAPE = (40, 60)
SEMI_MAJOR_AXIS = 6378137.0
SEMI_MINOR_AXIS = 6356752.314
ORBIT_RADIUS = 7.0e6
ANGULAR_SPEED = 7500 / ORBIT_RADIUS
FIRST_LINE_TIME = 13140.0
LINE_TIME_INTERVAL = 0.0015
REFERENCE_COLUMN = 30.0
REFERENCE_RANGE = 750000.0
GROUND_TO_SLANT_POLYNOMIAL = [-50.0, 5.5, 5e-5]
GEODETIC_TO_ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)


def _satellite_state(times):
    """Get the position and velocity of a satellite on a circular polar orbit, flying north over longitude 0."""
    angles = np.deg2rad(60) + ANGULAR_SPEED * (np.asarray(times, dtype=float) - FIRST_LINE_TIME)
    zeros = np.zeros_like(angles)
    positions = ORBIT_RADIUS * np.stack([np.cos(angles), zeros, np.sin(angles)], axis=-1)
    velocities = ORBIT_RADIUS * ANGULAR_SPEED * np.stack([-np.sin(angles), zeros, np.cos(angles)], axis=-1)
    return positions, velocities


def _line_time(line):
    return FIRST_LINE_TIME + np.asarray(line) * LINE_TIME_INTERVAL


def _slant_range(column):
    return REFERENCE_RANGE + np.polynomial.polynomial.polyval(np.asarray(column) - REFERENCE_COLUMN,
                                                              GROUND_TO_SLANT_POLYNOMIAL)


def _locate(lines, columns):
    """Locate pixels of the fake image, looking to the right (east) of the satellite."""
    lines, columns = np.atleast_1d(lines).astype(float), np.atleast_1d(columns).astype(float)
    positions, velocities = _satellite_state(_line_time(lines))
    first_guess = np.stack(GEODETIC_TO_ECEF.transform(np.full(lines.size, 8.0), np.full(lines.size, 60.0),
                                                      np.zeros(lines.size)), axis=-1)
    points, incidence_angles = zero_doppler_geolocation((positions, velocities), _slant_range(columns), first_guess,
                                                        (SEMI_MAJOR_AXIS, SEMI_MINOR_AXIS))
    lons, lats, _ = GEODETIC_TO_ECEF.transform(*points.T, direction="INVERSE")
    return lons, lats, incidence_angles


def _amplitudes():
    """Create fake amplitudes, with an invalid pixel."""
    amplitudes = (0.05 + 0.0002 * np.arange(SHAPE[0] * SHAPE[1], dtype=np.float32)).reshape(SHAPE)
    amplitudes[0, 0] = 0
    return amplitudes


def _write_product(filename, calibrated=1):
    """Write a fake COSMO-SkyMed Second Generation ground range product."""
    state_vector_times = FIRST_LINE_TIME + 10.0 * np.arange(-2, 3)
    positions, velocities = _satellite_state(state_vector_times)
    with h5py.File(filename, "w") as h5_file:
        h5_file.attrs.update({"Polarization": np.bytes_("HH"), "Satellite ID": np.bytes_("SSAR1"),
                              "Orbit Direction": np.bytes_("ASCENDING"), "Look Side": np.bytes_("RIGHT"),
                              "Reference UTC": np.bytes_("2026-12-01 00:00:00.000000000"),
                              "Projection ID": np.bytes_("GROUND RANGE/AZIMUTH"),
                              "Image Scale": np.bytes_("LINEAR"), "Invalid Value": np.float32(0),
                              "Calibration Constant Compensation Flag": np.uint8(calibrated),
                              "Noise Removal Flag": np.uint8(1),
                              "State Vectors Times": state_vector_times,
                              "ECEF Satellite Position": positions, "ECEF Satellite Velocity": velocities,
                              "Ground Projection Polynomial Reference Column": REFERENCE_COLUMN,
                              "Ground Projection Polynomial Reference Range": REFERENCE_RANGE,
                              "Ground to Slant Polynomial": np.array(GROUND_TO_SLANT_POLYNOMIAL),
                              "Ellipsoid Semimajor Axis": SEMI_MAJOR_AXIS,
                              "Ellipsoid Semiminor Axis": SEMI_MINOR_AXIS})
        image = h5_file.create_dataset("IMG", data=_amplitudes(), chunks=(16, 16))
        image.attrs.update({"Column Spacing": 10.0, "Line Spacing": 10.0, "Rescaling Factor": 1.0,
                            "Line Time Interval": LINE_TIME_INTERVAL,
                            "Zero Doppler Azimuth First Time": float(_line_time(0)),
                            "Zero Doppler Azimuth Last Time": float(_line_time(SHAPE[0] - 1))})
        corners = {"Top Left": (0, 0), "Top Right": (0, SHAPE[1] - 1),
                   "Bottom Left": (SHAPE[0] - 1, 0), "Bottom Right": (SHAPE[0] - 1, SHAPE[1] - 1)}
        for name, (line, column) in corners.items():
            lons, lats, _ = _locate(line, column)
            image.attrs[f"{name} Geodetic Coordinates"] = np.array([lats[0], lons[0], 0.0])
    return filename


@pytest.fixture(scope="module")
def product_file(tmp_path_factory):
    """Create a fake COSMO-SkyMed Second Generation product."""
    return _write_product(tmp_path_factory.mktemp("csg") / FILENAME)


@pytest.fixture(scope="module")
def zipped_product_file(product_file, tmp_path_factory):
    """Get the fake product inside a zip file."""
    import fsspec

    zip_path = tmp_path_factory.mktemp("csg_zip") / "product.zip"
    with ZipFile(zip_path, "w", compression=ZIP_STORED) as zip_file:
        zip_file.write(product_file, f"product/{FILENAME}")
    return FSFile(f"product/{FILENAME}", fs=fsspec.filesystem("zip", fo=str(zip_path)))


def _query(calibration="sigma_nought", quantity="natural"):
    return DataQuery(name="measurement", polarization="hh", calibration=calibration, quantity=quantity)


def _load(filename, *queries):
    scn = Scene(filenames=[filename], reader="csg_sar_l1b_h5")
    scn.load(queries)
    return scn


def _expected_sigma_nought():
    amplitudes = _amplitudes().astype(np.float64)
    amplitudes[amplitudes == 0] = np.nan
    return amplitudes ** 2


def test_zero_doppler_geolocation():
    """Test that the located points are at the slant range, at zero Doppler, on the ellipsoid and on the right."""
    lines, columns = np.array([0.0, 20.0, 39.0]), np.array([0.0, 30.0, 59.0])
    lons, lats, incidence_angles = _locate(lines, columns)
    points = np.stack(GEODETIC_TO_ECEF.transform(lons, lats, np.zeros(3)), axis=-1)
    positions, velocities = _satellite_state(_line_time(lines))
    look_vectors = points - positions
    np.testing.assert_allclose(np.linalg.norm(look_vectors, axis=1), _slant_range(columns), atol=1e-3)
    np.testing.assert_allclose(np.sum(look_vectors * velocities, axis=1), 0, atol=1)
    assert np.all(lons > 0)
    assert np.all(np.diff(incidence_angles) > 0)
    earth_radius = np.linalg.norm(points, axis=1)
    cos_incidence = ((ORBIT_RADIUS ** 2 - earth_radius ** 2 - _slant_range(columns) ** 2)
                     / (2 * earth_radius * _slant_range(columns)))
    np.testing.assert_allclose(incidence_angles, np.rad2deg(np.arccos(cos_incidence)), atol=0.2)


def test_sigma_nought_is_the_squared_amplitude(product_file):
    """Test that the squared amplitudes are provided as sigma nought, with invalid pixels masked."""
    query = _query()
    data = _load(product_file, query)[query]
    assert data.dtype == np.float32
    assert data.dims == ("y", "x")
    assert data.attrs["units"] == "1"
    assert np.isnan(data.values[0, 0])
    np.testing.assert_allclose(data.values, _expected_sigma_nought(), rtol=1e-6)


@pytest.mark.parametrize(("calibration", "function"), [("gamma", np.cos), ("beta_nought", np.sin)])
def test_gamma_and_beta_nought_are_derived_with_the_incidence_angle(product_file, calibration, function):
    """Test that gamma and beta nought are computed from sigma nought and the incidence angle."""
    query = _query(calibration)
    data = _load(product_file, query)[query]
    _, _, incidence_angles = _locate(np.full(SHAPE[1], (SHAPE[0] - 1) / 2), np.arange(SHAPE[1]))
    np.testing.assert_allclose(data.values, _expected_sigma_nought() / function(np.deg2rad(incidence_angles)),
                               rtol=1e-4)


def test_decibels(product_file):
    """Test that the data can be provided in dB."""
    query = _query(quantity="dB")
    data = _load(product_file, query)[query]
    assert data.attrs["units"] == "dB"
    np.testing.assert_allclose(data.values, 10 * np.log10(_expected_sigma_nought()), rtol=1e-5)


def test_uncalibrated_products_are_not_supported(tmp_path):
    """Test that products without the calibration constant applied cannot be loaded."""
    product_file = _write_product(tmp_path / FILENAME, calibrated=0)
    scn = Scene(filenames=[product_file], reader="csg_sar_l1b_h5")
    with pytest.raises(NotImplementedError, match="calibration constant"):
        scn.load([_query()])


def test_metadata(product_file):
    """Test the metadata of the data."""
    query = _query()
    scn = _load(product_file, query)
    data = scn[query]
    assert data.attrs["platform_name"] == "CSG-1"
    assert data.attrs["sensor"] == "sar"
    assert data.attrs["orbit_direction"] == "Ascending"
    assert data.attrs["start_time"] == dt.datetime(2026, 12, 1, 3, 39)
    assert data.attrs["end_time"] == dt.datetime(2026, 12, 1, 3, 39, 0, 58500)
    assert data.attrs["resolution"] == 10
    measurement_ids = [data_id for data_id in scn.available_dataset_ids() if data_id["name"] == "measurement"]
    assert {data_id["polarization"] for data_id in measurement_ids} == {"hh"}


def test_geolocation(product_file):
    """Test that the longitudes and latitudes are those of the zero-Doppler geolocation of the pixels."""
    query = _query()
    area = _load(product_file, query)[query].attrs["area"]
    lons, lats = area.get_lonlats()
    assert lons.shape == SHAPE
    lines, columns = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
    expected_lons, expected_lats, _ = _locate(lines.ravel(), columns.ravel())
    np.testing.assert_allclose(lons.ravel(), expected_lons, atol=1e-7)
    np.testing.assert_allclose(lats.ravel(), expected_lats, atol=1e-7)


def test_ground_control_points(product_file):
    """Test that the area carries the ground control points needed to save the data without resampling."""
    import rasterio

    query = _query()
    area = _load(product_file, query)[query].attrs["area"]
    gcps = area.lons.attrs["gcps"]
    assert area.lons.attrs["crs"] == rasterio.crs.CRS.from_epsg(4326)
    assert len(gcps) == 21 * 21
    assert (gcps[0].row, gcps[0].col) == (0.5, 0.5)
    assert (gcps[-1].row, gcps[-1].col) == (SHAPE[0] - 0.5, SHAPE[1] - 0.5)
    expected_lons, expected_lats, _ = _locate([0, SHAPE[0] - 1], [0, SHAPE[1] - 1])
    np.testing.assert_allclose([gcps[0].x, gcps[-1].x], expected_lons)
    np.testing.assert_allclose([gcps[0].y, gcps[-1].y], expected_lats)


def test_loading_is_lazy(product_file):
    """Test that nothing is computed at load time."""
    with dask.config.set(scheduler=CustomScheduler(max_computes=0)):
        scn = _load(product_file, _query("gamma", "dB"))
    assert scn[_query("gamma", "dB")].shape == SHAPE


def test_reading_from_a_zip_file(zipped_product_file, product_file):
    """Test that the product can be read from an archive through fsspec."""
    query = _query("gamma", "dB")
    data = _load(zipped_product_file, query)[query]
    expected = _load(product_file, query)[query]
    np.testing.assert_array_equal(data.values, expected.values)
    np.testing.assert_array_equal(data.attrs["area"].lons, expected.attrs["area"].lons)
