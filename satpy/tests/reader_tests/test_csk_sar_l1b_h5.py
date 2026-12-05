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
"""Tests for the COSMO-SkyMed (first generation) reader."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path_factory

import datetime as dt

import numpy as np
import pytest

from satpy import Scene
from satpy.dataset import DataQuery

h5py = pytest.importorskip("h5py")
pytest.importorskip("geotiepoints")
pytest.importorskip("rasterio")

from satpy.tests.reader_tests import test_csg_sar_l1b_h5 as csg  # noqa: E402

FILENAME = "CSKS2_DGM_B_HR_01_HH_RA_FF_20261203033857_20261203033927.h5"
RESCALING_FACTOR = 2.0e12
REFERENCE_SLANT_RANGE = 780000.0
REFERENCE_INCIDENCE_ANGLE = 40.0
POWER_TO_SIGMA_NOUGHT = (REFERENCE_SLANT_RANGE ** 4 * np.sin(np.deg2rad(REFERENCE_INCIDENCE_ANGLE))
                         / RESCALING_FACTOR ** 2)


def _slant_range(column):
    return csg.REFERENCE_RANGE + np.polynomial.polynomial.polyval(np.asarray(column, dtype=float),
                                                                  csg.GROUND_TO_SLANT_POLYNOMIAL)


def _digital_numbers():
    """Create fake digital numbers, with an invalid pixel."""
    digital_numbers = (500 + 10 * np.arange(csg.SHAPE[0] * csg.SHAPE[1])).reshape(csg.SHAPE).astype(np.uint16)
    digital_numbers[0, 0] = 0
    return digital_numbers


def _write_product(filename, scansar=True, compensation="ACQUISITION"):
    """Write a fake COSMO-SkyMed ground range product."""
    state_vector_times = csg.FIRST_LINE_TIME + 10.0 * np.arange(-2, 3)
    positions, velocities = csg._satellite_state(state_vector_times)
    with h5py.File(filename, "w") as h5_file:
        h5_file.attrs.update({"Satellite ID": np.bytes_("CSKS2"),
                              "Orbit Direction": np.bytes_("ASCENDING"), "Look Side": np.bytes_("RIGHT"),
                              "Reference UTC": np.bytes_("2026-12-03 00:00:00.000000000"),
                              "Projection ID": np.bytes_("GROUND RANGE/AZIMUTH"),
                              "Image Scale": np.bytes_("LINEAR"), "Invalid Value": np.float32(0),
                              "Calibration Constant Compensation Flag": np.uint8(1),
                              "Rescaling Factor": RESCALING_FACTOR,
                              "Range Spreading Loss Compensation Geometry": np.bytes_(compensation),
                              "Reference Slant Range": REFERENCE_SLANT_RANGE,
                              "Reference Slant Range Exponent": 2.0,
                              "Incidence Angle Compensation Geometry": np.bytes_(compensation),
                              "Reference Incidence Angle": REFERENCE_INCIDENCE_ANGLE,
                              "State Vectors Times": state_vector_times,
                              "ECEF Satellite Position": positions, "ECEF Satellite Velocity": velocities,
                              "Ground Projection Polynomial Reference Range": csg.REFERENCE_RANGE,
                              "Ground to Slant Polynomial": np.array(csg.GROUND_TO_SLANT_POLYNOMIAL),
                              "Ellipsoid Semimajor Axis": csg.SEMI_MAJOR_AXIS,
                              "Ellipsoid Semiminor Axis": csg.SEMI_MINOR_AXIS})
        subswath = h5_file.create_group("S01")
        subswath.attrs["Polarisation"] = np.bytes_("HH")
        image = (h5_file if scansar else subswath).create_dataset("MBI", data=_digital_numbers(), chunks=(16, 16))
        image.attrs.update({"Column Spacing": 50.0, "Line Spacing": 50.0,
                            "Zero Doppler Azimuth First Time": float(csg._line_time(0)),
                            "Zero Doppler Azimuth Last Time": float(csg._line_time(csg.SHAPE[0] - 1))})
        corners = {"Top Left": (0, 0), "Top Right": (0, csg.SHAPE[1] - 1),
                   "Bottom Left": (csg.SHAPE[0] - 1, 0), "Bottom Right": (csg.SHAPE[0] - 1, csg.SHAPE[1] - 1)}
        for name, (line, column) in corners.items():
            lons, lats, _ = _locate(line, column)
            image.attrs[f"{name} Geodetic Coordinates"] = np.array([lats[0], lons[0], 0.0])
    return filename


def _locate(lines, columns):
    """Locate pixels of the fake image, with the ground to slant polynomial starting at the first column."""
    return csg._locate(lines, np.atleast_1d(columns) + csg.REFERENCE_COLUMN)


@pytest.fixture(scope="module")
def product_file(tmp_path_factory):
    """Create a fake COSMO-SkyMed ScanSAR product."""
    return _write_product(tmp_path_factory.mktemp("csk") / FILENAME)


def _query(calibration="sigma_nought", quantity="natural"):
    return DataQuery(name="measurement", polarization="hh", calibration=calibration, quantity=quantity)


def _load(filename, *queries):
    scene = Scene(filenames=[filename], reader="csk_sar_l1b_h5")
    scene.load(list(queries))
    return scene


def _expected_sigma_nought(factor=POWER_TO_SIGMA_NOUGHT):
    digital_numbers = _digital_numbers().astype(np.float64)
    digital_numbers[0, 0] = np.nan
    return digital_numbers ** 2 * factor


def test_sigma_nought_removes_the_scaling_and_the_reference_compensations(product_file):
    """Test the calibration to sigma nought."""
    query = _query()
    data = _load(product_file, query)[query]
    assert data.dtype == np.float32
    assert data.shape == csg.SHAPE
    np.testing.assert_allclose(data.values, _expected_sigma_nought(), rtol=1e-5)
    assert np.isnan(data.values[0, 0])


def test_sigma_nought_without_compensations(tmp_path):
    """Test that the reference range and incidence angle are used only when the compensations were applied."""
    filename = _write_product(tmp_path / FILENAME, compensation="NONE")
    query = _query()
    data = _load(filename, query)[query]
    np.testing.assert_allclose(data.values, _expected_sigma_nought(1 / RESCALING_FACTOR ** 2), rtol=1e-5)


def test_gamma_is_derived_with_the_incidence_angle(product_file):
    """Test the calibration to gamma."""
    query = _query("gamma", "dB")
    data = _load(product_file, query)[query]
    _, _, incidence_angles = _locate(np.zeros(csg.SHAPE[1]), np.arange(csg.SHAPE[1]))
    expected = 10 * np.log10(_expected_sigma_nought() / np.cos(np.deg2rad(incidence_angles)))
    np.testing.assert_allclose(data.values, expected, rtol=1e-4, atol=1e-4)
    assert data.attrs["units"] == "dB"


def test_stripmap_products_have_the_image_in_the_subswath_group(tmp_path):
    """Test reading a product with the image in the subswath group."""
    filename = _write_product(tmp_path / FILENAME, scansar=False)
    query = _query()
    data = _load(filename, query)[query]
    np.testing.assert_allclose(data.values, _expected_sigma_nought(), rtol=1e-5)


def test_metadata(product_file):
    """Test the metadata of the data."""
    query = _query()
    scene = _load(product_file, query)
    data = scene[query]
    assert data.attrs["platform_name"] == "CSK-2"
    assert data.attrs["sensor"] == "sar"
    assert data.attrs["orbit_direction"] == "Ascending"
    assert data.attrs["polarization"] == "hh"
    assert data.attrs["resolution"] == 50.0
    start_time = dt.datetime(2026, 12, 3) + dt.timedelta(seconds=float(csg._line_time(0)))
    assert abs(data.attrs["start_time"] - start_time) < dt.timedelta(microseconds=2)
    assert {dataid["polarization"] for dataid in scene.available_dataset_ids()} == {"hh"}


def test_geolocation(product_file):
    """Test the geolocation of the data."""
    query = _query()
    data = _load(product_file, query)[query]
    area = data.attrs["area"]
    lines, columns = (grid.ravel() for grid in np.mgrid[0:csg.SHAPE[0]:13, 0:csg.SHAPE[1]:19])
    expected_lons, expected_lats, _ = _locate(lines, columns)
    np.testing.assert_allclose(area.lons.values[lines, columns], expected_lons, atol=1e-5)
    np.testing.assert_allclose(area.lats.values[lines, columns], expected_lats, atol=1e-5)
    assert len(area.lons.attrs["gcps"]) == 21 * 21
    assert area.lons.attrs["crs"].to_epsg() == 4326
