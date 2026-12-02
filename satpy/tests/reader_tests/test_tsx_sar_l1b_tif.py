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
"""Tests for the TerraSAR-X, TanDEM-X and PAZ reader."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path
# - tmp_path_factory

import datetime as dt
import tarfile

import dask
import numpy as np
import pytest
from pyproj import Transformer

from satpy import Scene
from satpy.dataset import DataQuery
from satpy.readers.core.remote import FSFile
from satpy.tests.utils import CustomScheduler

pytest.importorskip("geotiepoints")
rasterio = pytest.importorskip("rasterio")
pytest.importorskip("rioxarray")
optimize = pytest.importorskip("scipy.optimize")

PRODUCT_NAME = "TSX1_SAR__GEC_RE___SC_D_SRA_20261130T044857_20261130T044926"
SHAPE = (30, 20)
PIXEL_SIZE = 5000.0
UPPER_LEFT = (350000.0, 7275000.0)
EPSG = 32635
AVERAGE_HEIGHT = 65.0
CALIBRATION_FACTORS = {"HH": 1.1e-5, "HV": 1.3e-5}
START_TIME = dt.datetime(2026, 11, 30, 4, 48, 57, 617000)
ORBIT_RADIUS = 6.89e6
ANGULAR_SPEED = 7600 / ORBIT_RADIUS
ORBIT_LONGITUDE = np.deg2rad(35.0)
START_ARGUMENT = np.deg2rad(66.0)

product_xml = """<?xml version="1.0" encoding="UTF-8"?>
<level1Product>
  <productComponents>
{image_data}  </productComponents>
  <productInfo>
    <missionInfo>
      <mission>TSX-1</mission>
      <orbitDirection>DESCENDING</orbitDirection>
    </missionInfo>
    <acquisitionInfo>
      <polarisationMode>DUAL</polarisationMode>
      <polarisationList>
        <polLayer>HH</polLayer>
        <polLayer>HV</polLayer>
      </polarisationList>
    </acquisitionInfo>
    <productVariantInfo>
      <productVariant>{variant}</productVariant>
      <projection>{projection}</projection>
      <radiometricCorrection>CALIBRATED</radiometricCorrection>
    </productVariantInfo>
    <imageDataInfo>
      <pixelValueID>RADAR BRIGHTNESS</pixelValueID>
      <imageRaster>
        <numberOfRows>{rows}</numberOfRows>
        <numberOfColumns>{columns}</numberOfColumns>
        <rowSpacing units="m">{pixel_size:.17E}</rowSpacing>
        <columnSpacing units="m">{pixel_size:.17E}</columnSpacing>
      </imageRaster>
    </imageDataInfo>
    <sceneInfo>
      <start>
        <timeUTC>2026-11-30T04:48:57.617000Z</timeUTC>
      </start>
      <stop>
        <timeUTC>2026-11-30T04:49:26.615583Z</timeUTC>
      </stop>
      <sceneAverageHeight>{height:.17E}</sceneAverageHeight>
    </sceneInfo>
  </productInfo>
  <calibration>
{calibration_constants}  </calibration>
  <platform>
    <orbit>
{state_vectors}    </orbit>
  </platform>
</level1Product>
"""

image_data_xml = """    <imageData layerIndex="{index}">
      <polLayer>{polarization}</polLayer>
    </imageData>
"""

calibration_constant_xml = """    <calibrationConstant layerIndex="{index}">
      <polLayer>{polarization}</polLayer>
      <calFactor>{factor:.17E}</calFactor>
    </calibrationConstant>
"""

state_vector_xml = """      <stateVec maneuver="NO" num="{num}" qualInd="1">
        <timeUTC>{time}</timeUTC>
        <posX>{state[0]:.17E}</posX>
        <posY>{state[1]:.17E}</posY>
        <posZ>{state[2]:.17E}</posZ>
        <velX>{state[3]:.17E}</velX>
        <velY>{state[4]:.17E}</velY>
        <velZ>{state[5]:.17E}</velZ>
      </stateVec>
"""


def _satellite_state(seconds):
    """Get the position and velocity of a satellite going south on a circular orbit, seconds after the start time."""
    argument = START_ARGUMENT - ANGULAR_SPEED * seconds
    equatorial = np.array([np.cos(ORBIT_LONGITUDE), np.sin(ORBIT_LONGITUDE), 0])
    polar = np.array([0, 0, 1])
    position = ORBIT_RADIUS * (np.cos(argument) * equatorial + np.sin(argument) * polar)
    velocity = ORBIT_RADIUS * ANGULAR_SPEED * (np.sin(argument) * equatorial - np.cos(argument) * polar)
    return np.concatenate([position, velocity])


def _digital_numbers(polarization):
    digital_numbers = np.arange(SHAPE[0] * SHAPE[1], dtype=np.uint16).reshape(SHAPE) * 3 + 100
    if polarization == "HV":
        digital_numbers //= 4
    digital_numbers[:2, :3] = 0
    return digital_numbers


def _write_product(product_dir, variant="GEC", projection="MAP"):
    (product_dir / "IMAGEDATA").mkdir(parents=True)
    state_vectors = "".join(
        state_vector_xml.format(num=num + 1, time=(START_TIME + dt.timedelta(seconds=seconds)).isoformat(),
                                state=_satellite_state(seconds))
        for num, seconds in enumerate(range(-45, 90, 10)))
    xml = product_xml.format(
        image_data="".join(image_data_xml.format(index=index + 1, polarization=polarization)
                           for index, polarization in enumerate(CALIBRATION_FACTORS)),
        calibration_constants="".join(calibration_constant_xml.format(index=index + 1, polarization=polarization,
                                                                      factor=factor)
                                      for index, (polarization, factor) in enumerate(CALIBRATION_FACTORS.items())),
        variant=variant, projection=projection, rows=SHAPE[0], columns=SHAPE[1], pixel_size=PIXEL_SIZE,
        height=AVERAGE_HEIGHT, state_vectors=state_vectors)
    (product_dir / (PRODUCT_NAME + ".xml")).write_text(xml)
    transform = rasterio.transform.from_origin(*UPPER_LEFT, PIXEL_SIZE, PIXEL_SIZE)
    for polarization in CALIBRATION_FACTORS:
        with rasterio.open(product_dir / "IMAGEDATA" / f"IMAGE_{polarization}_SRA_wide_005.tif", "w", driver="GTiff",
                           height=SHAPE[0], width=SHAPE[1], count=1, dtype=np.uint16,
                           crs=rasterio.crs.CRS.from_epsg(EPSG), transform=transform) as tiff_file:
            tiff_file.write(_digital_numbers(polarization), 1)
    return product_dir


def _product_files(product_dir):
    return sorted(path for path in product_dir.rglob("*") if path.is_file())


@pytest.fixture(scope="module")
def product_dir(tmp_path_factory):
    """Create a fake TerraSAR-X GEC product."""
    return _write_product(tmp_path_factory.mktemp("tsx") / PRODUCT_NAME)


@pytest.fixture(scope="module")
def product_files(product_dir):
    """Get the files of the fake TerraSAR-X product."""
    return _product_files(product_dir)


@pytest.fixture(scope="module")
def tarred_product_files(product_dir, tmp_path_factory):
    """Get the files of the fake TerraSAR-X product inside a tar file."""
    import fsspec

    tar_path = tmp_path_factory.mktemp("tsx_tar") / "SO_000192557_0001_1.tar"
    with tarfile.open(tar_path, "w") as tar_file:
        tar_file.add(product_dir, f"order/TSX-1.SAR.L1B/{PRODUCT_NAME}")
    tar_fs = fsspec.filesystem("tar", fo=str(tar_path))
    return [FSFile(filename, fs=tar_fs) for filename in tar_fs.find("/")]


def _query(polarization="hh", calibration="gamma", quantity="natural"):
    return DataQuery(name="measurement", polarization=polarization, calibration=calibration, quantity=quantity)


def _load(files, *queries):
    scn = Scene(filenames=files, reader="tsx_sar_l1b_tif")
    scn.load(queries)
    return scn


def _expected_beta_nought(polarization):
    digital_numbers = _digital_numbers(polarization.upper()).astype(np.float64)
    digital_numbers[digital_numbers == 0] = np.nan
    return CALIBRATION_FACTORS[polarization.upper()] * digital_numbers ** 2


def _expected_incidence_angles():
    """Compute the incidence angles (in radians) from the position of the satellite when closest to each pixel."""
    x_coords = UPPER_LEFT[0] + (np.arange(SHAPE[1]) + 0.5) * PIXEL_SIZE
    y_coords = UPPER_LEFT[1] - (np.arange(SHAPE[0]) + 0.5) * PIXEL_SIZE
    x_coords, y_coords = np.meshgrid(x_coords, y_coords)
    lons, lats = Transformer.from_crs(EPSG, "EPSG:4326", always_xy=True).transform(x_coords, y_coords)
    points = np.stack(Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True).transform(
        lons, lats, np.full(SHAPE, AVERAGE_HEIGHT)), axis=-1)
    lons, lats = np.deg2rad(lons), np.deg2rad(lats)
    normals = np.stack([np.cos(lats) * np.cos(lons), np.cos(lats) * np.sin(lons), np.sin(lats)], axis=-1)
    angles = np.empty(SHAPE)
    for index in np.ndindex(SHAPE):
        closest_time = optimize.minimize_scalar(
            lambda seconds, point=points[index]: np.linalg.norm(_satellite_state(seconds)[:3] - point),
            bounds=(-45, 85), options={"xatol": 1e-9}).x
        to_satellite = _satellite_state(closest_time)[:3] - points[index]
        angles[index] = np.arccos(np.dot(normals[index], to_satellite) / np.linalg.norm(to_satellite))
    return angles


@pytest.mark.parametrize("polarization", ["hh", "hv"])
def test_beta_nought_is_the_squared_digital_number_times_the_calibration_factor(product_files, polarization):
    """Test the calibration to beta nought."""
    query = _query(polarization, "beta_nought")
    data = _load(product_files, query)[query]
    assert data.dtype == np.float32
    assert data.dims == ("y", "x")
    assert data.attrs["units"] == "1"
    values = data.values
    assert np.isnan(values[:2, :3]).all()
    np.testing.assert_allclose(values, _expected_beta_nought(polarization), rtol=1e-6)


@pytest.mark.parametrize(("calibration", "function"), [("sigma_nought", np.sin), ("gamma", np.tan)])
def test_sigma_nought_and_gamma_are_derived_with_the_incidence_angle(product_files, calibration, function):
    """Test the calibration to sigma nought and gamma."""
    query = _query("hh", calibration)
    data = _load(product_files, query)[query]
    angles = _expected_incidence_angles()
    assert 20 < np.rad2deg(angles.min()) < np.rad2deg(angles.max()) - 5 < 55
    assert data.dtype == np.float32
    np.testing.assert_allclose(data.values, _expected_beta_nought("hh") * function(angles), rtol=1e-5)


def test_decibels(product_files):
    """Test the conversion to decibels."""
    query = _query("hv", "beta_nought", "dB")
    data = _load(product_files, query)[query]
    assert data.dtype == np.float32
    assert data.attrs["units"] == "dB"
    np.testing.assert_allclose(data.values, 10 * np.log10(_expected_beta_nought("hv")), rtol=1e-5)


def test_metadata(product_files):
    """Test the metadata of the data."""
    query = _query()
    data = _load(product_files, query)[query]
    assert data.attrs["platform_name"] == "TerraSAR-X"
    assert data.attrs["sensor"] == "sar"
    assert data.attrs["orbit_direction"] == "Descending"
    assert data.attrs["start_time"] == START_TIME
    assert data.attrs["end_time"] == dt.datetime(2026, 11, 30, 4, 49, 26, 615583)
    assert data.attrs["resolution"] == PIXEL_SIZE


def test_area_is_the_map_projection_of_the_image(product_files):
    """Test that the area of the data is the georeferencing of the image."""
    query = _query()
    area = _load(product_files, query)[query].attrs["area"]
    assert area.crs.to_epsg() == EPSG
    assert area.shape == SHAPE
    np.testing.assert_allclose(area.area_extent, (UPPER_LEFT[0], UPPER_LEFT[1] - SHAPE[0] * PIXEL_SIZE,
                                                  UPPER_LEFT[0] + SHAPE[1] * PIXEL_SIZE, UPPER_LEFT[1]))


def test_only_the_polarizations_of_the_product_are_available(product_files):
    """Test that the available datasets match the content of the product."""
    scn = _load(product_files)
    assert scn.available_dataset_names() == ["measurement"]
    assert {data_id["polarization"] for data_id in scn.available_dataset_ids()} == {"hh", "hv"}
    assert {data_id["resolution"] for data_id in scn.available_dataset_ids()} == {PIXEL_SIZE}


def test_products_in_radar_geometry_are_not_supported(tmp_path):
    """Test that the products that are not geocoded are refused."""
    files = _product_files(_write_product(tmp_path / PRODUCT_NAME, variant="MGD", projection="GROUNDRANGE"))
    with pytest.raises(NotImplementedError, match="MGD"):
        _load(files)


def test_loading_is_lazy(product_files):
    """Test that nothing is computed at load time, in particular for comparing the areas of the polarizations."""
    with dask.config.set(scheduler=CustomScheduler(max_computes=0)):
        scn = _load(product_files, _query("hh", quantity="dB"), _query("hv", quantity="dB"), "sar-ice-log")
    assert scn["sar-ice-log"].shape == (3, *SHAPE)
    assert scn["sar-ice-log"].attrs["area"] == scn[_query("hh", quantity="dB")].attrs["area"]


def test_reading_from_a_tar_file(tarred_product_files, product_files):
    """Test that the product can be read from an archive through fsspec."""
    query = _query("hv", quantity="dB")
    data = _load(tarred_product_files, query)[query]
    expected = _load(product_files, query)[query]
    np.testing.assert_array_equal(data.values, expected.values)
    assert data.attrs["area"] == expected.attrs["area"]
    assert data.attrs["start_time"] == expected.attrs["start_time"]
