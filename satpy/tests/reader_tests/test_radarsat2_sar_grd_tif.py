#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2022-2026 Satpy developers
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
"""Tests for the RADARSAT-2 reader."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path_factory

import datetime as dt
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

PRODUCT_NAME = "RS2_20220114_045216_0076_SCWA_HHHV_SGF_948791_1370_46579936"
SHAPE = (30, 20)
TIE_LINES = [0, 14.5, 29]
TIE_PIXELS = [0, 9.5, 19]
OFFSETS = {"Beta": 0.0, "Sigma": 0.0, "Gamma": 250.0}
NOISE_PIXELS = [2, 7, 12, 17]
NOISE_LEVELS = {"Beta": [-25.5, -26.5, -26.0, -25.0], "Sigma": [-27.0, -28.0, -27.5, -26.5],
                "Gamma": [-26.0, -27.0, -26.5, -25.5]}
NOISE_NAMES = {"Beta": "Beta Nought", "Sigma": "Sigma Nought", "Gamma": "Gamma"}

product_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<product xmlns="http://www.rsi.ca/rs2/prod/xml/schemas">
  <sourceAttributes>
    <satellite>RADARSAT-2</satellite>
    <sensor>SAR</sensor>
    <beamModeMnemonic>SCWA</beamModeMnemonic>
    <radarParameters>
      <acquisitionType>ScanSAR Wide</acquisitionType>
      <polarizations>HH HV</polarizations>
{noise_levels}    </radarParameters>
    <orbitAndAttitude>
      <orbitInformation>
        <passDirection>Descending</passDirection>
      </orbitInformation>
    </orbitAndAttitude>
  </sourceAttributes>
  <imageGenerationParameters>
    <sarProcessingInformation>
      <zeroDopplerTimeFirstLine>{first_line_time}</zeroDopplerTimeFirstLine>
      <zeroDopplerTimeLastLine>{last_line_time}</zeroDopplerTimeLastLine>
    </sarProcessingInformation>
  </imageGenerationParameters>
  <imageAttributes>
    <rasterAttributes>
      <numberOfSamplesPerLine>{pixels}</numberOfSamplesPerLine>
      <numberOfLines>{lines}</numberOfLines>
      <sampledPixelSpacing units="m">5.00000000e+01</sampledPixelSpacing>
      <sampledLineSpacing units="m">5.00000000e+01</sampledLineSpacing>
      <lineTimeOrdering>Increasing</lineTimeOrdering>
      <pixelTimeOrdering>Decreasing</pixelTimeOrdering>
    </rasterAttributes>
    <geographicInformation>
      <geolocationGrid>{tie_points}
      </geolocationGrid>
    </geographicInformation>
  </imageAttributes>
</product>
"""

tie_point_xml = """
        <imageTiePoint>
          <imageCoordinate>
            <line>{line:.8e}</line>
            <pixel>{pixel:.8e}</pixel>
          </imageCoordinate>
          <geodeticCoordinate>
            <latitude units="deg">{lat:.15e}</latitude>
            <longitude units="deg">{lon:.15e}</longitude>
            <height units="m">3.273301696777344e+02</height>
          </geodeticCoordinate>
        </imageTiePoint>"""

noise_level_xml = """      <referenceNoiseLevel incidenceAngleCorrection="{calibration}">
        <pixelFirstNoiseValue>{first_pixel}</pixelFirstNoiseValue>
        <stepSize>{step}</stepSize>
        <numberOfNoiseLevelValues>{number}</numberOfNoiseLevelValues>
        <noiseLevelValues units="dB">{values}</noiseLevelValues>
      </referenceNoiseLevel>
"""

lut_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<lut copyright="RADARSAT-2 Data and Products (c) MDA Geospatial Services Inc., 2022 - All Rights Reserved.">
	<offset>{offset:e}</offset>
	<gains>{gains}</gains>
</lut>
"""


def _tie_point_lonlat(line, pixel):
    """Get the (fake) position of a tie point."""
    return 12.5 + 0.001 * pixel - 0.0002 * line, 67 - 0.0004 * line - 0.0001 * pixel


def _digital_numbers(polarization):
    """Create fake digital numbers, with a missing pixel and a pixel below the noise level."""
    start = {"HH": 8000, "HV": 3000}[polarization]
    dns = (start + 7 * np.arange(SHAPE[0] * SHAPE[1], dtype=np.uint16)).reshape(SHAPE)
    dns[0, 0] = 0
    dns[0, 1] = 100
    return dns


def _gains(lut):
    """Create fake gains, one per pixel of a line."""
    start = {"Beta": 2.41e9, "Sigma": 3.17e9, "Gamma": 2.06e9}[lut]
    return (start - 4.5e5 * np.arange(SHAPE[1])).astype(np.float32)


def _noise_levels_xml():
    """Create the xml of the fake noise levels."""
    return "".join(noise_level_xml.format(calibration=NOISE_NAMES[lut], first_pixel=NOISE_PIXELS[0],
                                          step=NOISE_PIXELS[1] - NOISE_PIXELS[0], number=len(values),
                                          values=" ".join(f"{value:.8e}" for value in values))
                   for lut, values in NOISE_LEVELS.items())


def _write_images(product_dir, tie_points):
    """Write the fake images of the product, with the tie points as ground control points."""
    gcps = [rasterio.control.GroundControlPoint(row=line + 0.5, col=pixel + 0.5, x=lon, y=lat, z=327.33)
            for line, pixel, lon, lat in tie_points]
    for polarization in ["HH", "HV"]:
        with rasterio.open(product_dir / f"imagery_{polarization}.tif", "w", driver="GTiff",
                           height=SHAPE[0], width=SHAPE[1], count=1, dtype=np.uint16, blockysize=7,
                           gcps=gcps, crs="EPSG:4326") as dst:
            dst.write(_digital_numbers(polarization), 1)


def _write_product(product_dir, first_line_time="2022-01-14T04:52:16.660284Z",
                   last_line_time="2022-01-14T04:53:32.542742Z", with_noise_levels=True):
    """Write a fake RADARSAT-2 product to disk."""
    product_dir.mkdir(parents=True)
    noise_levels = _noise_levels_xml() if with_noise_levels else ""
    tie_points = [(line, pixel, *_tie_point_lonlat(line, pixel)) for pixel in TIE_PIXELS for line in TIE_LINES]
    tie_points_xml = "".join(tie_point_xml.format(line=line, pixel=pixel, lon=lon, lat=lat)
                             for line, pixel, lon, lat in tie_points)
    (product_dir / "product.xml").write_text(product_xml.format(first_line_time=first_line_time,
                                                                last_line_time=last_line_time,
                                                                lines=SHAPE[0], pixels=SHAPE[1],
                                                                noise_levels=noise_levels,
                                                                tie_points=tie_points_xml))
    for lut, offset in OFFSETS.items():
        gains = " ".join(f"{gain:e}" for gain in _gains(lut))
        (product_dir / f"lut{lut}.xml").write_text(lut_xml.format(offset=offset, gains=gains))
    _write_images(product_dir, tie_points)
    (product_dir / "Readme.txt").write_text("Some other file.")
    return product_dir


@pytest.fixture(scope="module")
def product_dir(tmp_path_factory):
    """Create a fake RADARSAT-2 product."""
    return _write_product(tmp_path_factory.mktemp("rs2") / PRODUCT_NAME)


@pytest.fixture(scope="module")
def product_files(product_dir):
    """Get the files of the fake RADARSAT-2 product."""
    return sorted(product_dir.iterdir())


@pytest.fixture(scope="module")
def zipped_product_files(product_dir, tmp_path_factory):
    """Get the files of the fake RADARSAT-2 product inside a zip file."""
    import fsspec

    zip_path = tmp_path_factory.mktemp("rs2_zip") / (PRODUCT_NAME + ".zip")
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zip_file:
        for path in product_dir.iterdir():
            zip_file.write(path, f"{PRODUCT_NAME}/{path.name}")
    zip_fs = fsspec.filesystem("zip", fo=str(zip_path))
    return [FSFile(filename, fs=zip_fs) for filename in zip_fs.find("/")]


def _query(polarization="hh", calibration="gamma", quantity="natural"):
    return DataQuery(name="measurement", polarization=polarization, calibration=calibration, quantity=quantity)


def _expected(polarization, lut, denoised=True):
    digital_numbers = _digital_numbers(polarization.upper()).astype(np.float64)
    digital_numbers[digital_numbers == 0] = np.nan
    calibrated = (digital_numbers ** 2 + OFFSETS[lut]) / _gains(lut).astype(np.float64)
    if not denoised:
        return calibrated
    noise = np.interp(np.arange(SHAPE[1]), NOISE_PIXELS, 10 ** (np.array(NOISE_LEVELS[lut]) / 10))
    return np.clip(calibrated - noise, 0, None)


def _load(files, *queries):
    scn = Scene(filenames=files, reader="radarsat2_sar_grd_tif")
    scn.load(queries)
    return scn


@pytest.mark.parametrize(("calibration", "lut"),
                         [("gamma", "Gamma"), ("sigma_nought", "Sigma"), ("beta_nought", "Beta")])
@pytest.mark.parametrize("polarization", ["hh", "hv"])
def test_calibration(product_files, polarization, calibration, lut):
    """Test that the data is calibrated with the gains and offset of the look-up table, and denoised."""
    query = _query(polarization, calibration)
    data = _load(product_files, query)[query]
    assert data.dtype == np.float32
    assert data.dims == ("y", "x")
    assert data.attrs["units"] == "1"
    assert np.isnan(data.values[0, 0])
    assert data.values[0, 1] == 0
    np.testing.assert_allclose(data.values, _expected(polarization, lut), rtol=2e-5)


def test_decibels(product_files):
    """Test that the data can be provided in dB."""
    query = _query(quantity="dB")
    data = _load(product_files, query)[query]
    assert data.dtype == np.float32
    assert data.attrs["units"] == "dB"
    assert data.values[0, 1] == -np.inf
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(data.values, 10 * np.log10(_expected("hh", "Gamma")), rtol=2e-5)


def test_data_is_not_denoised_when_the_product_has_no_noise_levels(tmp_path):
    """Test that the data is only calibrated when the product does not provide noise levels."""
    product_dir = _write_product(tmp_path / PRODUCT_NAME, with_noise_levels=False)
    query = _query("hv")
    data = _load(sorted(product_dir.iterdir()), query)[query]
    np.testing.assert_allclose(data.values, _expected("hv", "Gamma", denoised=False), rtol=1e-6)


def test_metadata(product_files):
    """Test the metadata of the data."""
    query = _query()
    data = _load(product_files, query)[query]
    assert data.attrs["platform_name"] == "RADARSAT-2"
    assert data.attrs["sensor"] == "sar"
    assert data.attrs["orbit_direction"] == "Descending"
    assert data.attrs["start_time"] == dt.datetime(2022, 1, 14, 4, 52, 16, 660284)
    assert data.attrs["end_time"] == dt.datetime(2022, 1, 14, 4, 53, 32, 542742)
    assert data.attrs["resolution"] == 50


def test_times_with_decreasing_line_time_ordering(tmp_path):
    """Test that the start time is before the end time also when the last line is acquired first."""
    product_dir = _write_product(tmp_path / PRODUCT_NAME, first_line_time="2022-01-14T04:53:32.542742Z",
                                 last_line_time="2022-01-14T04:52:16.660284Z")
    scn = _load(sorted(product_dir.iterdir()))
    assert scn.start_time == dt.datetime(2022, 1, 14, 4, 52, 16, 660284)
    assert scn.end_time == dt.datetime(2022, 1, 14, 4, 53, 32, 542742)


def test_only_the_polarizations_of_the_product_are_available(product_files):
    """Test that the available datasets match the content of the product."""
    scn = _load(product_files)
    assert scn.available_dataset_names() == ["latitude", "longitude", "measurement"]
    measurement_ids = [data_id for data_id in scn.available_dataset_ids() if data_id["name"] == "measurement"]
    assert {data_id["polarization"] for data_id in measurement_ids} == {"hh", "hv"}
    assert {data_id["resolution"] for data_id in scn.available_dataset_ids()} == {50}


def test_geolocation(product_files):
    """Test that the longitudes and latitudes are interpolated from the tie points."""
    query = _query()
    area = _load(product_files, query)[query].attrs["area"]
    lons, lats = area.get_lonlats()
    assert lons.shape == SHAPE
    lines, pixels = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
    expected_lons, expected_lats = _tie_point_lonlat(lines, pixels)
    np.testing.assert_allclose(lons, expected_lons, atol=1e-6)
    np.testing.assert_allclose(lats, expected_lats, atol=1e-6)


def test_ground_control_points(product_files):
    """Test that the area carries the ground control points needed to save the data without resampling."""
    query = _query()
    area = _load(product_files, query)[query].attrs["area"]
    gcps = area.lons.attrs["gcps"]
    assert area.lons.attrs["crs"] == rasterio.crs.CRS.from_epsg(4326)
    with rasterio.open(product_files[0].parent / "imagery_HH.tif") as tiff_file:
        expected_gcps, _ = tiff_file.gcps
    assert len(gcps) == len(expected_gcps) == 9

    def as_tuple(gcp):
        return gcp.row, gcp.col, gcp.x, gcp.y

    np.testing.assert_allclose(sorted(as_tuple(gcp) for gcp in gcps),
                               sorted(as_tuple(gcp) for gcp in expected_gcps))


def test_loading_is_lazy_and_polarizations_share_the_area(product_files):
    """Test that nothing is computed at load time, in particular for comparing the areas of the polarizations."""
    with dask.config.set(scheduler=CustomScheduler(max_computes=0)):
        scn = _load(product_files, _query("hh", quantity="dB"), _query("hv", quantity="dB"), "sar-ice-log")
    assert scn[_query("hh", quantity="dB")].attrs["area"] is scn[_query("hv", quantity="dB")].attrs["area"]
    assert scn["sar-ice-log"].shape == (3, *SHAPE)
    assert len(scn["sar-ice-log"].attrs["area"].lons.attrs["gcps"]) == 9


def test_reading_from_a_zip_file(zipped_product_files, product_files):
    """Test that the product can be read from an archive through fsspec."""
    query = _query("hv", quantity="dB")
    data = _load(zipped_product_files, query)[query]
    expected = _load(product_files, query)[query]
    np.testing.assert_array_equal(data.values, expected.values)
    np.testing.assert_array_equal(data.attrs["area"].lons, expected.attrs["area"].lons)
    assert data.attrs["start_time"] == expected.attrs["start_time"]
