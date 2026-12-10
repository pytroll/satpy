"""Tests for the utilities shared by the SAR readers."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path

import datetime as dt
import gc
from functools import partial
from unittest import mock
from zipfile import ZIP_DEFLATED, ZipFile

import dask
import numpy as np
import pytest

from satpy.readers.core.remote import FSFile

pytest.importorskip("geotiepoints")
pytest.importorskip("rasterio")

from satpy.readers.core.sar import (  # noqa: E402
    ProductPartFileHandler,
    calibrate_with_factors,
    digital_numbers_to_intensity,
    full_width_chunks,
    get_units,
    grid_tie_points,
    open_geotiff,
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


def _write_geotiff(filename, **creation_options):
    import rasterio

    data = np.arange(60 * 40, dtype=np.uint16).reshape(60, 40)
    with rasterio.open(filename, "w", driver="GTiff", height=60, width=40, count=1, dtype="uint16",
                       crs="EPSG:32633", transform=rasterio.transform.from_origin(500000, 7000000, 15, 15),
                       **creation_options) as tiff:
        tiff.write(data, 1)
    return data


@pytest.fixture
def zipped_geotiff(tmp_path):
    """Create a geotiff file in a compressed zip archive, and return it as an fsspec file with its data."""
    from fsspec.implementations.zip import ZipFileSystem

    data = _write_geotiff(tmp_path / "image.tif")
    with ZipFile(tmp_path / "image.zip", "w", compression=ZIP_DEFLATED) as zip_file:
        zip_file.write(tmp_path / "image.tif", "image.tif")
    return FSFile("image.tif", ZipFileSystem(tmp_path / "image.zip")), data


def test_open_geotiff_from_a_local_file(tmp_path):
    """Test opening a local geotiff file lazily, with its georeferencing."""
    data = _write_geotiff(tmp_path / "image.tif")
    image = open_geotiff(tmp_path / "image.tif", ((30, 30), (40,)))
    assert image.dims == ("y", "x")
    assert image.chunks == ((30, 30), (40,))
    assert image.rio.crs.to_epsg() == 32633
    np.testing.assert_array_equal(image.compute(), data)


def test_open_geotiff_uses_the_blocks_of_the_file_as_default_chunks(tmp_path):
    """Test that the default chunks are aligned with the blocks of the file."""
    _write_geotiff(tmp_path / "image.tif", blockysize=10)
    with dask.config.set({"array.chunk-size": "4kiB"}):
        image = open_geotiff(tmp_path / "image.tif")
    assert image.chunks == ((20, 20, 20), (40,))


def test_open_geotiff_reads_archive_members_only_once(zipped_geotiff):
    """Test that a file from an archive is read once, whatever the number of chunks and reading threads."""
    fs_file, data = zipped_geotiff
    with mock.patch.object(FSFile, "open", autospec=True, side_effect=FSFile.open) as open_file:
        image = open_geotiff(fs_file, ((10,) * 6, (40,)))
        result = image.data.compute(scheduler="threads", num_workers=4)
    np.testing.assert_array_equal(result, data)
    assert open_file.call_count == 1
    assert image.rio.crs.to_epsg() == 32633


def test_open_geotiff_from_an_archive_can_be_computed_from_the_dask_array_alone(zipped_geotiff):
    """Test that the dask array keeps what it needs to be computed."""
    fs_file, data = zipped_geotiff
    array = open_geotiff(fs_file).data
    del fs_file
    gc.collect()
    np.testing.assert_array_equal(array.compute(), data)
