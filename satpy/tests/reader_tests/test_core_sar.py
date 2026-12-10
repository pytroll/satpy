"""Tests for the utilities shared by the SAR readers."""

import datetime as dt
import os
import tarfile
import zipfile
from functools import partial
from unittest import mock

import fsspec
import numpy as np
import pytest

pytest.importorskip("geotiepoints")
rasterio = pytest.importorskip("rasterio")

from satpy.readers.core.remote import FSFile  # noqa: E402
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


def _write_geotiff(filename):
    data = np.arange(60 * 40, dtype=np.uint16).reshape(60, 40)
    with rasterio.open(filename, "w", driver="GTiff", height=60, width=40, count=1, dtype="uint16", blockysize=10,
                       crs="EPSG:4326", transform=rasterio.transform.from_origin(10, 60, 0.01, 0.01)) as dst:
        dst.write(data, 1)
    return data


def _make_zip(tmp_path, tif_filename):
    with zipfile.ZipFile(tmp_path / "product.zip", "w") as archive:
        archive.write(tif_filename, "product/image.tif")
    return fsspec.filesystem("zip", fo=os.fspath(tmp_path / "product.zip"))


def _make_tar_gz(tmp_path, tif_filename):
    with tarfile.open(tmp_path / "product.tar.gz", "w:gz") as archive:
        archive.add(tif_filename, "product/image.tif")
    return fsspec.filesystem("tar", fo=os.fspath(tmp_path / "product.tar.gz"))


@pytest.mark.parametrize("make_archive", [_make_zip, _make_tar_gz])
def test_open_geotiff_reads_from_local_archive_without_copying_the_file(tmp_path, make_archive):
    """Test that a geotiff in a local archive is read by gdal directly, without copies in memory or on disk."""
    expected = _write_geotiff(tmp_path / "image.tif")
    filesystem = make_archive(tmp_path, tmp_path / "image.tif")
    archive_name = os.path.basename(filesystem.of.path)
    fsfile = FSFile("product/image.tif", fs=filesystem)
    with mock.patch.object(rasterio.MemoryFile, "__init__", autospec=True,
                           side_effect=rasterio.MemoryFile.__init__) as memory_file:
        image = open_geotiff(fsfile)
        np.testing.assert_array_equal(image.compute(), expected)
    memory_file.assert_not_called()
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(["image.tif", archive_name])


def test_open_geotiff_reads_other_file_objects(tmp_path):
    """Test that a geotiff that gdal can't reach by name is still read."""
    expected = _write_geotiff(tmp_path / "image.tif")
    filesystem = fsspec.filesystem("memory")
    filesystem.put_file(os.fspath(tmp_path / "image.tif"), "/sar_test/image.tif")
    image = open_geotiff(FSFile("/sar_test/image.tif", fs=filesystem), chunks=(30, 40))
    np.testing.assert_array_equal(image.compute(), expected)
    filesystem.rm("/sar_test", recursive=True)


def test_open_geotiff_reads_from_archives_gdal_cannot_read(tmp_path):
    """Test that a geotiff with a long name in a pax tar file, which gdal can't find, is still read."""
    expected = _write_geotiff(tmp_path / "image.tif")
    member = "product/" + "long_directory_name/" * 6 + "image.tif"
    with tarfile.open(tmp_path / "product.tar", "w", format=tarfile.PAX_FORMAT) as archive:
        archive.add(tmp_path / "image.tif", member)
    fsfile = FSFile(member, fs=fsspec.filesystem("tar", fo=os.fspath(tmp_path / "product.tar")))
    np.testing.assert_array_equal(open_geotiff(fsfile).compute(), expected)
