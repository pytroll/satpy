"""End-to-end tests for the UVNS reader using a synthetic product.

These tests write a small NetCDF file to disk and run it through the
real reader stack instead of mocking the backend.
"""

from datetime import datetime

import numpy as np
import pytest
import xarray as xr
from pyresample.geometry import SwathDefinition

from satpy import Scene
from satpy.readers.core.netcdf import NetCDF4FileHandler
from satpy.readers.uvns import UVNSFileHandler

NUM_SCANLINES = 4
NUM_GROUND_PIXELS = 5


def _create_synthetic_product(filename):
    """Write a minimal UVNS-like NetCDF product to *filename*.

    The product mirrors the structure the reader was validated on:

    * ``latitude``/``longitude`` with a leading singleton ``time``
      dimension and CF ``standard_name`` attributes
    * a data variable referencing them through the CF
      ``coordinates`` attribute
    """
    rng = np.random.default_rng(42)
    shape = (NUM_SCANLINES, NUM_GROUND_PIXELS)
    lons = np.linspace(10.0, 12.0, np.prod(shape), dtype=np.float32).reshape(shape)
    lats = np.linspace(45.0, 47.0, np.prod(shape), dtype=np.float32).reshape(shape)

    dataset = xr.Dataset(
        data_vars={
            "ozone": (
                ("scanline", "ground_pixel"),
                rng.random(shape).astype(np.float32),
                {
                    "units": "mol m-2",
                    "coordinates": "longitude latitude",
                },
            ),
            "latitude": (
                ("time", "scanline", "ground_pixel"),
                lats[np.newaxis, ...],
                {
                    "standard_name": "latitude",
                    "units": "degrees_north",
                },
            ),
            "longitude": (
                ("time", "scanline", "ground_pixel"),
                lons[np.newaxis, ...],
                {
                    "standard_name": "longitude",
                    "units": "degrees_east",
                },
            ),
        },
        coords={"time": [0.0]},
    )
    dataset.to_netcdf(filename)
    return filename


@pytest.fixture(scope="module")
def synthetic_product(tmp_path_factory):
    """Create the synthetic UVNS product once per test module."""
    path = tmp_path_factory.mktemp("uvns") / "S4UVN_test.nc"
    return _create_synthetic_product(path)


@pytest.fixture
def file_handler(synthetic_product):
    """Open the synthetic product through the UVNS file handler."""
    return UVNSFileHandler(
        str(synthetic_product),
        {
            "start_time": datetime(2026, 1, 1, 12, 0),
            "end_time": datetime(2026, 1, 1, 12, 15),
        },
        {"file_type": "sentinel4_uvns", "sensor": "uvns"},
    )


def test_coordinate_datasets_get_standard_name(file_handler):
    """Coordinate datasets must carry standard_name for yaml_reader."""
    infos = dict(file_handler.iter_dataset_infos())

    assert infos["longitude"]["standard_name"] == "longitude"
    assert infos["latitude"]["standard_name"] == "latitude"


def test_data_dataset_advertises_coordinates(file_handler):
    """The data variable must reference its coordinate pair."""
    infos = dict(file_handler.iter_dataset_infos())

    assert infos["ozone"]["coordinates"] == ("longitude", "latitude")


def test_get_dataset_squeezes_singleton_time_dimension(file_handler):
    """Loading a (time=1, y, x) coordinate collapses it to (y, x)."""
    infos = dict(file_handler.iter_dataset_infos())

    latitude = file_handler.get_dataset({"name": "latitude"}, infos["latitude"])

    assert "time" not in latitude.dims
    assert latitude.shape == (NUM_SCANLINES, NUM_GROUND_PIXELS)
    assert latitude.attrs["standard_name"] == "latitude"


def test_get_dataset_renames_dimensions(file_handler):
    """Product dimensions are normalised to satpy conventions."""
    infos = dict(file_handler.iter_dataset_infos())

    ozone = file_handler.get_dataset({"name": "ozone"}, infos["ozone"])

    assert set(ozone.dims) == {"y", "x"}
    assert ozone.shape == (NUM_SCANLINES, NUM_GROUND_PIXELS)


def test_available_datasets_lists_every_variable(file_handler):
    """All three variables are advertised as available."""
    names = {
        ds_info["name"]
        for _is_avail, ds_info in file_handler.available_datasets()
    }

    assert {"ozone", "latitude", "longitude"} <= names


def test_scene_load_builds_swath_definition(synthetic_product):
    """Scene.load must attach a SwathDefinition via coordinate fallback."""
    scn = Scene(filenames=[str(synthetic_product)], reader="uvns")
    scn.load(["ozone"])

    dataset = scn["ozone"]
    area = dataset.attrs["area"]

    assert isinstance(area, SwathDefinition)
    assert area.lons.shape == (NUM_SCANLINES, NUM_GROUND_PIXELS)
    assert area.lats.shape == (NUM_SCANLINES, NUM_GROUND_PIXELS)
    assert dataset.shape == (NUM_SCANLINES, NUM_GROUND_PIXELS)



def test_vlen_string_variable_opened_eagerly(tmp_path):
    """VLEN string variables must open eagerly to avoid backend crashes.

    Dask-backed lazy access to HDF5 VLEN string datasets has been
    observed to segfault in the h5py/h5netcdf stack. The reader forces
    eager (unchunked) loading for VLEN variables; this test pins that
    behaviour with a real file containing a VLEN dataset.
    """
    import h5py

    path = tmp_path / "S4UVN_vlen.nc"

    xr.Dataset(
        {"quality_flag": ("y", np.array([1, 2], dtype="int16"))},
        coords={"y": [0, 1]},
    ).to_netcdf(path)

    with h5py.File(path, "a") as f:
        dt = h5py.string_dtype(encoding="utf-8")
        ds = f.create_dataset("product_name", shape=(2,), dtype=dt)
        ds[0] = "S4"
        ds[1] = "UVN"
        ds.dims[0].attach_scale(f["y"])

    handler = UVNSFileHandler(
        str(path),
        {
            "start_time": datetime(2026, 1, 1, 12, 0),
            "end_time": datetime(2026, 1, 1, 12, 15),
        },
        {"file_type": "sentinel4_uvns", "sensor": "uvns"},
    )

    record = handler._records["product_name"]
    assert record.is_vlen_string is True

    vlen = handler["product_name"]

    # eager == no dask chunks (the segfault guard)
    assert getattr(vlen, "chunks", None) is None, (
        f"type={type(vlen)!r} chunks={getattr(vlen, 'chunks', None)!r}"
    )

# --- codecov patch additions (auto) ---


def _fail_standard_read(self, _key, _always_cache):
    """Simulate a failing standard backend read."""
    raise RuntimeError("simulated backend failure")


def test_start_time_end_time_and_sensor_names(file_handler):
    """File handler accessors expose filename and filetype metadata."""
    # UVNSFileHandler exposes start_time as a method rather than the
    # BaseFileHandler property; call it accordingly.
    assert file_handler.start_time() == datetime(2026, 1, 1, 12, 0)
    assert file_handler.end_time == datetime(2026, 1, 1, 12, 15)
    assert file_handler.sensor_names == {"uvns"}


def test_get_dataset_renames_result_when_name_differs(file_handler):
    """get_dataset renames the result to the requested dataset name."""
    infos = dict(file_handler.iter_dataset_infos())

    renamed = file_handler.get_dataset({"name": "ozone_renamed"}, infos["ozone"])

    assert renamed.name == "ozone_renamed"


def test_get_dataset_raises_when_variable_is_none(file_handler, monkeypatch):
    """A variable that reads back as None is reported as an error."""
    monkeypatch.setattr(UVNSFileHandler, "__getitem__", lambda _self, _key: None)
    infos = dict(file_handler.iter_dataset_infos())

    with pytest.raises(RuntimeError, match="returned None"):
        file_handler.get_dataset({"name": "ozone"}, infos["ozone"])


def test_get_dataset_falls_back_to_netcdf4(tmp_path, monkeypatch):
    """A failing standard read falls back to a direct netCDF4 read."""
    path = _create_synthetic_product(tmp_path / "S4UVN_fallback.nc")
    handler = UVNSFileHandler(
        str(path),
        {
            "start_time": datetime(2026, 1, 1, 12, 0),
            "end_time": datetime(2026, 1, 1, 12, 15),
        },
        {"file_type": "sentinel4_uvns", "sensor": "uvns"},
    )

    monkeypatch.setattr(NetCDF4FileHandler, "_get_item", _fail_standard_read)

    ozone = handler["ozone"]

    assert ozone.shape == (NUM_SCANLINES, NUM_GROUND_PIXELS)
    assert handler.cached_variables["ozone"] is ozone


def test_netcdf4_fallback_reads_grouped_variable(tmp_path, monkeypatch):
    """The netCDF4 fallback resolves variables nested inside groups."""
    import netCDF4

    path = tmp_path / "S4UVN_grouped.nc"

    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("y", 2)
        group = dataset.createGroup("instrument_data")
        variable = group.createVariable("quality", "f4", ("y",))
        variable[:] = np.array([1.0, 2.0], dtype=np.float32)
        variable.units = "1"

    handler = UVNSFileHandler(
        str(path),
        {
            "start_time": datetime(2026, 1, 1, 12, 0),
            "end_time": datetime(2026, 1, 1, 12, 15),
        },
        {"file_type": "sentinel4_uvns", "sensor": "uvns"},
    )

    monkeypatch.setattr(NetCDF4FileHandler, "_get_item", _fail_standard_read)

    quality = handler["instrument_data/quality"]

    assert quality.shape == (2,)
    assert quality.attrs["units"] == "1"
