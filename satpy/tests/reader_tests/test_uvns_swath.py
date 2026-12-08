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


def test_vlen_string_variable_opened_eagerly(tmp_path, caplog):
    """VLEN string variables must open eagerly to avoid backend crashes.

    Dask-backed lazy access to HDF5 VLEN string datasets has been
    observed to segfault in the h5py/h5netcdf stack. The reader forces
    eager (unchunked) loading for VLEN variables; this test pins that
    behaviour with a real file containing a VLEN dataset.
    """
    import logging

    import h5py

    import satpy.readers.uvns as uvns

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

    with h5py.File(path, "r") as f:
        raw_dtype = f["product_name"].dtype
    string_info = h5py.check_string_dtype(raw_dtype)

    # Force DEBUG during construction so the detection log cannot be
    # suppressed by level configuration.
    with caplog.at_level(logging.DEBUG, logger="satpy.readers.uvns"):
        handler = UVNSFileHandler(
            str(path),
            {
                "start_time": datetime(2026, 1, 1, 12, 0),
                "end_time": datetime(2026, 1, 1, 12, 15),
            },
            {"file_type": "sentinel4_uvns", "sensor": "uvns"},
        )

    record = handler._records["product_name"]
    collect_flag = handler.file_content.get("product_name/is_vlen_string")
    construction_logs = [r.getMessage() for r in caplog.records]
    detect_seen = any(
        "VLEN detection for product_name" in m for m in construction_logs
    )

    # Was the value already cached before our access? A cache hit would
    # bypass _get_item entirely (no logs, no guard).
    cache = getattr(handler, "cached_variables", None)
    if cache is None:
        cache = getattr(handler, "cached_file_content", {})
    cached_before = "product_name" in cache
    # Bytecode, not source: what the interpreter will actually execute.
    def _bytecode_consts(method):
        return [
            c
            for c in getattr(uvns.UVNSFileHandler, method).__code__.co_consts
            if isinstance(c, str)
        ]

    bc_getvar = _bytecode_consts("_get_variable")
    bc_rules = _bytecode_consts("_apply_vlen_rules")
    bc_collect = _bytecode_consts("_collect_variable_info")

    with caplog.at_level(logging.DEBUG, logger="satpy.readers.uvns"):
        uvns.logger.warning("PROBE-before-access")
        vlen = handler["product_name"]
        uvns.logger.warning("PROBE-after-access")

    all_logs = [r.getMessage() for r in caplog.records]
    probe_seen = any("PROBE-before-access" in m for m in all_logs)

    # eager == no dask chunks (the segfault guard)
    assert getattr(vlen, "chunks", None) is None, (
        f"type={type(vlen)!r} "
        f"chunks={getattr(vlen, 'chunks', None)!r} "
        f"is_vlen={record.is_vlen_string!r} "
        f"string_info={string_info!r} "
        f"collect_flag={collect_flag!r} "
        f"detect_seen={detect_seen!r} "
        f"cached_before={cached_before!r} "
        f"probe_seen={probe_seen!r} "
        f"bc_guard={any('forcing eager load' in c for c in bc_getvar)!r} "
        f"bc_rule={any('Opening VLEN string' in c for c in bc_rules)!r} "
        f"bc_detect={any('VLEN detection for' in c for c in bc_collect)!r} "
        f"root_level={logging.getLogger().level!r} "
        f"disabled={logging.root.manager.disable!r} "
        f"logs={all_logs!r}"
    )
