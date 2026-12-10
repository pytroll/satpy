"""Tests for complementary 1-D longitude/latitude axis handling."""
import numpy as np
import xarray as xr

from satpy.readers._uvns_metadata import CoordinateResolver
from satpy.readers.uvns import UVNSFileHandler
from satpy.tests.reader_tests._uvns_test_utils import make_record


def _grid_source():
    """Return a 2-D source record shaped like a regular grid."""
    return make_record(
        "surface_altitude",
        dimensions=("number_of_rows", "number_of_columns"),
        shape=(6000, 16000),
    )


def _lon():
    """Return the 1-D column axis."""
    return make_record("longitude", dimensions=("number_of_columns",), shape=(16000,))


def _lat():
    """Return the 1-D row axis."""
    return make_record("latitude", dimensions=("number_of_rows",), shape=(6000,))


def test_complementary_axes_accepted():
    """Complementary 1-D axes spanning the source grid are compatible."""
    assert CoordinateResolver._coordinates_are_compatible(_grid_source(), _lon(), _lat()) is True


def test_unknown_axis_rejected():
    """An axis not present in the source variable is rejected."""
    lon = make_record("longitude", dimensions=("orbit_index",), shape=(5,))
    assert CoordinateResolver._coordinates_are_compatible(_grid_source(), lon, _lat()) is False


def test_mismatched_shapes_rejected():
    """Equal dimensions with different shapes are rejected."""
    source = make_record("data", dimensions=("x",), shape=(10,))
    lon = make_record("longitude", dimensions=("x",), shape=(10,))
    lat = make_record("latitude", dimensions=("x",), shape=(12,))
    assert CoordinateResolver._coordinates_are_compatible(source, lon, lat) is False


def test_axes_helper_rules():
    """The helper accepts only distinct 1-D axes of the source."""
    assert CoordinateResolver._axes_are_complementary(_grid_source(), _lon(), _lat()) is True
    assert CoordinateResolver._axes_are_complementary(_grid_source(), _lon(), _lon()) is False


def test_broadcast_axis_to_grid():
    """1-D axes expand to the 2-D record covering both dimensions."""
    records = {
        "longitude": _lon(),
        "latitude": _lat(),
        "surface_altitude": _grid_source(),
    }

    class Stub:
        _records = records
        _grid_record_for_axes = staticmethod(
            UVNSFileHandler._grid_record_for_axes,
        )
        _expand_axis_to_grid = staticmethod(
            UVNSFileHandler._expand_axis_to_grid,
        )
        _grid_record_for_axes = staticmethod(
            UVNSFileHandler._grid_record_for_axes,
        )
        _expand_axis_to_grid = staticmethod(
            UVNSFileHandler._expand_axis_to_grid,
        )

    lon = xr.DataArray(np.arange(16000, dtype="float32"), dims=("number_of_columns",))
    out = UVNSFileHandler._broadcast_geographic_axis(Stub(), "longitude", lon)
    assert out.dims == ("number_of_rows", "number_of_columns")
    assert out.shape == (6000, 16000)
    lat = xr.DataArray(np.arange(6000, dtype="float32"), dims=("number_of_rows",))
    out = UVNSFileHandler._broadcast_geographic_axis(Stub(), "latitude", lat)
    assert out.shape == (6000, 16000)


def test_broadcast_leaves_other_keys_alone():
    """Non-geographic keys pass through unchanged."""
    records = {"time": make_record("time", dimensions=("index",), shape=(5,))}

    class Stub:
        _records = records
        _grid_record_for_axes = staticmethod(
            UVNSFileHandler._grid_record_for_axes,
        )
        _expand_axis_to_grid = staticmethod(
            UVNSFileHandler._expand_axis_to_grid,
        )
        _grid_record_for_axes = staticmethod(
            UVNSFileHandler._grid_record_for_axes,
        )
        _expand_axis_to_grid = staticmethod(
            UVNSFileHandler._expand_axis_to_grid,
        )

    data = xr.DataArray(np.arange(5), dims=("index",))
    assert UVNSFileHandler._broadcast_geographic_axis(Stub(), "time", data) is data
