"""Tests for the simple image writer."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path

import datetime as dt

import dask.array as da
import pytest
import xarray as xr
from dask.delayed import Delayed

from satpy.writers.core.compute import compute_writer_results
from satpy.writers.simple_image import PillowWriter


@pytest.fixture
def datasets():
    """Create DataArrays for testing."""
    ds1 = xr.DataArray(
        da.arange(100 * 200).reshape((100, 200)).rechunk(50),
        dims=("y", "x"),
        attrs={"name": "test",
               "start_time": dt.datetime.now(dt.timezone.utc)}
    )
    return [ds1]


def test_init():
    """Test creating the default writer."""
    PillowWriter()


def test_simple_write(datasets, tmp_path):
    """Test writing datasets with default behavior."""
    w = PillowWriter(base_dir=str(tmp_path))
    w.save_datasets(datasets)


def test_simple_delayed_write(datasets, tmp_path):
    """Test writing datasets with delayed computation."""
    w = PillowWriter(base_dir=str(tmp_path))
    res = w.save_datasets(datasets, compute=False)
    for r__ in res:
        # trollimage 1.27.0+ returns Arrays
        # trollimage <1.27.0 returns Delayed objects
        assert isinstance(r__, (Delayed, da.Array))
        r__.compute()
    compute_writer_results([res])
