"""Module for testing the satpy.readers.safe_sar_l2_ocn module."""
import unittest.mock as mock

import numpy as np
import pytest
import xarray as xr

from satpy.tests.utils import make_dataid

CHANNELS = ["owiWindSpeed", "owiLon", "owiLat", "owiHs", "owiNrcs", "foo",
            "owiPolarisationName", "owiCalConstObsi"]


@pytest.fixture
def dataset():
    """Create a fake dataset for the file handler to read."""
    dummy3d = np.zeros((2, 2, 1))
    dummy2d = np.zeros((2, 2))
    dummy1d = np.zeros((2))
    return xr.Dataset(
        {"owiWindSpeed": xr.DataArray(dummy2d, dims=("owiAzSize", "owiRaSize"), attrs={"_FillValue": np.nan}),
         "owiLon": xr.DataArray(data=dummy2d, dims=("owiAzSize", "owiRaSize")),
         "owiLat": xr.DataArray(data=dummy2d, dims=("owiAzSize", "owiRaSize")),
         "owiHs": xr.DataArray(data=dummy3d, dims=("owiAzSize", "owiRaSize", "oswPartition")),
         "owiNrcs": xr.DataArray(data=dummy3d, dims=("owiAzSize", "owiRaSize", "oswPolarization")),
         "foo": xr.DataArray(dummy2d, dims=("owiAzSize", "owiRaSize")),
         "owiPolarisationName": xr.DataArray(dummy1d, dims=("owiPolarisation")),
         "owiCalConstObsi": xr.DataArray(dummy1d, dims=("owiIncSize"))
         },
        attrs={"_FillValue": np.nan,
               "missionName": "S1A"})


@pytest.fixture
def reader(dataset):
    """Create a file handler reading the fake dataset."""
    from satpy.readers.safe_sar_l2_ocn import SAFENC

    # Mock file access to return the fake dataset
    with mock.patch("satpy.readers.safe_sar_l2_ocn.xr") as xr_:
        xr_.open_dataset.return_value = dataset
        return SAFENC(filename="dummy",
                      filename_info={"start_time": 0,
                                     "end_time": 0,
                                     "fstart_time": 0,
                                     "fend_time": 0,
                                     "polarization": "vv"},
                      filetype_info={})


def test_init(reader):
    """Test reader initialization."""
    assert reader.start_time == 0
    assert reader.end_time == 0
    assert reader.fstart_time == 0
    assert reader.fend_time == 0


@pytest.mark.parametrize("channel", CHANNELS)
def test_get_dataset(reader, dataset, channel):
    """Test getting a dataset."""
    res = reader.get_dataset(key=make_dataid(name=channel), info={})
    # ... this only compares the valid (unmasked) elements
    assert np.all(dataset[channel] == res.to_masked_array())
