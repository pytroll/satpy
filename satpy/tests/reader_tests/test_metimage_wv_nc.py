"""The vii_l2_nc reader tests package for VII/METimage water vapour products."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path

import datetime

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from netCDF4 import Dataset

from satpy.readers.metimage_l2_nc import METimageL2NCFileHandler

TEST_FILE = "test_file_vii_wv_nc.nc"


@pytest.fixture
def reader(tmp_path):
    """Create a test netCDF file and a file handler for it."""
    test_file_name = tmp_path / TEST_FILE
    with Dataset(test_file_name, "w") as nc:
        # Create data group
        g1 = nc.createGroup("data")

        # Create measurement_data group
        g1_2 = g1.createGroup("measurement_data")

        # Add dimensions to data/measurement_data group, where the real L2 products define them
        g1_2.createDimension("num_points_act", 100)
        g1_2.createDimension("num_points_alt", 10)

        # Add variables to data/measurement_data group
        delta_lat = g1_2.createVariable("delta_lat", np.float32, dimensions=("num_points_alt", "num_points_act"))
        delta_lat[:] = 0.1

    return METimageL2NCFileHandler(
        filename=test_file_name,
        filename_info={
            "creation_time": datetime.datetime(year=2017, month=9, day=22,
                                               hour=22, minute=40, second=10),
            "sensing_start_time": datetime.datetime(year=2017, month=9, day=20,
                                                    hour=12, minute=30, second=30),
            "sensing_end_time": datetime.datetime(year=2017, month=9, day=20,
                                                  hour=18, minute=30, second=50)
        },
        filetype_info={}
    )


def test_perform_orthorectification(reader):
    """Test that the _perform_orthorectification function is correctly executed."""
    variable = xr.DataArray(
        dims=("num_points_alt", "num_points_act"),
        name="test_name",
        attrs={
            "key_1": "value_1",
            "key_2": "value_2"
        },
        data=da.from_array(np.ones((10, 100)))
    )
    orthorect_variable = reader._perform_orthorectification(variable, "data/measurement_data/delta_lat")

    expected_values = 1.1 * np.ones((10, 100))
    assert np.allclose(orthorect_variable.values, expected_values)
    assert orthorect_variable.attrs["key_1"] == "value_1"
