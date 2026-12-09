"""Tests for the MTG IRS Level 1B PC reader."""

# NOTE:
# The following fixtures are not defined in this file, but are injected by pytest:
# - tmp_path

import netCDF4
import numpy as np

from satpy.readers.irs_base import _to_python_attribute
from satpy.readers.irs_l1b_pc_nc import IRSL1BFileHandler


def test_irs_pc_score_dataset_is_exposed_with_spatial_dimensions(tmp_path):
    """Check stored PC scores are discoverable and use Satpy spatial dimension names."""
    filename = tmp_path / "irs_pc.nc"
    with netCDF4.Dataset(filename, "w") as nc:
        data = nc.createGroup("data")
        data.createDimension("dwell_row", 2)
        data.createDimension("dwell_column", 3)
        group = data.createGroup("lwir").createGroup("compressed")
        group.createDimension("global_pc", 4)
        var = group.createVariable("global_pc_scores", "i2", ("dwell_row", "dwell_column", "global_pc"))
        var.long_name = "global principal component scores"
        var.units = "1"
        var[:] = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
        data.createDimension("detector_row", 6)
        data.createDimension("detector_column", 9)
        detector = data.createGroup("lwir").createGroup("compressed")
        detector.createVariable("dc_image_radiance", "u2", ("detector_row", "detector_column"))[:] = 1
        coords = data
        for name in ("latitude", "longitude"):
            coords.createVariable(name, "f4", ("dwell_row", "dwell_column"))[:] = 0

    start_time = np.datetime64("2025-01-02T03:04:05").astype(object)
    end_time = np.datetime64("2025-01-02T03:14:05").astype(object)
    info = {"sensing_start_time": start_time, "sensing_end_time": end_time, "spacecraft": "MTS1"}
    filetype = {"file_type": "irs_l1b_pc"}
    handler = IRSL1BFileHandler(str(filename), info, filetype)
    available = dict((item[1]["name"], item[1]) for item in handler.available_datasets())
    assert available["latitude"]["standard_name"] == "latitude"
    assert available["longitude"]["standard_name"] == "longitude"

    dataset_info = available["lwir_compressed_global_pc_scores"]
    dataset = handler.get_dataset({"name": "lwir_compressed_global_pc_scores"}, dataset_info)

    assert dataset.dims == ("y", "x", "global_pc")
    assert dataset.shape == (2, 3, 4)
    assert dataset.attrs["sensor"] == "irs"
    assert dataset.attrs["platform_name"] == "Meteosat-13"
    assert dataset.attrs["product_type"] == "principal_components"
    assert dataset.attrs["long_name"] == "global principal component scores"
    assert dataset.attrs["units"] == "1"
    assert handler.start_time == start_time
    assert handler.end_time == end_time
    assert handler.sensor_names == {"irs"}
    assert "lwir_compressed_dc_image_radiance" not in available
    assert handler.get_dataset({"name": "not_present"}) is None


def test_to_python_attribute_converts_numpy_metadata_recursively():
    """Array and scalar metadata are converted to Python values recursively."""
    value = np.array([np.int16(1), np.int16(2)], dtype=np.int16)

    result = _to_python_attribute(value)

    assert result == (1, 2)
    assert all(type(item) is int for item in result)
    assert _to_python_attribute(np.float32(1.5)) == 1.5
    assert type(_to_python_attribute(np.float32(1.5))) is float
    assert _to_python_attribute("plain text") == "plain text"


def test_irs_variable_check_handles_invalid_file_content_mapping(tmp_path):
    """A failed membership check is treated as a missing NetCDF variable."""
    filename = tmp_path / "irs_empty.nc"
    with netCDF4.Dataset(filename, "w"):
        pass

    handler = IRSL1BFileHandler(str(filename), {}, {"file_type": "irs_l1b_pc"})

    class BrokenFileContent:
        def __contains__(self, key):
            raise KeyError(key)

    handler.file_content = BrokenFileContent()

    assert not handler._is_variable("data/missing_variable")
