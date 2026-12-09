"""Tests for the MTG IRS Level 1B and Level 2 readers."""

# NOTE:
# The following fixtures are not defined in this file, but are injected by pytest:
# - tmp_path

import netCDF4
import numpy as np

from satpy.readers.irs_l1b_l2 import _to_python_attribute
from satpy.readers.irs_l1b_pc_nc import IRSL1BFileHandler
from satpy.readers.irs_l2 import IRSL2FileHandler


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
    info = {"sensing_start_time": start_time, "sensing_end_time": end_time}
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
    assert dataset.attrs["platform_name"] == "MTG-S1"
    assert dataset.attrs["product_type"] == "principal_components"
    assert dataset.attrs["long_name"] == "global principal component scores"
    assert dataset.attrs["units"] == "1"
    assert handler.start_time == start_time
    assert handler.end_time == end_time
    assert handler.sensor_names == {"irs"}
    assert "lwir_compressed_dc_image_radiance" not in available


def test_irs_l2_profiles_include_root_pressure_coordinate(tmp_path):
    """Attach the SVP pressure levels to profiles stored in child groups."""
    filename = tmp_path / "irs_svp.nc"
    with netCDF4.Dataset(filename, "w") as nc:
        nc.createDimension("Nlat", 2)
        nc.createDimension("Nlon", 3)
        nc.createDimension("plev", 4)
        plev = nc.createVariable("plev", "f4", ("plev",))
        plev.units = "hPa"
        plev[:] = [1000, 850, 500, 100]
        nc.createVariable("latitude", "f4", ("Nlat", "Nlon"))[:] = 0
        nc.createVariable("longitude", "f4", ("Nlat", "Nlon"))[:] = 0
        pwlr = nc.createGroup("pwlr")
        pwlr.createVariable("temperature_profile", "f4", ("Nlat", "Nlon", "plev"))[:] = 250

    info = {"sensing_start_time": None, "sensing_end_time": None}
    filetype = {"file_type": "irs_l2_svp"}
    handler = IRSL2FileHandler(str(filename), info, filetype)
    dataset_info = next(item for _, item in handler.available_datasets() if item["name"] == "pwlr_temperature_profile")

    dataset = handler.get_dataset({"name": "pwlr_temperature_profile"}, dataset_info)

    assert dataset.dims == ("y", "x", "plev")
    assert dataset.plev.dims == ("plev",)
    assert dataset.plev.attrs["units"] == "hPa"


def test_irs_l2_returns_non_profile_dataset_without_pressure_coordinate(tmp_path):
    """Non-profile datasets are returned without adding a pressure coordinate."""
    filename = tmp_path / "irs_svp_no_profile.nc"
    with netCDF4.Dataset(filename, "w") as nc:
        nc.createDimension("Nlat", 2)
        nc.createDimension("Nlon", 3)
        nc.createVariable("latitude", "f4", ("Nlat", "Nlon"))[:] = 0
        nc.createVariable("longitude", "f4", ("Nlat", "Nlon"))[:] = 0

    handler = IRSL2FileHandler(str(filename), {}, {"file_type": "irs_l2_svp"})
    dataset_info = next(item for _, item in handler.available_datasets() if item["name"] == "latitude")

    dataset = handler.get_dataset({"name": "latitude"}, dataset_info)

    assert dataset.dims == ("y", "x")
    assert "plev" not in dataset.coords


def test_irs_l2_returns_profile_without_root_pressure_coordinate(tmp_path):
    """A profile is still readable if the product omits the root pressure variable."""
    filename = tmp_path / "irs_svp_missing_root_plev.nc"
    with netCDF4.Dataset(filename, "w") as nc:
        nc.createDimension("Nlat", 2)
        nc.createDimension("Nlon", 3)
        pwlr = nc.createGroup("pwlr")
        pwlr.createDimension("plev", 4)
        pwlr.createVariable("temperature_profile", "f4", ("Nlat", "Nlon", "plev"))[:] = 250

    handler = IRSL2FileHandler(str(filename), {}, {"file_type": "irs_l2_svp"})
    dataset_info = next(item for _, item in handler.available_datasets()
                        if item["name"] == "pwlr_temperature_profile")

    dataset = handler.get_dataset({"name": "pwlr_temperature_profile"}, dataset_info)

    assert dataset.dims == ("y", "x", "plev")
    assert "plev" not in dataset.coords


def test_irs_l2_returns_none_for_unknown_dataset(tmp_path):
    """Unknown dataset requests pass through as None."""
    filename = tmp_path / "irs_svp_empty.nc"
    with netCDF4.Dataset(filename, "w"):
        pass

    handler = IRSL2FileHandler(str(filename), {}, {"file_type": "irs_l2_svp"})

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
