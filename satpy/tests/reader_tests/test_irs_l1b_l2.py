"""Tests for the MTG IRS Level 1B and Level 2 readers."""

# NOTE:
# The following fixtures are not defined in this file, but are injected by pytest:
# - tmp_path

import netCDF4
import numpy as np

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
        var[:] = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
        data.createDimension("detector_row", 6)
        data.createDimension("detector_column", 9)
        detector = data.createGroup("lwir").createGroup("compressed")
        detector.createVariable("dc_image_radiance", "u2", ("detector_row", "detector_column"))[:] = 1
        coords = data
        for name in ("latitude", "longitude"):
            coords.createVariable(name, "f4", ("dwell_row", "dwell_column"))[:] = 0

    info = {"sensing_start_time": None, "sensing_end_time": None}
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
