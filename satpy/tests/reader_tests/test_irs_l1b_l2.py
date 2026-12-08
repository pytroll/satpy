"""Tests for the MTG IRS Level 1B and Level 2 readers."""

# NOTE:
# The following fixtures are not defined in this file, but are injected by pytest:
# - tmp_path

import netCDF4
import numpy as np

from satpy.readers.irs_l1b import IrsL1BFileHandler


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
        coords = data
        for name in ("latitude", "longitude"):
            coords.createVariable(name, "f4", ("dwell_row", "dwell_column"))[:] = 0

    info = {"sensing_start_time": None, "sensing_end_time": None}
    filetype = {"file_type": "irs_l1b_pc", "product": "PC", "level": "l1b"}
    handler = IrsL1BFileHandler(str(filename), info, filetype)
    available = dict((item[1]["name"], item[1]) for item in handler.available_datasets())

    dataset_info = available["lwir_compressed_global_pc_scores"]
    dataset = handler.get_dataset({"name": "lwir_compressed_global_pc_scores"}, dataset_info)

    assert dataset.dims == ("y", "x", "global_pc")
    assert dataset.shape == (2, 3, 4)
    assert dataset.attrs["sensor"] == "irs"
    assert dataset.attrs["product_type"] == "principal_components"
