"""Tests for the MTG IRS Level 1B PC reader."""

# NOTE:
# The following fixtures are not defined in this file, but are injected by pytest:
# - caplog
# - tmp_path

import fsspec
import netCDF4
import numpy as np
import pytest
from pyresample.geometry import AreaDefinition, SwathDefinition

from satpy import Scene
from satpy.readers.core.irs import _to_python_attribute
from satpy.readers.core.remote import FSFile
from satpy.readers.irs_l1b_pc_nc import IRSL1BFileHandler


def _create_pc_dwell_file(filename, dwell_index=0, include_detector=False, include_duplicate=False):
    """Create an IRS PC BODY file with the product's grouped variable layout."""
    with netCDF4.Dataset(filename, "w") as nc:
        data = nc.createGroup("data")
        data.createDimension("dwell_row", 2)
        data.createDimension("dwell_column", 3)
        data.createDimension("global_pc", 4)
        data.createDimension("wavenumber", 4)
        band = data.createGroup("lwir")
        wavenumber = band.createVariable("wavenumber", "f4", ("wavenumber",))
        wavenumber.long_name = "Wavenumbers for band spectra"
        wavenumber[:] = [67949.57, 80000, 100000, 121001.11]
        group = band.createGroup("compressed")
        var = group.createVariable("global_pc_scores", "i2", ("dwell_row", "dwell_column", "global_pc"))
        var.long_name = "global principal component scores"
        var.units = "1"
        var[:] = np.arange(24, dtype=np.int16).reshape(2, 3, 4) + dwell_index * 100
        comp_err = group.createVariable("global_pc_comp_err", "u1", ("dwell_row", "dwell_column"))
        comp_err[:] = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
        if include_detector:
            data.createDimension("detector_row", 6)
            data.createDimension("detector_column", 9)
            group.createVariable("dc_image_radiance", "u2", ("detector_row", "detector_column"))[:] = 1
        coords = {
            "latitude": np.arange(6, dtype=np.float32).reshape(2, 3) / 10 + dwell_index,
            "longitude": np.arange(6, dtype=np.float32).reshape(2, 3) / 10 + dwell_index * 10,
        }
        for name, values in coords.items():
            data.createVariable(name, "f4", ("dwell_row", "dwell_column"))[:] = values
        if include_duplicate:
            other = data.createGroup("lwir")
            other.createVariable("global_pc_scores", "i2", ("dwell_row", "dwell_column", "global_pc"))[:] = 0


def test_irs_pc_score_dataset_is_exposed_with_spatial_dimensions(tmp_path):
    """Check stored PC scores are discoverable and use Satpy spatial dimension names."""
    filename = tmp_path / "irs_pc.nc"
    _create_pc_dwell_file(filename, include_detector=True)

    start_time = np.datetime64("2025-01-02T03:04:05").astype(object)
    end_time = np.datetime64("2025-01-02T03:14:05").astype(object)
    info = {"sensing_start_time": start_time, "sensing_end_time": end_time, "spacecraft": "MTS1"}
    filetype = {"file_type": "irs_l1b_pc"}
    handler = IRSL1BFileHandler(str(filename), info, filetype)
    available = dict((item[1]["name"], item[1]) for item in handler.available_datasets())
    assert available["latitude"]["standard_name"] == "latitude"
    assert available["longitude"]["standard_name"] == "longitude"
    assert "coordinates" not in available["latitude"]
    assert "coordinates" not in available["longitude"]

    dataset_info = available["lwir_global_pc_scores"]
    dataset = handler.get_dataset({"name": "lwir_global_pc_scores"}, dataset_info)
    wavenumber = handler.get_dataset({"name": "lwir_wavenumber"}, available["lwir_wavenumber"])
    comp_err = handler.get_dataset(
        {"name": "lwir_global_pc_comp_err"}, available["lwir_global_pc_comp_err"]
    )

    assert dataset.dims == ("global_pc", "y", "x")
    assert dataset.shape == (4, 2, 3)
    assert dataset.attrs["sensor"] == "irs"
    assert dataset.attrs["platform_name"] == "Meteosat-13"
    assert dataset.attrs["product_type"] == "principal_components"
    assert dataset.attrs["long_name"] == "global principal component scores"
    assert dataset.attrs["units"] == "1"
    assert comp_err.dtype == np.uint8
    assert wavenumber.dims == ("wavenumber",)
    assert wavenumber.shape == (4,)
    assert wavenumber.attrs["units"] == "m-1"
    assert handler.start_time == start_time
    assert handler.end_time == end_time
    assert handler.sensor_names == {"irs"}
    assert "lwir_dc_image_radiance" not in available
    assert handler.get_dataset({"name": "not_present"}) is None


def test_irs_reader_loads_realistic_body_filenames_and_combines_dwells(tmp_path, caplog):
    """Load realistic IRS PC BODY filenames through YAML and concatenate two dwells."""
    filenames = []
    dwells = [("20210624105700", "20210624105710"), ("20210624105710", "20210624105720")]
    for dwell_index, (sensing_start, sensing_end) in enumerate(dwells):
        filename = tmp_path / (
            "W_XX-EUMETSAT-Darmstadt,SND+SAT,MTS1+IRS-1B-PC--Q4--CHK-BODY---NC4E_"
            f"C_EUMT_20250110114003_IDPFS_DEV_{sensing_start}_{sensing_end}_N__T_0012_00{72 + dwell_index}.nc"
        )
        _create_pc_dwell_file(filename, dwell_index=dwell_index)
        filenames.append(str(filename))

    scene = Scene(filenames=filenames, reader="irs_l1b_pc_nc")
    with caplog.at_level("WARNING"):
        scene.load(["lwir_global_pc_scores", "lwir_wavenumber"])

    scores = scene["lwir_global_pc_scores"]
    wavenumber = scene["lwir_wavenumber"]
    assert scores.dims == ("global_pc", "y", "x")
    assert scores.shape == (4, 4, 3)
    assert isinstance(scores.attrs["area"], SwathDefinition)
    assert scores.attrs["area"].shape == (4, 3)
    assert wavenumber.dims == ("wavenumber",)
    assert wavenumber.attrs["units"] == "m-1"
    assert not any("Failed to load coordinates" in record.message for record in caplog.records)

    target_area = AreaDefinition(
        "test", "test", "test", {"proj": "longlat", "datum": "WGS84"}, 1, 1, (-1, -1, 1, 1)
    )
    resampled = scene.resample(target_area)["lwir_global_pc_scores"]
    assert resampled.dims == ("global_pc", "y", "x")
    assert resampled.shape == (4, 1, 1)

    remote_path = "/" + filenames[0].rsplit("/", maxsplit=1)[-1]
    memory_fs = fsspec.filesystem("memory")
    with open(filenames[0], "rb") as local_file:
        memory_fs.pipe(remote_path, local_file.read())
    remote_file = FSFile(memory_fs.open(remote_path))
    remote_scene = Scene(filenames=[remote_file], reader="irs_l1b_pc_nc")
    remote_scene.load(["lwir_global_pc_scores"])
    assert remote_scene["lwir_global_pc_scores"].shape == (4, 2, 3)


def test_irs_reader_rejects_dataset_name_collisions(tmp_path):
    """Fail clearly when different file variables normalize to one dataset name."""
    filename = tmp_path / "irs_pc.nc"
    _create_pc_dwell_file(filename, include_duplicate=True)

    with pytest.raises(ValueError, match="Multiple IRS variables map to dataset name"):
        IRSL1BFileHandler(
            str(filename), {"spacecraft": "MTS1"}, {"file_type": "irs_l1b_pc"}
        )


def test_to_python_attribute_converts_numpy_metadata_recursively():
    """Array and scalar metadata are converted to Python values recursively."""
    value = np.array([np.int16(1), np.int16(2)], dtype=np.int16)

    result = _to_python_attribute(value)

    assert result == (1, 2)
    assert all(type(item) is int for item in result)
    assert _to_python_attribute(np.float32(1.5)) == 1.5
    assert type(_to_python_attribute(np.float32(1.5))) is float
    assert _to_python_attribute("plain text") == "plain text"
