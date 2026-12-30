
"""Unittests for GPM IMERG reader."""

import datetime as dt
import os

import dask.array as da
import h5py
import numpy as np
import pytest
import xarray as xr

from satpy import Scene
from satpy._config import config_search_paths
from satpy.tests.reader_tests.test_hdf5_utils import FakeHDF5FileHandler
from satpy.tests.utils import patch_base_classes

DEFAULT_FILE_SHAPE = (3600, 1800)
DEFAULT_LAT_DATA = np.linspace(-89.95, 89.95,
                               DEFAULT_FILE_SHAPE[1]).astype(np.float32)
DEFAULT_LON_DATA = np.linspace(-179.95, 179.95,
                               DEFAULT_FILE_SHAPE[0]).astype(np.float32)


class FakeHDF5FileHandler2(FakeHDF5FileHandler):
    """Swap-in HDF5 File Handler."""

    def _get_geo_data(self, num_rows, num_cols):
        geo = {
            "Grid/lon":
                xr.DataArray(DEFAULT_LON_DATA,
                             attrs={"units": "degrees_east", },
                             dims=("lon")),
            "Grid/lat":
                xr.DataArray(DEFAULT_LAT_DATA,
                             attrs={"units": "degrees_north", },
                             dims=("lat")),
        }
        return geo

    def _get_precip_data(self, num_rows, num_cols):
        selection = {
            "Grid/IRprecipitation":
            xr.DataArray(
                da.ones((1, num_cols, num_rows), chunks=1024,
                        dtype=np.float32),
                attrs={
                    "_FillValue": -9999.9,
                    "units": "mm/hr",
                    "Units": "mm/hr",
                    "badval": h5py.h5r.Reference(),
                    "badvals": np.array([[h5py.h5r.Reference()]])
                },
                dims=("time", "lon", "lat")),
        }
        return selection

    def get_test_content(self, filename, filename_info, filetype_info):
        """Mimic reader input file content."""
        num_rows = 1800
        num_cols = 3600

        test_content = {}
        data = {}
        data = self._get_geo_data(num_rows, num_cols)
        test_content.update(data)
        data = self._get_precip_data(num_rows, num_cols)
        test_content.update(data)

        return test_content


class TestHdf5IMERG:
    """Test the GPM IMERG reader."""

    yaml_file = "gpm_imerg.yaml"

    @pytest.fixture(autouse=True)
    def _fake_handler(self):
        """Wrap HDF5 file handler with our own fake handler."""
        from satpy.readers.gpm_imerg import Hdf5IMERG
        with patch_base_classes(Hdf5IMERG, FakeHDF5FileHandler2):
            yield

    @pytest.fixture
    def reader_configs(self):
        """Get the configuration files of the reader."""
        return config_search_paths(os.path.join("readers", self.yaml_file))

    def test_load_data(self, reader_configs):
        """Test loading data."""
        from pyproj import CRS

        from satpy.readers.core.loading import load_reader

        # Filename to test, needed for start and end times
        filenames = [
            "3B-HHR.MS.MRG.3IMERG.20200131-S233000-E235959.1410.V06B.HDF5", ]

        # Expected projection in area def
        pdict = {"proj": "longlat",
                 "datum": "WGS84",
                 "no_defs": None,
                 "type": "crs"}

        reader = load_reader(reader_configs)
        files = reader.select_files_from_pathnames(filenames)
        assert 1 == len(files)
        reader.create_filehandlers(files)
        # Make sure we have some files
        assert reader.file_handlers
        res = reader.load(["IRprecipitation"])
        assert 1 == len(res)
        assert res["IRprecipitation"].start_time == dt.datetime(2020, 1, 31, 23, 30, 0)
        assert res["IRprecipitation"].end_time == dt.datetime(2020, 1, 31, 23, 59, 59)
        assert res["IRprecipitation"].resolution == 0.1
        assert res["IRprecipitation"].area.width == 3600
        assert res["IRprecipitation"].area.height == 1800
        assert res["IRprecipitation"].area.crs == CRS(pdict)
        np.testing.assert_almost_equal(res["IRprecipitation"].area.area_extent,
                                       (-179.95, -89.95, 179.95, 89.95), 5)


V06_VARIABLES = {
    "HQobservationTime": "HQobservationTime",
    "HQprecipitation": "HQprecipitation",
    "HQprecipSource": "HQprecipSource",
    "IRkalmanFilterWeight": "IRkalmanFilterWeight",
    "IRprecipitation": "IRprecipitation",
    "precipitationCal": "precipitationCal",
    "precipitationQualityIndex": "precipitationQualityIndex",
    "precipitationUncal": "precipitationUncal",
    "probabilityLiquidPrecipitation": "probabilityLiquidPrecipitation",
    "randomError": "randomError",
}
V07_VARIABLES = {
    "HQobservationTime": "Intermediate/MWobservationTime",
    "HQprecipitation": "Intermediate/MWprecipitation",
    "HQprecipSource": "Intermediate/MWprecipSource",
    "IRkalmanFilterWeight": "Intermediate/IRinfluence",
    "IRprecipitation": "Intermediate/IRprecipitation",
    "precipitationCal": "precipitation",
    "precipitationQualityIndex": "precipitationQualityIndex",
    "precipitationUncal": "Intermediate/precipitationUncal",
    "probabilityLiquidPrecipitation": "probabilityLiquidPrecipitation",
    "randomError": "randomError",
}
FILL_VALUE = np.float32(-9999.9)


def _variable_data(index):
    """Create (lon, lat) data that differs for each variable, with one missing pixel."""
    data = np.arange(12, dtype=np.float32).reshape((4, 3)) + 100 * index
    data[0, 0] = FILL_VALUE
    return data


def _write_imerg_file(path, variables):
    with h5py.File(path, "w") as h5:
        grid = h5.create_group("Grid")
        grid["time"] = np.zeros(1, dtype=np.int32)
        grid["lon"] = np.linspace(-135, 135, 4, dtype=np.float32)
        grid["lat"] = np.linspace(-60, 60, 3, dtype=np.float32)
        for dim in ("time", "lon", "lat"):
            grid[dim].make_scale(dim)
        for index, name in enumerate(variables.values()):
            var = grid.create_dataset(name, data=_variable_data(index)[np.newaxis])
            var.attrs["_FillValue"] = FILL_VALUE
            for axis, dim in enumerate(("time", "lon", "lat")):
                var.dims[axis].attach_scale(grid[dim])
    return path


@pytest.mark.parametrize(
    ("filename", "variables"),
    [
        ("3B-HHR.MS.MRG.3IMERG.20200131-S233000-E235959.1410.V06B.HDF5", V06_VARIABLES),
        ("3B-HHR.MS.MRG.3IMERG.20200131-S233000-E235959.1410.V07B.HDF5", V07_VARIABLES),
        ("3B-HHR-E.MS.MRG.3IMERG.20240701-S233000-E235959.1410.V07B.RT-H5", V07_VARIABLES),
        ("3B-HHR-L.MS.MRG.3IMERG.20240701-S233000-E235959.1410.V07B.RT-H5", V07_VARIABLES),
    ],
)
def test_load_all_datasets_from_v06_and_v07_files(tmp_path, filename, variables):
    """Test that each dataset is read from the variable that holds it in that version."""
    scn = Scene(reader="gpm_imerg", filenames=[_write_imerg_file(tmp_path / filename, variables)])
    assert set(scn.available_dataset_names()) == set(variables)

    scn.load(list(variables))
    for index, name in enumerate(variables):
        expected = _variable_data(index)
        expected[0, 0] = np.nan
        assert scn[name].dims == ("y", "x")
        np.testing.assert_array_equal(scn[name].values, expected.T[::-1])


def test_missing_variable_is_not_loaded(tmp_path, caplog):
    """Test that a variable that is absent from the file is reported and the others are loaded."""
    variables = {name: path for name, path in V07_VARIABLES.items() if name != "precipitationCal"}
    path = _write_imerg_file(tmp_path / "3B-HHR.MS.MRG.3IMERG.20200131-S233000-E235959.1410.V07B.HDF5", variables)
    scn = Scene(reader="gpm_imerg", filenames=[path])

    scn.load(["precipitationCal", "randomError"])
    assert "randomError" in scn
    assert "precipitationCal" not in scn
    assert "Unable to find any of the possible keys" in caplog.text
