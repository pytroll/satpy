"""Tests for the VIIRS EDR Flood reader."""
import os

import numpy as np
import pytest

from satpy._config import config_search_paths
from satpy.tests.reader_tests.test_hdf4_utils import FakeHDF4FileHandler
from satpy.tests.utils import patch_base_classes

DEFAULT_FILE_DTYPE = np.uint16
DEFAULT_FILE_SHAPE = (10, 300)
DEFAULT_FILE_DATA = np.arange(DEFAULT_FILE_SHAPE[0] * DEFAULT_FILE_SHAPE[1],
                              dtype=DEFAULT_FILE_DTYPE).reshape(DEFAULT_FILE_SHAPE)


class FakeHDF4FileHandler2(FakeHDF4FileHandler):
    """Swap in HDF4 file handler."""

    def get_test_content(self, filename, filename_info, filename_type):
        """Mimic reader input file content."""
        file_content = {}
        file_content["/attr/Satellitename"] = filename_info["platform_shortname"]
        file_content["/attr/SensorIdentifyCode"] = "VIIRS"

        # only one dataset for the flood reader
        file_content["WaterDetection"] = DEFAULT_FILE_DATA
        file_content["WaterDetection/attr/_Fillvalue"] = 1
        file_content["WaterDetection/attr/scale_factor"] = 1.
        file_content["WaterDetection/attr/add_offset"] = 0.
        file_content["WaterDetection/attr/units"] = "none"
        file_content["WaterDetection/shape"] = DEFAULT_FILE_SHAPE
        file_content["WaterDetection/attr/ProjectionMinLatitude"] = 15.
        file_content["WaterDetection/attr/ProjectionMaxLatitude"] = 68.
        file_content["WaterDetection/attr/ProjectionMinLongitude"] = -124.
        file_content["WaterDetection/attr/ProjectionMaxLongitude"] = -61.

        # convert tp xarrays
        from xarray import DataArray
        for key, val in file_content.items():
            if isinstance(val, np.ndarray):
                attrs = {}
                for a in ["_Fillvalue", "units", "ProjectionMinLatitude", "ProjectionMaxLongitude",
                          "ProjectionMinLongitude", "ProjectionMaxLatitude"]:
                    if key + "/attr/" + a in file_content:
                        attrs[a] = file_content[key + "/attr/" + a]
                if val.ndim > 1:
                    file_content[key] = DataArray(val, dims=("fakeDim0", "fakeDim1"), attrs=attrs)
                else:
                    file_content[key] = DataArray(val, attrs=attrs)

        if "y" not in file_content["WaterDetection"].dims:
            file_content["WaterDetection"] = file_content["WaterDetection"].rename({"fakeDim0": "x", "fakeDim1": "y"})
        return file_content


class TestVIIRSEDRFloodReader:
    """Test VIIRS EDR Flood Reader."""

    yaml_file = "viirs_edr_flood.yaml"

    @pytest.fixture(autouse=True)
    def _fake_handler(self):
        """Wrap HDF4 file handler with own fake file handler."""
        from satpy.readers.viirs_edr_flood import VIIRSEDRFlood
        with patch_base_classes(VIIRSEDRFlood, FakeHDF4FileHandler2):
            yield

    @pytest.fixture
    def reader_configs(self):
        """Get the configuration files of the reader."""
        return config_search_paths(os.path.join("readers", self.yaml_file))

    def test_init(self, reader_configs):
        """Test basic init with no extra parameters."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(reader_configs)
        loadables = r.select_files_from_pathnames([
            "WATER_VIIRS_Prj_SVI_npp_d20180824_t1828213_e1839433_b35361_cspp_dev_10_300_01.hdf"
        ])
        assert len(loadables) == 1
        r.create_filehandlers(loadables)
        assert r.file_handlers

    def test_load_dataset(self, reader_configs):
        """Test loading all datasets from a full swath file."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(reader_configs)
        loadables = r.select_files_from_pathnames([
            "WATER_VIIRS_Prj_SVI_npp_d20180824_t1828213_e1839433_b35361_cspp_dev_10_300_01.hdf"
        ])
        r.create_filehandlers(loadables)
        datasets = r.load(["WaterDetection"])
        assert len(datasets) == 1
        for v in datasets.values():
            assert v.attrs["units"] == "none"

    def test_load_dataset_aoi(self, reader_configs):
        """Test loading all datasets from an area of interest file."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(reader_configs)
        loadables = r.select_files_from_pathnames([
            "WATER_VIIRS_Prj_SVI_npp_d20180824_t1828213_e1839433_b35361_cspp_dev_001_10_300_01.hdf"
        ])
        r.create_filehandlers(loadables)
        datasets = r.load(["WaterDetection"])
        assert len(datasets) == 1
        for v in datasets.values():
            assert v.attrs["units"] == "none"
