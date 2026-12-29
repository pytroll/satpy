"""Module for testing the satpy.readers.viirs_sdr module."""

import datetime as dt
import logging
import os
from unittest import mock

import dask.array as da
import numpy as np
import pytest

from satpy.dataset.dataid import DataQuery
from satpy.readers.core.viirs_atms_sdr import DATASET_KEYS
from satpy.tests.reader_tests.test_hdf5_utils import FakeHDF5FileHandler

DEFAULT_FILE_DTYPE = np.uint16
DEFAULT_FILE_SHAPE = (32, 300)
# Mimicking one scan line of data
DEFAULT_FILE_DATA = np.arange(DEFAULT_FILE_SHAPE[0] * DEFAULT_FILE_SHAPE[1],
                              dtype=DEFAULT_FILE_DTYPE).reshape(DEFAULT_FILE_SHAPE)
DEFAULT_FILE_FACTORS = np.array([2.0, 1.0], dtype=np.float32)
FILENAME_SUFFIX = "_npp_d20120225_t1801245_e1802487_b01708_c20120226002130255476_noaa_ops.h5"


class FakeHDF5FileHandler2(FakeHDF5FileHandler):
    """Swap-in HDF5 File Handler."""

    _num_test_granules = 1
    _num_scans_per_gran = [48]

    def __init__(self, filename, filename_info, filetype_info, include_factors=True):
        """Create fake file handler."""
        self.include_factors = include_factors
        super(FakeHDF5FileHandler2, self).__init__(filename, filename_info, filetype_info)

    @staticmethod
    def _add_basic_metadata_to_file_content(file_content, filename_info, num_grans):
        start_time = filename_info["start_time"]
        end_time = filename_info["end_time"].replace(year=start_time.year,
                                                     month=start_time.month,
                                                     day=start_time.day)
        begin_date = start_time.strftime("%Y%m%d")
        begin_date = np.array(begin_date)

        begin_time = start_time.strftime("%H%M%S.%fZ")
        begin_time = np.array(begin_time)

        ending_date = end_time.strftime("%Y%m%d")
        ending_time = end_time.strftime("%H%M%S.%fZ")
        new_file_content = {
            "{prefix2}/attr/AggregateNumberGranules": num_grans,
            "{prefix2}/attr/AggregateBeginningDate": begin_date,
            "{prefix2}/attr/AggregateBeginningTime": begin_time,
            "{prefix2}/attr/AggregateEndingDate": ending_date,
            "{prefix2}/attr/AggregateEndingTime": ending_time,
            "{prefix2}/attr/G-Ring_Longitude": np.array([0.0, 0.1, 0.2, 0.3]),
            "{prefix2}/attr/G-Ring_Latitude": np.array([0.0, 0.1, 0.2, 0.3]),
            "{prefix2}/attr/AggregateBeginningOrbitNumber": "{0:d}".format(filename_info["orbit"]),
            "{prefix2}/attr/AggregateEndingOrbitNumber": "{0:d}".format(filename_info["orbit"]),
            "{prefix1}/attr/Instrument_Short_Name": "VIIRS",
            "/attr/Platform_Short_Name": "NPP",
        }
        file_content.update(new_file_content)

    def _add_granule_specific_info_to_file_content(
            self,
            file_content, dataset_group, num_granules, num_scans_per_granule,
            gran_group_prefix):
        lons_lists = self._get_per_granule_lons()
        lats_lists = self._get_per_granule_lats()
        file_content["{prefix3}/NumberOfScans"] = np.array([48] * num_granules)
        for granule_idx in range(num_granules):
            prefix_gran = "{prefix}/{dataset_group}_Gran_{idx}".format(prefix=gran_group_prefix,
                                                                       dataset_group=dataset_group,
                                                                       idx=granule_idx)
            num_scans = num_scans_per_granule[granule_idx]
            file_content[prefix_gran + "/attr/N_Number_Of_Scans"] = num_scans
            file_content[prefix_gran + "/attr/G-Ring_Longitude"] = lons_lists[granule_idx]
            file_content[prefix_gran + "/attr/G-Ring_Latitude"] = lats_lists[granule_idx]

    @staticmethod
    def _get_per_granule_lons():
        return [
            np.array(
                [
                    50.51393, 49.566296, 48.865967, 18.96082, -4.0238385,
                    -7.05221, -10.405702, 14.638646
                ],
                dtype=np.float32),
            np.array(
                [
                    53.52594, 51.685738, 50.439102, 14.629087, -10.247547,
                    -13.951393, -18.256989, 8.36572
                ],
                dtype=np.float32),
            np.array(
                [
                    59.386833, 55.770416, 53.38952, 8.353765, -18.062435,
                    -22.608992, -27.867302, -1.3537619
                ],
                dtype=np.float32),
            np.array(
                [
                    72.50243, 64.17125, 59.15234, -1.3654504, -27.620953,
                    -33.091743, -39.28113, -17.749891
                ],
                dtype=np.float32)
        ]

    @staticmethod
    def _get_per_granule_lats():
        return [
            np.array(
                [
                    67.969505, 65.545685, 63.103046, 61.853905, 55.169273,
                    57.062447, 58.86063, 66.495514
                ],
                dtype=np.float32),
            np.array(
                [
                    72.74879, 70.2493, 67.84738, 66.49691, 58.77254,
                    60.465942, 62.11525, 71.08249
                ],
                dtype=np.float32),
            np.array(
                [
                    77.393425, 74.977875, 72.62976, 71.083435, 62.036346,
                    63.465122, 64.78075, 75.36842
                ],
                dtype=np.float32),
            np.array(
                [
                    81.67615, 79.49934, 77.278656, 75.369415, 64.72178,
                    65.78417, 66.66166, 79.00025
                ],
                dtype=np.float32),
        ]

    def _add_data_info_to_file_content(self, file_content, filename, data_var_prefix, num_grans):
        # SDR files always produce data with 48 scans per granule even if there are less
        total_rows = DEFAULT_FILE_SHAPE[0] * 48 * num_grans
        new_shape = (total_rows, DEFAULT_FILE_SHAPE[1])
        if filename[2:5] in ["M{:02d}".format(x) for x in range(12)] + ["I01", "I02", "I03"]:
            keys = ["Radiance", "Reflectance"]
        elif filename[2:5] in ["M{:02d}".format(x) for x in range(12, 17)] + ["I04", "I05"]:
            keys = ["Radiance", "BrightnessTemperature"]
        else:
            # DNB
            keys = ["Radiance"]

        for k in keys:
            k = data_var_prefix + "/" + k
            file_content[k] = np.repeat(DEFAULT_FILE_DATA.copy(), 48 * num_grans, axis=0)
            file_content[k + "/shape"] = new_shape
            if self.include_factors:
                file_content[k + "Factors"] = np.repeat(
                    DEFAULT_FILE_FACTORS.copy()[None, :], num_grans, axis=0).ravel()

    @staticmethod
    def _add_geolocation_info_to_file_content(file_content, filename, data_var_prefix, num_grans):
        # SDR files always produce data with 48 scans per granule even if there are less
        total_rows = DEFAULT_FILE_SHAPE[0] * 48 * num_grans
        new_shape = (total_rows, DEFAULT_FILE_SHAPE[1])
        is_dnb = filename[:5] not in ["GMODO", "GIMGO"]
        if not is_dnb:
            lon_data = np.linspace(15, 55, DEFAULT_FILE_SHAPE[1]).astype(DEFAULT_FILE_DTYPE)
            lat_data = np.linspace(55, 75, DEFAULT_FILE_SHAPE[1]).astype(DEFAULT_FILE_DTYPE)
        else:
            lon_data = np.linspace(5, 45, DEFAULT_FILE_SHAPE[1]).astype(DEFAULT_FILE_DTYPE)
            lat_data = np.linspace(45, 65, DEFAULT_FILE_SHAPE[1]).astype(DEFAULT_FILE_DTYPE)

        for k in ["Latitude"]:
            k = data_var_prefix + "/" + k
            file_content[k] = lat_data
            file_content[k] = np.repeat([file_content[k]], total_rows, axis=0)
            file_content[k + "/shape"] = new_shape
        for k in ["Longitude"]:
            k = data_var_prefix + "/" + k
            file_content[k] = lon_data
            file_content[k] = np.repeat([file_content[k]], total_rows, axis=0)
            file_content[k + "/shape"] = new_shape

        angles = ["SolarZenithAngle",
                  "SolarAzimuthAngle",
                  "SatelliteZenithAngle",
                  "SatelliteAzimuthAngle"]
        if is_dnb:
            angles += ["LunarZenithAngle", "LunarAzimuthAngle"]
        for k in angles:
            k = data_var_prefix + "/" + k
            file_content[k] = lon_data  # close enough to SZA
            file_content[k] = np.repeat([file_content[k]], total_rows, axis=0)
            file_content[k + "/shape"] = new_shape

    @staticmethod
    def _add_geo_ref(file_content, filename):
        if filename[:3] == "SVI":
            geo_prefix = "GIMGO"
        elif filename[:3] == "SVM":
            geo_prefix = "GMODO"
        else:
            geo_prefix = None
        if geo_prefix:
            file_content["/attr/N_GEO_Ref"] = geo_prefix + filename[5:]

    @staticmethod
    def _convert_numpy_content_to_dataarray(final_content):
        import dask.array as da
        from xarray import DataArray
        for key, val in final_content.items():
            if isinstance(val, np.ndarray):
                val = da.from_array(val, chunks=val.shape)
                if val.ndim > 1:
                    final_content[key] = DataArray(val, dims=("y", "x"))
                else:
                    final_content[key] = DataArray(val)

    def get_test_content(self, filename, filename_info, filetype_info):
        """Mimic reader input file content."""
        filename = os.path.basename(filename)
        final_content = {}
        for dataset in self.datasets:
            dataset_group = DATASET_KEYS[dataset]
            prefix1 = "Data_Products/{dataset_group}".format(dataset_group=dataset_group)
            prefix2 = "{prefix}/{dataset_group}_Aggr".format(prefix=prefix1, dataset_group=dataset_group)
            prefix3 = "All_Data/{dataset_group}_All".format(dataset_group=dataset_group)

            file_content = {}
            self._add_basic_metadata_to_file_content(file_content, filename_info, self._num_test_granules)
            self._add_granule_specific_info_to_file_content(file_content, dataset_group,
                                                            self._num_test_granules, self._num_scans_per_gran,
                                                            prefix1)
            self._add_geo_ref(file_content, filename)

            for k, v in list(file_content.items()):
                file_content[k.format(prefix1=prefix1, prefix2=prefix2, prefix3=prefix3)] = v

            if filename[:3] in ["SVM", "SVI", "SVD"]:
                self._add_data_info_to_file_content(file_content, filename, prefix3,
                                                    self._num_test_granules)
            elif filename[0] == "G":
                self._add_geolocation_info_to_file_content(file_content, filename, prefix3,
                                                           self._num_test_granules)
            final_content.update(file_content)
        self._convert_numpy_content_to_dataarray(final_content)
        return final_content


def _make_filenames(base_dir, *prefixes):
    """Create VIIRS SDR file paths in ``base_dir`` for each file type prefix."""
    return [os.fspath(base_dir / (prefix + FILENAME_SUFFIX)) for prefix in prefixes]


def _touch_geo_files(base_dir, *prefixes):
    """Create empty VIIRS SDR geolocation files in ``base_dir``."""
    for geo_fn in _make_filenames(base_dir, *prefixes):
        open(geo_fn, "w").close()


def _expected_unnormalized_reflectance(num_rows, num_granules, sza_range):
    """Compute the unnormalized reflectance expected from the fake file content.

    The fake reflectance is the default file data with every row repeated once per scan of every granule,
    scaled by the default factors and converted to percent. The fake solar zenith angle is the same row of
    evenly spaced whole degrees on every line, spanning ``sza_range``.
    """
    counts = np.repeat(DEFAULT_FILE_DATA, 48 * num_granules, axis=0)[:num_rows]
    reflectance = (counts * DEFAULT_FILE_FACTORS[0] + DEFAULT_FILE_FACTORS[1]) * 100
    sza = np.linspace(*sza_range, DEFAULT_FILE_SHAPE[1]).astype(DEFAULT_FILE_DTYPE)
    return reflectance * np.cos(np.deg2rad(sza))


class TestVIIRSSDRReader:
    """Test VIIRS SDR Reader."""

    yaml_file = "viirs_sdr.yaml"

    def _assert_reflectance_properties(self, data_arr, num_scans=16, with_area=True):
        assert np.issubdtype(data_arr.dtype, np.float32)
        assert data_arr.attrs["calibration"] == "reflectance"
        assert data_arr.attrs["units"] == "%"
        assert data_arr.attrs["rows_per_scan"] == num_scans
        if with_area:
            assert "area" in data_arr.attrs
            assert data_arr.attrs["area"] is not None
            assert data_arr.attrs["area"].shape == data_arr.shape
        else:
            assert "area" not in data_arr.attrs

    def _assert_bt_properties(self, data_arr, num_scans=16, with_area=True):
        assert np.issubdtype(data_arr.dtype, np.float32)
        assert data_arr.attrs["calibration"] == "brightness_temperature"
        assert data_arr.attrs["units"] == "K"
        assert data_arr.attrs["rows_per_scan"] == num_scans
        if with_area:
            assert "area" in data_arr.attrs
            assert data_arr.attrs["area"] is not None
            assert data_arr.attrs["area"].shape == data_arr.shape
        else:
            assert "area" not in data_arr.attrs

    def _assert_dnb_radiance_properties(self, data_arr, with_area=True):
        assert np.issubdtype(data_arr.dtype, np.float32)
        assert data_arr.attrs["calibration"] == "radiance"
        assert data_arr.attrs["units"] == "W m-2 sr-1"
        assert data_arr.attrs["rows_per_scan"] == 16
        if with_area:
            assert "area" in data_arr.attrs
            assert data_arr.attrs["area"] is not None
            assert data_arr.attrs["area"].shape == data_arr.shape
        else:
            assert "area" not in data_arr.attrs

    def setup_method(self):
        """Wrap HDF5 file handler with our own fake handler."""
        from satpy._config import config_search_paths
        from satpy.readers.core.viirs_atms_sdr import JPSS_SDR_FileHandler
        self.reader_configs = config_search_paths(os.path.join("readers", self.yaml_file))
        # http://stackoverflow.com/questions/12219967/how-to-mock-a-base-class-with-python-mock-library
        self.p = mock.patch.object(JPSS_SDR_FileHandler, "__bases__", (FakeHDF5FileHandler2,))
        self.p.start()
        self.p.is_local = True

    def teardown_method(self):
        """Stop wrapping the HDF5 file handler."""
        self.p.stop()

    @pytest.mark.parametrize(
        ("filter_parameters", "expected_num_fhs"),
        [
            pytest.param({}, 1, id="no_filter"),
            pytest.param({"start_time": dt.datetime(2012, 2, 26)}, 0, id="start_time_beyond"),
            pytest.param({"end_time": dt.datetime(2012, 2, 24)}, 0, id="end_time_beyond"),
            pytest.param({"start_time": dt.datetime(2012, 2, 24), "end_time": dt.datetime(2012, 2, 26)}, 1,
                         id="start_end_time"),
        ],
    )
    def test_init(self, tmp_path, filter_parameters, expected_num_fhs):
        """Test basic init with and without time filters around the provided file."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs, filter_parameters=filter_parameters)
        fhs = r.create_filehandlers(_make_filenames(tmp_path, "SVI01"))
        assert sum(len(ft_fhs) for ft_fhs in fhs.values()) == expected_num_fhs

    def test_init_start_time_is_nodate(self, tmp_path):
        """Test basic init with start_time being set to the no-date 1/1-1958."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        with pytest.raises(ValueError, match="Datetime invalid 1958-01-01 00:00:00"):
            _ = r.create_filehandlers([
                os.fspath(tmp_path / "SVI01_npp_d19580101_t0000000_e0001261_b01708_c20120226002130255476_noaa_ops.h5"),
            ])

    @pytest.mark.parametrize(
        ("use_tc", "input_geo", "geo_on_disk", "expected_lon_lat_min"),
        [
            pytest.param(None, (), (), None, id="no_geo"),
            pytest.param(None, (), ("GMTCO", "GMODO"), (5, 45), id="find_geo"),
            pytest.param(None, ("GMTCO",), ("GMTCO", "GMODO"), (5, 45), id="provided_geo"),
            pytest.param(False, ("GMTCO", "GMODO"), ("GMTCO", "GMODO"), (15, 55), id="use_nontc"),
            pytest.param(None, ("GMODO",), ("GMODO",), (15, 55), id="nontc_when_tc_unavailable"),
        ],
    )
    def test_load_all_m_reflectances(self, tmp_path, use_tc, input_geo, geo_on_disk, expected_lon_lat_min):
        """Load all M band reflectances with different geolocation files provided or on disk."""
        from satpy.readers.core.loading import load_reader
        m_bands = [f"M{band_num:02d}" for band_num in range(1, 12)]
        r = load_reader(self.reader_configs, use_tc=use_tc)
        loadables = r.select_files_from_pathnames(
            _make_filenames(tmp_path, *[f"SV{band}" for band in m_bands], *input_geo))
        _touch_geo_files(tmp_path, *geo_on_disk)
        r.create_filehandlers(loadables, {"use_tc": use_tc})
        ds = r.load(m_bands)
        assert len(ds) == 11
        with_area = expected_lon_lat_min is not None
        for d in ds.values():
            self._assert_reflectance_properties(d, with_area=with_area)
            if not with_area:
                continue
            assert d.attrs["area"].lons.min() == expected_lon_lat_min[0]
            assert d.attrs["area"].lats.min() == expected_lon_lat_min[1]
            assert d.attrs["area"].lons.attrs["rows_per_scan"] == 16
            assert d.attrs["area"].lats.attrs["rows_per_scan"] == 16

    def test_load_all_m_bts(self, tmp_path):
        """Load all M band brightness temperatures."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(
            tmp_path, "SVM12", "SVM13", "SVM14", "SVM15", "SVM16", "GMTCO"))
        r.create_filehandlers(loadables)
        ds = r.load(["M12",
                     "M13",
                     "M14",
                     "M15",
                     "M16",
                     ])
        assert len(ds) == 5
        for d in ds.values():
            self._assert_bt_properties(d, with_area=True)

    def test_load_dnb_sza_no_factors(self, tmp_path):
        """Load DNB solar zenith angle with no scaling factors.

        The angles in VIIRS SDRs should never have scaling factors so we test
        it that way.

        """
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "GDNBO"))
        r.create_filehandlers(loadables, {"include_factors": False})
        ds = r.load(["dnb_solar_zenith_angle",
                     "dnb_solar_azimuth_angle",
                     "dnb_satellite_zenith_angle",
                     "dnb_satellite_azimuth_angle",
                     "dnb_lunar_zenith_angle",
                     "dnb_lunar_azimuth_angle"])
        assert len(ds) == 6
        for d in ds.values():
            assert np.issubdtype(d.dtype, np.float32)
            assert d.attrs["units"] == "degrees"
            assert d.attrs["rows_per_scan"] == 16
            assert "area" in d.attrs
            assert d.attrs["area"] is not None

    def test_load_all_m_radiances(self, tmp_path):
        """Load all M band radiances."""
        from satpy.readers.core.loading import load_reader
        from satpy.tests.utils import make_dsq
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(
            tmp_path,
            "SVM01", "SVM02", "SVM03", "SVM04", "SVM05", "SVM06",
            "SVM07", "SVM08", "SVM09", "SVM10", "SVM11", "SVM12",
            "SVM13", "SVM14", "SVM15", "SVM16", "GMTCO",
        ))
        r.create_filehandlers(loadables)
        ds = r.load([
            make_dsq(name="M01", calibration="radiance"),
            make_dsq(name="M02", calibration="radiance"),
            make_dsq(name="M03", calibration="radiance"),
            make_dsq(name="M04", calibration="radiance"),
            make_dsq(name="M05", calibration="radiance"),
            make_dsq(name="M06", calibration="radiance"),
            make_dsq(name="M07", calibration="radiance"),
            make_dsq(name="M08", calibration="radiance"),
            make_dsq(name="M09", calibration="radiance"),
            make_dsq(name="M10", calibration="radiance"),
            make_dsq(name="M11", calibration="radiance"),
            make_dsq(name="M12", calibration="radiance"),
            make_dsq(name="M13", calibration="radiance"),
            make_dsq(name="M14", calibration="radiance"),
            make_dsq(name="M15", calibration="radiance"),
            make_dsq(name="M16", calibration="radiance"),
        ])
        assert len(ds) == 16
        for d in ds.values():
            assert np.issubdtype(d.dtype, np.float32)
            assert d.attrs["calibration"] == "radiance"
            assert d.attrs["modifiers"] == ()
            assert d.attrs["units"] == "W m-2 um-1 sr-1"
            assert d.attrs["rows_per_scan"] == 16
            assert "area" in d.attrs
            assert d.attrs["area"] is not None

    @pytest.mark.parametrize(
        ("include_factors", "expected_first_values"),
        [
            # default scale factors are 2 and offset 1
            # multiply DNB by 10000 should mean the first two values of 0 and 1 should be:
            # data * factor * 10000 + offset * 10000
            # 0 * 2 * 10000 + 1 * 10000 => 10000
            # 1 * 2 * 10000 + 1 * 10000 => 30000
            pytest.param(True, [10000, 30000], id="factors"),
            # no scale factors, default factor 1 and offset 0
            # 0 * 1 * 10000 + 0 * 10000 => 0
            # 1 * 1 * 10000 + 0 * 10000 => 10000
            pytest.param(False, [0, 10000], id="no_factors"),
        ],
    )
    def test_load_dnb(self, tmp_path, include_factors, expected_first_values):
        """Load DNB dataset with and without provided scale factors."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVDNB", "GDNBO"))
        r.create_filehandlers(loadables, {"include_factors": include_factors})
        ds = r.load(["DNB"])
        assert len(ds) == 1
        for d in ds.values():
            np.testing.assert_array_equal(d.values[0, :2], expected_first_values)
            self._assert_dnb_radiance_properties(d, with_area=True)

    def test_load_i_no_files(self, tmp_path):
        """Load I01 when only DNB files are provided."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVDNB", "GDNBO"))
        r.create_filehandlers(loadables)
        assert "I01" not in [x["name"] for x in r.available_dataset_ids]
        ds = r.load(["I01"])
        assert len(ds) == 0

    def test_load_all_i_reflectances_provided_geo(self, tmp_path):
        """Load all I band reflectances with geo files provided."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(
            tmp_path, "SVI01", "SVI02", "SVI03", "GITCO"))
        r.create_filehandlers(loadables)
        ds = r.load(["I01",
                     "I02",
                     "I03",
                     ])
        assert len(ds) == 3
        for d in ds.values():
            self._assert_reflectance_properties(d, num_scans=32)
            assert d.attrs["area"].lons.min() == 5
            assert d.attrs["area"].lats.min() == 45
            assert d.attrs["area"].lons.attrs["rows_per_scan"] == 32
            assert d.attrs["area"].lats.attrs["rows_per_scan"] == 32

    def test_load_all_i_bts(self, tmp_path):
        """Load all I band brightness temperatures."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVI04", "SVI05", "GITCO"))
        r.create_filehandlers(loadables)
        ds = r.load(["I04",
                     "I05",
                     ])
        assert len(ds) == 2
        for d in ds.values():
            self._assert_bt_properties(d, num_scans=32)

    def test_load_all_i_radiances(self, tmp_path):
        """Load all I band radiances."""
        from satpy.readers.core.loading import load_reader
        from satpy.tests.utils import make_dsq
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(
            tmp_path, "SVI01", "SVI02", "SVI03", "SVI04", "SVI05", "GITCO"))
        r.create_filehandlers(loadables)
        ds = r.load([
            make_dsq(name="I01", calibration="radiance"),
            make_dsq(name="I02", calibration="radiance"),
            make_dsq(name="I03", calibration="radiance"),
            make_dsq(name="I04", calibration="radiance"),
            make_dsq(name="I05", calibration="radiance"),
        ])
        assert len(ds) == 5
        for d in ds.values():
            assert np.issubdtype(d.dtype, np.float32) is True
            assert d.attrs["calibration"] == "radiance"
            assert d.attrs["modifiers"] == ()
            assert d.attrs["units"] == "W m-2 um-1 sr-1"
            assert d.attrs["rows_per_scan"] == 32
            assert "area" in d.attrs
            assert d.attrs["area"] is not None

    @pytest.mark.parametrize(
        ("bands", "geo", "rows_per_scan"),
        [
            pytest.param(["I01", "I02", "I03"], "GITCO", 32, id="i_bands"),
            pytest.param([f"M{band_num:02d}" for band_num in range(1, 12)], "GMTCO", 16, id="m_bands"),
        ],
    )
    def test_load_unnormalized_reflectance(self, tmp_path, bands, geo, rows_per_scan):
        """Load unnormalized reflectances, the SDR reflectance times the cosine of the solar zenith angle."""
        from satpy.readers.core.loading import load_reader
        from satpy.tests.utils import make_dsq
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, *[f"SV{band}" for band in bands], geo))
        r.create_filehandlers(loadables)
        ds = r.load([make_dsq(name=band, calibration="unnormalized_reflectance") for band in bands])
        assert len(ds) == len(bands)
        expected = _expected_unnormalized_reflectance(rows_per_scan * 48, 1, (5, 45))
        for data_id, data_arr in ds.items():
            assert data_id["modifiers"] == ()
            assert isinstance(data_arr.data, da.Array)
            assert data_arr.dtype == np.float32
            assert data_arr.attrs["calibration"] == "unnormalized_reflectance"
            assert data_arr.attrs["standard_name"] == (
                "product_of_cosine_solar_zenith_angle_and_toa_bidirectional_reflectance")
            assert data_arr.attrs["units"] == "%"
            assert data_arr.attrs["modifiers"] == ()
            assert not data_arr.attrs.get("sunz_corrected", False)
            assert data_arr.attrs["rows_per_scan"] == rows_per_scan
            assert data_arr.attrs["area"].shape == data_arr.shape
            np.testing.assert_allclose(data_arr.values, expected, rtol=1e-6)

    @pytest.mark.parametrize(
        ("use_tc", "input_geo", "geo_on_disk", "expected_sza_range"),
        [
            pytest.param(None, (), ("GMTCO", "GMODO"), (5, 45), id="find_geo"),
            pytest.param(False, ("GMTCO", "GMODO"), ("GMTCO", "GMODO"), (15, 55), id="use_nontc"),
            pytest.param(None, ("GMODO",), ("GMODO",), (15, 55), id="nontc_when_tc_unavailable"),
            pytest.param(False, ("GMTCO",), ("GMTCO",), (5, 45), id="tc_when_nontc_unavailable"),
        ],
    )
    def test_load_unnormalized_reflectance_geolocation(self, tmp_path, use_tc, input_geo, geo_on_disk,
                                                       expected_sza_range):
        """Use the solar zenith angle from the same geolocation files as the longitudes and latitudes."""
        from satpy.readers.core.loading import load_reader
        from satpy.tests.utils import make_dsq
        r = load_reader(self.reader_configs, use_tc=use_tc)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVM05", *input_geo))
        _touch_geo_files(tmp_path, *geo_on_disk)
        r.create_filehandlers(loadables, {"use_tc": use_tc})
        ds = r.load([make_dsq(name="M05", calibration="unnormalized_reflectance")])
        data_arr = ds["M05"]
        # the fake longitudes and solar zenith angles have the same values, so this checks the files match
        assert data_arr.attrs["area"].lons.min() == expected_sza_range[0]
        np.testing.assert_allclose(data_arr.values, _expected_unnormalized_reflectance(768, 1, expected_sza_range),
                                   rtol=1e-6)

    @pytest.mark.parametrize(
        ("query", "expected_calibration", "expected_modifiers"),
        [
            pytest.param("I01", "reflectance", ("sunz_corrected_iband",), id="i_band_name"),
            pytest.param("M05", "reflectance", ("sunz_corrected",), id="m_band_name"),
            pytest.param(0.64, "reflectance", ("sunz_corrected_iband",), id="wavelength"),
            pytest.param(DataQuery(name="I01", modifiers=()), "unnormalized_reflectance", (), id="i_band_unmodified"),
            pytest.param(DataQuery(name="M05", modifiers=()), "unnormalized_reflectance", (), id="m_band_unmodified"),
        ],
    )
    def test_reflective_band_default_calibration(self, tmp_path, query, expected_calibration, expected_modifiers):
        """Check that reflectance stays the default and that an unmodified query gives unnormalized reflectance."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVI01", "SVM05", "GITCO", "GMTCO"))
        r.create_filehandlers(loadables)
        ds = r.load([query])
        (data_id,) = ds.keys()
        assert data_id["calibration"] == expected_calibration
        assert data_id["modifiers"] == expected_modifiers

    @pytest.mark.parametrize("name", ["I04", "M12", "DNB"])
    def test_unnormalized_reflectance_only_for_reflective_bands(self, name):
        """Check that bands without a reflectance don't have an unnormalized reflectance either."""
        from satpy.readers.core.loading import load_reader
        from satpy.tests.utils import make_dsq
        r = load_reader(self.reader_configs)
        with pytest.raises(KeyError):
            r.get_dataset_key(make_dsq(name=name, calibration="unnormalized_reflectance"))

    def test_load_unnormalized_reflectance_without_geolocation(self, tmp_path, caplog):
        """Skip unnormalized reflectances without geolocation files and still load the other datasets."""
        from satpy.readers.core.loading import load_reader
        from satpy.tests.utils import make_dsq
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVI01", "SVM05", "GMTCO"))
        r.create_filehandlers(loadables)
        with caplog.at_level(logging.ERROR):
            ds = r.load([
                make_dsq(name="I01", calibration="unnormalized_reflectance"),
                make_dsq(name="I01", calibration="reflectance"),
                make_dsq(name="M05", calibration="unnormalized_reflectance"),
            ])
        loaded = {(data_id["name"], data_id["calibration"].name) for data_id in ds}
        assert loaded == {("I01", "reflectance"), ("M05", "unnormalized_reflectance")}
        assert "No geolocation files found for I01" in caplog.text

    def test_load_unnormalized_reflectance_granule_mismatch(self, tmp_path, caplog):
        """Skip unnormalized reflectances when the geolocation files don't cover the same granules as the band."""
        from satpy.readers.core.loading import load_reader
        from satpy.tests.utils import make_dsq
        r = load_reader(self.reader_configs)
        second_granule = os.fspath(
            tmp_path / "SVI01_npp_d20120225_t1802499_e1804141_b01708_c20120226002130255476_noaa_ops.h5")
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVI01", "GITCO") + [second_granule])
        r.create_filehandlers(loadables)
        with caplog.at_level(logging.ERROR):
            ds = r.load([make_dsq(name="I01", calibration="unnormalized_reflectance")])
        assert len(ds) == 0
        assert "doesn't match the I01 shape" in caplog.text


class FakeHDF5FileHandlerAggr(FakeHDF5FileHandler2):
    """Swap-in HDF5 File Handler with 4 VIIRS Granules per file."""

    _num_test_granules = 4
    _num_scans_per_gran = [48] * 4


class TestAggrVIIRSSDRReader:
    """Test VIIRS SDR Reader."""

    yaml_file = "viirs_sdr.yaml"

    def setup_method(self):
        """Wrap HDF5 file handler with our own fake handler."""
        from satpy._config import config_search_paths
        from satpy.readers.viirs_sdr import VIIRSSDRFileHandler
        self.reader_configs = config_search_paths(os.path.join("readers", self.yaml_file))
        # http://stackoverflow.com/questions/12219967/how-to-mock-a-base-class-with-python-mock-library
        self.p = mock.patch.object(VIIRSSDRFileHandler, "__bases__", (FakeHDF5FileHandlerAggr,))
        self.p.start()
        self.p.is_local = True

    def teardown_method(self):
        """Stop wrapping the HDF5 file handler."""
        self.p.stop()

    def test_bounding_box(self, tmp_path):
        """Test bounding box."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVI01"))
        r.create_filehandlers(loadables)
        # make sure we have some files
        expected_lons = [
            72.50243, 64.17125, 59.15234, 59.386833, 55.770416, 53.38952, 53.52594, 51.685738, 50.439102, 50.51393,
            49.566296, 48.865967, 18.96082, -4.0238385, -7.05221, -10.247547, -13.951393, -18.062435, -22.608992,
            -27.620953, -33.091743, -39.28113, -17.749891
        ]
        expected_lats = [
            81.67615, 79.49934, 77.278656, 77.393425, 74.977875, 72.62976, 72.74879, 70.2493, 67.84738, 67.969505,
            65.545685, 63.103046, 61.853905, 55.169273, 57.062447, 58.77254, 60.465942, 62.036346, 63.465122,
            64.72178, 65.78417, 66.66166, 79.00025
        ]
        lons, lats = r.file_handlers["generic_file"][0].get_bounding_box()
        np.testing.assert_allclose(lons, expected_lons)
        np.testing.assert_allclose(lats, expected_lats)


class FakeShortHDF5FileHandlerAggr(FakeHDF5FileHandler2):
    """Fake file that has less scans than usual in a couple granules."""

    _num_test_granules = 3
    _num_scans_per_gran = [47, 48, 47]


class TestShortAggrVIIRSSDRReader:
    """Test VIIRS SDR Reader with a file that has truncated granules."""

    yaml_file = "viirs_sdr.yaml"

    def setup_method(self):
        """Wrap HDF5 file handler with our own fake handler."""
        from satpy._config import config_search_paths
        from satpy.readers.core.viirs_atms_sdr import JPSS_SDR_FileHandler
        self.reader_configs = config_search_paths(os.path.join("readers", self.yaml_file))
        # http://stackoverflow.com/questions/12219967/how-to-mock-a-base-class-with-python-mock-library
        self.p = mock.patch.object(JPSS_SDR_FileHandler, "__bases__", (FakeShortHDF5FileHandlerAggr,))
        self.p.start()
        self.p.is_local = True

    def teardown_method(self):
        """Stop wrapping the HDF5 file handler."""
        self.p.stop()

    def test_load_truncated_band(self, tmp_path):
        """Test loading a single truncated band."""
        from satpy.readers.core.loading import load_reader
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVI01"))
        r.create_filehandlers(loadables)
        ds = r.load(["I01"])
        assert len(ds) == 1
        i01_data = ds["I01"].compute()
        expected_rows = sum(FakeShortHDF5FileHandlerAggr._num_scans_per_gran) * DEFAULT_FILE_SHAPE[0]
        assert i01_data.shape == (expected_rows, 300)

    def test_load_truncated_unnormalized_reflectance(self, tmp_path):
        """Test loading unnormalized reflectances from aggregated granules with fewer scans than usual."""
        from satpy.readers.core.loading import load_reader
        from satpy.tests.utils import make_dsq
        r = load_reader(self.reader_configs)
        loadables = r.select_files_from_pathnames(_make_filenames(tmp_path, "SVI01", "GITCO"))
        r.create_filehandlers(loadables)
        ds = r.load([make_dsq(name="I01", calibration="unnormalized_reflectance")])
        num_granules = len(FakeShortHDF5FileHandlerAggr._num_scans_per_gran)
        expected_rows = sum(FakeShortHDF5FileHandlerAggr._num_scans_per_gran) * DEFAULT_FILE_SHAPE[0]
        expected = _expected_unnormalized_reflectance(expected_rows, num_granules, (5, 45))
        np.testing.assert_allclose(ds["I01"].values, expected, rtol=1e-6)
