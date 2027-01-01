
"""Testing the yaml_reader module."""

import datetime as dt
import os
import random
import warnings
from tempfile import mkdtemp
from unittest.mock import MagicMock, call, patch

import dask.array as da
import numpy as np
import pytest
import xarray as xr

import satpy.readers.core.yaml_reader as yr
from satpy.dataset import DataQuery
from satpy.dataset.dataid import ModifierTuple
from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.pmw_channels_definitions import FrequencyDoubleSideBand, FrequencyRange
from satpy.tests.utils import make_dataid

MHS_YAML_READER_DICT = {
    "reader": {"name": "mhs_l1c_aapp",
               "description": "AAPP l1c Reader for AMSU-B/MHS data",
               "sensors": ["mhs"],
               "data_identification_keys": {"name": {"required": True},
                                            "frequency_double_sideband":
                                                {"type": FrequencyDoubleSideBand},
                                            "frequency_range": {"type": FrequencyRange},
                                            "resolution": None,
                                            "polarization": {"enum": ["H", "V"]},
                                            "calibration": {"enum": ["brightness_temperature"], "transitive": True},
                                            "modifiers": {"required": True,
                                                          "default": [],
                                                          "type": ModifierTuple}},
               "config_files": ("satpy/etc/readers/mhs_l1c_aapp.yaml",)},
    "datasets": {"1": {"name": "1",
                       "frequency_range": {"central": 89.0, "bandwidth": 2.8, "unit": "GHz"},
                       "polarization": "V",
                       "resolution": 16000,
                       "calibration": {"brightness_temperature": {"standard_name": "toa_brightness_temperature"}},
                       "coordinates": ["longitude", "latitude"],
                       "file_type": "mhs_aapp_l1c"},
                 "2": {"name": "2",
                       "frequency_range": {"central": 157.0, "bandwidth": 2.8, "unit": "GHz"},
                       "polarization": "V",
                       "resolution": 16000,
                       "calibration": {"brightness_temperature": {"standard_name": "toa_brightness_temperature"}},
                       "coordinates": ["longitude", "latitude"],
                       "file_type": "mhs_aapp_l1c"},
                 "3": {"name": "3",
                       "frequency_double_sideband": {"unit": "GHz",
                                                     "central": 183.31,
                                                     "side": 1.0,
                                                     "bandwidth": 1.0},
                       "polarization": "V",
                       "resolution": 16000,
                       "calibration": {"brightness_temperature": {"standard_name": "toa_brightness_temperature"}},
                       "coordinates": ["longitude", "latitude"],
                       "file_type": "mhs_aapp_l1c"}},
    "file_types": {"mhs_aapp_l1c": {"file_reader": BaseFileHandler,
                                    "file_patterns": [
                                        'mhsl1c_{platform_shortname}_{start_time:%Y%m%d_%H%M}_{orbit_number:05d}.l1c']}}}  # noqa


class FakeFH(BaseFileHandler):
    """Fake file handler class."""

    def __init__(self, start_time, end_time):
        """Initialize fake file handler."""
        super(FakeFH, self).__init__("", {}, {})
        self._start_time = start_time
        self._end_time = end_time
        self.get_bounding_box = MagicMock()
        fake_ds = MagicMock()
        fake_ds.return_value.dims = ["x", "y"]
        self.get_dataset = fake_ds
        self.combine_info = MagicMock()

    @property
    def start_time(self):
        """Return start time."""
        return self._start_time

    @property
    def end_time(self):
        """Return end time."""
        return self._end_time


class TestUtils:
    """Test the utility functions."""

    def test_get_filebase(self):
        """Check the get_filebase function."""
        base_dir = os.path.join(os.path.expanduser("~"), "data",
                                "satellite", "Sentinel-3")
        base_data = ("S3A_OL_1_EFR____20161020T081224_20161020T081524_"
                     "20161020T102406_0179_010_078_2340_SVL_O_NR_002.SEN3")
        base_dir = os.path.join(base_dir, base_data)
        pattern = ("{mission_id:3s}_OL_{processing_level:1s}_{datatype_id:_<6s"
                   "}_{start_time:%Y%m%dT%H%M%S}_{end_time:%Y%m%dT%H%M%S}_{cre"
                   "ation_time:%Y%m%dT%H%M%S}_{duration:4d}_{cycle:3d}_{relati"
                   "ve_orbit:3d}_{frame:4d}_{centre:3s}_{mode:1s}_{timeliness:"
                   "2s}_{collection:3s}.SEN3/geo_coordinates.nc")
        pattern = os.path.join(*pattern.split("/"))
        filename = os.path.join(base_dir, "Oa05_radiance.nc")
        expected = os.path.join(base_data, "Oa05_radiance.nc")
        assert yr._get_filebase(filename, pattern) == expected

    def test_match_filenames(self):
        """Check that matching filenames works."""
        # just a fake path for testing that doesn't have to exist
        base_dir = os.path.join(os.path.expanduser("~"), "data",
                                "satellite", "Sentinel-3")
        base_data = ("S3A_OL_1_EFR____20161020T081224_20161020T081524_"
                     "20161020T102406_0179_010_078_2340_SVL_O_NR_002.SEN3")
        base_dir = os.path.join(base_dir, base_data)
        pattern = ("{mission_id:3s}_OL_{processing_level:1s}_{datatype_id:_<6s"
                   "}_{start_time:%Y%m%dT%H%M%S}_{end_time:%Y%m%dT%H%M%S}_{cre"
                   "ation_time:%Y%m%dT%H%M%S}_{duration:4d}_{cycle:3d}_{relati"
                   "ve_orbit:3d}_{frame:4d}_{centre:3s}_{mode:1s}_{timeliness:"
                   "2s}_{collection:3s}.SEN3/geo_coordinates.nc")
        pattern = os.path.join(*pattern.split("/"))
        filenames = [os.path.join(base_dir, "Oa05_radiance.nc"),
                     os.path.join(base_dir, "geo_coordinates.nc")]
        expected = os.path.join(base_dir, "geo_coordinates.nc")
        assert yr._match_filenames(filenames, pattern) == {expected}

    def test_match_filenames_windows_forward_slash(self):
        """Check that matching filenames works on Windows with forward slashes.

        This is common from Qt5 which internally uses forward slashes everywhere.

        """
        # just a fake path for testing that doesn't have to exist
        base_dir = os.path.join(os.path.expanduser("~"), "data",
                                "satellite", "Sentinel-3")
        base_data = ("S3A_OL_1_EFR____20161020T081224_20161020T081524_"
                     "20161020T102406_0179_010_078_2340_SVL_O_NR_002.SEN3")
        base_dir = os.path.join(base_dir, base_data)
        pattern = ("{mission_id:3s}_OL_{processing_level:1s}_{datatype_id:_<6s"
                   "}_{start_time:%Y%m%dT%H%M%S}_{end_time:%Y%m%dT%H%M%S}_{cre"
                   "ation_time:%Y%m%dT%H%M%S}_{duration:4d}_{cycle:3d}_{relati"
                   "ve_orbit:3d}_{frame:4d}_{centre:3s}_{mode:1s}_{timeliness:"
                   "2s}_{collection:3s}.SEN3/geo_coordinates.nc")
        pattern = os.path.join(*pattern.split("/"))
        filenames = [os.path.join(base_dir, "Oa05_radiance.nc").replace(os.sep, "/"),
                     os.path.join(base_dir, "geo_coordinates.nc").replace(os.sep, "/")]
        expected = os.path.join(base_dir, "geo_coordinates.nc").replace(os.sep, "/")
        assert yr._match_filenames(filenames, pattern) == {expected}

    def test_listify_string(self):
        """Check listify_string."""
        assert yr.listify_string(None) == []
        assert yr.listify_string("some string") == ["some string"]
        assert yr.listify_string(["some", "string"]) == ["some", "string"]


class DummyReader(BaseFileHandler):
    """Dummy reader instance."""

    def __init__(self, filename, filename_info, filetype_info):
        """Initialize the dummy reader."""
        super(DummyReader, self).__init__(
            filename, filename_info, filetype_info)
        self._start_time = dt.datetime(2000, 1, 1, 12, 1)
        self._end_time = dt.datetime(2000, 1, 1, 12, 2)
        self.metadata = {}

    @property
    def start_time(self):
        """Return start time."""
        return self._start_time

    @property
    def end_time(self):
        """Return end time."""
        return self._end_time


class TestFileFileYAMLReaderMultiplePatterns:
    """Test units from FileYAMLReader with multiple readers."""

    @pytest.fixture
    def config(self):
        """Create a fake reader config."""
        patterns = ["a{something:3s}.bla",
                    "a0{something:2s}.bla"]
        res_dict = {"reader": {"name": "fake",
                               "sensors": ["canon"]},
                    "file_types": {"ftype1": {"name": "ft1",
                                              "file_patterns": patterns,
                                              "file_reader": DummyReader}},
                    "datasets": {"ch1": {"name": "ch01",
                                         "wavelength": [0.5, 0.6, 0.7],
                                         "calibration": "reflectance",
                                         "file_type": "ftype1",
                                         "coordinates": ["lons", "lats"]},
                                 "ch2": {"name": "ch02",
                                         "wavelength": [0.7, 0.75, 0.8],
                                         "calibration": "counts",
                                         "file_type": "ftype1",
                                         "coordinates": ["lons", "lats"]},
                                 "lons": {"name": "lons",
                                          "file_type": "ftype2"},
                                 "lats": {"name": "lats",
                                          "file_type": "ftype2"}}}

        return res_dict

    @pytest.fixture
    def reader(self, config):
        """Prepare a reader instance with a fake config."""
        return yr.FileYAMLReader(config,
                                 filter_parameters={
                                     "start_time": dt.datetime(2000, 1, 1),
                                     "end_time": dt.datetime(2000, 1, 2)})

    def test_select_from_pathnames(self, reader):
        """Check select_files_from_pathnames."""
        filelist = ["a001.bla", "a002.bla", "abcd.bla", "k001.bla", "a003.bli"]

        res = reader.select_files_from_pathnames(filelist)
        for expected in ["a001.bla", "a002.bla", "abcd.bla"]:
            assert expected in res
        assert len(res) == 3

    def test_fn_items_for_ft(self, config, reader):
        """Check filename_items_for_filetype."""
        filelist = ["a001.bla", "a002.bla", "abcd.bla", "k001.bla", "a003.bli"]
        ft_info = config["file_types"]["ftype1"]
        fiter = reader.filename_items_for_filetype(filelist, ft_info)

        filenames = dict(fname for fname in fiter)
        assert len(filenames.keys()) == 3

    def test_create_filehandlers(self, reader):
        """Check create_filehandlers."""
        filelist = ["a001.bla", "a002.bla", "a001.bla", "a002.bla",
                    "abcd.bla", "k001.bla", "a003.bli"]

        reader.create_filehandlers(filelist)
        assert len(reader.file_handlers["ftype1"]) == 3

    def test_serializable(self, reader):
        """Check that a reader is serializable by dask.

        This ensures users are able to serialize a Scene object that contains
        readers.
        """
        from distributed.protocol import deserialize, serialize
        filelist = ["a001.bla", "a002.bla", "a001.bla", "a002.bla",
                    "abcd.bla", "k001.bla", "a003.bli"]

        reader.create_filehandlers(filelist)
        cloned_reader = deserialize(*serialize(reader))
        assert reader.file_handlers.keys() == cloned_reader.file_handlers.keys()
        assert reader.all_ids == cloned_reader.all_ids


class TestFileYAMLReaderWithCustomIDKey:
    """Test units from FileYAMLReader with custom id_keys."""

    @pytest.fixture
    def config(self):
        """Create a fake reader config."""
        return MHS_YAML_READER_DICT

    @pytest.fixture
    def reader(self, config):
        """Set up the test case."""
        return yr.FileYAMLReader(config,
                                 filter_parameters={
                                     "start_time": dt.datetime(2000, 1, 1),
                                     "end_time": dt.datetime(2000, 1, 2),
                                 })

    def test_custom_type_with_dict_contents_gets_parsed_correctly(self, reader):
        """Test custom type with dictionary contents gets parsed correctly."""
        ds_ids = list(reader.all_dataset_ids)
        assert ds_ids[0]["frequency_range"] == FrequencyRange(89., 2.8, "GHz")

        assert ds_ids[2]["frequency_double_sideband"] == FrequencyDoubleSideBand(183.31, 1., 1., "GHz")


class TestFileFileYAMLReader:
    """Test units from FileYAMLReader."""

    @pytest.fixture
    def config(self):
        """Create a fake reader config."""
        patterns = ["a{something:3s}.bla"]
        res_dict = {"reader": {"name": "fake",
                               "sensors": ["canon"]},
                    "file_types": {"ftype1": {"name": "ft1",
                                              "file_reader": BaseFileHandler,
                                              "file_patterns": patterns}},
                    "datasets": {"ch1": {"name": "ch01",
                                         "wavelength": [0.5, 0.6, 0.7],
                                         "calibration": "reflectance",
                                         "file_type": "ftype1",
                                         "coordinates": ["lons", "lats"]},
                                 "ch2": {"name": "ch02",
                                         "wavelength": [0.7, 0.75, 0.8],
                                         "calibration": "counts",
                                         "file_type": "ftype1",
                                         "coordinates": ["lons", "lats"]},
                                 "lons": {"name": "lons",
                                          "file_type": "ftype2"},
                                 "lats": {"name": "lats",
                                          "file_type": "ftype2"}}}

        return res_dict

    @pytest.fixture
    def reader(self, config):
        """Prepare a reader instance with a fake config."""
        return yr.FileYAMLReader(config,
                                 filter_parameters={
                                     "start_time": dt.datetime(2000, 1, 1),
                                     "end_time": dt.datetime(2000, 1, 2),
                                 })

    def test_deprecated_passing_config_files(self):
        """Test that we get an exception when config files are passed to inti."""
        with pytest.raises(ValueError,
                           match="Passing config files to create a Reader is deprecated.*"):
            yr.FileYAMLReader("/path/to/some/file.yaml")

    def test_all_data_ids(self, config, reader):
        """Check that all datasets ids are returned."""
        for dataid in reader.all_dataset_ids:
            name = dataid["name"].replace("0", "")
            assert config["datasets"][name]["name"] == dataid["name"]
            if "wavelength" in config["datasets"][name]:
                assert config["datasets"][name]["wavelength"] == list(dataid["wavelength"])[:3]
            if "calibration" in config["datasets"][name]:
                assert config["datasets"][name]["calibration"] == dataid["calibration"]

    def test_all_dataset_names(self, reader):
        """Get all dataset names."""
        assert reader.all_dataset_names == set(["ch01", "ch02", "lons", "lats"])

    def test_available_dataset_ids(self, reader):
        """Get ids of the available datasets."""
        loadables = reader.select_files_from_pathnames(["a001.bla"])
        reader.create_filehandlers(loadables)
        assert set(reader.available_dataset_ids) == {make_dataid(name="ch02", wavelength=(0.7, 0.75, 0.8),
                                                                      calibration="counts", modifiers=()),
                                                          make_dataid(name="ch01", wavelength=(0.5, 0.6, 0.7),
                                                                      calibration="reflectance", modifiers=())}

    def test_available_dataset_names(self, reader):
        """Get ids of the available datasets."""
        loadables = reader.select_files_from_pathnames(["a001.bla"])
        reader.create_filehandlers(loadables)
        assert set(reader.available_dataset_names) == set(["ch01", "ch02"])

    def test_filter_fh_by_time(self, reader):
        """Check filtering filehandlers by time."""
        fh0 = FakeFH(dt.datetime(1999, 12, 30),
                     dt.datetime(1999, 12, 31))
        fh1 = FakeFH(dt.datetime(1999, 12, 31, 10, 0),
                     dt.datetime(2000, 1, 1, 12, 30))
        fh2 = FakeFH(dt.datetime(2000, 1, 1, 10, 0),
                     dt.datetime(2000, 1, 1, 12, 30))
        fh3 = FakeFH(dt.datetime(2000, 1, 1, 12, 30),
                     dt.datetime(2000, 1, 2, 12, 30))
        fh4 = FakeFH(dt.datetime(2000, 1, 2, 12, 30),
                     dt.datetime(2000, 1, 3, 12, 30))
        fh5 = FakeFH(dt.datetime(1999, 12, 31, 10, 0),
                     dt.datetime(2000, 1, 3, 12, 30))

        for idx, fh in enumerate([fh0, fh1, fh2, fh3, fh4, fh5]):
            res = reader.time_matches(fh.start_time, fh.end_time)
            # only the first one should be false
            assert res == (idx not in [0, 4])

        for idx, fh in enumerate([fh0, fh1, fh2, fh3, fh4, fh5]):
            res = reader.time_matches(fh.start_time, None)
            assert res == (idx not in [0, 1, 4, 5])

    @patch("satpy.readers.core.yaml_reader.get_area_def")
    @patch("satpy.readers.core.yaml_reader.AreaDefBoundary")
    @patch("satpy.readers.core.yaml_reader.Boundary")
    def test_file_covers_area(self, bnd, adb, gad, reader):
        """Test that area coverage is checked properly."""
        file_handler = FakeFH(dt.datetime(1999, 12, 31, 10, 0),
                              dt.datetime(2000, 1, 3, 12, 30))

        reader.filter_parameters["area"] = True
        bnd.return_value.contour_poly.intersection.return_value = True
        adb.return_value.contour_poly.intersection.return_value = True
        res = reader.check_file_covers_area(file_handler, True)
        assert res

        bnd.return_value.contour_poly.intersection.return_value = False
        adb.return_value.contour_poly.intersection.return_value = False
        res = reader.check_file_covers_area(file_handler, True)
        assert not res

        file_handler.get_bounding_box.side_effect = NotImplementedError()
        reader.filter_parameters["area"] = True
        res = reader.check_file_covers_area(file_handler, True)
        assert res

    def test_start_end_time(self, reader):
        """Check start and end time behaviours."""
        reader.file_handlers = {}

        with pytest.raises(RuntimeError):
            reader.start_time

        with pytest.raises(RuntimeError):
            reader.end_time

        fh0 = FakeFH(dt.datetime(1999, 12, 30, 0, 0),
                     dt.datetime(1999, 12, 31, 0, 0))
        fh1 = FakeFH(dt.datetime(1999, 12, 31, 10, 0),
                     dt.datetime(2000, 1, 1, 12, 30))
        fh2 = FakeFH(dt.datetime(2000, 1, 1, 10, 0),
                     dt.datetime(2000, 1, 1, 12, 30))
        fh3 = FakeFH(dt.datetime(2000, 1, 1, 12, 30),
                     dt.datetime(2000, 1, 2, 12, 30))
        fh4 = FakeFH(dt.datetime(2000, 1, 2, 12, 30),
                     dt.datetime(2000, 1, 3, 12, 30))
        fh5 = FakeFH(dt.datetime(1999, 12, 31, 10, 0),
                     dt.datetime(2000, 1, 3, 12, 30))

        reader.file_handlers = {
            "0": [fh1, fh2, fh3, fh4, fh5],
            "1": [fh0, fh1, fh2, fh3, fh4, fh5],
            "2": [fh2, fh3],
        }

        assert reader.start_time == dt.datetime(1999, 12, 30, 0, 0)
        assert reader.end_time == dt.datetime(2000, 1, 3, 12, 30)

    def test_select_from_pathnames(self, reader):
        """Check select_files_from_pathnames."""
        filelist = ["a001.bla", "a002.bla", "abcd.bla", "k001.bla", "a003.bli"]

        res = reader.select_files_from_pathnames(filelist)
        for expected in ["a001.bla", "a002.bla", "abcd.bla"]:
            assert expected in res

        assert 0 == len(reader.select_files_from_pathnames([]))

    def test_select_from_directory(self, reader):
        """Check select_files_from_directory."""
        filelist = ["a001.bla", "a002.bla", "abcd.bla", "k001.bla", "a003.bli"]
        dpath = mkdtemp()
        for fname in filelist:
            with open(os.path.join(dpath, fname), "w"):
                pass

        res = reader.select_files_from_directory(dpath)
        for expected in ["a001.bla", "a002.bla", "abcd.bla"]:
            assert os.path.join(dpath, expected) in res

        for fname in filelist:
            os.remove(os.path.join(dpath, fname))
        assert 0 == len(reader.select_files_from_directory(dpath))
        os.rmdir(dpath)

        from fsspec.implementations.local import LocalFileSystem

        class Silly(LocalFileSystem):
            def glob(self, pattern):
                return ["/grocery/apricot.nc", "/grocery/aubergine.nc"]

        res = reader.select_files_from_directory(dpath, fs=Silly())
        assert res == {"/grocery/apricot.nc", "/grocery/aubergine.nc"}

    def test_supports_sensor(self, reader):
        """Check supports_sensor."""
        assert reader.supports_sensor("canon")
        assert not reader.supports_sensor("nikon")

    @patch("satpy.readers.core.yaml_reader.StackedAreaDefinition")
    def test_load_area_def(self, sad, reader):
        """Test loading the area def for the reader."""
        dataid = MagicMock()
        file_handlers = []
        items = random.randrange(2, 10)
        for _i in range(items):
            file_handlers.append(MagicMock())
        final_area = reader._load_area_def(dataid, file_handlers)
        assert final_area == sad.return_value.squeeze.return_value

        args, kwargs = sad.call_args
        assert len(args) == items

    def test_preferred_filetype(self, reader):
        """Test finding the preferred filetype."""
        reader.file_handlers = {"a": "a", "b": "b", "c": "c"}
        assert reader._preferred_filetype(["c", "a"]) == "c"
        assert reader._preferred_filetype(["a", "c"]) == "a"
        assert reader._preferred_filetype(["d", "e"]) is None

    def test_get_coordinates_for_dataset_key(self, reader):
        """Test getting coordinates for a key."""
        ds_q = DataQuery(name="ch01", wavelength=(0.5, 0.6, 0.7, "µm"),
                         calibration="reflectance", modifiers=())
        res = reader._get_coordinates_for_dataset_key(ds_q)
        assert res == [make_dataid(name="lons"), make_dataid(name="lats")]

    def test_get_coordinates_for_dataset_key_without(self, reader):
        """Test getting coordinates for a key without coordinates."""
        ds_id = make_dataid(name="lons",
                            modifiers=())
        res = reader._get_coordinates_for_dataset_key(ds_id)
        assert res == []

    def test_get_coordinates_for_dataset_keys(self, reader):
        """Test getting coordinates for keys."""
        ds_id1 = make_dataid(name="ch01", wavelength=(0.5, 0.6, 0.7),
                             calibration="reflectance", modifiers=())
        ds_id2 = make_dataid(name="ch02", wavelength=(0.7, 0.75, 0.8),
                             calibration="counts", modifiers=())
        lons = make_dataid(name="lons", modifiers=())
        lats = make_dataid(name="lats", modifiers=())

        res = reader._get_coordinates_for_dataset_keys([ds_id1, ds_id2,
                                                             lons])
        expected = {ds_id1: [lons, lats], ds_id2: [lons, lats], lons: []}

        assert res == expected

    def test_get_file_handlers(self, reader):
        """Test getting filehandler to load a dataset."""
        ds_id1 = make_dataid(name="ch01", wavelength=(0.5, 0.6, 0.7),
                             calibration="reflectance", modifiers=())
        reader.file_handlers = {"ftype1": "bla"}

        assert reader._get_file_handlers(ds_id1) == "bla"

        lons = make_dataid(name="lons", modifiers=())
        assert reader._get_file_handlers(lons) is None

    @patch("satpy.readers.core.yaml_reader.xr")
    def test_load_entire_dataset(self, xarray, reader):
        """Check loading an entire dataset."""
        file_handlers = [FakeFH(None, None), FakeFH(None, None),
                         FakeFH(None, None), FakeFH(None, None)]

        proj = reader._load_dataset(None, {}, file_handlers)

        assert proj is xarray.concat.return_value


@pytest.mark.parametrize(
    ("filename", "exp_end_time"),
    [
        ("d20220619_t2351438_e0003050.h5", dt.datetime(2022, 6, 20, 0, 3, 5)),
        ("d20220619_t2341438_e2353050.h5", dt.datetime(2022, 6, 19, 23, 53, 5)),
    ],
)
def test_filter_filenames_end_time_without_date(filename, exp_end_time):
    """Check that an end time with no date in the filename is put on the right day."""
    res_dict = {"reader": {"name": "fake", "sensors": ["canon"]},
                "file_types": {"ftype1": {"name": "ft1",
                                          "file_reader": BaseFileHandler,
                                          "file_patterns": ["d{start_time:%Y%m%d_t%H%M%S%f}_e{end_time:%H%M%S%f}.h5"]}},
                "datasets": {}}
    reader = yr.FileYAMLReader(res_dict, filter_parameters={
        "start_time": dt.datetime(2022, 6, 19, 23, 50),
        "end_time": dt.datetime(2022, 6, 19, 23, 52),
    })
    filename_items = reader.filename_items_for_filetype([filename], res_dict["file_types"]["ftype1"])
    res = list(reader.filter_filenames_by_info(filename_items))
    assert len(res) == 1
    assert res[0][1]["end_time"].replace(microsecond=0) == exp_end_time


class TestFileYAMLReaderLoading:
    """Tests for FileYAMLReader.load."""

    @pytest.fixture
    def lons(self):
        """Create fake longitudes."""
        return xr.DataArray(np.ones((2, 2)) * 2,
                            dims=["y", "x"],
                            attrs={"standard_name": "longitude",
                                   "name": "longitude"})

    @pytest.fixture
    def lats(self):
        """Create fake latitudes."""
        return xr.DataArray(np.ones((2, 2)) * 2,
                            dims=["y", "x"],
                            attrs={"standard_name": "latitude",
                                   "name": "latitude"})

    @staticmethod
    def _make_reader(data, lons, lats):
        """Prepare a reader instance with a fake config and a file handler serving the given data."""
        patterns = ["a{something:3s}.bla"]
        res_dict = {"reader": {"name": "fake",
                               "sensors": ["canon"]},
                    "file_types": {"ftype1": {"name": "ft1",
                                              "file_reader": BaseFileHandler,
                                              "file_patterns": patterns}},
                    "datasets": {"ch1": {"name": "ch01",
                                         "wavelength": [0.5, 0.6, 0.7],
                                         "calibration": "reflectance",
                                         "file_type": "ftype1"},
                                 }}

        reader = yr.FileYAMLReader(res_dict,
                                   filter_parameters={
                                       "start_time": dt.datetime(2000, 1, 1),
                                       "end_time": dt.datetime(2000, 1, 2),
                                   })
        datasets = {"longitude": lons, "latitude": lats}
        fake_fh = FakeFH(None, None)
        fake_fh.get_dataset.side_effect = lambda dsid, *_args, **_kwargs: datasets.get(dsid["name"], data)
        reader.file_handlers = {"ftype1": [fake_fh]}
        return reader

    @pytest.mark.parametrize("coord_order", [("longitude", "latitude"), ("latitude", "longitude")],
                             ids=["lon_lat", "lat_lon"])
    def test_load_dataset_with_builtin_coords(self, lons, lats, coord_order):
        """Test loading a dataset with builtin coordinates, in either order."""
        coords = {"longitude": lons, "latitude": lats}
        data = xr.DataArray(np.ones((2, 2)),
                            coords={name: coords[name] for name in coord_order},
                            dims=["y", "x"])
        reader = self._make_reader(data, lons, lats)

        res = reader.load(["ch01"])
        assert "area" in res["ch01"].attrs
        np.testing.assert_array_equal(res["ch01"].attrs["area"].lons, lons)
        np.testing.assert_array_equal(res["ch01"].attrs["area"].lats, lats)
        assert res["ch01"].attrs.get("reader") == "fake"


class TestFileFileYAMLReaderMultipleFileTypes:
    """Test units from FileYAMLReader with multiple file types."""

    @pytest.fixture
    def config(self):
        """Create a fake reader config."""
        # Example: GOES netCDF data
        #   a) From NOAA CLASS: ftype1, including coordinates
        #   b) From EUMETSAT: ftype2, coordinates in extra file (ftype3)
        #
        # For test completeness add one channel (ch3) which is only available
        # in ftype1.
        patterns1 = ["a.nc"]
        patterns2 = ["b.nc"]
        patterns3 = ["geo.nc"]
        res_dict = {"reader": {"name": "fake",
                               "sensors": ["canon"]},
                    "file_types": {"ftype1": {"name": "ft1",
                                              "file_patterns": patterns1},
                                   "ftype2": {"name": "ft2",
                                              "file_patterns": patterns2},
                                   "ftype3": {"name": "ft3",
                                              "file_patterns": patterns3}},
                    "datasets": {"ch1": {"name": "ch01",
                                         "wavelength": [0.5, 0.6, 0.7],
                                         "calibration": "reflectance",
                                         "file_type": ["ftype1", "ftype2"],
                                         "coordinates": ["lons", "lats"]},
                                 "ch2": {"name": "ch02",
                                         "wavelength": [0.7, 0.75, 0.8],
                                         "calibration": "counts",
                                         "file_type": ["ftype1", "ftype2"],
                                         "coordinates": ["lons", "lats"]},
                                 "ch3": {"name": "ch03",
                                         "wavelength": [0.8, 0.85, 0.9],
                                         "calibration": "counts",
                                         "file_type": "ftype1",
                                         "coordinates": ["lons", "lats"]},
                                 "lons": {"name": "lons",
                                          "file_type": ["ftype1", "ftype3"]},
                                 "lats": {"name": "lats",
                                          "file_type": ["ftype1", "ftype3"]}}}

        return res_dict

    @pytest.fixture
    def reader(self, config):
        """Prepare a reader instance with a fake config."""
        return yr.FileYAMLReader(config)

    def test_update_ds_ids_from_file_handlers(self, reader):
        """Test updating existing dataset IDs with information from the file."""
        from functools import partial
        orig_ids = reader.all_ids

        for ftype, resol in zip(("ftype1", "ftype2"), (1, 2)):
            # need to copy this because the dataset infos will be modified
            _orig_ids = {key: val.copy() for key, val in orig_ids.items()}
            with patch.dict(reader.all_ids, _orig_ids, clear=True), \
                    patch.dict(reader.available_ids, {}, clear=True):
                # Add a file handler with resolution property
                fh = MagicMock(filetype_info={"file_type": ftype},
                               resolution=resol)
                fh.available_datasets = partial(available_datasets, fh)
                fh.file_type_matches = partial(file_type_matches, fh)
                reader.file_handlers = {
                    ftype: [fh]}

                # Update existing dataset IDs with resolution property from
                # the file handler
                reader.update_ds_ids_from_file_handlers()

                # Make sure the resolution property has been transferred
                # correctly from the file handler to the dataset ID
                for ds_id, ds_info in reader.all_ids.items():
                    file_types = ds_info["file_type"]
                    if not isinstance(file_types, list):
                        file_types = [file_types]
                    if ftype in file_types:
                        assert resol == ds_id["resolution"]


# Test methods


def available_datasets(self, configured_datasets=None):
    """Fake available_datasets for testing multiple file types."""
    res = self.resolution
    # update previously configured datasets
    for is_avail, ds_info in (configured_datasets or []):
        if is_avail is not None:
            yield is_avail, ds_info

        matches = self.file_type_matches(ds_info["file_type"])
        if matches and ds_info.get("resolution") != res:
            new_info = ds_info.copy()
            new_info["resolution"] = res
            yield True, new_info
        elif is_avail is None:
            yield is_avail, ds_info


def file_type_matches(self, ds_ftype):
    """Fake file_type_matches for testing multiple file types."""
    if isinstance(ds_ftype, str) and ds_ftype == self.filetype_info["file_type"]:
        return True
    if self.filetype_info["file_type"] in ds_ftype:
        return True
    return None


class TestGEOFlippableFileYAMLReader:
    """Test GEOFlippableFileYAMLReader."""

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch.object(yr.FileYAMLReader, "_load_dataset_with_area")
    def test_load_dataset_with_area_for_single_areas(self, ldwa):
        """Test _load_dataset_with_area() for single area definitions."""
        from pyresample.geometry import AreaDefinition

        from satpy.readers.core.yaml_reader import GEOFlippableFileYAMLReader

        reader = GEOFlippableFileYAMLReader()

        dsid = MagicMock()
        coords = MagicMock()

        # create a dummy upright xarray
        original_area_extent = (-1500, -1000, 1500, 1000)
        original_array = np.arange(6).reshape((2, 3))

        area_def = AreaDefinition(
            "test",
            "test",
            "test",
            {"proj": "geos",
             "h": 35785831,
             "type": "crs"},
            3,
            2,
            original_area_extent,
        )

        dummy_ds_xr = xr.DataArray(original_array,
                                   coords={"y": np.arange(2),
                                           "x": np.arange(3),
                                           "time": ("y", np.arange(2))},
                                   attrs={"area": area_def},
                                   dims=("y", "x"))
        # assign the dummy xr as return for the super _load_dataset_with_area method
        ldwa.return_value = dummy_ds_xr

        # check no input, nothing should change
        res = reader._load_dataset_with_area(dsid, coords)
        np.testing.assert_equal(res.values, original_array)
        np.testing.assert_equal(res.attrs["area"].area_extent, original_area_extent)
        np.testing.assert_equal(res.coords["y"], np.arange(2))
        np.testing.assert_equal(res.coords["x"], np.arange(3))
        np.testing.assert_equal(res.coords["time"], np.arange(2))

        # check wrong input
        with pytest.raises(ValueError, match="Target orientation for Dataset unknown_name not recognized.*"):
            _ = reader._load_dataset_with_area(dsid, coords, "wronginput")

        # check native orientation, nothing should change
        res = reader._load_dataset_with_area(dsid, coords, "native")
        np.testing.assert_equal(res.values, original_array)
        np.testing.assert_equal(res.attrs["area"].area_extent, original_area_extent)
        np.testing.assert_equal(res.coords["y"], np.arange(2))
        np.testing.assert_equal(res.coords["x"], np.arange(3))
        np.testing.assert_equal(res.coords["time"], np.arange(2))

        # check upright orientation, nothing should change since area is already upright
        res = reader._load_dataset_with_area(dsid, coords, "NE")
        np.testing.assert_equal(res.values, original_array)
        np.testing.assert_equal(res.attrs["area"].area_extent, original_area_extent)
        np.testing.assert_equal(res.coords["y"], np.arange(2))
        np.testing.assert_equal(res.coords["x"], np.arange(3))
        np.testing.assert_equal(res.coords["time"], np.arange(2))

        # check that left-right image is flipped correctly
        dummy_ds_xr.attrs["area"] = area_def.copy(area_extent=(1500, -1000, -1500, 1000))
        ldwa.return_value = dummy_ds_xr.copy()
        res = reader._load_dataset_with_area(dsid, coords, "NE")
        np.testing.assert_equal(res.values, np.fliplr(original_array))
        np.testing.assert_equal(res.attrs["area"].area_extent, original_area_extent)
        np.testing.assert_equal(res.coords["y"], np.arange(2))
        np.testing.assert_equal(res.coords["x"], np.flip(np.arange(3)))
        np.testing.assert_equal(res.coords["time"], np.arange(2))

        # check that upside down image is flipped correctly
        dummy_ds_xr.attrs["area"] = area_def.copy(area_extent=(-1500, 1000, 1500, -1000))
        ldwa.return_value = dummy_ds_xr.copy()
        res = reader._load_dataset_with_area(dsid, coords, "NE")
        np.testing.assert_equal(res.values, np.flipud(original_array))
        np.testing.assert_equal(res.attrs["area"].area_extent, original_area_extent)
        np.testing.assert_equal(res.coords["y"], np.flip(np.arange(2)))
        np.testing.assert_equal(res.coords["x"], np.arange(3))
        np.testing.assert_equal(res.coords["time"], np.flip(np.arange(2)))

        # check different projection than geos, nothing should be changed
        area_def = AreaDefinition(
            "test",
            "test",
            "test",
            {"proj": "lcc",
             "lat_1": 25.0,
             "type": "crs"},
            3,
            2,
            original_area_extent,
        )

        dummy_ds_xr = xr.DataArray(original_array,
                                   dims=("y", "x"),
                                   attrs={"area": area_def})
        ldwa.return_value = dummy_ds_xr
        res = reader._load_dataset_with_area(dsid, coords, "NE")
        np.testing.assert_equal(res.values, original_array)
        np.testing.assert_equal(res.attrs["area"].area_extent, original_area_extent)

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch.object(yr.FileYAMLReader, "_load_dataset_with_area")
    def test_load_dataset_with_area_for_stacked_areas(self, ldwa):
        """Test _load_dataset_with_area() for stacked area definitions."""
        from pyresample.geometry import AreaDefinition, StackedAreaDefinition

        from satpy.readers.core.yaml_reader import GEOFlippableFileYAMLReader

        reader = GEOFlippableFileYAMLReader()

        dsid = MagicMock()
        coords = MagicMock()

        # create a dummy upright xarray
        original_area_extents = [(-1500, -1000, 1500, 1000), (3000, 5000, 7000, 8000)]
        original_array = np.arange(12).reshape((4, 3))

        area_def0 = AreaDefinition(
            "test",
            "test",
            "test",
            {"proj": "geos",
             "h": 35785831,
             "type": "crs"},
            3,
            2,
            original_area_extents[0],
        )
        area_def1 = area_def0.copy(area_extent=original_area_extents[1])

        dummy_ds_xr = xr.DataArray(original_array,
                                   dims=("y", "x"),
                                   coords={"y": np.arange(4),
                                           "x": np.arange(3),
                                           "time": ("y", np.arange(4))},
                                   attrs={"area": StackedAreaDefinition(area_def0, area_def1)})

        # check that left-right image is flipped correctly
        dummy_ds_xr.attrs["area"].defs[0] = area_def0.copy(area_extent=(1500, -1000, -1500, 1000))
        dummy_ds_xr.attrs["area"].defs[1] = area_def1.copy(area_extent=(7000, 5000, 3000, 8000))
        ldwa.return_value = dummy_ds_xr.copy()
        res = reader._load_dataset_with_area(dsid, coords, "NE")
        np.testing.assert_equal(res.values, np.fliplr(original_array))
        np.testing.assert_equal(res.attrs["area"].defs[0].area_extent, original_area_extents[0])
        np.testing.assert_equal(res.attrs["area"].defs[1].area_extent, original_area_extents[1])
        np.testing.assert_equal(res.coords["y"], np.arange(4))
        np.testing.assert_equal(res.coords["x"], np.flip(np.arange(3)))
        np.testing.assert_equal(res.coords["time"], np.arange(4))

        # check that upside down image is flipped correctly
        dummy_ds_xr.attrs["area"].defs[0] = area_def0.copy(area_extent=(-1500, 1000, 1500, -1000))
        dummy_ds_xr.attrs["area"].defs[1] = area_def1.copy(area_extent=(3000, 8000, 7000, 5000))
        ldwa.return_value = dummy_ds_xr.copy()
        res = reader._load_dataset_with_area(dsid, coords, "NE")
        np.testing.assert_equal(res.values, np.flipud(original_array))
        # note that the order of the stacked areadefs is flipped here, as expected
        np.testing.assert_equal(res.attrs["area"].defs[1].area_extent, original_area_extents[0])
        np.testing.assert_equal(res.attrs["area"].defs[0].area_extent, original_area_extents[1])
        np.testing.assert_equal(res.coords["y"], np.flip(np.arange(4)))
        np.testing.assert_equal(res.coords["x"], np.arange(3))
        np.testing.assert_equal(res.coords["time"], np.flip(np.arange(4)))

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch.object(yr.FileYAMLReader, "_load_dataset_with_area")
    def test_load_dataset_with_area_for_swath_def_data(self, ldwa):
        """Test _load_dataset_with_area() for swath definition data."""
        from pyresample.geometry import SwathDefinition

        from satpy.readers.core.yaml_reader import GEOFlippableFileYAMLReader

        reader = GEOFlippableFileYAMLReader()

        dsid = MagicMock()
        coords = MagicMock()

        # create a dummy upright xarray
        original_array = np.ones(3)
        dim = np.arange(3)
        lats = np.arange(3)
        lons = np.arange(3)

        swath_def = SwathDefinition(lons, lats)
        dummy_ds_xr = xr.DataArray(original_array,
                                   coords={"y": dim},
                                   attrs={"area": swath_def},
                                   dims=("y",))

        # assign the dummy xr as return for the super _load_dataset_with_area method
        ldwa.return_value = dummy_ds_xr

        # returned dataset should be unchanged since datasets with a swath definition are not flippable
        res = reader._load_dataset_with_area(dsid, coords, "NE")
        np.testing.assert_equal(res.values, original_array)

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch.object(yr.FileYAMLReader, "_load_dataset_with_area")
    def test_load_dataset_with_area_for_data_without_area(self, ldwa):
        """Test _load_dataset_with_area() for data wihtout area information."""
        from satpy.readers.core.yaml_reader import GEOFlippableFileYAMLReader

        reader = GEOFlippableFileYAMLReader()

        dsid = MagicMock()
        coords = MagicMock()

        # create a dummy upright xarray
        original_array = np.ones(3)
        dim = np.arange(3)

        dummy_ds_xr = xr.DataArray(original_array,
                                   coords={"y": dim},
                                   attrs={},
                                   dims=("y",))

        # assign the dummy xr as return for the super _load_dataset_with_area method
        ldwa.return_value = dummy_ds_xr

        # returned dataset should be unchanged since datasets without area information are not flippable
        res = reader._load_dataset_with_area(dsid, coords, "NE")
        np.testing.assert_equal(res.values, original_array)


def _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, chk_pos_info):
    seg_area = MagicMock()
    seg_area.crs = "some_crs"
    seg_area.area_extent = aex
    seg_area.shape = ashape
    get_area_def = MagicMock()
    get_area_def.return_value = seg_area

    get_segment_position_info = MagicMock()
    get_segment_position_info.return_value = chk_pos_info

    filetype_info = {"expected_segments": expected_segments,
                     "file_type": "filetype1"}
    filename_info = {"segment": segment}

    fh = _create_mocked_basic_fh()
    fh.filetype_info = filetype_info
    fh.filename_info = filename_info
    fh.get_area_def = get_area_def
    fh.get_segment_position_info = get_segment_position_info

    return fh, seg_area


def _create_mocked_basic_fh():
    fake_fh = MagicMock()
    fake_fh.filename_info = {}
    fake_fh.filetype_info = {}
    return fake_fh

class TestGEOSegmentYAMLReader:
    """Test GEOSegmentYAMLReader."""

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch.object(yr.FileYAMLReader, "create_filehandlers")
    def test_get_expected_segments(self, cfh):
        """Test that expected segments can come from the filename."""
        from satpy.readers.core.yaml_reader import GEOSegmentYAMLReader
        reader = GEOSegmentYAMLReader()

        fake_fh = _create_mocked_basic_fh()
        cfh.return_value = {"ft1": [fake_fh]}

        # default (1)
        created_fhs = reader.create_filehandlers(["fake.nc"])
        es = created_fhs["ft1"][0].filetype_info["expected_segments"]
        assert es == 1

        # YAML defined for each file type
        fake_fh.filetype_info["expected_segments"] = 2
        created_fhs = reader.create_filehandlers(["fake.nc"])
        es = created_fhs["ft1"][0].filetype_info["expected_segments"]
        assert es == 2

        # defined both in the filename and the YAML metadata
        # YAML has priority
        fake_fh.filename_info = {"total_segments": 3}
        fake_fh.filetype_info = {"expected_segments": 2}
        created_fhs = reader.create_filehandlers(["fake.nc"])
        es = created_fhs["ft1"][0].filetype_info["expected_segments"]
        assert es == 2

        # defined in the filename
        fake_fh.filename_info = {"total_segments": 3}
        fake_fh.filetype_info = {}
        created_fhs = reader.create_filehandlers(["fake.nc"])
        es = created_fhs["ft1"][0].filetype_info["expected_segments"]
        assert es == 3

        # check correct FCI segment (aka chunk in the FCI world) number reading into segment
        fake_fh.filename_info = {"count_in_repeat_cycle": 5}
        created_fhs = reader.create_filehandlers(["fake.nc"])
        es = created_fhs["ft1"][0].filename_info["segment"]
        assert es == 5

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch.object(yr.FileYAMLReader, "create_filehandlers")
    def test_segments_sorting(self, cfh):
        """Test that segment filehandlers are sorted by segment number."""
        from satpy.readers.core.yaml_reader import GEOSegmentYAMLReader
        reader = GEOSegmentYAMLReader()

        # create filehandlers with different segment numbers
        fake_fh_1 = _create_mocked_basic_fh()
        fake_fh_1.filename_info["segment"] = 1
        fake_fh_2 = _create_mocked_basic_fh()
        fake_fh_2.filename_info["segment"] = 2
        fake_fh_3 = _create_mocked_basic_fh()
        fake_fh_3.filename_info["segment"] = 3

        # put the filehandlers in an unsorted order
        reader.file_handlers = {"ft1": [fake_fh_1, fake_fh_3, fake_fh_2]}

        # check that the created filehandlers are sorted by segment number
        reader.create_filehandlers(["fake.nc"])
        assert [fh.filename_info["segment"] for fh in reader.file_handlers["ft1"]] == [1, 2, 3]

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch("satpy.readers.core.yaml_reader.FileYAMLReader._load_dataset")
    @patch("satpy.readers.core.yaml_reader.xr")
    @patch("satpy.readers.core.yaml_reader._find_missing_segments")
    def test_load_dataset(self, mss, xr, parent_load_dataset):
        """Test _load_dataset()."""
        from satpy.readers.core.yaml_reader import GEOSegmentYAMLReader
        reader = GEOSegmentYAMLReader()

        # Projectable is None
        mss.return_value = [0, 0, 0, False, None]
        with pytest.raises(KeyError):
            res = reader._load_dataset(None, None, None, pad_data=True)
        # Failure is True
        mss.return_value = [0, 0, 0, True, 0]
        with pytest.raises(KeyError):
            res = reader._load_dataset(None, None, None, pad_data=True)

        # Setup input, and output of mocked functions
        counter = 9
        expected_segments = 8
        seg = MagicMock(dims=["y", "x"])
        slice_list = expected_segments * [seg, ]
        failure = False
        projectable = MagicMock()
        mss.return_value = (counter, expected_segments, slice_list,
                            failure, projectable)
        empty_segment = MagicMock()
        xr.full_like.return_value = empty_segment
        concat_slices = MagicMock()
        xr.concat.return_value = concat_slices
        dataid = MagicMock()
        ds_info = MagicMock()
        file_handlers = MagicMock()
        file_handlers[0].filetype_info = {"file_type": "filetype1", "expected_segments": expected_segments}

        # No missing segments
        res = reader._load_dataset(dataid, ds_info, file_handlers)
        assert res.attrs is file_handlers[0].combine_info.return_value
        assert empty_segment not in slice_list

        # One missing segment in the middle
        slice_list[4] = None
        counter = 8
        mss.return_value = (counter, expected_segments, slice_list,
                            failure, projectable)
        res = reader._load_dataset(dataid, ds_info, file_handlers)
        assert slice_list[4] is empty_segment

        # The last segment is missing
        slice_list = expected_segments * [seg, ]
        slice_list[-1] = None
        counter = 8
        mss.return_value = (counter, expected_segments, slice_list,
                            failure, projectable)
        res = reader._load_dataset(dataid, ds_info, file_handlers)
        assert slice_list[-1] is empty_segment

        # The last two segments are missing
        slice_list = expected_segments * [seg, ]
        slice_list[-1] = None
        counter = 7
        mss.return_value = (counter, expected_segments, slice_list,
                            failure, projectable)
        res = reader._load_dataset(dataid, ds_info, file_handlers)
        assert slice_list[-1] is empty_segment
        assert slice_list[-2] is empty_segment

        # The first segment is missing
        slice_list = expected_segments * [seg, ]
        slice_list[0] = None
        counter = 9
        mss.return_value = (counter, expected_segments, slice_list,
                            failure, projectable)
        res = reader._load_dataset(dataid, ds_info, file_handlers)
        assert slice_list[0] is empty_segment

        # The first two segments are missing
        slice_list = expected_segments * [seg, ]
        slice_list[0] = None
        slice_list[1] = None
        counter = 9
        mss.return_value = (counter, expected_segments, slice_list,
                            failure, projectable)
        res = reader._load_dataset(dataid, ds_info, file_handlers)
        assert slice_list[0] is empty_segment
        assert slice_list[1] is empty_segment

        # Disable padding
        res = reader._load_dataset(dataid, ds_info, file_handlers,
                                   pad_data=False)
        parent_load_dataset.assert_called_once_with(dataid, ds_info,
                                                    file_handlers)

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch("satpy.readers.core.yaml_reader._load_area_def")
    @patch("satpy.readers.core.yaml_reader._stack_area_defs")
    @patch("satpy.readers.core.yaml_reader.GEOSegmentYAMLReader._pad_earlier_segments_area")
    @patch("satpy.readers.core.yaml_reader.GEOSegmentYAMLReader._pad_later_segments_area")
    def test_load_area_def(self, pesa, plsa, sad, parent_load_area_def):
        """Test _load_area_def()."""
        from satpy.readers.core.yaml_reader import GEOSegmentYAMLReader
        reader = GEOSegmentYAMLReader()

        dataid = MagicMock()
        file_handlers = MagicMock()
        file_handlers[0].filetype_info = {"file_type": "filetype1", "expected_segments": 2}
        reader._load_area_def(dataid, file_handlers)
        pesa.assert_called_once()
        plsa.assert_called_once()
        sad.assert_called_once()
        parent_load_area_def.assert_not_called()
        # Disable padding
        reader._load_area_def(dataid, file_handlers, pad_data=False)
        parent_load_area_def.assert_called_once_with(dataid, file_handlers)

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch("satpy.readers.core.yaml_reader.AreaDefinition")
    def test_pad_later_segments_area(self, AreaDefinition):
        """Test _pad_later_segments_area()."""
        from satpy.readers.core.yaml_reader import GEOSegmentYAMLReader
        reader = GEOSegmentYAMLReader()

        expected_segments = 2
        segment = 1
        aex = [0, 1000, 200, 500]
        ashape = [200, 500]
        fh_1, _ = _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, None)
        file_handlers = [fh_1]
        dataid = "dataid"
        res = reader._pad_later_segments_area(file_handlers, dataid)
        assert len(res) == 2
        seg2_extent = (0, 1500, 200, 1000)
        expected_call = ("fill", "fill", "fill", "some_crs", 500, 200,
                         seg2_extent)
        AreaDefinition.assert_called_once_with(*expected_call)

    @patch.object(yr.FileYAMLReader, "__init__", lambda x: None)
    @patch("satpy.readers.core.yaml_reader.AreaDefinition")
    def test_pad_earlier_segments_area(self, AreaDefinition):
        """Test _pad_earlier_segments_area()."""
        from satpy.readers.core.yaml_reader import GEOSegmentYAMLReader
        reader = GEOSegmentYAMLReader()

        expected_segments = 2
        segment = 2
        aex = [0, 1000, 200, 500]
        ashape = [200, 500]
        fh_2, seg2_area = _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, None)

        file_handlers = [fh_2]
        dataid = "dataid"
        area_defs = {2: seg2_area}
        res = reader._pad_earlier_segments_area(file_handlers, dataid, area_defs)
        assert len(res) == 2
        seg1_extent = (0, 500, 200, 0)
        expected_call = ("fill", "fill", "fill", "some_crs", 500, 200,
                         seg1_extent)
        AreaDefinition.assert_called_once_with(*expected_call)

    def test_find_missing_segments(self):
        """Test _find_missing_segments()."""
        from satpy.readers.core.yaml_reader import _find_missing_segments as fms

        # Dataset with only one segment
        filename_info = {"segment": 1}
        fh_seg1 = MagicMock(filename_info=filename_info)
        projectable = "projectable"
        get_dataset = MagicMock()
        get_dataset.return_value = projectable
        fh_seg1.get_dataset = get_dataset
        file_handlers = [fh_seg1]
        ds_info = {"file_type": []}
        dataid = "dataid"
        res = fms(file_handlers, ds_info, dataid)
        counter, expected_segments, slice_list, failure, proj = res
        assert counter == 2
        assert expected_segments == 1
        assert projectable in slice_list
        assert failure is False
        assert proj is projectable

        # Three expected segments, first and last missing
        filename_info = {"segment": 2}
        filetype_info = {"expected_segments": 3,
                         "file_type": "foo"}
        fh_seg2 = MagicMock(filename_info=filename_info,
                            filetype_info=filetype_info)
        projectable = "projectable"
        get_dataset = MagicMock()
        get_dataset.return_value = projectable
        fh_seg2.get_dataset = get_dataset
        file_handlers = [fh_seg2]
        ds_info = {"file_type": ["foo"]}
        dataid = "dataid"
        res = fms(file_handlers, ds_info, dataid)
        counter, expected_segments, slice_list, failure, proj = res
        assert counter == 3
        assert expected_segments == 3
        assert slice_list == [None, projectable, None]
        assert failure is False
        assert proj is projectable


@pytest.fixture
@patch.object(yr.GEOVariableSegmentYAMLReader, "__init__", lambda x: None)
def GVSYReader():
    """Get a fixture of the GEOVariableSegmentYAMLReader."""
    from satpy.readers.core.yaml_reader import GEOVariableSegmentYAMLReader
    reader = GEOVariableSegmentYAMLReader()
    reader.segment_infos = dict()
    reader._segment_heights_cache = dict()
    return reader


@pytest.fixture
def fake_geswh():
    """Get a fixture of the patched _get_empty_segment_with_height."""
    with patch("satpy.readers.core.yaml_reader._get_empty_segment_with_height") as geswh:
        yield geswh


@pytest.fixture
def fake_xr():
    """Get a fixture of the patched xarray."""
    with patch("satpy.readers.core.yaml_reader.xr") as xr:
        yield xr


@pytest.fixture
def fake_mss():
    """Get a fixture of the patched _find_missing_segments."""
    with patch("satpy.readers.core.yaml_reader._find_missing_segments") as mss:
        yield mss


@pytest.fixture
def fake_adef():
    """Get a fixture of the patched AreaDefinition."""
    with patch("satpy.readers.core.yaml_reader.AreaDefinition") as adef:
        yield adef


class TestGEOVariableSegmentYAMLReader:
    """Test GEOVariableSegmentYAMLReader."""

    def test_segment_heights_computed_once(self, GVSYReader):
        """Test that the segment heights are computed once per file type and grid width."""
        with patch.object(GVSYReader, "_segment_heights", side_effect=lambda filetype, width: [width]) as compute:
            assert GVSYReader.segment_heights("filetype1", 5568) == [5568]
            assert GVSYReader.segment_heights("filetype1", 5568) == [5568]
            assert GVSYReader.segment_heights("filetype1", 11136) == [11136]
        assert compute.call_count == 2

    def test_get_empty_segment(self, GVSYReader, fake_mss, fake_xr, fake_geswh):
        """Test execution of (overridden) get_empty_segment inside _load_dataset."""
        # Setup input, and output of mocked functions for first segment missing
        chk_pos_info = {
            "1km": {"start_position_row": 0,
                    "end_position_row": 0,
                    "segment_height": 0,
                    "grid_width": 11136},
            "2km": {"start_position_row": 140,
                    "end_position_row": None,
                    "segment_height": 278,
                    "grid_width": 5568}
        }
        expected_segments = 2
        segment = 2
        aex = [0, 1000, 200, 500]
        ashape = [278, 5568]
        fh_2, _ = _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, chk_pos_info)

        GVSYReader.file_handlers = {"filetype1": [fh_2]}

        counter = 2
        seg = MagicMock(dims=["y", "x"])
        slice_list = [None, seg]
        failure = False
        projectable = MagicMock()
        empty_segment = MagicMock()
        empty_segment.shape = [278, 5568]
        fake_xr.full_like.return_value = empty_segment
        dataid = MagicMock()
        ds_info = MagicMock()

        fake_mss.return_value = (counter, expected_segments, slice_list,
                                 failure, projectable)
        GVSYReader._load_dataset(dataid, ds_info, [fh_2])
        # the return of get_empty_segment
        fake_geswh.assert_called_once_with(empty_segment, 139, dim="y")

    def test_pad_earlier_segments_area(self, GVSYReader, fake_adef):
        """Test _pad_earlier_segments_area() for the variable segment case."""
        # setting to 0 or None values that shouldn't be relevant
        chk_pos_info = {
            "1km": {"start_position_row": 0,
                    "end_position_row": 0,
                    "segment_height": 0,
                    "grid_width": 11136},
            "2km": {"start_position_row": 140,
                    "end_position_row": None,
                    "segment_height": 278,
                    "grid_width": 5568}
        }
        expected_segments = 2
        segment = 2
        aex = [0, 1000, 200, 500]
        ashape = [278, 5568]
        fh_2, seg2_area = _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, chk_pos_info)

        GVSYReader.file_handlers = {"filetype1": [fh_2]}
        dataid = "dataid"
        area_defs = {2: seg2_area}
        res = GVSYReader._pad_earlier_segments_area([fh_2], dataid, area_defs)
        assert len(res) == 2

        # The later vertical segment (nr. 2) size is 278, which is exactly double the size
        # of the gap left by the missing first segment (139, as the second segment starts at line 140).
        # Therefore, the new vertical area extent for the first segment should be
        # half of the previous size (1000-500)/2=250.
        # The new area extent lower-left row is therefore 500-250=250
        seg1_extent = (0, 500, 200, 250)
        expected_call = ("fill", "fill", "fill", "some_crs", 5568, 139,
                         seg1_extent)
        fake_adef.assert_called_once_with(*expected_call)

    def test_pad_later_segments_area(self, GVSYReader, fake_adef):
        """Test _pad_later_segments_area() in the variable padding case."""
        chk_pos_info = {
            "1km": {"start_position_row": None,
                    "end_position_row": 11136 - 278,
                    "segment_height": 556,
                    "grid_width": 11136},
            "2km": {"start_position_row": 0,
                    "end_position_row": 0,
                    "segment_height": 0,
                    "grid_width": 5568}}

        expected_segments = 2
        segment = 1
        aex = [0, 1000, 200, 500]
        ashape = [556, 11136]
        fh_1, _ = _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, chk_pos_info)
        GVSYReader.file_handlers = {"filetype1": [fh_1]}
        dataid = "dataid"
        res = GVSYReader._pad_later_segments_area([fh_1], dataid)
        assert len(res) == 2

        # The previous segment size is 556, which is exactly double the size of the gap left
        # by the missing last segment (278, as the second-to-last segment ends at line 11136 - 278 )
        # therefore, the new vertical area extent should be half of the previous size (1000-500)/2=250.
        # The new area extent lower-left row is therefore 1000+250=1250
        seg2_extent = (0, 1250, 200, 1000)
        expected_call = ("fill", "fill", "fill", "some_crs", 11136, 278,
                         seg2_extent)
        fake_adef.assert_called_once_with(*expected_call)

    def test_pad_later_segments_area_for_multiple_segments_gap(self, GVSYReader, fake_adef):
        """Test _pad_later_segments_area() in the variable padding case for multiple gaps with multiple segments."""

        def side_effect_areadef(a, b, c, crs, width, height, aex):
            m = MagicMock()
            m.shape = [height, width]
            m.area_extent = aex
            m.crs = crs
            return m

        fake_adef.side_effect = side_effect_areadef

        chk_pos_info = {
            "1km": {"start_position_row": 11136 - 600 - 100 + 1,
                    "end_position_row": 11136 - 600,
                    "segment_height": 100,
                    "grid_width": 11136},
            "2km": {"start_position_row": 0,
                    "end_position_row": 0,
                    "segment_height": 0,
                    "grid_width": 5568}}
        expected_segments = 8
        segment = 1
        aex = [0, 1000, 200, 500]
        ashape = [100, 11136]
        fh_1, _ = _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, chk_pos_info)
        chk_pos_info = {
            "1km": {"start_position_row": 11136 - 300 - 100 + 1,
                    "end_position_row": 11136 - 300,
                    "segment_height": 100,
                    "grid_width": 11136},
            "2km": {"start_position_row": 0,
                    "end_position_row": 0,
                    "segment_height": 0,
                    "grid_width": 5568}}
        segment = 4
        fh_4, _ = _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, chk_pos_info)

        chk_pos_info = {
            "1km": {"start_position_row": 11136 - 100 + 1,
                    "end_position_row": None,
                    "segment_height": 100,
                    "grid_width": 11136},
            "2km": {"start_position_row": 0,
                    "end_position_row": 0,
                    "segment_height": 0,
                    "grid_width": 5568}}
        segment = 8
        fh_8, _ = _create_mocked_fh_and_areadef(aex, ashape, expected_segments, segment, chk_pos_info)

        GVSYReader.file_handlers = {"filetype1": [fh_1, fh_4, fh_8]}
        dataid = "dataid"
        res = GVSYReader._pad_later_segments_area([fh_1, fh_4, fh_8], dataid)
        assert len(res) == 8

        # Regarding the segment sizes:
        # First group of missing segments:
        # The end position row of the gap is the start row of the last available segment-1:11136-300-100+1-1=10736
        # The start position row of the gap is the end row fo the first available segment+1: 11136-600+1=10837
        # hence the gap is 10736-10537+1=200 px high
        # The 200px have to be split between two missing segments, the most equal way to do it is with
        # sizes 100: 100+100=200
        # Second group:
        # The end position row of the gap is the start row of the last segment -1: 11136-100+1-1=11036
        # The start position row of the gap is the end row fo the first segment +1: 11136-300+1=10837
        # hence the gap is 11036-10837+1=200 px high
        # The 200px have to be split between three missing segments, the most equal way to do it is with
        # sizes 66 and 67: 66+67+67=200

        # Regarding the heights:
        # First group:
        # The first segment has 100px height and 500 area extent height.
        # The first padded segment has 100px height -> 500*100/100=500 area extent height ->1000+500=1500
        # The second padded segment has 100px height -> 500*100/100=500 area extent height ->1500+500=2000
        # Second group:
        # The first segment has 100px height and 500 area extent height.
        # The first padded segment has 66px height -> 500*66/100=330 area extent height ->1000+330=1330
        # The second padded segment has 67px height -> 500*67/100=335 area extent height ->1330+335=1665
        # The first padded segment has 67px height -> 500*67/100=335 area extent height ->1665+335=2000
        assert fake_adef.call_count == 5
        expected_call1 = ("fill", "fill", "fill", "some_crs", 11136, 100,
                          (0, 1500.0, 200, 1000))
        expected_call2 = ("fill", "fill", "fill", "some_crs", 11136, 100,
                          (0, 2000.0, 200, 1500))
        expected_call3 = ("fill", "fill", "fill", "some_crs", 11136, 66,
                          (0, 1330.0, 200, 1000))
        expected_call4 = ("fill", "fill", "fill", "some_crs", 11136, 67,
                          (0, 1665.0, 200, 1330.0))
        expected_call5 = ("fill", "fill", "fill", "some_crs", 11136, 67,
                          (0, 2000.0, 200, 1665.0))

        fake_adef.side_effect = None
        fake_adef.assert_has_calls([call(*expected_call1),
                                    call(*expected_call2),
                                    call(*expected_call3),
                                    call(*expected_call4),
                                    call(*expected_call5)
                                    ])

    @pytest.mark.parametrize("new_height", [
        139,  # same size
        140,  # larger size
        2000,  # much larger size
        138, # smaller size
        1, # much smaller size
    ])
    def test_get_empty_segment_with_height(self, new_height):
        """Test _get_empty_segment_with_height() for different new heights."""
        from satpy.readers.core.yaml_reader import _get_empty_segment_with_height as geswh

        empty_segment = xr.DataArray(da.ones((139, 5568)), dims=["y", "x"])
        new_empty_segment = geswh(empty_segment, new_height, "y")
        assert new_empty_segment.shape == (new_height, 5568)
        assert (new_empty_segment == empty_segment[0,0]).all()


class TestCoveragePadding:
    """Test the pad_data="coverage" padding mode, which pads only the segments within the files' coverage.

    The setup mimics an FCI FDHSI Q4 (RSS) case on the 2km grid: 40 expected segments, of which only segments
    29 to 40 are covered, starting at row 3929 and ending at row 5568 (i.e. 1640 rows).
    Segments 30 and 40 are available, while the first segment of the coverage (29), as well as segments 31 to 39,
    are missing.
    """

    expected_segments = 40
    segment_range = (29, 40)
    coverage_rows = (3929, 5568)
    grid_width = 5568
    available_rows = {30: (4069, 4205), 40: (5432, 5568)}

    def _seg_info(self, start, end):
        return {"2km": {"start_position_row": start,
                        "end_position_row": end,
                        "segment_height": end - start + 1,
                        "grid_width": self.grid_width}}

    def _coverage_info(self):
        return {"segment_range": list(self.segment_range), "rows": {"2km": list(self.coverage_rows)}}

    def _make_area(self, start_row, end_row):
        from pyresample.geometry import AreaDefinition

        # one projection unit per pixel; extent[1] > extent[3] as for FCI in native orientation
        return AreaDefinition("seg", "seg", "seg", "EPSG:4087", self.grid_width, end_row - start_row + 1,
                              (0, end_row, self.grid_width, start_row - 1))

    def _make_fh(self, segment, with_coverage_info=True):
        start, end = self.available_rows[segment]
        fh = MagicMock()
        fh.filetype_info = {"expected_segments": self.expected_segments, "file_type": "filetype1"}
        fh.filename_info = {"segment": segment}
        if with_coverage_info:
            fh.filename_info["coverage"] = "Q4"
            fh.filetype_info["coverages"] = {"filename_field": "coverage",
                                             "values": {"Q4": self._coverage_info()}}
        # return a new dict at each call, as the reader updates it
        fh.get_segment_position_info.side_effect = lambda: self._seg_info(start, end)
        fh.get_area_def.return_value = self._make_area(start, end)
        fh.get_dataset.return_value = xr.DataArray(da.ones((end - start + 1, self.grid_width)), dims=["y", "x"])
        fh.combine_info.return_value = {}
        return fh

    @pytest.fixture
    def reader(self, GVSYReader):
        """Get a GEOVariableSegmentYAMLReader with the Q4-like file handlers."""
        GVSYReader.file_handlers = {"filetype1": [self._make_fh(30), self._make_fh(40)]}
        return GVSYReader

    def test_get_padding_segment_range(self):
        """Test the selection of the padding range from the pad_data argument."""
        from satpy.readers.core.yaml_reader import _get_padding_segment_range

        fh_cov = self._make_fh(30)
        fh_no_cov = self._make_fh(30, with_coverage_info=False)
        assert _get_padding_segment_range([fh_cov], True) is None
        assert _get_padding_segment_range([fh_cov], "coverage") == (29, 40)
        assert _get_padding_segment_range([fh_no_cov], "coverage") == (1, 40)
        fh_other_cov = self._make_fh(30)
        fh_other_cov.filename_info["coverage"] = "FD"
        assert _get_padding_segment_range([fh_other_cov], "coverage") == (1, 40)
        for invalid in ("something", 1, 0, None):
            with pytest.raises(ValueError, match="Unknown padding mode"):
                _get_padding_segment_range([fh_cov], invalid)

    def test_find_missing_segments_in_range(self):
        """Test _find_missing_segments() restricted to a segment range."""
        from satpy.readers.core.yaml_reader import _find_missing_segments as fms

        fh_30, fh_32 = self._make_fh(30), self._make_fh(30)
        fh_32.filename_info["segment"] = 32
        counter, expected_segments, slice_list, failure, _ = fms([fh_30, fh_32], {"file_type": "filetype1"},
                                                                  "dataid", segment_range=(29, 33))
        assert counter == 33
        assert expected_segments == 33
        assert [s is None for s in slice_list] == [True, False, True, False, True]
        assert failure is False

    def test_compute_heights_first_segment_missing(self):
        """Test that the first missing segment of the coverage gets its correct height."""
        from satpy.readers.core.yaml_reader import (
            _compute_optimal_missing_segment_heights,
            split_integer_in_most_equal_parts,
        )

        seg_infos = {"expected_segments": self.expected_segments,
                     "available_segment_infos": [dict(self._seg_info(*self.available_rows[seg]), segment_nr=seg - 1)
                                                 for seg in (30, 40)]}
        # without the coverage position, the first gap goes from row 1, giving a wrong height for segment 29
        heights_no_cov = _compute_optimal_missing_segment_heights(seg_infos, "2km", self.grid_width)
        assert heights_no_cov[28] != 4069 - 3929
        assert heights_no_cov.sum() == self.grid_width

        seg_infos["coverage_info"] = self._coverage_info()
        heights = _compute_optimal_missing_segment_heights(seg_infos, "2km", self.grid_width)
        # segment 29 spans from the coverage start row to the row before segment 30
        assert heights[28] == 4069 - 3929
        # segments 1 to 28 fill the full-disk rows before the coverage
        np.testing.assert_array_equal(heights[:28], split_integer_in_most_equal_parts(3928, 28))
        # segments 31 to 39 fill the gap between segments 30 and 40
        np.testing.assert_array_equal(heights[30:39], split_integer_in_most_equal_parts(5431 - 4206 + 1, 9))
        assert heights[28:].sum() == 1640
        assert heights.sum() == self.grid_width

    def test_load_dataset_coverage(self, reader):
        """Test that the dataset is padded only within the coverage, with the correct size."""
        res = reader._load_dataset("dataid", {"file_type": "filetype1"}, reader.file_handlers["filetype1"],
                                   pad_data="coverage")
        assert res.shape == (1640, self.grid_width)
        # rows of segment 29 (padded) are NaN, then segment 30 (available) starts at row 4069
        assert np.isnan(res[:140].values).all()
        assert (res[140:140 + 137].values == 1).all()

    def test_load_dataset_full_disk_unchanged(self, reader):
        """Test that the default padding still pads to the full disk, warning about the future default."""
        with pytest.warns(FutureWarning, match="Satpy v1.0"):
            res = reader._load_dataset("dataid", {"file_type": "filetype1"}, reader.file_handlers["filetype1"])
        assert res.shape == (self.grid_width, self.grid_width)

    def test_load_area_def_coverage(self, reader):
        """Test that the area is padded only within the coverage, with the correct extent."""
        area = reader._load_area_def("dataid", reader.file_handlers["filetype1"], pad_data="coverage")
        assert area.shape == (1640, self.grid_width)
        # the coverage starts exactly at row 3929 (extent 3928) and ends at row 5568
        np.testing.assert_allclose(area.area_extent, (0, 5568, self.grid_width, 3928))

    def test_load_area_def_full_disk_unchanged(self, reader):
        """Test that the default padding still pads the area to the full disk, warning about the future default."""
        with pytest.warns(FutureWarning, match="Satpy v1.0"):
            area = reader._load_area_def("dataid", reader.file_handlers["filetype1"])
        assert area.shape == (self.grid_width, self.grid_width)
        np.testing.assert_allclose(area.area_extent, (0, 5568, self.grid_width, 0))


class TestCoveragePaddingFixedSegments:
    """Test the pad_data="coverage" padding mode for segments of fixed height, e.g. SEVIRI HRIT RSS.

    The setup has 8 expected segments of 10 rows each, of which only segments 6 to 8 are covered,
    and only segment 7 is available.
    """

    seg_height = 10
    grid_width = 20

    def _make_fh(self, segment):
        from pyresample.geometry import AreaDefinition

        fh = MagicMock()
        fh.filetype_info = {"expected_segments": 8, "file_type": "filetype1",
                            "coverages": {"filename_field": "service",
                                          "values": {"RSS": {"segment_range": [6, 8]}}}}
        fh.filename_info = {"segment": segment, "service": "RSS"}
        # one projection unit per pixel; extent[1] > extent[3] as for SEVIRI in native orientation
        fh.get_area_def.return_value = AreaDefinition(
            "seg", "seg", "seg", "EPSG:4087", self.grid_width, self.seg_height,
            (0, segment * self.seg_height, self.grid_width, (segment - 1) * self.seg_height))
        fh.get_dataset.return_value = xr.DataArray(da.ones((self.seg_height, self.grid_width)), dims=["y", "x"])
        fh.combine_info.return_value = {}
        return fh

    @pytest.fixture
    def reader(self):
        """Get a GEOSegmentYAMLReader."""
        from satpy.readers.core.yaml_reader import GEOSegmentYAMLReader

        with patch.object(yr.FileYAMLReader, "__init__", lambda x: None):
            return GEOSegmentYAMLReader()

    def test_load_dataset_coverage(self, reader):
        """Test that the dataset is padded only within the coverage."""
        res = reader._load_dataset("dataid", {"file_type": "filetype1"}, [self._make_fh(7)], pad_data="coverage")
        assert res.shape == (3 * self.seg_height, self.grid_width)
        assert np.isnan(res[:self.seg_height].values).all()
        assert (res[self.seg_height:2 * self.seg_height].values == 1).all()
        assert np.isnan(res[2 * self.seg_height:].values).all()

    def test_load_area_def_coverage(self, reader):
        """Test that the area is padded only within the coverage."""
        area = reader._load_area_def("dataid", [self._make_fh(7)], pad_data="coverage")
        assert area.shape == (3 * self.seg_height, self.grid_width)
        np.testing.assert_allclose(area.area_extent, (0, 80, self.grid_width, 50))

    def test_load_area_def_full_disk_unchanged(self, reader):
        """Test that the default padding still pads the area to the full disk, warning about the future default."""
        with pytest.warns(FutureWarning, match="Satpy v1.0"):
            area = reader._load_area_def("dataid", [self._make_fh(7)])
        assert area.shape == (8 * self.seg_height, self.grid_width)
        np.testing.assert_allclose(area.area_extent, (0, 80, self.grid_width, 0))

    def test_no_future_warning_if_pad_data_given(self, reader):
        """Test that no warning about the future default is emitted if pad_data is given."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            area = reader._load_area_def("dataid", [self._make_fh(7)], pad_data=True)
        assert area.shape == (8 * self.seg_height, self.grid_width)

    def test_no_future_warning_without_coverage(self, reader):
        """Test that no warning about the future default is emitted for files without partial coverage."""
        fh = self._make_fh(7)
        fh.filename_info["service"] = ""
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            area = reader._load_area_def("dataid", [fh])
        assert area.shape == (8 * self.seg_height, self.grid_width)
