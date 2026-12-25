"""Test the eps l1b format."""

from tempfile import mkstemp
from unittest import mock

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr

import satpy
from satpy._config import get_config_path
from satpy.readers import eps_l1b as eps
from satpy.tests.utils import assert_maximum_dask_computes, make_dataid

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - caplog

grh_dtype = np.dtype([("record_class", "|i1"),
                      ("INSTRUMENT_GROUP", "|i1"),
                      ("RECORD_SUBCLASS", "|i1"),
                      ("RECORD_SUBCLASS_VERSION", "|i1"),
                      ("RECORD_SIZE", ">u4"),
                      ("RECORD_START_TIME", "S6"),
                      ("RECORD_STOP_TIME", "S6")])


def create_sections(structure):
    """Create file sections."""
    sections = {}
    format_fn = get_config_path("eps_avhrrl1b_6.5.xml")
    form = eps.XMLFormat(format_fn)
    for count, (rec_class, sub_class) in structure:
        try:
            the_dtype = form.dtype((rec_class, sub_class))
        except KeyError:
            continue
        item_size = the_dtype.itemsize + grh_dtype.itemsize
        the_dtype = np.dtype(grh_dtype.descr + the_dtype.descr)
        item = np.zeros(count, the_dtype)
        item["record_class"] = eps.record_class.index(rec_class)
        item["RECORD_SUBCLASS"] = sub_class
        item["RECORD_SIZE"] = item_size

        sections[(rec_class, sub_class)] = item
    return sections


class BaseTestCaseEPSL1B():
    """Base class for EPS l1b test case."""

    @classmethod
    def _create_structure(cls):
        structure = [(1, ("mphr", 0)), (1, ("sphr", 0)), (11, ("ipr", 0)),
                     (1, ("geadr", 1)), (1, ("geadr", 2)), (1, ("geadr", 3)),
                     (1, ("geadr", 4)), (1, ("geadr", 5)), (1, ("geadr", 6)),
                     (1, ("geadr", 7)), (1, ("giadr", 1)), (1, ("giadr", 2)),
                     (1, ("veadr", 1)), (cls.scan_lines, ("mdr", 2))]
        sections = create_sections(structure)
        return sections


@pytest.fixture(scope="class")
def tmp_dir(tmp_path_factory):
    """Create a temporary directory shared by all tests in a class."""
    return tmp_path_factory.mktemp("test_eps_l1b")


class TestEPSL1B(BaseTestCaseEPSL1B):
    """Test the filehandler."""

    scan_lines = 1080
    earth_views = 2048

    @pytest.fixture(scope="class")
    @classmethod
    def file_handler(cls, tmp_dir):
        """Set up the tests."""
        # ipr is not present in the xml format ?

        sections = cls._create_structure()
        sections[("mphr", 0)]["TOTAL_MDR"] = (b"TOTAL_MDR                     =   " +
                                              bytes(str(cls.scan_lines), encoding="ascii") +
                                              b"\n")
        sections[("mphr", 0)]["SPACECRAFT_ID"] = b"SPACECRAFT_ID                 = M03\n"
        sections[("mphr", 0)]["INSTRUMENT_ID"] = b"INSTRUMENT_ID                 = AVHR\n"
        sections[("sphr", 0)]["EARTH_VIEWS_PER_SCANLINE"] = (b"EARTH_VIEWS_PER_SCANLINE      =  " +
                                                             bytes(str(cls.earth_views), encoding="ascii") +
                                                             b"\n")
        sections[("sphr", 0)]["NAV_SAMPLE_RATE"] = b"NAV_SAMPLE_RATE               =  20\n"

        _fd, fname = mkstemp(dir=tmp_dir)
        fd = open(_fd)

        for _, arr in sections.items():
            arr.tofile(fd)
        fd.close()
        return eps.EPSAVHRRFile(fname, {"start_time": "now",
                                        "end_time": "later"}, {})

    def test_read_all(self, file_handler):
        """Test initialization."""
        file_handler._read_all()
        assert file_handler.scanlines == 1080
        assert file_handler.pixels == 2048

    def test_dataset(self, file_handler):
        """Test getting a dataset."""
        did = make_dataid(name="1", calibration="unnormalized_reflectance")
        res = file_handler.get_dataset(did, {})
        assert isinstance(res, xr.DataArray)
        assert res.attrs["platform_name"] == "Metop-C"
        assert res.attrs["sensor"] == "avhrr-3"
        assert res.attrs["name"] == "1"
        assert res.attrs["calibration"] == "unnormalized_reflectance"
        assert res.attrs["units"] == "%"

        did = make_dataid(name="4", calibration="brightness_temperature")
        res = file_handler.get_dataset(did, {})
        assert isinstance(res, xr.DataArray)
        assert res.attrs["platform_name"] == "Metop-C"
        assert res.attrs["sensor"] == "avhrr-3"
        assert res.attrs["name"] == "4"
        assert res.attrs["calibration"] == "brightness_temperature"
        assert res.attrs["units"] == "K"

    def test_reflectance_warns(self, file_handler):
        """Test that asking for reflectance as calibration issues a warning."""
        did = make_dataid(name="1", calibration="reflectance")
        with pytest.warns(DeprecationWarning, match="is missing Solar Zenith Angle"):
            _ = file_handler.get_dataset(did, {})

    def test_get_dataset_radiance(self, file_handler):
        """Test loading a data array with radiance calibration."""
        did = make_dataid(name="1", calibration="radiance")
        res = file_handler.get_dataset(did, {})
        assert isinstance(res, xr.DataArray)
        assert res.attrs["platform_name"] == "Metop-C"
        assert res.attrs["sensor"] == "avhrr-3"
        assert res.attrs["name"] == "1"
        assert res.attrs["calibration"] == "radiance"
        assert res.attrs["units"] == "W m^-2 sr^-1"

    def test_navigation(self, file_handler):
        """Test the navigation."""
        did = make_dataid(name="longitude")
        res = file_handler.get_dataset(did, {})
        assert isinstance(res, xr.DataArray)
        assert res.attrs["platform_name"] == "Metop-C"
        assert res.attrs["sensor"] == "avhrr-3"
        assert res.attrs["name"] == "longitude"

    def test_angles(self, file_handler):
        """Test the navigation."""
        did = make_dataid(name="solar_zenith_angle")
        res = file_handler.get_dataset(did, {})
        assert isinstance(res, xr.DataArray)
        assert res.attrs["platform_name"] == "Metop-C"
        assert res.attrs["sensor"] == "avhrr-3"
        assert res.attrs["name"] == "solar_zenith_angle"

    def test_clould_flags(self, file_handler):
        """Test getting the cloud flags."""
        did = make_dataid(name="cloud_flags")
        res = file_handler.get_dataset(did, {})
        assert isinstance(res, xr.DataArray)
        assert res.attrs["platform_name"] == "Metop-C"
        assert res.attrs["sensor"] == "avhrr-3"
        assert res.attrs["name"] == "cloud_flags"

    @mock.patch("satpy.readers.eps_l1b.EPSAVHRRFile.__getitem__")
    def test_get_full_angles_twice(self, mock__getitem__):
        """Test get full angles twice."""
        geotiemock = mock.Mock()
        metop20kmto1km = geotiemock.metop20kmto1km
        metop20kmto1km.side_effect = lambda x, y: (x.copy(), y.copy())

        def mock_getitem(key):
            data = {"ANGULAR_RELATIONS_FIRST": np.zeros((7, 4)),
                    "ANGULAR_RELATIONS": np.zeros((7, 103, 4)),
                    "ANGULAR_RELATIONS_LAST": np.zeros((7, 4)),
                    "NAV_SAMPLE_RATE": 20}
            return data[key]
        mock__getitem__.side_effect = mock_getitem

        avhrr_reader = satpy.readers.eps_l1b.EPSAVHRRFile(
            filename="foo",
            filename_info={"start_time": "foo", "end_time": "bar"},
            filetype_info={"foo": "bar"}
        )
        avhrr_reader.scanlines = 7
        avhrr_reader.pixels = 2048

        with mock.patch.dict("sys.modules", geotiepoints=geotiemock):
            # Get dask arrays
            sun_azi, sun_zen, sat_azi, sat_zen = avhrr_reader.get_full_angles()
            # Convert to numpy array
            sun_zen_np1 = np.array(sun_zen)
            # Convert to numpy array again
            sun_zen_np2 = np.array(sun_zen)
            assert np.allclose(sun_zen_np1, sun_zen_np2)


def test_navigation_by_scanline():
    """A slice needs only its scanline block and one interpolation for both coordinates."""
    from geotiepoints import metop20kmto1km

    reader = eps.EPSAVHRRFile("test", {"start_time": "now", "end_time": "later"}, {})
    reader.scanlines = 5
    reader.pixels = 2048
    lon = np.linspace(10, 30, 105) + np.arange(5)[:, None]
    lat = 60 - lon
    locations = da.from_array(np.stack([lat, lon], axis=-1), chunks=(2, -1, -1))
    fields = {"EARTH_LOCATION_FIRST": locations[:, 0],
              "EARTH_LOCATIONS": locations[:, 1:-1],
              "EARTH_LOCATION_LAST": locations[:, -1],
              "NAV_SAMPLE_RATE": 20}
    with (
        mock.patch.object(eps.EPSAVHRRFile, "__getitem__", side_effect=fields.__getitem__),
        mock.patch("geotiepoints.metop20kmto1km", wraps=metop20kmto1km) as interpolate,
    ):
        with assert_maximum_dask_computes(0):
            lons, lats = reader.get_full_lonlats()
        interpolate.assert_not_called()
        actual_lon, actual_lat = dask.compute(lons[-1:], lats[-1:])
        interpolate.assert_called_once()
        assert interpolate.call_args.args[0].shape == (1, 105)

    assert lons.chunks == lats.chunks == ((2, 2, 1), (2048,))
    expected_lon, expected_lat = metop20kmto1km(lon[-1:], lat[-1:])
    np.testing.assert_allclose(actual_lon, expected_lon)
    np.testing.assert_allclose(actual_lat, expected_lat)


class TestWrongScanlinesEPSL1B(BaseTestCaseEPSL1B):
    """Test the filehandler on a corrupt file."""

    scan_lines = 1080
    earth_views = 2048

    @pytest.fixture(scope="class")
    @classmethod
    def file_handler(cls, tmp_dir):
        """Set up the tests."""
        # ipr is not present in the xml format ?

        sections = cls._create_structure()
        sections[("mphr", 0)]["TOTAL_MDR"] = (b"TOTAL_MDR                     =   " +
                                              bytes(str(cls.scan_lines - 2), encoding="ascii") +
                                              b"\n")
        sections[("mphr", 0)]["SPACECRAFT_ID"] = b"SPACECRAFT_ID                 = M03\n"
        sections[("mphr", 0)]["INSTRUMENT_ID"] = b"INSTRUMENT_ID                 = AVHR\n"
        sections[("sphr", 0)]["EARTH_VIEWS_PER_SCANLINE"] = (b"EARTH_VIEWS_PER_SCANLINE      =  " +
                                                             bytes(str(cls.earth_views), encoding="ascii") +
                                                             b"\n")
        sections[("sphr", 0)]["NAV_SAMPLE_RATE"] = b"NAV_SAMPLE_RATE               =  20\n"
        _fd, fname = mkstemp(dir=tmp_dir)
        fd = open(_fd)

        for _, arr in sections.items():
            arr.tofile(fd)
        fd.close()
        return eps.EPSAVHRRFile(fname, {"start_time": "now",
                                        "end_time": "later"}, {})

    def test_read_all_return_right_number_of_scan_lines(self, file_handler):
        """Test scanline assignment."""
        file_handler._read_all()
        assert file_handler.scanlines == self.scan_lines

    def test_read_all_warns_about_scan_lines(self, file_handler, caplog):
        """Test scanline assignment."""
        file_handler._read_all()
        assert "scanlines" in caplog.records[0].message
        assert caplog.records[0].levelname == "WARNING"

    def test_read_all_assigns_int_scan_lines(self, file_handler):
        """Test scanline assignment."""
        file_handler._read_all()
        assert isinstance(file_handler.scanlines, int)

    def test_get_dataset_longitude_shape_is_right(self, file_handler):
        """Test that the shape of longitude is 1080."""
        key = make_dataid(name="longitude")
        longitudes = file_handler.get_dataset(key, dict())
        assert longitudes.shape == (self.scan_lines, self.earth_views)


class TestWrongSamplingEPSL1B(BaseTestCaseEPSL1B):
    """Test the filehandler on a corrupt file."""

    scan_lines = 1080
    earth_views = 2048
    sample_rate = 23

    @pytest.fixture
    def file_handler(self, tmp_dir):
        """Set up the tests."""
        sections = self._create_structure()
        sections[("mphr", 0)]["TOTAL_MDR"] = (b"TOTAL_MDR                     =   " +
                                              bytes(str(self.scan_lines), encoding="ascii") +
                                              b"\n")
        sections[("mphr", 0)]["SPACECRAFT_ID"] = b"SPACECRAFT_ID                 = M03\n"
        sections[("mphr", 0)]["INSTRUMENT_ID"] = b"INSTRUMENT_ID                 = AVHR\n"
        sections[("sphr", 0)]["EARTH_VIEWS_PER_SCANLINE"] = (b"EARTH_VIEWS_PER_SCANLINE      =  " +
                                                             bytes(str(self.earth_views), encoding="ascii") +
                                                             b"\n")
        sections[("sphr", 0)]["NAV_SAMPLE_RATE"] = (b"NAV_SAMPLE_RATE               =  " +
                                                    bytes(str(self.sample_rate), encoding="ascii") +
                                                    b"\n")
        _fd, fname = mkstemp(dir=tmp_dir)
        fd = open(_fd)

        for _, arr in sections.items():
            arr.tofile(fd)
        fd.close()
        return eps.EPSAVHRRFile(fname, {"start_time": "now",
                                        "end_time": "later"}, {})

    def test_get_dataset_fails_because_of_wrong_sample_rate(self, file_handler):
        """Test that lons fail to be interpolate."""
        key = make_dataid(name="longitude")
        with pytest.raises(NotImplementedError):
            file_handler.get_dataset(key, dict())


def test_read_records_logs_repeated_record_class(tmp_path, caplog):
    """Test that a record class seen in two separate runs is logged properly."""
    structure = [(1, ("giadr", 1)), (1, ("giadr", 2))]
    sections = create_sections(structure)
    fname = tmp_path / "repeated_records"
    with open(fname, "wb") as fd:
        for key in [("giadr", 1), ("giadr", 2), ("giadr", 1)]:
            sections[key].tofile(fd)

    with caplog.at_level("DEBUG", logger="satpy.readers.eps_l1b"):
        records, _ = eps.read_records(fname)

    assert records[("giadr", 1)].shape == (2,)
    assert "Multiple records for ('giadr'" in caplog.text
