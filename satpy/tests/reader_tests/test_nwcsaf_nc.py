"""Unittests for NWC SAF reader."""

from unittest.mock import Mock, patch

import h5netcdf
import numpy as np
import pytest
import xarray as xr
from pyproj import CRS

from satpy.readers.nwcsaf_nc import V2025_PERSPECTIVE_POINT_HEIGHT, NcNWCSAF, read_nwcsaf_time
from satpy.tests.utils import RANDOM_GEN

PROJ_KM = {"gdal_projection": "+proj=geos +a=6378.137000 +b=6356.752300 +lon_0=0.000000 +h=35785.863000",
           "gdal_xgeo_up_left": -5569500.0,
           "gdal_ygeo_up_left": 5437500.0,
           "gdal_xgeo_low_right": 5566500.0,
           "gdal_ygeo_low_right": 2653500.0}

NOMINAL_ALTITUDE = 35785863.0

PROJ = {
    "gdal_projection": f"+proj=geos +a=6378137.000 +b=6356752.300 +lon_0=0.000000 +h={NOMINAL_ALTITUDE:.3f}",
    "gdal_xgeo_up_left": -5569500.0,
    "gdal_ygeo_up_left": 5437500.0,
    "gdal_xgeo_low_right": 5566500.0,
    "gdal_ygeo_low_right": 2653500.0,
}

PROJ_V2025 = {
    "gdal_projection":
        f"+proj=geos +a=6378137.0 +b=6356751.999 +lon_0=0.000000 +h={V2025_PERSPECTIVE_POINT_HEIGHT:.1f}",
    "gdal_xgeo_up_left": -0.1555898,
    "gdal_ygeo_up_left": 0.1531308,
    "gdal_xgeo_low_right": 0.05186328,
    "gdal_ygeo_low_right": 0.1012675,
}

dimensions_v2021 = {
    "nx": 1530,
    "ny": 928,
    "pal_colors_250": 250,
    "pal_rgb": 3,
}

dimensions_v2025 = dimensions_v2021.copy()
dimensions_v2025["time"] = 1

NOMINAL_LONGITUDE = 0.0
NOMINAL_TIME = "2023-01-18T10:30:00Z"
START_TIME = "2023-01-18T10:39:17Z"
END_TIME = "2023-01-18T10:42:22Z"
START_TIME_PPS = "20230118T103917000Z"
END_TIME_PPS = "20230118T104222000Z"

global_attrs = {
    "source": "NWC/GEO version v2021.1",
    "satellite_identifier": "MSG4",
    "sub-satellite_longitude": NOMINAL_LONGITUDE,
    "time_coverage_start": START_TIME,
    "time_coverage_end": END_TIME,
}

global_attrs.update(PROJ)

global_attrs_geo = global_attrs.copy()
global_attrs_geo["nominal_product_time"] = NOMINAL_TIME

global_attrs_geo_v2025 = {
    "source": "NWC/GEO version v2025.1",
    "satellite_identifier": "MTI1",
    "sub-satellite_longitude": NOMINAL_LONGITUDE,
    "time_coverage_start": "2025-09-23T13:07:53Z",
    "time_coverage_end": "2025-09-23T13:09:29Z",
}
global_attrs_geo_v2025.update(PROJ_V2025)

CTTH_PALETTE_MEANINGS = ("0 500 1000 1500")

COT_PALETTE_MEANINGS = ("0 2 5 8 10 13 16 19 23 26 29 33 36 40 43 47 51 55 59 63 68 72 77 81 86 91 96"
                        " 101 107 112 118 123 129 135 142 148 154 161 168 175 182 190 198 205 213 222"
                        " 230 239 248 257 266 276 286 296 307 317 328 340 351 363 375 388 401 414 428"
                        " 442 456 470 485 501 517 533 550 567 584 602 621 640 660 680 700 721 743 765"
                        " 788 811 835 860 885 911 938 965 993 1022 1052 1082 1113 1145 1178 1212 1246"
                        " 1282 1318 1355 1394 1433 1474 1515 1558 1601 1646 1692 1739 1788 1837 1889 "
                        "1941 1995 2050 2107 2165 2224 2286 2348 2413 2479 2547 2617 2688 2762 2837 "
                        "2915 2994 3076 3159 3245 3333 3424 3517 3612 3710 3810 3913 4019 4127 4239 "
                        "4353 4470 4591 4714 4841 4971 5105 5242 5383 5527 5676 5828 5984 6144 6309 "
                        "6478 6651 6829 7011 7199 7391 7588 7791 7999 8212 8431 8656 8886 9123 9366 "
                        "9615 9871 10134 10404 10680 10964 11256 11555 11862 12177 12501 12833 13173 "
                        "13523 13882 14250 14628 15016 15414 15823 16243 16673 17115 17569 18034 18512"
                        " 19002 19505 20022 20552 21096 21654 22227 22816 23419 24039 24675 25327 "
                        "25997 26685 27390 28114 28858 29621 30404 31207 32032 32878 33747 34639 35554"
                        " 36493 37457 38446 39462 40504 41574 42672 43798 44955 46142 47360 48610 "
                        "49893 51210 52562 53949 55373 56834 58334 59873 61453 63075 64739")

COT_SCALE = 0.01
COT_OFFSET = 0.0

CRE_ARRAY = RANDOM_GEN.integers(0, 65535, size=(928, 1530), dtype=np.uint16)
COT_ARRAY = RANDOM_GEN.integers(0, 65535, size=(928, 1530), dtype=np.uint16)
PAL_ARRAY = RANDOM_GEN.integers(0, 255, size=(250, 3), dtype=np.uint8)



@pytest.fixture
def cf_projected_dataset():
    """Make a CF projected dataset for testing."""
    nx = 593
    ny = 668

    xmin = -1060122.0
    ymin = -1332566.0
    xmax = 1309878.0
    ymax = 1337434.0

    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny

    x = xmin + (np.arange(nx) + 0.5) * dx
    y = ymax - (np.arange(ny) + 0.5) * dy

    data = xr.DataArray(np.zeros((ny, nx)), dims=("ny", "nx"), attrs={"grid_mapping": "lambert_conformal_conic"})

    grid_mapping = xr.DataArray(
        0,
        attrs={
            "grid_mapping_name": "lambert_conformal_conic",
            "longitude_of_central_meridian": 15.0,
            "latitude_of_projection_origin": 63.3,
            "standard_parallel": np.array([63.3, 63.3]),
            "false_easting": 0.0,
            "false_northing": 0.0,
            "semi_major_axis": 6378137.0,
            "inverse_flattening": 298.257223563,
        },
    )

    return xr.Dataset(
        {
            "ctth_tempe": data,
            "lambert_conformal_conic": grid_mapping,
        },
        coords={
            "x": ("nx", x),
            "y": ("ny", y),
        },
    )


@pytest.fixture(scope="module")
def nwcsaf_geo_ct_filename(tmp_path_factory):
    """Create a CT file and return the filename."""
    return create_nwcsaf_geo_ct_file(tmp_path_factory.mktemp("data"))


def create_nwcsaf_geo_ct_file(directory, attrs=global_attrs_geo):
    """Create a CT file."""
    filename = directory / "S_NWC_CT_MSG4_MSG-N-VISIR_20230118T103000Z_PLAX.nc"
    _create_nwcsaf_cf_file(filename, attrs, "v2021")
    return filename


def _create_nwcsaf_cf_file(filename, attrs, version):
    with h5netcdf.File(filename, mode="w") as nc_file:
        nc_file.attrs.update(attrs)
        var_name = "ct"
        if version == "v2025":
            dim_names = ("time", "ny", "nx")
            chunks = (1, 256, 256)
            dimensions = dimensions_v2025
            shape = (1, 928, 1530)
            nc_file.attrs["source"] = "NWC/GEO version v2025.1"
            gdal_projection = "+proj=geos +a=0.1782279581 +b=0.1776303847 +lon_0=0.000000 +h=1.000000 +sweep=y"
        else:
            dim_names = ("ny", "nx")
            chunks = (256, 256)
            dimensions = dimensions_v2021
            shape = (928, 1530)
            gdal_projection = \
                "+proj=geos +a=6378137.000000 +b=6356752.300000 +lon_0=0.000000 +h=35785863.000000 +sweep=y"
        nc_file.attrs["gdal_projection"] = gdal_projection
        nc_file.dimensions = dimensions
        var = nc_file.create_variable(var_name, dim_names, np.uint8,
                                      chunks=chunks)
        var[:] = RANDOM_GEN.integers(0, 255, size=shape, dtype=np.uint8)


@pytest.fixture
def nwcsaf_geo_ct_filehandler(nwcsaf_geo_ct_filename):
    """Create a CT filehandler."""
    return NcNWCSAF(nwcsaf_geo_ct_filename, {}, {})


@pytest.fixture(scope="module")
def nwcsaf_geo_v2025_ct_filename(tmp_path_factory):
    """Create a CT file in the v2025 format and return the filename."""
    return create_nwcsaf_geo_v2025_ct_file(tmp_path_factory.mktemp("data"))


def create_nwcsaf_geo_v2025_ct_file(directory, attrs=global_attrs_geo_v2025):
    """Create a CT file in v2025 format."""
    filename = directory / "S_NWC_CT_MTI1_MSG-N-NR_20250923T130000Z.nc"
    _create_nwcsaf_cf_file(filename, attrs, "v2025")
    return filename


@pytest.fixture
def nwcsaf_geo_v2025_ct_filehandler(nwcsaf_geo_v2025_ct_filename):
    """Create a CT filehandler."""
    return NcNWCSAF(nwcsaf_geo_v2025_ct_filename, {}, {})


@pytest.fixture(scope="module")
def nwcsaf_pps_cmic_filename(tmp_path_factory):
    """Create a CMIC file."""
    attrs = global_attrs.copy()
    attrs.update(PROJ_KM)
    attrs["time_coverage_start"] = START_TIME_PPS
    attrs["time_coverage_end"] = END_TIME_PPS
    filename = create_cmic_file(tmp_path_factory.mktemp("data"), filetype="cmic", attrs=attrs)
    return filename


@pytest.fixture(scope="module")
def nwcsaf_pps_ctth_filename(tmp_path_factory):
    """Create a CTTH file."""
    attrs = global_attrs.copy()
    attrs.update(PROJ_KM)
    attrs["time_coverage_start"] = START_TIME_PPS
    attrs["time_coverage_end"] = END_TIME_PPS
    filename = create_ctth_file(tmp_path_factory.mktemp("data"), attrs=attrs)
    return filename


def create_cmic_file(path, filetype, attrs=global_attrs):
    """Create a cmic file."""
    filename = path / f"S_NWC_{filetype.upper()}_npp_00000_20230118T1427508Z_20230118T1429150Z.nc"
    with h5netcdf.File(filename, mode="w") as nc_file:
        nc_file.dimensions = dimensions_v2021
        nc_file.attrs.update(attrs)
        create_cot_variable(nc_file, f"{filetype}_cot")
        create_cot_pal_variable(nc_file, f"{filetype}_cot_pal")
        create_cre_variables(nc_file, f"{filetype}_cre")
    return filename


def create_ctth_file(path, attrs=global_attrs):
    """Create a cmic file."""
    filename = path / "S_NWC_CTTH_npp_00000_20230118T1427508Z_20230118T1429150Z.nc"
    with h5netcdf.File(filename, mode="w") as nc_file:
        nc_file.dimensions = dimensions_v2021
        nc_file.attrs.update(attrs)
        create_ctth_variables(nc_file, "ctth_alti")
        create_ctth_alti_pal_variable_with_fill_value_color(nc_file, "ctth_alti_pal")
    return filename


@pytest.fixture
def nwcsaf_pps_cmic_filehandler(nwcsaf_pps_cmic_filename):
    """Create a CMIC filehandler."""
    return NcNWCSAF(nwcsaf_pps_cmic_filename, {}, {"file_key_prefix": "cmic_"})


@pytest.fixture
def nwcsaf_pps_ctth_filehandler(nwcsaf_pps_ctth_filename):
    """Create a CMIC filehandler."""
    return NcNWCSAF(nwcsaf_pps_ctth_filename, {}, {})


@pytest.fixture(scope="module")
def nwcsaf_pps_cpp_filename(tmp_path_factory):
    """Create a CPP file."""
    filename = create_cmic_file(tmp_path_factory.mktemp("data"), filetype="cpp")

    return filename


def create_cre_variables(nc_file, var_name):
    """Create a CRE variable."""
    var = nc_file.create_variable(var_name, ("ny", "nx"), np.uint16, chunks=(256, 256))
    var[:] = CRE_ARRAY


def create_ctth_variables(nc_file, var_name):
    """Create a CRE variable."""
    var = nc_file.create_variable(var_name, ("ny", "nx"), np.uint16, chunks=(256, 256))
    var[:] = CRE_ARRAY
    var.attrs["scale_factor"] = COT_SCALE
    var.attrs["add_offset"] = COT_OFFSET
    var.attrs["_FillValue"] = 65535


def create_cot_pal_variable(nc_file, var_name):
    """Create a palette variable."""
    var = nc_file.create_variable(var_name, ("pal_colors_250", "pal_rgb"), np.uint8)
    var[:] = PAL_ARRAY
    var.attrs["palette_meanings"] = COT_PALETTE_MEANINGS


def create_cot_variable(nc_file, var_name):
    """Create a COT variable."""
    var = nc_file.create_variable(var_name, ("ny", "nx"), np.uint16, chunks=(256, 256))
    var[:] = COT_ARRAY
    var.attrs["scale_factor"] = COT_SCALE
    var.attrs["add_offset"] = COT_OFFSET
    var.attrs["_FillValue"] = 65535


def create_ctth_alti_pal_variable_with_fill_value_color(nc_file, var_name):
    """Create a palette variable."""
    var = nc_file.create_variable(var_name, ("pal_colors_250", "pal_rgb"), np.uint8)
    var[:] = PAL_ARRAY
    var.attrs["palette_meanings"] = CTTH_PALETTE_MEANINGS
    var.attrs["fill_value_color"] = [0, 0, 0]
    var.attrs["scale_factor"] = COT_SCALE
    var.attrs["add_offset"] = COT_OFFSET
    var.attrs["_FillValue"] = 65535


@pytest.fixture
def nwcsaf_pps_cpp_filehandler(nwcsaf_pps_cpp_filename):
    """Create a CPP filehandler."""
    return NcNWCSAF(nwcsaf_pps_cpp_filename, {}, {"file_key_prefix": "cpp_"})


@pytest.fixture(scope="module")
def nwcsaf_old_geo_ct_filename(tmp_path_factory):
    """Create a CT file and return the filename."""
    attrs = global_attrs_geo.copy()
    attrs.update(PROJ_KM)
    attrs["time_coverage_start"] = np.array(["2023-01-18T10:39:17Z"], dtype="S20")
    return create_nwcsaf_geo_ct_file(tmp_path_factory.mktemp("data-old"), attrs=attrs)


@pytest.fixture
def nwcsaf_old_geo_ct_filehandler(nwcsaf_old_geo_ct_filename):
    """Create a CT filehandler."""
    return NcNWCSAF(nwcsaf_old_geo_ct_filename, {}, {})


class TestNcNWCSAFGeo:
    """Test the NcNWCSAF reader for Geo products."""

    @pytest.mark.parametrize(("platform", "instrument"), [("Metop-B", "avhrr-3"),
                                                          ("NOAA-20", "viirs"),
                                                          ("Himawari-8", "ahi"),
                                                          ("GOES-17", "abi"),
                                                          ("Meteosat-11", "seviri")])
    def test_sensor_name_platform(self, nwcsaf_geo_ct_filehandler, platform, instrument):
        """Test that the correct sensor name is being set."""
        nwcsaf_geo_ct_filehandler.set_platform_and_sensor(platform_name=platform)
        assert nwcsaf_geo_ct_filehandler.sensor == set([instrument])
        assert nwcsaf_geo_ct_filehandler.sensor_names == set([instrument])

    @pytest.mark.parametrize(("platform", "instrument"), [("GOES16", "abi"),
                                                          ("MSG4", "seviri")])
    def test_sensor_name_sat_id(self, nwcsaf_geo_ct_filehandler, platform, instrument):
        """Test that the correct sensor name is being set."""
        nwcsaf_geo_ct_filehandler.set_platform_and_sensor(sat_id=platform)
        assert nwcsaf_geo_ct_filehandler.sensor == set([instrument])
        assert nwcsaf_geo_ct_filehandler.sensor_names == set([instrument])

    def test_get_area_def(self, nwcsaf_geo_ct_filehandler):
        """Test that get_area_def() returns proper area."""
        dsid = {"name": "ct"}
        _check_filehandler_area_def(nwcsaf_geo_ct_filehandler, dsid)

    def test_get_area_def_km(self, nwcsaf_old_geo_ct_filehandler):
        """Test that get_area_def() returns proper area when the projection is in km."""
        dsid = {"name": "ct"}
        _check_filehandler_area_def(nwcsaf_old_geo_ct_filehandler, dsid)

    def test_scale_dataset_attr_removal(self, nwcsaf_geo_ct_filehandler):
        """Test the scaling of the dataset and removal of obsolete attributes."""
        import numpy as np
        import xarray as xr

        attrs = {"scale_factor": np.array(10),
                 "add_offset": np.array(20)}
        var = xr.DataArray([1, 2, 3], attrs=attrs)

        var = nwcsaf_geo_ct_filehandler.scale_dataset(var, "dummy")
        np.testing.assert_allclose(var, [30, 40, 50])
        assert "scale_factor" not in var.attrs
        assert "add_offset" not in var.attrs

    @pytest.mark.parametrize(("attrs", "expected"), [({"scale_factor": np.array(1.5),
                                                       "add_offset": np.array(2.5),
                                                       "_FillValue": 1},
                                                      [np.nan, 5.5, 7]),
                                                     ({"scale_factor": np.array(1.5),
                                                       "add_offset": np.array(2.5),
                                                       "valid_min": 1.1},
                                                      [np.nan, 5.5, 7]),
                                                     ({"scale_factor": np.array(1.5),
                                                       "add_offset": np.array(2.5),
                                                       "valid_max": 2.1},
                                                      [4, 5.5, np.nan]),
                                                     ({"scale_factor": np.array(1.5),
                                                       "add_offset": np.array(2.5),
                                                       "valid_range": (1.1, 2.1)},
                                                      [np.nan, 5.5, np.nan])])
    def test_scale_dataset_floating(self, nwcsaf_geo_ct_filehandler, attrs, expected):
        """Test the scaling of the dataset with floating point values."""
        var = xr.DataArray([1, 2, 3], attrs=attrs)
        var = nwcsaf_geo_ct_filehandler.scale_dataset(var, "dummy")
        np.testing.assert_allclose(var, expected)
        assert "scale_factor" not in var.attrs
        assert "add_offset" not in var.attrs

    def test_scale_dataset_floating_nwcsaf_geo_ctth(self, nwcsaf_geo_ct_filehandler):
        """Test the scaling of the dataset with floating point values for CTTH NWCSAF/Geo v2016/v2018."""
        attrs = {"scale_factor": np.array(1.),
                 "add_offset": np.array(-2000.),
                 "valid_range": (0., 27000.)}
        var = xr.DataArray([1, 2, 3], attrs=attrs)
        var = nwcsaf_geo_ct_filehandler.scale_dataset(var, "dummy")
        np.testing.assert_allclose(var, [-1999., -1998., -1997.])
        assert "scale_factor" not in var.attrs
        assert "add_offset" not in var.attrs
        np.testing.assert_equal(var.attrs["valid_range"], (-2000., 25000.))

    def test_scale_dataset_uint8_noop(self, nwcsaf_geo_ct_filehandler):
        """Test that uint8 is not accidentally casted when no scaling is done."""
        attrs = {}
        var = xr.DataArray(np.array([1, 2, 3], dtype=np.uint8), attrs=attrs)
        var = nwcsaf_geo_ct_filehandler.scale_dataset(var, "dummy")
        np.testing.assert_equal(var, np.array([1, 2, 3], dtype=np.uint8))
        assert var.dtype == np.uint8

    def test_orbital_parameters_are_correct(self, nwcsaf_geo_ct_filehandler):
        """Test that orbital parameters are present in the dataset attributes."""
        dsid = {"name": "ct"}
        var = nwcsaf_geo_ct_filehandler.get_dataset(dsid, {})
        assert "orbital_parameters" in var.attrs
        for param in var.attrs["orbital_parameters"]:
            assert isinstance(var.attrs["orbital_parameters"][param], (float, int))

        assert var.attrs["orbital_parameters"]["satellite_nominal_altitude"] == NOMINAL_ALTITUDE
        assert var.attrs["orbital_parameters"]["satellite_nominal_longitude"] == NOMINAL_LONGITUDE
        assert var.attrs["orbital_parameters"]["satellite_nominal_latitude"] == 0

    def test_times_are_in_dataset_attributes(self, nwcsaf_geo_ct_filehandler):
        """Check that start/end times are in the attributes of datasets."""
        dsid = {"name": "ct"}
        var = nwcsaf_geo_ct_filehandler.get_dataset(dsid, {})
        assert "start_time" in var.attrs
        assert "end_time" in var.attrs

    def test_start_time(self, nwcsaf_geo_ct_filehandler):
        """Test the start time property."""
        assert nwcsaf_geo_ct_filehandler.start_time == read_nwcsaf_time(NOMINAL_TIME)

    def test_end_time(self, nwcsaf_geo_ct_filehandler):
        """Test the end time property."""
        assert nwcsaf_geo_ct_filehandler.end_time == read_nwcsaf_time(END_TIME)

    def test_uint8_remains_uint8(self, nwcsaf_geo_ct_filehandler):
        """Test that loading uint8 remains uint8."""
        ct = nwcsaf_geo_ct_filehandler.get_dataset(
                {"name": "ct"},
                {"name": "ct", "file_type": "nc_nwcsaf_geo"})
        assert ct.dtype == np.dtype("uint8")

    def test_v2025_dimensions(self, nwcsaf_geo_v2025_ct_filehandler):
        """Test that the filehandler drops the time dimension for v2025 format."""
        dsid ={"name": "ct"}
        ds_info = {}
        data = nwcsaf_geo_v2025_ct_filehandler.get_dataset(dsid, ds_info)
        assert data.dims == ("y", "x")

    def test_v2025_area_def(self, nwcsaf_geo_v2025_ct_filehandler):
        """Test that the filehandler can read the area definition from a v2025 file."""
        dsid = {"name": "ct"}
        _check_filehandler_area_def(nwcsaf_geo_v2025_ct_filehandler, dsid, version="v2025")


class TestNcNWCSAFPPS:
    """Test the NcNWCSAF reader for PPS products."""

    def test_start_time(self, nwcsaf_pps_cmic_filehandler):
        """Test the start time property."""
        assert nwcsaf_pps_cmic_filehandler.start_time == read_nwcsaf_time(START_TIME_PPS)

    def test_end_time(self, nwcsaf_pps_cmic_filehandler):
        """Test the start time property."""
        assert nwcsaf_pps_cmic_filehandler.end_time == read_nwcsaf_time(END_TIME_PPS)

    def test_drop_xycoords(self, nwcsaf_pps_cmic_filehandler):
        """Test the drop of x and y coords."""
        y_line = xr.DataArray(list(range(5)), dims=("y"), attrs={"long_name": "scan line number"})
        x_pixel = xr.DataArray(list(range(10)), dims=("x"), attrs={"long_name": "pixel number"})
        lat = xr.DataArray(np.ones((5, 10)),
                           dims=("y", "x"),
                           coords={"y": y_line, "x": x_pixel},
                           attrs={"name": "lat",
                                  "standard_name": "latitude"})
        lon = xr.DataArray(np.ones((5, 10)),
                           dims=("y", "x"),
                           coords={"y": y_line, "x": x_pixel},
                           attrs={"name": "lon",
                                  "standard_name": "longitude"})
        data_array_in = xr.DataArray(np.ones((5, 10)),
                                     attrs={"scale_factor": np.array(0, dtype=float),
                                            "add_offset": np.array(1, dtype=float)},
                                     dims=("y", "x"),
                                     coords={"lon": lon, "lat": lat, "y": y_line, "x": x_pixel})
        data_array_out = nwcsaf_pps_cmic_filehandler.drop_xycoords(data_array_in)
        assert "y" not in data_array_out.coords

    def test_get_dataset_scales_and_offsets(self, nwcsaf_pps_cpp_filehandler):
        """Test that get_dataset() returns scaled and offseted data."""
        dsid = {"name": "cpp_cot"}

        info = dict(name="cpp_cot",
                    file_type="nc_nwcsaf_cpp")

        res = nwcsaf_pps_cpp_filehandler.get_dataset(dsid, info)
        np.testing.assert_allclose(res, COT_ARRAY * COT_SCALE + COT_OFFSET)

    def test_get_dataset_scales_and_offsets_palette_meanings_using_other_dataset(self, nwcsaf_pps_cpp_filehandler):
        """Test that get_dataset() returns scaled palette_meanings with another dataset as scaling source."""
        dsid = {"name": "cpp_cot_pal"}

        info = dict(name="cpp_cot_pal",
                    file_type="nc_nwcsaf_cpp",
                    scale_offset_dataset="cot")

        res = nwcsaf_pps_cpp_filehandler.get_dataset(dsid, info)
        palette_meanings = np.array(COT_PALETTE_MEANINGS.split()).astype(int)
        np.testing.assert_allclose(res.attrs["palette_meanings"], palette_meanings * COT_SCALE + COT_OFFSET)

    def test_get_palette_fill_value_color_added(self, nwcsaf_pps_ctth_filehandler):
        """Test that get_dataset() returns scaled palette_meanings with fill_value_color added."""
        dsid = {"name": "ctth_alti_pal"}

        info = dict(name="ctth_alti_pal",
                    file_type="nc_nwcsaf_ctth",
                    scale_offset_dataset="ctth_alti")

        res = nwcsaf_pps_ctth_filehandler.get_dataset(dsid, info)
        res.attrs["palette_meanings"]
        palette_meanings = np.array([0, 500, 1000, 1500, 65535])
        np.testing.assert_allclose(res.attrs["palette_meanings"], palette_meanings * COT_SCALE + COT_OFFSET)

    def test_get_dataset_raises_when_dataset_missing(self, nwcsaf_pps_cpp_filehandler):
        """Test that get_dataset() raises an error when the requested dataset is missing."""
        dsid = {"name": "cpp_phase"}
        info = dict(name="cpp_phase",
                    file_type="nc_nwcsaf_cpp")
        with pytest.raises(KeyError):
            nwcsaf_pps_cpp_filehandler.get_dataset(dsid, info)

    def test_get_dataset_uses_file_key_if_present(self, nwcsaf_pps_cmic_filehandler, nwcsaf_pps_cpp_filehandler):
        """Test that get_dataset() uses a file_key if present."""
        dsid_cpp = {"name": "cpp_cot"}
        dsid_cmic = {"name": "cmic_cot"}

        file_key = "cmic_cot"

        nwcsaf_pps_cmic_filehandler.file_key_prefix = ""

        info_cpp = dict(name="cpp_cot",
                        file_key=file_key,
                        file_type="nc_nwcsaf_cpp")

        res_cpp = nwcsaf_pps_cmic_filehandler.get_dataset(dsid_cpp, info_cpp)

        info_cmic = dict(name="cmic_cot",
                         file_type="nc_nwcsaf_cpp")

        res_cmic = nwcsaf_pps_cmic_filehandler.get_dataset(dsid_cmic, info_cmic)
        np.testing.assert_allclose(res_cpp, res_cmic)

    def test_get_dataset_can_handle_file_key_list(self, nwcsaf_pps_cmic_filehandler, nwcsaf_pps_cpp_filehandler):
        """Test that get_dataset() can handle a list of file_keys."""
        dsid_cpp = {"name": "cpp_reff"}
        dsid_cmic = {"name": "cmic_cre"}

        info_cpp = dict(name="cmic_reff",
                        file_key=["reff", "cre"],
                        file_type="nc_nwcsaf_cpp")

        res_cpp = nwcsaf_pps_cpp_filehandler.get_dataset(dsid_cpp, info_cpp)

        info_cmic = dict(name="cmic_reff",
                         file_key=["reff", "cre"],
                         file_type="nc_nwcsaf_cpp")

        res_cmic = nwcsaf_pps_cmic_filehandler.get_dataset(dsid_cmic, info_cmic)
        np.testing.assert_allclose(res_cpp, res_cmic)


class TestNcNWCSAFFileKeyPrefix:
    """Test the NcNWCSAF reader when using a file key prefix."""

    def test_get_dataset_uses_file_key_prefix(self, nwcsaf_pps_cmic_filehandler):
        """Test that get_dataset() uses a file_key_prefix."""
        dsid_cpp = {"name": "cpp_cot"}
        dsid_cmic = {"name": "cmic_cot"}

        file_key = "cot"

        info_cpp = dict(name="cpp_cot",
                        file_key=file_key,
                        file_type="nc_nwcsaf_cpp")

        res_cpp = nwcsaf_pps_cmic_filehandler.get_dataset(dsid_cpp, info_cpp)

        info_cmic = dict(name="cmic_cot",
                         file_type="nc_nwcsaf_cpp")

        res_cmic = nwcsaf_pps_cmic_filehandler.get_dataset(dsid_cmic, info_cmic)
        np.testing.assert_allclose(res_cpp, res_cmic)

    def test_get_dataset_scales_and_offsets_palette_meanings_using_other_dataset(self, nwcsaf_pps_cmic_filehandler):
        """Test that get_dataset() returns scaled palette_meanings using another dataset as scaling source."""
        dsid = {"name": "cpp_cot_pal"}

        info = dict(name="cpp_cot_pal",
                    file_key="cot_pal",
                    file_type="nc_nwcsaf_cpp",
                    scale_offset_dataset="cot")

        res = nwcsaf_pps_cmic_filehandler.get_dataset(dsid, info)
        palette_meanings = np.array(COT_PALETTE_MEANINGS.split()).astype(int)
        np.testing.assert_allclose(res.attrs["palette_meanings"], palette_meanings * COT_SCALE + COT_OFFSET)


def _check_filehandler_area_def(file_handler, dsid, version="v2021"):
    """Check file hander area definition."""
    area_definition = file_handler.get_area_def(dsid)

    if version == "v2025":
        expected_crs = CRS(PROJ_V2025["gdal_projection"])
        correct_extent = (
            round(V2025_PERSPECTIVE_POINT_HEIGHT * float(PROJ_V2025["gdal_xgeo_up_left"]), 3),
            round(V2025_PERSPECTIVE_POINT_HEIGHT * float(PROJ_V2025["gdal_ygeo_low_right"]), 3),
            round(V2025_PERSPECTIVE_POINT_HEIGHT * float(PROJ_V2025["gdal_xgeo_low_right"]), 3),
            round(V2025_PERSPECTIVE_POINT_HEIGHT * float(PROJ_V2025["gdal_ygeo_up_left"]), 3))
    else:
        expected_crs = CRS(PROJ["gdal_projection"])
        correct_extent = (PROJ["gdal_xgeo_up_left"],
                          PROJ["gdal_ygeo_low_right"],
                          PROJ["gdal_xgeo_low_right"],
                          PROJ["gdal_ygeo_up_left"])

    assert area_definition.crs == expected_crs
    assert area_definition.area_extent == correct_extent


def test_get_cf_area_def(cf_projected_dataset):
    """Test get CF area definition."""
    reader = NcNWCSAF.__new__(NcNWCSAF)
    reader.nc = cf_projected_dataset

    area = reader._get_cf_area_def(reader.nc["ctth_tempe"])

    assert area.shape == (668, 593)

    np.testing.assert_allclose(
        area.area_extent,
        (
            -1060122.0,
            -1332566.0,
            1309878.0,
            1337434.0,
        ),
    )

    cf = area.crs.to_cf()

    assert cf["grid_mapping_name"] == "lambert_conformal_conic"
    assert cf["longitude_of_central_meridian"] == 15.0
    assert cf["latitude_of_projection_origin"] == 63.3
    np.testing.assert_allclose(cf["standard_parallel"], [63.3, 63.3])

    assert area.crs.ellipsoid.semi_major_metre == pytest.approx(6378137.0)


def test_get_area_def_uses_cf_projection(cf_projected_dataset):
    """Test get area definition uses CF projection."""
    reader = NcNWCSAF.__new__(NcNWCSAF)
    reader.nc = cf_projected_dataset
    reader.pps = False

    cf_area = object()

    with (
        patch.object(reader, "_get_cf_area_def", return_value=cf_area) as mocked_cf,
        patch.object(reader, "_get_projection") as mocked_gdal,
    ):
        result = reader.get_area_def({"name": "ctth_tempe"})

    assert result is cf_area
    mocked_cf.assert_called_once()
    mocked_gdal.assert_not_called()


def test_get_area_def_without_grid_mapping_uses_existing_projection():
    """Test get area definition without grid-mapping uses existing projection."""
    reader = NcNWCSAF.__new__(NcNWCSAF)
    reader.nc = xr.Dataset(
        {
            "ctth_tempe": xr.DataArray(
                np.zeros((2, 3)),
                dims=("y", "x"),
            )
        }
    )
    reader.pps = False

    crs = CRS.from_epsg(4326)
    area_extent = (-10.0, -20.0, 10.0, 20.0)

    with (
        patch.object(reader, "_get_projection",
                     return_value=(crs, area_extent),
                     ) as mocked_projection,
            patch.object(
                reader,
                "_ensure_crs_extents_in_meters",
                return_value=(crs, area_extent),
            ) as mocked_ensure,
    ):
        area = reader.get_area_def({"name": "ctth_tempe"})

    mocked_projection.assert_called_once()
    mocked_ensure.assert_called_once_with(crs, area_extent)

    assert area.shape == (2, 3)
    assert area.area_extent == area_extent

    with (
        patch.object(reader, "_get_cf_area_def") as mocked_cf,
        patch.object(
            reader,
            "_get_projection",
            return_value=(crs, area_extent),
        ) as mocked_projection,
        patch.object(
            reader,
            "_ensure_crs_extents_in_meters",
            return_value=(crs, area_extent),
        ),
    ):
        reader.get_area_def({"name": "ctth_tempe"})

    mocked_cf.assert_not_called()
    mocked_projection.assert_called_once()


def test_get_lonlat_from_cf_projection(cf_projected_dataset):
    """Test get the lo/lat coordinates from CF projection info."""
    reader = NcNWCSAF.__new__(NcNWCSAF)
    reader.nc = cf_projected_dataset
    reader.pps = False
    reader.cache = {}
    reader._unzipped = None

    lon = reader.get_dataset({"name": "lon"}, {})
    lat = reader.get_dataset({"name": "lat"}, {})

    assert lon.shape == (668, 593)
    assert lat.shape == (668, 593)

    assert lon.dims == ("y", "x")
    assert lat.dims == ("y", "x")

    assert lon.attrs["standard_name"] == "longitude"
    assert lat.attrs["standard_name"] == "latitude"


def test_lonlat_uses_reduced_geolocation_when_available():
    """Test lon/lat uses reduced geolocation when available."""
    reader = NcNWCSAF.__new__(NcNWCSAF)

    reader.nc = xr.Dataset(
        {
            "nx_reduced": ("nx_reduced", [0, 2]),
            "ny_reduced": ("ny_reduced", [0, 2]),
            "lon_reduced": (
                ("ny_reduced", "nx_reduced"),
                np.zeros((2, 2)),
            ),
            "lat_reduced": (
                ("ny_reduced", "nx_reduced"),
                np.zeros((2, 2)),
            ),
        }
    )

    reader.pps = False
    reader.cache = {}
    reader._unzipped = None

    reader.upsample_geolocation = Mock(return_value=("lon", "lat"))

    result = reader.get_dataset({"name": "lon"}, {})

    assert result == "lon"
    reader.upsample_geolocation.assert_called_once()


@pytest.mark.parametrize(
    ("dim_names", "coord_names"),
    [
        (("ny", "nx"), ("ny", "nx")),
        (("ny", "nx"), ("y", "x")),
        (("y", "x"), ("y", "x")),
    ],
    ids=["native", "projected", "already_normalized"],
)
def test_normalize_xy_dimensions(dim_names, coord_names):
    """Normalize spatial dimensions while preserving data and coordinates."""
    y_dim, x_dim = dim_names
    y_coord, x_coord = coord_names
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    x = [1000.0, 2000.0, 3000.0]
    y = [5000.0, 4000.0]

    nc = xr.Dataset(
        {"image": (dim_names, data.copy(), {"units": "1"})},
        coords={
            x_coord: (x_dim, x, {"axis": "X"}),
            y_coord: (y_dim, y, {"axis": "Y"}),
        },
        attrs={"source": "test"},
    )
    expected = xr.Dataset(
        {"image": (("y", "x"), data, {"units": "1"})},
        coords={
            "x": ("x", x, {"axis": "X"}),
            "y": ("y", y, {"axis": "Y"}),
        },
        attrs={"source": "test"},
    )

    result = NcNWCSAF._normalize_xy_dimensions(nc)

    xr.testing.assert_identical(result, expected)
    assert set(result.indexes) == {"x", "y"}
