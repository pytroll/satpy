"""The metimage_l1b_nc reader tests package.

This version tests the readers for METimage.

"""


import datetime
import shutil

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from netCDF4 import Dataset

from satpy.readers.core.metimage import (
    MEAN_EARTH_RADIUS,
    ROWS_PER_SCAN,
    SCAN_ALT_TIE_POINTS,
    TIE_POINTS_FACTOR,
)
from satpy.readers.metimage_l1b_nc import METimageL1BNCFileHandler

NUM_SCANS = 25
NUM_TIE_POINTS_ACT = 10
NUM_LINES = NUM_SCANS * ROWS_PER_SCAN
NUM_PIXELS = (NUM_TIE_POINTS_ACT - 1) * TIE_POINTS_FACTOR
NUM_TIE_POINTS_ALT = NUM_SCANS * SCAN_ALT_TIE_POINTS

COUNTS_FILL = np.uint16(8191)
COUNTS_SCALE = np.float32(0.00235)
COUNTS_OFFSET = np.float32(0.105)
DELTA_FILL = np.float32(-9999.0)
EARTH_SUN_DISTANCE_RATIO = 1.25


def _counts_raw():
    """Digital numbers stored in the file's scaled-integer channel."""
    raw = (np.arange(NUM_LINES * NUM_PIXELS) * 7 % 4096).astype(np.uint16)
    raw = raw.reshape(NUM_LINES, NUM_PIXELS)
    raw[3, ::5] = COUNTS_FILL
    return raw


def _add_counts_variable(measurement):
    """Add a channel stored as scaled integers with a fill value, like the real products."""
    counts = measurement.createVariable("vii_3740", np.uint16,
                                        dimensions=("num_lines", "num_pixels"),
                                        fill_value=COUNTS_FILL,
                                        chunksizes=(1, NUM_PIXELS))
    counts.scale_factor = COUNTS_SCALE
    counts.add_offset = COUNTS_OFFSET
    counts.valid_min = np.uint16(0)
    counts.valid_max = np.uint16(8189)
    counts.set_auto_maskandscale(False)
    counts[:] = _counts_raw()


def _create_l1b_file(path, with_tie_points=True, unlimited=False,
                     solar_irradiance_name="band_averaged_solar_irradiance"):
    """Write a small METimage L1B file with realistic dimensions and on-disk chunking.

    With ``unlimited``, the row dimensions are unlimited, as in the real files.

    """
    with Dataset(path, "w") as nc:
        nc.sensing_start_time_utc = "20170920173040.888"
        nc.sensing_end_time_utc = "20170920174117.555"
        nc.spacecraft = "SGA1"
        nc.instrument = "VII"

        satellite = nc.createGroup("status").createGroup("satellite")
        satellite.createVariable("earth_sun_distance_ratio",
                                 np.float64, dimensions=())[:] = EARTH_SUN_DISTANCE_RATIO

        data = nc.createGroup("data")
        data.createDimension("num_chan_solar", 11)
        data.createDimension("num_chan_thermal", 9)
        data.createDimension("num_pixels", NUM_PIXELS)
        data.createDimension("num_lines", None if unlimited else NUM_LINES)

        calibration = data.createGroup("calibration_data")
        for name, dim, size in (("bt_conversion_a", "num_chan_thermal", 9),
                                ("bt_conversion_b", "num_chan_thermal", 9),
                                ("channel_cw_thermal", "num_chan_thermal", 9),
                                (solar_irradiance_name, "num_chan_solar", 11)):
            var = calibration.createVariable(name, np.float32, dimensions=(dim,))
            var[:] = np.arange(1, size + 1)

        quality = nc.createGroup("quality")
        quality.createDimension("gap_items", 2)
        for name in ("duration_of_product", "duration_of_data_present",
                     "duration_of_data_missing", "duration_of_data_degraded"):
            quality.createVariable(name, np.double, dimensions=())[:] = 1.0
        for name in ("gap_start_time_utc", "gap_end_time_utc"):
            quality.createVariable(name, np.double, dimensions=("gap_items",))[:] = [0.0, 0.0]

        measurement = data.createGroup("measurement_data")
        # The real files store one full row of pixels per on-disk chunk.
        radiance = measurement.createVariable("vii_668", np.float32,
                                              dimensions=("num_lines", "num_pixels"),
                                              chunksizes=(1, NUM_PIXELS))
        radiance[:] = np.arange(NUM_LINES * NUM_PIXELS).reshape(NUM_LINES, NUM_PIXELS)
        _add_counts_variable(measurement)
        delta_lat = measurement.createVariable("delta_lat_N_dem", np.float32,
                                               dimensions=("num_lines", "num_pixels"),
                                               chunksizes=(1, NUM_PIXELS),
                                               fill_value=DELTA_FILL)
        delta_lat[:] = 1.0
        delta_lon = measurement.createVariable("delta_lon_E_dem", np.float32,
                                               dimensions=("num_lines", "num_pixels"),
                                               chunksizes=(1, NUM_PIXELS),
                                               fill_value=DELTA_FILL)
        delta_lon[:] = 2.0

        if not with_tie_points:
            return

        measurement.createDimension("num_tie_points_act", NUM_TIE_POINTS_ACT)
        measurement.createDimension("num_tie_points_alt", None if unlimited else NUM_TIE_POINTS_ALT)
        tie_shape = (NUM_TIE_POINTS_ALT, NUM_TIE_POINTS_ACT)
        tie_dims = ("num_tie_points_alt", "num_tie_points_act")
        lon = measurement.createVariable("longitude", np.float32, dimensions=tie_dims,
                                         chunksizes=(1, NUM_TIE_POINTS_ACT))
        lon[:] = np.linspace(-10.0, 10.0, np.prod(tie_shape)).reshape(tie_shape)
        lat = measurement.createVariable("latitude", np.float32, dimensions=tie_dims,
                                         chunksizes=(1, NUM_TIE_POINTS_ACT))
        lat[:] = np.linspace(40.0, 60.0, np.prod(tie_shape)).reshape(tie_shape)
        # Not used by the reader (yet), but part of the real product.
        sza = measurement.createVariable("solar_zenith", np.float32, dimensions=tie_dims,
                                         chunksizes=(1, NUM_TIE_POINTS_ACT))
        sza[:] = 25.0


def _make_handler(path):
    return METimageL1BNCFileHandler(
        filename=str(path),
        filename_info={
            "creation_time": datetime.datetime(2017, 9, 22, 22, 40, 10),
            "sensing_start_time": datetime.datetime(2017, 9, 20, 12, 30, 30),
            "sensing_end_time": datetime.datetime(2017, 9, 20, 18, 30, 50),
        },
        filetype_info={"cached_longitude": "data/measurement_data/longitude",
                       "cached_latitude": "data/measurement_data/latitude"},
    )


def _make_variable():
    """Create a dataset of ones with the shape and dims the reader produces."""
    return xr.DataArray(
        dims=("num_lines", "num_pixels"),
        name="test_name",
        attrs={
            "key_1": "value_1",
            "key_2": "value_2"
        },
        data=da.ones((NUM_LINES, NUM_PIXELS), chunks=(ROWS_PER_SCAN, NUM_PIXELS), dtype=np.float32)
    )


# NOTE:
# The tests below use the following fixtures, defined in this module:
#   metimage_l1b_file - path to a small but structurally realistic L1B netCDF file
#   reader - a METimageL1BNCFileHandler for that file


@pytest.fixture
def metimage_l1b_file(tmp_path):
    """Create a small METimage L1B file."""
    path = tmp_path / "metimage_l1b.nc"
    _create_l1b_file(path)
    return path


@pytest.fixture
def reader(metimage_l1b_file):
    """Create a file handler for a small METimage L1B file."""
    return _make_handler(metimage_l1b_file)


def test_calibrate_bt():
    """Test the brightness temperature calibration function."""
    radiance = np.array([[1.0, 2.0, 5.0], [7.0, 10.0, 20.0]])

    bt = METimageL1BNCFileHandler._calibrate_bt(radiance, 13.0, 3.0, 100.0)

    expected_bt = np.array([[675.04993213, 753.10301462, 894.93149648],
                            [963.20401882, 1048.95086402, 1270.95546218]])
    np.testing.assert_allclose(bt, expected_bt)


def test_calibrate_unnorm_refl():
    """Test the unnormalized reflectance calibration function."""
    radiance = np.array([[1.0, 2.0, 5.0], [7.0, 10.0, 20.0]])
    earth_sun_distance = 1.25

    refl = METimageL1BNCFileHandler._calibrate_refl(radiance, 2.0, earth_sun_distance)

    expected_refl = np.array([[157.07963268, 314.15926536, 785.3981634],
                              [1099.55742876, 1570.79632679, 3141.59265359]])
    np.testing.assert_allclose(refl, expected_refl * earth_sun_distance ** 2)


def test_perform_orthorectification_lat(reader):
    """Test that the latitude orthorectification offsets the variable by the delta in degrees."""
    variable = _make_variable()

    orthorect_variable = reader._perform_orthorectification(variable, "data/measurement_data/delta_lat_N_dem")

    expected_values = (np.degrees(np.ones((NUM_LINES, NUM_PIXELS)) / MEAN_EARTH_RADIUS)
                       + np.ones((NUM_LINES, NUM_PIXELS)))
    np.testing.assert_allclose(orthorect_variable.values, expected_values)


def test_perform_orthorectification_lon(reader):
    """Test that the longitude orthorectification offsets the variable by the delta in degrees."""
    variable = _make_variable()

    orthorect_variable = reader._perform_orthorectification(variable, "data/measurement_data/delta_lon_E_dem")

    expected_values = (np.degrees(np.ones((NUM_LINES, NUM_PIXELS))*2 /
                                  (MEAN_EARTH_RADIUS*np.cos(np.radians(reader.latitude))))
                       + np.ones((NUM_LINES, NUM_PIXELS)))
    np.testing.assert_allclose(orthorect_variable.values, expected_values)


def test_perform_orthorectification_partially_invalid(metimage_l1b_file, tmp_path):
    """Test that the pixels with invalid delta data are left uncorrected."""
    mod_filepath = tmp_path / "metimage_l1b_modified.nc"
    shutil.copy2(metimage_l1b_file, mod_filepath)
    # swap a row with invalid numbers
    with Dataset(mod_filepath, "a") as nc:
        var = nc["data/measurement_data"]["delta_lat_N_dem"]
        var[0, :] = np.ma.masked

    reader = _make_handler(mod_filepath)

    orthorect_variable = reader._perform_orthorectification(_make_variable(), "data/measurement_data/delta_lat_N_dem")

    np.testing.assert_allclose(orthorect_variable[0], 1.0)  # row 0 should be unchanged
    np.testing.assert_allclose(orthorect_variable[1:],
                               np.degrees(1.0 / MEAN_EARTH_RADIUS) + 1.0)  # all others corrected


def test_radiance_calibration_returns_input(reader):
    """Test that the radiance calibration returns a copy of the variable."""
    variable = _make_variable()

    return_variable = reader._perform_calibration(variable, {"calibration": "radiance"})
    assert return_variable.dtype == np.float32
    assert return_variable.attrs == variable.attrs
    xr.testing.assert_equal(return_variable, variable)


def test_invalid_calibration_raises(reader):
    """Test that an unknown calibration raises a ValueError."""
    variable = _make_variable()

    with pytest.raises(ValueError, match="Unknown calibration invalid for dataset test"):
        reader._perform_calibration(variable, {"calibration": "invalid", "name": "test"})


def test_brightness_temperature_calibration(reader):
    """Test that the brightness temperature calibration uses the file coefficients."""
    variable = _make_variable()

    calibrated_variable = reader._perform_calibration(variable,
                                                      {"calibration": "brightness_temperature",
                                                       "chan_thermal_index": 3})

    expected_values = np.full((NUM_LINES, NUM_PIXELS), 1237.52069907)
    assert calibrated_variable.dtype == np.float32
    assert calibrated_variable.attrs == variable.attrs
    np.testing.assert_allclose(calibrated_variable.values, expected_values)


def test_unnorm_reflectance_calibration(reader):
    """Test that reflectance calibration uses the file coefficients and distance ratio."""
    variable = _make_variable()

    calibrated_variable = reader._perform_calibration(variable,
                                                      {"calibration": "unnormalized_reflectance",
                                                       "wavelength": [0.658, 0.668, 0.678],
                                                       "chan_solar_index": 2})

    expected_values = np.full((NUM_LINES, NUM_PIXELS), 104.71975512 * EARTH_SUN_DISTANCE_RATIO ** 2)
    assert calibrated_variable.dtype == np.float32
    assert calibrated_variable.attrs == variable.attrs
    np.testing.assert_allclose(calibrated_variable.values, expected_values)


def test_counts_calibration_returns_stored_integers(reader):
    """Test that the counts calibration recovers the on-disk digital numbers, fill pixels included."""
    variable = reader["data/measurement_data/vii_3740"]

    calibrated_variable = reader._perform_calibration(variable, {"calibration": "counts"})

    assert calibrated_variable.dtype == np.uint16
    np.testing.assert_array_equal(calibrated_variable.values, _counts_raw())
    assert (calibrated_variable.values[3, ::5] == COUNTS_FILL).all()
    assert calibrated_variable.attrs["_FillValue"] == COUNTS_FILL
    assert type(calibrated_variable.attrs["_FillValue"]) is int


@pytest.mark.parametrize(("calibration", "keeps_valid_range"),
                         [("counts", True), ("radiance", False), ("brightness_temperature", False)])
def test_valid_range_is_only_kept_for_counts(reader, calibration, keeps_valid_range):
    """Test that the packed valid range is kept for counts and dropped for calibrated values."""
    dataset_info = {"name": "vii_3740", "file_key": "data/measurement_data/vii_3740",
                    "calibration": calibration, "chan_thermal_index": 0}

    variable = reader.get_dataset(None, dataset_info)

    assert ("valid_min" in variable.attrs) is keeps_valid_range
    assert ("valid_max" in variable.attrs) is keeps_valid_range
    if keeps_valid_range:
        assert (variable.attrs["valid_min"], variable.attrs["valid_max"]) == (0, 8189)


def test_capitalized_solar_irradiance_fallback(tmp_path):
    """Test that pre-launch test files with a capital-B solar irradiance name still load."""
    path = tmp_path / "metimage_l1b_cap_b.nc"
    _create_l1b_file(path, solar_irradiance_name="Band_averaged_solar_irradiance")

    handler = _make_handler(path)

    np.testing.assert_array_equal(handler.integrated_solar_irradiance,
                                  np.arange(1, 12, dtype=np.float32))


# Row chunks the reader is expected to produce for the test file (600 rows of 72 float32 pixels,
# 24 rows per scan) at a few dask "array.chunk-size" settings. The test file is small, so small
# chunk sizes are needed to get more than one chunk out of it. # The 24KiB case is included
# because its tie point chunking does not line up with whole scans after interpolation.
CHUNK_CASES = [
    ("16KiB", (48,) * 12 + (24,)),
    ("24KiB", (72,) * 8 + (24,)),
    ("64KiB", (216, 216, 168)),
]

# Dataset information as the YAML reader builds it from metimage_l1b_nc.yaml. These cover the
# three ways a dataset reaches the user: read straight from the file, served from the cached
# interpolated geolocation, and interpolated from tie points on the fly.
DATASET_INFOS = [
    {"name": "vii_668", "file_key": "data/measurement_data/vii_668",
     "calibration": "radiance", "chan_solar_index": 2},
    {"name": "lon_pixels", "file_key": "cached_longitude", "standard_name": "longitude"},
    {"name": "lat_pixels", "file_key": "cached_latitude", "standard_name": "latitude"},
    {"name": "solar_zenith_angle", "file_key": "data/measurement_data/solar_zenith",
     "standard_name": "solar_zenith_angle", "interpolate": True},
]


@pytest.mark.parametrize("unlimited", [False, True], ids=["fixed", "unlimited"])
@pytest.mark.parametrize(("chunk_size", "expected_row_chunks"), CHUNK_CASES)
@pytest.mark.parametrize("dataset_info", DATASET_INFOS, ids=lambda info: info["name"])
def test_datasets_are_chunked_by_whole_scans(tmp_path, dataset_info, chunk_size, expected_row_chunks, unlimited):
    """Test that every dataset keeps whole rows of pixels and is chunked in whole scans."""
    path = tmp_path / "metimage_l1b.nc"
    _create_l1b_file(path, unlimited=unlimited)
    with dask.config.set({"array.chunk-size": chunk_size}):
        handler = _make_handler(path)
        variable = handler.get_dataset(None, dataset_info)

    assert variable.chunks == (expected_row_chunks, (NUM_PIXELS,))


@pytest.mark.parametrize("unlimited", [False, True], ids=["fixed", "unlimited"])
def test_dim_sizes_are_found_without_walking_the_file(tmp_path, unlimited):
    """Test that the dimension sizes are looked up in the parent groups of the variables without walking the file."""
    path = tmp_path / "metimage_l1b.nc"
    _create_l1b_file(path, unlimited=unlimited)

    handler = _make_handler(path)

    assert handler.file_content._file_keys is None
    assert handler._collect_dim_sizes() == {
        "num_lines": NUM_LINES,
        "num_pixels": NUM_PIXELS,
        "num_tie_points_alt": NUM_TIE_POINTS_ALT,
        "num_tie_points_act": NUM_TIE_POINTS_ACT,
    }


def test_file_without_tie_points_is_still_chunked(tmp_path):
    """Test that a file without tie point dimensions still chunks its pixel variables."""
    path = tmp_path / "metimage_l1b_no_tie_points.nc"
    _create_l1b_file(path, with_tie_points=False)

    with dask.config.set({"array.chunk-size": "64KiB"}):
        handler = _make_handler(path)
        variable = handler.get_dataset(None, DATASET_INFOS[0])

    assert handler.longitude is None
    assert handler.latitude is None
    assert variable.chunks == ((216, 216, 168), (NUM_PIXELS,))
