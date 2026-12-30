"""Tests for the SGLI L1B backend."""

import datetime as dt
import sys

import dask
import h5py
import numpy as np
import pytest

from satpy import Scene
from satpy.readers.sgli_l1b import HDF5SGLI
from satpy.tests.utils import RANDOM_GEN

START_TIME = dt.datetime.now()
END_TIME = START_TIME + dt.timedelta(minutes=5)
FULL_KM_ARRAY = np.arange(1955 * 1250, dtype=np.uint16).reshape((1955, 1250))
MASK = 16383
LON_LAT_ARRAY = np.arange(197 * 126, dtype=np.float32).reshape((197, 126))
AZI_ARRAY = RANDOM_GEN.integers(-180 * 100, 180 * 100, size=(197, 126), dtype=np.int16)
ZEN_ARRAY = RANDOM_GEN.integers(0, 180 * 100, size=(197, 126), dtype=np.int16)


@pytest.fixture(scope="module")
def sgli_vn_file(tmp_path_factory):
    """Create a stub VN file."""
    filename = tmp_path_factory.mktemp("data") / "test_vn_file.h5"
    with h5py.File(filename, "w") as h5f:
        global_attributes = h5f.create_group("Global_attributes")
        global_attributes.attrs["Scene_start_time"] = np.array([START_TIME.strftime("%Y%m%d %H:%M:%S.%f")[:-3]],
                                                               dtype="|S21")
        global_attributes.attrs["Scene_end_time"] = np.array([END_TIME.strftime("%Y%m%d %H:%M:%S.%f")[:-3]],
                                                             dtype="|S21")

        image_data = h5f.create_group("Image_data")
        image_data.attrs["Number_of_lines"] = np.array([1955], dtype=np.int32)
        image_data.attrs["Number_of_pixels"] = np.array([1250], dtype=np.int32)

        vn01 = image_data.create_dataset("Lt_VN01", data=FULL_KM_ARRAY, chunks=(116, 157))
        vn01.attrs["Slope_reflectance"] = np.array([5e-05], dtype=np.float32)
        vn01.attrs["Offset_reflectance"] = np.array([-0.05], dtype=np.float32)
        vn01.attrs["Slope"] = np.array([0.02], dtype=np.float32)
        vn01.attrs["Offset"] = np.array([-25], dtype=np.float32)
        vn01.attrs["Mask"] = np.array([16383], dtype=np.uint16)
        vn01.attrs["Bit00(LSB)-13"] = np.array([b"Digital Number\n16383 : Missing value\n16382 : Saturation value"],
                                               dtype="|S61")

        add_downsampled_geometry_data(h5f)

    return filename

@pytest.fixture(scope="module")
def sgli_ir_file(tmp_path_factory):
    """Create a stub IR file."""
    filename = tmp_path_factory.mktemp("data") / "GC1SG1_202609280125Q06101_1BSG_IRSNL_2014.h5"
    with h5py.File(filename, "w") as h5f:
        global_attributes = h5f.create_group("Global_attributes")
        global_attributes.attrs["Scene_start_time"] = np.array([START_TIME.strftime("%Y%m%d %H:%M:%S.%f")[:-3]],
                                                               dtype="|S21")
        global_attributes.attrs["Scene_end_time"] = np.array([END_TIME.strftime("%Y%m%d %H:%M:%S.%f")[:-3]],
                                                             dtype="|S21")

        image_data = h5f.create_group("Image_data")
        image_data.attrs["Number_of_lines"] = np.array([1854], dtype=np.int32)
        image_data.attrs["Number_of_pixels"] = np.array([1250], dtype=np.int32)

        sw01 = image_data.create_dataset("Lt_SW01", data=FULL_KM_ARRAY, chunks=(116, 157))
        sw01.attrs["Slope_reflectance"] = np.array([5e-05], dtype=np.float32)
        sw01.attrs["Offset_reflectance"] = np.array([0.0], dtype=np.float32)
        sw01.attrs["Slope"] = np.array([0.02], dtype=np.float32)
        sw01.attrs["Offset"] = np.array([-25], dtype=np.float32)
        sw01.attrs["Mask"] = np.array([16383], dtype=np.uint16)
        sw01.attrs["Bit00(LSB)-13"] = np.array([b"Digital Number\n16383 : Missing value\n16382 : Saturation value"],
                                               dtype="|S61")

        for name, slope in (("Lt_TI01", 0.0012), ("Lt_TI02", 0.0011)):
            band = image_data.create_dataset(name, data=FULL_KM_ARRAY[:1854], chunks=(116, 157))
            band.attrs["Slope"] = np.array([slope], dtype=np.float32)
            band.attrs["Offset"] = np.array([-1.65], dtype=np.float32)
            band.attrs["Mask"] = np.array([16383], dtype=np.uint16)
            band.attrs["Bit00(LSB)-13"] = sw01.attrs["Bit00(LSB)-13"]
            band.attrs["Center_wavelength"] = np.array([12000], dtype=np.float32)

        add_downsampled_geometry_data(h5f)

    return filename

@pytest.fixture(scope="module")
def sgli_pol_file(tmp_path_factory):
    """Create a POL stub file."""
    filename = tmp_path_factory.mktemp("data") / "test_pol_file.h5"
    with h5py.File(filename, "w") as h5f:
        global_attributes = h5f.create_group("Global_attributes")
        global_attributes.attrs["Scene_start_time"] = np.array([START_TIME.strftime("%Y%m%d %H:%M:%S.%f")[:-3]],
                                                               dtype="|S21")
        global_attributes.attrs["Scene_end_time"] = np.array([END_TIME.strftime("%Y%m%d %H:%M:%S.%f")[:-3]],
                                                             dtype="|S21")

        image_data = h5f.create_group("Image_data")
        image_data.attrs["Number_of_lines"] = np.array([1854], dtype=np.int32)
        image_data.attrs["Number_of_pixels"] = np.array([1250], dtype=np.int32)

        p1_0 = image_data.create_dataset("Lt_P1_0", data=FULL_KM_ARRAY, chunks=(116, 157))
        p1_0.attrs["Slope_reflectance"] = np.array([5e-05], dtype=np.float32)
        p1_0.attrs["Offset_reflectance"] = np.array([0.0], dtype=np.float32)
        p1_0.attrs["Slope"] = np.array([0.02], dtype=np.float32)
        p1_0.attrs["Offset"] = np.array([-25], dtype=np.float32)
        p1_0.attrs["Mask"] = np.array([16383], dtype=np.uint16)
        p1_0.attrs["Bit00(LSB)-13"] = np.array([b"Digital Number\n16383 : Missing value\n16382 : Saturation value"],
                                               dtype="|S61")


        p1_m60 = image_data.create_dataset("Lt_P1_m60", data=FULL_KM_ARRAY, chunks=(116, 157))
        p1_m60.attrs["Slope_reflectance"] = np.array([5e-05], dtype=np.float32)
        p1_m60.attrs["Offset_reflectance"] = np.array([-60.0], dtype=np.float32)
        p1_m60.attrs["Slope"] = np.array([0.0012], dtype=np.float32)
        p1_m60.attrs["Offset"] = np.array([-1.65], dtype=np.float32)
        p1_m60.attrs["Mask"] = np.array([16383], dtype=np.uint16)
        p1_m60.attrs["Bit00(LSB)-13"] = np.array([b"Digital Number\n16383 : Missing value\n16382 : Saturation value"],
                                               dtype="|S61")

        p1_60 = image_data.create_dataset("Lt_P1_60", data=FULL_KM_ARRAY, chunks=(116, 157))
        p1_60.attrs["Slope_reflectance"] = np.array([5e-05], dtype=np.float32)
        p1_60.attrs["Offset_reflectance"] = np.array([60.0], dtype=np.float32)
        p1_60.attrs["Slope"] = np.array([0.0012], dtype=np.float32)
        p1_60.attrs["Offset"] = np.array([-1.65], dtype=np.float32)
        p1_60.attrs["Mask"] = np.array([16383], dtype=np.uint16)
        p1_60.attrs["Bit00(LSB)-13"] = np.array([b"Digital Number\n16383 : Missing value\n16382 : Saturation value"],
                                               dtype="|S61")

        geometry_data = h5f.create_group("Geometry_data")
        longitude = geometry_data.create_dataset("Longitude", data=FULL_KM_ARRAY.astype(np.float32), chunks=(47, 63))
        longitude.attrs["Resampling_interval"] = np.array([1], dtype=np.int32)
        latitude = geometry_data.create_dataset("Latitude", data=FULL_KM_ARRAY.astype(np.float32), chunks=(47, 63))
        latitude.attrs["Resampling_interval"] = np.array([1], dtype=np.int32)

        return filename

def add_downsampled_geometry_data(h5f):
    """Add downsampled geometry data to an h5py file instance."""
    geometry_data = h5f.create_group("Geometry_data")
    longitude = geometry_data.create_dataset("Longitude", data=LON_LAT_ARRAY, chunks=(47, 63))
    longitude.attrs["Resampling_interval"] = np.array([10], dtype=np.int32)
    latitude = geometry_data.create_dataset("Latitude", data=LON_LAT_ARRAY, chunks=(47, 63))
    latitude.attrs["Resampling_interval"] = np.array([10], dtype=np.int32)

    angles_slope = np.array([0.01], dtype=np.float32)
    angles_offset = np.array([0], dtype=np.float32)

    azimuth = geometry_data.create_dataset("Sensor_azimuth", data=AZI_ARRAY, chunks=(47, 63))
    azimuth.attrs["Resampling_interval"] = np.array([10], dtype=np.int32)
    azimuth.attrs["Slope"] = angles_slope
    azimuth.attrs["Offset"] = angles_offset
    zenith = geometry_data.create_dataset("Sensor_zenith", data=ZEN_ARRAY, chunks=(47, 63))
    zenith.attrs["Resampling_interval"] = np.array([10], dtype=np.int32)
    zenith.attrs["Slope"] = angles_slope
    zenith.attrs["Offset"] = angles_offset

    sazimuth = geometry_data.create_dataset("Solar_azimuth", data=AZI_ARRAY, chunks=(47, 63))
    sazimuth.attrs["Resampling_interval"] = np.array([10], dtype=np.int32)
    sazimuth.attrs["Slope"] = angles_slope
    sazimuth.attrs["Offset"] = angles_offset
    szenith = geometry_data.create_dataset("Solar_zenith", data=ZEN_ARRAY, chunks=(47, 63))
    szenith.attrs["Resampling_interval"] = np.array([10], dtype=np.int32)
    szenith.attrs["Slope"] = angles_slope
    szenith.attrs["Offset"] = angles_offset


def test_start_time(sgli_vn_file):
    """Test that the start time is extracted."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    microseconds = START_TIME.microsecond % 1000
    assert handler.start_time == START_TIME - dt.timedelta(microseconds=microseconds)


def test_end_time(sgli_vn_file):
    """Test that the end time is extracted."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    microseconds = END_TIME.microsecond % 1000
    assert handler.end_time == END_TIME - dt.timedelta(microseconds=microseconds)

def test_get_dataset_counts(sgli_vn_file):
    """Test that counts can be extracted from a file."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="VN1", resolution=1000, polarization=None, calibration="counts")
    res = handler.get_dataset(did, {"file_key": "Image_data/Lt_VN01", "units": "",
                                    "standard_name": ""})
    assert np.allclose(res, FULL_KM_ARRAY & MASK)
    assert res.dtype == np.uint16
    assert res.attrs["platform_name"] == "GCOM-C1"
    assert res.attrs["sensor"] == "sgli"

def test_get_dataset_for_unknown_channel(sgli_vn_file):
    """Test that counts can be extracted from a file."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="VIN", resolution=1000, polarization=None, calibration="counts")
    with pytest.raises(KeyError):
        handler.get_dataset(did, {"file_key": "Image_data/Lt_VIN01", "units": "",
                                        "standard_name": ""})

def test_get_vn_dataset_reflectances(sgli_vn_file):
    """Test that the vn datasets can be calibrated to reflectances."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="VN1", resolution=1000, polarization=None, calibration="unnormalized_reflectance")
    res = handler.get_dataset(did, {"file_key": "Image_data/Lt_VN01", "units": "%",
                                    "standard_name": ""})
    assert np.allclose(res[0, :] / 100, FULL_KM_ARRAY[0, :] * 5e-5 - 0.05)
    assert res.dtype == np.float32
    assert res.dims == ("y", "x")
    assert res.attrs["units"] == "%"

def test_get_vn_dataset_radiance(sgli_vn_file):
    """Test that datasets can be calibrated to radiance."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="VN1", resolution=1000, polarization=None, calibration="radiance")
    res = handler.get_dataset(did, {"file_key": "Image_data/Lt_VN01", "units": "W m-2 um-1 sr-1",
                                    "standard_name": "toa_outgoing_radiance_per_unit_wavelength"})
    assert np.allclose(res[0, :], FULL_KM_ARRAY[0, :] * np.float32(0.02) - 25)
    assert res.dtype == np.float32
    assert res.attrs["units"] == "W m-2 um-1 sr-1"
    assert res.attrs["standard_name"] == "toa_outgoing_radiance_per_unit_wavelength"

def test_channel_is_masked(sgli_vn_file):
    """Test that channels are masked for no-data."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="VN1", resolution=1000, polarization=None, calibration="counts")
    res = handler.get_dataset(did, {"file_key": "Image_data/Lt_VN01", "units": "",
                                    "standard_name": ""})
    assert res.max() == MASK

def test_missing_values_are_masked(sgli_vn_file):
    """Check that missing values are masked."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="VN1", resolution=1000, polarization=None, calibration="radiance")
    res = handler.get_dataset(did, {"file_key": "Image_data/Lt_VN01", "units": "",
                                    "standard_name": ""})
    assert np.isnan(res).sum() == 149

def test_channel_is_chunked(sgli_vn_file):
    """Test that the channel data is chunked."""
    with dask.config.set({"array.chunk-size": "1MiB"}):
        handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
        did = dict(name="VN1", resolution=1000, polarization=None, calibration="counts")
        res = handler.get_dataset(did, {"file_key": "Image_data/Lt_VN01", "units": "",
                                    "standard_name": ""})
        assert res.chunks[0][0] > 116

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Python 3.10 or higher needed for geotiepoints")
def test_loading_lon_lat(sgli_vn_file):
    """Test that loading lons and lats works."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="longitude_v", resolution=1000, polarization=None)
    res = handler.get_dataset(did, {"file_key": "Geometry_data/Longitude", "units": "",
                                    "standard_name": ""})
    assert res.shape == (1955, 1250)
    assert res.chunks is not None
    assert res.dtype == np.float32
    assert res.dims == ("y", "x")

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Python 3.10 or higher needed for geotiepoints")
def test_loading_sensor_angles(sgli_vn_file):
    """Test loading the satellite angles."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="satellite_zenith_angle", resolution=1000, polarization=None)
    res = handler.get_dataset(did, {"file_key": "Geometry_data/Sensor_zenith", "units": "",
                                    "standard_name": ""})
    assert res.shape == (1955, 1250)
    assert res.chunks is not None
    assert res.dtype == np.float32
    assert res.min() >= 0

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Python 3.10 or higher needed for geotiepoints")
def test_loading_solar_angles(sgli_vn_file):
    """Test loading sun angles."""
    handler = HDF5SGLI(sgli_vn_file, {"resolution": "L"}, {})
    did = dict(name="solar_azimuth_angle", resolution=1000, polarization=None)
    res = handler.get_dataset(did, {"file_key": "Geometry_data/Sensor_zenith", "units": "",
                                    "standard_name": ""})
    assert res.shape == (1955, 1250)
    assert res.chunks is not None
    assert res.dtype == np.float32
    assert res.max() <= 180

def test_get_sw_dataset_reflectances(sgli_ir_file):
    """Test getting SW dataset reflectances."""
    handler = HDF5SGLI(sgli_ir_file, {"resolution": "L"}, {})
    did = dict(name="SW1", resolution=1000, polarization=None, calibration="unnormalized_reflectance")
    res = handler.get_dataset(did, {"file_key": "Image_data/Lt_SW01", "units": "",
                                    "standard_name": ""})
    assert np.allclose(res[0, :] / 100, FULL_KM_ARRAY[0, :] * 5e-5)
    assert res.dtype == np.float32

def test_get_ti_dataset_radiance(sgli_ir_file):
    """Load both thermal radiances by their public dataset names."""
    scene = Scene(reader="sgli_l1b", filenames=[str(sgli_ir_file)])
    scene.load(["T1", "T2"], resolution=1000, calibration="radiance")
    for name, slope in (("T1", 0.0012), ("T2", 0.0011)):
        res = scene[name]
        np.testing.assert_allclose(res[0, :], FULL_KM_ARRAY[0, :] * np.float32(slope) - np.float32(1.65))
        assert res.dtype == np.float32


def test_get_ti_dataset_bt(sgli_ir_file):
    """Test getting brightness temperatures for IR channels."""
    handler = HDF5SGLI(sgli_ir_file, {"resolution": "L"}, {})
    did = dict(name="T1", resolution=1000, polarization=None, calibration="brightness_temperature")
    with pytest.raises(NotImplementedError):
        _ = handler.get_dataset(did, {"file_key": "Image_data/Lt_TI01", "units": "K",
                                    "standard_name": "toa_brightness_temperature"})

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Python 3.10 or higher needed for geotiepoints")
def test_get_ti_lon_lats(sgli_ir_file):
    """Test getting the lons and lats for IR channels."""
    handler = HDF5SGLI(sgli_ir_file, {"resolution": "L"}, {})
    did = dict(name="longitude_ir", resolution=1000, polarization=None)
    res = handler.get_dataset(did, {"file_key": "Geometry_data/Longitude", "units": "",
                                    "standard_name": ""})
    assert res.shape == (1854, 1250)
    assert res.chunks is not None
    assert res.dtype == np.float32

@pytest.mark.parametrize("polarization", [0, -60, 60])
def test_get_polarized_dataset_reflectance(sgli_pol_file, polarization):
    """Test getting polarized reflectances."""
    handler = HDF5SGLI(sgli_pol_file, {"resolution": "L"}, {})
    did = dict(name="P1", resolution=1000, polarization=polarization, calibration="unnormalized_reflectance")
    res = handler.get_dataset(did, {"file_key": "Image_data/Lt_P1_{polarization}", "units": "%",
                                    "standard_name": "toa_bidirectional_reflectance"})
    assert res.dtype == np.float32
    expected = (FULL_KM_ARRAY[0, :] * np.float32(5e-5) + np.float32(polarization)) * 100
    np.testing.assert_allclose(res[0, :], expected)
    assert res.attrs["units"] == "%"
    assert res.attrs["standard_name"] == "toa_bidirectional_reflectance"

def test_get_polarized_longitudes(sgli_pol_file):
    """Test getting polarized reflectances."""
    handler = HDF5SGLI(sgli_pol_file, {"resolution": "L"}, {})
    did = dict(name="longitude", resolution=1000, polarization=0)
    res = handler.get_dataset(did, {"file_key": "Geometry_data/Longitude", "units": "",
                                    "standard_name": ""})
    assert res.dtype == np.float32
    expected = FULL_KM_ARRAY.astype(np.float32)
    np.testing.assert_allclose(res, expected)


def _write_irs_file(filename, shape, bands, tie_interval):
    with h5py.File(filename, "w") as h5f:
        attrs = h5f.create_group("Global_attributes").attrs
        attrs["Scene_start_time"] = np.bytes_("20260928 01:25:25.007")
        attrs["Scene_end_time"] = np.bytes_("20260928 01:29:04.995")
        images = h5f.create_group("Image_data")
        images.attrs["Number_of_lines"], images.attrs["Number_of_pixels"] = shape
        for name, counts, resolution in bands:
            band = images.create_dataset("Lt_" + name, data=counts)
            band.attrs["Spatial_resolution"] = [np.float32(resolution)]
            band.attrs["Mask"] = np.uint16(16383)
            band.attrs["Slope"] = np.float32(1)
            band.attrs["Offset"] = np.float32(0)
            band.attrs["Bit00(LSB)-13"] = np.bytes_("Digital Number\n16383 : Missing value\n16382 : Saturation value")
        geometry = h5f.create_group("Geometry_data")
        y, x = np.mgrid[0:shape[0]+tie_interval-1:tie_interval, 0:shape[1]+tie_interval-1:tie_interval]
        # Express both product grids in 250 m pixel coordinates.
        scale = 1 if "_IRSNQ_" in filename.name else 4
        y, x = y * scale + (scale - 1) / 2, x * scale + (scale - 1) / 2
        for name, values in [("Latitude", 20 + 0.01 * y), ("Longitude", -40 + 0.01 * x)]:
            coord = geometry.create_dataset(name, data=values.astype(np.float32))
            coord.attrs["Resampling_interval"] = tie_interval


@pytest.mark.parametrize("tie_interval", [1, 10])
def test_mixed_resolution_irs(tmp_path, tie_interval):
    """Load 250 m and 1 km bands with coordinates centered on their own pixels."""
    filename = tmp_path / "GC1SG1_202609280125Q06101_1BSG_IRSNQ_2014.h5"
    fine_shape, coarse_shape = (52, 80), (13, 20)
    fine = np.arange(np.prod(fine_shape), dtype=np.uint16).reshape(fine_shape)
    coarse = np.arange(np.prod(coarse_shape), dtype=np.uint16).reshape(coarse_shape)
    _write_irs_file(filename, fine_shape, [("SW03", fine, 250), ("SW04", coarse, 1000)], tie_interval)

    scene = Scene(filenames=[str(filename)], reader="sgli_l1b")
    scene.load(["SW3", "SW4"], calibration="radiance")
    for name, counts, scale in [("SW3", fine, 1), ("SW4", coarse, 4)]:
        band = scene[name]
        np.testing.assert_array_equal(band, counts)
        area = band.attrs["area"]
        assert area.shape == counts.shape
        y, x = np.indices(counts.shape) * scale + (scale - 1) / 2
        np.testing.assert_allclose(area.lats, 20 + 0.01 * y, rtol=0, atol=2e-5)
        np.testing.assert_allclose(area.lons, -40 + 0.01 * x, rtol=0, atol=2e-5)

    handler = HDF5SGLI(filename, {"resolution": "Q"}, {})
    with pytest.raises(ValueError, match=r"Requested SW3 at 1000 m, but .* stores it at 250 m"):
        handler.get_dataset({"name": "SW3", "resolution": 1000}, {"file_key": "Image_data/Lt_SW03"})
    geo_key = {"name": "latitude_ir", "resolution": 500}
    assert handler.get_dataset(geo_key, {"file_key": "Geometry_data/Latitude"}) is None


@pytest.mark.parametrize("coarse_product", ["L", "K"])
@pytest.mark.parametrize("include_quarter_km", [False, True])
def test_irs_product_priority(tmp_path, include_quarter_km, coarse_product):
    """Prefer the finest SW3 grid and use the native 1 km product for SW4."""
    fine_file = tmp_path / "GC1SG1_202609280125Q06101_1BSG_IRSNQ_2014.h5"
    coarse_file = tmp_path / fine_file.name.replace("IRSNQ", f"IRSN{coarse_product}")
    coarse = np.arange(240, dtype=np.uint16).reshape(12, 20)
    fine = np.arange(3840, dtype=np.uint16).reshape(48, 80)
    _write_irs_file(coarse_file, coarse.shape, [("SW03", coarse, 1000), ("SW04", coarse + 1, 1000)], 1)
    files = [str(coarse_file)]
    if include_quarter_km:
        _write_irs_file(fine_file, fine.shape, [("SW03", fine, 250), ("SW04", coarse + 2, 1000)], 10)
        files.append(str(fine_file))

    scene = Scene(filenames=files, reader="sgli_l1b")
    scene.load(["SW3", "SW4"], calibration="radiance")
    expected_sw3 = fine if include_quarter_km else coarse
    np.testing.assert_array_equal(scene["SW3"], expected_sw3)
    np.testing.assert_array_equal(scene["SW4"], coarse + 1)
    assert scene["SW3"].attrs["area"].shape == expected_sw3.shape
    assert scene["SW4"].attrs["area"].shape == coarse.shape
