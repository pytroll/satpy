
"""Unittesting the ASCAT SCATTEROMETER SOIL MOISTURE BUFR reader."""

import datetime as dt
import os
import sys

import numpy as np
import pytest

from satpy.tests.reader_tests.utils import get_reader_dataset_names

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path_factory

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="'eccodes' not supported on Windows")

# TDB: this test is based on test_seviri_l2_bufr.py and test_iasi_l2.py

# This is a test for ASCAT SoilMoisture product message, take from a real
# bufr file distributed over EUMETCAST


def create_message():
    """Create fake message for testing."""
    nlat = 10
    nlon = 10
    samples = nlat*nlon
    lat, lon = np.meshgrid(np.linspace(63, 65, nlat), np.linspace(-30, -20, nlon))
    lat = np.round(np.ravel(lat), 4)
    lon = np.round(np.ravel(lon), 4)
    rstate = np.random.RandomState(0)
    surfaceSoilMoisture = np.round(rstate.rand(samples)*100, 1)
    surfaceSoilMoisture[0] = -1e+100
    retmsg = {
        "inputDelayedDescriptorReplicationFactor": [8],
        "edition": 4,
        "masterTableNumber": 0,
        "bufrHeaderCentre": 254,
        "bufrHeaderSubCentre": 0,
        "updateSequenceNumber": 0,
        "dataCategory": 12,
        "internationalDataSubCategory": 255,
        "dataSubCategory": 190,
        "masterTablesVersionNumber": 13,
        "localTablesVersionNumber": 0,
        "typicalYear": 2020,
        "typicalMonth": 12,
        "typicalDay": 21,
        "typicalHour": 9,
        "typicalMinute": 33,
        "typicalSecond": 0,
        "numberOfSubsets": samples,
        "observedData": 1,
        "compressedData": 1,
        "unexpandedDescriptors": 312061,
        "centre": 254,
        "subCentre": 0,
        "#1#softwareIdentification": 1000,
        "satelliteIdentifier": 4,
        "satelliteInstruments": 190,
        "year": 2020,
        "month": 12,
        "day": 21,
        "hour": 9,
        "minute": 33,
        "second": np.linspace(0, 59, samples),
        "latitude": lat,
        "longitude": lon,
        "surfaceSoilMoisture": surfaceSoilMoisture,
        "soilMoistureQuality": np.zeros(samples),
    }
    return retmsg


MSG = create_message()

# the notional filename that would contain the above test message data
FILENAME = "W_XX-EUMETSAT-TEST,SOUNDING+SATELLITE,METOPA+ASCAT_C_EUMC_20201221093300_73545_eps_o_125_ssm_l2.bin"
# the information that would be extracted from the above filename according to the pattern in the .yaml
FILENAME_INFO = {
    "reception_location": "TEST",
    "platform": "METOPA",
    "instrument": "ASCAT",
    "start_time": "20201221093300",
    "perigee": "73545",
    "species": "125_ssm",
    "level": "l2"
}

# file type info for the above file that is defined in the .yaml
FILETYPE_INFO = {
    "file_type": "ascat_l2_soilmoisture_bufr",
    "file_reader": "AscatSoilMoistureBufr"
}


def save_test_data(path):
    """Save the test file to the indicated directory."""
    import eccodes as ec
    filepath = os.path.join(path, FILENAME)
    with open(filepath, "wb") as f:
        for m in [MSG]:
            buf = ec.codes_bufr_new_from_samples("BUFR4_local_satellite")
            for key in m:
                val = m[key]
                if np.isscalar(val):
                    ec.codes_set(buf, key, val)
                else:
                    ec.codes_set_array(buf, key, val)
            ec.codes_set(buf, "pack", 1)
            ec.codes_write(buf, f)
            ec.codes_release(buf)
    return filepath


@pytest.fixture(scope="module")
def ascat_file(tmp_path_factory):
    """Create a fake ASCAT soil moisture BUFR file."""
    return save_test_data(tmp_path_factory.mktemp("ascat_bufr"))


@pytest.fixture
def scene(ascat_file):
    """Create a Scene from the fake ASCAT soil moisture BUFR file."""
    from satpy import Scene
    return Scene(reader="ascat_l2_soilmoisture_bufr", filenames=[ascat_file])


def test_file_handler(ascat_file):
    """Test that the file handler can be created directly."""
    from satpy.readers.ascat_l2_soilmoisture_bufr import AscatSoilMoistureBufr
    AscatSoilMoistureBufr(ascat_file, FILENAME_INFO, FILETYPE_INFO)


def test_scene(scene):
    """Test scene creation."""
    assert "scatterometer" in scene.sensor_names
    assert dt.datetime(2020, 12, 21, 9, 33, 0) == scene.start_time
    assert dt.datetime(2020, 12, 21, 9, 33, 59) == scene.end_time


def test_scene_load_available_datasets(scene):
    """Test that all datasets are available."""
    assert "surface_soil_moisture" in scene.available_dataset_names()
    scene.load(scene.available_dataset_names())
    loaded = [dataset.name for dataset in scene.values()]
    assert sorted(loaded) == sorted(scene.available_dataset_names())


@pytest.mark.parametrize("name", get_reader_dataset_names("ascat_l2_soilmoisture_bufr"))
def test_scene_dataset_values(scene, name):
    """Test loading data."""
    scene.load([name])
    loaded_values = scene[name].values
    fill_value = scene[name].attrs["fill_value"]
    # replace nans in data loaded from file with the fill value defined in the .yaml
    # to make them comparable
    loaded_values_nan_filled = np.nan_to_num(loaded_values, nan=fill_value)
    original_values = MSG[scene[name].attrs["key"]]
    assert np.allclose(original_values, loaded_values_nan_filled)
