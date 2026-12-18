"""Unittests for Landsat image readers.

The tests are data-driven. Every tested product is described by one :class:`LandsatProduct` entry in ``PRODUCTS``,
holding the values expected from its metadata file in ``landsat_metadata``. To test a new product, add an entry there.

Tests select the products they apply to with :func:`product_params`, e.g. ``product_params("thermal")`` for the
products having a thermal band. For every product a complete synthetic granule is written once per module: one
GeoTIFF for each dataset configured in the reader YAML file, plus the MTL metadata file (see :class:`LandsatFiles`).
"""

import contextlib
import functools
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import dask.array as da
import defusedxml.ElementTree as ET
import numpy as np
import pytest
import rioxarray  # noqa: F401  # registers the xarray ``.rio`` accessor
import xarray as xr
from pyresample.geometry import AreaDefinition
from trollsift import compose, parse, validate

from satpy import Scene, find_files_and_readers
from satpy.readers.core.config import configs_for_reader, read_reader_config
from satpy.readers.core.landsat import (
    ETML1FileHandler,
    ETML2FileHandler,
    LandsatL1MetadataFileHandler,
    LandsatL2MetadataFileHandler,
    MSSL1FileHandler,
    OLITIRSL1FileHandler,
    OLITIRSL2FileHandler,
    TML1FileHandler,
    TML2FileHandler,
)
from satpy.readers.core.loading import load_reader

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path_factory
# - request
# - tmp_path

# ----------------------------------------------------
# Constants ------------------------------------------
# ----------------------------------------------------
# Values shared by the products and the tests.

ETC_DIR = os.path.join(os.path.dirname(__file__), "landsat_metadata")

# Image sizes set in the test metadata files (REFLECTIVE_LINES/SAMPLES and PANCHROMATIC_LINES/SAMPLES)
SHAPE = (100, 100)
PAN_SHAPE = (200, 200)
# The spectral band used in the tests, present in all products
SPECTRAL = "B4"
# Datasets on the panchromatic grid: the panchromatic band and its ETM+ gap mask
PAN_DATASETS = {"B8", "B8_GM"}
# Level-2 datasets stored as int16, all others are uint16
INT16_DATASETS = {"TRAD", "DRAD", "URAD", "ATRAN", "EMIS", "EMSD", "CDIST", "qa_st", "qa_atmos_opacity"}
# Fill values from the USGS product guides, independent of the reader YAML files: -9999 for the int16 datasets, 1 for
# the QA bands flagging fill pixels with bit 0, none for the bit-field QA bands where all values are valid, else 0
FILL_VALUES = {name: -9999 for name in INT16_DATASETS} | {"qa": 1, "qa_aerosol": 1, "qa_radsat": None, "qa_cloud": None}
# Attributes rioxarray copies from the GeoTIFF files, which the reader replaces with its own
FILE_ATTRS = {"_FillValue", "scale_factor", "add_offset"}
# Angle dataset names and their standard names
ANGLES = {"solar_zenith_angle": "solar_zenith_angle",
          "solar_azimuth_angle": "solar_azimuth_angle",
          "satellite_zenith_angle": "viewing_zenith_angle",
          "satellite_azimuth_angle": "viewing_azimuth_angle"}
RADIANCE_UNITS = "W m-2 um-1 sr-1"
TOA_RADIANCE = "toa_outgoing_radiance_per_unit_wavelength"


def _fill_value(name):
    return FILL_VALUES.get(name, 0)


# ----------------------------------------------------
# Products -------------------------------------------
# ----------------------------------------------------
# The tested products, one ``LandsatProduct`` per product in ``PRODUCTS``, with the values expected from their
# metadata files and the features (thermal band, angles, panchromatic band...) the tests are selected by.

@dataclass(frozen=True)
class LandsatProduct:
    """A Landsat product and the values expected from its test metadata file.

    The fields after ``saturation`` describe what the product has. They default to "not available" and are used by
    :func:`product_params` to select the products a test applies to.
    """

    # What to test and where its files come from
    id: str  # test id, also the name of the temporary directory of the granule
    reader: str
    prefix: str  # filename prefix shared by all files of the granule, filename info is parsed from it
    mtl: str  # metadata file in ``ETC_DIR``
    channel_handler: type
    metadata_handler: type

    # Values expected from the metadata file
    platform_name: str
    sensor: str
    start_time: datetime  # observation date from the filename combined with the scene center time
    earth_sun_distance: float
    cloud_cover: float
    zone: int  # UTM zone
    extent: tuple  # area extent of the reflective and thermal bands
    # Calibration coefficients by band, a subset of the metadata file which must include B4 and the thermal band.
    # Level 1: (radiance gain, radiance offset, reflectance gain, reflectance offset) for spectral bands and
    #          (radiance gain, radiance offset, K1, K2) for thermal bands.
    # Level 2: (gain, offset) of the reflectance or brightness temperature.
    calibration: dict
    saturation: dict  # all saturation flags by band, thermal bands of some products have none

    # What the product has
    thermal: str | None = None  # thermal band used in the tests, MSS has none
    has_angles: bool = False  # level-1 products except MSS have angle files
    pan_extent: tuple | None = None  # area extent of the panchromatic band B8, if any
    wavelengths: dict = field(default_factory=dict)  # band wavelengths which depend on the platform (MSS)
    absent_datasets: tuple = ()  # datasets of the reader not produced by this platform (MSS)

    @property
    def level(self):
        """Processing level of the product."""
        return 2 if "_l2_" in self.reader else 1

    @property
    def is_oli_tirs(self):
        """Whether the granule can contain only OLI or only TIRS data."""
        return self.sensor == "oli_tirs"

    @property
    def band_names(self):
        """The spectral and (if any) thermal band used in the tests."""
        return [SPECTRAL, self.thermal] if self.thermal else [SPECTRAL]

    @property
    def area(self):
        """Area of the reflective and thermal bands."""
        return self._area(SHAPE, self.extent)

    @property
    def pan_area(self):
        """Area of the panchromatic band."""
        return self._area(PAN_SHAPE, self.pan_extent)

    def area_for(self, name):
        """Area of the dataset ``name``."""
        return self.pan_area if name in PAN_DATASETS and self.pan_extent else self.area

    def _area(self, shape, extent):
        # Built independently of the reader, which uses an EPSG code instead of a PROJ dict
        pcs_id = f"WGS84 / UTM zone {self.zone}N"
        proj_dict = {"proj": "utm", "zone": self.zone, "datum": "WGS84", "units": "m", "no_defs": None, "type": "crs"}
        return AreaDefinition("geotiff_area", pcs_id, pcs_id, proj_dict, shape[1], shape[0], extent)


# The expected values are those of the metadata files in ``ETC_DIR``
PRODUCTS = [
    LandsatProduct(
        id="oli_tirs_l1", reader="oli_tirs_l1_tif", prefix="LC08_L1TP_026200_20240502_20240513_02_T2",
        mtl="oli_tirs_l1_metadata.xml",
        channel_handler=OLITIRSL1FileHandler, metadata_handler=LandsatL1MetadataFileHandler,
        platform_name="Landsat-8", sensor="oli_tirs", start_time=datetime(2024, 5, 2, 18, 0, 24),
        earth_sun_distance=1.0079981, cloud_cover=0.85,
        zone=40, extent=(619485.0, 2440485.0, 850515.0, 2675715.0),
        pan_extent=(619492.5, 2440492.5, 850507.5, 2675707.5),
        calibration={"B1": (0.012357, -61.78647, 2e-05, -0.1),
                     "B4": (0.0098329, -49.16426, 2e-05, -0.1),
                     "B10": (0.0003342, 0.1, 774.8853, 1321.0789),
                     "B11": (0.0003342, 0.1, 480.8883, 1201.1442)},
        saturation={"B1": False, "B2": False, "B3": False, "B4": True, "B5": False, "B6": False, "B7": False,
                    "B8": False, "B9": False},
        thermal="B11", has_angles=True,
    ),
    LandsatProduct(
        id="oli_tirs_l2", reader="oli_tirs_l2_tif", prefix="LC09_L2SP_029030_20240616_20240617_02_T1",
        mtl="oli_tirs_l2_metadata.xml",
        channel_handler=OLITIRSL2FileHandler, metadata_handler=LandsatL2MetadataFileHandler,
        platform_name="Landsat-9", sensor="oli_tirs", start_time=datetime(2024, 6, 16, 17, 10, 58),
        earth_sun_distance=1.0158933, cloud_cover=29.27,
        zone=14, extent=(534885.0, 4665585.0, 765015.0, 4899315.0),
        calibration={"B1": (2.75e-05, -0.2), "B4": (2.75e-05, -0.2), "B10": (0.00341802, 149.0)},
        saturation={"B1": False, "B2": False, "B3": False, "B4": True, "B5": False, "B6": True, "B7": True,
                    "B8": False, "B9": False},
        thermal="B10",
    ),
    LandsatProduct(
        id="etm_l1", reader="etm_l1_tif", prefix="LE07_L1TP_230080_20231208_20240103_02_T1",
        mtl="etm_l1_metadata.xml",
        channel_handler=ETML1FileHandler, metadata_handler=LandsatL1MetadataFileHandler,
        platform_name="Landsat-7", sensor="etm+", start_time=datetime(2023, 12, 8, 11, 44, 51),
        earth_sun_distance=0.9850987, cloud_cover=10.0,
        zone=20, extent=(240885.0, -3301215.0, 483015.0, -3091485.0),
        pan_extent=(240892.5, -3301207.5, 483007.5, -3091492.5),
        calibration={"B1": (0.77874, -6.97874, 0.0011661, -0.01045),
                     "B4": (0.96929, -6.06929, 0.0027591, -0.017277),
                     "B6_VCID_1": (0.067087, -0.06709, 666.09, 1282.71),
                     "B6_VCID_2": (0.037205, 3.1628, 666.09, 1282.71)},
        saturation={"B1": False, "B2": True, "B3": True, "B4": True, "B5": False, "B6_VCID_1": False,
                    "B6_VCID_2": False, "B7": True, "B8": False},
        thermal="B6_VCID_1", has_angles=True,
    ),
    LandsatProduct(
        id="etm_l2", reader="etm_l2_tif", prefix="LE07_L2SP_028030_20230817_20230912_02_T1",
        mtl="etm_l2_metadata.xml",
        channel_handler=ETML2FileHandler, metadata_handler=LandsatL2MetadataFileHandler,
        platform_name="Landsat-7", sensor="etm+", start_time=datetime(2023, 8, 17, 14, 54, 20),
        earth_sun_distance=1.0124651, cloud_cover=0.0,
        zone=15, extent=(85785.0, 4680885.0, 336915.0, 4904115.0),
        calibration={"B1": (2.75e-05, -0.2), "B4": (2.75e-05, -0.2), "B6": (0.00341802, 149.0)},
        saturation={"B1": False, "B2": True, "B3": True, "B4": True, "B5": False, "B6_VCID_1": False,
                    "B6_VCID_2": True, "B7": True, "B8": False},
        thermal="B6",
    ),
    LandsatProduct(
        id="tm_l1", reader="tm_l1_tif", prefix="LT04_L1TP_143021_19890818_20200916_02_T1",
        mtl="tm_l1_metadata.xml",
        channel_handler=TML1FileHandler, metadata_handler=LandsatL1MetadataFileHandler,
        platform_name="Landsat-4", sensor="tm", start_time=datetime(1989, 8, 18, 4, 26, 11),
        earth_sun_distance=1.0122057, cloud_cover=10.0,
        zone=46, extent=(322185.0, 6085185.0, 567615.0, 6311415.0),
        calibration={"B1": (0.67921, -2.19921, 0.0011252, -0.003643),
                     "B4": (0.87602, -2.38602, 0.0027296, -0.007435),
                     "B6": (0.055375, 1.18243, 671.62, 1284.3)},
        saturation={"B1": False, "B2": True, "B3": True, "B4": True, "B5": False, "B6": False, "B7": True},
        thermal="B6", has_angles=True,
    ),
    LandsatProduct(
        id="tm_l2", reader="tm_l2_tif", prefix="LT05_L2SP_165054_20110817_20200820_02_T1",
        mtl="tm_l2_metadata.xml",
        channel_handler=TML2FileHandler, metadata_handler=LandsatL2MetadataFileHandler,
        platform_name="Landsat-5", sensor="tm", start_time=datetime(2011, 8, 17, 7, 10, 40),
        earth_sun_distance=1.0125021, cloud_cover=1.0,
        zone=38, extent=(258285.0, 855285.0, 495315.0, 1064415.0),
        calibration={"B1": (2.75e-05, -0.2), "B4": (2.75e-05, -0.2), "B6": (0.00341802, 149.0)},
        saturation={"B1": False, "B2": False, "B3": True, "B4": True, "B5": False, "B6": False, "B7": True},
        thermal="B6",
    ),
    LandsatProduct(
        id="mss_l1_landsat1", reader="mss_l1_tif", prefix="LM01_L1TP_032030_19720729_20200909_02_T2",
        mtl="mss_l1_landsat1_metadata.xml",
        channel_handler=MSSL1FileHandler, metadata_handler=LandsatL1MetadataFileHandler,
        platform_name="Landsat-1", sensor="mss", start_time=datetime(1972, 7, 29, 16, 49, 31),
        earth_sun_distance=1.0152109, cloud_cover=0.0,
        zone=14, extent=(442110.0, 4667550.0, 673530.0, 4887990.0),
        calibration={"B4": (0.95591, -18.55591, 0.0017282, -0.033547),
                     "B5": (0.64843, -0.74843, 0.001366, -0.001577)},
        saturation={"B4": True, "B5": False, "B6": False, "B7": False},
        wavelengths={"B4": (0.5, 0.55, 0.6), "B5": (0.6, 0.65, 0.7)},
        absent_datasets=("B1", "B2", "B3"),
    ),
    LandsatProduct(
        id="mss_l1_landsat4", reader="mss_l1_tif", prefix="LM04_L1TP_029030_19840415_20200903_02_T2",
        mtl="mss_l1_landsat4_metadata.xml",
        channel_handler=MSSL1FileHandler, metadata_handler=LandsatL1MetadataFileHandler,
        platform_name="Landsat-4", sensor="mss", start_time=datetime(1984, 4, 15, 16, 38, 15),
        earth_sun_distance=1.0035512, cloud_cover=2.0,
        zone=14, extent=(540030.0, 4679970.0, 774450.0, 4888350.0),
        calibration={"B1": (0.8752, 2.9248, 0.001568, 0.00524),
                     "B4": (0.47638, 3.82362, 0.0017954, 0.014411)},
        saturation={"B1": False, "B2": False, "B3": False, "B4": True},
        wavelengths={"B4": (0.8, 0.95, 1.1), "B3": (0.7, 0.75, 0.8)},
        absent_datasets=("B5", "B6", "B7"),
    ),
]

READERS = sorted({product.reader for product in PRODUCTS})


# ----------------------------------------------------
# Calibration cases ----------------------------------
# ----------------------------------------------------
# The calibrations tested for each product: which dataset is loaded with which calibration, the expected units and
# standard name, and the formula for the expected values. The counts are not calibrated values, they are tested with
# the other integer datasets.

@dataclass(frozen=True)
class CalibrationCase:
    """A calibration of a dataset and the function computing its expected values from counts and coefficients."""

    dataset: str
    calibration: str
    units: str
    standard_name: str
    expected: Callable  # expected(counts, coefficients of the dataset in ``LandsatProduct.calibration``)
    deprecated: bool = False  # whether loading it raises a DeprecationWarning

    @property
    def id(self):
        """Test id."""
        return f"{self.dataset}-{self.calibration}"


# Functions computing the expected calibrated values, see ``LandsatProduct.calibration`` for the coefficients.
# They are applied to the counts as float64, so they are an independent reference for the float32 reader output.

def _linear(counts, coefs):
    # Level-1 radiance, level-2 brightness temperature
    return counts * coefs[0] + coefs[1]


def _l1_reflectance(counts, coefs):
    # In percent, without the solar zenith angle normalization
    return (counts * coefs[2] + coefs[3]) * 100


def _l1_brightness_temperature(counts, coefs):
    # Inverse Planck function: K2 / ln(K1 / radiance + 1)
    return coefs[3] / np.log(coefs[2] / _linear(counts, coefs) + 1)


def _l2_reflectance(counts, coefs):
    # Surface reflectance in percent
    return _linear(counts, coefs) * 100


def _scaled(factor):
    # Level-2 auxiliary datasets have a fixed scale factor instead of coefficients in the metadata file
    return lambda counts, coefs: counts * factor


# Functions returning the calibration cases of a product. Each one covers one kind of dataset and returns no cases
# when the product doesn't have it.

def _spectral_cases(product):
    if product.level == 2:
        return [CalibrationCase(SPECTRAL, "reflectance", "%", "surface_bidirectional_reflectance", _l2_reflectance)]
    # Level-1 reflectance is not normalized by the solar zenith angle, unlike the level-2 surface reflectance
    return [
        CalibrationCase(SPECTRAL, "radiance", RADIANCE_UNITS, TOA_RADIANCE, _linear),
        CalibrationCase(SPECTRAL, "unnormalized_reflectance", "%",
                        "product_of_cosine_solar_zenith_angle_and_toa_bidirectional_reflectance", _l1_reflectance),
        # 8< v1.0
        CalibrationCase(SPECTRAL, "reflectance", "%", "toa_bidirectional_reflectance", _l1_reflectance,
                        deprecated=True),
        # >8 v1.0
    ]


def _thermal_cases(product):
    if product.thermal is None:
        return []
    if product.level == 2:
        return [CalibrationCase(product.thermal, "brightness_temperature", "K", "brightness_temperature", _linear)]
    return [
        CalibrationCase(product.thermal, "radiance", RADIANCE_UNITS, TOA_RADIANCE, _linear),
        CalibrationCase(product.thermal, "brightness_temperature", "K", "brightness_temperature",
                        _l1_brightness_temperature),
    ]


def _l2_auxiliary_cases(product):
    if product.level != 2:
        return []
    return [
        CalibrationCase("TRAD", "radiance", RADIANCE_UNITS, TOA_RADIANCE, _scaled(0.001)),
        CalibrationCase("DRAD", "radiance", RADIANCE_UNITS, "downwelling_radiance_per_unit_wavelength_in_air",
                        _scaled(0.001)),
        CalibrationCase("URAD", "radiance", RADIANCE_UNITS, "surface_upwelling_radiance_per_unit_wavelength_in_air",
                        _scaled(0.001)),
        CalibrationCase("ATRAN", "atmospheric_transmittance", "1", "atmospheric_transmittance", _scaled(0.0001)),
        CalibrationCase("EMIS", "emissivity", "1", "surface_longwave_emissivity", _scaled(0.0001)),
        CalibrationCase("EMSD", "emissivity", "1", "surface_longwave_emissivity", _scaled(0.0001)),
        CalibrationCase("CDIST", "cloud_distance", "km", "distance_to_cloud", _scaled(0.01)),
        CalibrationCase("qa_st", "qa_brightness_temperature", "K", "brightness_temperature", _scaled(0.01)),
        # Only in the ETM+ and TM products
        CalibrationCase("qa_atmos_opacity", "atmospheric_opacity", "1", "atmospheric_opacity", _scaled(0.001)),
    ]


def _calibration_cases(product):
    # Only the cases of the datasets the product's reader has
    datasets = _reader_config(product.reader)["datasets"]
    return [case for case in _spectral_cases(product) + _thermal_cases(product) + _l2_auxiliary_cases(product)
            if case.dataset in datasets]


def _angle_cases(product):
    return list(ANGLES) if product.has_angles else []


# ----------------------------------------------------
# Test parametrization -------------------------------
# ----------------------------------------------------
# The tests are parametrized with the helpers below and ``indirect=True``, so the products are passed through the
# ``product`` fixture, e.g. to run a test for all products having a thermal band::
#
#     @pytest.mark.parametrize("product", product_params("thermal"), indirect=True)
#     def test_something(product, landsat_files):

def product_params(*required):
    """Get the products having all ``required`` attributes set, as parameters for the ``product`` fixture."""
    return [pytest.param(product, id=product.id)
            for product in PRODUCTS if all(getattr(product, attr) for attr in required)]


def product_case_params(cases_for):
    """Get (product, case) parameters for each product and each of its cases returned by ``cases_for(product)``.

    The test ids combine both, e.g. ``etm_l1-B4-radiance``.
    """
    return [pytest.param(product, case, id=f"{product.id}-{getattr(case, 'id', case)}")
            for product in PRODUCTS for case in cases_for(product)]


# ----------------------------------------------------
# Test files -----------------------------------------
# ----------------------------------------------------
# Writing the synthetic granule of a product: a copy of its metadata file and one GeoTIFF of random counts per
# dataset of the reader, named after the reader's file patterns. ``LandsatFiles`` gives the tests access to the files,
# the counts written to them and file handlers created from them.

@functools.cache
def _reader_config(reader):
    # The content of the reader YAML file: its file types (with file patterns) and datasets
    return load_reader(next(configs_for_reader(reader))).config


def _filename_info(reader, filename):
    # Parse the filename with the reader's own pattern, as the reader does when it is given the file. The patterns
    # hard-code the platform (e.g. "LT04_..." and "LT05_..."), the one matching the filename is used.
    basename = os.path.basename(filename)
    patterns = next(info["file_patterns"] for file_type, info in _reader_config(reader)["file_types"].items()
                    if file_type.endswith("_metadata"))
    return parse(next(pattern for pattern in patterns if validate(pattern, basename)), basename)


def _write_tif(filename, data, area, fill_value):
    # Georeferenced like the real files, although the reader takes the area from the metadata file. The fill value is
    # written as nodata tag, so rioxarray reads it into the attributes the reader has to replace.
    x, y = area.get_proj_vectors()
    data_array = xr.DataArray(data, dims=("y", "x"), coords={"y": y, "x": x})
    data_array.rio.write_crs(area.crs).rio.write_nodata(fill_value).rio.to_raster(filename)


def _make_counts(name, shape, rng):
    # Random counts, different for each dataset so that loading the wrong file is detected
    if name in INT16_DATASETS:
        data = rng.integers(1, 10000, shape, dtype=np.int16)
    else:
        data = rng.integers(1000, 16000, shape, dtype=np.uint16)
    # The second row holds zeros, which are valid values unless 0 is the fill value
    data[1] = 0
    # The first row holds fill values, if the dataset has one
    if _fill_value(name) is not None:
        data[0] = _fill_value(name)
    return data


def _to_fsfiles(filenames):
    from fsspec.implementations.local import LocalFileSystem

    from satpy.readers.core.remote import FSFile

    return [FSFile(os.path.abspath(filename), fs=LocalFileSystem()) for filename in filenames]


class LandsatFiles:
    """A synthetic granule of a Landsat product: one GeoTIFF per dataset of the reader and the MTL file."""

    def __init__(self, product, directory):
        """Write the granule of ``product`` to ``directory``."""
        self.product = product
        self.config = _reader_config(product.reader)
        self.mtl = os.fspath(directory / f"{product.prefix}_MTL.xml")
        shutil.copyfile(os.path.join(ETC_DIR, product.mtl), self.mtl)
        self.filename_info = _filename_info(product.reader, self.mtl)
        # Both by dataset name
        self.paths = {}
        self.counts = {}  # the data written to the files, to compute the expected values from
        rng = np.random.default_rng(42)
        # One file per dataset of the reader, so new datasets in the YAML file get tested automatically
        for name, ds_info in self.config["datasets"].items():
            if name not in product.absent_datasets:
                self._write_dataset(directory, name, ds_info["file_type"], rng)

    def _write_dataset(self, directory, name, file_type, rng):
        area = self.product.area_for(name)
        # The filename is built from the reader's file pattern of the granule's platform, so the reader is sure to
        # recognise it
        filenames = (compose(pattern, self.filename_info)
                     for pattern in self.config["file_types"][file_type]["file_patterns"])
        self.paths[name] = os.fspath(directory / next(filename for filename in filenames
                                                      if filename.startswith(self.product.prefix)))
        self.counts[name] = _make_counts(name, area.shape, rng)
        _write_tif(self.paths[name], self.counts[name], area, _fill_value(name))

    @property
    def all_paths(self):
        """All the files of the granule."""
        return list(self.paths.values()) + [self.mtl]

    @property
    def uncalibrated_names(self):
        """Names of the QA and gap mask datasets, which have no calibration."""
        return [name for name in self.paths
                if "calibration" not in self.config["datasets"][name] and name not in ANGLES]

    @property
    def counts_names(self):
        """Names of the datasets which can be loaded as counts."""
        return [name for name in self.paths if "counts" in self.config["datasets"][name].get("calibration", ())]

    def select(self, *names):
        """Get the files of the datasets ``names`` together with the MTL file."""
        return [self.paths[name] for name in names] + [self.mtl]

    def load(self, names, **kwargs):
        """Load the datasets ``names`` from their files."""
        scn = Scene(reader=self.product.reader, filenames=self.select(*names))
        scn.load(names, **kwargs)
        return scn

    def counts_with_nan(self, name):
        """Get the counts of dataset ``name`` as float, with fill values replaced by NaN."""
        # The input for computing the calibrated values, which are float with the fill values masked as NaN
        counts = self.counts[name]
        return np.where(counts == _fill_value(name), np.nan, counts.astype(np.float64))

    # The file handlers are created directly, without a Scene, to test their errors.
    # ``info_overrides`` replace values of the filename info, e.g. ``data_type="T"`` for a TIRS-only granule.

    def metadata_handler(self, **info_overrides):
        """Create the metadata file handler."""
        return self.product.metadata_handler(self.mtl, self.filename_info | info_overrides, {})

    def channel_handler(self, name, file_type=None, **info_overrides):
        """Create the file handler of dataset ``name``, by default with the file type matching its name."""
        ftype_info = {"file_type": file_type or f"granule_{name}"}
        return self.product.channel_handler(self.paths[name], self.filename_info | info_overrides, ftype_info,
                                            self.metadata_handler())


# ----------------------------------------------------
# Fixtures -------------------------------------------
# ----------------------------------------------------
# ``product`` is the product under test and ``landsat_files`` its granule, written once per module.

@pytest.fixture(scope="module")
def granules(tmp_path_factory):
    """Get a function returning the granule of a product, writing it only on first use."""
    # A cache instead of a module-scoped fixture parametrized by product: each test selects its own products, so
    # pytest may not group the tests by product, and would then write the same granule again. With the cache, each
    # granule is written once whatever the test order.
    cache = {}

    def get_granule(product):
        if product.id not in cache:
            cache[product.id] = LandsatFiles(product, tmp_path_factory.mktemp(product.id))
        return cache[product.id]

    return get_granule


@pytest.fixture
def product(request):
    """Get the product under test, set by parametrizing the test with :func:`product_params`."""
    return request.param


@pytest.fixture
def landsat_files(product, granules):
    """Get the granule of the product under test."""
    return granules(product)


# ----------------------------------------------------
# Loading tests --------------------------------------
# ----------------------------------------------------
# Loading datasets through a Scene: availability of every dataset, and the attributes of the loaded bands.

# Attributes compared as dicts in a single assert, so that a failure shows all the differences at once

def _expected_attrs(product, name):
    return {"shape": product.area_for(name).shape, "area": product.area_for(name),
            "platform_name": product.platform_name, "sensor": product.sensor,
            "perc_cloud_cover": product.cloud_cover, "start_time": product.start_time,
            "saturated": product.saturation.get(name), "band_coords": set()}


def _actual_attrs(data_arr):
    return {"shape": data_arr.shape, "area": data_arr.attrs["area"],
            "platform_name": data_arr.attrs["platform_name"], "sensor": data_arr.attrs["sensor"],
            "perc_cloud_cover": data_arr.attrs["perc_cloud_cover"], "start_time": data_arr.attrs["start_time"],
            "saturated": data_arr.attrs.get("saturated"),
            # The band dimension of the GeoTIFF is dropped, not left as a scalar coordinate
            "band_coords": {"band", "bands"} & data_arr.coords.keys()}


# 8< v1.0
# Loading 'reflectance', the default calibration of the spectral bands, is deprecated for level-1 products
@pytest.mark.filterwarnings("ignore:The 'reflectance' calibration:DeprecationWarning")
# >8 v1.0
@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_all_datasets_load(product, landsat_files):
    """Test the reader is auto-detected and every dataset is available and loads, not only the bands of other tests."""
    # All Landsat readers used to match the files of every Landsat product
    found = find_files_and_readers(base_dir=os.path.dirname(landsat_files.mtl), reader=READERS)
    assert {reader: set(filenames) for reader, filenames in found.items()} == {
        product.reader: set(landsat_files.all_paths)}

    # Bugs in less used datasets, like the one fixed in #3300 for MSS bands other than B4, show up here
    scn = Scene(filenames=found)
    assert set(scn.available_dataset_names()) == set(landsat_files.paths)

    scn.load(scn.available_dataset_names())
    assert {data_id["name"] for data_id in scn.keys()} == set(landsat_files.paths)


def _bands_with_calibration(data_ids, calibration):
    return {data_id["name"] for data_id in data_ids if data_id.get("calibration") == calibration}


@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_unnormalized_reflectance_availability(product, landsat_files):
    """Test that every level-1 reflective band, and no level-2 band, has the unnormalized reflectance calibration."""
    # The calibration tests only load B4, the other bands are checked here from the reader configuration
    data_ids = Scene(reader=product.reader, filenames=landsat_files.all_paths).all_dataset_ids()
    unnormalized_bands = _bands_with_calibration(data_ids, "unnormalized_reflectance")
    if product.level == 2:
        assert not unnormalized_bands
        return
    # Every level-1 band has radiance, and the reflective bands are the ones without brightness temperature
    reflective_bands = (_bands_with_calibration(data_ids, "radiance")
                        - _bands_with_calibration(data_ids, "brightness_temperature"))
    assert reflective_bands
    assert unnormalized_bands == reflective_bands


# The files are given to the Scene as paths, or as FSFile objects like files on remote file systems
@pytest.mark.parametrize("to_filenames", [list, _to_fsfiles], ids=["local", "remote"])
@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_basic_load(product, landsat_files, to_filenames):
    """Test loading the bands and their attributes, from local paths and from FSFile objects."""
    scn = Scene(reader=product.reader, filenames=to_filenames(landsat_files.select(*product.band_names)))
    scn.load(product.band_names, calibration="counts")

    assert (scn.start_time, scn.end_time, scn.sensor_names) == (product.start_time, product.start_time,
                                                                {product.sensor})
    for name in product.band_names:
        assert _actual_attrs(scn[name]) == _expected_attrs(product, name)


@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_time_filtering(product, landsat_files):
    """Test the files are filtered by the timezone-naive start and end times of the Scene's filter parameters."""
    # Comparing the times failed when the reader returned timezone-aware times
    def scene_in_window(offset):
        start_time = product.start_time + offset
        filter_parameters = {"start_time": start_time, "end_time": start_time + timedelta(minutes=2)}
        return Scene(reader=product.reader, filenames=landsat_files.select(SPECTRAL),
                     reader_kwargs={"filter_parameters": filter_parameters})

    assert SPECTRAL in scene_in_window(timedelta(minutes=-1)).available_dataset_names()
    # The band file is kept, but not the metadata file it requires
    with (pytest.warns(UserWarning, match="No handler for reading requirement"),
          pytest.raises(ValueError, match="No dataset could be loaded")):
        scene_in_window(timedelta(hours=1))


# ----------------------------------------------------
# Calibration tests ----------------------------------
# ----------------------------------------------------
# The values of the loaded datasets. The calibrated bands and the angles are float32 with the fill values masked as
# NaN, the counts, QA and gap mask datasets keep the integer values of the file with the fill value as '_FillValue'.

def _expect_deprecation(deprecated):
    if deprecated:
        return pytest.warns(DeprecationWarning, match="'reflectance' calibration for Landsat L1")
    return contextlib.nullcontext()


# 8< v1.0
# Calibrations not marked as deprecated, like the level-2 'reflectance', must not raise the deprecation warning
@pytest.mark.filterwarnings("error:The 'reflectance' calibration:DeprecationWarning")
# >8 v1.0
@pytest.mark.parametrize(("product", "case"), product_case_params(_calibration_cases), indirect=["product"])
def test_calibration(product, case, landsat_files):
    """Test the calibrated values, units and standard names, with fill values masked."""
    # NaN in the counts stays NaN in the expected values, so the masking of fill values is checked too
    counts = landsat_files.counts_with_nan(case.dataset)
    expected = case.expected(counts, product.calibration.get(case.dataset))

    # The calibration code runs when the dataset is loaded, so this is where a DeprecationWarning is raised
    with _expect_deprecation(case.deprecated):
        data_arr = landsat_files.load([case.dataset], calibration=case.calibration)[case.dataset]

    # The attributes of the file describe the counts, not the calibrated values
    assert (data_arr.dtype, data_arr.attrs["units"], data_arr.attrs["standard_name"], FILE_ATTRS & data_arr.attrs.keys()
            ) == (np.float32, case.units, case.standard_name, set())
    # absolute tolerance for the float32 rounding of values close to zero
    np.testing.assert_allclose(data_arr.values, expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(("product", "angle"), product_case_params(_angle_cases), indirect=["product"])
def test_angles(angle, landsat_files):
    """Test the angles are scaled to degrees, with fill values masked."""
    # Angles have no calibration, the files store hundredths of a degree
    data_arr = landsat_files.load([angle])[angle]

    assert (data_arr.dtype, data_arr.attrs["units"], data_arr.attrs["standard_name"], FILE_ATTRS & data_arr.attrs.keys()
            ) == (np.float32, "degrees", ANGLES[angle], set())
    np.testing.assert_allclose(data_arr.values, landsat_files.counts_with_nan(angle) * 0.01, rtol=1e-5)


def _integer_attrs(data_arr):
    # The type of '_FillValue' is compared too, it must be a Python int and not the numpy scalar read from the file
    fill_value = data_arr.attrs.get("_FillValue")
    return {"dtype": data_arr.dtype, "_FillValue": fill_value, "type": type(fill_value),
            "scale": {"scale_factor", "add_offset"} & data_arr.attrs.keys()}


@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_integer_datasets(product, landsat_files):
    """Test the counts, QA and gap mask datasets keep the values and type of the file, with fill values as attribute."""
    # Valid zeros of the QA bands were masked as NaN before #3567
    qa_names = landsat_files.uncalibrated_names
    counts_names = landsat_files.counts_names
    scn = Scene(reader=product.reader, filenames=landsat_files.select(*qa_names, *counts_names))
    scn.load(qa_names)
    scn.load(counts_names, calibration="counts")

    for name in qa_names + counts_names:
        counts = landsat_files.counts[name]
        expected = {"dtype": counts.dtype, "_FillValue": _fill_value(name), "type": type(_fill_value(name)),
                    "scale": set()}
        assert _integer_attrs(scn[name]) == expected, name
        np.testing.assert_array_equal(scn[name].values, counts, err_msg=name)


@pytest.mark.parametrize("reader", READERS)
def test_fill_values_configured(reader):
    """Test every dataset of the reader YAML file has the fill value from the product guide."""
    # The reader takes the fill values from its YAML file, a dataset without one fails to load
    datasets = _reader_config(reader)["datasets"]

    assert {name: info.get("fill_value", "missing") for name, info in datasets.items()} == {
        name: _fill_value(name) for name in datasets}


@pytest.mark.parametrize("reader", READERS)
def test_reader_config(reader):
    """Test the reader YAML file has the lowercase sensor name and wavelengths in (min, central, max) order."""
    # Uppercase sensor names broke finding the sensor's composites and enhancements on case-sensitive file systems
    assert read_reader_config(next(configs_for_reader(reader)))["sensors"] == [
        next(product.sensor for product in PRODUCTS if product.reader == reader)]
    # The central wavelength of OLI-TIRS B11 used to be outside of the range
    wavelengths = {name: info["wavelength"] for name, info in _reader_config(reader)["datasets"].items()
                   if "wavelength" in info}
    assert wavelengths
    assert {name: wl for name, wl in wavelengths.items() if not wl[0] < wl[1] < wl[2]} == {}


# Files of the platforms and granule contents without a test granule, and the reader expected to recognise them
@pytest.mark.parametrize(("expected_reader", "filenames"), [
    pytest.param("oli_tirs_l1_tif", ["LT08_L1GT_026200_20240502_20240513_02_T2_B10.TIF",
                                     "LT09_L1GT_026200_20240502_20240513_02_T2_MTL.xml"], id="tirs_only_l1"),
    pytest.param("oli_tirs_l1_tif", ["LO08_L1TP_026200_20240502_20240513_02_T2_B4.TIF",
                                     "LO09_L1TP_026200_20240502_20240513_02_T2_MTL.xml"], id="oli_only_l1"),
    pytest.param("oli_tirs_l2_tif", ["LO08_L2SR_029030_20240616_20240617_02_T1_SR_B4.TIF",
                                     "LO09_L2SR_029030_20240616_20240617_02_T1_MTL.xml"], id="oli_only_l2"),
    pytest.param("tm_l1_tif", ["LT05_L1TP_143021_19890818_20200916_02_T1_B4.TIF",
                               "LT05_L1TP_143021_19890818_20200916_02_T1_QA_RADSAT.TIF",
                               "LT05_L1TP_143021_19890818_20200916_02_T1_MTL.xml"], id="tm_l1_landsat5"),
    pytest.param("tm_l2_tif", ["LT04_L2SP_165054_20110817_20200820_02_T1_SR_B4.TIF",
                               "LT04_L2SP_165054_20110817_20200820_02_T1_QA_PIXEL.TIF",
                               "LT04_L2SP_165054_20110817_20200820_02_T1_MTL.xml"], id="tm_l2_landsat4"),
    pytest.param("mss_l1_tif", ["LM02_L1TP_032030_19720729_20200909_02_T2_QA_PIXEL.TIF",
                                "LM05_L1TP_032030_19720729_20200909_02_T2_MTL.xml"], id="mss_l1_landsat2_5"),
    pytest.param(None, ["BC08_L1TP_026200_20240502_20240513_02_T2_B4.TIF",
                        "BC08_L1TP_026200_20240502_20240513_02_T2_MTL.xml",
                        "LC09_L2SP_029030_20240616_20240617_02_T1_EXTRA_MTL.xml"], id="not_landsat"),
])
def test_file_patterns(expected_reader, filenames):
    """Test the files of each platform and granule content are recognised by their reader only."""
    # The files of the test granules are checked by test_all_datasets_load
    matched = {reader: set(load_reader(next(configs_for_reader(reader))).select_files_from_pathnames(filenames))
               for reader in READERS}

    assert matched == {reader: set(filenames) if reader == expected_reader else set() for reader in READERS}


# ----------------------------------------------------
# Metadata and area tests ----------------------------
# ----------------------------------------------------
# Values read from the metadata file, and the areas built from it: UTM, panchromatic and polar stereographic.

@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_metadata(product, landsat_files):
    """Test the values read from the metadata file."""
    mda = landsat_files.metadata_handler()

    assert (mda.platform_name, mda.earth_sun_distance(), mda.cloud_cover) == (
        product.platform_name, product.earth_sun_distance, product.cloud_cover)
    assert mda.band_saturation == product.saturation
    assert product.calibration.items() <= mda.band_calibration.items()


@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_area_def(product, landsat_files):
    """Test the area of the bands built from the metadata file."""
    # The reader builds the area from the resolution of the dataset, the panchromatic grid is covered by test_pan_band
    resolution = landsat_files.config["datasets"][SPECTRAL]["resolution"]
    assert landsat_files.metadata_handler().build_area_def(resolution) == product.area


@pytest.mark.parametrize("product", product_params("pan_extent"), indirect=True)
def test_pan_band(product, landsat_files):
    """Test the panchromatic band and its ETM+ gap mask get their own, finer area."""
    # The area is chosen by the resolution of the dataset, B8_GM used to get the reflective area (#3589)
    names = sorted(PAN_DATASETS & landsat_files.paths.keys())
    scn = landsat_files.load(names, calibration="counts")

    assert {name: (scn[name].shape, scn[name].attrs["area"]) for name in names} == {
        name: (PAN_SHAPE, product.pan_area) for name in names}


def _polar_metadata_handler(directory, true_scale_lat):
    # The Antarctic metadata file with another TRUE_SCALE_LAT, from which the reader picks the projection. There is no
    # Arctic test file, so it is made from the Antarctic one by changing the sign of the latitude, which keeps the
    # extents the same.
    mtl = directory / "LC08_L1GT_132122_20220301_20220308_02_T2_MTL.xml"
    with open(os.path.join(ETC_DIR, "antarctic_metadata.xml")) as antarctic_mtl:
        mtl.write_text(antarctic_mtl.read().replace("-71.00000", true_scale_lat))
    return LandsatL1MetadataFileHandler(os.fspath(mtl), _filename_info("oli_tirs_l1_tif", mtl), {})


@pytest.mark.parametrize(("true_scale_lat", "epsg", "description"), [
    pytest.param("-71.00000", 3031, "WGS84 / Antarctic Polar Stereographic", id="antarctic"),
    pytest.param("71.00000", 3995, "WGS84 / Arctic Polar Stereographic", id="arctic"),
    # The latitude is compared as a number, not as text
    pytest.param("-71.0", 3031, "WGS84 / Antarctic Polar Stereographic", id="antarctic-short"),
])
def test_polar_area_def(tmp_path, true_scale_lat, epsg, description):
    """Test the polar stereographic areas used instead of UTM in the Antarctic and the Arctic."""
    mda = _polar_metadata_handler(tmp_path, true_scale_lat)

    # The reflective (30 m) and panchromatic (15 m) grids
    areas = {resolution: mda.build_area_def(resolution) for resolution in (30, 15)}
    assert {resolution: (area.crs.to_epsg(), area.description, area.area_extent)
            for resolution, area in areas.items()} == {
        30: (epsg, description, (-138315.0, 590385.0, 61215.0, 808815.0)),
        15: (epsg, description, (-138307.5, 590392.5, 61207.5, 808807.5))}


def test_polar_area_def_unsupported(tmp_path):
    """Test a TRUE_SCALE_LAT other than the two allowed by the format raises a clear error."""
    mda = _polar_metadata_handler(tmp_path, "-70.00000")

    with pytest.raises(ValueError, match="Unsupported polar stereographic projection with TRUE_SCALE_LAT = -70.0"):
        mda.build_area_def(30)


# There is no TIRS-only test granule, it is made from the OLI-TIRS one
OLI_TIRS_L1 = next(product for product in PRODUCTS if product.id == "oli_tirs_l1")
TIRS_ONLY_PREFIX = "LT08" + OLI_TIRS_L1.prefix[4:]


def _tirs_only_mtl(directory, grids=("PANCHROMATIC", "REFLECTIVE")):
    # TIRS-only metadata files have neither the panchromatic nor the reflective grid, and only the calibration of the
    # thermal bands. The removed ``grids`` can include the thermal grid, to get a metadata file without any grid.
    tree = ET.parse(os.path.join(ETC_DIR, OLI_TIRS_L1.mtl))
    root = tree.getroot()
    grid_tags = {f"{prefix}{grid}{suffix}" for grid in grids
                 for prefix, suffix in (("GRID_CELL_SIZE_", ""), ("", "_LINES"), ("", "_SAMPLES"))}
    for section in ("PROJECTION_ATTRIBUTES", "IMAGE_ATTRIBUTES", "LEVEL1_RADIOMETRIC_RESCALING"):
        parent = root.find(f".//{section}")
        for elem in list(parent):
            if elem.tag in grid_tags or elem.tag.startswith(("SATURATION_BAND_", "REFLECTANCE_")) or (
                    elem.tag.startswith("RADIANCE_") and not elem.tag.endswith(("_BAND_10", "_BAND_11"))):
                parent.remove(elem)
    mtl = os.fspath(directory / f"{TIRS_ONLY_PREFIX}_MTL.xml")
    tree.write(mtl, encoding="unicode")
    return mtl


def test_tirs_only_area_def(granules, tmp_path):
    """Test the thermal bands of TIRS-only granules get the area of the thermal grid, the only one in their metadata."""
    # Building the area failed when the metadata file had no reflective grid
    thermal_file = granules(OLI_TIRS_L1).paths[OLI_TIRS_L1.thermal]
    tirs_only_file = shutil.copy(thermal_file, tmp_path / os.path.basename(thermal_file).replace(OLI_TIRS_L1.prefix,
                                                                                                  TIRS_ONLY_PREFIX))
    scn = Scene(reader=OLI_TIRS_L1.reader, filenames=[os.fspath(tirs_only_file), _tirs_only_mtl(tmp_path)])
    scn.load([OLI_TIRS_L1.thermal], calibration="counts")

    assert scn[OLI_TIRS_L1.thermal].attrs["area"] == OLI_TIRS_L1.area


def test_area_def_without_grid(tmp_path):
    """Test a metadata file without any grid raises a clear error."""
    mtl = _tirs_only_mtl(tmp_path, grids=("PANCHROMATIC", "REFLECTIVE", "THERMAL"))
    mda = LandsatL1MetadataFileHandler(mtl, _filename_info(OLI_TIRS_L1.reader, mtl), {})

    with pytest.raises(ValueError, match="No reflective or thermal grid found in metadata"):
        mda.build_area_def(30)


# ----------------------------------------------------
# File handler tests ---------------------------------
# ----------------------------------------------------
# The file handlers, created directly without a Scene: their bands, and the errors they raise for invalid file
# types, channels which are not in the file and unknown calibrations.

def _available_bands_with_calibration(landsat_files, *calibrations):
    scn = Scene(reader=landsat_files.product.reader, filenames=landsat_files.all_paths)
    return set().union(*(_bands_with_calibration(scn.available_dataset_ids(), cal) for cal in calibrations))


@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_channel_handler_bands(landsat_files):
    """Test the spectral and thermal bands of the file handler are the bands available from the reader YAML file."""
    # The spectral bands are those with a reflectance calibration, the thermal bands those with a brightness temperature
    handler = landsat_files.channel_handler(SPECTRAL)

    assert (set(handler.spectral_bands), set(handler.thermal_bands)) == (
        _available_bands_with_calibration(landsat_files, "reflectance", "unnormalized_reflectance"),
        _available_bands_with_calibration(landsat_files, "brightness_temperature"))


@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_channel_handler_rejects_invalid_file_type(landsat_files):
    """Test the channel file handler refuses invalid file types."""
    with pytest.raises(ValueError, match="Invalid file type: granule-b05"):
        landsat_files.channel_handler(SPECTRAL, file_type="granule-b05")


@pytest.mark.parametrize("product", product_params(), indirect=True)
def test_channel_handler_rejects_bad_requests(landsat_files):
    """Test the channel file handler refuses a band from the file of another band, and unknown calibrations."""
    handler = landsat_files.channel_handler(SPECTRAL)

    with pytest.raises(ValueError, match=f"Requested channel B5 does not match the reader channel {SPECTRAL}"):
        handler.get_dataset({"name": "B5", "calibration": "counts"}, {})
    # Unknown calibrations used to return None instead of the data
    with pytest.raises(ValueError, match="Unknown calibration: invalid"):
        handler.calibrate(xr.DataArray(da.zeros(SHAPE)), "invalid")


@pytest.mark.parametrize("product", product_params("is_oli_tirs"), indirect=True)
def test_oli_tirs_granule_content(product, landsat_files):
    """Test OLI-only granules (O) have no thermal bands and TIRS-only granules (T) have no spectral bands."""
    # The granule content is the second letter of the filename, e.g. "C" (combined) in LC08_...
    for data_type, name in (("T", SPECTRAL), ("O", product.thermal)):
        handler = landsat_files.channel_handler(name, data_type=data_type)
        with pytest.raises(ValueError, match=f"Requested channel {name} is not available in this granule"):
            handler.get_dataset({"name": name, "calibration": "counts"}, {})


# ----------------------------------------------------
# MSS tests ------------------------------------------
# ----------------------------------------------------
# The MSS bands, whose wavelengths depend on the platform, and the MSS file handler's ``available_datasets``.

@pytest.mark.parametrize("product", product_params("wavelengths"), indirect=True)
def test_platform_dependent_wavelengths(product, landsat_files):
    """Test the MSS bands get the wavelengths of the platform and can be loaded by their central wavelength."""
    # B4 is green on Landsat-1 to 3 but near infrared on Landsat-4 and 5, while the YAML file has the green one
    scn = Scene(reader=product.reader, filenames=landsat_files.select(*product.wavelengths))
    scn.load([central for _, central, _ in product.wavelengths.values()], calibration="counts")

    # WavelengthRange also holds the unit, only (min, central, max) are compared
    assert {data_id["name"]: tuple(data_id["wavelength"])[:3] for data_id in scn.keys()} == product.wavelengths


@pytest.mark.parametrize("product", product_params("wavelengths"), indirect=True)
def test_mss_available_datasets(product, landsat_files):
    """Test the MSS file handler claims only its own dataset and yields (availability, info) pairs (see #3300)."""
    other_band = next(name for name in product.wavelengths if name != SPECTRAL)
    own_info = {"name": other_band, "file_type": f"granule_{other_band}"}
    foreign_info = {"name": SPECTRAL, "file_type": f"granule_{SPECTRAL}"}
    handler = landsat_files.channel_handler(other_band)

    # (None, info): nobody claimed the dataset yet, the handler of its file sets it to available.
    # (False, info): another handler already decided, which must be kept.
    # Before #3300 the info of bands other than B4 was replaced by an (availability, info) tuple.
    configured = [(None, own_info), (None, foreign_info), (False, own_info)]
    assert list(handler.available_datasets(configured)) == [(True, own_info), (None, foreign_info), (False, own_info)]
