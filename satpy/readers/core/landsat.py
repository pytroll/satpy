"""Landsat reader.

Details of the data format can be found here:
  https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/media/files/LSDS-1822_Landsat8-9-OLI-TIRS_C2_L1_DataFormatControlBook-v7.pdf
  https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/atoms/files/LSDS-1414_Landsat7ETM-C2-L1-DFCB-v3.pdf
  https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/atoms/files/LSDS-1415_Landsat4-5-TM-C2-L1-DFCB-v3.pdf
  https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/atoms/files/LSDS-1416_LandsatMSS-C2-L1-DFCB-v3.pdf
  https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/media/files/LSDS-1328_Landsat8-9_OLI-TIRS-C2-L2_DFCB-v7.pdf
  https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/media/files/LSDS-1337_Landsat7ETM-C2-L2-DFCB-v6.pdf
  https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/atoms/files/LSDS-1336_Landsat4-5-TM-C2-L2-DFCB-v4.pdf
  https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/media/files/LSDS-1927_Landsat7-Data-Users-Handbook-v3.pdf
  https://www.usgs.gov/landsat-missions/using-usgs-landsat-level-1-data-product
  https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products

NOTE: The scene geometry data (SZA, VZA, SAA, VAA) is retrieved from the L1 TIFF files, which are derived from Band 04.
The geometry differs between bands, so if you need precise geometry you should calculate this from the metadata instead.

NOTE: The L1 reflectance coefficients from the metadata do not include the solar zenith angle, so the L1 readers
provide 'unnormalized_reflectance'. The L2 surface reflectance is already normalized, so the L2 readers provide
'reflectance'.

NOTE: Counts, QA bands and gap masks keep the integer type of the files, with the fill value in the '_FillValue'
attribute. The bit-field QA bands 'qa_radsat' and 'qa_cloud' have no fill value, as all their values are valid.
The calibrated datasets and the angles are float32, with the fill values masked as NaN. The fill value of each
dataset is set by 'fill_value' in the reader YAML files.

"""

import logging
from contextlib import suppress
from datetime import datetime
from functools import cached_property

import dask.array as da
import defusedxml.ElementTree as ET
import numpy as np
import rioxarray  # noqa: F401  # need by xarray with the engine rasterio
import xarray as xr

from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.core.remote import open_file_or_filename

logger = logging.getLogger(__name__)

PLATFORMS = {"LANDSAT_1": "Landsat-1",
             "LANDSAT_2": "Landsat-2",
             "LANDSAT_3": "Landsat-3",
             "LANDSAT_4": "Landsat-4",
             "LANDSAT_5": "Landsat-5",
             "LANDSAT_7": "Landsat-7",
             "LANDSAT_8": "Landsat-8",
             "LANDSAT_9": "Landsat-9"}

ANGLIST = ("satellite_azimuth_angle",
           "satellite_zenith_angle",
           "solar_azimuth_angle",
           "solar_zenith_angle")

ANGLIST_CHAN = ("sza", "saa", "vaa", "vza")
QALIST_CHAN = ("qa", "qa_radsat", "qa_aerosol", "qa_atmos_opacity", "qa_cloud", "qa_st")

# EPSG code and name of the polar stereographic projections used in the Antarctic and the Arctic instead of UTM, by
# their latitude of true scale (TRUE_SCALE_LAT). These are the only two values allowed by the DFCB.
POLAR_STEREOGRAPHIC = {-71.0: (3031, "Antarctic Polar Stereographic"),
                       71.0: (3995, "Arctic Polar Stereographic")}


class BaseLandsatFileHandler(BaseFileHandler):
    """Basic file handler for Landsat files (tif)."""

    @staticmethod
    def get_btype(file_type):
        """Return the band type from the file type."""
        if "_B" in file_type:
            pos = file_type.rfind("_B")
        else:
            pos = file_type.rfind("_")
        if pos == -1:
            raise ValueError(f"Invalid file type: {file_type}")
        else:
            return file_type[pos+1:]

    @property
    def start_time(self):
        """Return start time."""
        return self._mda.start_time

    @property
    def end_time(self):
        """Return end time."""
        return self._mda.end_time

    @property
    def spectral_bands(self):
        """Landsat bands."""
        raise NotImplementedError()

    @property
    def thermal_bands(self):
        """Landsat thermal bands."""
        raise NotImplementedError()

    @property
    def sensor(self):
        """Sensor name."""
        raise NotImplementedError()

    def __init__(self, filename, filename_info, filetype_info, mda, **kwargs):
        """Initialize the reader."""
        super().__init__(filename, filename_info, filetype_info)

        # Get the channel name
        self.channel = self.get_btype(filetype_info["file_type"])

        # Data can be VIS, TIR or Combined. This flag denotes what the granule contains (O, T or C respectively).
        self.chan_selector = filename_info.get("data_type")

        self._obs_date = filename_info["observation_date"]
        self._mda = mda

        # Retrieve some per-band useful metadata
        self.bsat = self._mda.band_saturation
        self.calinfo = self._mda.band_calibration
        self.platform_name = self._mda.platform_name

    def get_dataset(self, key, info):
        """Load a dataset."""
        self._check_channel_availability(key["name"])

        logger.debug("Reading %s.", key["name"])

        # xarray use the engine 'rasterio' to open the file, but
        #   its actually rioxarray used in the backend.
        #   however, error is not explicit enough (see https://github.com/pydata/xarray/issues/7831)
        data = xr.open_dataarray(open_file_or_filename(self.filename), engine="rasterio",
                                 chunks={"band": 1,
                                         "y": "auto",
                                         "x": "auto"},
                                 mask_and_scale=False).squeeze("band", drop=True)

        attrs = self._collect_attrs(data, key["name"], info)
        if self._is_integer_output(key):
            self._set_fill_value(attrs, info["fill_value"])
        else:
            self._mask_fill_value(data, info["fill_value"])

        data.attrs = attrs

        # Calibrate if we're using a band rather than a QA or geometry dataset
        if "calibration" in key:
            data = self.calibrate(data, key["calibration"])

        self._scale_angle_data(data, key["name"])

        return data

    def _check_channel_availability(self, name):
        self._check_channel_and_reader(name)
        # OLI-TIRS sensor data sometimes can contain only OLI or only TIRS data
        self._check_oli_tirs_spectral(name)
        self._check_oli_tirs_thermal(name)

    def _check_channel_and_reader(self, name):
        if self.channel == name:
            return
        if self.channel in ANGLIST_CHAN:
            return
        if name in QALIST_CHAN:
            return
        raise ValueError(f"Requested channel {name} does not match the reader channel {self.channel}")

    def _check_oli_tirs_spectral(self, name):
        if self.sensor != "oli_tirs":
            return
        if name not in self.spectral_bands:
            return
        if self.chan_selector in ("O", "C"):
            return
        raise ValueError(f"Requested channel {name} is not available in this granule")

    def _check_oli_tirs_thermal(self, name):
        if self.sensor != "oli_tirs":
            return
        if name not in self.thermal_bands:
            return
        if self.chan_selector in ("T", "C"):
            return
        raise ValueError(f"Requested channel {name} is not available in this granule")

    @staticmethod
    def _is_integer_output(key):
        # Counts, QA bands and gap masks keep the integer type of the file, the other datasets are converted to float
        return key.get("calibration", "counts") == "counts" and key["name"] not in ANGLIST

    @staticmethod
    def _set_fill_value(attrs, fill_value):
        # Integer data is masked with the '_FillValue' attribute, the bit-field QA bands have no fill value
        if fill_value is not None:
            attrs["_FillValue"] = fill_value

    @staticmethod
    def _mask_fill_value(data, fill_value):
        # Float data is masked with NaN, the fill values of the datasets are set in the reader YAML files
        data.data = data.data.astype(np.float32)
        if fill_value is not None:
            data.data = da.where(data.data == fill_value, np.float32(np.nan), data.data)

    def _collect_attrs(self, data, name, info):
        attrs = data.attrs.copy()
        # rioxarray adds the nodata value and the packing parameters of the file, they don't apply to the loaded data
        for attr in ("_FillValue", "scale_factor", "add_offset"):
            attrs.pop(attr, None)
        # Add useful metadata to the attributes.
        attrs["perc_cloud_cover"] = self._mda.cloud_cover
        # Add platform / sensor attributes
        attrs["platform_name"] = self.platform_name
        attrs["sensor"] = self.sensor
        # Apply attrs from YAML
        if "standard_name" in info:
            attrs["standard_name"] = info["standard_name"]
        if "units" in info:
            attrs["units"] = info["units"]

        # Only the bands with a saturation flag in the metadata file get one
        if name in self.bsat:
            attrs["saturated"] = self.bsat[name]

        return attrs

    def _scale_angle_data(self, data, name):
        if name in ANGLIST:
            data.data = data.data * 0.01

    def calibrate(self, data, calibration):
        """Calibrate the data from counts into the desired units."""
        raise NotImplementedError()

    def get_area_def(self, dsid):
        """Get area definition of the image from the metadata."""
        return self._mda.build_area_def(dsid["resolution"])


class LandsatL1FileHandler(BaseLandsatFileHandler):
    """Basic file handler for Landsat L1 files (tif), adding the L1 calibration.

    Not used directly: the sensor-specific subclasses (e.g. :class:`OLITIRSL1FileHandler`) are the file handlers.
    """

    def calibrate(self, data, calibration):
        """Calibrate the data from counts into the desired units."""
        if calibration == "counts":
            return data

        if calibration in ("radiance", "brightness_temperature"):
            data.data = data.data * self.calinfo[self.channel][0] + self.calinfo[self.channel][1]
            if calibration == "radiance":
                data.data = data.data.astype(np.float32)
                return data

        if calibration in (
            # 8< v1.0
            "reflectance",
            # >8 v1.0
            "unnormalized_reflectance"):
            data.data = data.data * self.calinfo[self.channel][2] + self.calinfo[self.channel][3]
            data.data = data.data.astype(np.float32) * 100
            # 8< v1.0
            if calibration == "reflectance":
                import warnings

                warnings.warn(
                    "The 'reflectance' calibration for Landsat L1 is missing Solar Zenith Angle (SZA) "
                    "normalization and is actually unnormalized reflectance. To reflect this, "
                    "'reflectance' is deprecated; please use 'unnormalized_reflectance' instead. "
                    "The underlying data remain identical.",
                    DeprecationWarning,
                    stacklevel=2)
            # >8 v1.0
            return data

        if calibration == "brightness_temperature":
            data.data = (self.calinfo[self.channel][3] / np.log((self.calinfo[self.channel][2] / data.data) + 1))
            data.data = data.data.astype(np.float32)
            return data

        raise ValueError(f"Unknown calibration: {calibration}")


class LandsatL2FileHandler(BaseLandsatFileHandler):
    """Basic file handler for Landsat L2 files (tif), adding the L2 calibration.

    Not used directly: the sensor-specific subclasses (e.g. :class:`OLITIRSL2FileHandler`) are the file handlers.
    """

    def calibrate(self, data, calibration):
        """Calibrate the data from counts into the desired units."""
        if calibration == "counts":
            return data

        if calibration in ("reflectance", "brightness_temperature"):
            data.data = data.data * self.calinfo[self.channel][0] + self.calinfo[self.channel][1]
            if calibration == "reflectance":
                data.data = data.data * 100
            data.data = data.data.astype(np.float32)
            return data

        if calibration in ("radiance", "atmospheric_opacity"):
            data.data = data.data * 0.001
            data.data = data.data.astype(np.float32)
            return data

        if calibration in ("emissivity", "atmospheric_transmittance"):
            data.data = data.data * 0.0001
            data.data = data.data.astype(np.float32)
            return data

        if calibration in ("qa_brightness_temperature", "cloud_distance"):
            data.data = data.data * 0.01
            data.data = data.data.astype(np.float32)
            return data

        raise ValueError(f"Unknown calibration: {calibration}")


class OLITIRSL1FileHandler(LandsatL1FileHandler):
    """File handler for Landsat OLI-TIRS L1 files (tif)."""

    @property
    def spectral_bands(self):
        """Landsat bands."""
        return ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")

    @property
    def thermal_bands(self):
        """Landsat thermal bands."""
        return ("B10", "B11")

    @property
    def sensor(self):
        """Sensor name."""
        return "oli_tirs"


class OLITIRSL2FileHandler(LandsatL2FileHandler):
    """File handler for Landsat OLI-TIRS L2 files (tif)."""

    @property
    def spectral_bands(self):
        """Landsat bands."""
        return ("B1", "B2", "B3", "B4", "B5", "B6", "B7")

    @property
    def thermal_bands(self):
        """Landsat thermal bands."""
        return ("B10",)

    @property
    def sensor(self):
        """Sensor name."""
        return "oli_tirs"


class ETML1FileHandler(LandsatL1FileHandler):
    """File handler for Landsat ETM+ L1 files (tif)."""

    @property
    def spectral_bands(self):
        """Landsat bands."""
        return ("B1", "B2", "B3", "B4", "B5", "B7", "B8")

    @property
    def thermal_bands(self):
        """Landsat thermal bands."""
        return ("B6_VCID_1", "B6_VCID_2")

    @property
    def sensor(self):
        """Sensor name."""
        return "etm+"


class ETML2FileHandler(LandsatL2FileHandler):
    """File handler for Landsat ETM+ L2 files (tif)."""

    @property
    def spectral_bands(self):
        """Landsat bands."""
        return ("B1", "B2", "B3", "B4", "B5", "B7")

    @property
    def thermal_bands(self):
        """Landsat thermal bands."""
        return ("B6",)

    @property
    def sensor(self):
        """Sensor name."""
        return "etm+"


class TML1FileHandler(LandsatL1FileHandler):
    """File handler for Landsat TM L1 files (tif)."""

    @property
    def spectral_bands(self):
        """Landsat bands."""
        return ("B1", "B2", "B3", "B4", "B5", "B7")

    @property
    def thermal_bands(self):
        """Landsat thermal bands."""
        return ("B6",)

    @property
    def sensor(self):
        """Sensor name."""
        return "tm"


class TML2FileHandler(LandsatL2FileHandler):
    """File handler for Landsat TM L2 files (tif)."""

    @property
    def spectral_bands(self):
        """Landsat bands."""
        return ("B1", "B2", "B3", "B4", "B5", "B7")

    @property
    def thermal_bands(self):
        """Landsat thermal bands."""
        return ("B6",)

    @property
    def sensor(self):
        """Sensor name."""
        return "tm"


class MSSL1FileHandler(LandsatL1FileHandler):
    """File handler for Landsat MSS L1 files (tif)."""

    @property
    def spectral_bands(self):
        """Landsat bands."""
        if self.platform_name in ("Landsat-1", "Landsat-2", "Landsat-3"):
            return ("B4", "B5", "B6", "B7")
        elif self.platform_name in ("Landsat-4", "Landsat-5"):
            return ("B1", "B2", "B3", "B4")

    @property
    def thermal_bands(self):
        """Landsat thermal bands."""
        return ()

    @property
    def sensor(self):
        """Sensor name."""
        return "mss"

    def available_datasets(self, configured_datasets=None):
        """Set up wavelength to B4 band."""
        # update previously configured datasets
        for is_avail, ds_info in (configured_datasets or []):
            availability, info = self._get_dataset_info(ds_info, is_avail)
            yield availability, info

    def _get_dataset_info(self, ds_info, is_avail):
        # some other file handler knows how to load this
        # don't override what they've done
        if is_avail is not None:
            return is_avail, ds_info

        matches = self.file_type_matches(ds_info["file_type"])
        if matches:
            info = self._get_matched_dataset_info(ds_info)
            return True, info

        # we don't know what to do with this
        # see if another future file handler does
        return is_avail, ds_info

    def _get_matched_dataset_info(self, ds_info):
        if ds_info.get("name") == "B4":
            return self._get_modified_wavelength_info(ds_info)
        return ds_info

    def _get_modified_wavelength_info(self, ds_info):
        # Modify the dataset's wavelength dynamically
        new_info = ds_info.copy()
        if self.platform_name in ("Landsat-1", "Landsat-2", "Landsat-3"):
            new_info["wavelength"] = [0.5, 0.55, 0.6]  # Green
        elif self.platform_name in ("Landsat-4", "Landsat-5"):
            new_info["wavelength"] = [0.8, 0.95, 1.1]  # NIR

        return new_info


class BaseLandsatMetadataFileHandler(BaseFileHandler):
    """Metadata file handler for Landsat files (tif)."""

    def __init__(self, filename, filename_info, filetype_info):
        """Init the reader."""
        super().__init__(filename, filename_info, filetype_info)
        self._obs_date = filename_info["observation_date"]
        file_or_filename = open_file_or_filename(self.filename, mode="rb")
        try:
            self.root = ET.parse(file_or_filename)
        finally:
            with suppress(AttributeError):
                file_or_filename.close()
        self.platform_name = PLATFORMS[self.root.find(".//IMAGE_ATTRIBUTES/SPACECRAFT_ID").text]

    def get_cal_params(self, top_key, key_1, key_2):
        """Read the requested calibration parameters."""
        gain_flags = {}
        add_flags = {}

        for elem in self.root.findall(f".//{top_key}/*"):
            if elem.tag.startswith(f"{key_1}_BAND_"):
                band_num = _parse_band_num(elem, key_1)
                gain_flags[band_num] = float(elem.text)

            if elem.tag.startswith(f"{key_2}_BAND_"):
                band_num = _parse_band_num(elem, key_2)
                add_flags[band_num] = float(elem.text)

        return {key: (gain_flags[key], add_flags[key]) for key in gain_flags}

    @cached_property
    def center_time(self):
        """Return center time."""
        return datetime.strptime(self.root.find(".//IMAGE_ATTRIBUTES/SCENE_CENTER_TIME").text[:-2], "%H:%M:%S.%f")

    @property
    def start_time(self):
        """Return start time.

        This is actually the scene center time, as we don't have the start time.
        It is constructed from the observation date (from the filename) and the center time (from the metadata).
        """
        return datetime(self._obs_date.year, self._obs_date.month, self._obs_date.day,
                        self.center_time.hour, self.center_time.minute, self.center_time.second)

    @property
    def end_time(self):
        """Return end time.

        This is actually the scene center time, as we don't have the end time.
        It is constructed from the observation date (from the filename) and the center time (from the metadata).
        """
        return self.start_time

    @property
    def cloud_cover(self):
        """Return estimated granule cloud cover percentage."""
        return float(self.root.find(".//IMAGE_ATTRIBUTES/CLOUD_COVER").text)

    @cached_property
    def band_saturation(self):
        """Return per-band saturation flag."""
        flags = {}
        for elem in self.root.findall(".//IMAGE_ATTRIBUTES/*"):
            if elem.tag.startswith("SATURATION_BAND_"):
                band_num = elem.tag.replace("SATURATION_BAND_", "B")
                flags[band_num] = (elem.text == "Y")
        return flags

    @property
    def band_calibration(self):
        """Return per-band calibration parameters."""
        raise NotImplementedError()

    def earth_sun_distance(self):
        """Return Earth-Sun distance."""
        return float(self.root.find(".//IMAGE_ATTRIBUTES/EARTH_SUN_DISTANCE").text)

    def build_area_def(self, resolution):
        """Build the area definition of the datasets with the given resolution (in meters) from the metadata.

        The datasets at the resolution of the panchromatic band (B8, and the ETM+ gap mask B8_GM) are on the
        panchromatic grid, all others are on the reflective or thermal grid, as the thermal bands are resampled to it in
        the files.
        """
        from pyresample.geometry import AreaDefinition

        # Products without a panchromatic band (MSS, TIRS-only, and level 2) have no panchromatic grid.
        # TIRS-only granules have no reflective grid either, only the thermal grid.
        pan_cell_size = self._projection_attribute("GRID_CELL_SIZE_PANCHROMATIC")
        if pan_cell_size is not None and resolution == float(pan_cell_size):
            grid, cell_size = "PANCHROMATIC", pan_cell_size
        elif (cell_size := self._projection_attribute("GRID_CELL_SIZE_REFLECTIVE")) is not None:
            grid = "REFLECTIVE"
        elif (cell_size := self._projection_attribute("GRID_CELL_SIZE_THERMAL")) is not None:
            grid = "THERMAL"
        else:
            raise ValueError("No reflective or thermal grid found in metadata")
        pixoff = float(cell_size) / 2.
        x_size = int(self._projection_attribute(f"{grid}_SAMPLES"))
        y_size = int(self._projection_attribute(f"{grid}_LINES"))

        # Get remaining geoinfo from file
        datum = self._projection_attribute("DATUM")

        # Reading utm zone or get specific crs for arctic and antarctic
        utm_zone = self._projection_attribute("UTM_ZONE")
        if utm_zone is not None:
            epsg, pcs_name = f"326{utm_zone.zfill(2)}", f"UTM zone {utm_zone}N"
        else:
            true_scale_lat = float(self._projection_attribute("TRUE_SCALE_LAT"))
            if true_scale_lat not in POLAR_STEREOGRAPHIC:
                raise ValueError(f"Unsupported polar stereographic projection with TRUE_SCALE_LAT = {true_scale_lat}")
            epsg, pcs_name = POLAR_STEREOGRAPHIC[true_scale_lat]
        pcs_id = f"{datum} / {pcs_name}"
        proj_code = f"EPSG:{epsg}"

        # We need to subtract / add half a pixel from the corner to get the correct extent (pixel centers)
        ext_p1 = float(self._projection_attribute("CORNER_UL_PROJECTION_X_PRODUCT")) - pixoff
        ext_p2 = float(self._projection_attribute("CORNER_LR_PROJECTION_Y_PRODUCT")) - pixoff
        ext_p3 = float(self._projection_attribute("CORNER_LR_PROJECTION_X_PRODUCT")) + pixoff
        ext_p4 = float(self._projection_attribute("CORNER_UL_PROJECTION_Y_PRODUCT")) + pixoff

        # Create area definition
        area_extent = (ext_p1, ext_p2, ext_p3, ext_p4)

        # Return the area extent
        return AreaDefinition(f"EPSG_{epsg}", pcs_id, pcs_id, proj_code, x_size, y_size, area_extent)

    def _projection_attribute(self, name):
        # The text of a field of the PROJECTION_ATTRIBUTES group, or None if the product doesn't have the field
        element = self.root.find(f".//PROJECTION_ATTRIBUTES/{name}")
        return None if element is None else element.text


def _parse_band_num(elem, key):
    band_num = elem.tag.replace(f"{key}_BAND_", "")
    if band_num.startswith("ST_"):
        band_num = band_num.replace("ST_", "")
    else:
        band_num = "B" + band_num
    return band_num


class LandsatL1MetadataFileHandler(BaseLandsatMetadataFileHandler):
    """Metadata file handler for Landsat L1 files (tif)."""

    @cached_property
    def band_calibration(self):
        """Return per-band calibration parameters."""
        radcal = self.get_cal_params("LEVEL1_RADIOMETRIC_RESCALING", "RADIANCE_MULT", "RADIANCE_ADD")
        viscal = self.get_cal_params("LEVEL1_RADIOMETRIC_RESCALING", "REFLECTANCE_MULT", "REFLECTANCE_ADD")
        tircal = self.get_cal_params("LEVEL1_THERMAL_CONSTANTS", "K1_CONSTANT", "K2_CONSTANT")
        topcal = viscal | tircal
        return {key: (*radcal[key], *topcal[key]) for key in radcal}


class LandsatL2MetadataFileHandler(BaseLandsatMetadataFileHandler):
    """Metadata file handler for Landsat L2 files (tif)."""

    @cached_property
    def band_calibration(self):
        """Return per-band calibration parameters."""
        viscal = self.get_cal_params("LEVEL2_SURFACE_REFLECTANCE_PARAMETERS", "REFLECTANCE_MULT", "REFLECTANCE_ADD")
        tircal = self.get_cal_params("LEVEL2_SURFACE_TEMPERATURE_PARAMETERS", "TEMPERATURE_MULT", "TEMPERATURE_ADD")
        return viscal | tircal
