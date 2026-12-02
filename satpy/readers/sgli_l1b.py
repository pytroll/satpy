
"""GCOM-C SGLI L1b reader.

GCOM-C has an imager instrument: SGLI
https://www.wmo-sat.info/oscar/instruments/view/505

In 250 m IRS products, SW1, SW2, and SW4 are stored at 1 km.
These channels are loaded with geolocation at their native resolution.

Test data is available here:
https://suzaku.eorc.jaxa.jp/GCOM_C/data/product_std.html
The live data is available from here:
https://gportal.jaxa.jp/gpr/search?tab=1
And the format description is here:
https://gportal.jaxa.jp/gpr/assets/mng_upload/GCOM-C/SGLI_Level1_Product_Format_Description_en.pdf

"""

import datetime as dt
import logging
from functools import cached_property
from warnings import warn

import dask.array as da
import h5py
import numpy as np
import xarray as xr
from dask.array.core import normalize_chunks

# from satpy import CHUNK_SIZE
from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.core.yaml_reader import FileYAMLReader

logger = logging.getLogger(__name__)

resolutions = {"Q": 250,
               "K": 1000,
               "L": 1000}

polarization_keys = {0: "0",
                     -60: "m60",
                     60: "60"}


class SGLIYAMLReader(FileYAMLReader):
    """Read native and resampled SGLI granules."""

    def _get_file_handlers(self, dsid):
        handlers = super()._get_file_handlers(dsid)
        if not handlers:
            return handlers
        if dsid["resolution"] != 1000 or handlers[0].filetype_info["file_type"] != "gcom-c_l1b_ir":
            return handlers
        # A 250 m granule and its 1 km counterpart can both provide the same
        # SWIR bands. Keep the original 1 km file selection for overlapping scenes.
        native = {h.granule_key for h in handlers if h.resolution == 1000}
        return [h for h in handlers if h.resolution == 1000 or h.granule_key not in native]


class HDF5SGLI(BaseFileHandler):
    """File handler for the SGLI l1b data."""

    def __init__(self, filename, filename_info, filetype_info):
        """Initialize the filehandler."""
        super().__init__(filename, filename_info, filetype_info)
        self.resolution = resolutions[self.filename_info["resolution"]]
        self.h5file = h5py.File(self.filename, "r")

    @property
    def granule_key(self):
        """Identify the same observation across products with different resolutions."""
        return tuple(self.filename_info[key] for key in ("start_time", "second", "path", "scene", "mode"))

    @property
    def start_time(self):
        """Get the start time."""
        the_time = self.h5file["Global_attributes"].attrs["Scene_start_time"].item()
        return dt.datetime.strptime(the_time.decode("ascii"), "%Y%m%d %H:%M:%S.%f")

    @property
    def end_time(self):
        """Get the end time."""
        the_time = self.h5file["Global_attributes"].attrs["Scene_end_time"].item()
        return dt.datetime.strptime(the_time.decode("ascii"), "%Y%m%d %H:%M:%S.%f")

    @cached_property
    def _image_shapes(self):
        images = self.h5file["Image_data"]
        shapes = {self.resolution: (images.attrs["Number_of_lines"].item(), images.attrs["Number_of_pixels"].item())}
        for name, band in images.items():
            if name.startswith("Lt_") and "Spatial_resolution" in band.attrs:
                shapes[band.attrs["Spatial_resolution"].item()] = band.shape
        return shapes

    def get_dataset(self, key, info):
        """Get the dataset from the file."""
        if key["resolution"] not in self._image_shapes:
            return
        file_key = info["file_key"]
        if key["name"].startswith("P"):
            file_key = file_key.format(polarization=polarization_keys[key["polarization"]])
        h5dataset = self.h5file[file_key]
        band_resolution = np.asarray(h5dataset.attrs.get("Spatial_resolution", self.resolution)).item()
        if not key["name"].startswith(("longitude", "latitude")) and key["resolution"] != band_resolution:
            return

        chunks = normalize_chunks(("auto", "auto"), h5dataset.shape, previous_chunks=h5dataset.chunks, dtype=np.float32)
        dataset = da.from_array(h5dataset, chunks=chunks)
        attrs = h5dataset.attrs

        dataset = xr.DataArray(dataset, attrs=attrs, dims=["y", "x"])
        dataset = self.prepare_dataset(key, dataset)

        dataset.attrs["platform_name"] = "GCOM-C1"
        dataset.attrs["sensor"] = "sgli"
        dataset.attrs["units"] = info["units"]
        dataset.attrs["standard_name"] = info["standard_name"]
        return dataset

    def prepare_dataset(self, key, dataset):
        """Prepare the dataset according to key."""
        with xr.set_options(keep_attrs=True):
            if key["name"].startswith(("VN", "SW", "P")):
                dataset = self.get_visible_dataset(key, dataset)
            elif key["name"].startswith("TI"):
                dataset = self.get_ir_dataset(key, dataset)
            elif key["name"].startswith(("longitude", "latitude")):
                dataset = self.get_lon_lats(key)
            elif "angle" in key["name"]:
                dataset = self.get_angles(key)
            else:
                raise KeyError(f"Unrecognized dataset {key['name']}")
        return dataset

    def get_visible_dataset(self, key, dataset):
        """Produce a DataArray with a visible channel data in it."""
        dataset = self.mask_to_14_bits(dataset)
        dataset = self.calibrate_vis(dataset, key["calibration"])
        return dataset

    def mask_to_14_bits(self, dataset):
        """Mask data to 14 bits."""
        return dataset & dataset.attrs["Mask"].item()

    def calibrate_vis(self, dataset, calibration):
        """Calibrate visible data."""
        attrs = dataset.attrs
        if calibration == "counts":
            return dataset
        if calibration in [
                # 8< v1.0
                "reflectance",
                # >8 v1.0
                "unnormalized_reflectance"]:
            calibrated = (dataset * attrs["Slope_reflectance"] + attrs["Offset_reflectance"]) * 100
        elif calibration == "radiance":
            calibrated = dataset * attrs["Slope"] + attrs["Offset"]
        # 8< v1.0
        if calibration == "reflectance":
            warn(
                "The 'reflectance' calibration for SGLI L1b is missing Solar Zenith Angle (SZA) "
                "normalization and is actually unnormalized reflectance. To reflect this, "
                "'reflectance' is deprecated; please use 'unnormalized_reflectance' instead. "
                "The underlying data remain identical.",
                DeprecationWarning,
                stacklevel=2)
        # >8 v1.0
        missing, _ = self.get_missing_and_saturated(attrs)
        return calibrated.where(dataset < missing)

    def get_missing_and_saturated(self, attrs):
        """Get the missing and saturation values."""
        missing_and_saturated = attrs["Bit00(LSB)-13"].item()
        mask_vals = missing_and_saturated.split(b"\n")[1:]
        missing = int(mask_vals[0].split(b":")[0].strip())
        saturation = int(mask_vals[1].split(b":")[0].strip())
        return missing, saturation

    def get_ir_dataset(self, key, dataset):
        """Produce a DataArray with an IR channel data in it."""
        dataset = self.mask_to_14_bits(dataset)
        dataset = self.calibrate_ir(dataset, key["calibration"])
        return dataset

    def calibrate_ir(self, dataset, calibration):
        """Calibrate IR channel."""
        attrs = dataset.attrs
        if calibration == "counts":
            return dataset
        elif calibration in ["radiance", "brightness_temperature"]:
            calibrated = dataset * attrs["Slope"] + attrs["Offset"]
            if calibration == "brightness_temperature":
                raise NotImplementedError("Cannot calibrate to brightness temperatures.")
                # from pyspectral.radiance_tb_conversion import radiance2tb
                # calibrated = radiance2tb(calibrated, attrs["Center_wavelength"] * 1e-9)
        missing, _ = self.get_missing_and_saturated(attrs)
        return calibrated.where(dataset < missing)

    def get_lon_lats(self, key):
        """Get lon/lats from the file."""
        lons = self.h5file["Geometry_data/Longitude"]
        lats = self.h5file["Geometry_data/Latitude"]
        attrs = lons.attrs
        resampling_interval = attrs["Resampling_interval"].item()
        if resampling_interval != 1 or key["resolution"] != self.resolution:
            lons, lats = self.interpolate_spherical(lons, lats, resampling_interval, key["resolution"])
        if key["name"].startswith("longitude"):
            dataset = lons
        else:
            dataset = lats
        return xr.DataArray(dataset, attrs=attrs, dims=["y", "x"])

    def interpolate_spherical(self, azimuthal_angle, polar_angle, resampling_interval, resolution=None):
        """Interpolate spherical coordinates."""
        from geotiepoints.geointerpolator import GeoSplineInterpolator

        if resolution is None:
            resolution = self.resolution
        scale = resolution / self.resolution
        # Each coarse pixel is centered on the fine pixels it covers.
        offset = (scale - 1) / 2
        tie_lines = (np.arange(polar_angle.shape[0]) * resampling_interval - offset) / scale
        tie_cols = (np.arange(polar_angle.shape[1]) * resampling_interval - offset) / scale

        interpolator = GeoSplineInterpolator((tie_lines, tie_cols), azimuthal_angle, polar_angle, kx=2, ky=2)
        new_azi, new_pol = interpolator.interpolate_to_shape(self._image_shapes[resolution], chunks="auto")
        return new_azi, new_pol

    def get_angles(self, key):
        """Get angles from the file."""
        if "solar" in key["name"]:
            azi, zen, attrs = self.get_solar_angles()
        elif "satellite" in key["name"]:
            azi, zen, attrs = self.get_sensor_angles()
        if "azimuth" in key["name"]:
            dataset = azi
        else:
            dataset = zen
        dataset = xr.DataArray(dataset, attrs=attrs, dims=["y", "x"])
        return dataset

    def get_solar_angles(self):
        """Get the solar angles."""
        azi = self.h5file["Geometry_data/Solar_azimuth"]
        zen = self.h5file["Geometry_data/Solar_zenith"]
        attrs = zen.attrs
        azi = self.scale_array(azi)
        zen = self.scale_array(zen)
        return *self.get_full_angles(azi, zen, attrs), attrs

    def get_sensor_angles(self):
        """Get the solar angles."""
        azi = self.h5file["Geometry_data/Sensor_azimuth"]
        zen = self.h5file["Geometry_data/Sensor_zenith"]
        attrs = zen.attrs
        azi = self.scale_array(azi)
        zen = self.scale_array(zen)
        return *self.get_full_angles(azi, zen, attrs), attrs

    def scale_array(self, array):
        """Scale an array with its attributes `Slope` and `Offset` if available."""
        try:
            return array * array.attrs["Slope"] + array.attrs["Offset"]
        except KeyError:
            return array

    def get_full_angles(self, azi, zen, attrs):
        """Interpolate angle arrays."""
        resampling_interval = attrs["Resampling_interval"].item()
        if resampling_interval != 1:
            zen = zen[:] - 90
            new_azi, new_zen = self.interpolate_spherical(azi, zen, resampling_interval)
            return new_azi, new_zen + 90
        return azi, zen
