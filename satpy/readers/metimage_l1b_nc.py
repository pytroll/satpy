"""EUMETSAT EPS-SG METimage (VII) Level 1B products reader.

The ``metimage_l1b_nc`` reader reads and calibrates EPS-SG METimage L1b image data in netCDF format. The format is
explained in the `EPS-SG VII Level 1B Product Format Specification V4A`_.
Note that METimage is the official name of the instrument, while VII is the old name used during the mission (design).
The name VII is currently still used in the filenames as well as in official system documentation
(e.g. the format specs).

.. note::

    The orthorectification (terrain) correction is activated by default.
    If you do not want to have it applied to the data (e.g. because you are interested in matching it with L2 data that
    is not corrected),
    you need to deactivate it explicitly by setting the ``orthorect`` keyword argument to ``False``, e.g.:
    .. code-block:: python

        scn = Scene(filenames=filenames, reader='metimage_l1b_nc', reader_kwargs={'orthorect': False})

    Note that L1b files generated locally from direct broadcast do not contain the terrain correction data and
    hence the correction will not be applied.

.. _EPS-SG VII Level 1B Product Format Specification V4A: https://user.eumetsat.int/s3/eup-strapi-media/EPS_SG_VII_Level_1_B_Product_Format_Specification_654c0b397a.pdf

"""

import logging
from functools import cached_property

import numpy as np
import xarray as xr

from satpy.readers.core.metimage import C1, C2, MEAN_EARTH_RADIUS
from satpy.readers.core.metimage_nc import METimageNCBaseFileHandler

logger = logging.getLogger(__name__)


class METimageL1BNCFileHandler(METimageNCBaseFileHandler):
    """Reader class for METimage (VII) L1B products in netCDF format."""

    def __init__(self, filename, filename_info, filetype_info, **kwargs):
        """Prepare the class for dataset reading."""
        kwargs.setdefault("orthorect", True)
        super().__init__(filename, filename_info, filetype_info, **kwargs)

    @cached_property
    def bt_conversion_a(self):
        """Read calibration coefficient for brightness temperature calculation."""
        return np.float32(self["data/calibration_data/bt_conversion_a"])

    @cached_property
    def bt_conversion_b(self):
        """Read calibration coefficient for brightness temperature calculation."""
        return np.float32(self["data/calibration_data/bt_conversion_b"])

    @cached_property
    def channel_cw_thermal(self):
        """Read calibration coefficient for brightness temperature calculation."""
        return np.float32(self["data/calibration_data/channel_cw_thermal"])

    @cached_property
    def earth_sun_distance(self):
        """Read Earth-Sun distance in AU for reflectance calculation."""
        return np.float32(self["status/satellite/earth_sun_distance_ratio"])

    @cached_property
    def integrated_solar_irradiance(self):
        """Read integrated solar irradiance for reflectance calculation."""
        # Operational products name this variable in lowercase; pre-launch test
        # data (2021-era "_T_" dissemination granules) used a leading capital B.
        try:
            return np.float32(self["data/calibration_data/band_averaged_solar_irradiance"])
        except KeyError:
            return np.float32(self["data/calibration_data/Band_averaged_solar_irradiance"])

    def _perform_calibration(self, variable: xr.DataArray, dataset_info: dict) -> xr.DataArray:
        """Perform the calibration.

        Args:
            variable: xarray DataArray containing the dataset to calibrate.
            dataset_info: dictionary of information about the dataset.

        Returns:
            array containing the calibrated values and all the original metadata.

        """
        calibration_name = dataset_info["calibration"]
        # 8< v1.0
        import warnings
        if calibration_name == "reflectance":
            warnings.warn(
                "The 'reflectance' calibration for METimage is missing Solar Zenith Angle (SZA) "
                "normalization and is actually unnormalized reflectance. To reflect this, "
                "'reflectance' is deprecated; please use 'unnormalized_reflectance' instead. "
                "The underlying data remain identical.",
                DeprecationWarning,
                stacklevel=2)
        # >8 v1.0

        if calibration_name == "brightness_temperature":
            # Extract the values of calibration coefficients for the current channel
            chan_index = dataset_info["chan_thermal_index"]
            cw = self.channel_cw_thermal[chan_index]
            a = self.bt_conversion_a[chan_index]
            b = self.bt_conversion_b[chan_index]
            calibrated_variable = self._calibrate_bt(variable, cw, a, b)
            calibrated_variable.attrs = variable.attrs
        # 8< v1.0
        elif calibration_name == "reflectance":
            # Extract the values of calibration coefficients for the current channel
            chan_index = dataset_info["chan_solar_index"]
            isi = self.integrated_solar_irradiance[chan_index]
            calibrated_variable = self._calibrate_refl(variable, isi, self.earth_sun_distance)
            calibrated_variable.attrs = variable.attrs
        # >8 v1.0
        elif calibration_name == "unnormalized_reflectance":
            # Extract the values of calibration coefficients for the current channel
            chan_index = dataset_info["chan_solar_index"]
            isi = self.integrated_solar_irradiance[chan_index]
            calibrated_variable = self._calibrate_refl(variable, isi, self.earth_sun_distance)
            calibrated_variable.attrs = variable.attrs
        elif calibration_name == "radiance":
            calibrated_variable = variable
        elif calibration_name == "counts":
            calibrated_variable = self._calibrate_counts(variable)
        else:
            raise ValueError("Unknown calibration %s for dataset %s" % (calibration_name, dataset_info["name"]))

        return calibrated_variable

    def _perform_orthorectification(self, variable: xr.DataArray, orthorect_data_name: str) -> xr.DataArray:
        """Perform the orthorectification.

        Args:
            variable: xarray DataArray containing the dataset to correct for orthorectification.
            orthorect_data_name: name of the orthorectification correction data in the product.

        Returns:
            array containing the corrected values and all the original metadata.

        """
        try:
            orthorect_data = self[orthorect_data_name]
            # Convert the orthorectification delta values from meters to degrees
            # based on the simplified formula using mean Earth radius
            divisor = MEAN_EARTH_RADIUS
            if orthorect_data_name == "data/measurement_data/delta_lon_E_dem":
                divisor *= np.cos(np.radians(self.latitude))
            correction = np.degrees(orthorect_data / divisor)

            # Leave coordinates with invalid correction uncorrected.
            # This covers files from direct broadcast that do not contain correction data.
            variable += correction.fillna(0)

        except KeyError:
            logger.warning("Required dataset %s for orthorectification not available, skipping", orthorect_data_name)
        return variable

    @staticmethod
    def _calibrate_counts(variable: xr.DataArray) -> xr.DataArray:
        """Recover the digital numbers stored in the file.

        The channels are stored as scaled integers with a _FillValue. xarray applies
        scale_factor and add_offset when reading the netCDF and masks the fill pixels
        to NaN, so reverse the scaling, restore the fill value at the masked pixels and
        cast back to the stored integer type.

        Args:
            variable: xarray DataArray containing the scaled (radiance) values.

        Returns:
            array containing the counts, with ``_FillValue`` in its attributes.

        """
        encoding = variable.encoding
        original_dtype = encoding["dtype"]
        fill_value = encoding["_FillValue"]

        counts = ((variable - encoding["add_offset"]) / encoding["scale_factor"]).round()
        counts = counts.fillna(np.dtype(original_dtype).type(fill_value)).astype(original_dtype)
        counts.attrs = variable.attrs
        counts.attrs["_FillValue"] = int(fill_value)
        return counts

    @staticmethod
    def _calibrate_bt(radiance: np.ndarray, cw: float, a: float, b: float) -> np.ndarray:
        """Perform the calibration to brightness temperature.

        Args:
            radiance: xarray DataArray containing the radiance values.
            cw: center wavelength [μm].
            a: temperature coefficient [-].
            b: temperature coefficient [K].

        Returns:
            array containing the calibrated brightness temperature values.

        """
        log_expr = np.log(1.0 + C1 / ((cw ** 5) * radiance))
        bt_values = b + (a * C2 / (cw * log_expr))
        return bt_values

    @staticmethod
    def _calibrate_refl(radiance: np.ndarray, isi: float, sun_earth_distance: float) -> np.ndarray:
        """Perform the calibration to reflectance.

        Args:
            radiance: xarray DataArray containing the radiance values.
            isi: integrated solar irradiance [W/(m2 * μm)].
            sun_earth_distance: Earth-Sun distance [AU].

        Returns:
            array containing the calibrated reflectance values.

        """
        refl_values = (np.pi / isi) * radiance * 100.0 * sun_earth_distance ** 2
        return refl_values
