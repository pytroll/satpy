
"""Interface to MTG-FCI L1c NetCDF files.

This module defines the :class:`FCIL1cNCFileHandler` file handler, to
be used for reading Meteosat Third Generation (MTG) Flexible Combined
Imager (FCI) Level-1c data.  FCI flies
on the MTG Imager (MTG-I) series of satellites, with the first satellite (MTG-I1)
launched on the 13th of December 2022.
For more information about FCI, see `EUMETSAT`_.

To download data to be used with this reader, see `MTG data store guide`_.
For the Product User Guide (PUG) of the FCI L1c data, see `PUG`_.

Supported Data Variants
=======================

This reader currently supports Full Disk High Spectral Resolution Imagery
(FDHSI), High Spatial Resolution Fast Imagery (HRFI) data in full-disc ("FD") or in RSS ("Q4") scanning mode.

In addition, it also supports the L1C format for the African dissemination ("AF"), which is similar to the FD mode
but only chunks 5 to 32 are produced with masked data around Africa; see `AF PUG`_. The missing chunks are padded
to the full-disc by default as in the normal format. Users wanting to read the old African format previous to the
9/12/2026 facility update are advised to use satpy<=0.60.

Experimental support for special scans, e.g. with coverage "xx", is also given.

This reader supports data from both IDPF-I and IQT-I processing facilities.

.. note::

    If the user provides a list of both FDHSI and HRFI files from the same repeat cycle to the Satpy ``Scene``,
    Satpy will automatically read the channels from the source with the finest resolution,
    i.e. from the HRFI files for the vis_06, nir_22, ir_38, and ir_105 channels.
    If needed, the desired resolution can be explicitly requested using e.g.:
    ``scn.load(['vis_06'], resolution=1000)``.

Compressed Data
---------------

For reading compressed data, a decompression library is
needed. Either install the FCIDECOMP library (see `PUG`_), or the
``hdf5plugin`` package with::

    pip install hdf5plugin

or::

    conda install hdf5plugin -c conda-forge

.. note::

    If you use ``hdf5plugin``, make sure to add the line ``import hdf5plugin``
    at the top of your script.

Here's a common error when trying to read compressed data without one of
these plugins::

    RuntimeError: NetCDF: Filter error: undefined filter encountered


Geolocation
===========

Geolocation is based on information from the data files.  It uses:

    * From the shape of the data variable ``data/<channel>/measured/effective_radiance``,
      start and end line columns of current swath.
    * From the data variable ``data/<channel>/measured/x``, the x-coordinates
      for the grid, in radians (azimuth angle positive towards West).
    * From the data variable ``data/<channel>/measured/y``, the y-coordinates
      for the grid, in radians (elevation angle positive towards North).
    * From the attribute ``semi_major_axis`` on the data variable
      ``data/mtg_geos_projection``, the Earth equatorial radius
    * From the attribute ``inverse_flattening`` on the same data variable, the
      (inverse) flattening of the ellipsoid
    * From the attribute ``perspective_point_height`` on the same data
      variable, the geostationary altitude in the normalised geostationary
      projection
    * From the attribute ``longitude_of_projection_origin`` on the same
      data variable, the longitude of the projection origin
    * From the attribute ``sweep_angle_axis`` on the same, the sweep angle
      axis, see https://proj.org/operations/projections/geos.html

From the pixel centre angles in radians and the geostationary altitude, the
extremities of the lower left and upper right corners are calculated in units
of arc length in m.  This extent along with the number of columns and rows, the
sweep angle axis, and a dictionary with equatorial radius, polar radius,
geostationary altitude, and longitude of projection origin, are passed on to
``pyresample.geometry.AreaDefinition``, which then uses proj4 for the actual
geolocation calculations.

Image Orientation
-----------------

FCI scans south to north so that the native image orientation is "upside down"
(south up). By default Satpy preserves that orientation. You can flip the
image using the ``upper_right_corner`` keyword argument when loading datasets
(see :ref:`faq` for details).

.. code-block:: python

    scene.load(my_channels, upper_right_corner="NE")


Calibration
===========

The reading routine supports channel data in counts, radiances, and (depending
on channel) brightness temperatures or reflectances. The brightness temperature and reflectance calculation is based on
the formulas indicated in `PUG`_.
Radiance datasets are returned in units of radiance per unit wavenumber (mW m-2 sr-1 (cm-1)-1). Radiances can be
converted to units of radiance per unit wavelength (W m-2 um-1 sr-1) by multiplying with the
`radiance_unit_conversion_coefficient` dataset attribute.

Auxiliary Datasets
==================

For each channel, the reader also supports a number of auxiliary datasets, such as the pixel quality,
the index map and the related geometric and acquisition parameters: time,
subsatellite latitude, subsatellite longitude, platform altitude, subsolar latitude, subsolar longitude,
earth-sun distance, sun-satellite distance,  swath number, and swath direction.

All auxiliary data can be obtained by prepending the channel name such as
``"vis_04_pixel_quality"``.

.. warning::
    The API for the direct reading of pixel quality is temporary and likely to
    change.  Currently, for each channel, the pixel quality is available by
    ``<chan>_pixel_quality``.  In the future, they will likely all be called
    ``pixel_quality`` and disambiguated by a to-be-decided property in the
    `DataID`.

Acquisition Time
================

The pixels of a repeat cycle are observed over around 10 minutes. The
acquisition time of each pixel is available as the ``<chan>_time`` auxiliary
dataset, in seconds since 2000-01-01 00:00 UTC. The reader can also attach it
to the channels as a 2-D ``acq_time`` coordinate of ``datetime64`` values,
``NaT`` where it is missing, by passing ``add_acq_time=True``:

.. code-block:: python

    scene = satpy.Scene(filenames=filenames, reader="fci_l1c_nc", reader_kwargs={"add_acq_time": True})

The sun angles of the modifiers (sun zenith angle and Rayleigh corrections)
are then computed from the time of each pixel instead of the start time of
the repeat cycle, see :func:`satpy.modifiers.angles.get_angles`. The
coordinate is a lazy dask array, which is the reason why it is not added by
default: xarray has to compute it to compare the coordinates of two channels,
for example in arithmetic operations between channels that have not gone
through a Satpy compositor or modifier.

Memory Footprint
================

The FCI L1C reader has been optimized to load multiple channels as fast as
possible. This involves a lot of caching, which takes some extra time for Scene
creation and also increases the amount of memory allocated by the Scene itself,
even without loading any datasets.

The penalty is largest for single channel workflows. In this case it can help
to compute the data as soon as possible and delete the corresponding scene
object.

.. code-block:: python

    import gc

    channel_data = scene["ir_105"].compute()

    # Delete original scene to release memory. Run garbage collector to prevent
    # occasional segmentation faults, see
    # https://github.com/pytroll/satpy/issues/3144
    del scene
    gc.collect()

The number of dask workers also has an impact on the memory footprint, see :ref:`faq`.


.. _AF PUG: https://user.eumetsat.int/resources/user-guides/mtg-africa-data-service-guide  # noqa: E501
.. _PUG: https://user.eumetsat.int/resources/user-guides/mtg-fci-level-1c-data-guide  # noqa: E501
.. _EUMETSAT: https://user.eumetsat.int/resources/user-guides/mtg-fci-level-1c-data-guide  # noqa: E501
.. _MTG data store guide: https://user.eumetsat.int/resources/user-guides/data-store-mtg-data-access-guide  # noqa: E501
"""

from __future__ import absolute_import, division, print_function, unicode_literals

import datetime as dt
import logging
from functools import cached_property
from warnings import warn

import numpy as np
import xarray as xr
from netCDF4 import default_fillvals
from pyorbital.astronomy import sun_earth_distance_correction
from pyresample import geometry

import satpy
from satpy.readers.core._geos_area import get_geos_area_naming
from satpy.readers.core.eum import get_service_mode
from satpy.readers.core.fci import platform_name_translate
from satpy.readers.core.netcdf import NetCDF4FsspecFileHandler

logger = logging.getLogger(__name__)

# dict containing all available auxiliary data parameters to be read using the index map. Keys are the
# parameter name and values are the paths to the variable inside the netcdf
AUX_DATA = {
    "subsatellite_latitude": "state/platform/subsatellite_latitude",
    "subsatellite_longitude": "state/platform/subsatellite_longitude",
    "platform_altitude": "state/platform/platform_altitude",
    "subsolar_latitude": "state/celestial/subsolar_latitude",
    "subsolar_longitude": "state/celestial/subsolar_longitude",
    "earth_sun_distance": "state/celestial/earth_sun_distance",
    "sun_satellite_distance": "state/celestial/sun_satellite_distance",
    "time": "time",
    "swath_number": "data/swath_number",
    "swath_direction": "data/swath_direction",
}

HIGH_RES_GRID_INFO = {"fci_l1c_hrfi": {"grid_type": "500m",
                                       "grid_width": 22272},
                      "fci_l1c_fdhsi": {"grid_type": "1km",
                                        "grid_width": 11136},
                      }
LOW_RES_GRID_INFO = {"fci_l1c_hrfi": {"grid_type": "1km",
                                      "grid_width": 11136},
                     "fci_l1c_fdhsi": {"grid_type": "2km",
                                       "grid_width": 5568},
                     }


# The "time" auxiliary data are in seconds since this epoch
TIME_EPOCH = np.datetime64("2000-01-01T00:00:00", "ns")


def _seconds_since_epoch_to_datetime64(seconds):
    """Convert seconds since 2000-01-01 00:00 UTC to datetime64, with NaT for the invalid ones."""
    times = np.full(seconds.shape, np.datetime64("NaT", "ns"))
    valid = np.isfinite(seconds)
    times[valid] = TIME_EPOCH + np.round(seconds[valid] * 1e9).astype("timedelta64[ns]")
    return times


def _get_aux_data_name_from_dsname(dsname):
    aux_data_name = [key for key in AUX_DATA.keys() if key in dsname]
    if len(aux_data_name) > 0:
        return aux_data_name[0]

    return None


def _get_channel_name_from_dsname(dsname):
    # FIXME: replace by .removesuffix after we drop support for Python < 3.9
    if dsname.endswith("_pixel_quality"):
        channel_name = dsname[:-len("_pixel_quality")]
    elif dsname.endswith("_index_map"):
        channel_name = dsname[:-len("_index_map")]
    elif _get_aux_data_name_from_dsname(dsname) is not None:
        channel_name = dsname[:-len(_get_aux_data_name_from_dsname(dsname)) - 1]
    else:
        channel_name = dsname

    return channel_name


class FCIL1cNCFileHandler(NetCDF4FsspecFileHandler):
    """Class implementing the MTG FCI L1c Filehandler.

    This class implements the Meteosat Third Generation (MTG) Flexible
    Combined Imager (FCI) Level-1c NetCDF reader.
    It is designed to be used through the :class:`satpy.Scene <satpy.scene.Scene>`
    class using the :mod:`Scene.load <satpy.scene.Scene.load>` method with the reader
    ``"fci_l1c_nc"``.

    """
    def __init__(self, filename, filename_info, filetype_info,
                 clip_negative_radiances=None, add_acq_time=False, **kwargs):
        """Initialize file handler."""
        self.add_acq_time = add_acq_time
        kwargs.setdefault("cache_var_size", 0)
        kwargs.setdefault("open_strategy", "file_handle")
        super().__init__(filename, filename_info,
                         filetype_info,
                         **kwargs)
        logger.debug("Reading: {}".format(self.filename))
        logger.debug("Start: {}".format(self.start_time))
        logger.debug("End: {}".format(self.end_time))

        if self.filename_info["coverage"] == "Q4":
            # change the chunk number so that padding gets activated correctly for Q4, which corresponds to the upper
            # quarter of the disc
            self.filename_info["count_in_repeat_cycle"] += 28

        if self.filename_info["coverage"] == "xx":
            # add one to the chunk numbering to activate the padding mechanism for special scans (expected to have less
            # than 40 chunks, but still starting with 1)
            self.filename_info["count_in_repeat_cycle"] += 1

        if self.filename_info["facility_or_tool"] == "IQTI":
            self.is_iqt = True
        else:
            self.is_iqt = False

        if clip_negative_radiances is None:
            clip_negative_radiances = satpy.config.get("readers.clip_negative_radiances")
        self.clip_negative_radiances = clip_negative_radiances
        self._cache = {}

    @property
    def rc_period_min(self):
        """Get nominal repeat cycle duration."""
        if "Q4" in self.filename_info["coverage"]:
            return 2.5
        elif self.filename_info["coverage"] in ["FD", "AF"]:
            return 10
        else:
            logger.debug(f'Coverage "{self.filename_info['coverage']}" not recognised. '
                         f"Using observation times for nominal times.")
            return None


    @property
    def nominal_start_time(self):
        """Get nominal start time."""
        if self.rc_period_min is None:
            return self.filename_info["start_time"]
        else:
            rc_date = self.observation_start_time.replace(hour=0, minute=0, second=0, microsecond=0)
            return rc_date + dt.timedelta(
                minutes=(self.filename_info["repeat_cycle_in_day"] - 1) * self.rc_period_min)

    @property
    def nominal_end_time(self):
        """Get nominal end time."""
        if self.rc_period_min is None:
            return self.filename_info["end_time"]
        else:
            return self.nominal_start_time + dt.timedelta(minutes=self.rc_period_min)

    @property
    def observation_start_time(self):
        """Get observation start time."""
        return self.filename_info["start_time"]

    @property
    def observation_end_time(self):
        """Get observation end time."""
        return self.filename_info["end_time"]

    @property
    def start_time(self):
        """Get start time."""
        return self.nominal_start_time

    @property
    def end_time(self):
        """Get end time."""
        return self.nominal_end_time

    def get_channel_measured_group_path(self, channel):
        """Get the channel's measured group path."""
        if self.filetype_info["file_type"] == "fci_l1c_hrfi":
            channel += "_hr"
        measured_group_path = "data/{}/measured".format(channel)

        return measured_group_path

    def get_segment_position_info(self):
        """Get information about the size and the position of the segment inside the final image array.

        As the final array is composed by stacking segments vertically, the position of a segment
        inside the array is defined by the numbers of the start (lowest) and end (highest) row of the segment.
        The row numbering is assumed to start with 1.
        This info is used in the GEOVariableSegmentYAMLReader to compute optimal segment sizes for missing segments.

        Note: in the FCI terminology, a segment is actually called "chunk". To avoid confusion with the dask concept
        of chunk, and to be consistent with SEVIRI, we opt to use the word segment.

        """
        file_type = self.filetype_info["file_type"]
        vis_06_measured_path = self.get_channel_measured_group_path("vis_06")
        ir_105_measured_path = self.get_channel_measured_group_path("ir_105")
        segment_position_info = {
            HIGH_RES_GRID_INFO[file_type]["grid_type"]: {
                "start_position_row": self.get_and_cache_npxr(vis_06_measured_path + "/start_position_row").item(),
                "end_position_row": self.get_and_cache_npxr(vis_06_measured_path + "/end_position_row").item(),
                "segment_height": self.get_and_cache_npxr(vis_06_measured_path + "/end_position_row").item() -
                                  self.get_and_cache_npxr(vis_06_measured_path + "/start_position_row").item() + 1,
                "grid_width": HIGH_RES_GRID_INFO[file_type]["grid_width"]
            },
            LOW_RES_GRID_INFO[file_type]["grid_type"]: {
                "start_position_row": self.get_and_cache_npxr(ir_105_measured_path + "/start_position_row").item(),
                "end_position_row": self.get_and_cache_npxr(ir_105_measured_path + "/end_position_row").item(),
                "segment_height": self.get_and_cache_npxr(ir_105_measured_path + "/end_position_row").item() -
                                  self.get_and_cache_npxr(ir_105_measured_path + "/start_position_row").item() + 1,
                "grid_width": LOW_RES_GRID_INFO[file_type]["grid_width"]
            }
        }
        return segment_position_info

    def get_dataset(self, key, info=None):
        """Load a dataset."""
        logger.debug("Reading {} from {}".format(key["name"], self.filename))
        if "pixel_quality" in key["name"]:
            return self._get_dataset_quality(key, info=info)
        elif "index_map" in key["name"]:
            return self._get_dataset_index_map(key, info=info)
        elif _get_aux_data_name_from_dsname(key["name"]) is not None:
            return self._get_dataset_aux_data(key, info=info)
        elif any(lb in key["name"] for lb in {"vis_", "ir_", "nir_", "wv_"}):
            return self._get_dataset_measurand(key, info=info)
        else:
            raise ValueError("Unknown dataset key, not a channel, quality or auxiliary data: "
                             f"{key['name']:s}")

    def _get_dataset_measurand(self, key, info=None):
        """Load dataset corresponding to channel measurement.

        Load a dataset when the key refers to a measurand, whether uncalibrated
        (counts) or calibrated in terms of brightness temperature, radiance, or
        reflectance.
        """
        # Get the dataset
        # Get metadata for given dataset
        measured = self.get_channel_measured_group_path(key["name"])
        data = self[measured + "/effective_radiance"]

        attrs = dict(data.attrs).copy()
        info = info.copy()

        fv = attrs.pop(
            "_FillValue",
            default_fillvals.get(data.dtype.str[1:], np.float32(np.nan)))
        vr = attrs.get("valid_range", [np.float32(-np.inf), np.float32(np.inf)])
        if key["calibration"] == "counts":
            attrs["_FillValue"] = fv
            nfv = data.dtype.type(fv)
        else:
            nfv = np.float32(np.nan)
        data = data.where((data >= vr[0]) & (data <= vr[1]), nfv)

        res = self.calibrate(data, key)
        cleaned_attrs = self._set_and_cleanup_attributes(res.attrs, attrs, key, info)
        res.attrs = cleaned_attrs
        if self.add_acq_time:
            res.coords["acq_time"] = (res.dims, self._get_acq_time(key["name"]))
            res.coords["acq_time"].attrs["long_name"] = "Pixel acquisition time"
        return res

    def _get_acq_time(self, channel_name):
        """Get the acquisition time of the pixels of a channel as a dask array of datetime64."""
        seconds = self._get_aux_data(channel_name + "_time").data
        return seconds.map_blocks(_seconds_since_epoch_to_datetime64, dtype="datetime64[ns]",
                                  meta=np.array((), dtype="datetime64[ns]"))

    def _set_calibrated_data_attributes(self, resattrs, attrs, key):
        # For each channel, the effective_radiance contains in the
        # "ancillary_variables" attribute the value "pixel_quality".  In
        # FileYAMLReader._load_ancillary_variables, satpy will try to load
        # "pixel_quality" but is lacking the context from what group to load
        # it: in the FCI format, each channel group (data/<channel>/measured) has
        # its own data variable 'pixel_quality'.
        # Until we can have multiple pixel_quality variables defined (for
        # example, with https://github.com/pytroll/satpy/pull/1088), rewrite
        # the ancillary variable to include the channel. See also
        # https://github.com/pytroll/satpy/issues/1171.
        if "pixel_quality" in attrs["ancillary_variables"]:
            attrs["ancillary_variables"] = attrs["ancillary_variables"].replace(
                "pixel_quality", key["name"] + "_pixel_quality")
        else:
            raise ValueError(
                "Unexpected value for attribute ancillary_variables, "
                "which the FCI file handler intends to rewrite (see "
                "https://github.com/pytroll/satpy/issues/1171 for why). "
                f"Expected 'pixel_quality', got {attrs['ancillary_variables']:s}")

        resattrs.update(key.to_dict())

        # pre-calibration units no longer apply
        attrs.pop("units")
        resattrs.update(attrs)

        # remove unpacking parameters for calibrated data
        if key["calibration"] in ["brightness_temperature",
                                  # 8< v1.0
                                  "reflectance",
                                  # >8 v1.0
                                  "unnormalized_reflectance",
                                  "radiance"]:
            resattrs.pop("add_offset")
            resattrs.pop("warm_add_offset")
            resattrs.pop("scale_factor")
            resattrs.pop("warm_scale_factor")
            resattrs.pop("valid_range")
            # Some xarray versions can propagate _FillValue too:
            resattrs.pop("_FillValue", None)

        # remove attributes from original file which don't apply anymore
        resattrs.pop("long_name")
        return resattrs

    def _set_and_cleanup_attributes(self, resattrs, attrs=None, key=None, info=None):
        """Gather attributes for the result dataset and remove unwanted keys.

        Adds global attributes to all datasets.
        For measurand data, adds dataset-specific attributes.
        Ensures attributes from uncalibrated data (e.g. `_FillValue` from counts)
        are not propagated to the calibrated data.
        """
        if info is not None:
            resattrs.update(info)
        if None not in (attrs, key):
            resattrs = self._set_calibrated_data_attributes(resattrs, attrs, key)

        resattrs["platform_name"] = platform_name_translate.get(
            self["attr/platform"], self["attr/platform"])

        # Add time_parameter attributes
        resattrs["time_parameters"] = {
            "nominal_start_time": self.nominal_start_time,
            "nominal_end_time": self.nominal_end_time,
            "observation_start_time": self.observation_start_time,
            "observation_end_time": self.observation_end_time,
        }

        resattrs.update(self.orbital_param)
        return resattrs

    def get_iqt_parameters_lon_lat_alt(self):
        """Compute the orbital parameters for IQT data.

        Compute satellite_actual_longitude, satellite_actual_latitude, satellite_actual_altitude.
        """
        actual_subsat_lon = self.get_and_cache_npxr("data/mtg_geos_projection/attr/longitude_of_projection_origin")
        actual_subsat_lat = 0.0
        actual_sat_alt = self.get_and_cache_npxr("data/mtg_geos_projection/attr/perspective_point_height")
        logger.info("For IQT data, the following parameter is hardcoded:"
                    f" satellite_actual_latitude = {actual_subsat_lat}. "
                    "The following parameters are taken from the projection dictionary: "
                    f"satellite_actual_longitude = {actual_subsat_lon}, "
                    f"satellite_actual_altitude = {actual_sat_alt}")
        return actual_subsat_lon, actual_subsat_lat, actual_sat_alt

    def get_parameters_lon_lat_alt(self):
        """Compute the orbital parameters.

        Compute satellite_actual_longitude, satellite_actual_latitude, satellite_actual_altitude.
        """
        # The vectors are float32, averaged in float64 to avoid float32 rounding errors
        actual_subsat_lon = float(np.nanmean(self._get_aux_data_lut_vector("subsatellite_longitude"),
                                             dtype=np.float64))
        actual_subsat_lat = float(np.nanmean(self._get_aux_data_lut_vector("subsatellite_latitude"),
                                             dtype=np.float64))
        actual_sat_alt = float(np.nanmean(self._get_aux_data_lut_vector("platform_altitude"), dtype=np.float64))
        return actual_subsat_lon, actual_subsat_lat, actual_sat_alt

    @cached_property
    def orbital_param(self):
        """Compute the orbital parameters for the current segment."""
        if self.is_iqt:
            actual_subsat_lon, actual_subsat_lat, actual_sat_alt = self.get_iqt_parameters_lon_lat_alt()
        else:
            actual_subsat_lon, actual_subsat_lat, actual_sat_alt = self.get_parameters_lon_lat_alt()
        nominal_and_proj_subsat_lon = self.get_and_cache_npxr(
            "data/mtg_geos_projection/attr/longitude_of_projection_origin")
        nominal_and_proj_subsat_lat = 0.0
        nominal_and_proj_sat_alt = self.get_and_cache_npxr("data/mtg_geos_projection/attr/perspective_point_height")

        orb_param_dict = {
            "orbital_parameters": {
                "satellite_actual_longitude": actual_subsat_lon,
                "satellite_actual_latitude": actual_subsat_lat,
                "satellite_actual_altitude": actual_sat_alt,
                "satellite_nominal_longitude": nominal_and_proj_subsat_lon,
                "satellite_nominal_latitude": nominal_and_proj_subsat_lat,
                "satellite_nominal_altitude": nominal_and_proj_sat_alt,
                "projection_longitude": nominal_and_proj_subsat_lon,
                "projection_latitude": nominal_and_proj_subsat_lat,
                "projection_altitude": nominal_and_proj_sat_alt,
            }}

        return orb_param_dict

    def _get_dataset_quality(self, key, info=None):
        """Load a quality field for an FCI channel."""
        grp_path = self.get_channel_measured_group_path(_get_channel_name_from_dsname(key["name"]))
        dv_path = grp_path + "/pixel_quality"
        data = self[dv_path]
        cleaned_attrs = self._set_and_cleanup_attributes(data.attrs, key=key, info=info)
        data.attrs = cleaned_attrs
        return data

    def _get_dataset_index_map(self, key, info=None):
        """Load the index map for an FCI channel."""
        dsname = key["name"]
        grp_path = self.get_channel_measured_group_path(_get_channel_name_from_dsname(dsname))
        dv_path = grp_path + "/index_map"
        data = self[dv_path]

        data = data.where(data != data.attrs.get("_FillValue", 65535))
        cleaned_attrs = self._set_and_cleanup_attributes(data.attrs, info=info)
        data.attrs = cleaned_attrs
        return data

    def _get_aux_data_lut_vector(self, aux_data_name):
        """Load the lut vector of an auxiliary variable."""
        lut = self.get_and_cache_npxr(AUX_DATA[aux_data_name])
        fv = default_fillvals.get(lut.dtype.str[1:], np.nan)
        lut = lut.where(lut != fv)

        return lut

    @staticmethod
    def _getitem(block, lut):
        return lut[block.astype("uint16")]

    def _get_dataset_aux_data(self, key, info=None):
        """Get the auxiliary data arrays using the index map."""
        aux = self._get_aux_data(key["name"])
        cleaned_attrs = self._set_and_cleanup_attributes(aux.attrs, key=key, info=info)
        aux.attrs = cleaned_attrs
        return aux

    def _get_aux_data(self, dsname):
        # get index map
        index_map = self._get_dataset_index_map({"name": dsname})
        # subtract minimum of index variable (index_offset)
        index_map -= np.min(self.get_and_cache_npxr("index"))

        # get lut values from 1-d vector variable
        lut = self._get_aux_data_lut_vector(_get_aux_data_name_from_dsname(dsname))
        # assign lut values based on index map indices
        aux = index_map.data.map_blocks(self._getitem, lut.data, dtype=lut.data.dtype)
        aux = xr.DataArray(aux, dims=index_map.dims, attrs=index_map.attrs, coords=index_map.coords)

        # filter out out-of-disk values
        aux = aux.where(index_map >= 0)
        return aux

    def calc_area_extent(self, key):
        """Calculate area extent for a dataset."""
        # if a user requests a pixel quality or index map before the channel data, the
        # yaml-reader will ask the area extent of the pixel quality/index map field,
        # which will ultimately end up here
        channel_name = _get_channel_name_from_dsname(key["name"])
        # Get metadata for given dataset
        measured = self.get_channel_measured_group_path(channel_name)
        # Get start/end line and column of loaded swath.
        nlines, ncols = self[measured + "/effective_radiance/shape"]

        logger.debug("Channel {} resolution: {}".format(channel_name, ncols))
        logger.debug("Row/Cols: {} / {}".format(nlines, ncols))

        # Calculate full globe line extent
        h = self.get_and_cache_npxr("data/mtg_geos_projection/attr/perspective_point_height")

        extents = {}
        for coord in "xy":
            coord_radian = self.get_and_cache_npxr(measured + "/{:s}".format(coord))

            coord_radian_num = coord_radian[:] * coord_radian.attrs["scale_factor"] + coord_radian.attrs["add_offset"]

            # FCI defines pixels by centroids (see PUG), while pyresample
            # defines corners as lower left corner of lower left pixel, upper right corner of upper right pixel
            # (see https://pyresample.readthedocs.io/en/latest/geo_def.html).
            # Therefore, half a pixel (i.e. half scale factor) needs to be added in each direction.

            # The grid origin is in the South-West corner.
            # Note that the azimuth angle (x) is defined as positive towards West (see PUG - Level 1c Reference Grid)
            # The elevation angle (y) is defined as positive towards North as per usual convention. Therefore:
            # The values of x go from positive (West) to negative (East) and the scale factor of x is negative.
            # The values of y go from negative (South) to positive (North) and the scale factor of y is positive.

            # South-West corner (x positive, y negative)
            first_coord_radian = coord_radian_num[0] - coord_radian.attrs["scale_factor"] / 2
            # North-East corner (x negative, y positive)
            last_coord_radian = coord_radian_num[-1] + coord_radian.attrs["scale_factor"] / 2

            # convert to arc length in m
            first_coord = first_coord_radian * h  # arc length in m
            last_coord = last_coord_radian * h

            # the .item() call is needed with the h5netcdf backend, see
            # https://github.com/pytroll/satpy/issues/972#issuecomment-558191583
            # but we need to compute it first if this is dask
            try:
                first_coord = first_coord.compute()
                last_coord = last_coord.compute()
            except AttributeError:  # not a dask.array
                pass

            extents[coord] = (first_coord.item(), last_coord.item())

        # For the final extents, take into account that the image is upside down (lower line is North), and that
        # East is defined as positive azimuth in Proj, so we need to multiply by -1 the azimuth extents.

        # lower left x: west-ward extent: first coord of x, multiplied by -1 to account for azimuth orientation
        # lower left y: north-ward extent: last coord of y
        # upper right x: east-ward extent: last coord of x, multiplied by -1 to account for azimuth orientation
        # upper right y: south-ward extent: first coord of y
        area_extent = (-extents["x"][0], extents["y"][1], -extents["x"][1], extents["y"][0])

        return area_extent, nlines, ncols

    def get_area_def(self, key):
        """Calculate on-fly area definition for a dataset in geos-projection."""
        # assumption: channels with same resolution should have same area
        # cache results to improve performance
        if key["resolution"] in self._cache:
            return self._cache[key["resolution"]]

        a = self.get_and_cache_npxr("data/mtg_geos_projection/attr/semi_major_axis")
        h = self.get_and_cache_npxr("data/mtg_geos_projection/attr/perspective_point_height")
        rf = self.get_and_cache_npxr("data/mtg_geos_projection/attr/inverse_flattening")
        lon_0 = self.get_and_cache_npxr("data/mtg_geos_projection/attr/longitude_of_projection_origin")
        sweep = str(self.get_and_cache_npxr("data/mtg_geos_projection/attr/sweep_angle_axis"))

        area_extent, nlines, ncols = self.calc_area_extent(key)
        logger.debug("Calculated area extent: {}"
                     .format("".join(str(area_extent))))

        # use a (semi-major axis) and rf (reverse flattening) to define ellipsoid as recommended by EUM (see PUG)
        proj_dict = {"a": a,
                     "lon_0": lon_0,
                     "h": h,
                     "rf": rf,
                     "proj": "geos",
                     "units": "m",
                     "sweep": sweep}

        area_naming_input_dict = {"platform_name": "mtg",
                                  "instrument_name": "fci",
                                  "resolution": int(key["resolution"])
                                  }
        area_naming = get_geos_area_naming({**area_naming_input_dict,
                                            **get_service_mode("fci", lon_0)})

        area = geometry.AreaDefinition(
            area_naming["area_id"],
            area_naming["description"],
            "",
            proj_dict,
            ncols,
            nlines,
            area_extent)

        self._cache[key["resolution"]] = area
        return area

    def calibrate(self, data, key):
        """Calibrate data."""
        if key["calibration"] in ["brightness_temperature",
                                  # 8< v1.0
                                  "reflectance",
                                  # >8 v1.0
                                  "unnormalized_reflectance",
                                  "radiance"]:
            data = self.calibrate_counts_to_physical_quantity(data, key)
        elif key["calibration"] != "counts":
            logger.error(
                "Received unknown calibration key.  Expected "
                "'brightness_temperature', "
                # 8< v1.0
                "'reflectance', "
                # >8 v1.0
                "'radiance', 'unnormalized_reflectance' or 'counts', got "
                + key["calibration"] + ".")

        return data

    def calibrate_counts_to_physical_quantity(self, data, key):
        """Calibrate counts to radiances, brightness temperatures, or reflectances."""
        # counts to radiance scaling

        data = self.calibrate_counts_to_rad(data, key)

        if key["calibration"] == "brightness_temperature":
            data = self.calibrate_rad_to_bt(data, key)
        elif key["calibration"] in [
                # 8< v1.0
                "reflectance",
                # >8 v1.0
                "unnormalized_reflectance"]:
            # 8< v1.0
            if key["calibration"] == "reflectance":
                warn(
                    "The 'reflectance' calibration for FCI L1b is missing Solar Zenith Angle (SZA) "
                    "normalization and is actually unnormalized reflectance. To reflect this, "
                    "'reflectance' is deprecated; please use 'unnormalized_reflectance' instead. "
                    "The underlying data remain identical.",
                    DeprecationWarning,
                    stacklevel=2)
            # >8 v1.0
            data = self.calibrate_rad_to_refl(data, key)

        return data

    def calibrate_counts_to_rad(self, data, key):
        """Calibrate counts to radiances."""
        if self.clip_negative_radiances:
            data = self._clipneg(data)
        if key["name"] == "ir_38":
            data = xr.where(((2 ** 12 - 1 < data) & (data <= 2 ** 13 - 1)),
                            (data * data.attrs.get("warm_scale_factor", 1) +
                             data.attrs.get("warm_add_offset", 0)),
                            (data * data.attrs.get("scale_factor", 1) +
                             data.attrs.get("add_offset", 0))
                            )
        else:
            data = (data * data.attrs.get("scale_factor", 1) +
                    data.attrs.get("add_offset", 0))

        measured = self.get_channel_measured_group_path(key["name"])
        data.attrs.update({"radiance_unit_conversion_coefficient":
                               self.get_and_cache_npxr(measured + "/radiance_unit_conversion_coefficient")})
        return data

    @staticmethod
    def _clipneg(data):
        """Clip counts to avoid negative radiances."""
        lo = -data.attrs.get("add_offset", 0) // data.attrs.get("scale_factor", 1) + 1
        return data.where((~data.notnull())|(data>=lo), lo)

    def calibrate_rad_to_bt(self, radiance, key):
        """IR channel calibration."""
        # using the method from PUG section Converting from Effective Radiance to Brightness Temperature for IR Channels
        measured = self.get_channel_measured_group_path(key["name"])

        vc = self.get_and_cache_npxr(measured + "/radiance_to_bt_conversion_coefficient_wavenumber").astype(np.float32)

        a = self.get_and_cache_npxr(measured + "/radiance_to_bt_conversion_coefficient_a").astype(np.float32)
        b = self.get_and_cache_npxr(measured + "/radiance_to_bt_conversion_coefficient_b").astype(np.float32)

        c1 = self.get_and_cache_npxr(measured + "/radiance_to_bt_conversion_constant_c1").astype(np.float32)
        c2 = self.get_and_cache_npxr(measured + "/radiance_to_bt_conversion_constant_c2").astype(np.float32)

        for v in (vc, a, b, c1, c2):
            if v == v.attrs.get("_FillValue",
                                default_fillvals.get(v.dtype.str[1:])):
                logger.error(
                    "{:s} set to fill value, cannot produce "
                    "brightness temperatures for {:s}.".format(
                        v.attrs.get("long_name",
                                    "at least one necessary coefficient"),
                        measured))
                return radiance * np.float32(np.nan)

        nom = c2 * vc
        denom = a * np.log(1 + (c1 * vc ** np.float32(3.)) / radiance)

        res = nom / denom - b / a
        return res

    def calibrate_rad_to_refl(self, radiance, key):
        """VIS channel calibration."""
        measured = self.get_channel_measured_group_path(key["name"])

        cesi = self.get_and_cache_npxr(measured + "/channel_effective_solar_irradiance").astype(np.float32)

        if cesi == cesi.attrs.get(
                "_FillValue", default_fillvals.get(cesi.dtype.str[1:])):
            logger.error(
                "channel effective solar irradiance set to fill value, "
                f"cannot produce {key['calibration'].name} for {measured}.")
            return radiance * np.float32(np.nan)
        sun_earth_distance = self._compute_sun_earth_distance
        res = 100 * radiance * np.float32(np.pi) * np.float32(sun_earth_distance) ** np.float32(2) / cesi
        return res

    @cached_property
    def _compute_sun_earth_distance(self) -> float:
        """Compute the sun_earth_distance."""
        if self.is_iqt:
            middle_time_diff = (self.observation_end_time - self.observation_start_time) / 2
            utc_date = self.observation_start_time + middle_time_diff
            sun_earth_distance = sun_earth_distance_correction(utc_date)
            logger.info(f"The value sun_earth_distance is set to {sun_earth_distance} AU.")
        else:
            # The distances are float32 values in km, which a float32 mean would be off by tens of km
            sun_earth_distance = np.nanmean(
                self._get_aux_data_lut_vector("earth_sun_distance"), dtype=np.float64) / 149597870.7  # [AU]
        return sun_earth_distance
