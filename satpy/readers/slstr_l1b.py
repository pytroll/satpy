
"""SLSTR L1b reader."""

import logging
import os
import re
import warnings

import dask.array as da
import numpy as np
import xarray as xr

from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.utils import get_legacy_chunk_size

logger = logging.getLogger(__name__)

CHUNK_SIZE = get_legacy_chunk_size()

PLATFORM_NAMES = {"S3A": "Sentinel-3A",
                  "S3B": "Sentinel-3B",
                  "S3C": "Sentinel-3C",
                  "S3D": "Sentinel-3D"}

# These are the default channel adjustment factors.
# Defined in the product notice: S3.PN-SLSTR-L1.10
# https://user.eumetsat.int/s3/eup-strapi-media/S3_PN_SLSTR_L1_10_i1r0_SLSTR_L1_PB_SL_L1_004_05_00_fbf01b8813.pdf
CHANCALIB_FACTORS = {"S1_nadir": 0.97,
                     "S2_nadir": 0.98,
                     "S3_nadir": 0.98,
                     "S4_nadir": 1.0,
                     "S5_nadir": 1.11,
                     "S6_nadir": 1.13,
                     "S7_nadir": 1.0,
                     "S8_nadir": 1.0,
                     "S9_nadir": 1.0,
                     "S1_oblique": 0.94,
                     "S2_oblique": 0.95,
                     "S3_oblique": 0.95,
                     "S4_oblique": 1.0,
                     "S5_oblique": 1.04,
                     "S6_oblique": 1.07,
                     "S7_oblique": 1.0,
                     "S8_oblique": 1.0,
                     "S9_oblique": 1.0, }

def _open_dataset(filename, chunks, engine="netcdf4"):
    return xr.open_dataset(filename, engine=engine, decode_cf=True, mask_and_scale=True, chunks=chunks)


class NCSLSTRGeo(BaseFileHandler):
    """Filehandler for geo info."""

    def __init__(self, filename, filename_info, filetype_info, **kwargs):
        """Initialize the geo filehandler."""
        super(NCSLSTRGeo, self).__init__(filename, filename_info, filetype_info)
        self._nc = None
        self.engine = kwargs.get("engine", "netcdf4")
        self.user_calibration = kwargs.get("user_calibration", None)
        self.stripe = filename_info["stripe"]
        self.view = filename_info["view"]
        self._start_time = filename_info["start_time"]
        self._end_time = filename_info["end_time"]
        self.cache = {}

    @property
    def nc(self):
        """Helper function for loading netcdf dataset."""
        if self._nc is None:
            self._nc = _open_dataset(self.filename, {"columns": CHUNK_SIZE, "rows": CHUNK_SIZE}, engine=self.engine)
            self._nc = self._nc.rename({"columns": "x", "rows": "y"})
        return self._nc

    def get_dataset(self, key, info):
        """Load a dataset."""
        if self.stripe != key["stripe"].name or self.view != key["view"].name[0]:
            return

        logger.debug("Reading %s.", key["name"])
        file_key = info["file_key"].format(view=key["view"].name[0], stripe=key["stripe"].name)

        try:
            variable = self.nc[file_key]
        except KeyError:
            return

        info = info.copy()
        info.update(variable.attrs)
        variable.attrs = info
        return variable

    @property
    def start_time(self):
        """Get the start time."""
        return self._start_time
    @property
    def end_time(self):
        """Get the end time."""
        return self._end_time

class NCSLSTR1B(BaseFileHandler):
    """Filehandler for l1 SLSTR data.

    By default, the calibration factors recommended by EUMETSAT are applied.
    This is required as the SLSTR VIS channels are producing slightly incorrect
    radiances that require adjustment.
    Satpy uses the radiance corrections in S3.PN-SLSTR-L1.08, checked 11/03/2022.
    User-supplied coefficients can be passed via the `user_calibration` kwarg
    This should be a dict of channel names (such as `S1_nadir`, `S8_oblique`).

    For example::

        calib_dict = {'S1_nadir': 1.12}
        scene = satpy.Scene(filenames,
                            reader='slstr_l1b',
                            reader_kwargs={'user_calibration': calib_dict})

    Will multiply S1 nadir radiances by 1.12.
    """

    def __init__(self, filename, filename_info, filetype_info, **kwargs):
        """Initialize the SLSTR l1 data filehandler."""
        super(NCSLSTR1B, self).__init__(filename, filename_info, filetype_info)
        self._nc = None
        self._cal = None
        self.engine = kwargs.get("engine", "netcdf4")
        self.user_calibration = kwargs.get("user_calibration", None)
        self._indices = None
        self.baseline = filename_info["baseline"]
        self.channel = filename_info["dataset_name"]
        self.stripe = filename_info["stripe"]
        self._start_time = filename_info["start_time"]
        self._end_time = filename_info["end_time"]
        views = {"n": "nadir", "o": "oblique"}
        self.view = views[filename_info["view"]]
        self.platform_name = PLATFORM_NAMES[filename_info["mission_id"]]
        self.sensor = "slstr"

    @property
    def nc(self):
        """Helper function for loading netcdf dataset."""
        if self._nc is None:
            self._nc = _open_dataset(self.filename, {"columns": CHUNK_SIZE, "rows": CHUNK_SIZE}, engine=self.engine)
            self._nc = self._nc.rename({"columns": "x", "rows": "y"})
        return self._nc

    @property
    def cal(self):
        """Helper function for loading the calibration dataset."""
        if self._cal is None:
            filename = os.path.join(os.path.dirname(self.filename), "viscal.nc")
            self._cal = _open_dataset(filename, {"views": CHUNK_SIZE}, engine=self.engine)
        return self._cal

    @property
    def indices(self):
        """Helper function for loading the detector indices dataset."""
        if self._indices is None:
            filename = os.path.join(os.path.dirname(self.filename), "indices_{}{}.nc".format(self.stripe, self.view[0]))
            self._indices = _open_dataset(filename, {"columns": CHUNK_SIZE, "rows": CHUNK_SIZE}, engine=self.engine)
            self._indices = self._indices.rename({"columns": "x", "rows": "y"})
        return self._indices

    def _apply_radiance_adjustment(self, radiances):
        """Adjust SLSTR radiances with default or user supplied values."""
        chan_name = self.channel + "_" + self.view
        adjust_fac = None
        if self.user_calibration is not None:
            # If user supplied adjustment, use it.
            if chan_name in self.user_calibration:
                adjust_fac = self.user_calibration[chan_name]
        if adjust_fac is None:
            if chan_name in CHANCALIB_FACTORS:
                adjust_fac = CHANCALIB_FACTORS[chan_name]
            else:
                warnings.warn(
                    "Warning: No radiance adjustment supplied " +
                    "for channel " + chan_name,
                    stacklevel=3
                )
                return radiances
        return radiances * adjust_fac

    @staticmethod
    def _cal_rad(rad, didx, solar_flux=None):
        """Calibrate."""
        indices = np.isfinite(didx)
        rad[indices] /= solar_flux[didx[indices].astype(int)]
        return rad


    def get_dataset(self, key, info):
        """Load a dataset."""
        if (self.channel not in key["name"] or
                self.stripe != key["stripe"].name or
                self.view != key["view"].name):
            return
        logger.debug("Reading %s.", key["name"])
        chan_type = "BT" if key["calibration"] == "brightness_temperature" else "radiance"
        variable = self.nc[f"{self.channel}_{chan_type}_{self.stripe}{self.view[0]}"]

        # Processing baseline version 005 and above already include the radiance adjustment factor
        # Therefore, unless user supplies their own, do not apply here.
        radiances = variable.copy()
        if self.baseline < 5 or self.user_calibration is not None:
            radiances = self._apply_radiance_adjustment(radiances)
        units = variable.attrs["units"]

        if key["calibration"] in [
                # 8< v1.0
                "reflectance",
                # >8 v1.0
                "unnormalized_reflectance"]:
            # TODO take into account sun-earth distance
            solar_flux = self.cal[re.sub("_[^_]*$", "", key["name"]) + "_solar_irradiances"]
            d_index = self.indices["detector_{}{}".format(self.stripe, self.view[0])]
            idx = 0 if self.view[0] == "n" else 1  # 0: Nadir view, 1: oblique (check).
            radiances.data = da.map_blocks(
                self._cal_rad, radiances.data, d_index.data, solar_flux=solar_flux[:, idx].values)
            radiances *= np.pi * 100
            units = "%"
        # 8< v1.0
        if key["calibration"] == "reflectance":
            warnings.warn(
                "The 'reflectance' calibration for SLSTR L1b is missing Solar Zenith Angle (SZA) "
                "normalization and is actually unnormalized reflectance. To reflect this, "
                "'reflectance' is deprecated; please use 'unnormalized_reflectance' instead. "
                "The underlying data remains identical.",
                DeprecationWarning,
                stacklevel=2)
        # >8 v1.0

        info = info.copy()
        info.update(radiances.attrs)
        info.update(key.to_dict())
        info.update(dict(units=units,
                         platform_name=self.platform_name,
                         sensor=self.sensor,
                         view=self.view))

        radiances.attrs = info
        return radiances

    @property
    def start_time(self):
        """Get the start time."""
        return self._start_time
    @property
    def end_time(self):
        """Get the end time."""
        return self._end_time

class NCSLSTRAngles(BaseFileHandler):
    """Filehandler for angles."""

    def _loadcart(self, fname):
        """Load a cartesian file of appropriate type."""
        return _open_dataset(fname, {"columns": CHUNK_SIZE, "rows": CHUNK_SIZE}, engine=self.engine)

    def __init__(self, filename, filename_info, filetype_info, **kwargs):
        """Initialize the angles reader."""
        super(NCSLSTRAngles, self).__init__(filename, filename_info, filetype_info)
        self.engine = kwargs.get("engine", "netcdf4")
        self.user_calibration = kwargs.get("user_calibration", None)
        self._nc = None
        self._carta = None
        self._carti = None
        self._cartx = None
        self.platform_name = PLATFORM_NAMES[filename_info["mission_id"]]
        self.sensor = "slstr"
        self.view = filename_info["view"]
        self._start_time = filename_info["start_time"]
        self._end_time = filename_info["end_time"]
        self._carta_file = os.path.join(os.path.dirname(self.filename), "cartesian_a{}.nc".format(self.view[0]))
        self._carti_file = os.path.join(os.path.dirname(self.filename), "cartesian_i{}.nc".format(self.view[0]))
        self._cartx_file = os.path.join(os.path.dirname(self.filename), "cartesian_tx.nc")

    @property
    def nc(self):
        """Helper function for loading netcdf dataset."""
        if self._nc is None:
            self._nc = _open_dataset(self.filename, {"columns": CHUNK_SIZE, "rows": CHUNK_SIZE}, engine=self.engine)
        return self._nc

    @property
    def carta(self):
        """Helper function for loading the cartesian_a dataset."""
        if self._carta is None:
            self._carta = self._loadcart(self._carta_file)
        return self._carta

    @property
    def carti(self):
        """Helper function for loading the cartesian_i dataset."""
        if self._carti is None:
            self._carti = self._loadcart(self._carti_file)
        return self._carti

    @property
    def cartx(self):
        """Helper function for loading the cartesian_tx dataset."""
        if self._cartx is None:
            self._cartx = self._loadcart(self._cartx_file)
        return self._cartx

    @staticmethod
    def _interp_data(indata, full_grid, tie_grid, ds_name):
        """Interpolate data from tie point grid to full image grid."""
        from scipy.interpolate import RectBivariateSpline

        # Check if we are interpolating angles
        if "angle" in ds_name:
            # If we are interpolating the angles, we need to do so with the sine and cosine to prevent
            # interpolation artifacts such as values <0 or >360.
            indat = indata[:, ::-1]
            sin_angles = np.sin(np.radians(indat))
            cos_angles = np.cos(np.radians(indat))
            sin_interp = RectBivariateSpline(tie_grid[1], tie_grid[0], sin_angles)#, kx=1, ky=1)
            cos_interp = RectBivariateSpline(tie_grid[1], tie_grid[0], cos_angles)
            values_sin = sin_interp.ev(full_grid[1], full_grid[0])
            values_cos = cos_interp.ev(full_grid[1], full_grid[0])
            values = np.degrees(np.arctan2(values_sin, values_cos)) % 360
        else:
            # Otherwise, interpolate as normal.
            spl = RectBivariateSpline(tie_grid[1], tie_grid[0], indata[:, ::-1])#, kx=1, ky=1)
            values = spl.ev(full_grid[1], full_grid[0])
        return values


    def get_dataset(self, key, info):
        """Load a dataset."""
        if not key["view"].name.startswith(self.view[0]):
            return
        logger.debug("Reading %s.", key["name"])
        # Check if file_key is specified in the yaml
        file_key = info["file_key"].format(view=key["view"].name[0])

        variable = self.nc[file_key]
        l_step = self.nc.attrs.get("al_subsampling_factor", 1)
        c_step = self.nc.attrs.get("ac_subsampling_factor", 16)

        if key.get("resolution", 1000) == 500:
            l_step *= 2
            c_step *= 2

        if c_step != 1 or l_step != 1:
            logger.debug("Interpolating %s.", key["name"])
            # TODO: do it in cartesian coordinates ! pbs at date line and
            # possible
            tie_x = self.cartx["x_tx"].data[0, :][::-1]
            tie_y = self.cartx["y_tx"].data[:, 0]
            if key.get("resolution", 1000) == 500:
                full_x = self.carta["x_a" + self.view[0]].data
                full_y = self.carta["y_a" + self.view[0]].data
            else:
                full_x = self.carti["x_i" + self.view[0]].data
                full_y = self.carti["y_i" + self.view[0]].data

            variable = variable.fillna(0)
            variable.attrs["resolution"] = key.get("resolution", 1000)

            # Interpolate the data to the full image grid
            values = self._interp_data(variable.data,
                                       [full_x, full_y],
                                       [tie_x, tie_y],
                                       key["name"])

            variable = xr.DataArray(da.from_array(values, chunks=(CHUNK_SIZE, CHUNK_SIZE)),
                                    dims=["y", "x"], attrs=variable.attrs)

        variable.attrs["platform_name"] = self.platform_name
        variable.attrs["sensor"] = self.sensor

        if "units" not in variable.attrs:
            variable.attrs["units"] = "degrees"

        variable.attrs.update(key.to_dict())

        return variable

    @property
    def start_time(self):
        """Get the start time."""
        return self._start_time
    @property
    def end_time(self):
        """Get the end time."""
        return self._end_time


class NCSLSTRFlag(BaseFileHandler):
    """File handler for flags."""

    def __init__(self, filename, filename_info, filetype_info, **kwargs):
        """Initialize the flag reader."""
        super(NCSLSTRFlag, self).__init__(filename, filename_info, filetype_info)
        self.engine = kwargs.get("engine", "netcdf4")
        self.user_calibration = kwargs.get("user_calibration", None)
        self._nc = None
        self.stripe = filename_info["stripe"]
        views = {"n": "nadir", "o": "oblique"}
        self._start_time = filename_info["start_time"]
        self._end_time = filename_info["end_time"]
        self.view = views[filename_info["view"]]
        self.platform_name = PLATFORM_NAMES[filename_info["mission_id"]]
        self.sensor = "slstr"

    @property
    def nc(self):
        """Helper function for loading netcdf dataset."""
        if self._nc is None:
            self._nc = _open_dataset(self.filename, {"columns": CHUNK_SIZE, "rows": CHUNK_SIZE}, engine=self.engine)
            self._nc = self._nc.rename({"columns": "x", "rows": "y"})
        return self._nc

    def get_dataset(self, key, info):
        """Load a dataset."""
        if (self.stripe != key["stripe"].name or
                self.view != key["view"].name):
            return
        logger.debug("Reading %s.", key["name"])
        file_key = info["file_key"].format(view=key["view"].name[0],
                                           stripe=key["stripe"].name)
        variable = self.nc[file_key]

        info = info.copy()
        info.update(variable.attrs)
        info.update(key.to_dict())
        info.update(dict(platform_name=self.platform_name,
                         sensor=self.sensor))

        variable.attrs = info
        return variable

    @property
    def start_time(self):
        """Get the start time."""
        return self._start_time
    @property
    def end_time(self):
        """Get the end time."""
        return self._end_time
