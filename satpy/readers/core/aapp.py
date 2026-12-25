"""Common functionality for AAPP level-1 data readers."""

import datetime as dt
import logging

import numpy as np
import xarray as xr

from satpy.readers.core.file_handlers import BaseFileHandler

logger = logging.getLogger(__name__)


def create_xarray(arr):
    """Create an `xarray.DataArray`."""
    res = xr.DataArray(arr, dims=["y", "x"])
    return res


class AAPPL1BaseFileHandler(BaseFileHandler):
    """A base file handler for the AAPP level-1 formats."""

    def __init__(self, filename, filename_info, filetype_info):
        """Initialize AAPP level-1 file handler object."""
        super().__init__(filename, filename_info, filetype_info)

        self.channels = None
        self.units = None
        self.sensor = "unknown"

        self._data = None
        self._header = None
        self.area = None

        self._channel_names = []
        self._angle_names = []

    def _set_filedata_layout(self):
        """Set the file data type/layout."""
        self._header_offset = 0
        self._scan_type = np.dtype([("siteid", "<i2")])
        self._header_type = np.dtype([("siteid", "<i2")])

    @property
    def start_time(self):
        """Get the time of the first observation."""
        return dt.datetime(self._data["scnlinyr"][0], 1, 1) + dt.timedelta(
            days=int(self._data["scnlindy"][0]) - 1,
            milliseconds=int(self._data["scnlintime"][0]))

    @property
    def end_time(self):
        """Get the time of the final observation."""
        return dt.datetime(self._data["scnlinyr"][-1], 1, 1) + dt.timedelta(
            days=int(self._data["scnlindy"][-1]) - 1,
            milliseconds=int(self._data["scnlintime"][-1]))

    def _update_dataset_attributes(self, dataset, key, info):
        dataset.attrs.update({"platform_name": self.platform_name,
                              "sensor": self.sensor})
        dataset.attrs.update(key.to_dict())
        for meta_key in ("standard_name", "units"):
            if meta_key in info:
                dataset.attrs.setdefault(meta_key, info[meta_key])

    def _get_platform_name(self, platform_names_lookup):
        """Get the platform name from the file header."""
        self.platform_name = platform_names_lookup.get(self._header["satid"][0], None)
        if self.platform_name is None:
            raise ValueError("Unsupported platform ID: %d" % self._header["satid"][0])

    def read(self):
        """Read the data."""
        tic = dt.datetime.now()
        header = np.memmap(self.filename, dtype=self._header_type, mode="r", shape=(1, ))
        data = np.memmap(self.filename, dtype=self._scan_type, offset=self._header_offset, mode="r")
        logger.debug("Reading time %s", str(dt.datetime.now() - tic))

        self._header = header
        self._data = data

    def _calibrate_active_channel_data(self, key):
        """Calibrate active channel data only."""
        raise NotImplementedError("This should be implemented in the sub class")

    def get_dataset(self, key, info):
        """Get a dataset from the file."""
        if key["name"] in self._channel_names:
            dataset = self._calibrate_active_channel_data(key)
            if dataset is None:
                return None
        elif key["name"] in ["longitude", "latitude"]:
            dataset = self.navigate(key["name"])
            dataset.attrs = info
        elif key["name"] in self._angle_names:
            dataset = self.get_angles(key["name"])
        else:
            raise ValueError("Not a supported dataset: %s", key["name"])

        self._update_dataset_attributes(dataset, key, info)
        return dataset
