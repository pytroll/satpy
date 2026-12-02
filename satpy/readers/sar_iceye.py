#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Satpy developers
#
# This file is part of satpy.
#
# satpy is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# satpy is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE.  See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# satpy.  If not, see <http://www.gnu.org/licenses/>.
"""Reader for ICEYE SAR data in ground range (GRD products) in Cloud Optimized GeoTIFF format.

A GRD product is a GeoTIFF file with the amplitude of the detected signal for one polarization, the geolocation as
ground control points, and the description of the product as a json string in the ``ICEYE_PROPERTIES`` tag. The
json file delivered along the image has the same content and is not needed. The legacy GRD format (GeoTIFF with
xml metadata) is not supported.

The image is calibrated with the calibration factor of the product: ``sigma nought = factor * amplitude ** 2``,
relative to the ellipsoid. Beta nought and gamma are derived from it with the incidence angle on the ellipsoid, which
the product provides as a polynomial of the pixel position in range. If an amplitude mapping was applied to the
image to store a high dynamic range, it is reverted first. Note that ICEYE warns that the scan mode products are
not accurately calibrated. The product does not provide noise levels, so the data is not denoised.

The data is provided in the geometry of the acquisition, ie the image is not flipped to have north up or west left.
Depending on the version of the processor, the lines of the image are either along the range or along the flight
direction. Longitude and latitude arrays are interpolated from the ground control points, which are also provided in
the ``gcps`` attribute of these arrays, along with their ``crs``, such that the data can be saved to GeoTIFF without
resampling.

The files can be read from an archive or from a remote location through fsspec, but reading is then not done in
parallel.

Format description:
ICEYE Product Documentation, Data Products and Product Metadata
https://sar.iceye.com/latest/productspecification/dataproducts/
https://sar.iceye.com/latest/productFormats/metadata/
"""

import datetime as dt
import json
import os
from functools import cached_property

import dask.array as da
import numpy as np
import rasterio
import rioxarray
import xarray as xr

from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.core.remote import open_file_or_filename
from satpy.readers.core.sar import tie_points_to_lonlats
from satpy.utils import get_chunk_size_limit


def _parse_time(time_string):
    return dt.datetime.fromisoformat(time_string.strip().replace("Z", "+00:00")).replace(tzinfo=None)


class SARICEYEFileHandler(BaseFileHandler):
    """File handler for ICEYE GRD products in Cloud Optimized GeoTIFF format."""

    def __init__(self, filename, filename_info, filetype_info):
        """Initialize the file handler."""
        super().__init__(filename, filename_info, filetype_info)
        with rasterio.open(open_file_or_filename(self.filename, mode="rb")) as tiff_file:
            tags = tiff_file.tags()
            self._gcps, _ = tiff_file.gcps
            self.shape = tiff_file.shape
            self._block_shape = tiff_file.block_shapes[0]
        if "ICEYE_PROPERTIES" not in tags:
            raise ValueError(f"{self.filename} does not have the ICEYE_PROPERTIES tag. Is it a legacy GRD product?")
        self._properties = json.loads(tags["ICEYE_PROPERTIES"])
        self.polarization = self._properties["sar:polarizations"][0].lower()
        self.platform_name = self._properties["platform"]
        self.orbit_direction = self._properties["sat:orbit_state"].capitalize()
        self.resolution = float(self._properties["sar:pixel_spacing_range"])

    @property
    def start_time(self):
        """Start time of the acquisition."""
        return _parse_time(self._properties["start_datetime"])

    @property
    def end_time(self):
        """End time of the acquisition."""
        return _parse_time(self._properties["end_datetime"])

    @cached_property
    def chunks(self):
        """Chunks to use for the full resolution arrays, aligned with the blocks of the file."""
        previous_chunks = tuple(da.core.normalize_chunks(block_size, shape=(size,))[0]
                                for block_size, size in zip(self._block_shape, self.shape))
        return da.core.normalize_chunks("auto", shape=self.shape, dtype=np.float32,
                                        limit=get_chunk_size_limit(np.float32), previous_chunks=previous_chunks)

    @cached_property
    def _image(self):
        """Get the (lazy) image.

        Local files are read without lock, as the blocks are then decompressed in parallel.
        """
        file_or_filename = open_file_or_filename(self.filename, mode="rb")
        lock = False if isinstance(file_or_filename, (str, os.PathLike)) else None
        y_chunks, x_chunks = self.chunks
        data = rioxarray.open_rasterio(file_or_filename, chunks={"band": 1, "y": y_chunks, "x": x_chunks}, lock=lock)
        return data.data[0]

    @cached_property
    def _range_axis(self):
        """Find out if the range is along the lines (0) or the columns (1) of the image."""
        range_size = round(self._properties["iceye:extent_range"] / self._properties["sar:pixel_spacing_range"])
        return int(np.argmin(np.abs(np.array(self.shape) - range_size)))

    @cached_property
    def _lonlats(self):
        """Interpolate the ground control points to the full resolution longitudes and latitudes (lazily)."""
        tie_points = np.array([[gcp.row, gcp.col, gcp.x, gcp.y, gcp.z] for gcp in self._gcps])
        tie_points = tie_points[np.lexsort((tie_points[:, 1], tie_points[:, 0]))]
        lines = np.unique(tie_points[:, 0])
        pixels = np.unique(tie_points[:, 1])
        grid_shape = (lines.size, pixels.size)
        if lines.size * pixels.size != len(tie_points):
            raise ValueError("The ground control points are not on a regular grid.")
        longitudes, latitudes = tie_points_to_lonlats((lines, pixels), tie_points[:, 2].reshape(grid_shape),
                                                      tie_points[:, 3].reshape(grid_shape),
                                                      tie_points[:, 4].reshape(grid_shape), self.shape, self.chunks)
        return {"longitude": longitudes, "latitude": latitudes}

    def _get_calibration_factors(self, calibration):
        """Get the factors to calibrate the squared amplitude, for each pixel in range."""
        angles = np.deg2rad(np.polynomial.polynomial.polyval(np.arange(self.shape[self._range_axis]),
                                                             self._properties["iceye:incidence_angle_coeffs"]))
        factors = np.full(angles.shape, self._properties["iceye:calibration_factor"])
        if calibration == "gamma":
            factors /= np.cos(angles)
        elif calibration == "beta_nought":
            factors /= np.sin(angles)
        return factors.astype(np.float32)

    def _get_power_exponent(self):
        """Get the exponent to apply to the pixel values to get the squared amplitude, and the scale to revert."""
        mapping = self._properties.get("iceye:amplitude_mapping") or {}
        if mapping.get("function") != "power":
            return 2.0, 1.0
        parameters = mapping.get("parameters") or {}
        return 2.0 / parameters.get("exponent", 1.0), float(parameters.get("scale", 1.0))

    def get_dataset(self, dataid, ds_info):
        """Get the calibrated data, or its longitudes or latitudes."""
        if self.polarization != dataid["polarization"]:
            return None
        if dataid["name"] in self._lonlats:
            data = self._lonlats[dataid["name"]].copy(deep=False)
            data.attrs = {**ds_info, **data.attrs, "platform_name": self.platform_name}
            return data

        calibration = dataid["calibration"]
        quantity = dataid.get("quantity")
        to_db = getattr(quantity, "name", quantity) == "dB"
        image = self._image
        exponent, scale = self._get_power_exponent()
        factors = self._get_calibration_factors(getattr(calibration, "name", calibration)) / np.float32(scale ** 2)
        range_index = "yx"[self._range_axis]
        factors = da.from_array(factors, chunks=(image.chunks[self._range_axis],))
        data = da.blockwise(_calibrate, "yx", image, "yx", factors, range_index, exponent=exponent,
                            range_axis=self._range_axis, to_db=to_db, dtype=np.float32)
        attrs = {**ds_info, "units": "dB" if to_db else "1", "platform_name": self.platform_name,
                 "orbit_direction": self.orbit_direction}
        return xr.DataArray(data, dims=("y", "x"), attrs=attrs)

    def available_datasets(self, configured_datasets=None):
        """Set the resolution of the datasets and make only the polarization of the product available."""
        for is_avail, ds_info in (configured_datasets or []):
            if is_avail is not None:
                yield is_avail, ds_info
                continue
            ds_info = {**ds_info, "resolution": self.resolution}
            yield ds_info.get("polarization") == self.polarization, ds_info


def _calibrate(image, factors, exponent, range_axis, to_db):
    """Calibrate a block of the image.

    The image is the amplitude of the signal, possibly mapped with a power function, so it is raised to *exponent* to
    get the intensity. The pixels without data (0) are set to nan.
    """
    data = image.astype(np.float32)
    data[image == 0] = np.nan
    if exponent == 2:
        np.square(data, out=data)
    else:
        np.power(data, np.float32(exponent), out=data)
    data *= factors[:, np.newaxis] if range_axis == 0 else factors
    if to_db:
        np.log10(data, out=data)
        data *= np.float32(10)
    return data
