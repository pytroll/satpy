#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2022-2026 Satpy developers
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
"""Reader for RADARSAT-2 SAR data in ground range (eg SGF, SCN, SCW).

A RADARSAT-2 product is a directory containing, among others:

- ``product.xml``: the description of the product, with the acquisition times and the geolocation tie points,
- ``imagery_<polarization>.tif``: one GeoTIFF file per polarization with the magnitude of the detected signal as
  16 bits digital numbers,
- ``lutBeta.xml``, ``lutSigma.xml`` and ``lutGamma.xml``: the look-up tables to calibrate the data to beta nought,
  sigma nought and gamma respectively. They contain one gain per pixel of an image line and an offset, such that
  the calibrated value is ``(digital number ** 2 + offset) / gain``.

The estimated noise level of the product, given in ``product.xml`` as a function of the pixel position in range for
each calibration, is subtracted from the calibrated data, and the result is clipped to 0. The noise levels are
nominally given for the first polarization of the product only, and are in that case used for all the polarizations.

The data is provided in the geometry of the acquisition, ie the image is not flipped to have north up or west
left. The geolocation is available as longitude and latitude arrays interpolated from the tie points of the
product, and the tie points themselves are provided as ground control points in the ``gcps`` attribute of these
arrays, along with their ``crs``, such that the data can be saved to GeoTIFF without resampling.

The files can be read from an archive or from a remote location through fsspec. Note however that reading a
compressed archive member is significantly slower than reading the extracted file.

Format description:
RADARSAT-2 PRODUCT FORMAT DEFINITION
RN-RP-51-2713
Issue 1/15:  OCT. 26, 2016
https://earth.esa.int/eogateway/documents/20142/0/Radarsat-2-Product-Format-Definition.pdf/1ca0cf1e-5a15-a29b-6187-9e5cb1650048
"""

import datetime as dt
from contextlib import suppress
from functools import cached_property

import dask.array as da
import defusedxml.ElementTree as ElementTree
import numpy as np
import rasterio
import rioxarray
import xarray as xr

from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.core.remote import open_file_or_filename
from satpy.readers.core.sar import interpolate_tie_points
from satpy.utils import get_chunk_size_limit


def _read_xml(filename):
    """Read the xml file and return its root element, with the namespaces removed from the tags."""
    file_or_filename = open_file_or_filename(filename, mode="rb")
    try:
        root = ElementTree.parse(file_or_filename).getroot()
    finally:
        with suppress(AttributeError):
            file_or_filename.close()
    for element in root.iter():
        element.tag = element.tag.rpartition("}")[2]
    return root


def _parse_time(time_string):
    return dt.datetime.fromisoformat(time_string.strip().replace("Z", "+00:00")).replace(tzinfo=None)


class SARRS02ProductFileHandler(BaseFileHandler):
    """File handler for the product description (product.xml) of RADARSAT-2 products."""

    def __init__(self, filename, filename_info, filetype_info):
        """Initialize the file handler."""
        super().__init__(filename, filename_info, filetype_info)
        root = _read_xml(self.filename)
        source = root.find("sourceAttributes")
        processing = root.find("imageGenerationParameters/sarProcessingInformation")
        raster = root.find("imageAttributes/rasterAttributes")

        self.platform_name = source.findtext("satellite")
        self.polarizations = source.findtext("radarParameters/polarizations").lower().split()
        self.orbit_direction = source.findtext("orbitAndAttitude/orbitInformation/passDirection")
        line_times = [_parse_time(processing.findtext("zeroDopplerTimeFirstLine")),
                      _parse_time(processing.findtext("zeroDopplerTimeLastLine"))]
        self._start_time = min(line_times)
        self._end_time = max(line_times)
        self.shape = (int(raster.findtext("numberOfLines")), int(raster.findtext("numberOfSamplesPerLine")))
        self.resolution = float(raster.findtext("sampledPixelSpacing"))
        self._tie_points = self._read_tie_points(root.find("imageAttributes/geographicInformation/geolocationGrid"))
        self._noise_levels = self._read_noise_levels(source.find("radarParameters"))

    @staticmethod
    def _read_tie_points(geolocation_grid):
        """Read the tie points as an array of (line, pixel, longitude, latitude, height) sorted by line and pixel."""
        tie_points = np.array([[float(tie_point.findtext(tag)) for tag in ("imageCoordinate/line",
                                                                           "imageCoordinate/pixel",
                                                                           "geodeticCoordinate/longitude",
                                                                           "geodeticCoordinate/latitude",
                                                                           "geodeticCoordinate/height")]
                               for tie_point in geolocation_grid.iter("imageTiePoint")])
        return tie_points[np.lexsort((tie_points[:, 1], tie_points[:, 0]))]

    @staticmethod
    def _read_noise_levels(radar_parameters):
        """Read the reference noise levels as (pixels, noise levels in dB) for each calibration and polarization."""
        noise_levels = {}
        for noise_level in radar_parameters.iter("referenceNoiseLevel"):
            calibration = noise_level.get("incidenceAngleCorrection").lower().replace(" ", "_")
            polarization = (noise_level.get("pole") or "").lower() or None
            values = np.array(noise_level.findtext("noiseLevelValues").split(), dtype=np.float64)
            pixels = (int(noise_level.findtext("pixelFirstNoiseValue"))
                      + int(noise_level.findtext("stepSize")) * np.arange(values.size))
            noise_levels[(calibration, polarization)] = (pixels, values)
        return noise_levels

    def get_noise_level(self, calibration, polarization):
        """Get the estimated noise level for each pixel of an image line, in the (linear) units of the calibration.

        The noise levels are interpolated linearly between the pixels they are provided for. If the product has no
        noise level for the polarization, the one that is not specific to a polarization is used. If the product has
        no noise level at all for the calibration, the noise level is 0.
        """
        noise_level = self._noise_levels.get((calibration, polarization)) or self._noise_levels.get((calibration, None))
        if noise_level is None:
            return np.zeros(self.shape[1], dtype=np.float32)
        pixels, values = noise_level
        return np.interp(np.arange(self.shape[1]), pixels, 10 ** (values / 10)).astype(np.float32)

    @property
    def start_time(self):
        """Start time of the acquisition."""
        return self._start_time

    @property
    def end_time(self):
        """End time of the acquisition."""
        return self._end_time

    @cached_property
    def chunks(self):
        """Chunks to use for the full resolution arrays.

        The lines are not split as the imagery is stored in strips.
        """
        return da.core.normalize_chunks(("auto", -1), shape=self.shape, dtype=np.float32,
                                        limit=get_chunk_size_limit(np.float32))

    @cached_property
    def gcps(self):
        """Ground control points of the product, using the center of the first pixel as (0.5, 0.5)."""
        return [rasterio.control.GroundControlPoint(row=line + 0.5, col=pixel + 0.5, x=lon, y=lat, z=height)
                for line, pixel, lon, lat, height in self._tie_points.tolist()]

    @cached_property
    def _lonlats(self):
        """Interpolate the tie points to the full resolution longitudes and latitudes (lazily)."""
        lines = np.unique(self._tie_points[:, 0])
        pixels = np.unique(self._tie_points[:, 1])
        grid_shape = (lines.size, pixels.size)
        if lines.size * pixels.size != len(self._tie_points):
            raise ValueError("The geolocation tie points are not on a regular grid.")
        fine_points = [np.arange(size) for size in self.shape]
        longitudes, latitudes, _ = interpolate_tie_points((lines, pixels),
                                                          self._tie_points[:, 2].reshape(grid_shape),
                                                          self._tie_points[:, 3].reshape(grid_shape),
                                                          self._tie_points[:, 4].reshape(grid_shape),
                                                          fine_points, self.chunks)
        return {"longitude": longitudes, "latitude": latitudes}

    def get_dataset(self, dataid, ds_info):
        """Get the longitudes or latitudes."""
        data = self._lonlats[dataid["name"]].copy(deep=False)
        data.attrs = {**ds_info, "gcps": self.gcps, "crs": rasterio.crs.CRS.from_epsg(4326),
                      "platform_name": self.platform_name}
        return data

    def available_datasets(self, configured_datasets=None):
        """Set the resolution of the datasets and make only the polarizations of the product available."""
        for is_avail, ds_info in (configured_datasets or []):
            if is_avail is not None:
                yield is_avail, ds_info
                continue
            ds_info = {**ds_info, "resolution": self.resolution}
            yield ds_info.get("polarization") in [None, *self.polarizations], ds_info


class SARRS02CalibrationFileHandler(BaseFileHandler):
    """File handler for the calibration look-up tables of RADARSAT-2 products."""

    def __init__(self, filename, filename_info, filetype_info, product_fh):
        """Initialize the file handler."""
        super().__init__(filename, filename_info, filetype_info)
        self._product_fh = product_fh

    @property
    def start_time(self):
        """Start time of the acquisition."""
        return self._product_fh.start_time

    @property
    def end_time(self):
        """End time of the acquisition."""
        return self._product_fh.end_time

    @cached_property
    def _lut(self):
        root = _read_xml(self.filename)
        gains = np.array(root.findtext("gains").split(), dtype=np.float32)
        return gains, float(root.findtext("offset"))

    @property
    def gains(self):
        """Gains of the look-up table, one per pixel of an image line."""
        return self._lut[0]

    @property
    def offset(self):
        """Offset of the look-up table."""
        return self._lut[1]


class SARRS02MeasurementFileHandler(BaseFileHandler):
    """File handler for the imagery files of RADARSAT-2 products."""

    def __init__(self, filename, filename_info, filetype_info, product_fh, cal_beta_fh, cal_sigma_fh, cal_gamma_fh):
        """Initialize the file handler."""
        super().__init__(filename, filename_info, filetype_info)
        self._product_fh = product_fh
        self._calibration_fhs = {"beta_nought": cal_beta_fh, "sigma_nought": cal_sigma_fh, "gamma": cal_gamma_fh}
        self.polarization = self.filename_info["polarization"].lower()

    @property
    def start_time(self):
        """Start time of the acquisition."""
        return self._product_fh.start_time

    @property
    def end_time(self):
        """End time of the acquisition."""
        return self._product_fh.end_time

    @cached_property
    def _digital_numbers(self):
        """Get the (lazy) digital numbers of the image."""
        y_chunks, x_chunks = self._product_fh.chunks
        data = rioxarray.open_rasterio(open_file_or_filename(self.filename, mode="rb"),
                                       chunks={"band": 1, "y": y_chunks, "x": x_chunks})
        return data.data[0]

    def get_dataset(self, dataid, ds_info):
        """Get the calibrated and denoised data."""
        if self.polarization != dataid["polarization"]:
            return None
        calibration = dataid["calibration"]
        calibration = getattr(calibration, "name", calibration)
        calibration_fh = self._calibration_fhs[calibration]
        quantity = dataid.get("quantity")
        to_db = getattr(quantity, "name", quantity) == "dB"
        digital_numbers = self._digital_numbers
        x_chunks = (digital_numbers.chunks[1],)
        gains = da.from_array(calibration_fh.gains, chunks=x_chunks)
        noise = da.from_array(self._product_fh.get_noise_level(calibration, self.polarization), chunks=x_chunks)
        data = da.blockwise(_calibrate_and_denoise, "yx", digital_numbers, "yx", gains, "x", noise, "x",
                            offset=calibration_fh.offset, to_db=to_db, dtype=np.float32)
        attrs = {**ds_info, "units": "dB" if to_db else "1", "platform_name": self._product_fh.platform_name,
                 "orbit_direction": self._product_fh.orbit_direction}
        return xr.DataArray(data, dims=("y", "x"), attrs=attrs)


def _calibrate_and_denoise(digital_numbers, gains, noise, offset, to_db):
    """Calibrate and denoise a block of digital numbers.

    The digital numbers are the magnitude of the signal, so they are squared to get the intensity. The noise is
    subtracted from the calibrated data, and the result is clipped to 0. The pixels without data (0) are set to nan.
    """
    data = digital_numbers.astype(np.float32)
    data[digital_numbers == 0] = np.nan
    np.square(data, out=data)
    if offset:
        data += np.float32(offset)
    data /= gains
    data -= noise
    np.maximum(data, 0, out=data)
    if to_db:
        with np.errstate(divide="ignore"):
            np.log10(data, out=data)
        data *= np.float32(10)
    return data
