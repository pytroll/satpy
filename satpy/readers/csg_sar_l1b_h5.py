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
"""Reader for COSMO-SkyMed Second Generation SAR data in ground range (DGM products).

A DGM (Detected Ground Multilook) product is an HDF5 file with the image in the ``IMG`` dataset, for one
polarization, and the description of the product as attributes.

Only calibrated products are supported, ie products for which the processor already applied the calibration constant
(``Calibration Constant Compensation Flag`` set to 1). The image is then the amplitude of the signal such that its
square is the backscattering coefficient sigma nought, relative to the ellipsoid. Beta nought and gamma are derived
from it with the incidence angle on the ellipsoid. The thermal noise is removed from these products by the processor
(``Noise Removal Flag``), so nothing more is done about it here.

The data is provided in the geometry of the acquisition, ie the image is not flipped to have north up or west left.
The product does not contain geolocation tie points, so the geolocation is computed for a grid of tie points from
the orbit of the satellite, the zero-Doppler time of the lines and the slant range of the columns, on the ellipsoid
(without terrain height, as for the corner coordinates provided in the product). Longitude and latitude arrays
are interpolated from these tie points, which are also provided as ground control points in the ``gcps`` attribute
of these arrays, along with their ``crs``, such that the data can be saved to GeoTIFF without resampling.

The files can be read from an archive or from a remote location through fsspec.

Format description:
COSMO-SkyMed Seconda Generazione: System and Products Description
CE-UOT-2021-002, Rev. A, 08/02/2021
https://www.asi.it/wp-content/uploads/2021/03/CSG-Mission-and-Products-Description-defpdf.pdf
"""

import datetime as dt
from functools import cached_property

import dask.array as da
import h5py
import numpy as np
import xarray as xr
from pyproj import Transformer
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.core.remote import open_file_or_filename
from satpy.readers.core.sar import tie_points_to_lonlats, zero_doppler_geolocation
from satpy.utils import get_chunk_size_limit

PLATFORM_NAMES = {"SSAR1": "CSG-1", "SSAR2": "CSG-2", "SSAR3": "CSG-3", "SSAR4": "CSG-4"}
TIE_POINTS_PER_DIMENSION = 21


def _decode(value):
    return value.decode() if isinstance(value, bytes) else value


def _parse_time(time_string):
    return dt.datetime.strptime(_decode(time_string)[:26], "%Y-%m-%d %H:%M:%S.%f")


class SARCSGFileHandler(BaseFileHandler):
    """File handler for COSMO-SkyMed Second Generation ground range products."""

    platform_names = PLATFORM_NAMES

    def __init__(self, filename, filename_info, filetype_info):
        """Initialize the file handler."""
        super().__init__(filename, filename_info, filetype_info)
        self._h5_file = h5py.File(open_file_or_filename(self.filename, mode="rb"), "r")
        self._image = self._get_image()
        root_attrs = self._h5_file.attrs
        self.shape = self._image.shape
        self.polarization = self._get_polarization().lower()
        satellite_id = _decode(root_attrs["Satellite ID"])
        self.platform_name = self.platform_names.get(satellite_id, satellite_id)
        self.orbit_direction = _decode(root_attrs["Orbit Direction"]).capitalize()
        self.resolution = float(self._image.attrs["Column Spacing"])
        self._reference_time = _parse_time(root_attrs["Reference UTC"])
        self._line_times = (float(self._image.attrs["Zero Doppler Azimuth First Time"]),
                            float(self._image.attrs["Zero Doppler Azimuth Last Time"]))

    def _get_image(self):
        """Get the image dataset of the file."""
        return self._h5_file["IMG"]

    def _get_polarization(self):
        """Get the polarization of the image."""
        return _decode(self._h5_file.attrs["Polarization"])

    def _get_rescaling(self):
        """Get the factor to get sigma nought from the power of the signal."""
        return 1 / float(self._image.attrs["Rescaling Factor"]) ** 2

    @property
    def start_time(self):
        """Start time of the acquisition."""
        return self._reference_time + dt.timedelta(seconds=min(self._line_times))

    @property
    def end_time(self):
        """End time of the acquisition."""
        return self._reference_time + dt.timedelta(seconds=max(self._line_times))

    @cached_property
    def chunks(self):
        """Chunks to use for the full resolution arrays, aligned with the chunks of the file."""
        return da.core.normalize_chunks("auto", shape=self.shape, dtype=np.float32,
                                        limit=get_chunk_size_limit(np.float32), previous_chunks=self._image.chunks)

    @cached_property
    def _tie_points(self):
        """Compute the geolocation and incidence angle of a regular grid of tie points.

        Returns:
            The line and pixel coordinates of the grid (1d), and the longitudes, latitudes and incidence angles of
            the tie points (2d).
        """
        root_attrs = self._h5_file.attrs
        projection = _decode(root_attrs["Projection ID"])
        if projection != "GROUND RANGE/AZIMUTH":
            raise NotImplementedError(f"Cannot compute the geolocation of data in {projection} projection.")
        lines = np.linspace(0, self.shape[0] - 1, TIE_POINTS_PER_DIMENSION)
        pixels = np.linspace(0, self.shape[1] - 1, TIE_POINTS_PER_DIMENSION)
        line_grid, pixel_grid = (grid.ravel() for grid in np.meshgrid(lines, pixels, indexing="ij"))

        orbit = CubicHermiteSpline(root_attrs["State Vectors Times"], root_attrs["ECEF Satellite Position"],
                                   root_attrs["ECEF Satellite Velocity"])
        first_line_time, last_line_time = self._line_times
        times = first_line_time + line_grid * (last_line_time - first_line_time) / (self.shape[0] - 1)
        slant_ranges = (root_attrs["Ground Projection Polynomial Reference Range"]
                        + np.polynomial.polynomial.polyval(
                            pixel_grid - root_attrs.get("Ground Projection Polynomial Reference Column", 0),
                            root_attrs["Ground to Slant Polynomial"]))

        geodetic_to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
        points, incidence_angles = zero_doppler_geolocation(
            orbit(times), orbit.derivative()(times), slant_ranges,
            self._interpolate_corners(line_grid, pixel_grid, geodetic_to_ecef),
            root_attrs["Ellipsoid Semimajor Axis"], root_attrs["Ellipsoid Semiminor Axis"])
        lons, lats, _ = geodetic_to_ecef.transform(*points.T, direction="INVERSE")
        grid_shape = (lines.size, pixels.size)
        return lines, pixels, lons.reshape(grid_shape), lats.reshape(grid_shape), incidence_angles.reshape(grid_shape)

    def _interpolate_corners(self, lines, pixels, geodetic_to_ecef):
        """Get approximate positions by interpolating linearly between the corners of the image."""
        def corner(name):
            lat, lon, height = self._image.attrs[f"{name} Geodetic Coordinates"]
            return np.array(geodetic_to_ecef.transform(lon, lat, height))

        line_fractions = (lines / (self.shape[0] - 1))[:, np.newaxis]
        pixel_fractions = (pixels / (self.shape[1] - 1))[:, np.newaxis]
        first_line = corner("Top Left") * (1 - pixel_fractions) + corner("Top Right") * pixel_fractions
        last_line = corner("Bottom Left") * (1 - pixel_fractions) + corner("Bottom Right") * pixel_fractions
        return first_line * (1 - line_fractions) + last_line * line_fractions

    @cached_property
    def _lonlats(self):
        """Interpolate the tie points to the full resolution longitudes and latitudes (lazily)."""
        lines, pixels, lons, lats, _ = self._tie_points
        longitudes, latitudes = tie_points_to_lonlats((lines, pixels), lons, lats, np.zeros_like(lons),
                                                      self.shape, self.chunks)
        return {"longitude": longitudes, "latitude": latitudes}

    @cached_property
    def _incidence_angles(self):
        """Get the incidence angle on the ellipsoid for each pixel of an image line, in radians.

        The variation of the incidence angle along the lines is small enough to be neglected.
        """
        _, pixels, _, _, incidence_angles = self._tie_points
        return np.deg2rad(CubicSpline(pixels, incidence_angles.mean(axis=0))(np.arange(self.shape[1])))

    def _get_calibration_factors(self, calibration):
        """Get the factors to get the calibrated data from the squared amplitude, for each pixel of an image line."""
        if self._h5_file.attrs["Calibration Constant Compensation Flag"] != 1:
            raise NotImplementedError("Cannot calibrate data without the calibration constant applied.")
        rescaling = self._get_rescaling()
        if calibration == "sigma_nought":
            factors = np.full(self.shape[1], rescaling)
        elif calibration == "gamma":
            factors = rescaling / np.cos(self._incidence_angles)
        else:
            factors = rescaling / np.sin(self._incidence_angles)
        return factors.astype(np.float32)

    def get_dataset(self, dataid, ds_info):
        """Get the calibrated data, or its longitudes or latitudes."""
        if self.polarization != dataid["polarization"]:
            return None
        if dataid["name"] in self._lonlats:
            data = self._lonlats[dataid["name"]].copy(deep=False)
            data.attrs = {**ds_info, **data.attrs, "platform_name": self.platform_name}
            return data

        image_scale = _decode(self._h5_file.attrs["Image Scale"])
        if image_scale not in ["LINEAR", "POWER"]:
            raise NotImplementedError(f"Cannot read images in {image_scale} scale.")
        calibration = dataid["calibration"]
        quantity = dataid.get("quantity")
        to_db = getattr(quantity, "name", quantity) == "dB"
        image = da.from_array(self._image, chunks=self.chunks)
        factors = da.from_array(self._get_calibration_factors(getattr(calibration, "name", calibration)),
                                chunks=(image.chunks[1],))
        data = da.blockwise(_calibrate, "yx", image, "yx", factors, "x",
                            invalid_value=self._h5_file.attrs["Invalid Value"], is_amplitude=image_scale == "LINEAR",
                            to_db=to_db, dtype=np.float32)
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


def _calibrate(image, factors, invalid_value, is_amplitude, to_db):
    """Calibrate a block of the image.

    The image is the amplitude of the signal, or its power. The invalid pixels are set to nan.
    """
    data = image.astype(np.float32)
    data[image == invalid_value] = np.nan
    if is_amplitude:
        np.square(data, out=data)
    data *= factors
    if to_db:
        with np.errstate(divide="ignore"):
            np.log10(data, out=data)
        data *= np.float32(10)
    return data
