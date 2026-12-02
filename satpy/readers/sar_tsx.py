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
"""Reader for TerraSAR-X, TanDEM-X and PAZ geocoded SAR data (GEC and EEC level 1b products).

A level 1b product is a directory named after the product, containing among others:

- ``<product name>.xml``: the description of the product, with the acquisition times, the calibration constants
  and the orbit of the satellite,
- ``IMAGEDATA/IMAGE_<polarization>_<beam>.tif``: one GeoTIFF file per polarization with the amplitude of the
  detected signal as 16 bits digital numbers.

Only the geocoded products are supported, ie the GEC (Geocoded Ellipsoid Corrected) and EEC (Enhanced Ellipsoid
Corrected) variants, for which the images are on a map projection (UTM or UPS). The data is thus provided with an
area definition and is not in the geometry of the acquisition.

The calibration constant of the product gives the radar brightness: ``beta nought = constant * digital number ** 2``.
Sigma nought and gamma are derived from it with the incidence angle: ``sigma nought = beta nought * sin(angle)`` and
``gamma = beta nought * tan(angle)``. The incidence angle is computed from the orbit of the satellite, relative to
the ellipsoid at the average height of the scene, ie the local slope of the terrain is not taken into account.

The thermal noise is removed by the processor for the radiometrically enhanced (RE) products, and also for some of
the spatially enhanced (SE) ones (see the ``noiseCorrectedFlag`` of the product). Nothing more is done about it here.

The files can be read from an archive or from a remote location through fsspec. Note however that reading a
compressed archive member, as in the ``.tar.gz`` archives these products are usually delivered in, is very slow
compared to reading the extracted file.

Format description:
TerraSAR-X Ground Segment Basic Product Specification Document
TX-GS-DD-3302, Issue 1.9, 09.10.2013
"""

import datetime as dt
from functools import cached_property

import dask.array as da
import numpy as np
import rioxarray
import xarray as xr
from pyproj import Transformer
from pyresample.geometry import AreaDefinition
from scipy.interpolate import CubicHermiteSpline

from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.core.remote import open_file_or_filename
from satpy.readers.core.sar import read_xml, zero_doppler_incidence_angles
from satpy.utils import get_chunk_size_limit

PLATFORM_NAMES = {"TSX-1": "TerraSAR-X", "TDX-1": "TanDEM-X", "PAZ-1": "PAZ"}
ANGLES_PER_DIMENSION = 33


def _parse_time(time_string):
    return dt.datetime.fromisoformat(time_string.strip().replace("Z", "+00:00")).replace(tzinfo=None)


class SARTSXProductFileHandler(BaseFileHandler):
    """File handler for the description (main xml annotation) of TerraSAR-X, TanDEM-X and PAZ level 1b products."""

    def __init__(self, filename, filename_info, filetype_info):
        """Initialize the file handler."""
        super().__init__(filename, filename_info, filetype_info)
        root = read_xml(self.filename)
        product_info = root.find("productInfo")
        self.product_variant = product_info.findtext("productVariantInfo/productVariant")
        if product_info.findtext("productVariantInfo/projection") != "MAP":
            raise NotImplementedError(f"Only geocoded products (GEC, EEC) are supported, not {self.product_variant}.")

        mission = product_info.findtext("missionInfo/mission")
        self.platform_name = PLATFORM_NAMES.get(mission, mission)
        self.orbit_direction = product_info.findtext("missionInfo/orbitDirection").capitalize()
        self.polarizations = [pol_layer.text.lower()
                              for pol_layer in product_info.iter("polLayer")
                              if pol_layer.text.lower() in ("hh", "hv", "vh", "vv")]
        self._start_time = _parse_time(product_info.findtext("sceneInfo/start/timeUTC"))
        self._end_time = _parse_time(product_info.findtext("sceneInfo/stop/timeUTC"))
        raster = product_info.find("imageDataInfo/imageRaster")
        self.shape = (int(raster.findtext("numberOfRows")), int(raster.findtext("numberOfColumns")))
        self.resolution = float(raster.findtext("rowSpacing"))
        self._average_height = float(product_info.findtext("sceneInfo/sceneAverageHeight"))
        self._calibration_factors = {constant.findtext("polLayer").lower(): float(constant.findtext("calFactor"))
                                     for constant in root.iter("calibrationConstant")}
        self._state_vectors = np.array(
            [[(_parse_time(state_vector.findtext("timeUTC")) - self._start_time).total_seconds(),
              *(float(state_vector.findtext(tag)) for tag in ("posX", "posY", "posZ", "velX", "velY", "velZ"))]
             for state_vector in root.iter("stateVec")])
        self._incidence_angles = {}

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

    def get_calibration_factor(self, polarization):
        """Get the factor to calibrate the squared digital numbers to beta nought."""
        return self._calibration_factors[polarization]

    def get_incidence_angles(self, area):
        """Compute the incidence angles on a coarse grid of the area.

        Returns:
            A tuple of the rows and the columns of the grid, and of the incidence angles in degrees.
        """
        if area not in self._incidence_angles:
            rows = np.linspace(0, area.height - 1, ANGLES_PER_DIMENSION)
            columns = np.linspace(0, area.width - 1, ANGLES_PER_DIMENSION)
            x_min, y_min, x_max, y_max = area.area_extent
            x_coords = x_min + (columns + 0.5) * (x_max - x_min) / area.width
            y_coords = y_max - (rows + 0.5) * (y_max - y_min) / area.height
            x_coords, y_coords = np.meshgrid(x_coords, y_coords)
            lons, lats = Transformer.from_crs(area.crs, "EPSG:4326", always_xy=True).transform(x_coords, y_coords)
            geodetic_to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
            points = np.stack(geodetic_to_ecef.transform(lons, lats, np.full_like(lons, self._average_height)),
                              axis=-1)
            lons, lats = np.deg2rad(lons), np.deg2rad(lats)
            normals = np.stack([np.cos(lats) * np.cos(lons), np.cos(lats) * np.sin(lons), np.sin(lats)], axis=-1)
            orbit = CubicHermiteSpline(self._state_vectors[:, 0], self._state_vectors[:, 1:4],
                                       self._state_vectors[:, 4:7])
            mid_time = (self._end_time - self._start_time).total_seconds() / 2
            angles, _ = zero_doppler_incidence_angles(orbit, points, normals, mid_time)
            self._incidence_angles[area] = (rows, columns, angles)
        return self._incidence_angles[area]

    def available_datasets(self, configured_datasets=None):
        """Set the resolution of the datasets and make only the polarizations of the product available."""
        for is_avail, ds_info in (configured_datasets or []):
            if is_avail is not None:
                yield is_avail, ds_info
                continue
            ds_info = {**ds_info, "resolution": self.resolution}
            yield ds_info.get("polarization") in [None, *self.polarizations], ds_info


class SARTSXMeasurementFileHandler(BaseFileHandler):
    """File handler for the image files of TerraSAR-X, TanDEM-X and PAZ geocoded level 1b products."""

    def __init__(self, filename, filename_info, filetype_info, product_fh):
        """Initialize the file handler."""
        super().__init__(filename, filename_info, filetype_info)
        self._product_fh = product_fh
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
    def _image(self):
        """Get the (lazy) image, with its georeferencing."""
        y_chunks, x_chunks = self._product_fh.chunks
        return rioxarray.open_rasterio(open_file_or_filename(self.filename, mode="rb"),
                                       chunks={"band": 1, "y": y_chunks, "x": x_chunks})

    @cached_property
    def _area(self):
        image = self._image
        variant = self._product_fh.product_variant
        return AreaDefinition(f"tsx_{variant.lower()}", f"Area of the {variant} product", "", image.rio.crs,
                              image.rio.width, image.rio.height, image.rio.bounds())

    def get_area_def(self, dsid):
        """Get the area definition of the image, if it is the one of the requested polarization."""
        if self.polarization != dsid["polarization"]:
            return None
        return self._area

    def get_dataset(self, dataid, ds_info):
        """Get the calibrated data."""
        if self.polarization != dataid["polarization"]:
            return None
        calibration = dataid["calibration"]
        calibration = getattr(calibration, "name", calibration)
        quantity = dataid.get("quantity")
        to_db = getattr(quantity, "name", quantity) == "dB"
        angle_factors = None
        if calibration != "beta_nought":
            rows, columns, angles = self._product_fh.get_incidence_angles(self._area)
            angles = np.deg2rad(angles)
            angle_factors = (rows, columns, np.sin(angles) if calibration == "sigma_nought" else np.tan(angles))
        data = da.map_blocks(_calibrate, self._image.data[0], dtype=np.float32, meta=np.array((), dtype=np.float32),
                             calibration_factor=self._product_fh.get_calibration_factor(self.polarization),
                             angle_factors=angle_factors, to_db=to_db)
        attrs = {**ds_info, "units": "dB" if to_db else "1", "platform_name": self._product_fh.platform_name,
                 "orbit_direction": self._product_fh.orbit_direction}
        return xr.DataArray(data, dims=("y", "x"), attrs=attrs)


def _calibrate(digital_numbers, calibration_factor, angle_factors, to_db, block_info=None):
    """Calibrate a block of digital numbers.

    The digital numbers are the amplitude of the signal, so they are squared to get the intensity. The pixels without
    data (0) are set to nan. The *angle_factors*, if any, are given as (rows, columns, factors) on a coarse grid of
    the image and are interpolated linearly to the pixels of the block.
    """
    data = digital_numbers.astype(np.float32)
    data[digital_numbers == 0] = np.nan
    np.square(data, out=data)
    data *= np.float32(calibration_factor)
    if angle_factors is not None:
        (first_row, end_row), (first_column, end_column) = block_info[0]["array-location"]
        data *= _interpolate(*angle_factors, np.arange(first_row, end_row), np.arange(first_column, end_column))
    if to_db:
        np.log10(data, out=data)
        data *= np.float32(10)
    return data


def _interpolate(grid_rows, grid_columns, grid, rows, columns):
    """Interpolate a coarse grid bilinearly to the given rows and columns."""
    along_columns = np.stack([np.interp(columns, grid_columns, grid_line) for grid_line in grid]).astype(np.float32)
    indices = np.clip(np.searchsorted(grid_rows, rows, side="right") - 1, 0, len(grid_rows) - 2)
    weights = (rows - grid_rows[indices]) / (grid_rows[indices + 1] - grid_rows[indices])
    weights = weights.astype(np.float32)[:, np.newaxis]
    return along_columns[indices] * (1 - weights) + along_columns[indices + 1] * weights
