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
"""Utilities shared by the SAR readers."""

import numpy as np
import xarray as xr
from geotiepoints.geointerpolator import lonlat2xyz, xyz2lonlat
from geotiepoints.interpolator import MultipleSplineInterpolator


def change_quantity(data, quantity):
    """Change quantity to dB if needed."""
    if quantity == "dB":
        data.data = 10 * np.log10(data.data)
        data.attrs["units"] = "dB"
    else:
        data.attrs["units"] = "1"

    return data


def interpolate_tie_points(tie_points, tie_lons, tie_lats, tie_alts, fine_points, chunks):
    """Interpolate a regular grid of geolocation tie points to the full image.

    The interpolation is done lazily with 2d splines of order 2, in cartesian coordinates.

    Args:
        tie_points: tuple of the 1d line and pixel coordinates of the tie points grid.
        tie_lons: 2d array of the longitudes of the tie points.
        tie_lats: 2d array of the latitudes of the tie points.
        tie_alts: 2d array of the altitudes of the tie points.
        fine_points: tuple of the 1d line and pixel coordinates to interpolate to.
        chunks: the chunks of the resulting arrays.

    Returns:
        A tuple of the longitudes, latitudes and altitudes as DataArrays.
    """
    x, y, z = lonlat2xyz(tie_lons, tie_lats)
    interpolator = MultipleSplineInterpolator(tie_points, x, y, z, tie_alts, kx=2, ky=2)
    hx, hy, hz, altitudes = interpolator.interpolate(fine_points, chunks=chunks)
    longitudes, latitudes = xyz2lonlat(hx, hy, hz)

    return (xr.DataArray(longitudes, dims=["y", "x"]),
            xr.DataArray(latitudes, dims=["y", "x"]),
            xr.DataArray(altitudes, dims=["y", "x"]))
