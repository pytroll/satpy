"""Utilities shared by the SAR readers.

The radar measures the power it receives relative to the power it transmitted. The calibration converts this to
the radar cross section per unit area (sigma nought, beta nought and gamma, depending on the reference area), which
describes the surface independently of the distance and of the antenna. This is a ratio of powers (in m²/m², ie
dimensionless), and the SAR readers always provide it as such, never as an amplitude. The units are thus "1" for the
``natural`` quantity, and "dB" for the ``dB`` quantity, which is ten times the base 10 logarithm of the power ratio.
The digital numbers of the products can be either the amplitude or the power of the signal depending on the format,
and are converted to power before calibration.
"""

import datetime as dt
import os
import shutil
from contextlib import suppress

import dask.array as da
import defusedxml.ElementTree as ElementTree
import numpy as np
import rasterio
import rioxarray
import xarray as xr
from geotiepoints.geointerpolator import lonlat2xyz, xyz2lonlat
from geotiepoints.interpolator import MultipleSplineInterpolator

from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.core.remote import open_file_or_filename
from satpy.utils import get_chunk_size_limit


class ProductPartFileHandler(BaseFileHandler):
    """File handler for one of the files of a product described in another file, eg an image.

    The file handler of the file describing the product is to be passed as the (first) required file handler.
    """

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


def parse_time(time_string):
    """Parse a UTC time in ISO 8601 format to a naive datetime."""
    return dt.datetime.fromisoformat(time_string.strip().replace("Z", "+00:00")).replace(tzinfo=None)


def read_xml(filename):
    """Read an xml file and return its root element, with the namespaces removed from the tags."""
    file_or_filename = open_file_or_filename(filename, mode="rb")
    try:
        root = ElementTree.parse(file_or_filename).getroot()
    finally:
        with suppress(AttributeError):
            file_or_filename.close()
    for element in root.iter():
        element.tag = element.tag.rpartition("}")[2]
    return root


def block_aligned_chunks(shape, block_shape):
    """Get the chunks to use for an image of a given shape, aligned with the blocks of its file."""
    previous_chunks = tuple(da.core.normalize_chunks(block_size, shape=(size,))[0]
                            for block_size, size in zip(block_shape, shape))
    return da.core.normalize_chunks("auto", shape=shape, dtype=np.float32, limit=get_chunk_size_limit(np.float32),
                                    previous_chunks=previous_chunks)


def full_width_chunks(shape):
    """Get the chunks to use for an image of a given shape stored in strips, ie without splitting the lines."""
    return da.core.normalize_chunks(("auto", -1), shape=shape, dtype=np.float32,
                                    limit=get_chunk_size_limit(np.float32))


def open_geotiff(filename, chunks=None):
    """Open the first band of a GeoTIFF file as a (lazy) 2d data array with its georeferencing.

    The file is read without lock, such that its blocks can be read and decompressed in parallel.

    Files that are not on the local disk, eg members of an archive or remote files, are first read entirely to
    memory, once, and all the reading threads share this copy. This costs the size of the file in memory, but
    reading through a file object would make every thread hold its own copy of the file.

    Args:
        filename: the path or :class:`~satpy.readers.core.remote.FSFile` of the file to open.
        chunks: the (y, x) chunks to use. By default, chunks aligned with the blocks of the file are used.
    """
    path, memory_file = _get_gdal_path(filename)
    if chunks is None:
        with rasterio.open(path) as tiff_file:
            chunks = block_aligned_chunks(tiff_file.shape, tiff_file.block_shapes[0])
    y_chunks, x_chunks = chunks
    image = rioxarray.open_rasterio(path, chunks={"band": 1, "y": y_chunks, "x": x_chunks},
                                    lock=False).isel(band=0, drop=True)
    if memory_file is not None:
        # the copy of the file in memory has to live as long as the data can be computed
        image = image.copy(data=image.data.map_blocks(_keep_alive, resource=_MemoryFileHolder(memory_file),
                                                      dtype=image.dtype, meta=np.array((), dtype=image.dtype)))
    return image


def _get_gdal_path(filename):
    """Get a path GDAL can open for a file, along with the copy of the file in memory if one had to be made."""
    file_or_filename = open_file_or_filename(filename, mode="rb")
    if isinstance(file_or_filename, (str, os.PathLike)):
        return file_or_filename, None
    memory_file = rasterio.MemoryFile()
    try:
        shutil.copyfileobj(file_or_filename, memory_file, length=16 * 1024 * 1024)
    finally:
        file_or_filename.close()
    return memory_file.name, memory_file


class _MemoryFileHolder:
    """Holder to keep a file in memory referenced from a dask graph."""

    def __init__(self, memory_file):
        self._memory_file = memory_file

    def __dask_tokenize__(self):
        return self._memory_file.name

    def __del__(self):
        self._memory_file.close()


def _keep_alive(block, resource):
    """Return a block as is, the purpose being only to keep a reference to a resource in the dask graph."""
    return block


def get_calibration_and_quantity(dataid):
    """Get the names of the calibration and of the quantity requested in a data id."""
    calibration = dataid["calibration"]
    quantity = dataid.get("quantity")
    return getattr(calibration, "name", calibration), getattr(quantity, "name", quantity)


def digital_numbers_to_intensity(digital_numbers, invalid_value=0, exponent=2):
    """Convert digital numbers to (uncalibrated) intensity as 32 bits floats, with the invalid pixels set to nan.

    The result is always the intensity, ie the power of the signal. To that end, the digital numbers are raised to
    *exponent*: 2 when they are the amplitude of the signal, 1 when they are already its power.
    """
    data = digital_numbers.astype(np.float32)
    data[digital_numbers == invalid_value] = np.nan
    if exponent == 2:
        np.square(data, out=data)
    elif exponent != 1:
        np.power(data, np.float32(exponent), out=data)
    return data


def convert_to_decibels(data):
    """Convert an array of power values to decibels (ten times the base 10 logarithm), in place."""
    with np.errstate(divide="ignore"):
        np.log10(data, out=data)
    data *= data.dtype.type(10)
    return data


def calibrate_with_factors(digital_numbers, factors, to_intensity, to_db):
    """Calibrate a block of digital numbers by multiplying their intensity with factors.

    Args:
        digital_numbers: the block of digital numbers.
        factors: the calibration factors, broadcastable to the block.
        to_intensity: the function to convert the digital numbers to intensity, with the invalid pixels set to nan,
            eg :func:`digital_numbers_to_intensity`.
        to_db: whether to convert the result to decibels.
    """
    data = to_intensity(digital_numbers)
    data *= factors
    if to_db:
        convert_to_decibels(data)
    return data


def get_units(quantity):
    """Get the units of calibrated data for a quantity (natural or dB).

    The calibrated data is a power ratio, hence "1" for the natural quantity. The dB quantity is ten times the base
    10 logarithm of this power ratio.
    """
    return "dB" if quantity == "dB" else "1"


def set_resolution_and_available_polarizations(configured_datasets, resolution, polarizations):
    """Set the resolution of the datasets of a file handler and make only its polarizations available.

    This is to be used as the ``available_datasets`` method of file handlers for which the resolution of the data
    is known only when the file is read.
    """
    for is_avail, ds_info in (configured_datasets or []):
        if is_avail is not None:
            yield is_avail, ds_info
            continue
        ds_info = {**ds_info, "resolution": resolution}
        yield ds_info.get("polarization") in [None, *polarizations], ds_info


def grid_tie_points(tie_points):
    """Arrange geolocation tie points on their regular grid.

    Args:
        tie_points: the tie points as (line, pixel, longitude, latitude, altitude) tuples, in any order.

    Returns:
        A tuple of the 1d line and pixel coordinates of the grid, and a tuple of the 2d arrays of the longitudes,
        latitudes and altitudes of the tie points.
    """
    tie_points = np.array(tie_points, dtype=np.float64)
    tie_points = tie_points[np.lexsort((tie_points[:, 1], tie_points[:, 0]))]
    lines = np.unique(tie_points[:, 0])
    pixels = np.unique(tie_points[:, 1])
    if lines.size * pixels.size != len(tie_points):
        raise ValueError("The geolocation tie points are not on a regular grid.")
    return (lines, pixels), tuple(tie_points[:, index].reshape(lines.size, pixels.size) for index in (2, 3, 4))


def interpolate_tie_points(tie_points, tie_coordinates, fine_points, chunks):
    """Interpolate a regular grid of geolocation tie points to the full image.

    The interpolation is done lazily with 2d splines of order 2, in cartesian coordinates.

    Args:
        tie_points: tuple of the 1d line and pixel coordinates of the tie points grid.
        tie_coordinates: tuple of the 2d arrays of the longitudes, latitudes and altitudes of the tie points.
        fine_points: tuple of the 1d line and pixel coordinates to interpolate to.
        chunks: the chunks of the resulting arrays.

    Returns:
        A tuple of the longitudes, latitudes and altitudes as DataArrays.
    """
    tie_lons, tie_lats, tie_alts = tie_coordinates
    x, y, z = lonlat2xyz(tie_lons, tie_lats)
    interpolator = MultipleSplineInterpolator(tie_points, x, y, z, tie_alts, kx=2, ky=2)
    hx, hy, hz, altitudes = interpolator.interpolate(fine_points, chunks=chunks)
    longitudes, latitudes = xyz2lonlat(hx, hy, hz)

    return (xr.DataArray(longitudes, dims=["y", "x"]),
            xr.DataArray(latitudes, dims=["y", "x"]),
            xr.DataArray(altitudes, dims=["y", "x"]))


def tie_points_to_lonlats(tie_points, tie_coordinates, shape, chunks):
    """Get the full resolution longitudes and latitudes from a regular grid of tie points.

    The tie points are given for pixel centers, with the center of the first pixel of the image as (0, 0). The
    resulting (lazy) arrays carry the tie points as rasterio ground control points in their ``gcps`` attribute and
    the corresponding ``crs``, so that the data can be saved to eg GeoTIFF without resampling. Following the GDAL
    convention, the center of the first pixel is at (0.5, 0.5) in the ground control points.

    Args:
        tie_points: tuple of the 1d line and pixel coordinates of the tie points grid.
        tie_coordinates: tuple of the 2d arrays of the longitudes, latitudes and altitudes of the tie points.
        shape: the shape of the image.
        chunks: the chunks of the resulting arrays.

    Returns:
        A tuple of the longitudes and latitudes as DataArrays.
    """
    fine_points = [np.arange(size) for size in shape]
    longitudes, latitudes, _ = interpolate_tie_points(tie_points, tie_coordinates, fine_points, chunks)
    tie_lons, tie_lats, tie_alts = tie_coordinates
    lines, pixels = np.meshgrid(*tie_points, indexing="ij")
    gcps = [rasterio.control.GroundControlPoint(row=line + 0.5, col=pixel + 0.5, x=lon, y=lat, z=alt)
            for line, pixel, lon, lat, alt in zip(lines.ravel().tolist(), pixels.ravel().tolist(),
                                                  np.ravel(tie_lons).tolist(), np.ravel(tie_lats).tolist(),
                                                  np.ravel(tie_alts).tolist())]
    for coordinates in (longitudes, latitudes):
        coordinates.attrs = {"gcps": gcps, "crs": rasterio.crs.CRS.from_epsg(4326)}
    return longitudes, latitudes


def zero_doppler_geolocation(sat_states, slant_ranges, first_guess, ellipsoid_axes):
    """Locate points on the ellipsoid from their slant range and zero-Doppler satellite state.

    Each point is on the sphere centered on the satellite with the slant range as radius, on the plane perpendicular
    to the velocity of the satellite (zero Doppler), and on the ellipsoid. This system is solved with Newton
    iterations, starting from *first_guess*, which has to be on the side the radar is looking at.

    Args:
        sat_states: tuple of the positions and of the velocities of the satellite, as arrays of shape (n, 3), in
            earth-centered earth-fixed coordinates, in meters and meters per second.
        slant_ranges: array of the n distances between the satellite and the points, in meters.
        first_guess: array of shape (n, 3) of approximate positions of the points.
        ellipsoid_axes: tuple of the semi major and semi minor axes of the ellipsoid the points are on, in meters.
            For points at a given height above the reference ellipsoid, add this height to both axes.

    Returns:
        A tuple of the positions of the points in earth-centered earth-fixed coordinates as an array of shape
        (n, 3), and of the incidence angles at these points in degrees.
    """
    sat_positions, sat_velocities = sat_states
    semi_major_axis, semi_minor_axis = ellipsoid_axes
    points = np.array(first_guess, dtype=np.float64)
    inverse_square_axes = 1 / np.array([semi_major_axis, semi_major_axis, semi_minor_axis]) ** 2
    for _ in range(50):
        look_vectors = points - sat_positions
        residuals = np.stack([np.sum(look_vectors ** 2, axis=1) - slant_ranges ** 2,
                              np.sum(look_vectors * sat_velocities, axis=1),
                              np.sum(points ** 2 * inverse_square_axes, axis=1) - 1], axis=1)
        jacobian = np.stack([2 * look_vectors, sat_velocities, 2 * points * inverse_square_axes], axis=1)
        steps = np.linalg.solve(jacobian, residuals[..., np.newaxis])[..., 0]
        points -= steps
        if np.abs(steps).max() < 1e-4:
            break
    else:
        raise ValueError("The zero-Doppler geolocation did not converge.")

    normals = points * inverse_square_axes
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    to_satellite = sat_positions - points
    to_satellite /= np.linalg.norm(to_satellite, axis=1, keepdims=True)
    incidence_angles = np.rad2deg(np.arccos(np.sum(normals * to_satellite, axis=1)))
    return points, incidence_angles


def zero_doppler_incidence_angles(orbit, points, normals, first_guess_time):
    """Compute the incidence angles at given points from the orbit of the satellite.

    Each point is seen by the radar when it is on the plane perpendicular to the velocity of the satellite (zero
    Doppler), ie when the satellite is the closest to it. This time is found with Newton iterations.

    Args:
        orbit: the position of the satellite in earth-centered earth-fixed coordinates (in meters) as a function of
            time (in seconds), as a scipy piecewise polynomial (eg ``CubicHermiteSpline``).
        points: array of shape (..., 3) of the positions of the points, in the same coordinates.
        normals: array of shape (..., 3) of the unit vectors normal to the surface at these points.
        first_guess_time: approximate time at which the points are seen.

    Returns:
        A tuple of the incidence angles in degrees and of the zero-Doppler times of the points.
    """
    velocity = orbit.derivative()
    acceleration = velocity.derivative()
    times = np.full(points.shape[:-1], first_guess_time, dtype=np.float64)
    for _ in range(50):
        look_vectors = points - orbit(times)
        velocities = velocity(times)
        steps = (np.sum(look_vectors * velocities, axis=-1)
                 / (np.sum(look_vectors * acceleration(times), axis=-1) - np.sum(velocities ** 2, axis=-1)))
        times -= steps
        if np.abs(steps).max() < 1e-9:
            break
    else:
        raise ValueError("The search for the zero-Doppler times did not converge.")

    to_satellite = orbit(times) - points
    to_satellite /= np.linalg.norm(to_satellite, axis=-1, keepdims=True)
    incidence_angles = np.rad2deg(np.arccos(np.sum(normals * to_satellite, axis=-1)))
    return incidence_angles, times
