
"""Nowcasting SAF common PPS&Geo NetCDF/CF format reader.

References:
   - The NWCSAF GEO 2018 products documentation: http://www.nwcsaf.org/web/guest/archive

"""

import datetime as dt
import functools
import logging
import os

import dask.array as da
import numpy as np
import xarray as xr
from pyproj import CRS
from pyresample.geometry import AreaDefinition

from satpy.readers.core.file_handlers import BaseFileHandler
from satpy.readers.core.utils import unzip_file
from satpy.utils import get_chunk_size_limit

logger = logging.getLogger(__name__)

CHUNK_SIZE = get_chunk_size_limit()

V2025_PERSPECTIVE_POINT_HEIGHT = 35786400.0

SENSOR = {
    "NOAA-19": "avhrr-3",
    "NOAA-18": "avhrr-3",
    "NOAA-15": "avhrr-3",
    "Metop-A": "avhrr-3",
    "Metop-B": "avhrr-3",
    "Metop-C": "avhrr-3",
    "EOS-Aqua": "modis",
    "EOS-Terra": "modis",
    "Suomi-NPP": "viirs",
    "NOAA-20": "viirs",
    "NOAA-21": "viirs",
    "NOAA-22": "viirs",
    "NOAA-23": "viirs",
    "JPSS-1": "viirs",
    "Metop-SG-A1": "metimage",
    "Metop-SG-A2": "metimage",
    "Metop-SG-A3": "metimage",
    "GOES-16": "abi",
    "GOES-17": "abi",
    "Himawari-8": "ahi",
    "Himawari-9": "ahi",
    "Meteosat-12": "fci",
}


PLATFORM_NAMES = {
    "MSG1": "Meteosat-8",
    "MSG2": "Meteosat-9",
    "MSG3": "Meteosat-10",
    "MSG4": "Meteosat-11",
    "MTI1": "Meteosat-12",
    "GOES16": "GOES-16",
    "GOES17": "GOES-17",
}


class NcNWCSAF(BaseFileHandler):
    """NWCSAF PPS&Geo NetCDF reader."""

    def __init__(self, filename, filename_info, filetype_info):
        """Init method."""
        super(NcNWCSAF, self).__init__(filename, filename_info,
                                       filetype_info)

        self._unzipped = unzip_file(self.filename)
        if self._unzipped:
            self.filename = self._unzipped

        self.cache = {}

        self.nc = xr.open_dataset(self.filename,
                                  decode_cf=True,
                                  mask_and_scale=False,
                                  chunks=CHUNK_SIZE)

        self.nc = self._normalize_xy_dimensions(self.nc)

        self.sw_version = self.nc.attrs["source"]

        self.pps = False
        self.platform_name = None
        self.sensor = None
        self.file_key_prefix = filetype_info.get("file_key_prefix", "")

        self._set_platform_metadata()

        self.upsample_geolocation = functools.lru_cache(maxsize=1)(
            self._upsample_geolocation_uncached
        )

    @staticmethod
    def _normalize_xy_dimensions(nc):
        """Use x/y dimensions, preserving existing projected coordinates."""
        for old_dim, new_dim in (("nx", "x"), ("ny", "y")):
            if old_dim not in nc.dims:
                continue

            if new_dim in nc.coords:
                # Projected layout: x(nx) or y(ny) already supplies coordinates.
                nc = nc.swap_dims({old_dim: new_dim})
            else:
                # Native layout: rename the dimension and its coordinate, if any.
                nc = nc.rename({old_dim: new_dim})

        return nc

    def _set_platform_metadata(self):
        """Set platform meta data 'satellite_identifier' and and 'platform'."""
        try:
            sat_id = self.nc.attrs["satellite_identifier"]
        except KeyError:
            self.set_platform_and_sensor(platform_name=self.nc.attrs["platform"])
        else:
            if not isinstance(sat_id, str):
                sat_id = sat_id.astype(str)
            self.set_platform_and_sensor(sat_id=sat_id)

    def set_platform_and_sensor(self, **kwargs):
        """Set some metadata: platform_name, sensors, and pps (identifying PPS or Geo)."""
        try:
            # NWCSAF/Geo
            self.platform_name = PLATFORM_NAMES.get(kwargs["sat_id"], kwargs["sat_id"])
        except KeyError:
            # NWCSAF/PPS
            self.platform_name = kwargs["platform_name"]
            self.pps = True

        self.sensor = set([SENSOR.get(self.platform_name, "seviri")])

    def remove_timedim(self, var):
        """Remove time dimension from dataset."""
        if var.dims[0] == "time":
            data = var[0, :, :]
            data.attrs = var.attrs
            var = data
        return var

    def drop_xycoords(self, variable):
        """Drop x, y coords when y is scan line number."""
        try:
            if variable.coords["y"].attrs["long_name"] == "scan line number":
                return variable.drop_vars(["y", "x"])
        except KeyError:
            pass
        return variable

    def get_dataset(self, dsid, info):
        """Load a dataset."""
        dsid_name = dsid["name"]

        if dsid_name in self.cache:
            logger.debug("Get the data set from cache: %s.", dsid_name)
            return self.cache[dsid_name]

        if dsid_name in ("lon", "lat") and dsid_name not in self.nc:
            return self._get_generated_geolocation(dsid_name)

        logger.debug("Reading %s.", dsid_name)
        file_key = self._get_filekeys(dsid_name, info)
        variable = self.nc[file_key]
        variable = self.remove_timedim(variable)
        variable = self.scale_dataset(variable, info)
        variable = self.drop_xycoords(variable)

        self.get_orbital_parameters(variable)
        variable.attrs["start_time"] = self.start_time
        variable.attrs["end_time"] = self.end_time

        return variable

    def _get_generated_geolocation(self, dsid_name):
        """Get the genereated geolocation."""
        if self._has_reduced_geolocation():
            lon, lat = self.upsample_geolocation()
        elif self._has_cf_projection():
            lon, lat = self._get_lonlat_from_cf_projection()
        else:
            raise KeyError(
                f"No geolocation information available for {dsid_name!r}"
            )

        self.cache["lon"] = lon
        self.cache["lat"] = lat
        return self.cache[dsid_name]

    def _get_lonlat_from_cf_projection(self):
        """Generate longitude and latitude from a CF projected grid."""
        # Find a spatial variable carrying the grid mapping.
        variable = next(var for var in self.nc.data_vars.values() if "grid_mapping" in var.attrs)

        area = self._get_cf_area_def(self.remove_timedim(variable))

        lons, lats = area.get_lonlats()

        lon = xr.DataArray(lons, dims=("y", "x"), attrs={"standard_name": "longitude",
                                                         "long_name": "longitude",
                                                         "units": "degrees_east",
                                                         })

        lat = xr.DataArray(lats, dims=("y", "x"), attrs={"standard_name": "latitude",
                                                         "long_name": "latitude",
                                                         "units": "degrees_north",
                                                         })
        return lon, lat

    def get_orbital_parameters(self, variable):
        """Add satellite position metadata if available."""
        try:
            sat_lon = float(self.nc.attrs["sub-satellite_longitude"])
        except KeyError:
            return

        sat_lat = float(self.nc.attrs.get("satellite_nominal_latitude", 0.0))
        try:
            sat_alt = float(self.nc.attrs["satellite_nominal_altitude"])
        except KeyError:
            # Existing NWCSAF/GEO route
            try:
                gdal_params = dict(
                    elt.strip("+").split("=")
                    for elt in self.nc.attrs["gdal_projection"].split()
                )
                sat_alt = float(gdal_params["h"])
            except KeyError:
                return

        variable.attrs["orbital_parameters"] = {
            "satellite_nominal_longitude": sat_lon,
            "satellite_nominal_latitude": sat_lat,
            "satellite_nominal_altitude": sat_alt,
        }

    def _get_varname_in_file(self, info, info_type="file_key"):
        if isinstance(info[info_type], list):
            for key in info[info_type]:
                file_key = self.file_key_prefix + key
                if file_key in self.nc:
                    return file_key
        return self.file_key_prefix + info[info_type]

    def _get_filekeys(self, dsid_name, info):
        try:
            file_key = self._get_varname_in_file(info, info_type="file_key")
        except KeyError:
            file_key = dsid_name
        return file_key

    def scale_dataset(self, variable, info):
        """Scale the data set, applying the attributes from the netCDF file.

        The scale and offset attributes will then be removed from the resulting variable.
        """
        variable = remove_empties(variable)

        scale = variable.attrs.get("scale_factor", np.array(1, dtype=variable.dtype))
        offset = variable.attrs.get("add_offset", np.array(0, dtype=variable.dtype))
        if "_FillValue" in variable.attrs:
            variable.attrs["scaled_FillValue"] = variable.attrs["_FillValue"] * scale + offset
        if np.issubdtype((scale + offset).dtype, np.floating) or np.issubdtype(variable.dtype, np.floating):
            variable = self._mask_variable(variable)
        attrs = variable.attrs.copy()
        variable = variable * scale + offset
        variable.attrs = attrs
        if "valid_range" in variable.attrs:
            variable.attrs["valid_range"] = variable.attrs["valid_range"] * scale + offset

        variable.attrs.pop("add_offset", None)
        variable.attrs.pop("scale_factor", None)

        variable.attrs.update({"platform_name": self.platform_name,
                               "sensor": self.sensor})

        if not variable.attrs.get("standard_name", "").endswith("status_flag"):
            # TODO: do we really need to add units to everything ?
            variable.attrs.setdefault("units", "1")

        ancillary_names = variable.attrs.get("ancillary_variables", "")
        try:
            variable.attrs["ancillary_variables"] = ancillary_names.split()
        except AttributeError:
            pass

        if "palette_meanings" in variable.attrs:
            variable = self._prepare_variable_for_palette(variable, info)

        if "standard_name" in info:
            variable.attrs.setdefault("standard_name", info["standard_name"])
        variable = self._adjust_variable_for_legacy_software(variable)

        return variable

    @staticmethod
    def _mask_variable(variable):
        if "_FillValue" in variable.attrs:
            variable = variable.where(
                variable != variable.attrs["_FillValue"])
            variable.attrs["_FillValue"] = np.nan
        if "valid_range" in variable.attrs:
            variable = variable.where(
                variable <= variable.attrs["valid_range"][1])
            variable = variable.where(
                variable >= variable.attrs["valid_range"][0])
        if "valid_max" in variable.attrs:
            variable = variable.where(
                variable <= variable.attrs["valid_max"])
        if "valid_min" in variable.attrs:
            variable = variable.where(
                variable >= variable.attrs["valid_min"])
        return variable

    def _prepare_variable_for_palette(self, variable, info):
        try:
            so_dataset = self.nc[self._get_varname_in_file(info, info_type="scale_offset_dataset")]
        except KeyError:
            scale = 1
            offset = 0
            fill_value = 255
        else:
            scale = so_dataset.attrs["scale_factor"]
            offset = so_dataset.attrs["add_offset"]
            fill_value = so_dataset.attrs["_FillValue"]
        variable.attrs["palette_meanings"] = [int(val)
                                              for val in variable.attrs["palette_meanings"].split()]

        if fill_value not in variable.attrs["palette_meanings"] and "fill_value_color" in variable.attrs:
            variable.attrs["palette_meanings"] = [fill_value] + variable.attrs["palette_meanings"]
            variable = xr.DataArray(da.vstack((np.array(variable.attrs["fill_value_color"]), variable.data)),
                                    coords=variable.coords, dims=variable.dims, attrs=variable.attrs)
        val, idx = np.unique(variable.attrs["palette_meanings"], return_index=True)
        variable.attrs["palette_meanings"] = val * scale + offset
        variable = variable[idx]
        return variable

    def _adjust_variable_for_legacy_software(self, variable):
        if self.sw_version == "NWC/PPS version v2014" and variable.attrs.get("standard_name") == "cloud_top_altitude":
            # pps 2014 valid range and palette don't match
            variable.attrs["valid_range"] = (0., 9000.)
        if (self.sw_version == "NWC/PPS version v2014" and
                variable.attrs.get("long_name") == "RGB Palette for ctth_alti"):
            # pps 2014 palette has the nodata color (black) first
            variable = variable[1:, :]
        return variable

    def _upsample_geolocation_uncached(self):
        """Upsample the geolocation (lon,lat) from the tiepoint grid."""
        from geotiepoints import SatelliteInterpolator

        # Read the fields needed:
        col_indices = self.nc["nx_reduced"].values
        row_indices = self.nc["ny_reduced"].values
        lat_reduced = self.scale_dataset(self.nc["lat_reduced"], {})
        lon_reduced = self.scale_dataset(self.nc["lon_reduced"], {})

        shape = (self.nc["y"].shape[0], self.nc["x"].shape[0])
        cols_full = np.arange(shape[1])
        rows_full = np.arange(shape[0])

        satint = SatelliteInterpolator((lon_reduced.values, lat_reduced.values),
                                       (row_indices,
                                        col_indices),
                                       (rows_full, cols_full))

        lons, lats = satint.interpolate()
        lon = xr.DataArray(lons, attrs=lon_reduced.attrs, dims=["y", "x"])
        lat = xr.DataArray(lats, attrs=lat_reduced.attrs, dims=["y", "x"])
        lat = self.drop_xycoords(lat)
        lon = self.drop_xycoords(lon)
        return lon, lat

    def _get_cf_area_def(self, variable):
        """Get area definition from CF projection metadata."""
        grid_mapping_name = variable.attrs["grid_mapping"]
        grid_mapping = self.nc[grid_mapping_name]

        crs = CRS.from_cf(grid_mapping.attrs)

        x = self.nc["x"]
        y = self.nc["y"]

        dx = abs(float(x[1] - x[0])) / 2
        dy = abs(float(y[1] - y[0])) / 2

        area_extent = (float(x.min()) - dx, float(y.min()) - dy,
                       float(x.max()) + dx, float(y.max()) + dy)

        nlines, ncols = variable.shape

        return AreaDefinition("some_area_name", "On-the-fly area", "cf", crs, ncols, nlines, area_extent)

    def get_area_def(self, dsid):
        """Get the area definition of the datasets in the file."""
        if self.pps:
            raise NotImplementedError

        if dsid["name"].endswith("_pal"):
            raise NotImplementedError

        variable = self.remove_timedim(self.nc[dsid["name"]])

        if "grid_mapping" in variable.attrs:
            return self._get_cf_area_def(variable)

        crs, area_extent = self._get_projection()
        crs, area_extent = self._ensure_crs_extents_in_meters(crs, area_extent)

        nlines, ncols = variable.shape

        return AreaDefinition("some_area_name", "On-the-fly area", "some-projection",
                              crs, ncols, nlines, area_extent)

    def _has_reduced_geolocation(self):
        """Check if reduced geolocation is available."""
        required = {"nx_reduced", "ny_reduced", "lon_reduced", "lat_reduced"}

        return required.issubset(self.nc.variables)

    def _has_cf_projection(self):
        """Check if cf projection info is available."""
        return (
            "x" in self.nc.coords
            and "y" in self.nc.coords
            and any(
                "grid_mapping" in var.attrs
                for var in self.nc.data_vars.values()
            )
        )

    @staticmethod
    def _ensure_crs_extents_in_meters(crs, area_extent):
        """Fix units in Earth shape, satellite altitude and 'units' attribute."""
        import warnings
        if "kilo" in crs.axis_info[0].unit_name:
            with warnings.catch_warnings():
                # The proj dict route is the only feasible way to modify the area, suppress the warning it causes
                warnings.filterwarnings("ignore", category=UserWarning,
                                        message="You will likely lose important projection information")
                proj_dict = crs.to_dict()
            proj_dict["units"] = "m"
            if "a" in proj_dict:
                proj_dict["a"] *= 1000.
            if "b" in proj_dict:
                proj_dict["b"] *= 1000.
            if "R" in proj_dict:
                proj_dict["R"] *= 1000.
            proj_dict["h"] *= 1000.
            area_extent = tuple([val * 1000. for val in area_extent])
            crs = CRS.from_dict(proj_dict)
        return crs, area_extent

    def __del__(self):
        """Delete the instance."""
        if self._unzipped:
            try:
                os.remove(self._unzipped)
            except OSError:
                pass

    @property
    def start_time(self):
        """Return the start time of the object."""
        try:
            return read_nwcsaf_time(self.nc.attrs["nominal_product_time"])
        except KeyError:
            return read_nwcsaf_time(self.nc.attrs["time_coverage_start"])

    @property
    def end_time(self):
        """Return the end time of the object."""
        return read_nwcsaf_time(self.nc.attrs["time_coverage_end"])

    @property
    def sensor_names(self):
        """List of sensors represented in this file."""
        return self.sensor

    def _get_projection(self):
        """Get projection from the NetCDF4 attributes."""
        try:
            proj_str = self.nc.attrs["gdal_projection"]
        except TypeError:
            proj_str = self.nc.attrs["gdal_projection"].decode()

        crs, area_extent = self._get_crs_and_extent_from_proj_str(proj_str)

        return crs, area_extent

    def _get_crs_and_extent_from_proj_str(self, proj_str):
        scale = 1.0
        if self.sw_version.split(" ")[-1] >= "v2025":
            proj_str, scale = self._get_proj_str_and_scale(proj_str)
        proj_str, scale = self._check_units(proj_str, scale)

        area_extent = (
            round(float(self.nc.attrs["gdal_xgeo_up_left"]) * scale, 3),
            round(float(self.nc.attrs["gdal_ygeo_low_right"]) * scale, 3),
            round(float(self.nc.attrs["gdal_xgeo_low_right"]) * scale, 3),
            round(float(self.nc.attrs["gdal_ygeo_up_left"]) * scale, 3))

        crs = CRS.from_string(proj_str)

        return crs, area_extent

    def _get_proj_str_and_scale(self, proj_str):
        scaled_proj_str = ""
        for elt in proj_str.split():
            if elt.startswith("+h="):
                height = round(V2025_PERSPECTIVE_POINT_HEIGHT * float(elt.split("=")[-1]), 3)
                scaled_proj_str += f"+h={height} "
            elif elt.startswith("+a="):
                radius_a = round(V2025_PERSPECTIVE_POINT_HEIGHT * float(elt.split("=")[-1]), 3)
                scaled_proj_str += f"+a={radius_a} "
            elif elt.startswith("+b="):
                radius_b = round(V2025_PERSPECTIVE_POINT_HEIGHT * float(elt.split("=")[-1]), 3)
                scaled_proj_str += f"+b={radius_b} "
            else:
                scaled_proj_str += elt + " "
        proj_str = scaled_proj_str.strip()
        return proj_str, V2025_PERSPECTIVE_POINT_HEIGHT

    def _check_units(self, proj_str, scale):
        # Check the a/b/h units
        radius_a = proj_str.split("+a=")[-1].split()[0]
        if float(radius_a) > 10e3:
            units = "m"
        else:
            units = "km"
            scale *= 1e-3

        if "units" not in proj_str:
            proj_str = proj_str + " +units=" + units

        return proj_str, scale


def remove_empties(variable):
    """Remove empty objects from the *variable*'s attrs."""
    import h5py
    for key, val in variable.attrs.items():
        if isinstance(val, h5py._hl.base.Empty):
            variable.attrs.pop(key)

    return variable


def read_nwcsaf_time(time_value):
    """Read the time, nwcsaf-style."""
    try:
        # Geo:
        try:
            return dt.datetime.strptime(time_value, "%Y-%m-%dT%H:%M:%SZ")
        except TypeError:  # Remove this in summer 2024 (this is not needed since h5netcdf 0.14)
            return dt.datetime.strptime(time_value.astype(str), "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        # PPS:
        return dt.datetime.strptime(time_value, "%Y%m%dT%H%M%S%fZ")
