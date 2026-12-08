"""Generic metadata-driven reader for UVNS-family products.

This module provides the first refactored implementation of the dynamic
Sentinel-4, Sentinel-5, and Sentinel-5P UVNS reader.

The file handler:

* uses Satpy's NetCDF4FileHandler and its existing structural index;
* exposes NetCDF/HDF5 variables dynamically;
* preserves full internal paths as the canonical variable identity;
* assigns deterministic, unique Satpy dataset names;
* translates explicit NetCDF ``coordinates`` attributes into Satpy coordinate
  dataset references;
* normalises known byte-string attribute representations;
* performs no shape-based coordinate guessing.

Metadata index structures (records, name registry, coordinate resolution)
live in :mod:`satpy.readers._uvns_metadata`.

Legacy recovery logic is intentionally not included here. It should be added
later only for representative products that demonstrably require it.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Mapping

import h5py
import netCDF4
import numpy as np
import xarray as xr

from satpy.readers._uvns_metadata import (
    DIMENSION_RENAMES,
    SYNTHETIC_DIMENSION_PREFIXES,
    AttributeNormalizer,
    CoordinateResolver,
    DatasetNameRegistry,
    VariableRecord,
)
from satpy.readers.core.netcdf import H5NetcdfAccessor, NetCDF4FileHandler

logger = logging.getLogger(__name__)

_DTYPE_TO_FILL_KEY = {
    np.dtype("int8"): "i1",
    np.dtype("uint8"): "u1",
    np.dtype("int16"): "i2",
    np.dtype("uint16"): "u2",
    np.dtype("int32"): "i4",
    np.dtype("uint32"): "u4",
    np.dtype("int64"): "i8",
    np.dtype("uint64"): "u8",
    np.dtype("float32"): "f4",
    np.dtype("float64"): "f8",
}

#
# Variables below this threshold are opened eagerly.
#
# A value of 1 effectively disables size-based eager loading
# while preserving VLEN special handling.
#
LAZY_LIMIT = 4096


class BackendCompatibility:
    """Backend interoperability helpers.

    Encapsulates known behavioural differences between h5netcdf,
    netCDF4, h5py and xarray.

    This class contains backend-specific compatibility logic and is
    intentionally independent of UVNS dataset discovery, coordinate
    handling and Satpy metadata construction.
    """

    def __init__(self, filename):
        """Create backend compatibility helpers for a file."""
        self.filename = filename

        self._h5netcdf_accessor = None
        self._h5netcdf_file_handle = None

    def get_h5netcdf_handle(self):
        """Return an h5netcdf handle for backend inspection.

        This handle is used only for backend compatibility checks.
        It is not part of the normal dataset loading path.
        """
        if self._h5netcdf_file_handle is None:

            self._h5netcdf_accessor = H5NetcdfAccessor()

            self._h5netcdf_file_handle = self._h5netcdf_accessor.create_file_handle(
                self.filename
            )

        return self._h5netcdf_file_handle

    def requires_compound_fallback(
        self,
        group,
        key,
    ):
        """Determine whether h5netcdf generated an incompatible dtype_view.

        Certain HDF5 compound datatypes are exposed by h5netcdf through a
        NumPy dtype_view whose structure differs from the underlying HDF5
        datatype.

        For example:

            dtype.itemsize      = 8
            dtype_view.itemsize = 6

        h5netcdf later attempts:

            h5ds[key].view(dtype_view)

        which raises:

            ValueError:
                When changing to a smaller dtype, its size must be a
                divisor of the size of original dtype.

        When such a mismatch is detected, the variable should be loaded
        through the netCDF4 fallback path instead.
        """
        fh = self.get_h5netcdf_handle()

        grp = fh if group is None else fh[group]

        var = grp.variables[key]

        dtype = var._h5ds.dtype

        if dtype.fields is None:
            return False

        view = getattr(
            var.datatype,
            "dtype_view",
            None,
        )

        if view is None:
            return False

        if dtype.names != view.names:

            logger.warning(
                "Compound dtype/view field mismatch for %s: " "%r != %r",
                key,
                dtype.names,
                view.names,
            )
            return True

        if dtype.itemsize != view.itemsize:

            logger.warning(
                "Compound dtype/view size mismatch for %s: "
                "dtype.itemsize=%s view.itemsize=%s",
                key,
                dtype.itemsize,
                view.itemsize,
            )
            return True

        return False

    def read_compound_via_netcdf4(
        self,
        group,
        key,
    ):
        """Read a compound variable directly using netCDF4.

        This bypasses the standard h5netcdf/xarray loading path for
        compound datatypes that cannot be loaded reliably through the
        normal backend stack.

        Attributes are also read via netCDF4. This preserves NetCDF's
        interpretation of attribute datatypes, including numeric array
        attributes that may otherwise appear as generic object arrays
        through lower-level HDF5 interfaces.
        """
        ds = netCDF4.Dataset(self.filename)

        try:

            grp = ds if group is None else ds[group]

            var = grp.variables[key]

            data = var[...]

            attrs = {}

            for attr_name in var.ncattrs():

                try:

                    #
                    # Read attributes through netCDF4 rather than directly
                    # from the underlying HDF5 layer.
                    #
                    # Several UVNS products were observed to expose some
                    # array-valued metadata differently depending on the
                    # backend used. netCDF4 generally provides the most
                    # faithful interpretation of NetCDF attribute types.
                    #
                    attrs[attr_name] = var.getncattr(attr_name)

                except Exception:

                    #
                    # Preserve recovery of the compound variable even if
                    # an individual attribute cannot be decoded.
                    #
                    logger.warning(
                        "Skipping unreadable attribute %r on %r",
                        attr_name,
                        key,
                    )

            logger.warning(
                "Loaded compound variable via netCDF4 fallback: %s " "(dtype=%s)",
                key,
                data.dtype,
            )

            return xr.DataArray(
                data=data,
                dims=var.dimensions,
                attrs=attrs,
                name=key,
            )

        finally:
            ds.close()


class DatasetDerivations:
    """Utilities for generating derived datasets."""

    @staticmethod
    def expand_wavelengths(
        coefficients,
        num_channels,
    ):
        """Expand Chebyshev wavelength coefficients.

        Input shape::

            (
                scanline,
                ground_pixel,
                wavelength_coefficients,
            )

        Output shape::

            (
                spectral_channel,
                scanline,
                ground_pixel,
            )
        """
        if coefficients.ndim != 3:
            raise ValueError(
                "Expected wavelength coefficients with shape "
                "(scanline, ground_pixel, wavelength_coefficients), "
                f"got {coefficients.shape!r}"
            )

        coeffs = np.moveaxis(
            coefficients,
            -1,
            0,
        )

        x = np.linspace(
            -1.0,
            1.0,
            num_channels,
        )

        wavelengths = np.polynomial.chebyshev.chebval(
            x,
            coeffs,
        )

        return np.moveaxis(
            wavelengths,
            -1,
            0,
        )


class UVNSFileHandler(NetCDF4FileHandler):
    """Dynamically discover and load UVNS-family file variables."""

    def __init__(
        self,
        filename,
        filename_info,
        filetype_info,
        engine="h5netcdf",
    ):
        """Initialise the file handler and build the dynamic registry."""
        super().__init__(
            filename,
            filename_info,
            filetype_info,
            engine=engine,
        )

        logger.info(
            "Opening UVNS file: %s",
            filename,
        )

        self._backend = BackendCompatibility(
            self.filename,
        )

        self._records = self._build_variable_records()
        self._name_registry = DatasetNameRegistry(self._records)
        self._records = self._assign_dataset_names(self._records)

        self._coordinate_resolver = CoordinateResolver(
            self._records,
            self._name_registry,
        )
        self._dataset_infos = self._build_dataset_infos()

        self._wavelength_handler = self._create_wavelength_handler()

        self._derived_dataset_infos = self._wavelength_handler.discover()

        logger.info(
            "Discovered %s wavelength datasets",
            len(self._derived_dataset_infos),
        )

    # Inherited
    def _collect_variable_info(
        self,
        var_name,
        var_obj,
    ):
        NetCDF4FileHandler._collect_variable_info(
            self,
            var_name,
            var_obj,
        )

        is_vlen_string = False

        # h5py's precise detection, only available on the h5netcdf path.
        if self.accessor.engine == "h5netcdf":
            try:
                info = h5py.check_string_dtype(var_obj._h5ds.dtype)
                is_vlen_string = info is not None and info.length is None
            except Exception:
                logger.warning(
                    "VLEN detection via h5py failed for %s",
                    var_name,
                    exc_info=True,
                )

        # Engine-independent fallback: object-dtype variables are
        # VLEN-backed and must be opened eagerly.
        if not is_vlen_string:
            try:
                is_vlen_string = np.dtype(var_obj.dtype).kind == "O"
            except Exception:
                logger.warning(
                    "dtype inspection failed for %s", var_name, exc_info=True
                )

        logger.info(
            "VLEN detection for %s: engine=%s dtype=%s -> %s",
            var_name,
            self.accessor.engine,
            getattr(var_obj, "dtype", "<unavailable>"),
            is_vlen_string,
        )

        self.file_content[var_name + "/is_vlen_string"] = is_vlen_string

    @property
    def start_time(self):
        """Return the product start time."""
        return self.filename_info["start_time"]

    @property
    def end_time(self):
        """Return the product end time."""
        return self.filename_info.get(
            "end_time",
            self.start_time,
        )

    @property
    def sensor_names(self):
        """Return the sensors associated with this file."""
        sensor = self.filename_info.get(
            "sensor",
            self.filetype_info.get("sensor"),
        )

        if sensor is None:
            return set()

        if isinstance(sensor, str):
            return {sensor}

        return set(sensor)

    def _variable_paths(self) -> tuple[str, ...]:
        """Return all variable paths from Satpy's structural index."""
        return tuple(
            sorted(
                key
                for key, value in self.file_content.items()
                if self.accessor.is_variable(value)
            )
        )

    @staticmethod
    def _dtype_is_vlen(dtype) -> bool:
        """Return True when an indexed dtype represents VLEN storage.

        Object dtypes without structure are variable-length at the raw
        HDF5 level. Compound dtypes report kind ``"V"`` with named fields
        and are excluded. A false positive only forces an eager open; a
        false negative can crash the backend.
        """
        if dtype is None:
            return False

        try:
            dt = np.dtype(dtype)
        except (TypeError, ValueError):
            return False

        return dt.kind == "O" and dt.names is None

    def _build_variable_records(self) -> dict[str, VariableRecord]:
        """Build structural records from Satpy's indexed file content."""
        records: dict[str, VariableRecord] = {}

        for raw_path in self._variable_paths():
            path = DatasetNameRegistry.normalise_path(raw_path)

            attrs = self._get_indexed_variable_attrs(raw_path)

            dimensions = tuple(self.file_content[raw_path + "/dimensions"])
            shape = tuple(self.file_content[raw_path + "/shape"])
            dtype = str(self.file_content[raw_path + "/dtype"])

            self._warn_for_synthetic_dimensions(
                path,
                dimensions,
            )

            is_vlen_string = self.file_content.get(
                raw_path + "/is_vlen_string",
                False,
            )

            if not is_vlen_string:
                # Belt-and-braces: derive the flag from the dtype that
                # was indexed at collection time. Object dtypes without
                # structure are VLEN-backed at the raw HDF5 level.
                is_vlen_string = self._dtype_is_vlen(
                    self.file_content.get(raw_path + "/dtype"),
                )

            records[path] = VariableRecord(
                path=path,
                name=path.rsplit("/", 1)[-1],
                dataset_name="",
                dimensions=dimensions,
                shape=shape,
                dtype=dtype,
                is_vlen_string=is_vlen_string,
                attrs=attrs,
            )

        return records

    def _assign_dataset_names(
        self,
        records: Mapping[str, VariableRecord],
    ) -> dict[str, VariableRecord]:
        """Add unique Satpy names to structural variable records."""
        return {
            path: VariableRecord(
                path=record.path,
                name=record.name,
                dataset_name=self._name_registry.dataset_name(path),
                dimensions=record.dimensions,
                shape=record.shape,
                dtype=record.dtype,
                is_vlen_string=record.is_vlen_string,
                attrs=record.attrs,
            )
            for path, record in records.items()
        }

    @staticmethod
    def _warn_for_synthetic_dimensions(
        path: str,
        dimensions: tuple[str, ...],
    ) -> None:
        """Warn when a backend-created synthetic dimension is present."""
        synthetic = [
            dimension
            for dimension in dimensions
            if str(dimension).startswith(SYNTHETIC_DIMENSION_PREFIXES)
        ]

        if synthetic:
            logger.warning(
                "Variable %r uses synthetic dimensions %r; no semantic "
                "dimension inference is performed by the normal UVNS path",
                path,
                synthetic,
            )

    def _build_dataset_infos(self) -> dict[str, dict[str, Any]]:
        """Build and cache Satpy dataset descriptions."""
        dataset_infos: dict[str, dict[str, Any]] = {}

        for path, record in self._records.items():
            ds_info = dict(record.attrs)

            # Preserve the source attribute for diagnostics, but don't pass its
            # internal NetCDF paths directly to Satpy.
            raw_coordinates = ds_info.pop("coordinates", None)

            ds_info.update(
                {
                    "name": record.dataset_name,
                    "file_key": path,
                    "file_type": self.filetype_info["file_type"],
                    "source_dimensions": record.dimensions,
                    "source_shape": record.shape,
                }
            )

            if raw_coordinates is not None:
                ds_info["source_coordinates"] = raw_coordinates

            geographic_role = self._coordinate_resolver.geographic_role(record.attrs)

            if geographic_role is not None:
                # yaml_reader's coordinate fallback identifies lon/lat
                # exclusively via standard_name.
                ds_info.setdefault("standard_name", geographic_role)
            else:
                # Latitude and longitude datasets must not depend on themselves.
                coordinates = self._coordinate_resolver.resolve(record)

                if coordinates:
                    ds_info["coordinates"] = coordinates

            dataset_infos[record.dataset_name] = ds_info

        return dataset_infos

    def _build_xarray_kwargs(
        self,
        kwargs_override,
    ):
        """Build xarray open_dataset keyword arguments."""
        kwargs = dict(self._xarray_kwargs)

        kwargs.update(kwargs_override)

        return kwargs

    def _apply_vlen_rules(
        self,
        file_key,
        kwargs,
    ):
        """Apply VLEN-string compatibility handling.

        Dask-backed lazy access to some HDF5 VLEN string variables has
        been observed to trigger backend crashes. Open these variables
        eagerly by disabling chunked loading.
        """
        record = self._records[file_key]

        if record.is_vlen_string and kwargs.get("chunks") is not None:
            logger.warning(
                "Opening VLEN string variable eagerly: %s",
                file_key,
            )

            kwargs = kwargs.copy()

            kwargs["chunks"] = None

        return kwargs

    def _maybe_use_compound_fallback(
        self,
        group,
        key,
        kwargs,
    ):
        """Return a backend fallback result if required.

        Returns:
        -------
        xarray.DataArray | None
            Loaded variable when a fallback path is required,
            otherwise None.
        """
        engine = kwargs.get("engine")

        if engine != "h5netcdf":
            return None

        if not self._backend.requires_compound_fallback(
            group,
            key,
        ):
            return None

        file_key = key if group is None else f"{group}/{key}"

        logger.warning(
            "Compound variable uses incompatible h5netcdf dtype_view; "
            "loading via netCDF4 instead: %s",
            file_key,
        )

        return self._backend.read_compound_via_netcdf4(
            group,
            key,
        )

    def _open_xarray_variable(
        self,
        group,
        key,
        kwargs,
    ):
        """Open a variable through xarray."""
        file_key = key if group is None else f"{group}/{key}"

        try:

            with xr.open_dataset(
                self.filename,
                group=group,
                **kwargs,
            ) as nc:

                val = nc[key]

        except Exception:

            logger.exception(
                "xarray backend failed opening %s",
                file_key,
            )
            raise

        return val

    #
    # NetCDF4FileHandler overrides.
    #

    def _get_var_from_xr(
        self,
        group,
        key,
        **kwargs_override,
    ):
        """Load a variable through xarray or a compatible fallback."""
        kwargs = self._build_xarray_kwargs(kwargs_override)

        file_key = key if group is None else f"{group}/{key}"

        kwargs = self._apply_vlen_rules(
            file_key,
            kwargs,
        )

        fallback = self._maybe_use_compound_fallback(
            group,
            key,
            kwargs,
        )

        if fallback is not None:
            return fallback

        return self._open_xarray_variable(
            group,
            key,
            kwargs,
        )

    def _get_var_from_netcdf4(self, group, key):

        logger.warning(
            "Falling back to netCDF4 backend for %s",
            key if group is None else f"{group}/{key}",
        )

        result = self._get_var_from_xr(
            group,
            key,
            engine="netcdf4",
        )

        return result

    def _repair_handlers(self):
        """Return registered metadata repair paths."""
        return (
            (
                self._is_time_decode_error,
                self._get_var_from_cf_time_repair,
                "CF time repair",
            ),
            (
                self._is_dimension_scalar_error,
                self._get_var_from_dimension_repair,
                "Dimension repair",
            ),
        )

    def _recover_variable(
        self,
        key,
        group,
        key_name,
        exc,
    ):
        """Attempt registered repair paths after a load failure."""
        logger.warning(
            "Primary load failed for %s: %s",
            key,
            exc,
        )

        for detector, repair, description in self._repair_handlers():

            if not detector(exc):
                continue

            logger.warning(
                "Attempting %s for %s",
                description,
                key,
            )

            try:

                return repair(
                    group,
                    key_name,
                )

            except Exception as repair_exc:

                logger.warning(
                    "%s failed for %s: %s",
                    description,
                    key,
                    repair_exc,
                )

        logger.warning(
            "Attempting netCDF4 backend fallback for %s",
            key,
        )

        return self._get_var_from_netcdf4(
            group,
            key_name,
        )

    def _get_item(self, key, always_cache):
        """Read an item, applying UVNS-specific fallbacks.

        The standard opener handles normal variables. Two UVNS-specific
        cases are handled here, in one place:

        1. Variables the xarray/h5netcdf stack cannot read (compound
           dtype_view mismatches, malformed time/dimension metadata)
           fall back to a direct netCDF4 read.
        2. VLEN string variables are loaded eagerly — lazy dask access
           to HDF5 VLEN datasets can crash the h5py/h5netcdf stack.
        """
        try:
            val = super()._get_item(key, always_cache)
        except Exception:
            logger.warning(
                "Standard read failed for %s; trying netCDF4 fallback",
                key,
                exc_info=True,
            )
            val = self._read_via_netcdf4(key)
            self.cached_variables[key] = val
            return val

        record = self._uvns_record(key)
        if (
            record is not None
            and record.is_vlen_string
            and isinstance(val, xr.DataArray)
            and val.chunks is not None
        ):
            logger.warning("Opening VLEN string variable eagerly: %s", key)
            val = val.load()
            self.cached_variables[key] = val

        return val

    def _uvns_record(self, key):
        """Return the variable record for *key*, if discovery has run."""
        records = getattr(self, "_records", None)
        if not records:
            return None
        return records.get(DatasetNameRegistry.normalise_path(key))

    def _read_via_netcdf4(self, key):
        """Read a variable directly with netCDF4.

        Fallback for variables the xarray/h5netcdf stack cannot read.
        This is the repurposed implementation of the former
        ``read_compound_via_netcdf4`` and works for any variable, not
        only compounds.
        """
        parts = key.split("/")
        group = "/".join(parts[:-1]) or None
        name = parts[-1]

        ds = netCDF4.Dataset(self.filename)
        try:
            grp = ds if group is None else ds[group]
            var = grp.variables[name]
            data = var[...]

            attrs = {}
            for attr_name in var.ncattrs():
                try:
                    attrs[attr_name] = var.getncattr(attr_name)
                except Exception:
                    logger.warning(
                        "Skipping unreadable attribute %r on %r",
                        attr_name,
                        key,
                    )

            logger.warning(
                "Loaded variable via netCDF4 fallback: %s (dtype=%s)",
                key,
                data.dtype,
            )
            return xr.DataArray(
                data=data,
                dims=var.dimensions,
                attrs=attrs,
                name=name,
            )
        finally:
            ds.close()

    def _get_variable(self, key, val):
        """Get a variable from the file."""
        if key in self.cached_file_content:
            return self.cached_file_content[key]

        parts = key.rsplit("/", 1)

        if len(parts) == 2:
            group, key_name = parts
        else:
            group = None
            key_name = key

        try:
            #
            # UVNS datasets are always loaded through the on-demand xarray path.
            #
            # This ensures that VLEN handling, compound datatype fallback,
            # metadata repair handlers, and netCDF4 backend fallbacks are
            # applied consistently. Cached file-handle access is intentionally
            # bypassed.
            #
            if self.file_handle is not None:
                logger.debug("Ignoring cached file handle for UVNS reader.")

            result = self._get_var_from_xr(
                group,
                key_name,
            )

        except Exception as exc:

            result = self._recover_variable(
                key,
                group,
                key_name,
                exc,
            )

        # Path-independent guard: whatever route produced the variable,
        # a VLEN string variable must never remain dask-chunked.
        record = self._records.get(DatasetNameRegistry.normalise_path(key))
        if (
            record is not None
            and record.is_vlen_string
            and isinstance(result, xr.DataArray)
            and result.chunks is not None
        ):
            logger.warning(
                "VLEN variable %s still chunked after load; forcing eager load",
                key,
            )
            result = result.load()

        self.cached_file_content[key] = result

        return result

    def available_datasets(self, configured_datasets=None):
        """Report configured and dynamically discovered datasets."""
        handled_paths: set[str] = set()

        for is_available, configured_info in configured_datasets or []:
            ds_info = configured_info.copy()
            file_key = ds_info.get(
                "file_key",
                ds_info.get("name"),
            )

            normalised_file_key = (
                DatasetNameRegistry.normalise_path(file_key)
                if file_key is not None
                else None
            )

            if (
                self.file_type_matches(ds_info["file_type"])
                and normalised_file_key in self._records
            ):
                handled_paths.add(normalised_file_key)

                dynamic_name = self._name_registry.dataset_name(normalised_file_key)
                dynamic_info = self._dataset_infos[dynamic_name]

                merged_info = dynamic_info.copy()
                merged_info.update(ds_info)
                merged_info["file_key"] = normalised_file_key

                yield True, merged_info
                continue

            yield is_available, ds_info

        for path, record in self._records.items():
            if path in handled_paths:
                continue

            yield True, self._dataset_infos[record.dataset_name].copy()

        for ds_info in self._derived_dataset_infos.values():
            yield True, ds_info.copy()

    def get_dataset(self, ds_id, ds_info):
        """Load and normalise a dataset by its identifier and metadata configuration.

        This method extracts the target dataset from the file handler,
        standardises its dimensions, cleans up metadata attributes, and
        applies the expected Satpy dataset name.
        """
        derived_type = ds_info.get("derived_type")
        if derived_type is not None:

            return self._wavelength_handler.get_dataset(ds_info)

        file_key = DatasetNameRegistry.normalise_path(
            ds_info.get("file_key", ds_id["name"])
        )

        logger.debug(
            "Loading dataset %s",
            ds_id["name"],
        )
        data = self[file_key]

        if data is None:
            raise RuntimeError(f"{file_key} returned None")

        data = self._normalise_dimensions(data)

        # yaml_reader builds SwathDefinitions from (lons, lats) pairs and
        # cannot handle a leading size-1 time dimension (TROPOMI-style
        # (time, y, x) coordinates).
        if data.dims and data.dims[0] == "time" and data.shape[0] == 1:
            data = data.isel(time=0)

        attrs = AttributeNormalizer.normalise_attrs(data.attrs)

        attrs.update(self._public_dataset_metadata(ds_info))

        data.attrs = attrs

        if data.name != ds_id["name"]:

            data = data.rename(ds_id["name"])

        return data

    def _get_indexed_variable_attrs(
        self,
        variable_path: str,
    ) -> dict[str, Any]:
        """Return attributes copied into Satpy's structural index."""
        attr_prefix = variable_path + "/attr/"

        raw_attrs = {
            key[len(attr_prefix) :]: value
            for key, value in self.file_content.items()
            if key.startswith(attr_prefix)
        }

        return AttributeNormalizer.normalise_attrs(raw_attrs)

    def iter_dataset_infos(self):
        """Return cached discovery metadata."""
        yield from self._dataset_infos.items()

    def _create_wavelength_handler(self):
        """Create the wavelength handler for the current product.

        Handler selection is based on discovered variable names rather than
        file-type configuration.

        Sentinel-4 products are identified by the presence of assigned or
        calibrated spectral-map datasets.

        Sentinel-5 products are identified by the presence of nominal or
        calibrated wavelength coefficient datasets.

        Products that do not expose recognised wavelength metadata use the
        base wavelength handler which provides no derived wavelength
        datasets.
        """
        record_names = {record.name for record in self._records.values()}

        #
        # Sentinel-4
        #
        if (
            "assigned_spectral_map" in record_names
            or "calibrated_spectral_map" in record_names
        ):
            logger.info("Using Sentinel4WavelengthHandler")

            return Sentinel4WavelengthHandler(self)

        #
        # Sentinel-5
        #
        if (
            "nominal_wavelength_coefficients" in record_names
            or "calibrated_wavelength_coefficients" in record_names
        ):
            logger.info("Using Sentinel5WavelengthHandler")

            return Sentinel5WavelengthHandler(self)

        #
        # No wavelength support
        #
        logger.info("No wavelength handler selected")

        return WavelengthHandler(self)

    @staticmethod
    def _normalise_dimensions(data):
        """Rename dimensions to Satpy/xarray conventions."""
        rename_mapping = {
            old_name: new_name
            for old_name, new_name in DIMENSION_RENAMES.items()
            if old_name in data.dims
        }

        if rename_mapping:
            data = data.rename(rename_mapping)

        counts = Counter(data.dims)

        duplicates = {dim for dim, count in counts.items() if count > 1}

        if not duplicates:
            return data

        seen = Counter()
        new_dims = []

        for dim in data.dims:

            if dim not in duplicates:
                new_dims.append(dim)
                continue

            idx = seen[dim]

            if idx == 0:
                suffix = "x"
            elif idx == 1:
                suffix = "y"
            elif idx == 2:
                suffix = "z"
            else:
                suffix = str(idx)

            new_dims.append(f"{dim}_{suffix}")

            seen[dim] += 1

        logger.warning(
            "Normalising duplicate dimensions %r -> %r",
            data.dims,
            tuple(new_dims),
        )

        return xr.DataArray(
            data=data.data,
            dims=tuple(new_dims),
            attrs=data.attrs,
            name=data.name,
        )

    @staticmethod
    def _public_dataset_metadata(
        ds_info: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return dataset metadata suitable for an xarray result."""
        internal_keys = {
            "file_key",
            "file_type",
            "source_dimensions",
            "source_shape",
            "source_coordinates",
        }

        return {
            key: value for key, value in ds_info.items() if key not in internal_keys
        }

    #
    # Generic Metadata Repair Framework
    # ---------------------------------
    #
    # These repair paths address metadata and backend
    # interoperability issues observed across UVNS products.
    #
    # Existing repair paths:
    #
    # * CF time repair
    # * Dimension/scalar collision repair
    # * VLEN handling
    # * Compound dtype repair
    #
    def _is_time_decode_error(self, exc):
        msg = str(exc)

        return (
            "unable to decode time units" in msg
            or "decode_cf_datetime" in msg
            or "OutOfBoundsTimedelta" in msg
        )

    def _is_dimension_scalar_error(self, exc):

        return "already exists as a scalar variable" in str(exc)

    def _get_var_from_cf_time_repair(
        self,
        group,
        key,
        **kwargs_override,
    ):
        """Recover from CF time decoding failures caused by default fill values.

        This handles errors caused by undeclared default NetCDF fill values.
        """
        kwargs = dict(self._xarray_kwargs)
        kwargs.update(kwargs_override)

        #
        # Open raw.
        #
        kwargs["decode_times"] = False
        logger.warning(
            "Applying CF time repair for %s",
            key,
        )

        with xr.open_dataset(
            self.filename,
            group=group,
            **kwargs,
        ) as ds:

            ds = self._mask_implicit_fill_values(ds)

            #
            # Retry standard CF decoding.
            #
            ds = xr.decode_cf(ds)

            val = ds[key]

            # if not val.chunks or val.size < LAZY_LIMIT:
            #    val.load()
            val.load()
            val.attrs["_cf_time_repair"] = True

            return val

    def _mask_implicit_fill_values(self, ds):
        """Mask implicit NetCDF default fill values.

        This is only intended as preparation for CF decoding when
        decode_times=True has failed.
        """
        ds = ds.copy()

        for name in ds.data_vars:

            var = ds[name]

            #
            # Respect explicit metadata.
            #
            if "_FillValue" in var.attrs or "missing_value" in var.attrs:
                continue

            dtype = np.dtype(var.dtype)

            fill_key = _DTYPE_TO_FILL_KEY.get(dtype)

            if fill_key is None:
                continue

            fill_value = netCDF4.default_fillvals[fill_key]

            #
            # Cheap detection.
            #
            try:
                has_fill = bool((var == fill_value).any().compute())
            except Exception as exc:
                logger.debug(
                    "Failed to check fill values for %r: %s",
                    name,
                    exc,
                )
                continue

            if not has_fill:
                continue

            logger.warning(
                "Masking implicit NetCDF fill value %r " "for variable %r",
                fill_value,
                name,
            )
            ds[name] = var.where(var != fill_value)

        return ds

    def _get_var_from_dimension_repair(
        self,
        group,
        key,
        **kwargs_override,
    ):
        bad_vars = self._remove_dimension_size_scalars(group)

        kwargs = dict(self._xarray_kwargs)
        kwargs.update(kwargs_override)

        logger.warning(
            "Applying dimension repair for %s",
            key,
        )

        with xr.open_dataset(
            self.filename,
            group=group,
            drop_variables=bad_vars,
            **kwargs,
        ) as ds:

            val = ds[key]

            if not val.chunks or val.size < LAZY_LIMIT:
                val.load()

            val.attrs["_dimension_repair"] = True

            return val

    def _remove_dimension_size_scalars(self, group):
        """Identify scalar variables that duplicate dimension sizes."""
        ds = netCDF4.Dataset(self.filename)

        try:

            g = ds if group is None else ds[group]

            bad_vars = []

            for name, var in g.variables.items():

                if name not in g.dimensions:
                    continue

                if var.shape != ():
                    continue

                try:
                    value = var[...].item()
                except Exception as exc:
                    logger.debug(
                        "Failed to read scalar variable %r: %s",
                        name,
                        exc,
                    )
                    continue

                dim_size = len(g.dimensions[name])

                if value == dim_size:

                    logger.warning(
                        "Detected dimension-size scalar: %s=%s",
                        name,
                        value,
                    )
                    bad_vars.append(name)

            return bad_vars

        finally:
            ds.close()


#
# Wavelength support
# ------------------
#
# UVNS-family products expose wavelength information using product-
# specific metadata structures. This module provides a common framework
# that discovers wavelength capabilities dynamically and exposes derived
# wavelength datasets through the standard Satpy dataset interface.
#
# Sentinel-5 products store wavelength solutions as Chebyshev
# coefficients. The reader expands these coefficients into
# per-spectral-channel wavelength coordinates and exposes:
#
#     * wavelength
#     * nominal_wavelength
#     * calibrated_wavelength
#
# Sentinel-4 products store assigned and calibrated spectral maps as
# Chebyshev coefficient sets together with detector column metadata.
# The reader reconstructs detector wavelength coordinates and exposes:
#
#     * wavelength
#     * assigned_wavelength
#     * calibrated_wavelength
#
# Derived wavelength datasets are discovered automatically from product
# contents and are advertised only when sufficient information is
# available to construct a valid wavelength solution.
#
class WavelengthHandler:
    """Base class for UVNS wavelength support.

    Subclasses implement product-specific wavelength discovery and
    reconstruction logic while exposing a common interface to the file
    handler.

    The default implementation represents products that do not provide
    wavelength metadata suitable for generation of derived wavelength
    datasets.
    """

    def __init__(self, file_handler):
        """Initialise the wavelength handler."""
        self.fh = file_handler

    def discover(self):
        """No derived wavelength datasets available."""
        return {}

    def get_dataset(self, ds_info):
        """Return the requested wavelength dataset."""
        raise KeyError("No wavelength datasets are available for this product.")


class Sentinel5WavelengthHandler(WavelengthHandler):
    """Generate wavelength datasets from Sentinel-5 coefficient products.

    Sentinel-5 wavelength information is stored as Chebyshev polynomial
    coefficients. Derived datasets are generated lazily by expanding the
    coefficients across the instrument spectral dimension.

    Three dataset variants may be exposed:

        * wavelength
        * nominal_wavelength
        * calibrated_wavelength

    The generic wavelength dataset automatically selects the calibrated
    solution when available and otherwise falls back to the nominal
    solution.
    """

    def discover(self):
        """Discover derived Sentinel-5 wavelength datasets.

        Wavelength datasets are advertised only when the source coefficient
        datasets contain usable wavelength information. Coefficient datasets
        that contain only fill values, NaNs, or values outside the declared
        valid range are treated as unavailable.

        Returns:
        -------
        dict
            Mapping of derived dataset name to Satpy dataset metadata.
        """
        derived = {}
        processed_bands = set()

        file_type = self.fh.filetype_info["file_type"]

        for path, record in self.fh._records.items():

            if record.name not in (
                "nominal_wavelength_coefficients",
                "calibrated_wavelength_coefficients",
            ):
                continue

            band_path = path.rsplit(
                "/instrument_data/",
                1,
            )[0]

            if band_path in processed_bands:
                continue
            processed_bands.add(band_path)

            prefix = band_path.replace("/", "__")

            nominal_path = (
                f"{band_path}/instrument_data/" "nominal_wavelength_coefficients"
            )

            calibrated_path = (
                f"{band_path}/instrument_data/" "calibrated_wavelength_coefficients"
            )

            nominal_valid = False
            calibrated_valid = False

            if nominal_path in self.fh._records:
                nominal_valid = self._coefficients_have_data(
                    band_path,
                    "nominal_wavelength_coefficients",
                )

            if calibrated_path in self.fh._records:
                calibrated_valid = self._coefficients_have_data(
                    band_path,
                    "calibrated_wavelength_coefficients",
                )

            if nominal_valid or calibrated_valid:
                derived[f"{prefix}__wavelength"] = {
                    "name": f"{prefix}__wavelength",
                    "file_type": file_type,
                    "derived_type": "best",
                    "band_path": band_path,
                }

            if nominal_valid:
                derived[f"{prefix}__nominal_wavelength"] = {
                    "name": f"{prefix}__nominal_wavelength",
                    "file_type": file_type,
                    "derived_type": "nominal",
                    "band_path": band_path,
                }

            if calibrated_valid:
                derived[f"{prefix}__calibrated_wavelength"] = {
                    "name": f"{prefix}__calibrated_wavelength",
                    "file_type": file_type,
                    "derived_type": "calibrated",
                    "band_path": band_path,
                }

        return derived

    def _spectral_channel_count(
        self,
        band_path,
    ):
        """Return spectral channel count for a band."""
        return self.fh[f"{band_path}/spectral_channel"].size

    def _coefficients_have_data(
        self,
        band_path,
        coefficient_name,
    ):
        """Determine whether a coefficient dataset contains usable data.

        Values identified as fill values, NaNs, or values outside the
        declared valid range are ignored.

        A wavelength dataset is advertised only when at least one
        coefficient value remains after validity filtering.
        """
        da = self.fh[f"{band_path}/instrument_data/" f"{coefficient_name}"]

        fill_value = da.attrs.get("_FillValue")
        valid_min = da.attrs.get("valid_min")
        valid_max = da.attrs.get("valid_max")

        data = da.data

        valid = np.isfinite(data)

        if fill_value is not None:
            valid &= data != fill_value

        if valid_min is not None:
            valid &= data >= valid_min

        if valid_max is not None:
            valid &= data <= valid_max

        return bool(valid.any().compute())

    def _get_coefficients(
        self,
        band_path,
        coefficient_name,
    ):
        """Load a coefficient variable."""
        data = self.fh[f"{band_path}/instrument_data/" f"{coefficient_name}"]

        if isinstance(data, xr.DataArray):
            return data.data

        return data

    def _select_wavelength_coefficients(
        self,
        band_path,
    ):
        """Select best available wavelength coefficients."""
        if self._coefficients_have_data(
            band_path,
            "calibrated_wavelength_coefficients",
        ):
            logger.info("Using calibrated wavelength coefficients.")

            return (
                "calibrated_wavelength_coefficients",
                "calibrated",
            )

        logger.info(
            "Calibrated wavelength coefficients unavailable; "
            "using nominal wavelength coefficients."
        )

        return (
            "nominal_wavelength_coefficients",
            "nominal",
        )

    def _create_wavelength_dataset(
        self,
        *,
        band_path,
        coefficient_name,
        dataset_name,
        long_name,
        source,
    ):
        """Create a wavelength DataArray."""
        coeffs = self._get_coefficients(
            band_path,
            coefficient_name,
        )

        wavelengths = DatasetDerivations.expand_wavelengths(
            coeffs,
            self._spectral_channel_count(band_path),
        )

        return xr.DataArray(
            wavelengths,
            dims=(
                "spectral_channel",
                "y",
                "x",
            ),
            name=dataset_name,
            attrs={
                "long_name": long_name,
                "wavelength_source": source,
                "derived_from": coefficient_name,
            },
        )

    def _get_nominal_wavelength(
        self,
        band_path,
        dataset_name,
    ):
        """Generate wavelengths from nominal coefficients."""
        return self._create_wavelength_dataset(
            band_path=band_path,
            coefficient_name="nominal_wavelength_coefficients",
            dataset_name=dataset_name,
            long_name="Nominal wavelength",
            source="nominal",
        )

    def _get_calibrated_wavelength(
        self,
        band_path,
        dataset_name,
    ):
        """Generate wavelengths from calibrated coefficients."""
        if not self._coefficients_have_data(
            band_path,
            "calibrated_wavelength_coefficients",
        ):

            raise KeyError("No calibrated wavelength coefficients available.")

        return self._create_wavelength_dataset(
            band_path=band_path,
            coefficient_name="calibrated_wavelength_coefficients",
            dataset_name=dataset_name,
            long_name="Calibrated wavelength",
            source="calibrated",
        )

    def _get_best_wavelength(
        self,
        band_path,
        dataset_name,
    ):
        """Generate wavelengths using the preferred solution.

        Calibrated wavelength coefficients are preferred when they contain
        usable data. Otherwise the nominal wavelength solution is used.
        """
        coefficient_name, source = self._select_wavelength_coefficients(band_path)

        return self._create_wavelength_dataset(
            band_path=band_path,
            coefficient_name=coefficient_name,
            dataset_name=dataset_name,
            long_name="Wavelength",
            source=source,
        )

    def get_dataset(
        self,
        ds_info,
    ):
        """Load a derived dataset."""
        band_path = ds_info["band_path"]
        dataset_name = ds_info["name"]

        match ds_info["derived_type"]:

            case "best":
                return self._get_best_wavelength(
                    band_path,
                    dataset_name,
                )

            case "nominal":
                return self._get_nominal_wavelength(
                    band_path,
                    dataset_name,
                )

            case "calibrated":
                return self._get_calibrated_wavelength(
                    band_path,
                    dataset_name,
                )

        raise KeyError(ds_info["derived_type"])


class Sentinel4WavelengthHandler(WavelengthHandler):
    """Generate wavelength datasets from Sentinel-4 spectral maps.

    Sentinel-4 products provide wavelength solutions as assigned and
    calibrated spectral-map coefficient datasets. These coefficients are
    evaluated using detector column metadata to reconstruct wavelength
    coordinates across the spectral axis.

    Three dataset variants may be exposed:

        * wavelength
        * assigned_wavelength
        * calibrated_wavelength

    The generic wavelength dataset automatically prefers the calibrated
    solution when available.
    """

    def discover(self):
        """Discover derived Sentinel-4 wavelength datasets.

        Assigned and calibrated wavelength datasets are advertised only when
        the corresponding spectral-map variables contain at least one
        Chebyshev coefficient.

        Products containing zero-length coefficient dimensions are treated
        as having no wavelength solution.

        Returns:
        -------
        dict
            Mapping of derived dataset name to Satpy dataset metadata.
        """
        derived = {}

        file_type = self.fh.filetype_info["file_type"]

        assigned_exists = set()
        calibrated_exists = set()

        for path, record in self.fh._records.items():

            if record.name not in (
                "assigned_spectral_map",
                "calibrated_spectral_map",
            ):
                continue

            detector_path = path.rsplit("/", 1)[0]

            prefix = detector_path.replace("/", "__")

            if record.name == "assigned_spectral_map" and self._has_coefficients(
                detector_path,
                "assigned_spectral_map",
            ):

                assigned_exists.add(detector_path)

                derived[f"{prefix}__assigned_wavelength"] = {
                    "name": f"{prefix}__assigned_wavelength",
                    "file_type": file_type,
                    "derived_type": "assigned",
                    "detector_path": detector_path,
                }

            elif record.name == "calibrated_spectral_map" and self._has_coefficients(
                detector_path,
                "calibrated_spectral_map",
            ):

                calibrated_exists.add(detector_path)

                derived[f"{prefix}__calibrated_wavelength"] = {
                    "name": f"{prefix}__calibrated_wavelength",
                    "file_type": file_type,
                    "derived_type": "calibrated",
                    "detector_path": detector_path,
                }

        for detector_path in assigned_exists | calibrated_exists:
            prefix = detector_path.replace("/", "__")

            derived[f"{prefix}__wavelength"] = {
                "name": f"{prefix}__wavelength",
                "file_type": file_type,
                "derived_type": "best",
                "detector_path": detector_path,
            }

        return derived

    def _has_calibrated(
        self,
        detector_path,
    ):
        """Return whether a calibrated spectral map is available."""
        return f"{detector_path}/calibrated_spectral_map" in self.fh._records

    def _get_best_wavelength(
        self,
        detector_path,
        dataset_name,
    ):
        """Generate wavelengths using the preferred Sentinel-4 solution.

        The calibrated spectral map is preferred when available. Otherwise
        the assigned spectral map is used.
        """
        if self._has_calibrated(detector_path):
            return self._create_dataset(
                detector_path=detector_path,
                coefficient_name=("calibrated_spectral_map"),
                dataset_name=dataset_name,
            )

        return self._create_dataset(
            detector_path=detector_path,
            coefficient_name=("assigned_spectral_map"),
            dataset_name=dataset_name,
        )

    def _chebyshev_axis(self, detector_path):
        """Construct the normalised Chebyshev evaluation axis.

        The axis is reconstructed from the detector column limits stored in
        the product metadata and spans the interval [-1, 1] required for
        Chebyshev polynomial evaluation.
        """
        i_min = int(self.fh[f"{detector_path}/column_min_spectral"])

        i_max = int(self.fh[f"{detector_path}/column_max_spectral"])

        ncols = abs(i_max - i_min) + 1

        i = np.arange(ncols)

        x = 2.0 * (i - i_min) / (i_max - i_min) - 1.0

        return x

    def _has_coefficients(
        self,
        detector_path,
        coefficient_name,
    ):
        """Return whether a Sentinel-4 spectral map contains any coefficients.

        Some Sentinel-4 calibration products contain spectral-map variables
        whose coefficient dimension has length zero, for example::

            (time_index, n_spatial, 0)

        These products do not provide a wavelength solution and derived
        wavelength datasets should not be advertised.
        """
        da = self.fh[f"{detector_path}/{coefficient_name}"]

        #
        # Empty coefficient dimension:
        #
        #     (time, spatial, 0)
        #
        # is used in some calibration products to indicate
        # that no wavelength solution is available.
        #
        if da.shape[-1] == 0:
            return False

        return True

    def _get_coefficients(
        self,
        detector_path,
        coefficient_name,
    ):
        """Load a Sentinel-4 spectral-map coefficient dataset.

        Raises:
        ------
        KeyError
            If the spectral map contains no Chebyshev coefficients.
        """
        da = self.fh[f"{detector_path}/{coefficient_name}"]

        if da.shape[-1] == 0:
            raise KeyError(f"{coefficient_name} contains no " f"Chebyshev coefficients")

        if isinstance(
            da,
            xr.DataArray,
        ):
            return da.data

        return da

    def _expand_wavelengths(
        self,
        coeffs,
        detector_path,
    ):
        """Evaluate Sentinel-4 spectral-map coefficients.

        Chebyshev coefficients are evaluated on the detector-specific
        spectral axis reconstructed from the detector column metadata.
        """
        x = self._chebyshev_axis(detector_path)

        wavelengths = np.polynomial.chebyshev.chebval(
            x,
            np.moveaxis(coeffs, -1, 0),
        )

        return np.moveaxis(
            wavelengths,
            -1,
            0,
        )

    def _create_dataset(
        self,
        *,
        detector_path,
        coefficient_name,
        dataset_name,
    ):

        coeffs = self._get_coefficients(
            detector_path,
            coefficient_name,
        )

        wavelengths = self._expand_wavelengths(
            coeffs,
            detector_path,
        )

        return xr.DataArray(
            wavelengths,
            dims=(
                "spectral_channel",
                "y",
                "x",
            ),
            name=dataset_name,
            attrs={
                "derived_from": coefficient_name,
            },
        )

    def get_dataset(
        self,
        ds_info,
    ):
        """Load a derived dataset."""
        detector_path = ds_info["detector_path"]

        dataset_name = ds_info["name"]
        match ds_info["derived_type"]:

            case "best":
                return self._get_best_wavelength(
                    detector_path,
                    dataset_name,
                )

            case "assigned":
                return self._create_dataset(
                    detector_path=detector_path,
                    coefficient_name=("assigned_spectral_map"),
                    dataset_name=dataset_name,
                )

            case "calibrated":
                return self._create_dataset(
                    detector_path=detector_path,
                    coefficient_name=("calibrated_spectral_map"),
                    dataset_name=dataset_name,
                )

        raise KeyError(ds_info["derived_type"])
