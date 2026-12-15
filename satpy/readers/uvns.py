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
* translates NetCDF ``ancillary_variables`` references into Satpy dataset
  names so ancillary datasets load with their parent dataset;
* normalises known byte-string attribute representations;
* performs no shape-based coordinate guessing.

Metadata index structures (records, name registry, coordinate resolution)
live in :mod:`satpy.readers._uvns_metadata`.

Legacy recovery logic is intentionally not included here. It should be added
later only for representative products that demonstrably require it.
"""

from __future__ import annotations

import logging
import os
import re
import warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Mapping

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
    resolve_variable_reference,
)
from satpy.readers._uvns_wavelength import (  # noqa: F401 - re-exported for compat
    DatasetDerivations,
    Sentinel4WavelengthHandler,
    Sentinel5WavelengthHandler,
    WavelengthHandler,
)
from satpy.readers.core.netcdf import NetCDF4FileHandler

logger = logging.getLogger(__name__)

def _coerce_attribute(value):
    """Convert attribute values netCDF4 refuses to decode into plain Python.

    Compound (structured) attributes become dicts (scalar records) or lists
    of dicts (array records); bytes are decoded to str.
    """
    import numpy as np

    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            if value.shape == ():
                return {name: _coerce_attribute(value[name]) for name in value.dtype.names}
            return [{name: _coerce_attribute(item[name]) for name in value.dtype.names}
                    for item in value]
        if value.dtype.kind in ("S", "O"):
            return [_coerce_attribute(item) for item in value.tolist()]
        return value.tolist()
    if isinstance(value, np.void) and value.dtype.names:
        return {name: _coerce_attribute(value[name]) for name in value.dtype.names}
    if isinstance(value, np.generic):
        item = value.item()
        return item.decode("utf-8", "replace") if isinstance(item, bytes) else item
    if isinstance(value, (list, tuple)):
        return [_coerce_attribute(item) for item in value]
    return value


def _read_raw_attribute(filename, key, attr_name):
    """Read an attribute netCDF4 reports as an unsupported datatype.

    netCDF4 cannot decode compound (structured) attribute values; h5py can
    read them at the HDF5 level. Returns a coerced plain-Python value, or
    None when the attribute cannot be recovered.
    """
    try:
        import h5py
    except ImportError:
        return None
    parts = key.split("/")
    group = "/".join(parts[:-1])
    var_name = parts[-1]
    try:
        with h5py.File(filename, "r") as h5f:
            node = h5f[group] if group else h5f
            if var_name not in node:
                return None
            if attr_name not in node[var_name].attrs:
                return None
            raw = node[var_name].attrs[attr_name]
        return _coerce_attribute(raw)
    except Exception:
        return None


class UVNSFileHandler(NetCDF4FileHandler):
    """Dynamically discover and load UVNS-family file variables."""

    def read_variable(self, *args, **kwargs):
        """Read a variable with the reader's advisory notices muted."""
        with warnings.catch_warnings():
            self._mute_advisory_notices()
            return super().read_variable(*args, **kwargs)

    def _get_dataset(self, *args, **kwargs):
        """Open the dataset with the reader's advisory notices muted."""
        with warnings.catch_warnings():
            self._mute_advisory_notices()
            return super()._get_dataset(*args, **kwargs)

    def _mute_advisory_notices(self):
        """Register the reader-scoped advisory filters.

        The duplicate-dimension notice and xarray's chunk-alignment hint
        (the reader's fixed chunk size can split the product's stored
        chunks) are both informational: the data loads correctly either
        way. Only these exact messages are muted, so every other warning
        from the shared backend still propagates.
        """
        warnings.filterwarnings(
            "ignore",
            message="Duplicate dimension names present",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="The specified chunks separate the stored chunks",
        )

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
    @property
    def start_time(self):
        """Return the product start time."""
        return self._resolve_file_time("start")

    @property
    def end_time(self):
        """Return the product end time."""
        return self._resolve_file_time("end")

    _GLOBAL_TIME_ATTRS = {
        "start": ("time_coverage_start", "start_time", "time_reference"),
        "end": ("time_coverage_end", "end_time"),
    }

    def _resolve_file_time(self, which):
        """Return the product start or end time.

        Resolution order:

        1. Filename pattern metadata (``start_time`` / ``end_time``).
        2. Global file attributes (``time_coverage_start`` and similar).
        3. Timestamps embedded in the filename.
        4. The file modification time, with a warning (start only).

        The reader's generic file patterns capture no timestamps, so
        the attribute and filename fallbacks are what most UVNS
        products actually use. ``end`` falls back to the resolved
        start time before the modification-time last resort.
        """
        for source in (
            self._time_from_filename_info,
            self._time_from_global_attrs,
            self._time_from_filename_text,
        ):
            value = source(which)
            if value is not None:
                logger.debug(
                    "Resolved %s time via %s: %s",
                    which,
                    source.__name__,
                    value,
                )
                return value

        if which == "end":
            return self._resolve_file_time("start")

        logger.warning(
            "No start time found in filename metadata, file attributes or "
            "filename text for %s; using file modification time",
            self.filename,
        )
        return datetime.fromtimestamp(os.path.getmtime(self.filename))

    def _time_from_filename_info(self, which):
        """Return a pattern-derived time from the filename metadata."""
        key = "start_time" if which == "start" else "end_time"
        value = self.filename_info.get(key)
        return value if isinstance(value, datetime) else None

    def _time_from_global_attrs(self, which):
        """Return a time parsed from a global file attribute."""
        for name in self._GLOBAL_TIME_ATTRS[which]:
            value = self.file_content.get(f"/attr/{name}")
            parsed = self._parse_time_value(value)
            if parsed is not None:
                return parsed
        return None

    def _time_from_filename_text(self, which):
        """Return a timestamp parsed from the filename text.

        The earliest timestamp in the filename is the product start;
        the second earliest is the product end. Later stamps in these
        filenames are processing or nominal times, so a plain
        first/last rule would report those as the product range.
        """
        filename = getattr(self, "filename", None)
        if not filename:
            return None
        basename = os.path.basename(filename)
        for pattern in (r"\d{8}T\d{6}", r"\d{14}"):
            parsed = sorted(
                stamp
                for stamp in (
                    self._parse_time_string(match)
                    for match in re.findall(pattern, basename)
                )
                if stamp is not None
            )
            if not parsed:
                continue
            if which == "start":
                return parsed[0]
            return parsed[1] if len(parsed) > 1 else parsed[0]
        return None

    @staticmethod
    def _parse_time_value(value):
        """Parse a global attribute value into a naive UTC datetime."""
        if isinstance(value, (bytes, np.bytes_)):
            value = bytes(value).decode("utf-8", errors="replace")
        if not isinstance(value, str):
            return None
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1]
        if text.endswith(" UTC"):
            text = text[:-4]
        for candidate in (text, text.replace(" ", "T", 1)):
            try:
                parsed = datetime.fromisoformat(candidate)
            except ValueError:
                continue
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            return parsed
        return None

    @staticmethod
    def _parse_time_string(raw):
        """Parse a compact filename timestamp into a datetime."""
        for time_format in ("%Y%m%dT%H%M%S", "%Y%m%d%H%M%S"):
            try:
                return datetime.strptime(raw, time_format)
            except ValueError:
                continue
        return None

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
    def _parse_dtype(dtype):
        """Return *dtype* as a numpy dtype, or None when unparsable."""
        if dtype is None:
            return None

        try:
            return np.dtype(dtype)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _dtype_is_vlen(dtype) -> bool:
        """Return True when an indexed dtype represents VLEN storage.

        Object dtypes without structure are variable-length at the raw
        HDF5 level. Compound dtypes report kind ``"V"`` with named fields
        and are excluded. A false positive only forces an eager open; a
        false negative can crash the backend.
        """
        dt = UVNSFileHandler._parse_dtype(dtype)

        return dt is not None and dt.kind == "O" and dt.names is None

    @staticmethod
    def _dtype_is_compound(dtype) -> bool:
        """Return True when an indexed dtype represents compound storage.

        Compound (structured) dtypes report kind ``"V"`` with named
        fields. The h5netcdf stack reads them lazily through a
        flat-dtype view whose size must divide the compound item size,
        which raises ``ValueError`` at compute time — too late for the
        standard fallback in :meth:`_get_item` to catch. Such variables
        are therefore read eagerly through the netCDF4 fallback.
        """
        dt = UVNSFileHandler._parse_dtype(dtype)

        return dt is not None and dt.kind == "V" and dt.names is not None

    def _build_variable_records(self) -> dict[str, VariableRecord]:
        """Build structural records from Satpy's indexed file content."""
        records: dict[str, VariableRecord] = {}

        for raw_path in self._variable_paths():
            path = DatasetNameRegistry.normalise_path(raw_path)

            attrs = self._get_indexed_variable_attrs(raw_path)

            dimensions = tuple(self.file_content[raw_path + "/dimensions"])
            shape = tuple(self.file_content[raw_path + "/shape"])
            raw_dtype = self.file_content[raw_path + "/dtype"]
            dtype = str(raw_dtype)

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
                is_compound=self._dtype_is_compound(raw_dtype),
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
                is_compound=record.is_compound,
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
        return {
            record.dataset_name: self._build_dataset_info(record)
            for record in self._records.values()
        }

    def _build_dataset_info(self, record) -> dict[str, Any]:
        """Build the Satpy dataset description for one variable record."""
        ds_info = dict(record.attrs)

        # Preserve the source attribute for diagnostics, but don't pass its
        # internal NetCDF paths directly to Satpy.
        raw_coordinates = ds_info.pop("coordinates", None)

        # Ancillary references are internal NetCDF paths; translate them to
        # Satpy dataset names so yaml_reader can resolve them at load time.
        raw_ancillary = ds_info.pop("ancillary_variables", None)

        ds_info.update(
            {
                "name": record.dataset_name,
                "file_key": record.path,
                "file_type": self.filetype_info["file_type"],
                "source_dimensions": record.dimensions,
                "source_shape": record.shape,
            }
        )

        if raw_coordinates is not None:
            ds_info["source_coordinates"] = raw_coordinates

        geographic_role = self._coordinate_resolver.geographic_role(
            record.attrs,
        )

        if geographic_role is not None:
            # yaml_reader's coordinate fallback identifies lon/lat
            # exclusively via standard_name.
            ds_info.setdefault("standard_name", geographic_role)
        else:
            self._apply_coordinate_references(ds_info, record)

        if raw_ancillary is not None:
            self._apply_ancillary_references(
                ds_info,
                record,
                raw_ancillary,
            )

        return ds_info

    def _apply_coordinate_references(self, ds_info, record):
        """Attach resolved coordinate dataset names to a dataset info."""
        coordinates = self._coordinate_resolver.resolve(record)
        if coordinates:
            ds_info["coordinates"] = coordinates

    def _apply_ancillary_references(self, ds_info, record, raw_ancillary):
        """Translate NetCDF ancillary paths to Satpy dataset names.

        The NetCDF ``ancillary_variables`` attribute stores internal
        variable paths, but Satpy resolves ancillary datasets by dataset
        name when a dataset is loaded. References are resolved through
        the record index at discovery time, so unresolvable references
        are reported once per file instead of failing on every dataset
        load.
        """
        if isinstance(raw_ancillary, str):
            references = raw_ancillary.split()
        elif isinstance(raw_ancillary, (list, tuple, np.ndarray)):
            references = [str(ref) for ref in raw_ancillary]
        else:
            logger.warning(
                "Ignoring unsupported ancillary_variables type %s on %r",
                type(raw_ancillary).__name__,
                record.path,
            )
            return

        names = []
        for reference in references:
            ancillary_record, status = resolve_variable_reference(
                self._records,
                reference,
                record.path,
            )
            if ancillary_record is None and status == "missing":
                # Path resolution is scoped to the referring variable's
                # directory; a reference by name can point at a variable
                # stored in another group. Fall back to a unique match on
                # the variable's basename so valid ancillary links are
                # not dropped.
                ancillary_record = self._ancillary_record_by_basename(
                    reference,
                )

            if ancillary_record is None:
                # References to variables the file does not carry are a
                # known product quirk: the datasets load fine without
                # them, so this is only interesting when debugging a
                # file. Any other status - for example an ambiguous
                # reference this reader cannot resolve - stays a warning.
                log = logger.debug if status == "missing" else logger.warning
                log(
                    "Dataset %r references unresolvable ancillary variable "
                    "%r (%s)",
                    record.path,
                    reference,
                    status,
                )
                continue
            names.append(ancillary_record.dataset_name)

        if names:
            ds_info["ancillary_variables"] = names

    def _ancillary_record_by_basename(self, reference):
        """Return the record whose variable name matches ``reference``.

        Returns ``None`` unless exactly one record matches, so an
        ambiguous name never resolves to an arbitrary variable.
        """
        name = str(reference).rsplit("/", 1)[-1]
        matches = [
            rec
            for rec in self._records.values()
            if rec.path.rsplit("/", 1)[-1] == name
        ]
        return matches[0] if len(matches) == 1 else None

    def _get_item(self, key, always_cache):
        """Read an item, applying UVNS-specific fallbacks.

        The standard opener handles normal variables. Three UVNS-specific
        cases are handled here, in one place:

        1. Compound-dtype variables are read eagerly through the
           netCDF4 fallback. The h5netcdf stack applies a flat-dtype
           view at compute time that raises ``ValueError`` for
           structured dtypes, so the failure never surfaces during the
           lazy read where the standard fallback could catch it.
        2. Variables the xarray/h5netcdf stack cannot read during the
           standard open (malformed time/dimension metadata) fall back
           to a direct netCDF4 read.
        3. VLEN string variables are loaded eagerly — lazy dask access
           to HDF5 VLEN datasets can crash the h5py/h5netcdf stack.
        """
        record = self._uvns_record(key)

        if record is not None and (
            record.is_compound
            or len(set(record.dimensions)) != len(record.dimensions)
        ):
            if key in self.cached_variables:
                return self.cached_variables[key]
            logger.debug(
                "Reading compound-dtype variable via netCDF4 fallback: %s",
                key,
            )
            return self._netcdf4_fallback(key)

        try:
            val = super()._get_item(key, always_cache)
        except Exception:
            logger.debug(
                "Standard read failed for %s; trying netCDF4 fallback",
                key,
                exc_info=True,
            )
            return self._netcdf4_fallback(key)

        if self._requires_eager_load(record, val):
            logger.debug("Opening VLEN string variable eagerly: %s", key)
            val = val.load()
            self.cached_variables[key] = val

        return val

    def _broadcast_geographic_axis(self, key, data):
        """Broadcast a 1-D geographic axis onto its complementary grid.

        Regular grids store longitude along one dimension and latitude
        along another; satpy needs both coordinate arrays on the source
        variable's grid, so the 1-D axis is expanded to the shape of the
        2-D record that spans both axes.
        """
        if not isinstance(key, str) or not isinstance(data, xr.DataArray):
            return data
        records = getattr(self, "_records", None) or {}
        record = records.get(key)
        if record is None or len(record.dimensions) != 1:
            return data
        partner_name = {
            "longitude": "latitude",
            "latitude": "longitude",
        }.get(key.rsplit("/", 1)[-1])
        if partner_name is None:
            return data
        group, sep, _ = key.rpartition("/")
        partner_path = f"{group}/{partner_name}" if sep else partner_name
        target = self._grid_record_for_axes(records, record,
                                            records.get(partner_path))
        if target is None:
            return data
        return self._expand_axis_to_grid(data, record, target)

    @staticmethod
    def _grid_record_for_axes(records, record, partner):
        """Return the 2-D record spanning both axis dimensions, if any."""
        if partner is None or len(partner.dimensions) != 1:
            return None
        if partner.dimensions == record.dimensions:
            return None
        wanted = {partner.dimensions[0], record.dimensions[0]}
        return next(
            (candidate for candidate in records.values()
             if len(candidate.dimensions) == 2
             and set(candidate.dimensions) == wanted),
            None,
        )

    @staticmethod
    def _expand_axis_to_grid(data, record, target):
        """Reshape and broadcast a 1-D axis array onto the target grid."""
        axis_dim = record.dimensions[0]
        if axis_dim not in target.dimensions:
            return data
        if tuple(data.dims) == tuple(target.dimensions):
            return data
        if tuple(data.dims) != (axis_dim,):
            return data
        layout = [1] * len(target.dimensions)
        layout[target.dimensions.index(axis_dim)] = data.shape[0]
        arr = data.data.reshape(tuple(layout))
        try:
            import dask.array as da
        except ImportError:
            da = None
        if da is not None and isinstance(arr, da.Array):
            arr = da.broadcast_to(arr, tuple(target.shape))
        else:
            arr = np.broadcast_to(np.asanyarray(arr), tuple(target.shape))
        return xr.DataArray(
            data=arr,
            dims=target.dimensions,
            attrs=dict(data.attrs or {}),
            name=data.name,
        )


    def __getitem__(self, key):
        """Read keys via the base handler, muting the reader's advisory noise.

        Beyond the shared advisory filters, netCDF4 emits 'unsupported
        Compound type, skipping...' for structured attributes it cannot
        decode; such values are recovered separately via the h5py
        fallback.
        """
        with warnings.catch_warnings():
            self._mute_advisory_notices()
            warnings.filterwarnings("ignore", message=".*unsupported Compound.*")
            data = super().__getitem__(key)
        return self._broadcast_geographic_axis(key, data)

    def _open_root_store(self, *args, **kwargs):
        """Open the root store while muting netCDF4 compound noise.

        netCDF4 emits 'unsupported Compound type, skipping...' when it
        encounters structured attribute values it cannot decode;
        such values are recovered separately via the h5py fallback.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Duplicate dimension names present",
                category=UserWarning,
            )
            warnings.filterwarnings("ignore", message=".*unsupported Compound.*")
            return super()._open_root_store(*args, **kwargs)

    def _netcdf4_fallback(self, key):
        """Read *key* eagerly with netCDF4 and cache the result."""
        val = self._read_via_netcdf4(key)
        self.cached_variables[key] = val
        return val

    @staticmethod
    def _requires_eager_load(record, val):
        """Return whether a VLEN-backed value must be loaded eagerly.

        Lazy dask access to HDF5 VLEN datasets can crash the
        h5py/h5netcdf stack, so such values are read eagerly.
        """
        if record is None or not record.is_vlen_string:
            return False

        if not isinstance(val, xr.DataArray):
            return False

        return val.chunks is not None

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

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Duplicate dimension names present",
                category=UserWarning,
            )
            warnings.filterwarnings("ignore", message=".*unsupported Compound.*")
            ds = netCDF4.Dataset(self.filename)
        try:
            grp = ds if group is None else ds[group]
            var = grp.variables[name]
            data = var[...]

            attrs = {}
            for attr_name in var.ncattrs():
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        value = var.getncattr(attr_name)
                    if any("unsupported Compound" in str(w.message) for w in caught):
                        raise KeyError("unsupported Compound attribute")
                    attrs[attr_name] = value
                except Exception:
                    raw = _read_raw_attribute(self.filename, key, attr_name)
                    if raw is not None:
                        attrs[attr_name] = raw
                    else:
                        logger.warning(
                            "Skipping unreadable attribute %r on %r",
                        attr_name,
                        key,
                    )

            logger.debug(
                "Loaded variable via netCDF4 fallback: %s (dtype=%s)",
                key,
                data.dtype,
            )
            return xr.DataArray(
                data=data,
                dims=self._deduplicate_dimension_names(var.dimensions),
                attrs=attrs,
                name=name,
            )
        finally:
            ds.close()

    def available_datasets(self, configured_datasets=None):
        """Report configured and dynamically discovered datasets."""
        handled_paths: set[str] = set()

        yield from self._configured_datasets(configured_datasets, handled_paths)

        for path, record in self._records.items():
            if path in handled_paths:
                continue
            yield True, self._dataset_infos[record.dataset_name].copy()

        for ds_info in self._derived_dataset_infos.values():
            yield True, ds_info.copy()

    def _configured_datasets(self, configured_datasets, handled_paths):
        """Merge configured datasets with the dynamic record index."""
        for is_available, configured_info in configured_datasets or []:
            ds_info = configured_info.copy()
            normalised_file_key = self._configured_file_key(ds_info)

            if not self._handles_configured_dataset(
                ds_info,
                normalised_file_key,
            ):
                yield is_available, ds_info
                continue

            handled_paths.add(normalised_file_key)
            dynamic_name = self._name_registry.dataset_name(normalised_file_key)
            merged_info = self._dataset_infos[dynamic_name].copy()
            merged_info.update(ds_info)
            merged_info["file_key"] = normalised_file_key
            yield True, merged_info

    def _configured_file_key(self, ds_info):
        """Return the normalised variable path a configured dataset targets."""
        file_key = ds_info.get("file_key", ds_info.get("name"))
        if file_key is None:
            return None
        return DatasetNameRegistry.normalise_path(file_key)

    def _handles_configured_dataset(self, ds_info, normalised_file_key):
        """Return whether this handler serves the configured dataset."""
        if normalised_file_key not in self._records:
            return False
        return bool(self.file_type_matches(ds_info["file_type"]))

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

        # The variable's own attributes still carry the raw NetCDF
        # ``ancillary_variables`` paths. Publish the names translated
        # against this file's records instead (empty when every
        # reference is unresolvable), so yaml_reader's load-time
        # resolution only ever sees Satpy dataset names.
        if "ancillary_variables" in ds_info or "ancillary_variables" in data.attrs:
            data.attrs["ancillary_variables"] = ds_info.get(
                "ancillary_variables", []
            )

        data = self._squeeze_leading_time_dimension(data)

        attrs = AttributeNormalizer.normalise_attrs(data.attrs)

        attrs.update(self._public_dataset_metadata(ds_info))

        data.attrs = attrs

        if data.name != ds_id["name"]:

            data = data.rename(ds_id["name"])

        return data

    @staticmethod
    def _squeeze_leading_time_dimension(data):
        """Drop a leading size-1 time dimension if present.

        yaml_reader builds SwathDefinitions from (lons, lats) pairs and
        cannot handle a leading size-1 time dimension (TROPOMI-style
        (time, y, x) coordinates).
        """
        if not data.dims:
            return data

        if data.dims[0] != "time" or data.shape[0] != 1:
            return data

        return data.isel(time=0)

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
        data = UVNSFileHandler._rename_known_dimensions(data)

        new_dims = UVNSFileHandler._deduplicate_dimension_names(data.dims)
        if new_dims == tuple(data.dims):
            return data

        logger.debug(
            "Normalising duplicate dimensions %r -> %r",
            data.dims,
            new_dims,
        )
        return xr.DataArray(
            data=data.data,
            dims=new_dims,
            attrs=data.attrs,
            name=data.name,
        )

    @staticmethod
    def _rename_known_dimensions(data):
        """Apply the known mission-to-Satpy dimension renames."""
        rename_mapping = {
            old_name: new_name
            for old_name, new_name in DIMENSION_RENAMES.items()
            if old_name in data.dims
        }
        if not rename_mapping:
            return data
        return data.rename(rename_mapping)

    @staticmethod
    def _deduplicate_dimension_names(dims):
        """Return dimension names with deterministic suffixes for repeats."""
        counts = Counter(dims)
        duplicates = {
            dim for dim, count in counts.items() if count > 1
        }

        seen = Counter()
        new_dims = []
        for dim in dims:
            if dim not in duplicates:
                new_dims.append(dim)
                continue
            suffix = UVNSFileHandler._duplicate_dimension_suffix(seen[dim])
            new_dims.append(f"{dim}_{suffix}")
            seen[dim] += 1
        return tuple(new_dims)

    @staticmethod
    def _duplicate_dimension_suffix(index):
        """Return the suffix used for the index-th repeated dimension."""
        if index < 3:
            return ("x", "y", "z")[index]
        return str(index)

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
