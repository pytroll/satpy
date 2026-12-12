"""Metadata index layer for the UVNS reader.

This module contains the pure metadata structures and helpers used by the
UVNS reader to describe the contents of a product file:

* :class:`VariableRecord` - immutable description of a discovered variable
* :class:`AttributeNormalizer` - backend-independent attribute normalisation
* :class:`DatasetNameRegistry` - deterministic unique Satpy dataset names
* :func:`resolve_variable_reference` - NetCDF variable reference resolution
* :class:`CoordinateResolver` - explicit ``coordinates`` attribute resolution

Nothing in this module performs file I/O or depends on the file handler;
it is a self-contained description of *what is in the file*.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

logger = logging.getLogger(__name__)

DIMENSION_RENAMES = {
    "scanline": "y",
    "ground_pixel": "x",
}

LATITUDE_UNITS = {
    "degree_north",
    "degrees_north",
    "degree_n",
    "degrees_n",
}

LONGITUDE_UNITS = {
    "degree_east",
    "degrees_east",
    "degree_e",
    "degrees_e",
}

SYNTHETIC_DIMENSION_PREFIXES = (
    "phony_dim",
    "phony_dimension",
)


@dataclass(frozen=True)
class VariableRecord:
    """Immutable description of a discovered file variable.

    VariableRecord instances form the reader's internal metadata index.

    Records contain:

    * canonical internal path
    * original variable name
    * generated dataset name
    * dimensions
    * shape
    * dtype
    * normalised attributes
    * VLEN metadata
    * compound-dtype metadata

    Records contain metadata only and never hold variable data.
    """

    path: str
    name: str
    dataset_name: str
    dimensions: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    attrs: Mapping[str, Any]
    is_vlen_string: bool = False
    is_compound: bool = False


class AttributeNormalizer:
    """Normalise backend-dependent NetCDF and HDF5 attribute values."""

    @classmethod
    def normalise_value(cls, value: Any) -> Any:
        """Return a stable representation of an attribute value.

        Existing Python strings are left intact other than removal of trailing
        NUL padding. Scalar byte strings are decoded as UTF-8. NumPy byte-string
        arrays are decoded element by element.

        Numeric values and arrays are returned unchanged.
        """
        if isinstance(value, str):
            return value.rstrip("\x00")

        if isinstance(value, (bytes, np.bytes_)):
            return (
                bytes(value)
                .decode(
                    "utf-8",
                    errors="strict",
                )
                .rstrip("\x00")
            )

        if isinstance(value, np.ndarray):
            return cls._normalise_array(value)

        if isinstance(value, tuple):
            return tuple(cls.normalise_value(item) for item in value)

        if isinstance(value, list):
            return [cls.normalise_value(item) for item in value]

        return value

    @classmethod
    def _normalise_array(cls, value: np.ndarray) -> Any:
        """Decode NumPy byte-string arrays and strip NUL padding."""
        if value.dtype.kind != "S":
            return value

        decoded = np.char.decode(
            value,
            "utf-8",
            errors="strict",
        )
        return np.char.rstrip(decoded, "\x00")

    @classmethod
    def normalise_attrs(
        cls,
        attrs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Normalise all values in an attribute mapping."""
        return {str(key): cls.normalise_value(value) for key, value in attrs.items()}


class DatasetNameRegistry:
    """Generate deterministic Satpy dataset names.

    Unique basenames are preserved.

    Duplicate basenames are disambiguated using the shortest
    unique path suffix.
    """

    def __init__(self, variable_paths: Iterable[str]):
        """Create a registry for the supplied internal paths."""
        self._paths = tuple(
            sorted(self.normalise_path(path) for path in variable_paths)
        )
        self._path_to_name = self._build_name_registry(self._paths)
        self._name_to_path = {
            dataset_name: path for path, dataset_name in self._path_to_name.items()
        }

    @staticmethod
    def normalise_path(path: str) -> str:
        """Return a canonical NetCDF internal path without a leading slash."""
        return str(path).strip().lstrip("/")

    @staticmethod
    def _short_name(path: str) -> str:
        """Return the basename of an internal path."""
        return path.rsplit("/", 1)[-1]

    @classmethod
    def _build_name_registry(
        cls,
        paths: tuple[str, ...],
    ) -> dict[str, str]:
        """Generate the shortest deterministic unique name for every path."""
        basename_counts = Counter(cls._short_name(path) for path in paths)
        result: dict[str, str] = {}

        for path in paths:
            parts = path.split("/")
            basename = parts[-1]

            if basename_counts[basename] == 1:
                result[path] = basename
                continue

            result[path] = cls._shortest_unique_suffix(path, paths)

        cls._validate_unique_names(result)
        return result

    @staticmethod
    def _shortest_unique_suffix(
        path: str,
        all_paths: tuple[str, ...],
    ) -> str:
        """Return the shortest path suffix that uniquely identifies a path."""
        parts = path.split("/")

        for suffix_length in range(2, len(parts) + 1):
            suffix = parts[-suffix_length:]

            matching_paths = [
                candidate
                for candidate in all_paths
                if candidate.split("/")[-suffix_length:] == suffix
            ]

            if len(matching_paths) == 1:
                return "__".join(suffix)

        return "__".join(parts)

    @staticmethod
    def _validate_unique_names(mapping: Mapping[str, str]) -> None:
        """Raise if a generated Satpy dataset name is not unique."""
        counts = Counter(mapping.values())
        duplicates = sorted(name for name, count in counts.items() if count > 1)

        if duplicates:
            raise ValueError(
                "Could not generate unique dynamic dataset names: " f"{duplicates!r}"
            )

    def dataset_name(self, path: str) -> str:
        """Return the Satpy dataset name for an internal variable path."""
        return self._path_to_name[self.normalise_path(path)]

    def variable_path(self, dataset_name: str) -> str:
        """Return the internal path for a Satpy dataset name."""
        return self._name_to_path[dataset_name]

    def contains_path(self, path: str) -> bool:
        """Return whether an internal path exists in the registry."""
        return self.normalise_path(path) in self._path_to_name


def resolve_variable_reference(
    records: Mapping[str, VariableRecord],
    reference: str,
    source_path: str = "",
) -> tuple[VariableRecord | None, str]:
    """Resolve a NetCDF variable reference against a record index.

    Used for both ``coordinates`` and ``ancillary_variables`` attributes,
    which store internal NetCDF variable references.

    Resolution order:

        1. Full path match.
        2. Same-group lookup relative to ``source_path``.
        3. Unique basename lookup.
        4. Ambiguity failure.

    Returns:
        Tuple of the resolved record (or ``None``) and a status of
        ``"resolved"``, ``"missing"`` or ``"ambiguous"``.
    """
    reference = DatasetNameRegistry.normalise_path(reference)

    record = records.get(reference)
    if record is not None:
        return record, "resolved"

    parent_group = source_path.rsplit("/", 1)[0]
    local_candidate = f"{parent_group}/{reference}"
    record = records.get(local_candidate)
    if record is not None:
        logger.debug(
            "Resolved reference %r via namespace-local lookup: %r",
            reference,
            local_candidate,
        )
        return record, "resolved"

    matches = [
        candidate
        for candidate in records.values()
        if candidate.name == reference
    ]
    if len(matches) == 1:
        return matches[0], "resolved"
    if len(matches) > 1:
        logger.debug(
            "Variable reference %r is ambiguous: %r",
            reference,
            [match.path for match in matches],
        )
        return None, "ambiguous"
    return None, "missing"


class CoordinateResolver:
    """Resolve explicit geographic coordinate relationships.

    Only coordinate variables explicitly referenced through the
    NetCDF ``coordinates`` attribute are considered.

    No file-wide search, shape heuristics or name guessing are used.
    """

    def __init__(
        self,
        records: Mapping[str, VariableRecord],
        names: DatasetNameRegistry,
    ):
        """Create a resolver for an indexed file."""
        self._records = records
        self._names = names
        self._referenced_coordinate_paths: set[str] = set()

    @property
    def referenced_coordinate_paths(self) -> frozenset:
        """Return every coordinate variable referenced by a dataset."""
        return frozenset(self._referenced_coordinate_paths)

    @staticmethod
    def geographic_role(attrs: Mapping[str, Any]) -> str | None:
        """Return latitude or longitude when metadata identifies the role."""
        standard_name = str(attrs.get("standard_name", "")).strip().lower()

        if standard_name == "latitude":
            return "latitude"

        if standard_name == "longitude":
            return "longitude"

        units = str(attrs.get("units", "")).strip().lower()

        if units in LATITUDE_UNITS:
            return "latitude"

        if units in LONGITUDE_UNITS:
            return "longitude"

        return None

    @staticmethod
    def _parse_coordinate_paths(value: Any) -> tuple[str, ...]:
        """Parse a NetCDF coordinates attribute into canonical paths."""
        if value is None:
            return ()

        raw_values: list[str]

        if isinstance(value, str):
            raw_values = value.split()
        elif isinstance(value, (tuple, list, np.ndarray)):
            raw_values = [str(v) for v in value]
        else:
            logger.warning(
                "Ignoring unsupported coordinates attribute type %s",
                type(value).__name__,
            )
            return ()

        return tuple(
            DatasetNameRegistry.normalise_path(path)
            for path in raw_values
            if path.strip()
        )

    @staticmethod
    def _axes_are_complementary(
        source: VariableRecord,
        longitude: VariableRecord,
        latitude: VariableRecord,
    ) -> bool:
        """Return True for 1-D lon/lat axes spanning the source grid.

        A complementary pair stores longitude along one source dimension
        and latitude along another (regular grids saved as 1-D axes);
        together they broadcast to the source variable's 2-D shape.
        """
        if len(longitude.dimensions) != 1 or len(latitude.dimensions) != 1:
            return False
        if longitude.dimensions == latitude.dimensions:
            return False
        lengths = dict(zip(source.dimensions, source.shape))
        for axis in (longitude, latitude):
            dim = axis.dimensions[0]
            if dim not in lengths or lengths[dim] != axis.shape[0]:
                return False
        return True


    @staticmethod
    def _coordinates_are_compatible(
        source: VariableRecord,
        longitude: VariableRecord,
        latitude: VariableRecord,
    ) -> bool:
        """Validate a geographic coordinate pair against a source variable."""
        if longitude.dimensions != latitude.dimensions:
            if not CoordinateResolver._axes_are_complementary(
                source, longitude, latitude,
            ):
                logger.warning(
                    "Longitude %r and latitude %r have different "
                    "dimensions: %r and %r (not axes of %r)",
                    longitude.path,
                    latitude.path,
                    longitude.dimensions,
                    latitude.dimensions,
                    source.path,
                )
                return False
        else:

            if longitude.shape != latitude.shape:
                logger.warning(
                    "Longitude %r and latitude %r have different shapes: " "%r and %r",
                    longitude.path,
                    latitude.path,
                    longitude.shape,
                    latitude.shape,
                )
                return False

            source_dimensions = set(source.dimensions)

            for dim, size in zip(longitude.dimensions, longitude.shape):
                if dim in source_dimensions:
                    continue

                # Singleton dimensions (e.g. TROPOMI's leading time
                # dimension) may exist only on the coordinate pair; they
                # are squeezed when the coordinates are loaded.
                if size == 1:
                    continue

                logger.debug(
                    "Coordinate dimension %r (size %d) is not present in "
                    "dimensions %r for dataset %r",
                    dim,
                    size,
                    source.dimensions,
                    source.path,
                )
                return False

            return True

        return True

    def _satellite_coordinate_pair(
        self,
        record: VariableRecord,
        coordinate_paths: tuple[str, ...],
    ) -> tuple[VariableRecord, VariableRecord] | None:
        """Fall back to the satellite position pair sharing the grid.

        Products such as S5P L1B RA_BD6 attach a blanket ``coordinates``
        attribute pointing at the full geodetic grid
        ``(time, scanline, ground_pixel)`` to every OBSERVATIONS
        variable, including scanline-level datasets like
        ``measurement_quality`` whose own dimensions are only
        ``(time, scanline)``.  ``satellite_longitude`` and
        ``satellite_latitude`` provide the matching geolocation: they
        are found only beneath the declared pair's directory (for
        example ``PRODUCT/`` also holds
        ``PRODUCT/SUPPORT_DATA/GEOLOCATIONS/satellite_*``), so the
        search stays bounded by the ``coordinates`` attribute - no
        whole-file coordinate hunt is performed.  Products without such
        a pair (e.g. the Sentinel-4 CHK files) simply fall through to
        the silent rejection in :meth:`resolve`.
        """
        for directory in self._declared_coordinate_directories(
            self._declared_references(record, coordinate_paths),
        ):
            pair = self._satellite_pair_under(
                directory, record, coordinate_paths,
            )
            if pair is not None:
                return pair

        return None

    @staticmethod
    def _declared_references(
        record: VariableRecord,
        coordinate_paths: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Return raw ``coordinates`` references, else the parsed ones.

        The raw attribute keeps the file's original path spelling,
        which matches the record keys; the parsed form may be
        canonicalised differently (leading slash, case).
        """
        raw = record.attrs.get("coordinates")
        if isinstance(raw, str) and raw.split():
            return tuple(raw.split())
        if isinstance(raw, (tuple, list)) and raw:
            return tuple(str(value) for value in raw)
        return coordinate_paths

    @staticmethod
    def _declared_coordinate_directories(
        references: tuple[str, ...],
    ) -> list[str]:
        """Return the distinct directories of the declared references."""
        directories: list[str] = []
        for reference in references:
            directory, _, _ = reference.rpartition("/")
            if directory and directory not in directories:
                directories.append(directory)
        return directories

    @staticmethod
    def _satellite_candidates(
        directory: str,
        records: Mapping[str, VariableRecord],
    ) -> dict[str, dict[str, VariableRecord]]:
        """Group satellite position records beneath ``directory``.

        Matching is tolerant of the canonical path form applied by
        :meth:`DatasetNameRegistry.normalise_path`: leading slashes and
        case may differ from the record keys.
        """
        target = directory.strip("/").lower()
        candidates: dict[str, dict[str, VariableRecord]] = {}
        if not target:
            return candidates
        for path, candidate in records.items():
            if not path.strip("/").lower().startswith(target + "/"):
                continue
            basename = path.rsplit("/", 1)[-1]
            if basename in ("satellite_longitude", "satellite_latitude"):
                parent = path.rsplit("/", 1)[0]
                candidates.setdefault(parent, {})[basename] = candidate
        return candidates

    def _satellite_pair_under(
        self,
        directory: str,
        record: VariableRecord,
        coordinate_paths: tuple[str, ...],
    ) -> tuple[VariableRecord, VariableRecord] | None:
        """Return a compatible satellite pair beneath ``directory``."""
        candidates = self._satellite_candidates(directory, self._records)
        for parent in sorted(candidates):
            pair = candidates[parent]
            if len(pair) != 2 or not self._usable_satellite_pair(
                pair, record,
            ):
                continue
            logger.debug(
                "Using satellite position coordinates %r and %r for "
                "%r instead of the declared pair %r",
                pair["satellite_longitude"].path,
                pair["satellite_latitude"].path,
                record.path,
                coordinate_paths,
            )
            return pair["satellite_longitude"], pair["satellite_latitude"]

        return None

    def _usable_satellite_pair(
        self,
        pair: dict[str, VariableRecord],
        record: VariableRecord,
    ) -> bool:
        """Validate geographic roles and dimension compatibility."""
        longitude_record = pair["satellite_longitude"]
        latitude_record = pair["satellite_latitude"]
        if self.geographic_role(longitude_record.attrs) is None:
            return False
        if self.geographic_role(latitude_record.attrs) is None:
            return False
        return self._coordinates_are_compatible(
            record, longitude_record, latitude_record,
        )

    def resolve(self, record: VariableRecord) -> tuple[str, ...]:
        """Return Satpy dataset names for explicit geographic coordinates.

        Only variables referenced by the source variable's ``coordinates``
        attribute are considered. No whole-file latitude or longitude search
        is performed.
        """
        coordinate_paths = self._parse_coordinate_paths(
            record.attrs.get("coordinates"),
        )

        if not coordinate_paths:
            return ()

        geographic_records = self._collect_geographic_records(
            record,
            coordinate_paths,
        )

        if geographic_records is None:
            return ()

        longitude_record = geographic_records["longitude"]
        latitude_record = geographic_records["latitude"]

        if not self._coordinates_are_compatible(
            record,
            longitude_record,
            latitude_record,
        ):
            fallback_pair = self._satellite_coordinate_pair(
                record, coordinate_paths,
            )
            if fallback_pair is None:
                logger.debug(
                    "No attachable coordinate pair for %r: declared "
                    "%r do not share its dimensions",
                    record.path,
                    coordinate_paths,
                )
                return ()
            longitude_record, latitude_record = fallback_pair

        self._referenced_coordinate_paths.update(
            (
                longitude_record.path,
                latitude_record.path,
            )
        )

        return (
            self._names.dataset_name(longitude_record.path),
            self._names.dataset_name(latitude_record.path),
        )

    def _collect_geographic_records(
        self,
        record: VariableRecord,
        coordinate_paths: tuple[str, ...],
    ) -> dict[str, VariableRecord] | None:
        """Group referenced coordinates by geographic role.

        Missing and non-geographic references are skipped with a log
        message. Returns ``None`` when two references claim the same
        geographic role; pair completeness is validated separately by
        :meth:`_validate_geographic_pair`.
        """
        geographic_records: dict[str, VariableRecord] = {}

        for coordinate_reference in coordinate_paths:
            coordinate_record, ref_status = (
                self._resolve_coordinate_reference_with_status(
                    coordinate_reference,
                    record,
                )
            )

            if coordinate_record is None:
                if ref_status == "missing":
                    logger.warning(
                        "Dataset %r references missing coordinate "
                        "variable %r",
                        record.path,
                        coordinate_reference,
                    )
                else:
                    logger.debug(
                        "Dataset %r: coordinate variable %r not attached "
                        "(%s)",
                        record.path,
                        coordinate_reference,
                        ref_status,
                    )
                continue

            role = self.geographic_role(coordinate_record.attrs)

            if role is None:
                logger.debug(
                    "Ignoring non-geographic coordinate %r referenced by %r",
                    coordinate_record.path,
                    record.path,
                )
                continue

            previous_record = geographic_records.get(role)

            if (
                previous_record is not None
                and previous_record.path != coordinate_record.path
            ):
                logger.warning(
                    "Dataset %r references more than one %s coordinate: "
                    "%r and %r",
                    record.path,
                    role,
                    previous_record.path,
                    coordinate_record.path,
                )
                return None

            geographic_records[role] = coordinate_record

        return self._validate_geographic_pair(geographic_records, record)

    def _validate_geographic_pair(
        self,
        geographic_records: dict[str, VariableRecord],
        record: VariableRecord,
    ) -> dict[str, VariableRecord] | None:
        """Return the role map only when it forms a complete lon/lat pair."""
        if set(geographic_records) == {"longitude", "latitude"}:
            return geographic_records

        if geographic_records:
            logger.warning(
                "Dataset %r has an incomplete geographic coordinate pair: %r",
                record.path,
                {role: rec.path for role, rec in geographic_records.items()},
            )

        return None

    def _resolve_coordinate_reference_with_status(
        self,
        reference: str,
        source_record: VariableRecord,
    ) -> tuple[VariableRecord | None, str]:
        """Resolve a reference and keep its resolution status.

        The status is ``"resolved"``, ``"missing"`` or ``"ambiguous"``
        (see :func:`resolve_variable_reference`), letting callers tell a
        genuinely absent reference - worth a warning - from an
        ambiguous one, whose detail is already logged.
        """
        return resolve_variable_reference(
            self._records,
            reference,
            source_record.path,
        )

    def _resolve_coordinate_reference(
        self,
        reference: str,
        source_record: VariableRecord,
    ) -> VariableRecord | None:
        """Resolve a coordinate reference.

        Delegates to :func:`resolve_variable_reference`, shared with
        ancillary reference resolution.
        """
        record, _status = resolve_variable_reference(
            self._records,
            reference,
            source_record.path,
        )
        return record
