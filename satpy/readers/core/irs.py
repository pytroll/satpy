"""Shared NetCDF reader functionality for MTG Infrared Sounder (IRS) products.

The Level 1B PC reader exposes the stored principal-component scores; it does
not reconstruct spectra, which requires the external/global PC basis. Future
IRS product readers can build on this base for common NetCDF handling.
"""

from __future__ import annotations

import datetime as dt
import os
import re
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from satpy.readers.core.netcdf import NetCDF4FileHandler
from satpy.readers.core.platform import PLATFORM_NAMES
from satpy.readers.core.remote import FSFile

if TYPE_CHECKING:
    from satpy.dataset.dataid import DataID


class IRSNetCDFFileHandler(NetCDF4FileHandler):
    """Base class for MTG Infrared Sounder readers."""

    product_type: str | None = None

    def __init__(
        self,
        filename: str | os.PathLike[str] | FSFile,
        filename_info: dict[str, Any],
        filetype_info: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """Initialize the handler and discover spatial datasets."""
        if isinstance(filename, FSFile):
            kwargs.setdefault("engine", "h5netcdf")
        super().__init__(filename, filename_info, filetype_info, auto_maskandscale=True, **kwargs)
        spacecraft = filename_info["spacecraft"]
        if spacecraft != "MTS1":
            raise ValueError(f"Unsupported IRS spacecraft: {spacecraft}.  Only "
                             "MTS1 (Meteosat-13) is supported.")
        self.platform_name = PLATFORM_NAMES[spacecraft]
        self.sensor = "irs"
        self._datasets = self._find_datasets()

    @property
    def start_time(self) -> dt.datetime:
        """Start of the product sensing interval."""
        return self.filename_info["sensing_start_time"]

    @property
    def end_time(self) -> dt.datetime:
        """End of the product sensing interval."""
        return self.filename_info["sensing_end_time"]

    @property
    def sensor_names(self) -> set[str]:
        """IRS instrument represented by this file."""
        return {"irs"}

    def _find_datasets(self) -> dict[str, dict[str, Any]]:
        """Discover spatial variables while avoiding scalar metadata and axes."""
        result: dict[str, dict[str, Any]] = {}
        for path in self.file_content:
            if not self._is_variable(path):
                continue
            dims = tuple(self.file_content[f"{path}/dimensions"])
            if not self._has_spatial_dimensions(dims) and not self._is_wavenumber_grid(path, dims):
                continue
            info = self._get_dataset_info(path, dims)
            name = info["name"]
            if name in result:
                raise ValueError(
                    f"Multiple IRS variables map to dataset name {name!r}: "
                    f"{result[name]['location']!r} and {path!r}"
                )
            result[name] = info
        return result

    @staticmethod
    def _has_spatial_dimensions(dims: tuple[str, ...]) -> bool:
        """Return whether dimensions include a supported row and column grid."""
        return {"dwell_row", "dwell_column"}.issubset(dims)

    @staticmethod
    def _is_wavenumber_grid(path: str, dims: tuple[str, ...]) -> bool:
        """Return whether *path* identifies an IRS band spectral grid."""
        return path in {"data/lwir/wavenumber", "data/mwir/wavenumber"} and dims == ("wavenumber",)

    def _get_dataset_info(self, path: str, dims: tuple[str, ...]) -> dict[str, Any]:
        """Create metadata for one discovered IRS dataset."""
        name = self._get_dataset_name(path)
        attrs = self._get_variable_attrs(path, name)
        info = {"name": name, "sensor": "irs", "file_type": self.filetype_info["file_type"],
                "location": path, "source_dims": dims, **attrs}
        coordinates = self._get_dataset_coordinates(name, dims)
        if coordinates:
            info["coordinates"] = coordinates
        return info

    @staticmethod
    def _get_dataset_name(path: str) -> str:
        """Generate a stable public name from an IRS NetCDF variable path."""
        parts = path.strip("/").split("/")
        # Drop the shared container group "data" in PC products.
        if parts[0] == "data":
            parts = parts[1:]
        # The group identifies the representation in the file, not the dataset.
        parts = [part for part in parts if part != "compressed"]
        return re.sub(r"[^A-Za-z0-9_]+", "_", "_".join(parts)).strip("_").lower()

    def _get_variable_attrs(self, path: str, name: str) -> dict[str, Any]:
        """Read selected NetCDF attributes and add known IRS coordinate metadata."""
        attrs = {}
        for attr in ("long_name", "standard_name", "units"):
            attr_path = f"{path}/attr/{attr}"
            if attr_path in self.file_content:
                attrs[attr] = self.file_content[attr_path]
        if name in {"latitude", "longitude"}:
            attrs.setdefault("standard_name", name)
        if name in {"lwir_wavenumber", "mwir_wavenumber"}:
            attrs.setdefault("units", "m-1")
        return attrs

    @staticmethod
    def _get_dataset_coordinates(name: str, dims: tuple[str, ...]) -> list[str]:
        """Return geolocation dependencies for spatial variables, not geolocation itself."""
        if name not in {"latitude", "longitude"} and {"dwell_row", "dwell_column"}.issubset(dims):
            return ["longitude", "latitude"]
        return []

    def _is_variable(self, path: str) -> bool:
        """Return whether *path* points to a NetCDF variable."""
        return f"{path}/shape" in self.file_content

    def available_datasets(
        self,
        configured_datasets: Iterable[tuple[bool, dict[str, Any]]] | None = None,
    ) -> Iterator[tuple[bool, dict[str, Any]]]:
        """Yield datasets found in this file and exposed by the reader."""
        yield from configured_datasets or []
        for info in self._datasets.values():
            yield True, info

    def get_dataset(
        self,
        dataset_id: DataID,
        dataset_info: dict[str, Any] | None = None,
    ) -> xr.DataArray | None:
        """Read a data variable lazily and normalize Satpy dimensions."""
        info = dataset_info or self._datasets.get(dataset_id["name"])
        if info is None:
            return None
        data = self._normalize_dimensions(self[info["location"]])
        data.attrs = self._get_dataset_attrs(data, info)
        return data

    @staticmethod
    def _normalize_dimensions(data: xr.DataArray) -> xr.DataArray:
        """Rename Satpy spatial dimensions and put them last for array operations."""
        dim_map = {"dwell_row": "y", "dwell_column": "x"}
        rename = {dim: dim_map[dim] for dim in data.dims if dim in dim_map}
        data = data.rename(rename)
        if {"y", "x"}.issubset(data.dims):
            extra_dims = [dim for dim in data.dims if dim not in {"y", "x"}]
            data = data.transpose(*extra_dims, "y", "x")
        return data

    def _get_dataset_attrs(self, data: xr.DataArray, info: dict[str, Any]) -> dict[str, Any]:
        """Combine decoded NetCDF attributes, discovered metadata, and Satpy metadata."""
        attrs = {key: _to_python_attribute(value) for key, value in data.attrs.items()}
        attrs.update({key: value for key, value in info.items()
                      if key not in {"location", "source_dims", "file_type", "coordinates"}})
        attrs.update(platform_name=self.platform_name, sensor=self.sensor)
        if self.product_type is not None:
            attrs["product_type"] = self.product_type
        return attrs


def _to_python_attribute(value: Any) -> Any:
    """Convert NumPy metadata to hashable Python values for Satpy metadata."""
    if isinstance(value, np.ndarray):
        return tuple(_to_python_attribute(item) for item in value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value
