"""Base reader functionality for MTG Infrared Sounder (IRS) Level 1B and Level 2 products.

The Level 1B PC reader exposes the stored principal-component scores; it does
not reconstruct spectra, which requires the external/global PC basis. Level 2
SVP variables are exposed individually with their native auxiliary dimensions.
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
from satpy.readers.core.platform import PLATFORM_NAMES, SENSOR

if TYPE_CHECKING:
    from satpy.dataset.dataid import DataID
    from satpy.readers.core.remote import FSFile


class IRSNetCDFFileHandler(NetCDF4FileHandler):
    """Dynamically expose spatial variables in IRS NetCDF products."""

    product_type: str | None = None

    def __init__(
        self,
        filename: str | os.PathLike[str] | FSFile,
        filename_info: dict[str, Any],
        filetype_info: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """Initialize the handler and discover spatial datasets."""
        super().__init__(filename, filename_info, filetype_info, auto_maskandscale=True, **kwargs)
        spacecraft = filename_info.get("spacecraft", "MTS1")
        self.platform_name = PLATFORM_NAMES.get(spacecraft, spacecraft)
        self.sensor = SENSOR.get(self.platform_name, "irs")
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
            if not self._is_spatial_variable(path):
                continue
            dims = tuple(self.file_content[f"{path}/dimensions"])
            if not self._has_spatial_dimensions(dims):
                continue
            info = self._get_dataset_info(path, dims)
            result.setdefault(info["name"], info)
        return result

    def _is_spatial_variable(self, path: str) -> bool:
        """Return whether a path is a candidate spatial variable."""
        if path.startswith("/") or path.endswith(("/attrs", "/shape", "/dtype")):
            return False
        if "/attr/" in path or "/dimension/" in path:
            return False
        return self._is_variable(path)

    @staticmethod
    def _has_spatial_dimensions(dims: tuple[str, ...]) -> bool:
        """Return whether dimensions include a supported row and column grid."""
        return len(dims) >= 2 and bool({"dwell_row", "Nlat"} & set(dims))

    def _get_dataset_info(self, path: str, dims: tuple[str, ...]) -> dict[str, Any]:
        """Create metadata for one discovered spatial variable."""
        parts = path.strip("/").split("/")
        # Drop the shared container group "data" in PC products.
        if parts[0] == "data":
            parts = parts[1:]
        name = re.sub(r"[^A-Za-z0-9_]+", "_", "_".join(parts)).strip("_").lower()
        attrs = {}
        for attr in ("long_name", "standard_name", "units"):
            attr_path = f"{path}/attr/{attr}"
            if attr_path in self.file_content:
                attrs[attr] = self.file_content[attr_path]
        if name in {"latitude", "longitude"}:
            attrs.setdefault("standard_name", name)
        info = {"name": name, "sensor": "irs", "file_type": self.filetype_info["file_type"],
                "location": path, "source_dims": dims, **attrs}
        # The first reader version supports only the 160 x 160 sample grid,
        # which has matching lon/lat arrays. Detector-level 480 x 480 data
        # are filtered out by _has_spatial_dimensions.
        if {"dwell_row", "dwell_column"}.issubset(dims) or {"Nlat", "Nlon"}.issubset(dims):
            info["coordinates"] = ["longitude", "latitude"]
        return info

    def _is_variable(self, path: str) -> bool:
        """Return whether *path* points to a NetCDF variable."""
        try:
            return f"{path}/shape" in self.file_content
        except (KeyError, TypeError):
            return False

    def available_datasets(
        self,
        configured_datasets: Iterable[tuple[bool, dict[str, Any]]] | None = None,
    ) -> Iterator[tuple[bool, dict[str, Any]]]:
        """Yield configured entries and datasets found in this file."""
        yield from configured_datasets or []
        for info in self._datasets.values():
            yield True, info

    def get_dataset(
        self,
        dataset_id: DataID,
        dataset_info: dict[str, Any] | None = None,
    ) -> xr.DataArray | None:
        """Read a spatial product variable lazily and normalize Satpy dimensions."""
        info = dataset_info or self._datasets.get(dataset_id["name"])
        if info is None:
            return None
        data = self[info["location"]]
        dim_map = {"dwell_row": "y", "Nlat": "y", "dwell_column": "x", "Nlon": "x"}
        rename = {dim: dim_map[dim] for dim in data.dims if dim in dim_map}
        data = data.rename(rename)
        attrs = {key: _to_python_attribute(value) for key, value in data.attrs.items()}
        attrs.update({key: value for key, value in info.items()
                      if key not in {"location", "source_dims", "file_type", "coordinates"}})
        attrs.update(platform_name=self.platform_name, sensor=self.sensor)
        if self.product_type is not None:
            attrs["product_type"] = self.product_type
        data.attrs = attrs
        return data


def _to_python_attribute(value: Any) -> Any:
    """Convert NumPy metadata to hashable Python values for Satpy metadata."""
    if isinstance(value, np.ndarray):
        return tuple(_to_python_attribute(item) for item in value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value
