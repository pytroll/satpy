"""Readers for MTG Infrared Sounder (IRS) Level 1B and Level 2 NetCDF products.

The Level 1B PC reader exposes the stored principal-component scores; it does
not reconstruct spectra, which requires the external/global PC basis. Level 2
SVP variables are exposed individually with their native auxiliary dimensions.
"""

from __future__ import annotations

import re

from satpy.readers.core.netcdf import NetCDF4FileHandler


class IRSNetCDFFileHandler(NetCDF4FileHandler):
    """Dynamically expose spatial variables in IRS NetCDF products."""

    def __init__(self, filename, filename_info, filetype_info, **kwargs):
        """Initialize the handler and discover spatial datasets."""
        super().__init__(filename, filename_info, filetype_info, auto_maskandscale=True, **kwargs)
        self.product = filetype_info["product"]
        self.level = filetype_info["level"]
        self._datasets = self._find_datasets()

    @property
    def start_time(self):
        """Start of the product sensing interval."""
        return self.filename_info["sensing_start_time"]

    @property
    def end_time(self):
        """End of the product sensing interval."""
        return self.filename_info["sensing_end_time"]

    @property
    def sensor_names(self):
        """IRS instrument represented by this file."""
        return {"irs"}

    def _find_datasets(self):
        """Discover spatial variables while avoiding scalar metadata and axes."""
        result = {}
        for path, obj in self.file_content.items():
            if path.startswith("/") or path.endswith(("/attrs", "/shape", "/dtype")):
                continue
            if "/attr/" in path or "/dimension/" in path:
                continue
            if not self._is_variable(path):
                continue
            dims = tuple(self.file_content.get(f"{path}/dimensions", ()))
            if len(dims) < 2 or not ({"dwell_row", "Nlat", "detector_row"} & set(dims)):
                continue
            parts = path.strip("/").split("/")
            # Drop the shared container group "data" in PC products.
            if parts[0] == "data":
                parts = parts[1:]
            name = re.sub(r"[^A-Za-z0-9_]+", "_", "_".join(parts)).strip("_").lower()
            if name in result:
                continue
            attrs = {}
            for attr in ("long_name", "standard_name", "units"):
                with_value = f"{path}/attr/{attr}"
                if with_value in self.file_content:
                    attrs[attr] = self.file_content[with_value]
            result[name] = {"name": name, "sensor": "irs", "file_type": self.filetype_info["file_type"],
                            "location": path, "source_dims": dims, "coordinates": ["longitude", "latitude"],
                            **attrs}
        return result

    def _is_variable(self, path):
        """Return whether *path* points to a NetCDF variable."""
        try:
            return f"{path}/shape" in self.file_content
        except (KeyError, TypeError):
            return False

    def available_datasets(self, configured_datasets=None):
        """Yield configured entries and datasets found in this file."""
        yield from configured_datasets or []
        for info in self._datasets.values():
            yield True, info

    def get_dataset(self, dataset_id, dataset_info=None):
        """Read a spatial product variable lazily and normalize Satpy dimensions."""
        info = dataset_info or self._datasets.get(dataset_id["name"])
        if info is None:
            return None
        data = self[info["location"]]
        dim_map = {"dwell_row": "y", "Nlat": "y", "detector_row": "y",
                   "dwell_column": "x", "Nlon": "x", "detector_column": "x"}
        rename = {dim: dim_map[dim] for dim in data.dims if dim in dim_map}
        data = data.rename(rename)
        attrs = dict(data.attrs)
        attrs.update({key: value for key, value in info.items()
                      if key not in {"location", "source_dims", "file_type", "coordinates"}})
        attrs.update(platform_name="Meteosat-Third-Generation-Sounder-1", sensor="irs")
        if self.level == "l1b":
            attrs["product_type"] = "principal_components"
        else:
            attrs["product_type"] = "state_vector_product"
        data.attrs = attrs
        return data
