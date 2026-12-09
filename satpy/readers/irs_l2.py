"""Reader for MTG IRS Level 2 state-vector products."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import xarray as xr

from satpy.readers.irs_base import IRSNetCDFFileHandler

if TYPE_CHECKING:
    from satpy.dataset.dataid import DataID


class IRSL2FileHandler(IRSNetCDFFileHandler):
    """Handler for IRS Level 2 NetCDF products."""

    product_type = "state_vector_product"

    def get_dataset(
        self,
        dataset_id: DataID,
        dataset_info: dict[str, Any] | None = None,
    ) -> xr.DataArray | None:
        """Read an SVP dataset and attach its root-level pressure coordinate."""
        data = super().get_dataset(dataset_id, dataset_info)
        if data is None:
            return None
        if "plev" not in data.dims:
            return data
        if "plev" not in self.file_content:
            return data
        # xarray opens each NetCDF child group independently, so the root
        # pressure variable isn't automatically attached to profile arrays.
        data = data.assign_coords(plev=self["plev"])
        return data
