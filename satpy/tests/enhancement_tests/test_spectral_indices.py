"""Tests for the enhancements of the spectral indices, which are shared by several sensors."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from satpy.composites.config_loader import load_compositor_configs_for_sensor
from satpy.enhancements.enhancer import get_enhanced_image


@pytest.mark.parametrize("suffix", ["", "_l2a"])
@pytest.mark.parametrize(("name", "mode"), [("ndvi", "P"), ("ndmi", "RGB"), ("ndwi", "RGB"), ("ndsi", "RGB")])
def test_msi_index_palettes(name, mode, suffix):
    """Test that the palettes are applied to the indices of Sentinel-2 MSI."""
    composites = load_compositor_configs_for_sensor("sen2_msi")[0]
    standard_name = next(comp.attrs["standard_name"] for comp_id, comp in composites.items()
                         if comp_id["name"] == name + suffix)
    index = xr.DataArray(da.linspace(-1, 1, 100, dtype=np.float32).reshape((10, 10)), dims=("y", "x"),
                         attrs={"name": name + suffix, "standard_name": standard_name, "sensor": "msi"})
    # Without the palette the image would be greyscale ("L")
    assert get_enhanced_image(index).mode == mode
