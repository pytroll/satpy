
"""Tests for compositors using lookup tables."""

import unittest

import dask.array as da
import numpy as np
import pytest
import xarray as xr


@pytest.mark.parametrize("name", ["ColormapCompositor", "ColorizeCompositor", "PaletteCompositor"])
def test_removed_colormap_compositors(name):
    """The retired compositors are unavailable through both import paths."""
    from satpy import composites
    from satpy.composites import lookup

    for module in (lookup, composites):
        with pytest.raises(AttributeError, match=name):
            getattr(module, name)


class TestCategoricalDataCompositor(unittest.TestCase):
    """Test composiotor for recategorization of categorical data."""

    def setUp(self):
        """Create test data."""
        attrs = {"name": "foo"}
        data = xr.DataArray(da.from_array([[2., 1.], [3., 0.]]), attrs=attrs,
                            dims=("y", "x"), coords={"y": [0, 1], "x": [0, 1]})

        self.data = data

    def test_basic_recategorization(self):
        """Test general functionality of compositor incl. attributes."""
        from satpy.composites.lookup import CategoricalDataCompositor
        lut = [np.nan, 0, 1, 1]
        name = "bar"
        comp = CategoricalDataCompositor(name=name, lut=lut)
        res = comp([self.data])
        res = res.compute()
        expected = np.array([[1., 0.], [1., np.nan]])
        np.testing.assert_equal(res.values, expected)
        np.testing.assert_equal(res.attrs["name"], name)
        np.testing.assert_equal(res.attrs["composite_lut"], lut)

    def test_too_many_datasets(self):
        """Test that ValueError is raised if more than one dataset is provided."""
        from satpy.composites.lookup import CategoricalDataCompositor
        lut = [np.nan, 0, 1, 1]
        comp = CategoricalDataCompositor(name="foo", lut=lut)
        np.testing.assert_raises(ValueError, comp, [self.data, self.data])
