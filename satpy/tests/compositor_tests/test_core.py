
"""Tests for compositor core functionality."""

from unittest import mock

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from pyresample import AreaDefinition

from satpy.tests.utils import assert_maximum_dask_computes


class TestMatchDataArrays:
    """Test the utility method 'match_data_arrays'."""

    def _get_test_ds(self, shape=(50, 100), dims=("y", "x")):
        """Get a fake DataArray."""
        data = da.random.random(shape, chunks=25)
        area = AreaDefinition(
            "test", "test", "test",
            {"proj": "eqc", "lon_0": 0.0,
             "lat_0": 0.0},
            shape[dims.index("x")], shape[dims.index("y")],
            (-20037508.34, -10018754.17, 20037508.34, 10018754.17))
        attrs = {"area": area}
        return xr.DataArray(data, dims=dims, attrs=attrs)

    def test_single_ds(self):
        """Test a single dataset is returned unharmed."""
        from satpy.composites.core import CompositeBase
        ds1 = self._get_test_ds()
        comp = CompositeBase("test_comp")
        ret_datasets = comp.match_data_arrays((ds1,))
        assert ret_datasets[0].identical(ds1)

    def test_mult_ds_area(self):
        """Test multiple datasets successfully pass."""
        from satpy.composites.core import CompositeBase
        ds1 = self._get_test_ds()
        ds2 = self._get_test_ds()
        comp = CompositeBase("test_comp")
        ret_datasets = comp.match_data_arrays((ds1, ds2))
        assert ret_datasets[0].identical(ds1)
        assert ret_datasets[1].identical(ds2)

    def test_mult_ds_no_area(self):
        """Test that all datasets must have an area attribute."""
        from satpy.composites.core import CompositeBase
        ds1 = self._get_test_ds()
        ds2 = self._get_test_ds()
        del ds2.attrs["area"]
        comp = CompositeBase("test_comp")
        with pytest.raises(ValueError, match="Missing 'area' attribute"):
            comp.match_data_arrays((ds1, ds2))

    def test_mult_ds_diff_area(self):
        """Test that datasets with different areas fail."""
        from satpy.composites.core import CompositeBase, IncompatibleAreas
        ds1 = self._get_test_ds()
        ds2 = self._get_test_ds()
        ds2.attrs["area"] = AreaDefinition(
            "test", "test", "test",
            {"proj": "eqc", "lon_0": 0.0,
             "lat_0": 0.0},
            100, 50,
            (-30037508.34, -20018754.17, 10037508.34, 18754.17))
        comp = CompositeBase("test_comp")
        with pytest.raises(IncompatibleAreas):
            comp.match_data_arrays((ds1, ds2))

    def test_mult_ds_diff_dims(self):
        """Test that datasets with different dimensions still pass."""
        from satpy.composites.core import CompositeBase

        # x is still 50, y is still 100, even though they are in
        # different order
        ds1 = self._get_test_ds(shape=(50, 100), dims=("y", "x"))
        ds2 = self._get_test_ds(shape=(3, 100, 50), dims=("bands", "x", "y"))
        comp = CompositeBase("test_comp")
        ret_datasets = comp.match_data_arrays((ds1, ds2))
        assert ret_datasets[0].identical(ds1)
        assert ret_datasets[1].identical(ds2)

    def test_mult_ds_diff_size(self):
        """Test that datasets with different sizes fail."""
        from satpy.composites.core import CompositeBase, IncompatibleAreas

        # x is 50 in this one, 100 in ds2
        # y is 100 in this one, 50 in ds2
        ds1 = self._get_test_ds(shape=(50, 100), dims=("x", "y"))
        ds2 = self._get_test_ds(shape=(3, 50, 100), dims=("bands", "y", "x"))
        comp = CompositeBase("test_comp")
        with pytest.raises(IncompatibleAreas):
            comp.match_data_arrays((ds1, ds2))

    def test_nondimensional_coords(self):
        """Test the removal of non-dimensional coordinates when compositing."""
        from satpy.composites.core import CompositeBase
        ds = self._get_test_ds(shape=(2, 2))
        ds["acq_time"] = ("y", [0, 1])
        comp = CompositeBase("test_comp")
        ret_datasets = comp.match_data_arrays([ds, ds])
        assert "acq_time" not in ret_datasets[0].coords

    @pytest.mark.parametrize("acq_time_dims", [("y",), ("y", "x")])
    def test_acq_time_of_first_array_is_kept(self, acq_time_dims):
        """Test that all the arrays get the acquisition time of the first array that has one."""
        from satpy.composites.core import CompositeBase
        no_time = self._get_test_ds()
        first_time = np.datetime64("2020-01-01T12:00:00", "ns") + np.arange(50 * 100).astype("timedelta64[s]")
        first_time = first_time.reshape((50, 100))
        if acq_time_dims == ("y",):
            first_time = first_time[:, 0]
        with_time = self._get_test_ds().assign_coords(acq_time=(acq_time_dims, first_time))
        with_other_time = self._get_test_ds().assign_coords(
            acq_time=(acq_time_dims, first_time + np.timedelta64(3, "s")))
        rgb = self._get_test_ds(shape=(3, 100, 50), dims=("bands", "x", "y"))
        comp = CompositeBase("test_comp")

        ret_datasets = comp.match_data_arrays([no_time, with_time, with_other_time, rgb])

        for data_arr in ret_datasets:
            assert data_arr.coords["acq_time"].dims == acq_time_dims
            np.testing.assert_array_equal(data_arr.coords["acq_time"].values, first_time)

    def test_lazy_acq_time_is_not_computed(self):
        """Test that keeping a dask acquisition time, and using the matched arrays together, computes nothing."""
        from satpy.composites.core import CompositeBase
        times = np.datetime64("2020-01-01T12:00:00", "ns") + np.arange(50 * 100).astype("timedelta64[s]")
        ds1 = self._get_test_ds().assign_coords(
            acq_time=(("y", "x"), da.from_array(times.reshape((50, 100)), chunks=25)))
        ds2 = self._get_test_ds().assign_coords(
            acq_time=(("y", "x"), da.from_array(times.reshape((50, 100)) + np.timedelta64(3, "s"), chunks=25)))
        comp = CompositeBase("test_comp")

        with assert_maximum_dask_computes(0):
            ret_datasets = comp.match_data_arrays([ds1, ds2])
            difference = ret_datasets[0] - ret_datasets[1]
            stacked = xr.concat(ret_datasets, "bands", coords="minimal")

        for data_arr in [difference, stacked]:
            assert isinstance(data_arr.coords["acq_time"].variable._data, da.Array)
            np.testing.assert_array_equal(data_arr.coords["acq_time"].values, times.reshape((50, 100)))

    @pytest.mark.parametrize(
        ("data_dims", "data_shape", "coord_dims", "keep_coord"),
        [
            pytest.param(("y", "x"), (3, 4), ("y",), False, id="foreign-dim-no-time-dim"),
            pytest.param(
                ("time", "y", "x"),
                (2, 3, 4),
                ("y",),
                False,
                id="foreign-dim-with-time-dim",
            ),
            pytest.param(
                ("time", "y", "x"),
                (2, 3, 4),
                ("time",),
                True,
                id="matching-dimension-coordinate",
            ),
        ],
    )
    def test_drop_coordinates_handles_time_coordinate_dimensions(
        self, data_dims, data_shape, coord_dims, keep_coord
    ):
        """Keep only a true dimension coordinate among negligible coordinates."""
        from satpy.composites.core import CompositeBase

        coord_size = data_shape[data_dims.index(coord_dims[0])]
        coord_values = np.arange(coord_size)
        data = xr.DataArray(
            np.arange(np.prod(data_shape)).reshape(data_shape),
            dims=data_dims,
            coords={"time": xr.DataArray(coord_values, dims=coord_dims)},
        )

        result = CompositeBase.drop_coordinates([data])[0]

        assert result.dims == data_dims
        assert result.shape == data_shape
        assert ("time" in result.coords) is keep_coord
        if keep_coord:
            assert result.coords["time"].dims == ("time",)
            np.testing.assert_array_equal(result.coords["time"], coord_values)

    def test_almost_equal_geo_coordinates(self):
        """Test that coordinates that are almost-equal still match.

        See https://github.com/pytroll/satpy/issues/2668 for discussion.

        Various operations like cropping and resampling can cause
        geo-coordinates (y, x) to be very slightly unequal due to floating
        point precision. This test makes sure that even in those cases we
        can still generate composites from DataArrays with these coordinates.

        """
        from satpy.composites.core import CompositeBase
        from satpy.coords import add_crs_xy_coords

        comp = CompositeBase("test_comp")
        data_arr1 = self._get_test_ds(shape=(2, 2))
        data_arr1 = add_crs_xy_coords(data_arr1, data_arr1.attrs["area"])
        data_arr2 = self._get_test_ds(shape=(2, 2))
        data_arr2 = data_arr2.assign_coords(
            x=data_arr1.coords["x"] + 0.000001,
            y=data_arr1.coords["y"],
            crs=data_arr1.coords["crs"],
        )
        # data_arr2 = add_crs_xy_coords(data_arr2, data_arr2.attrs["area"])
        # data_arr2.assign_coords(x=data_arr2.coords["x"].copy() + 1.1)
        # default xarray alignment would fail and collapse one of our dims
        assert 0 in (data_arr2 - data_arr1).shape
        new_data_arr1, new_data_arr2 = comp.match_data_arrays([data_arr1, data_arr2])
        assert 0 not in new_data_arr1.shape
        assert 0 not in new_data_arr2.shape
        assert 0 not in (new_data_arr2 - new_data_arr1).shape


class TestInlineComposites:
    """Test inline composites."""

    def test_inline_composites(self):
        """Test that inline composites are working."""
        from satpy.composites.config_loader import load_compositor_configs_for_sensors
        comps = load_compositor_configs_for_sensors(["visir"])[0]
        # Check that "fog" product has all its prerequisites defined
        keys = comps["visir"].keys()
        fog = [comps["visir"][dsid] for dsid in keys if "fog" == dsid["name"]][0]
        assert fog.attrs["prerequisites"][0]["name"] == "_fog_dep_0"
        assert fog.attrs["prerequisites"][1]["name"] == "_fog_dep_1"
        assert fog.attrs["prerequisites"][2] == 10.8

        # Check that the sub-composite dependencies use wavelengths
        # (numeric values)
        keys = comps["visir"].keys()
        fog_dep_ids = [dsid for dsid in keys if "fog_dep" in dsid["name"]]
        assert comps["visir"][fog_dep_ids[0]].attrs["prerequisites"] == [12.0, 10.8]
        assert comps["visir"][fog_dep_ids[1]].attrs["prerequisites"] == [10.8, 8.7]

        # Check the same for SEVIRI and verify channel names are used
        # in the sub-composite dependencies instead of wavelengths
        comps = load_compositor_configs_for_sensors(["seviri"])[0]
        keys = comps["seviri"].keys()
        fog_dep_ids = [dsid for dsid in keys if "fog_dep" in dsid["name"]]
        assert comps["seviri"][fog_dep_ids[0]].attrs["prerequisites"] == ["IR_120", "IR_108"]
        assert comps["seviri"][fog_dep_ids[1]].attrs["prerequisites"] == ["IR_108", "IR_087"]


class TestSingleBandCompositor:
    """Test the single-band compositor."""

    def setup_method(self):
        """Create test data."""
        from satpy.composites.core import SingleBandCompositor
        self.comp = SingleBandCompositor(name="test")

        all_valid = np.ones((2, 2))
        self.all_valid = xr.DataArray(all_valid, dims=["y", "x"])

    def test_call(self):
        """Test calling the compositor."""
        # Dataset with extra attributes
        all_valid = self.all_valid
        all_valid.attrs["sensor"] = "foo"
        attrs = {
            "foo": "bar",
            "resolution": 333,
            "units": "K",
            "sensor": {"fake_sensor1", "fake_sensor2"},
            "calibration": "BT",
            "wavelength": 10.8
        }
        self.comp.attrs["resolution"] = None
        res = self.comp([all_valid], **attrs)
        # Verify attributes
        assert res.attrs.get("sensor") == "foo"
        assert "foo" in res.attrs
        assert res.attrs.get("foo") == "bar"
        assert "units" in res.attrs
        assert "calibration" in res.attrs
        assert "modifiers" not in res.attrs
        assert res.attrs["wavelength"] == 10.8
        assert res.attrs["resolution"] == 333


class TestGenericCompositor:
    """Test generic compositor."""

    def setup_method(self):
        """Create test data."""
        from satpy.composites.core import GenericCompositor
        self.comp = GenericCompositor(name="test")
        self.comp2 = GenericCompositor(name="test2", common_channel_mask=False)

        all_valid = np.ones((1, 2, 2))
        self.all_valid = xr.DataArray(all_valid, dims=["bands", "y", "x"])
        first_invalid = np.reshape(np.array([np.nan, 1., 1., 1.]), (1, 2, 2))
        self.first_invalid = xr.DataArray(first_invalid,
                                          dims=["bands", "y", "x"])
        second_invalid = np.reshape(np.array([1., np.nan, 1., 1.]), (1, 2, 2))
        self.second_invalid = xr.DataArray(second_invalid,
                                           dims=["bands", "y", "x"])
        wrong_shape = np.reshape(np.array([1., 1., 1.]), (1, 3, 1))
        self.wrong_shape = xr.DataArray(wrong_shape, dims=["bands", "y", "x"])

    def test_acq_time_is_kept(self):
        """Test that the composite has the acquisition time of its first band."""
        acq_time = np.array(["2020-01-01T12:00:00", "2020-01-01T12:00:05"], dtype="datetime64[ns]")
        red = self.all_valid.squeeze("bands").assign_coords(acq_time=("y", acq_time))
        green = self.all_valid.squeeze("bands").assign_coords(acq_time=("y", acq_time + np.timedelta64(1, "s")))
        blue = self.all_valid.squeeze("bands")

        res = self.comp([red, green, blue])

        assert res.dims == ("bands", "y", "x")
        assert res.coords["acq_time"].dims == ("y",)
        np.testing.assert_array_equal(res.coords["acq_time"].values, acq_time)

    def test_masking(self):
        """Test masking in generic compositor."""
        # Single channel
        res = self.comp([self.all_valid])
        np.testing.assert_allclose(res.data, 1., atol=1e-9)
        # Three channels, one value invalid
        res = self.comp([self.all_valid, self.all_valid, self.first_invalid])
        correct = np.reshape(np.array([np.nan, 1., 1., 1.]), (2, 2))
        for i in range(3):
            np.testing.assert_almost_equal(res.data[i, :, :], correct)
        # Three channels, two values invalid
        res = self.comp([self.all_valid, self.first_invalid, self.second_invalid])
        correct = np.reshape(np.array([np.nan, np.nan, 1., 1.]), (2, 2))
        for i in range(3):
            np.testing.assert_almost_equal(res.data[i, :, :], correct)

    def test_concat_datasets(self):
        """Test concatenation of datasets."""
        from satpy.composites.core import IncompatibleAreas
        res = self.comp._concat_datasets([self.all_valid], "L")
        num_bands = len(res.bands)
        assert num_bands == 1
        assert res.shape[0] == num_bands
        assert res.bands[0] == "L"
        res = self.comp._concat_datasets([self.all_valid, self.all_valid], "LA")
        num_bands = len(res.bands)
        assert num_bands == 2
        assert res.shape[0] == num_bands
        assert res.bands[0] == "L"
        assert res.bands[1] == "A"
        with pytest.raises(IncompatibleAreas):
            self.comp._concat_datasets([self.all_valid, self.wrong_shape], "LA")

    def test_get_sensors(self):
        """Test getting sensors from the dataset attributes."""
        res = self.comp._get_sensors([self.all_valid])
        assert res is None
        dset1 = self.all_valid
        dset1.attrs["sensor"] = "foo"
        res = self.comp._get_sensors([dset1])
        assert res == "foo"
        dset2 = self.first_invalid
        dset2.attrs["sensor"] = "bar"
        res = self.comp._get_sensors([dset1, dset2])
        assert "foo" in res
        assert "bar" in res
        assert len(res) == 2
        assert isinstance(res, set)

    @mock.patch("satpy.composites.core.GenericCompositor._get_sensors")
    @mock.patch("satpy.composites.core.combine_metadata")
    @mock.patch("satpy.composites.core.check_times")
    @mock.patch("satpy.composites.core.GenericCompositor.match_data_arrays")
    def test_call_with_mock(self, match_data_arrays, check_times, combine_metadata, get_sensors):
        """Test calling generic compositor."""
        from satpy.composites.core import IncompatibleAreas
        combine_metadata.return_value = dict()
        get_sensors.return_value = "foo"
        # One dataset, no mode given
        res = self.comp([self.all_valid])
        assert res.shape[0] == 1
        assert res.attrs["mode"] == "L"
        match_data_arrays.assert_not_called()
        # This compositor has been initialized without common masking, so the
        # masking shouldn't have been called
        projectables = [self.all_valid, self.first_invalid, self.second_invalid]
        match_data_arrays.return_value = projectables
        res = self.comp2(projectables)
        match_data_arrays.assert_called_once()
        match_data_arrays.reset_mock()
        # Dataset for alpha given, so shouldn't be masked
        projectables = [self.all_valid, self.all_valid]
        match_data_arrays.return_value = projectables
        res = self.comp(projectables)
        match_data_arrays.assert_called_once()
        match_data_arrays.reset_mock()
        # When areas are incompatible, masking shouldn't happen
        match_data_arrays.side_effect = IncompatibleAreas()
        with pytest.raises(IncompatibleAreas):
            self.comp([self.all_valid, self.wrong_shape])
        match_data_arrays.assert_called_once()

    def test_call(self):
        """Test calling generic compositor."""
        # Multiple datasets with extra attributes
        all_valid = self.all_valid
        all_valid.attrs["sensor"] = "foo"
        attrs = {"foo": "bar", "resolution": 333}
        self.comp.attrs["resolution"] = None
        res = self.comp([self.all_valid, self.first_invalid], **attrs)
        # Verify attributes
        assert res.attrs.get("sensor") == "foo"
        assert "foo" in res.attrs
        assert res.attrs.get("foo") == "bar"
        assert "units" not in res.attrs
        assert "calibration" not in res.attrs
        assert "modifiers" not in res.attrs
        assert res.attrs["wavelength"] is None
        assert res.attrs["mode"] == "LA"
        assert res.attrs["resolution"] == 333

    def test_deprecation_warning(self):
        """Test deprecation warning for dcprecated composite recipes."""
        warning_message = "foo is a deprecated composite. Use composite bar instead."
        self.comp.attrs["deprecation_warning"] = warning_message
        with pytest.warns(UserWarning, match=warning_message):
            self.comp([self.all_valid])


@pytest.mark.parametrize(
    ("data_bands", "new_bands", "exp_bands"),
    [
        (["L"], ["R", "G", "B"], ["R", "G", "B"]),
        (["L"], ["R", "G", "B", "A"], ["R", "G", "B", "A"]),
        (["L", "A"], ["R", "G", "B"], ["R", "G", "B", "A"]),
        (["L", "A"], ["R", "G", "B", "A"], ["R", "G", "B", "A"]),
        (["R", "G", "B"], ["R", "G", "B", "A"], ["R", "G", "B", "A"]),
        (["R", "G", "B", "A"], ["R", "G", "B", "A"], ["R", "G", "B", "A"]),
        (["R", "G", "B", "A"], ["R", "G", "B"], ["R", "G", "B", "A"]),
    ]
)
def test_add_bands(data_bands, new_bands, exp_bands):
    """Test adding bands."""
    from satpy.composites.core import add_bands

    data_arr = xr.DataArray(
        da.ones((len(data_bands), 3, 3), dtype="float32"),
        dims=("bands", "y", "x"),
        attrs={"mode": "".join(data_bands)},
        coords={"bands": data_bands},
    )
    new_bands_arr = xr.DataArray(
        da.arange(len(new_bands)),
        dims=("bands"),
        coords={"bands": new_bands},
    )
    with assert_maximum_dask_computes(0):
        res = add_bands(data_arr, new_bands_arr.coords["bands"])
    _check_add_band_results(res, exp_bands, np.float32)


def test_add_bands_sequence():
    """Test adding bands with a sequence for the desired bands."""
    from satpy.composites.core import add_bands

    data_bands = ["L"]
    new_bands = ["R", "G", "B", "A"]
    exp_bands = ["R", "G", "B", "A"]

    data_arr = xr.DataArray(
        da.ones((len(data_bands), 3, 3), dtype="float32"),
        dims=("bands", "y", "x"),
        attrs={"mode": "".join(data_bands)},
        coords={"bands": data_bands},
    )
    with assert_maximum_dask_computes(0):
        res = add_bands(data_arr, new_bands)
    _check_add_band_results(res, exp_bands, np.float32)


def test_add_bands_p_l():
    """Test failing P to L case."""
    from satpy.composites.core import add_bands

    # P(RGBA) + L -> RGBA
    data = xr.DataArray(
        da.ones((1, 3, 3)),
        dims=("bands", "y", "x"),
        coords={"bands": ["P"]},
        attrs={"mode": "P"},
    )
    new_bands = xr.DataArray(
        da.arange(1),
        dims=("bands"),
        coords={"bands": ["L"]},
    )
    with pytest.raises(NotImplementedError), assert_maximum_dask_computes(0):
        add_bands(data, new_bands.coords["bands"])


def _check_add_band_results(res, res_bands, dtype):
    assert res.attrs["mode"] == "".join(res_bands)
    np.testing.assert_array_equal(res.bands, res_bands)
    np.testing.assert_array_equal(res.coords["bands"], res_bands)
    assert res.dtype == dtype


class TestEnhance2Dataset:
    """Test the enhance2dataset utility."""

    @mock.patch("satpy.enhancements.enhancer.get_enhanced_image")
    def test_enhance_p_to_rgb(self, get_enhanced_image):
        """Test enhancing a paletted dataset in RGB mode."""
        from trollimage.xrimage import XRImage
        img = XRImage(xr.DataArray(np.ones((1, 20, 20)) * 2, dims=("bands", "y", "x"), coords={"bands": ["P"]}))
        img.palette = ((0, 0, 0), (4, 4, 4), (8, 8, 8))
        get_enhanced_image.return_value = img

        from satpy.composites.core import enhance2dataset
        dataset = xr.DataArray(np.ones((1, 20, 20)))
        res = enhance2dataset(dataset, convert_p=True)
        assert res.attrs["mode"] == "RGB"

    @mock.patch("satpy.enhancements.enhancer.get_enhanced_image")
    def test_enhance_p_to_rgba(self, get_enhanced_image):
        """Test enhancing a paletted dataset in RGBA mode."""
        from trollimage.xrimage import XRImage
        img = XRImage(xr.DataArray(np.ones((1, 20, 20)) * 2, dims=("bands", "y", "x"), coords={"bands": ["P"]}))
        img.palette = ((0, 0, 0, 255), (4, 4, 4, 255), (8, 8, 8, 255))
        get_enhanced_image.return_value = img

        from satpy.composites.core import enhance2dataset
        dataset = xr.DataArray(np.ones((1, 20, 20)))
        res = enhance2dataset(dataset, convert_p=True)
        assert res.attrs["mode"] == "RGBA"

    @mock.patch("satpy.enhancements.enhancer.get_enhanced_image")
    def test_enhance_p(self, get_enhanced_image):
        """Test enhancing a paletted dataset in P mode."""
        from trollimage.xrimage import XRImage
        img = XRImage(xr.DataArray(np.ones((1, 20, 20)) * 2, dims=("bands", "y", "x"), coords={"bands": ["P"]}))
        img.palette = ((0, 0, 0, 255), (4, 4, 4, 255), (8, 8, 8, 255))
        get_enhanced_image.return_value = img

        from satpy.composites.core import enhance2dataset
        dataset = xr.DataArray(np.ones((1, 20, 20)))
        res = enhance2dataset(dataset)
        assert res.attrs["mode"] == "P"
        assert res.max().values == 2

    @mock.patch("satpy.enhancements.enhancer.get_enhanced_image")
    def test_enhance_l(self, get_enhanced_image):
        """Test enhancing a paletted dataset in P mode."""
        from trollimage.xrimage import XRImage
        img = XRImage(xr.DataArray(np.ones((1, 20, 20)) * 2, dims=("bands", "y", "x"), coords={"bands": ["L"]}))
        get_enhanced_image.return_value = img

        from satpy.composites.core import enhance2dataset
        dataset = xr.DataArray(np.ones((1, 20, 20)))
        res = enhance2dataset(dataset)
        assert res.attrs["mode"] == "L"
        assert res.max().values == 1


class TestInferMode:
    """Test the infer_mode utility."""

    def test_bands_coords_is_used(self):
        """Test that the `bands` coord is used."""
        from satpy.composites.core import GenericCompositor
        arr = xr.DataArray(np.ones((1, 5, 5)), dims=("bands", "x", "y"), coords={"bands": ["P"]})
        assert GenericCompositor.infer_mode(arr) == "P"

        arr = xr.DataArray(np.ones((3, 5, 5)), dims=("bands", "x", "y"), coords={"bands": ["Y", "Cb", "Cr"]})
        assert GenericCompositor.infer_mode(arr) == "YCbCr"

    def test_mode_is_used(self):
        """Test that the `mode` attribute is used."""
        from satpy.composites.core import GenericCompositor
        arr = xr.DataArray(np.ones((1, 5, 5)), dims=("bands", "x", "y"), attrs={"mode": "P"})
        assert GenericCompositor.infer_mode(arr) == "P"

    def test_band_size_is_used(self):
        """Test that the band size is used."""
        from satpy.composites.core import GenericCompositor
        arr = xr.DataArray(np.ones((2, 5, 5)), dims=("bands", "x", "y"))
        assert GenericCompositor.infer_mode(arr) == "LA"

    def test_no_bands_is_l(self):
        """Test that default (no band) is L."""
        from satpy.composites.core import GenericCompositor
        arr = xr.DataArray(np.ones((5, 5)), dims=("x", "y"))
        assert GenericCompositor.infer_mode(arr) == "L"
