
"""Unit tests on the LI L2 reader using test files written to disk."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path_factory

import os
from unittest import mock

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from pyproj import Proj

from satpy._config import config_search_paths
from satpy.readers.core.loading import load_readers
from satpy.readers.core.yaml_reader import load_yaml_configs
from satpy.readers.li_l2_nc import LI_GRID_SHAPE, LIL2NCFileHandler
from satpy.tests.reader_tests._li_test_utils import (
    LE_EPOCH_TIME,
    LE_MAX_TIME_OFFSET,
    LE_SECTOR_EVENTS,
    LEF_SECTOR_EVENTS,
    NUM_FLASHES,
    NUM_GROUPS,
    NUM_PIXELS,
    START_TIME,
    expected_product_dtype,
    extract_filetype_info,
    get_product_schema,
    iter_schema_variables,
    make_li_l2_filename,
    products_dict,
    write_li_l2_file,
)
from satpy.tests.utils import make_dataid


@pytest.fixture(name="filetype_infos")
def std_filetype_infos():
    """Return standard filetype info for LI L2."""
    cpaths = config_search_paths(os.path.join("readers", "li_l2_nc.yaml"))

    cfg = load_yaml_configs(cpaths[0])

    # get the li_l2 filetype:
    ftypes = cfg["file_types"]

    return ftypes


# Filename info given to the file handlers created directly in the tests:
FILENAME_INFO = {
    "start_time": "20101112131415",
    "end_time": "20101112131416",
    "mission_prefix": "MT",
    "spacecraft_id": "1"
}


@pytest.fixture(scope="module")
def li_l2_files(tmp_path_factory):
    """Write one test file per LI L2 product type.

    Returns:
        Dictionary of (file path, written raw content) tuples, keyed by file type name.
    """
    data_dir = tmp_path_factory.mktemp("li_l2_nc")
    files = {}
    for ptype, pinfo in products_dict.items():
        path = data_dir / make_li_l2_filename(ptype)
        content = write_li_l2_file(path, ptype)
        files[pinfo["ftype"]] = (os.fspath(path), content)
    return files


class TestLIL2:
    """Main test class for the LI L2 reader."""

    @pytest.fixture(autouse=True)
    def _store_test_files(self, li_l2_files, filetype_infos):
        """Make the test files available to the test methods and close the created file handlers afterwards."""
        self.li_l2_files = li_l2_files
        self.filetype_infos = filetype_infos
        self.handlers = []
        yield
        for handler in self.handlers:
            handler.close()

    def filename_for(self, file_type):
        """Get the test file name for the given file type."""
        return self.li_l2_files[file_type][0]

    def content_for(self, file_type):
        """Get the raw content written to the test file of the given file type."""
        return self.li_l2_files[file_type][1]

    def make_handler(self, file_type, **kwargs):
        """Create a file handler for the test file of the given file type."""
        handler = LIL2NCFileHandler(self.filename_for(file_type), FILENAME_INFO,
                                    extract_filetype_info(self.filetype_infos, file_type), **kwargs)
        self.handlers.append(handler)
        return handler

    def _test_dataset_variable(self, handler, content, full_name, vname, sname=""):
        """Test the validity of a given (sector) variable."""
        dname = vname if sname == "" else f"{vname}_{sname}_sector"
        dataset_info = {
            "name": dname,
            "variable_name": vname,
            "use_rescaling": False,
        }
        if sname != "":
            dataset_info["sector_name"] = sname

        expected = content[full_name]
        # scalar case, dim should have been added in the code by validate_array_dimensions:
        shape = (1,) if expected.shape == () else expected.shape

        product_type = handler.ds_desc["product_type"]
        res = handler.get_dataset(make_dataid(name=vname), dataset_info)
        resd = handler.get_dataset(make_dataid(name=dname), None)
        assert resd.dtype == expected_product_dtype[product_type][vname]
        assert res.shape == shape
        assert res.dims[0] == "y"
        assert isinstance(res.data, da.Array)
        assert np.all(res.values == expected)

    def test_dataset_loading(self):
        """Test loading of all datasets from all products."""
        # Iterate on all the available product types:
        for ptype, pinfo in products_dict.items():
            ftype = pinfo["ftype"]
            handler = self.make_handler(ftype, with_area_definition=False)
            ds_desc = handler.ds_desc
            content = self.content_for(ftype)

            # Check all the variables registered by the reader against the written content:
            for full_name, vname, sname, desc in iter_schema_variables(get_product_schema(ptype)):
                if not desc.get("registered", True):
                    continue
                listed_vars = ds_desc["variables"] if sname == "" else ds_desc["sector_variables"]
                assert vname in listed_vars
                self._test_dataset_variable(handler, content, full_name, vname, sname=sname)

    def test_unregistered_dataset_loading(self):
        """Test loading of an unregistered dataset."""
        handler = self.make_handler("li_l2_af_nc")

        dataset_id = make_dataid(name="test_dataset")
        with pytest.raises(KeyError):
            handler.get_dataset(dataset_id)

    def test_dataset_not_in_provided_dataset(self):
        """Test loading of a dataset that is not provided."""
        dataset_dict = {"name": "test_dataset"}

        handler = self.make_handler("li_l2_af_nc")

        dataset_id = make_dataid(name="test_dataset")

        assert handler.get_dataset(dataset_id, ds_info=dataset_dict) is None

    def test_filename_infos(self):
        """Test settings retrieved from filename."""
        handler = self.make_handler("li_l2_af_nc")

        # Start and end time should come from filename info:
        assert handler.start_time == FILENAME_INFO["start_time"]
        assert handler.end_time == FILENAME_INFO["end_time"]

        # internal vars should be initialized:
        assert handler.search_paths is not None
        assert handler.dataset_infos is not None

        # calling register_available_datasets again should not change things (early return)
        ds_infos_current = handler.dataset_infos.copy()
        handler.register_available_datasets()
        assert handler.dataset_infos == ds_infos_current

        # Should have some datasets:
        assert len(handler.provided_datasets) > 0

        # Sensor names should be just 'li'
        assert handler.sensor_names == {"li"}

        # check product type:
        assert handler.product_type == "2-AF"

    def test_platform_name_and_sensor(self):
        """Test that plaform name and sensor attributes are set."""
        handler = self.make_handler("li_l2_lfl_nc")
        dsid = make_dataid(name="flash_duration")
        dset = handler.get_dataset(dsid)
        assert dset.attrs["platform_name"] == "Meteosat-12"
        assert dset.attrs["sensor"] == "li"

    def test_var_path_exists(self):
        """Test variable_path_exists from li reader."""
        handler = self.make_handler("li_l2_lef_nc")

        # Check variable paths:
        assert handler.variable_path_exists("dummy") is False

        assert handler.variable_path_exists("state/processor/l1b_geolocation_warning") is False
        assert handler.variable_path_exists("data/l1b_geolocation_warning") is True
        assert handler.variable_path_exists("data/north/event_id") is True
        assert handler.variable_path_exists("data/none/event_id") is False
        assert handler.variable_path_exists("/attr") is False
        assert handler.variable_path_exists("data/l1b_geolocation_warning/dtype") is False
        assert handler.variable_path_exists("data/l1b_geolocation_warning/shape") is False
        assert handler.variable_path_exists("data/l1b_geolocation_warning/dimensions") is False

    def test_get_first_valid_variable(self):
        """Test get_first_valid_variable from li reader."""
        handler = self.make_handler("li_l2_lef_nc")

        # Check variable paths:
        var1 = handler.get_first_valid_variable(["dummy/path", "data/north/detector_column"])
        var2 = handler.get_first_valid_variable(["dummy/path", "data/east/detector_column"])
        var3 = handler.get_first_valid_variable(["dummy/path", "data/south/detector_row"])
        var4 = handler.get_first_valid_variable(["dummy/path", "data/west/detector_row"])

        assert isinstance(var1, xr.DataArray)
        assert isinstance(var2, xr.DataArray)
        assert isinstance(var3, xr.DataArray)
        assert isinstance(var4, xr.DataArray)

        assert id(var1) != id(var2)
        assert id(var2) != id(var3)
        assert id(var3) != id(var4)

        mix1 = handler.get_first_valid_variable(["dummy/path",
                                                 "data/north/detector_column",
                                                 "data/east/detector_column",
                                                 "data/south/detector_row"])

        mix2 = handler.get_first_valid_variable(["dummy/path",
                                                 "data/west/detector_row",
                                                 "data/north/detector_column",
                                                 "data/east/detector_column",
                                                 "data/south/detector_row"])

        # first mix should give us var1 and the second one var4:
        assert id(mix1) == id(var1)
        assert id(mix2) == id(var4)

        # get the measured variables now:
        # Note that we must specify fill_value==None below otherwise
        # a new array is generated filling the invalid values:
        meas1 = handler.get_measured_variable("east/detector_column", fill_value=None)
        meas2 = handler.get_measured_variable("south/detector_row", fill_value=None)

        assert id(meas1) == id(var2)
        assert id(meas2) == id(var3)

        # We should have a fill value on those variables:
        assert var1.attrs.get("_FillValue") == 65535
        assert var2.attrs.get("_FillValue") == 65535

    def test_get_first_valid_variable_not_found(self):
        """Test get_first_valid_variable from li reader if the variable is not found."""
        handler = self.make_handler("li_l2_lef_nc")

        with pytest.raises(KeyError):
            handler.get_first_valid_variable(["dummy/path", "data/test/test_var"])

    def test_available_datasets(self):
        """Test available_datasets from li reader."""
        handler = self.make_handler("li_l2_lef_nc")

        # get current ds_infos. These should all be returned by the available_datasets
        ds_infos_to_compare = handler.dataset_infos.copy()

        # now add a dummy configured dataset to make sure that it is included in the available_datasets output
        ds_info_dummy = {"test": "test"}
        conf_ds_dummy = [(True, ds_info_dummy)]
        ds_infos_to_compare.insert(0, ds_info_dummy)

        assert ds_infos_to_compare == [ds[1] for ds in handler.available_datasets(configured_datasets=conf_ds_dummy)]

    def test_variable_scaling(self):
        """Test automatic rescaling with offset and scale attributes."""
        handler = self.make_handler("li_l2_lfl_nc")

        # Get the raw variable without rescaling:
        vname = "latitude"
        rawlat = handler.get_measured_variable(vname)

        # Get the dataset without rescaling:
        dataset_info = {
            "name": vname,
            "variable_name": vname,
            "use_rescaling": False,
        }

        dataset_id = make_dataid(name=vname)
        lat_noscale = handler.get_dataset(dataset_id, dataset_info)
        assert np.all(lat_noscale.values == rawlat)

        # Now get the dataset with scaling:
        dataset_info["use_rescaling"] = True
        lat_scaled = handler.get_dataset(dataset_id, dataset_info)

        # By default we write data in the ranges [-88.3/0.0027, 88.3/0.0027] for latitude and longitude:
        assert abs(np.nanmax(lat_scaled.values) - 88.3) < 1e-2
        assert abs(np.nanmin(lat_scaled.values) + 88.3) < 1e-2

    def test_swath_coordinates(self):
        """Test that swath coordinates are used correctly to assign coordinates to some datasets."""
        handler = self.make_handler("li_l2_lfl_nc")

        # Check latitude:
        dsid = make_dataid(name="latitude")
        dset = handler.get_dataset(dsid)
        assert "coordinates" not in dset.attrs

        # get_area_def should raise exception:
        with pytest.raises(NotImplementedError):
            handler.get_area_def(dsid)

        # Check radiance:
        dsid = make_dataid(name="radiance")
        dset = handler.get_dataset(dsid)
        assert "coordinates" in dset.attrs
        assert dset.attrs["coordinates"][0] == "longitude"
        assert dset.attrs["coordinates"][1] == "latitude"

        with pytest.raises(NotImplementedError):
            handler.get_area_def(dsid)

    def test_report_datetimes(self):
        """Should report time variables as numpy datetime64 type and time durations as timedelta64."""
        handler = self.make_handler("li_l2_le_nc")

        # Check epoch_time:
        dsid = make_dataid(name="epoch_time_north_sector")
        dset = handler.get_dataset(dsid)
        assert dset.values.dtype == np.dtype("datetime64[ns]")

        # Seconds since 2000 stored as float64 are only accurate to about 100 ns:
        ref_time = np.datetime64(LE_EPOCH_TIME, "ns")
        assert np.all(np.abs(dset.values - ref_time) < np.timedelta64(1, "us"))

        # Check time_offset:
        dsid = make_dataid(name="time_offset_east_sector")
        dset = handler.get_dataset(dsid)
        assert dset.values.dtype == np.dtype("timedelta64[ns]")

        # The default time_offset should be: np.linspace(0.0, LE_MAX_TIME_OFFSET, nobs)
        # but then we first multiply by 1e6 to generate us times:
        # Note that below no automatic transform to np.float64 is happening:
        nobs = dset.shape[0]
        ref_data = np.linspace(0.0, LE_MAX_TIME_OFFSET, nobs).astype(np.float32)
        ref_data = (ref_data * 1e9).astype("timedelta64[ns]")

        # And not absolutely sure why, but we always get the timedelta in ns from the dataset:
        # ref_data = (ref_data).astype('timedelta64[ns]')

        assert np.all(dset.values == ref_data)

    def test_milliseconds_to_timedelta(self):
        """Should covert milliseconds to timedelta."""
        handler = self.make_handler("li_l2_lfl_nc")

        # Check flash_duration:
        dsid = make_dataid(name="flash_duration")
        dset = handler.get_dataset(dsid)
        assert dset.values.dtype == np.dtype("timedelta64[ns]")

        nobs = dset.shape[0]
        ref_data = np.linspace(0, 1000, nobs).astype("u2")
        ref_data = (ref_data * 1e6).astype("timedelta64[ns]")

        assert np.all(dset.values == ref_data)

    def test_apply_accumulate_index_offset(self):
        """Should accumulate index offsets."""
        handler = self.make_handler("li_l2_le_nc")

        # Check time offset:
        dsid = make_dataid(name="l1b_chunk_offsets_north_sector")
        dset = handler.get_dataset(dsid)

        nobs = dset.shape[0]
        ref_data = (np.arange(nobs)).astype("u4")
        # check first execution without offset
        assert np.all(dset.values == ref_data)
        # check that the offset is being stored
        assert handler.current_ds_info["__index_offset"] == LE_SECTOR_EVENTS["north"]

        # check execution with offset value
        # this simulates the case where we are loading this variable from multiple files and concatenating it
        dset = handler.get_dataset(dsid, handler.current_ds_info)
        assert np.all(dset.values == ref_data + LE_SECTOR_EVENTS["north"])

    def test_combine_info(self):
        """Test overridden combine_info."""
        handler = self.make_handler("li_l2_le_nc")

        # get a dataset including the index_offset in the ds_info
        dsid = make_dataid(name="l1b_chunk_offsets_north_sector")
        ds_info = {"name": "l1b_chunk_offsets_north_sector",
                   "variable_name": "l1b_chunk_offsets",
                   "sector_name": "north",
                   "__index_offset": 1000,
                   "accumulate_index_offset": "{sector_name}/l1b_window"}
        dset = handler.get_dataset(dsid, ds_info=ds_info)
        handler.combine_info([dset.attrs])
        # combine_info should have removed the index_offset key from the ds_info passed to get_dataset
        assert "__index_offset" not in ds_info
        # and reset the current_ds_info dict, in order to avoid failures if we call combine_info again
        assert handler.current_ds_info is None

    def test_coordinates_projection(self):
        """Should automatically generate lat/lon coords from projection data."""
        handler = self.make_handler("li_l2_af_nc", with_area_definition=False)

        dsid = make_dataid(name="flash_accumulation")
        dset = handler.get_dataset(dsid)
        assert "coordinates" in dset.attrs

        assert dset.attrs["coordinates"][0] == "longitude"
        assert dset.attrs["coordinates"][1] == "latitude"

        with pytest.raises(NotImplementedError):
            handler.get_area_def(dsid)

        handler = self.make_handler("li_l2_afr_nc",with_area_definition=False)

        dsid = make_dataid(name="flash_radiance")
        dset = handler.get_dataset(dsid)
        assert "coordinates" in dset.attrs

        assert dset.attrs["coordinates"][0] == "longitude"
        assert dset.attrs["coordinates"][1] == "latitude"

        handler = self.make_handler("li_l2_afa_nc",with_area_definition=False)

        dsid = make_dataid(name="accumulated_flash_area")
        dset = handler.get_dataset(dsid)
        assert "coordinates" in dset.attrs

        assert dset.attrs["coordinates"][0] == "longitude"
        assert dset.attrs["coordinates"][1] == "latitude"

    def test_generate_coords_on_accumulated_prods(self):
        """Test daskified generation of coords."""
        accumulated_products = ["li_l2_af_nc", "li_l2_afr_nc", "li_l2_afa_nc"]
        coordinate_datasets = ["longitude", "latitude"]

        for accum_prod in accumulated_products:
            for ds_name in coordinate_datasets:
                handler = self.make_handler(accum_prod)
                dsid = make_dataid(name=ds_name)
                dset = handler.get_dataset(dsid)
                # Check dataset type
                assert isinstance(dset, xr.DataArray)
                vals = dset.values
                assert vals is not None

    def test_generate_coords_on_lon_lat(self):
        """Test getting lon/lat dataset on accumulated product."""
        accumulated_products = ["li_l2_af_nc", "li_l2_afr_nc", "li_l2_afa_nc"]
        coordinate_datasets = ["longitude", "latitude"]

        for accum_prod in accumulated_products:
            for ds_name in coordinate_datasets:
                handler = self.make_handler(accum_prod)
                dsid = make_dataid(name=ds_name)
                handler.generate_coords_from_scan_angles = mock.MagicMock(
                    side_effect=handler.generate_coords_from_scan_angles)
                handler.get_dataset(dsid)
                assert handler.generate_coords_from_scan_angles.called

    def test_generate_coords_inverse_proj(self):
        """Test inverse_projection execution delayed until .values is called on the dataset."""
        accumulated_products = ["li_l2_af_nc", "li_l2_afr_nc", "li_l2_afa_nc"]
        coordinate_datasets = ["longitude", "latitude"]

        for accum_prod in accumulated_products:
            for ds_name in coordinate_datasets:
                handler = self.make_handler(accum_prod)
                dsid = make_dataid(name=ds_name)
                handler.inverse_projection = mock.MagicMock(side_effect=handler.inverse_projection)
                dset = handler.get_dataset(dsid)
                assert not handler.inverse_projection.called
                vals = dset.values
                assert vals is not None
                assert handler.inverse_projection.called

    def test_generate_coords_not_called_on_non_coord_dataset(self):
        """Test that the method is not called when getting non-coord dataset."""
        handler = self.generate_coords("li_l2_af_nc", "flash_accumulation")
        assert not handler.generate_coords_from_scan_angles.called

    def test_generate_coords_not_called_on_non_accum_dataset(self):
        """Test that the method is not called when getting non-accum dataset."""
        handler = self.generate_coords("li_l2_lef_nc", "latitude_north_sector")
        assert not handler.generate_coords_from_scan_angles.called

    def generate_coords(self, file_type_name, variable_name):
        """Generate file handler and mimic coordinate generator call."""
        handler = self.make_handler(file_type_name)
        dsid = make_dataid(name=variable_name)
        handler.generate_coords_from_scan_angles = mock.MagicMock(
            side_effect=handler.generate_coords_from_scan_angles)
        handler.get_dataset(dsid)
        return handler

    def test_generate_coords_called_once(self):
        """Test that the method is called only once."""
        handler = self.make_handler("li_l2_af_nc")
        # check internal variable is empty
        assert len(handler.internal_variables) == 0
        coordinate_datasets = ["longitude", "latitude"]
        handler.generate_coords_from_scan_angles = mock.MagicMock(side_effect=handler.generate_coords_from_scan_angles)

        for ds_name in coordinate_datasets:
            dsid = make_dataid(name=ds_name)
            dset = handler.get_dataset(dsid)
            # Check dataset type
            assert isinstance(dset, xr.DataArray)
            assert len(handler.internal_variables) == 2
            assert handler.generate_coords_from_scan_angles.called

    def test_coords_generation(self):
        """Compare daskified coords generation results with non-daskified."""
        products = ["li_l2_af_nc",
                    "li_l2_afr_nc",
                    "li_l2_afa_nc"]

        for prod in products:
            handler = self.make_handler(prod)

            # Get azimuth/elevation arrays from handler
            azimuth = handler.get_measured_variable(handler.swath_coordinates["azimuth"])
            azimuth = handler.apply_use_rescaling(azimuth)

            elevation = handler.get_measured_variable(handler.swath_coordinates["elevation"])
            elevation = handler.apply_use_rescaling(elevation)
            # Initialize proj_dict
            proj_var = handler.swath_coordinates["projection"]
            geos_proj = handler.get_measured_variable(proj_var, fill_value=None)
            major_axis = float(geos_proj.attrs["semi_major_axis"])
            point_height = 35786400.0  # float(geos_proj.attrs["perspective_point_height"])
            inv_flattening = float(geos_proj.attrs["inverse_flattening"])
            lon_0 = float(geos_proj.attrs["longitude_of_projection_origin"])
            sweep = str(geos_proj.attrs["sweep_angle_axis"])
            proj_dict = {"a": major_axis,
                         "lon_0": lon_0,
                         "h": point_height,
                         "rf": inv_flattening,
                         "proj": "geos",
                         "units": "m",
                         "sweep": sweep}

            # Compute reference values
            projection = Proj(proj_dict)
            azimuth_vals = azimuth.values * point_height
            elevation_vals = elevation.values * point_height
            azimuth_vals *= -1
            lon_ref, lat_ref = projection(azimuth_vals, elevation_vals, inverse=True)

            # Convert lon_ref, lat_ref to a np.float32
            lon_ref = lon_ref.astype(np.float32)
            lat_ref = lat_ref.astype(np.float32)

            handler.generate_coords_from_scan_angles()
            lon = handler.internal_variables["longitude"].values
            lat = handler.internal_variables["latitude"].values

            # Compare the arrays, should be the same:
            np.testing.assert_equal(lon, lon_ref)
            np.testing.assert_equal(lat, lat_ref)

    def test_coords_and_grid_consistency(self):
        """Compare computed latlon coords for 1-d version with latlon from areadef as for the gridded version."""
        handler = self.make_handler("li_l2_af_nc", with_area_definition=True)

        # Get cols/rows arrays from handler
        x = handler.get_measured_variable(handler.swath_coordinates["azimuth"])
        y = handler.get_measured_variable(handler.swath_coordinates["elevation"])
        cols = x.astype(int) - 1
        rows = (LI_GRID_SHAPE[0] - y.astype(int))

        # compute lonlat from 1-d coords generation (called when with_area_definition==False)
        handler.generate_coords_from_scan_angles()
        lon = handler.internal_variables["longitude"].values
        lat = handler.internal_variables["latitude"].values

        # compute lonlat from 2-d areadef
        dsid = make_dataid(name="flash_accumulation")
        area_def = handler.get_area_def(dsid)
        lon_areadef, lat_areadef = area_def.get_lonlat_from_array_coordinates(cols, rows)

        np.testing.assert_allclose(lon, lon_areadef, rtol=1e-3)
        np.testing.assert_allclose(lat, lat_areadef, rtol=1e-3)

    def test_get_area_def_acc_products(self):
        """Test retrieval of area def for accumulated products."""
        handler = self.make_handler("li_l2_af_nc", with_area_definition=True)

        dsid = make_dataid(name="flash_accumulation")

        area_def = handler.get_area_def(dsid)
        assert area_def.shape == LI_GRID_SHAPE

        # Should throw for non-gridded variables:
        with pytest.raises(NotImplementedError):
            handler.get_area_def(make_dataid(name="accumulation_offsets"))

    def test_get_area_def_non_acc_products(self):
        """Test retrieval of area def for non-accumulated products."""
        handler = self.make_handler("li_l2_lgr_nc",with_area_definition=True)
        # Should throw for non-accum products:
        with pytest.raises(NotImplementedError):
            handler.get_area_def(make_dataid(name="radiance"))

    def test_without_area_def(self):
        """Test accumulated products data array without area definition."""
        # without area definition
        handler_without_area_def = self.make_handler("li_l2_af_nc", with_area_definition=False)

        dsid = make_dataid(name="flash_accumulation")

        # Keep the data array:
        data = handler_without_area_def.get_dataset(dsid).values
        assert data.shape == (NUM_PIXELS,)

    def test_with_area_def(self):
        """Test accumulated products data array with area definition."""
        handler = self.handler_with_area("li_l2_af_nc")
        dsid = make_dataid(name="flash_accumulation")
        # Retrieve the 2D array:
        arr = handler.get_dataset(dsid).values
        assert arr.shape == LI_GRID_SHAPE

    def test_get_on_fci_grid_exc(self):
        """Test the execution of the get_on_fci_grid function for an accumulated gridded variable."""
        handler = self.handler_with_area("li_l2_af_nc")
        handler.get_array_on_fci_grid = mock.MagicMock(side_effect=handler.get_array_on_fci_grid)
        dsid = make_dataid(name="flash_accumulation")
        handler.get_dataset(dsid)
        assert handler.get_array_on_fci_grid.called

    def test_get_on_fci_grid_exc_non_grid(self):
        """Test the non-execution of the get_on_fci_grid function for an accumulated non-gridded variable."""
        handler = self.handler_with_area("li_l2_af_nc")
        handler.get_array_on_fci_grid = mock.MagicMock(side_effect=handler.get_array_on_fci_grid)
        dsid = make_dataid(name="accumulation_offsets")
        handler.get_dataset(dsid)
        assert not handler.get_array_on_fci_grid.called

    def test_get_on_fci_grid_exc_non_accum(self):
        """Test the non-execution of the get_on_fci_grid function for a non-accumulated variable."""
        handler = self.handler_with_area("li_l2_lef_nc")
        handler.get_array_on_fci_grid = mock.MagicMock(side_effect=handler.get_array_on_fci_grid)
        dsid = make_dataid(name="radiance_north_sector")
        handler.get_dataset(dsid)
        assert not handler.get_array_on_fci_grid.called

    def test_with_area_def_vars_with_no_pattern(self):
        """Test accumulated products variable with no patterns and with area definition."""
        handler = self.handler_with_area("li_l2_af_nc")
        # variable with no patterns
        dsid = make_dataid(name="accumulation_offsets")
        assert handler.get_dataset(dsid).shape == (1,)

    def handler_with_area(self, product_name):
        """Create handler with area definition."""
        return self.make_handler(product_name, with_area_definition=True)

    def test_with_area_def_pixel_placement(self):
        """Test the placements of pixel value with area definition."""
        # with area definition
        handler = self.make_handler("li_l2_af_nc", with_area_definition=True)
        dsid = make_dataid(name="flash_accumulation")

        # Retrieve the 2D array:a
        arr = handler.get_dataset(dsid).values

        # Retrieve the x/y coordinates:
        xarr = handler.get_measured_variable("x").values.astype(int)
        yarr = handler.get_measured_variable("y").values.astype(int)

        handler_without_area_def = self.make_handler("li_l2_af_nc", with_area_definition=False)

        # prepare reference array
        data = handler_without_area_def.get_dataset(dsid).values
        ref_arr = np.empty(LI_GRID_SHAPE, dtype=arr.dtype)
        ref_arr[:] = 0
        rows = (LI_GRID_SHAPE[0] - yarr)
        cols = xarr - 1
        for n_entry in range(len(data)):
            ref_arr[rows[n_entry], cols[n_entry]] += data[n_entry]
        ref_arr = np.where(ref_arr > 0, ref_arr, np.nan)

        # Check all nan values are at the same locations:
        assert np.all(np.isnan(arr) == np.isnan(ref_arr))

        # Check all finite values are the same:
        assert np.all(arr[np.isfinite(arr)] == ref_arr[np.isfinite(ref_arr)])


@pytest.mark.parametrize(("file_type", "dataset_name", "with_area_definition", "shape"), [
    ("li_l2_le_nc", "event_id_east_sector", False, (LE_SECTOR_EVENTS["east"],)),
    ("li_l2_lef_nc", "radiance_south_sector", False, (LEF_SECTOR_EVENTS["south"],)),
    ("li_l2_lgr_nc", "radiance", False, (NUM_GROUPS,)),
    ("li_l2_lfl_nc", "flash_duration", False, (NUM_FLASHES,)),
    ("li_l2_af_nc", "flash_accumulation", True, LI_GRID_SHAPE),
    ("li_l2_afa_nc", "accumulated_flash_area", True, LI_GRID_SHAPE),
    ("li_l2_afr_nc", "flash_radiance", False, (NUM_PIXELS,)),
])
def test_load_through_reader(li_l2_files, file_type, dataset_name, with_area_definition, shape):
    """Test that the test files are found and loaded by the reader."""
    filename = li_l2_files[file_type][0]
    reader = load_readers([filename], "li_l2_nc",
                          reader_kwargs={"with_area_definition": with_area_definition})["li_l2_nc"]
    assert list(reader.file_handlers) == [file_type]
    file_handler = reader.file_handlers[file_type][0]

    datasets = reader.load([make_dataid(name=dataset_name)])
    dset = datasets[dataset_name]
    assert dset.shape == shape
    assert dset.attrs["platform_name"] == "Meteosat-12"
    assert dset.attrs["start_time"] == START_TIME

    file_handler.close()
