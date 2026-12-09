
"""Tests for the angles in modifiers."""

import contextlib
import datetime as dt
import warnings
from copy import deepcopy
from glob import glob
from typing import Optional, Union
from unittest import mock

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from pyresample.geometry import AreaDefinition, StackedAreaDefinition

import satpy
from satpy.utils import PerformanceWarning

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path


def _angle_cache_area_def():
    area = AreaDefinition(
        "test", "", "",
        {"proj": "merc"},
        5, 5,
        (-2500, -2500, 2500, 2500),
    )
    return area


def _angle_cache_stacked_area_def():
    area1 = AreaDefinition(
        "test", "", "",
        {"proj": "merc"},
        5, 2,
        (2500, 500, 7500, 2500),
    )
    area2 = AreaDefinition(
        "test", "", "",
        {"proj": "merc"},
        5, 3,
        (2500, -2500, 7500, 500),
    )
    return StackedAreaDefinition(area1, area2)


def _get_angle_test_data(area_def: Optional[Union[AreaDefinition, StackedAreaDefinition]] = None,
                         chunks: Optional[Union[int, tuple]] = 2,
                         shape: tuple = (5, 5),
                         dims: Optional[tuple] = None,
                         ) -> xr.DataArray:
    if area_def is None:
        area_def = _angle_cache_area_def()
    orb_params = {
        "satellite_nominal_altitude": 12345678,
        "satellite_nominal_longitude": 10.0,
        "satellite_nominal_latitude": 0.0,
    }
    stime = dt.datetime(2020, 1, 1, 12, 0, 0)
    data = da.zeros(shape, chunks=chunks)
    vis = xr.DataArray(data,
                       dims=dims,
                       attrs={
                           "area": area_def,
                           "start_time": stime,
                           "orbital_parameters": orb_params,
                       })
    return vis


def _get_stacked_angle_test_data():
    return _get_angle_test_data(area_def=_angle_cache_stacked_area_def(),
                                chunks=(5, (2, 2, 1)))


def _get_angle_test_data_rgb():
    return _get_angle_test_data(shape=(5, 5, 3), chunks=((2, 2, 1), (2, 2, 1), (1, 1, 1)),
                                dims=("y", "x", "bands"))


def _get_angle_test_data_rgb_nodims():
    return _get_angle_test_data(shape=(3, 5, 5), chunks=((1, 1, 1), (2, 2, 1), (2, 2, 1)))


def _get_angle_test_data_odd_chunks():
    return _get_angle_test_data(chunks=((2, 1, 2), (1, 1, 2, 1)))


def _get_angle_test_data_odd_chunks2():
    return _get_angle_test_data(chunks=((1, 4), (2, 3)))


def _similar_sat_pos_datetime(orig_data, lon_offset=0.04):
    # change data slightly
    new_data = orig_data.copy()
    old_lon = new_data.attrs["orbital_parameters"]["satellite_nominal_longitude"]
    new_data.attrs["orbital_parameters"]["satellite_nominal_longitude"] = old_lon + lon_offset
    new_data.attrs["start_time"] = new_data.attrs["start_time"] + dt.timedelta(hours=36)
    return new_data


def _diff_sat_pos_datetime(orig_data):
    return _similar_sat_pos_datetime(orig_data, lon_offset=0.05)


def _glob_reversed(pat):
    """Behave like glob but force results to be in the wrong order."""
    return sorted(glob(pat), reverse=True)


@contextlib.contextmanager
def _mock_glob_if(mock_glob):
    if mock_glob:
        with mock.patch("satpy.modifiers.angles.glob", _glob_reversed):
            yield
    else:
        yield


def _assert_allclose_if(expect_equal, arr1, arr2):
    if not expect_equal:
        pytest.raises(AssertionError, np.testing.assert_allclose, arr1, arr2)
    else:
        np.testing.assert_allclose(arr1, arr2)


class TestAngleGeneration:
    """Test the angle generation utility functions."""

    @pytest.mark.parametrize(
        ("input_func", "exp_calls"),
        [
            (_get_angle_test_data, 9),
            (_get_stacked_angle_test_data, 3),
            (_get_angle_test_data_rgb, 9),
            (_get_angle_test_data_rgb_nodims, 9),
        ],
    )
    def test_get_angles(self, input_func, exp_calls):
        """Test sun and satellite angle calculation."""
        from satpy.modifiers.angles import get_angles
        data = input_func()

        from pyorbital.orbital import get_observer_look
        with mock.patch("satpy.modifiers.angles.get_observer_look", wraps=get_observer_look) as gol:
            angles = get_angles(data)
            assert all(isinstance(x, xr.DataArray) for x in angles)
            da.compute(*tuple(x.data for x in angles))

        # get_observer_look should have been called once per array chunk
        assert gol.call_count == exp_calls
        # Check arguments of get_orbserver_look() call, especially the altitude
        # unit conversion from meters to kilometers
        args = gol.call_args[0]
        assert args[:4] == (10.0, 0.0, 12345.678, data.attrs["start_time"])

    @pytest.mark.parametrize("forced_preference", ["actual", "nadir"])
    def test_get_angles_satpos_preference(self, forced_preference):
        """Test that 'actual' satellite position is used for generating sensor angles."""
        from satpy.modifiers.angles import get_angles

        input_data1 = _get_angle_test_data()
        # add additional satellite position metadata
        input_data1.attrs["orbital_parameters"]["nadir_longitude"] = 9.0
        input_data1.attrs["orbital_parameters"]["nadir_latitude"] = 0.01
        input_data1.attrs["orbital_parameters"]["satellite_actual_longitude"] = 9.5
        input_data1.attrs["orbital_parameters"]["satellite_actual_latitude"] = 0.005
        input_data1.attrs["orbital_parameters"]["satellite_actual_altitude"] = 12345679
        input_data2 = input_data1.copy(deep=True)
        input_data2.attrs = deepcopy(input_data1.attrs)
        input_data2.attrs["orbital_parameters"]["nadir_longitude"] = 9.1
        input_data2.attrs["orbital_parameters"]["nadir_latitude"] = 0.02
        input_data2.attrs["orbital_parameters"]["satellite_actual_longitude"] = 9.5
        input_data2.attrs["orbital_parameters"]["satellite_actual_latitude"] = 0.005
        input_data2.attrs["orbital_parameters"]["satellite_actual_altitude"] = 12345679

        from pyorbital.orbital import get_observer_look
        with mock.patch("satpy.modifiers.angles.get_observer_look", wraps=get_observer_look) as gol, \
                satpy.config.set(sensor_angles_position_preference=forced_preference):
            angles1 = get_angles(input_data1)
            da.compute(*tuple(x.data for x in angles1))
            angles2 = get_angles(input_data2)
            da.compute(*tuple(x.data for x in angles2))

        # get_observer_look should have been called once per array chunk
        assert gol.call_count == input_data1.data.blocks.size * 2
        if forced_preference == "actual":
            exp_call = mock.call(9.5, 0.005, 12345.679, input_data1.attrs["start_time"], mock.ANY, mock.ANY, 0)
            all_same_calls = [exp_call] * gol.call_count
            gol.assert_has_calls(all_same_calls)
            # the dask arrays should have the same name to prove they are the same computation
            for angle_arr1, angle_arr2 in zip(angles1, angles2):
                assert angle_arr1.data.name == angle_arr2.data.name
        else:
            # nadir 1
            gol.assert_any_call(9.0, 0.01, 12345.679, input_data1.attrs["start_time"], mock.ANY, mock.ANY, 0)
            # nadir 2
            gol.assert_any_call(9.1, 0.02, 12345.679, input_data1.attrs["start_time"], mock.ANY, mock.ANY, 0)

    @pytest.mark.parametrize("force_bad_glob", [False, True])
    @pytest.mark.parametrize(
        ("input2_func", "exp_equal_sun", "exp_num_zarr"),
        [
            (lambda x: x, True, 4),
            (_similar_sat_pos_datetime, False, 4),
            (_diff_sat_pos_datetime, False, 6),
        ]
    )
    @pytest.mark.parametrize(
        ("input_func", "num_normalized_chunks", "exp_zarr_chunks"),
        [
            (_get_angle_test_data, 9, ((2, 2, 1), (2, 2, 1))),
            (_get_stacked_angle_test_data, 3, ((5,), (2, 2, 1))),
            (_get_angle_test_data_odd_chunks, 9, ((2, 1, 2), (1, 1, 2, 1))),
            (_get_angle_test_data_odd_chunks2, 4, ((1, 4), (2, 3))),
            (_get_angle_test_data_rgb, 9, ((2, 2, 1), (2, 2, 1))),
            (_get_angle_test_data_rgb_nodims, 9, ((2, 2, 1), (2, 2, 1))),
        ])
    def test_cache_get_angles(
            self,
            input_func, num_normalized_chunks, exp_zarr_chunks,
            input2_func, exp_equal_sun, exp_num_zarr,
            force_bad_glob, tmp_path):
        """Test get_angles when caching is enabled."""
        from satpy.modifiers.angles import STATIC_EARTH_INERTIAL_DATETIME, get_angles

        # Patch methods
        data = input_func()
        additional_cache = exp_num_zarr > 4

        # Compute angles
        from pyorbital.orbital import get_observer_look
        with mock.patch("satpy.modifiers.angles.get_observer_look", wraps=get_observer_look) as gol, \
                satpy.config.set(cache_lonlats=True, cache_sensor_angles=True, cache_dir=str(tmp_path)), \
                warnings.catch_warnings(record=True) as caught_warnings:
            res = get_angles(data)
            self._check_cached_result(res, exp_zarr_chunks)

            # call again, should be cached
            new_data = input2_func(data)
            with _mock_glob_if(force_bad_glob):
                res2 = get_angles(new_data)
            self._check_cached_result(res2, exp_zarr_chunks)

            res_numpy, res2_numpy = da.compute(tuple(x.data for x in res), tuple(x.data for x in res2))
            for r1, r2 in zip(res_numpy[:2], res2_numpy[:2]):
                _assert_allclose_if(not additional_cache, r1, r2)
            for r1, r2 in zip(res_numpy[2:], res2_numpy[2:]):
                _assert_allclose_if(exp_equal_sun, r1, r2)

            self._check_cache_and_clear(tmp_path, exp_num_zarr)

        if "odd_chunks" in input_func.__name__:
            assert any(w.category is PerformanceWarning for w in caught_warnings)
        else:
            assert not any(w.category is PerformanceWarning for w in caught_warnings)
        assert gol.call_count == num_normalized_chunks * (int(additional_cache) + 1)
        args = gol.call_args_list[0][0]
        assert args[:4] == (10.0, 0.0, 12345.678, STATIC_EARTH_INERTIAL_DATETIME)
        exp_sat_lon = 10.1 if additional_cache else 10.0
        args = gol.call_args_list[-1][0]
        assert args[:4] == (exp_sat_lon, 0.0, 12345.678, STATIC_EARTH_INERTIAL_DATETIME)

    @staticmethod
    def _check_cached_result(results, exp_zarr_chunks):
        assert all(isinstance(x, xr.DataArray) for x in results)
        # output chunks should be consistent
        for angle_data_arr in results:
            assert angle_data_arr.chunks == exp_zarr_chunks

    @staticmethod
    def _check_cache_and_clear(tmp_path, exp_num_zarr):
        from satpy.modifiers.angles import _get_sensor_angles_from_sat_pos, _get_valid_lonlats
        zarr_dirs = glob(str(tmp_path / "*.zarr"))
        assert len(zarr_dirs) == exp_num_zarr  # two for lon/lat, one for sata, one for satz

        _get_valid_lonlats.cache_clear()
        _get_sensor_angles_from_sat_pos.cache_clear()
        zarr_dirs = glob(str(tmp_path / "*.zarr"))
        assert len(zarr_dirs) == 0

    def test_cached_no_chunks_fails(self, tmp_path):
        """Test that trying to pass non-dask arrays and no chunks fails."""
        from satpy.modifiers.angles import _sanitize_args_with_chunks, cache_to_zarr_if

        @cache_to_zarr_if("cache_lonlats", sanitize_args_func=_sanitize_args_with_chunks)
        def _fake_func(data, tuple_arg, chunks):
            return da.from_array(data)

        data = list(range(5))
        with pytest.raises(RuntimeError), \
                satpy.config.set(cache_lonlats=True, cache_dir=str(tmp_path)):
            _fake_func(data, (1, 2, 3), 5)

    def test_cached_result_numpy_fails(self, tmp_path):
        """Test that trying to cache with non-dask arrays fails."""
        from satpy.modifiers.angles import _sanitize_args_with_chunks, cache_to_zarr_if

        @cache_to_zarr_if("cache_lonlats", sanitize_args_func=_sanitize_args_with_chunks)
        def _fake_func(shape, chunks):
            return np.zeros(shape)

        with pytest.raises(ValueError, match="Zarr caching currently only supports dask arrays. Got .*"), \
                satpy.config.set(cache_lonlats=True, cache_dir=str(tmp_path)):
            _fake_func((5, 5), ((5,), (5,)))

    def test_caching_with_array_in_args_warns(self, tmp_path):
        """Test that trying to cache with non-dask arrays fails."""
        from satpy.modifiers.angles import cache_to_zarr_if

        @cache_to_zarr_if("cache_lonlats")
        def _fake_func(array):
            return array + 1

        with pytest.warns(UserWarning, match=".*unhashable argument.*"), \
                satpy.config.set(cache_lonlats=True, cache_dir=str(tmp_path)):
            _fake_func(da.zeros(100))

    def test_caching_with_array_in_args_does_not_warn_when_caching_is_not_enabled(self, tmp_path, recwarn):
        """Test that trying to cache with non-dask arrays fails."""
        from satpy.modifiers.angles import cache_to_zarr_if

        @cache_to_zarr_if("cache_lonlats")
        def _fake_func(array):
            return array + 1

        with satpy.config.set(cache_lonlats=False, cache_dir=str(tmp_path)):
            _fake_func(da.zeros(100))
        assert len(recwarn) == 0

    def test_no_cache_dir_fails(self, tmp_path):
        """Test that 'cache_dir' not being set fails."""
        from satpy.modifiers.angles import _get_sensor_angles_from_sat_pos, get_angles
        data = _get_angle_test_data()
        with pytest.raises(RuntimeError), \
                satpy.config.set(cache_lonlats=True, cache_sensor_angles=True, cache_dir=None):
            get_angles(data)
        with pytest.raises(RuntimeError), \
                satpy.config.set(cache_lonlats=True, cache_sensor_angles=True, cache_dir=None):
            _get_sensor_angles_from_sat_pos.cache_clear()

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("use_xarray", [False, True])
    def test_relative_azimuth_calculation(self, use_xarray, dtype):
        """Test relative azimuth calculation."""
        from satpy.modifiers.angles import compute_relative_azimuth

        saa = da.from_array(np.array([-120, 40., 0.04, 179.4, 94.2, 12.1], dtype=dtype), chunks=2)
        vaa = da.from_array(np.array([60., 57.7, 175.1, 234.18, 355.4, 12.1], dtype=dtype), chunks=2)
        if use_xarray:
            saa = xr.DataArray(saa, dims=("y",), attrs={"test1": "same", "test2": "diff1"})
            vaa = xr.DataArray(vaa, dims=("y",), attrs={"test1": "same", "test2": "diff2"})

        expected_raa = np.array([180., 17.7, 175.06, 54.78, 98.8, 0.], dtype=dtype)

        raa = compute_relative_azimuth(vaa, saa)
        assert isinstance(raa, xr.DataArray if use_xarray else da.Array)
        computed_raa = raa.compute()
        assert computed_raa.dtype == raa.dtype
        if use_xarray:
            assert raa.attrs == {}
            assert raa.dims == saa.dims
        np.testing.assert_allclose(expected_raa, computed_raa, rtol=2e-7)
        assert raa.chunks == saa.chunks

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_solazi_correction(self, dtype):
        """Test that solar azimuth angles are corrected into the right range."""
        from satpy.modifiers.angles import _get_sun_azimuth_ndarray

        lats = np.array([-80, 40, 0, 40, 80], dtype=dtype)
        lons = np.array([-80, 40, 0, 40, 80], dtype=dtype)

        date = dt.datetime(2022, 1, 5, 12, 50, 0)

        azi = _get_sun_azimuth_ndarray(lats, lons, date)

        assert np.all(azi > 0)
        assert azi.dtype == dtype


def _terminator_area_def():
    """Get an area crossing the terminator at the start time of the terminator test data."""
    return AreaDefinition(
        "terminator", "", "",
        {"proj": "longlat", "datum": "WGS84"},
        6, 10,
        (-6.0, -10.0, 6.0, 10.0),
    )


def _scanline_acq_times(start_time=dt.datetime(2020, 1, 1, 18, 0, 0), num_lines=10, scan_minutes=10):
    """Get one acquisition time per scanline, the first one being the start time."""
    line_offsets = np.linspace(0, scan_minutes * 60 * 1000, num_lines).astype("timedelta64[ms]")
    return (np.datetime64(start_time) + line_offsets).astype("datetime64[ns]")


def _get_terminator_test_data(dtype=np.float64):
    """Get test data near the terminator, without any observation time besides the start time."""
    data = _get_angle_test_data(area_def=_terminator_area_def(), chunks=(4, 3), shape=(10, 6), dims=("y", "x"))
    data = data.astype(dtype)
    data.attrs["start_time"] = dt.datetime(2020, 1, 1, 18, 0, 0)
    return data


def _get_terminator_lonlats(dtype=np.float64):
    lons, lats = _terminator_area_def().get_lonlats()
    return lons.astype(dtype), lats.astype(dtype)


def _pixel_acq_times():
    """Get one acquisition time per pixel, varying along both dimensions."""
    column_offsets = (np.arange(6) * 500).astype("timedelta64[ms]")
    return _scanline_acq_times()[:, np.newaxis] + column_offsets[np.newaxis, :]


class TestSunAnglesFromObservationTime:
    """Test that sun angles are computed from the ``acq_time`` coordinate when there is one."""

    def test_cos_sza_uses_scanline_acq_time(self):
        """Test that each row gets the cosine of the sun zenith angle of its own acquisition time."""
        from pyorbital.astronomy import cos_zen

        from satpy.modifiers.angles import get_cos_sza

        acq_time = _scanline_acq_times()
        data = _get_terminator_test_data().assign_coords(acq_time=("y", acq_time))
        lons, lats = _get_terminator_lonlats()

        cos_sza = get_cos_sza(data).compute()

        expected = np.stack([cos_zen(acq_time[row], lons[row], lats[row]) for row in range(10)])
        np.testing.assert_allclose(cos_sza, expected, rtol=0, atol=1e-12)
        at_start_time = cos_zen(data.attrs["start_time"], lons, lats)
        np.testing.assert_allclose(cos_sza[0], at_start_time[0], rtol=0, atol=1e-12)
        sunz_diff = np.rad2deg(np.arccos(cos_sza.values) - np.arccos(at_start_time))
        # the sun moves at most 0.25 degrees per minute, the last row is observed 10 minutes after the first one
        assert np.all((abs(sunz_diff[-1]) > 2.0) & (abs(sunz_diff[-1]) <= 2.5))

    @pytest.mark.parametrize("time_as_dask", [False, True])
    def test_cos_sza_uses_pixel_acq_time(self, time_as_dask):
        """Test that each pixel gets the cosine of the sun zenith angle of its own acquisition time."""
        from pyorbital.astronomy import cos_zen

        from satpy.modifiers.angles import get_cos_sza
        from satpy.tests.utils import CustomScheduler

        acq_time = _pixel_acq_times()
        acq_time_coord = da.from_array(acq_time, chunks=(5, 6)) if time_as_dask else acq_time
        data = _get_terminator_test_data().assign_coords(acq_time=(("y", "x"), acq_time_coord))
        lons, lats = _get_terminator_lonlats()

        with dask.config.set(scheduler=CustomScheduler(max_computes=0)):
            cos_sza = get_cos_sza(data)

        assert isinstance(cos_sza.data, da.Array)
        assert cos_sza.chunks == data.chunks
        expected = np.array([cos_zen(pixel_time, lon, lat)
                             for pixel_time, lon, lat in zip(acq_time.ravel(), lons.ravel(), lats.ravel())])
        np.testing.assert_allclose(cos_sza.compute(), expected.reshape(lons.shape), rtol=0, atol=1e-12)

    @pytest.mark.parametrize("acq_time_func", [_scanline_acq_times, _pixel_acq_times])
    def test_cos_sza_missing_acq_time_falls_back_to_start_time(self, acq_time_func):
        """Test that pixels without acquisition time (NaT) get the angles of the start time."""
        from pyorbital.astronomy import cos_zen

        from satpy.modifiers.angles import get_cos_sza

        acq_time = acq_time_func()
        acq_time[3:5] = np.datetime64("NaT", "ns")
        acq_time[-1] = np.datetime64("NaT", "ns")
        data = _get_terminator_test_data()
        data = data.assign_coords(acq_time=(data.dims[:acq_time.ndim], acq_time))
        lons, lats = _get_terminator_lonlats()

        cos_sza = get_cos_sza(data).compute()

        at_start_time = cos_zen(data.attrs["start_time"], lons, lats)
        for row in [3, 4, 9]:
            np.testing.assert_array_equal(cos_sza[row], at_start_time[row])
        assert not np.isnan(cos_sza).any()
        valid_time = np.broadcast_to(acq_time.reshape((10, -1)), lons.shape)[8]
        np.testing.assert_allclose(cos_sza[8], cos_zen(valid_time, lons[8], lats[8]), rtol=0, atol=1e-12)

    @pytest.mark.parametrize("acq_time_func", [_scanline_acq_times, _pixel_acq_times])
    def test_get_angles_uses_acq_time(self, acq_time_func):
        """Test that the sun zenith and azimuth angles are those of the acquisition time."""
        from pyorbital.astronomy import cos_zen, get_alt_az

        from satpy.modifiers.angles import get_angles

        acq_time = acq_time_func()
        data = _get_terminator_test_data()
        data_with_time = data.assign_coords(acq_time=(data.dims[:acq_time.ndim], acq_time))
        lons, lats = _get_terminator_lonlats()
        pixel_times = np.broadcast_to(acq_time.reshape((10, -1)), lons.shape)

        sata, satz, suna, sunz = get_angles(data_with_time)

        assert suna.chunks == data.chunks
        assert sunz.chunks == data.chunks
        exp_sunz = np.rad2deg(np.arccos(cos_zen(pixel_times, lons, lats)))
        exp_suna = np.rad2deg(get_alt_az(pixel_times, lons, lats)[1]) % 360
        np.testing.assert_allclose(sunz.compute(), exp_sunz, rtol=0, atol=1e-10)
        np.testing.assert_allclose(suna.compute(), exp_suna, rtol=0, atol=1e-10)
        # the sensor angles do not depend on the acquisition time
        sata_no_time, satz_no_time, suna_no_time, sunz_no_time = get_angles(data)
        np.testing.assert_array_equal(sata.compute(), sata_no_time.compute())
        np.testing.assert_array_equal(satz.compute(), satz_no_time.compute())
        assert abs(sunz - sunz_no_time).max().compute() > 2.0
        assert abs(suna - suna_no_time).max().compute() > 0.1

    def test_cached_get_angles_uses_acq_time(self, tmp_path):
        """Test that sun angles are never taken from a cache filled with other observation times."""
        from satpy.modifiers.angles import get_angles

        data = _get_terminator_test_data()
        acq_time = _scanline_acq_times()
        scene1 = data.assign_coords(acq_time=("y", acq_time))
        scene2 = data.assign_coords(acq_time=("y", acq_time[::-1].copy()))

        with satpy.config.set(cache_lonlats=True, cache_sensor_angles=True, cache_dir=str(tmp_path)):
            res = [da.compute(*(angle.data for angle in get_angles(scene))) for scene in (scene1, data, scene2)]
            # lons, lats, sensor azimuth and sensor zenith are cached once for all the scenes
            assert len(glob(str(tmp_path / "*.zarr"))) == 4
        (sata1, satz1, suna1, sunz1), (_, _, suna, sunz), (sata2, satz2, suna2, sunz2) = res

        np.testing.assert_array_equal(sata1, sata2)
        np.testing.assert_array_equal(satz1, satz2)
        np.testing.assert_allclose(sunz1[0], sunz[0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(sunz2[-1], sunz[-1], rtol=0, atol=1e-10)
        np.testing.assert_allclose(suna1[0], suna[0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(suna2[-1], suna[-1], rtol=0, atol=1e-10)
        assert np.all(abs(sunz1[-1] - sunz[-1]) > 2.0)
        assert np.all(abs(sunz2[0] - sunz[0]) > 2.0)
        assert np.all(abs(sunz1 - sunz2)[[0, -1]] > 2.0)
        assert np.all(abs(suna1 - suna2)[[0, -1]] > 0.1)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("acq_time_shape", [(10,), (10, 6)])
    def test_constant_acq_time_equal_to_start_time_changes_nothing(self, acq_time_shape, dtype):
        """Test that an acquisition time equal to the start time gives the angles of the start time."""
        from satpy.modifiers.angles import get_angles, get_cos_sza

        data = _get_terminator_test_data(dtype)
        acq_time = np.full(acq_time_shape, np.datetime64(data.attrs["start_time"]), dtype="datetime64[ns]")
        data_with_time = data.assign_coords(acq_time=(data.dims[:acq_time.ndim], acq_time))

        cos_sza = get_cos_sza(data_with_time)
        angles = get_angles(data_with_time)

        assert cos_sza.dtype == dtype
        np.testing.assert_array_equal(cos_sza.compute(), get_cos_sza(data).compute())
        for angle, angle_no_time in zip(angles, get_angles(data)):
            assert angle.dtype == angle_no_time.dtype
            np.testing.assert_array_equal(angle.compute(), angle_no_time.compute())

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_without_acq_time_start_time_is_used(self, dtype):
        """Test that the sun angles are those of the start time, as a scalar, without acquisition time."""
        from pyorbital.astronomy import cos_zen, get_alt_az

        from satpy.modifiers.angles import get_angles, get_cos_sza

        data = _get_terminator_test_data(dtype)
        start_time = data.attrs["start_time"]
        lons, lats = _get_terminator_lonlats()

        with mock.patch("satpy.modifiers.angles.pyob_cos_zen", wraps=cos_zen) as pyob_cos_zen, \
                mock.patch("satpy.modifiers.angles.get_alt_az", wraps=get_alt_az) as pyob_get_alt_az:
            cos_sza = get_cos_sza(data).compute()
            _, _, suna, sunz = da.compute(*get_angles(data))

        assert all(call.args[0] is start_time for call in pyob_cos_zen.call_args_list + pyob_get_alt_az.call_args_list)
        assert cos_sza.dtype == dtype
        np.testing.assert_array_equal(cos_sza, cos_zen(start_time, lons.astype(dtype), lats.astype(dtype)))
        np.testing.assert_array_equal(sunz, np.rad2deg(np.arccos(cos_zen(start_time, lons, lats))))
        np.testing.assert_array_equal(suna, np.rad2deg(get_alt_az(start_time, lons, lats)[1]) % 360)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_cos_sza_dtype_with_acq_time(self, dtype):
        """Test that the acquisition time does not change the data type of the result."""
        from satpy.modifiers.angles import get_cos_sza

        data = _get_terminator_test_data(dtype).assign_coords(acq_time=("y", _scanline_acq_times()))

        cos_sza = get_cos_sza(data)

        assert cos_sza.dtype == dtype
        assert cos_sza.compute().dtype == dtype

    @pytest.mark.parametrize(
        "acq_time",
        [
            ("y", np.arange(10.0)),
            ("x", _scanline_acq_times(num_lines=6)),
            (("x", "y"), _pixel_acq_times().T),
            ((), _scanline_acq_times()[-1]),
        ],
        ids=["not_a_time", "along_x", "transposed", "scalar"],
    )
    def test_unsupported_acq_time_is_ignored(self, acq_time):
        """Test that the start time is used when the acquisition time is not in a supported form."""
        from satpy.modifiers.angles import get_angles, get_cos_sza

        data = _get_terminator_test_data()
        data_with_time = data.assign_coords(acq_time=acq_time)

        cos_sza = get_cos_sza(data_with_time)
        angles = get_angles(data_with_time)

        np.testing.assert_array_equal(cos_sza.compute(), get_cos_sza(data).compute())
        for angle, angle_no_time in zip(angles, get_angles(data)):
            np.testing.assert_array_equal(angle.compute(), angle_no_time.compute())

    def test_scanline_acq_time_of_multiband_data(self):
        """Test that the scanline acquisition time of data with a bands dimension is used."""
        from satpy.modifiers.angles import get_cos_sza

        acq_time = _scanline_acq_times()
        data = _get_terminator_test_data().assign_coords(acq_time=("y", acq_time))
        rgb = xr.concat([data, data, data], dim="bands").transpose("bands", "y", "x")
        rgb.attrs = data.attrs

        cos_sza = get_cos_sza(rgb)

        assert cos_sza.chunks == data.chunks
        np.testing.assert_array_equal(cos_sza.compute(), get_cos_sza(data).compute())
