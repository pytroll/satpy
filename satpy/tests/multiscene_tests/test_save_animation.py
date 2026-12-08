
"""Unit tests for saving animations using Multiscene."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path

import datetime as dt
import os
from contextlib import nullcontext
from unittest import mock

import pytest

from satpy.tests.multiscene_tests.test_utils import (
    _create_test_area,
    _create_test_dataset,
    _create_test_scenes,
    _fake_get_enhanced_image,
)

DATASETS = ["ds1", "ds2", "ds3"]
MP4_TEMPLATE = "test_save_mp4_{name}_{start_time:%Y%m%d_%H}_{end_time:%Y%m%d_%H}.mp4"
EXPECTED_MP4_FILENAMES = [
    "test_save_mp4_ds1_20180101_00_20180102_12.mp4",
    "test_save_mp4_ds2_20180101_00_20180102_12.mp4",
    "test_save_mp4_ds3_20180102_00_20180102_12.mp4",
]
_UNPATCHED = object()


@pytest.fixture
def multi_scene():
    """Create a MultiScene of two timed scenes where only the second one has the "ds3" dataset."""
    from satpy import MultiScene
    scenes = _create_test_scenes(area=_create_test_area())
    scenes[1]["ds3"] = _create_test_dataset("ds3")
    for ds_id in DATASETS:
        scenes[1][ds_id].attrs["start_time"] = dt.datetime(2018, 1, 2)
        scenes[1][ds_id].attrs["end_time"] = dt.datetime(2018, 1, 2, 12)
        if ds_id == "ds3":
            continue
        scenes[0][ds_id].attrs["start_time"] = dt.datetime(2018, 1, 1)
        scenes[0][ds_id].attrs["end_time"] = dt.datetime(2018, 1, 1, 12)
    return MultiScene(scenes)


def _fake_client(compute_results=False):
    """Create a fake dask distributed client."""
    client = mock.MagicMock()
    if compute_results:
        client.compute.side_effect = lambda x: tuple(v.compute() for v in x)
    else:
        client.compute.side_effect = tuple
    client.gather.side_effect = lambda x: x
    return client


def _save_animation(mscn, filename, **kwargs):
    """Save an animation with a mocked writer and return the number of frames and the filenames."""
    writer_mock = mock.MagicMock()
    with mock.patch("satpy.multiscene._multiscene.imageio.get_writer", return_value=writer_mock) as get_writer:
        mscn.save_animation(filename, **kwargs)
    filenames = [os.path.basename(args[0][0]) for args in get_writer.call_args_list]
    return writer_mock.append_data.call_count, filenames


def _save_datasets(mscn, base_dir, return_value, **kwargs):
    """Save datasets with a mocked Scene.save_datasets and return the mock."""
    with mock.patch("satpy.multiscene._multiscene.Scene.save_datasets", return_value=return_value) as save_datasets:
        # force order of datasets by specifying them
        mscn.save_datasets(base_dir=base_dir, datasets=DATASETS, **kwargs)
    return save_datasets


@mock.patch("satpy.enhancements.enhancer.get_enhanced_image", _fake_get_enhanced_image)
class TestMultiSceneSave:
    """Test saving a MultiScene to various formats."""

    @pytest.mark.parametrize(
        ("pass_client", "get_client"),
        [
            pytest.param(True, _UNPATCHED, id="client_given"),
            pytest.param(False, mock.Mock(side_effect=ValueError("No client")), id="no_client_found"),
            pytest.param(False, None, id="distributed_not_installed"),
        ],
    )
    def test_save_mp4(self, multi_scene, tmp_path, pass_client, get_client):
        """Save a series of fake scenes to an mp4 video with and without a distributed client."""
        kwargs = {"client": _fake_client(compute_results=True)} if pass_client else {}
        patch_get_client = (nullcontext() if get_client is _UNPATCHED
                            else mock.patch("satpy.multiscene._multiscene.get_client", get_client))
        with patch_get_client:
            # force order of datasets by specifying them
            num_frames, filenames = _save_animation(multi_scene, os.path.join(tmp_path, MP4_TEMPLATE),
                                                    datasets=DATASETS, **kwargs)

        # 2 saves for the first scene + 1 black frame
        # 3 for the second scene
        assert num_frames == 3 + 3
        assert filenames == EXPECTED_MP4_FILENAMES

    def test_save_datasets_simple(self, multi_scene, tmp_path):
        """Save a series of fake scenes to an PNG images."""
        save_datasets = _save_datasets(multi_scene, tmp_path, [True], client=False, writer="simple_image")
        # 2 for each scene
        assert save_datasets.call_count == 2

    def test_save_datasets_distributed_delayed(self, multi_scene, tmp_path):
        """Test distributed save for writers returning delayed obejcts e.g. simple_image."""
        from dask.delayed import Delayed

        future_mock = mock.MagicMock()
        future_mock.__class__ = Delayed
        save_datasets = _save_datasets(multi_scene, tmp_path, [future_mock],
                                       client=_fake_client(), writer="simple_image")
        # 2 for each scene
        assert save_datasets.call_count == 2

    def test_save_datasets_distributed_source_target(self, multi_scene, tmp_path):
        """Test distributed save for writers returning sources and targets e.g. geotiff writer."""
        import dask.array as da

        source_mock = mock.MagicMock()
        source_mock.__class__ = da.Array
        with pytest.raises(NotImplementedError):
            _save_datasets(multi_scene, tmp_path, ([source_mock], [mock.MagicMock()]),
                           client=_fake_client(), writer="geotiff")

    def test_crop(self):
        """Test the crop method."""
        import numpy as np
        from pyresample.geometry import AreaDefinition
        from xarray import DataArray

        from satpy import MultiScene, Scene
        scene1 = Scene()
        area_extent = (-5570248.477339745, -5561247.267842293, 5567248.074173927,
                       5570248.477339745)
        proj_dict = {"a": 6378169.0, "b": 6356583.8, "h": 35785831.0,
                     "lon_0": 0.0, "proj": "geos", "units": "m"}
        x_size = 3712
        y_size = 3712
        area_def = AreaDefinition(
            "test", "test", "test",
            proj_dict,
            x_size,
            y_size,
            area_extent,
        )
        area_def2 = AreaDefinition(
            "test2", "test2", "test2", proj_dict,
            x_size // 2,
            y_size // 2,
            area_extent,
        )
        scene1["1"] = DataArray(np.zeros((y_size, x_size)))
        scene1["2"] = DataArray(np.zeros((y_size, x_size)), dims=("y", "x"))
        scene1["3"] = DataArray(np.zeros((y_size, x_size)), dims=("y", "x"),
                                attrs={"area": area_def})
        scene1["4"] = DataArray(np.zeros((y_size // 2, x_size // 2)), dims=("y", "x"),
                                attrs={"area": area_def2})
        mscn = MultiScene([scene1])

        # by lon/lat bbox
        new_mscn = mscn.crop(ll_bbox=(-20., -5., 0, 0))
        new_scn1 = list(new_mscn.scenes)[0]
        assert "1" in new_scn1
        assert "2" in new_scn1
        assert "3" in new_scn1
        assert new_scn1["1"].shape == (y_size, x_size)
        assert new_scn1["2"].shape == (y_size, x_size)
        assert new_scn1["3"].shape == (184, 714)
        assert new_scn1["4"].shape == (92, 357)



@mock.patch("satpy.enhancements.enhancer.get_enhanced_image", side_effect=_fake_get_enhanced_image)
def test_save_mp4_without_client(get_enhanced_image, multi_scene, tmp_path):
    """Save a series of fake scenes to an mp4 video without a distributed client."""
    filename = os.path.join(tmp_path, MP4_TEMPLATE)
    # force order of datasets by specifying them
    num_frames, filenames = _save_animation(multi_scene, filename, datasets=DATASETS, client=False)
    # 2 saves for the first scene + 1 black frame
    # 3 for the second scene
    assert num_frames == 3 + 3
    assert filenames == EXPECTED_MP4_FILENAMES

    # make sure that not specifying datasets still saves all of them
    num_frames, filenames = _save_animation(multi_scene, filename, client=False)
    # the 'ds3' dataset isn't known to the first scene so it doesn't get saved
    # 2 for first scene, 2 for second scene
    assert num_frames == 2 + 2
    assert sorted(filenames) == EXPECTED_MP4_FILENAMES[:2]

    # test decorating and enhancing
    filename = os.path.join(tmp_path, "test-{name}_{start_time:%Y%m%d_%H}_{end_time:%Y%m%d_%H}-rich.mp4")
    enh_args = {"decorate": {"decorate": [{"text": {"txt": "Test {start_time:%Y-%m-%d %H:%M} - "
                                                           "{end_time:%Y-%m-%d %H:%M}"}}]}}
    num_frames, _ = _save_animation(multi_scene, filename, client=False, enh_args=enh_args)
    assert num_frames == 2 + 2
    assert "2018-01-02" in get_enhanced_image.call_args_list[-1][1]["decorate"]["decorate"][0]["text"]["txt"]
