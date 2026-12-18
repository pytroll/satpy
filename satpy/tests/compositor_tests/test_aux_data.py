"""Tests for compositors using auxiliary data."""

import errno
import os
import sys
from pathlib import Path
from unittest import mock

import dask.array as da
import numpy as np
import pytest
import rasterio
import xarray as xr
from pyresample.geometry import AreaDefinition

import satpy
from satpy.composites.aux_data import write_zarr_store_atomically

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - monkeypatch
# - tmp_path

if sys.platform.startswith("win"):
    IMAGE_FILENAME = r"C:\foo.tif"
    PATH_TO_IMAGE = r"C:\path\to\image"
else:
    IMAGE_FILENAME = "/foo.tif"
    PATH_TO_IMAGE = "/path/to/image"


class TestStaticImageCompositor:
    """Test case for the static compositor."""

    @mock.patch("satpy.area.get_area_def")
    def test_init(self, get_area_def):
        """Test the initializiation of static compositor."""
        from satpy.composites.aux_data import StaticImageCompositor

        # No filename given raises ValueError
        with pytest.raises(ValueError, match="StaticImageCompositor needs a .*"):
            StaticImageCompositor("name")

        # No area defined
        comp = StaticImageCompositor("name", filename=IMAGE_FILENAME)
        assert comp._cache_filename == IMAGE_FILENAME
        assert comp.area is None

        # Area defined
        get_area_def.return_value = "bar"
        comp = StaticImageCompositor("name", filename=IMAGE_FILENAME, area="euro4")
        assert comp._cache_filename == IMAGE_FILENAME
        assert comp.area == "bar"
        get_area_def.assert_called_once_with("euro4")

    @mock.patch("satpy.aux_download.retrieve")
    @mock.patch("satpy.aux_download.register_file")
    @mock.patch("satpy.Scene")
    def test_call(self, Scene, register, retrieve):  # noqa
        """Test the static compositing."""
        from satpy.composites.aux_data import StaticImageCompositor

        satpy.config.set(data_dir=PATH_TO_IMAGE)
        remote_tif = "http://example.com/foo.tif"

        class MockScene(dict):
            def load(self, arg):
                pass

        img = mock.MagicMock()
        img.attrs = {}
        scn = MockScene()
        scn["image"] = img
        Scene.return_value = scn
        # absolute path to local file
        comp = StaticImageCompositor("name", filename=IMAGE_FILENAME, area="euro4")
        res = comp()
        Scene.assert_called_once_with(reader="generic_image", filenames=[IMAGE_FILENAME])
        register.assert_not_called()
        retrieve.assert_not_called()
        assert res.attrs["sensor"] is None
        assert "modifiers" not in res.attrs
        assert "calibration" not in res.attrs

        # remote file with local cached version
        Scene.reset_mock()
        register.return_value = os.path.join("data_dir", "foo.tif")
        retrieve.return_value = os.path.join("data_dir", "foo.tif")
        comp = StaticImageCompositor("name", url=remote_tif, area="euro4")
        res = comp()
        Scene.assert_called_once_with(reader="generic_image", filenames=[os.path.join("data_dir", "foo.tif")])
        assert res.attrs["sensor"] is None
        assert "modifiers" not in res.attrs
        assert "calibration" not in res.attrs

        # Non-georeferenced image, no area given
        img.attrs.pop("area")
        comp = StaticImageCompositor("name", filename=IMAGE_FILENAME)
        with pytest.raises(AttributeError):
            comp()

        # Non-georeferenced image, area given
        comp = StaticImageCompositor("name", filename=IMAGE_FILENAME, area="euro4")
        res = comp()
        assert res.attrs["area"].area_id == "euro4"

        # Filename contains environment variable
        os.environ["TEST_IMAGE_PATH"] = PATH_TO_IMAGE
        comp = StaticImageCompositor("name", filename=os.path.join("${TEST_IMAGE_PATH}", "foo.tif"), area="euro4")
        assert comp._cache_filename == os.path.join(PATH_TO_IMAGE, "foo.tif")

        # URL and filename without absolute path
        comp = StaticImageCompositor("name", url=remote_tif, filename="bar.tif")
        assert comp._url == remote_tif
        assert comp._cache_filename == "bar.tif"

        # No URL, filename without absolute path, use default data_dir from config
        with mock.patch("os.path.exists") as exists:
            exists.return_value = True
            comp = StaticImageCompositor("name", filename="foo.tif")
            assert comp._url is None
            assert comp._cache_filename == os.path.join(PATH_TO_IMAGE, "foo.tif")


@pytest.fixture
def static_image_scene(tmp_path):
    """Configure a composite using a local static GeoTIFF and a satellite band."""
    source = AreaDefinition("source", "source", "", "EPSG:4326", 6, 6, (0, 0, 6, 6))
    destination_slice = (slice(1, 5), slice(1, 5))
    image_path = tmp_path / "20260101_0000mask.tif"
    mask = _write_static_mask(image_path, source)
    _write_static_composite_recipes(tmp_path, image_path)

    scene = satpy.Scene()
    scene["band"] = xr.DataArray(
        da.arange(source.size, chunks=12, dtype=np.float32).reshape((1, *source.shape)),
        dims=("bands", "y", "x"),
        coords={"bands": ["L"]},
        attrs={"area": source, "sensor": "test_static"},
    )
    with satpy.config.set(config_path=[str(tmp_path)], cache_dir=str(tmp_path / "cache")):
        yield scene, source[destination_slice], mask[destination_slice]


def _write_static_mask(image_path, area):
    mask = np.arange(area.size, dtype=np.uint8).reshape(area.shape)
    mask[2, 2] = 255
    _write_static_image(image_path, area, mask[None])
    return mask


def _write_static_image(image_path, area, data):
    with rasterio.open(
        image_path,
        "w",
        driver="GTiff",
        dtype="uint8",
        height=area.height,
        width=area.width,
        count=data.shape[0],
        nodata=255,
        crs=area.crs,
        transform=rasterio.transform.from_bounds(*area.area_extent, area.width, area.height),
    ) as image:
        image.write(data)


def _write_static_composite_recipes(config_path, image_path):
    composites_dir = config_path / "composites"
    composites_dir.mkdir()
    (composites_dir / "test_static.yaml").write_text(
        f"""sensor_name: test_static
composites:
  mask:
    compositor: !!python/name:satpy.composites.aux_data.StaticImageCompositor
    filename: "{image_path.as_posix()}"
  mask_override:
    compositor: !!python/name:satpy.composites.aux_data.StaticImageCompositor
    filename: "{image_path.as_posix()}"
    resampler: kd_tree
  result:
    compositor: !!python/name:satpy.composites.core.GenericCompositor
    prerequisites: [band, mask]
""",
        encoding="utf-8",
    )


class TestStaticImageCache:
    """Tests for caching static images on destination grids."""

    @pytest.mark.parametrize("request_order", ["deferred", "after_resampling"])
    def test_static_image_projected_during_scene_resample(
        self, static_image_scene, monkeypatch, tmp_path, request_order
    ):
        """Generate with one resample and lazily reuse a projected static image."""
        from satpy.composites.aux_data import StaticImageCompositor

        scene, destination, expected_mask = static_image_scene
        if request_order == "deferred":
            scene.load(["result"], generate=False)

        projected = scene.resample(destination, resampler="nearest", unload=False)
        if request_order == "after_resampling":
            projected.load(["result"], unload=False)
        assert projected["result"].attrs["area"] == destination
        mask = projected["mask"]
        assert isinstance(mask.data, da.Array)
        assert mask.dtype == np.uint8
        assert mask.attrs["_FillValue"] == 255
        np.testing.assert_array_equal(mask.squeeze().compute(), expected_mask)
        assert len(list((tmp_path / "cache" / "static_images").glob("*.zarr"))) == 1

        load_source = mock.Mock(side_effect=AssertionError("The projected cache should supply the static image"))
        monkeypatch.setattr(StaticImageCompositor, "_load_image", load_source)
        fresh_scene = satpy.Scene()
        fresh_scene["band"] = scene["band"]
        fresh_scene.load(["result"], generate=False)
        cached = fresh_scene.resample(destination, unload=False)
        xr.testing.assert_identical(cached["mask"], mask)
        load_source.assert_not_called()

    def test_resample_preserves_edits_to_loaded_static_image(self, static_image_scene, monkeypatch, tmp_path):
        """Resample the edited layer without reopening the static image."""
        from satpy.composites.aux_data import StaticImageCompositor

        scene, destination, expected_mask = static_image_scene
        scene.load(["mask"])
        mask = scene["mask"]
        scene["mask"] = mask.copy(data=da.where(mask.data == 7, np.uint8(200), mask.data))
        scene.load(["result"], generate=False)
        load_source = mock.Mock(side_effect=AssertionError("The static image is already loaded"))
        monkeypatch.setattr(StaticImageCompositor, "_load_image", load_source)

        projected = scene.resample(destination, resampler="nearest", unload=False)

        assert projected["result"].attrs["area"] == destination
        expected = np.where(expected_mask == 7, 200, expected_mask)
        np.testing.assert_array_equal(projected["mask"].squeeze().compute(), expected)
        assert not (tmp_path / "cache" / "static_images").exists()
        load_source.assert_not_called()

    def test_static_image_cache_distinguishes_grid_and_resampler(self, static_image_scene, monkeypatch, tmp_path):
        """Use the YAML resampler and distinguish grids with the same CRS and shape."""
        from satpy.resample import base

        scene, destination, _ = static_image_scene
        alternate_grid = scene["band"].attrs["area"][:4, :4]
        resample = mock.Mock(wraps=base.resample_dataset)
        monkeypatch.setattr(base, "resample_dataset", resample)
        scene.load(["mask", "mask_override"], generate=False)
        scene.resample(destination)
        scene.resample(alternate_grid)

        static_calls = [call for call in resample.call_args_list if call.args[0].attrs["name"].startswith("mask")]
        assert [call.kwargs["resampler"] for call in static_calls].count("nearest") == 2
        assert [call.kwargs["resampler"] for call in static_calls].count("kd_tree") == 2
        assert len(list((tmp_path / "cache" / "static_images").glob("*.zarr"))) == 4


    def test_static_image_skips_cache_on_matching_grid(self, static_image_scene, monkeypatch, tmp_path):
        """Use the source image directly when its grid is the destination grid."""
        from satpy.resample import base

        scene, _, expected_mask = static_image_scene
        destination = scene["band"].attrs["area"]
        resample = mock.Mock(wraps=base.resample_dataset)
        monkeypatch.setattr(base, "resample_dataset", resample)
        scene.load(["result"], generate=False)
        projected = scene.resample(destination, unload=False)

        assert projected["result"].attrs["area"] == destination
        np.testing.assert_array_equal(projected["mask"].squeeze()[1:5, 1:5].compute(), expected_mask)
        assert [call.args[0].attrs["name"] for call in resample.call_args_list] == ["band"]
        assert not (tmp_path / "cache" / "static_images").exists()


    @pytest.mark.parametrize("operation", ["slice", "crop", "aggregate"])
    def test_static_image_loaded_after_grid_change(self, static_image_scene, operation):
        """Project a newly requested static image to the scene's updated grid."""
        scene, destination, _ = static_image_scene
        projected = scene.resample(destination)
        subset = (slice(1, 3), slice(1, 3))
        if operation == "slice":
            projected = projected[(slice(None),) + subset]
        elif operation == "crop":
            projected = projected.crop(area=destination[subset])
        else:
            projected = projected.aggregate(y=2, x=2)

        updated_area = projected["band"].attrs["area"]
        assert updated_area != destination
        projected.load(["result"], unload=False)

        assert projected["result"].attrs["area"] == updated_area
        assert projected["mask"].attrs["area"] == updated_area
        assert projected["mask"].shape[-2:] == updated_area.shape


    def test_static_image_cache_write_error(self, static_image_scene, monkeypatch, tmp_path):
        """Report a failed cache write with the grid, resampler, and underlying error."""
        scene, destination, _ = static_image_scene
        scene.load(["mask"], generate=False)
        error = OSError(errno.ENOSPC, "Disk full")
        monkeypatch.setattr(xr.Dataset, "to_zarr", mock.Mock(side_effect=error))

        with pytest.raises(RuntimeError, match="Could not write static image Zarr cache") as raised:
            scene.resample(destination)

        assert str(tmp_path / "cache" / "static_images") in str(raised.value)
        assert f"destination area {destination.area_id!r} with resampler 'nearest'" in str(raised.value)
        assert raised.value.__cause__ is error


    @pytest.mark.parametrize("error_number", [errno.ENOTEMPTY, errno.EACCES])
    def test_static_image_cache_publication_error(self, static_image_scene, monkeypatch, error_number):
        """Use the winning store for a rename collision and surface other rename failures."""
        scene, destination, _ = static_image_scene
        scene.load(["mask"], generate=False)
        rename = Path.rename
        error = OSError(error_number, "Simulated rename failure")

        def publish_then_fail(temporary_store, store):
            rename(temporary_store, store)
            raise error

        monkeypatch.setattr(Path, "rename", publish_then_fail)
        if error_number == errno.ENOTEMPTY:
            assert scene.resample(destination)["mask"].attrs["area"] == destination
        else:
            with pytest.raises(RuntimeError, match="Could not write static image Zarr cache") as raised:
                scene.resample(destination)
            assert raised.value.__cause__ is error


    def test_static_image_cache_open_error(self, static_image_scene, monkeypatch, tmp_path):
        """Report an unreadable store and keep it in place."""
        scene, destination, _ = static_image_scene
        scene.load(["mask"], generate=False)
        scene.resample(destination)
        store, = (tmp_path / "cache" / "static_images").glob("*.zarr")
        error = ValueError("Invalid Zarr metadata")
        monkeypatch.setattr(xr, "open_zarr", mock.Mock(side_effect=error))

        with pytest.raises(RuntimeError, match="Could not open static image Zarr cache") as raised:
            scene.resample(destination)

        assert str(store) in str(raised.value)
        assert raised.value.__cause__ is error
        assert store.is_dir()


class TestWriteZarrStoreAtomically:
    """Test atomic publication of Zarr stores."""

    @pytest.fixture
    def cache_image(self):
        """Provide a chunked image with coordinates and metadata."""
        return xr.DataArray(
            da.arange(12, chunks=4, dtype=np.float32).reshape((3, 4)),
            dims=("y", "x"),
            coords={"y": [2, 1, 0]},
            attrs={"units": "K"},
        )

    def test_publish_complete_image(self, tmp_path, cache_image):
        """Create missing directories and publish a readable image without temporary files."""
        store = tmp_path / "cache" / "image.zarr"

        write_zarr_store_atomically(store, cache_image)

        assert list(store.parent.iterdir()) == [store]
        with xr.open_zarr(store) as dataset:
            xr.testing.assert_identical(dataset, cache_image.to_dataset(name="image"))

    def test_failed_write_hides_and_removes_partial_data(self, tmp_path, cache_image, monkeypatch):
        """Keep incomplete data hidden during the write and remove it after failure."""
        store = tmp_path / "image.zarr"
        error = OSError(errno.ENOSPC, "Disk full")

        def write_partial_store(dataset, path, **kwargs):
            path.mkdir()
            (path / "partial").write_bytes(b"incomplete")
            assert not store.exists()
            raise error

        monkeypatch.setattr(xr.Dataset, "to_zarr", write_partial_store)
        with pytest.raises(OSError, match="Disk full") as raised:
            write_zarr_store_atomically(store, cache_image)

        assert raised.value is error
        assert not list(tmp_path.iterdir())

    def test_second_write_preserves_first_store(self, tmp_path, cache_image):
        """A second writer leaves the first writer's data intact and cleans up its own copy."""
        store = tmp_path / "image.zarr"
        write_zarr_store_atomically(store, cache_image)

        write_zarr_store_atomically(store, cache_image + 1)

        assert list(tmp_path.iterdir()) == [store]
        with xr.open_zarr(store) as dataset:
            xr.testing.assert_identical(dataset, cache_image.to_dataset(name="image"))


@pytest.fixture
def fci_scene(tmp_path, monkeypatch):
    """Read a small FCI file with both native resolutions centered on the subsatellite point."""
    from satpy.tests.reader_tests import test_fci_l1c_nc as fci

    for grid, size in (("1km", 12), ("2km", 6)):
        info = fci.GRID_TYPE_INFO_FOR_TEST_CONTENT[grid]
        monkeypatch.setitem(info, "nrows", size)
        monkeypatch.setitem(info, "ncols", size)
        monkeypatch.setitem(info, "add_offset", (size + 1) / 2 * info["scale_factor"])

    content = fci._get_test_content(fci.CHANS_FDHSI)
    filename = fci._write_test_file(content, tmp_path / fci.TEST_FILENAMES["fdhsi"][0])
    return satpy.Scene(filenames=[filename], reader="fci_l1c_nc")


@pytest.fixture
def local_geo_color_inputs(tmp_path, monkeypatch):
    """Supply both static layers locally and skip downloading Rayleigh coefficients."""
    from satpy.composites.aux_data import StaticImageCompositor

    area = AreaDefinition("source", "Static layers", "", "EPSG:4326", 12, 12, (-0.12, -0.12, 0.12, 0.12))
    pixels = np.arange(area.size, dtype=np.uint8).reshape(area.shape)
    _write_static_image(tmp_path / "land_water_mask.tif", area, (pixels[None] % 2) * 100)
    _write_static_image(tmp_path / "night_background.tif", area, np.stack([pixels, pixels // 2, pixels // 3]))

    def local_file(compositor):
        return tmp_path / f"{compositor.attrs['standard_name']}.tif"

    monkeypatch.setattr(StaticImageCompositor, "_retrieve_data_file", local_file)
    with satpy.config.set(cache_dir=str(tmp_path / "cache")), mock.patch("pyspectral.rayleigh.Rayleigh") as rayleigh:
        rayleigh.return_value.get_reflectance.return_value = np.float32(0)
        rayleigh.return_value.reduce_rayleigh_highzenith.return_value = np.float32(0)
        yield


@pytest.mark.usefixtures("local_geo_color_inputs")
@pytest.mark.filterwarnings("ignore:The 'reflectance' calibration for FCI:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:divide by zero encountered in scalar divide:RuntimeWarning:trollimage.xrimage")
def test_geo_color_with_single_resample_call(fci_scene):
    """Generate GeoColor on the destination grid without separately resampling its static layers."""
    destination = AreaDefinition("target", "GeoColor", "", "EPSG:4326", 4, 4, (-0.03, -0.03, 0.03, 0.03))
    fci_scene.load(["geo_color"], generate=False, pad_data=False)

    resampled_scene = fci_scene.resample(destination)

    assert "geo_color" in resampled_scene
    geo_color = resampled_scene["geo_color"]
    assert geo_color.attrs["area"] == destination
    assert geo_color.sizes == {"bands": 3, "y": 4, "x": 4}
    assert geo_color.bands.data.tolist() == ["R", "G", "B"]
    assert np.isfinite(geo_color.compute().data).all()
