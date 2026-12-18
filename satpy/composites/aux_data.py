
"""Compositors using auxiliary data."""

from __future__ import annotations

import errno
import logging
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import xarray as xr

import satpy
from satpy.aux_download import DataDownloadMixin

from .core import GenericCompositor

LOG = logging.getLogger(__name__)


class StaticImageCompositor(GenericCompositor, DataDownloadMixin):
    """A compositor that loads a static image from disk.

    Environment variables in the filename are automatically expanded.

    """

    def __init__(self, name, filename=None, url=None, known_hash=None, area=None, resampler="nearest",  # noqa: D417
                 **kwargs):
        """Collect custom configuration values.

        Args:
            filename (str): Name to use when storing and referring to the file
                in the ``data_dir`` cache. If ``url`` is provided (preferred),
                then this is used as the filename in the cache and will be
                appended to ``<data_dir>/composites/<class_name>/``. If
                ``url`` is provided and ``filename`` is not then the
                ``filename`` will be guessed from the ``url``.
                If ``url`` is not provided, then it is assumed ``filename``
                refers to a local file. If the ``filename`` does not come with
                an absolute path, ``data_dir`` will be used as the directory path.
                Environment variables are expanded.
            url (str): URL to remote file. When the composite is created the
                file will be downloaded and cached in Satpy's ``data_dir``.
                Environment variables are expanded.
            known_hash (str or None): Hash of the remote file used to verify
                a successful download. If not provided then the download will
                not be verified. See :func:`satpy.aux_download.register_file`
                for more information.
            area (str): Name of area definition for the image.  Optional
                for images with built-in area definitions (geotiff).
            resampler (str): Resampler for projecting the image to a scene's destination grid.

        Use cases:
            1. url + no filename:
               Satpy determines the filename based on the filename in the URL,
               then downloads the URL, and saves it to <data_dir>/<filename>.
               If the file already exists and known_hash is also provided, then the pooch
               library compares the hash of the file to the known_hash. If it does not
               match, then the URL is re-downloaded. If it matches then no download.
            2. url + relative filename:
               Same as case 1 but filename is already provided so download goes to
               <data_dir>/<filename>. Same hashing behavior. This does not check for an
               absolute path.
            3. No url + absolute filename:
               No download, filename is passed directly to generic_image reader. No hashing
               is done.
            4. No url + relative filename:
               Check if <data_dir>/<filename> exists. If it does then make filename an
               absolute path. If it doesn't, then keep it as is and let the exception at
               the bottom of the method get raised.
        """
        filename, url = self._get_cache_filename_and_url(filename, url)
        self._cache_filename = filename
        self._url = url
        self._known_hash = known_hash
        self._resampler = resampler
        self.area = None
        if area is not None:
            from satpy.area import get_area_def
            self.area = get_area_def(area)

        super(StaticImageCompositor, self).__init__(name, **kwargs)
        cache_keys = self.register_data_files([])
        self._cache_key = cache_keys[0]

    @staticmethod
    def _check_relative_filename(filename):
        data_dir = satpy.config.get("data_dir")
        path = os.path.join(data_dir, filename)

        return path if os.path.exists(path) else filename

    def _get_cache_filename_and_url(self, filename, url):
        filename = self._check_filename(filename, url)
        url, filename = self._check_url(url, filename)

        return filename, url

    def _check_filename(self, filename, url):
        if filename:
            filename = os.path.expanduser(os.path.expandvars(filename))
            if not os.path.isabs(filename) and not url:
                filename = self._check_relative_filename(filename)
        return filename

    def _check_url(self, url, filename):
        if url:
            url = os.path.expandvars(url)
            if not filename:
                filename = os.path.basename(url)
        elif not filename or not os.path.isabs(filename):
            raise ValueError("StaticImageCompositor needs a remote 'url', "
                             "or absolute path to 'filename', "
                             "or an existing 'filename' relative to Satpy's 'data_dir'.")
        return url, filename

    def register_data_files(self, data_files):
        """Tell Satpy about files we may want to download."""
        if os.path.isabs(self._cache_filename):
            return [None]
        return super().register_data_files([{
            "url": self._url,
            "known_hash": self._known_hash,
            "filename": self._cache_filename,
        }])

    def _retrieve_data_file(self):
        from satpy.aux_download import retrieve
        if os.path.isabs(self._cache_filename):
            return self._cache_filename
        return retrieve(self._cache_key)

    def __call__(self, *args, destination_area=None, **kwargs):
        """Load the static image, using the projected cache when a destination is provided."""
        if destination_area is None:
            return self._load_image(self._retrieve_data_file())

        local_file = None
        # A verified remote hash lets us check the cache before retrieving the source.
        if os.path.isabs(self._cache_filename) or not self._known_hash:
            local_file = self._retrieve_data_file()
        store = self._projected_store(destination_area, local_file)
        if not store.exists():
            if local_file is None:
                local_file = self._retrieve_data_file()
            img = self._load_image(local_file)
            if img.attrs["area"] == destination_area:
                from satpy.coords import add_crs_xy_coords

                img.attrs["area"] = destination_area
                return add_crs_xy_coords(img, destination_area)
            self._write_projected_store(store, img, destination_area)
        return self._open_projected_store(store, destination_area)

    def _projected_store(self, destination_area, local_file):
        from satpy.resample.base import _hash_dict

        source = {"url": self._url, "hash": self._known_hash}
        if local_file is not None:
            stat = os.stat(local_file)
            source.update(path=os.path.realpath(local_file), size=stat.st_size, mtime=stat.st_mtime_ns)
        key = _hash_dict({
            "version": 1,
            "source": source,
            "source_area": self.area.update_hash().hexdigest() if self.area is not None else None,
            "resampler": self._resampler,
        }, destination_area.update_hash()).hexdigest()
        return Path(satpy.config.get("cache_dir")) / "static_images" / f"{key}.zarr"

    def _write_projected_store(self, store, img, destination_area):
        from satpy.resample.base import resample_dataset

        projected_image = resample_dataset(img, destination_area, resampler=self._resampler)
        cache_image = self._prepare_image_for_cache(projected_image)
        try:
            write_zarr_store_atomically(store, cache_image)
        except Exception as exc:
            raise RuntimeError(
                f"Could not write static image Zarr cache at {store} for destination area "
                f"{destination_area.area_id!r} with resampler {self._resampler!r}: {exc}"
            ) from exc

    def _prepare_image_for_cache(self, projected_image):
        """Keep metadata shared across recipes and restore grid information when reading."""
        from satpy.cf.attrs import encode_attrs_to_cf

        image = projected_image.drop_vars("crs", errors="ignore").drop_encoding()
        excluded_keys = set(self.attrs) | {"area", "_satpy_id", "_satpy_id_keys"}
        image.attrs = encode_attrs_to_cf({
            key: value for key, value in image.attrs.items() if key not in excluded_keys
        })
        return image

    def _open_projected_store(self, store, destination_area):
        from satpy.coords import add_crs_xy_coords

        try:
            img = xr.open_zarr(store, mask_and_scale=False)["image"]
            for key in ("start_time", "end_time"):
                if key in img.attrs:
                    img.attrs[key] = datetime.fromisoformat(img.attrs[key])
        except Exception as exc:
            raise RuntimeError(f"Could not open static image Zarr cache at {store}: {exc}") from exc
        img.attrs.update(self.attrs, area=destination_area, sensor=None)
        img.attrs.pop("modifiers", None)
        img.attrs.pop("calibration", None)
        return add_crs_xy_coords(img, destination_area)

    def _load_image(self, local_file):
        from satpy import Scene
        scn = Scene(reader="generic_image", filenames=[local_file])
        scn.load(["image"])
        img = scn["image"]
        # use compositor parameters as extra metadata
        # most important: set 'name' of the image
        img.attrs.update(self.attrs)
        # Check for proper area definition.  Non-georeferenced images
        # do not have `area` in the attributes
        if "area" not in img.attrs:
            if self.area is None:
                raise AttributeError("Area definition needs to be configured")
            img.attrs["area"] = self.area
        img.attrs["sensor"] = None
        img.attrs["mode"] = "".join(img.bands.data)
        img.attrs.pop("modifiers", None)
        img.attrs.pop("calibration", None)

        return img


def write_zarr_store_atomically(store, image):
    """Write beside the destination so readers only see a complete store."""
    store.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=store.parent) as tmp_dir:
        temporary_store = Path(tmp_dir) / store.name
        image.chunk("auto").to_dataset(name="image").to_zarr(temporary_store, zarr_format=2)
        _publish_zarr_store(temporary_store, store)


def _publish_zarr_store(temporary_store, store):
    """Keep the first complete store when concurrent writers target the same path."""
    try:
        temporary_store.rename(store)
    except OSError as exc:
        another_writer_published = exc.errno in (errno.EEXIST, errno.ENOTEMPTY) and store.is_dir()
        if not another_writer_published:
            raise
