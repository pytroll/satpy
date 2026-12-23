"""Generic PIL/Pillow image format writer."""
from __future__ import annotations

import logging
import typing

from satpy.writers.core.image import ImageWriter

if typing.TYPE_CHECKING:
    from os import PathLike
    from typing import Any

    import dask.array as da
    from dask.delayed import Delayed
    from trollimage.xrimage import XRImage

LOG = logging.getLogger(__name__)


class PillowWriter(ImageWriter):
    """Generic PIL image format writer."""

    def __init__(self, **kwargs):
        """Initialize image writer plugin."""
        ImageWriter.__init__(
            self,
            default_config_filename="writers/simple_image.yaml",
            **kwargs)

    def save_image(
        self,
        img: XRImage,
        filename: str | None = None,
        compute: bool = True,
        **kwargs,
    ) -> list[da.Array | Delayed] | tuple[list[da.Array], list[Any]] | list[str | PathLike | None]:
        """Save Image object to a given ``filename``.

        Args:
            img: Image object to save to disk.
            filename: Optionally specify the filename to save this
                dataset to. It may include string formatting
                patterns that will be filled in by dataset
                attributes.
            compute: If `True` (default), compute and save the dataset.
                If `False`, return the Dask work for later computation.
            **kwargs: Keyword arguments to pass to the images `save` method.

        Returns:
            If `compute` is `True`, a list containing the result of saving
            the image. If `False`, a list containing a Dask array or delayed
            object.

        """
        filename = filename or self.get_filename(**img.data.attrs)

        LOG.debug("Saving to image: %s", filename)
        res = img.save(filename, compute=compute, **kwargs)
        # old trollimage <1.27.0: res is None or Delayed
        # new trollimage: res is str | Path or dask Array
        return [res]
