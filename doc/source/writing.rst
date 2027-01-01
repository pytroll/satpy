=======
Writing
=======

Satpy makes it possible to save datasets in multiple formats, with *writers* designed to save in a given format.
For details on additional arguments and features available for a specific Writer see the table below.
Most use cases will want to save datasets using the
:meth:`~satpy.scene.Scene.save_datasets` method::

    >>> scn.save_datasets(writer="simple_image")

The ``writer`` parameter defaults to using the ``geotiff`` writer.
One common parameter across almost all Writers is ``filename`` and
``base_dir`` to help automate saving files with custom filenames::

    >>> scn.save_datasets(
    ...     filename="{name}_{start_time:%Y%m%d_%H%M%S}.tif",
    ...     base_dir="/tmp/my_ouput_dir")

.. versionchanged:: 0.10

    The `file_pattern` keyword argument was renamed to `filename` to match
    the `save_dataset` method"s keyword argument.

.. _writer_table:

.. list-table:: Satpy Writers
    :header-rows: 1

    * - Description
      - Writer name
      - Status
      - Examples
    * - GeoTIFF
      - :class:`geotiff <satpy.writers.geotiff.GeoTIFFWriter>`
      - Nominal
      -
    * - Simple Image (PNG, JPEG, etc)
      - :class:`simple_image <satpy.writers.simple_image.PillowWriter>`
      - Nominal
      -
    * - NinJo TIFF (using ``pyninjotiff`` package)
      - :class:`ninjotiff <satpy.writers.ninjotiff.NinjoTIFFWriter>`
      - Deprecated from NinJo 7 (use ninjogeotiff)
      -
    * - NetCDF (Standard CF)
      - :class:`cf <satpy.writers.cf_writer.CFWriter>`
      - Beta
      - :mod:`Usage example <satpy.writers.cf_writer>`
    * - AWIPS II Tiled NetCDF4
      - :class:`awips_tiled <satpy.writers.awips_tiled.AWIPSTiledWriter>`
      - Beta
      -
    * - GeoTIFF with NinJo tags (from NinJo 7)
      - :class:`ninjogeotiff <satpy.writers.ninjogeotiff.NinJoGeoTIFFWriter>`
      - Beta
      -

Available Writers
=================

To get a list of available writers use the `available_writers` function::

    >>> from satpy import available_writers
    >>> available_writers()


Colorizing and Palettizing using user-supplied colormaps
========================================================

.. note::

    In the future this functionality will be added to the ``Scene`` object.

It is possible to create single channel "composites" that are then colorized
using users' own colormaps.  The colormaps are Numpy arrays with shape
(num, 3), see the example below how to create the mapping file(s).

This example creates a 2-color colormap, and we interpolate the colors between
the defined temperature ranges.  Beyond those limits the image clipped to
the specified colors.

    >>> import numpy as np
    >>> from satpy.composites.core import SingleBandCompositor
    >>> from satpy.enhancements.colormap import colorize
    >>> from trollimage.xrimage import XRImage
    >>> arr = np.array([[0, 0, 0], [255, 255, 255]])
    >>> np.save("/tmp/binary_colormap.npy", arr)
    >>> compositor = SingleBandCompositor("test", standard_name="colorized_ir_clouds")
    >>> composite = compositor((local_scene[10.8], ))
    >>> img = XRImage(composite)
    >>> kwargs = {"palettes": [{"filename": "/tmp/binary_colormap.npy",
    ...           "min_value": 223.15, "max_value": 303.15}]}
    >>> colorize(img, **kwargs)
    >>> img.show()

Similarly it is possible to use discrete values without color interpolation
using `palettize()` instead of `colorize()`.

You can define several colormaps and ranges in the `palettes` list and they
are merged together.  See trollimage_ documentation for more information how
colormaps and color ranges are merged.

The above example can be used in enhancements YAML config like this:

.. code-block:: yaml

  hot_or_cold:
    standard_name: hot_or_cold
    operations:
      - name: colorize
        method: &colorizefun !!python/name:satpy.enhancements.colormap.colorize ''
        kwargs:
          palettes:
            - {filename: /tmp/binary_colormap.npy, min_value: 223.15, max_value: 303.15}


.. _trollimage: http://trollimage.readthedocs.io/en/latest/

.. _scene_multiple_saves:

Saving multiple Scenes in one go
================================

As mentioned earlier, it is possible to save `Scene` datasets directly
using :meth:`~satpy.scene.Scene.save_datasets` method.  However,
sometimes it is beneficial to collect more `Scene`\ s together and process
and save them all at once.

::



    >>> from satpy.writers.core.compute import compute_writer_results
    >>> res1 = scn.save_datasets(filename="/tmp/{name}.png",
    ...                          writer="simple_image",
    ...                          compute=False)
    >>> res2 = scn.save_datasets(filename="/tmp/{name}.tif",
    ...                          writer="geotiff",
    ...                          compute=False)
    >>> results = [res1, res2]
    >>> compute_writer_results(results)


Adding coastlines and borders to images
=======================================

Overlays use the dataset's geographic area to position features on the
image. Decorations, such as text, are positioned in image coordinates.

With `Pycoast <https://pycoast.readthedocs.io/en/latest/>`_ installed, set
``coast_dir`` to the directory containing the ``GSHHS_shp`` and ``WDBII_shp``
subdirectories. Pass separate options for coastlines and borders in the
nested ``overlays`` dictionary. For example, given a loaded or resampled
dataset named ``true_color`` with an area definition:

.. code-block:: python

    overlay = {
        "coast_dir": "/path/to/pycoast/shapefiles",
        "overlays": {
            "coasts": {"resolution": "l", "level": 1, "outline": "yellow", "width": 2},
            "borders": {"resolution": "l", "level": 1, "outline": "cyan", "width": 2},
        },
    }
    scn.save_dataset("true_color", filename="true_color.png",
                     writer="simple_image", overlay=overlay)

Here ``"l"`` selects low-resolution shapes and border level 1 draws national
boundaries. The same dictionary can be passed as
``scn.show("true_color", overlay=overlay)``.

``overlay`` is the keyword on the Scene methods. Satpy passes the inner
``overlays`` mapping to Pycoast's ``ContourWriterAGG.add_overlay_from_dict``.
Use the Pycoast feature names and options inside that mapping.

Adding text to images
=====================

Satpy, via :doc:`pydecorate <pydecorate:index>`, can add text to images when they're being saved.
To use this functionality, you must create a dictionary describing the text
to be added.

.. code-block:: python

    >>> decodict = {"decorate": [{"text": {"txt": "my_text",
    ...                                    "align": {"top_bottom": "top", "left_right": "left"},
    ...                                    "font": <path_to_font>,
    ...                                    "font_size": 48,
    ...                                    "line": "white",
    ...                                    "bg_opacity": 255,
    ...                                    "bg": "black",
    ...                                    "height": 30,
    ...                                     }}]}

Where `my_text` is the text you wish to add and `<path_to_font>` is the
location of the font file you wish to use, often in `/usr/share/fonts/`

This dictionary can then be passed to the :meth:`~satpy.scene.Scene.save_dataset` or :meth:`~satpy.scene.Scene.save_datasets` command.

.. code-block:: python

    >>> scene.save_dataset(my_dataset, writer="simple_image", fill_value=False,
    ...                    decorate=decodict)
