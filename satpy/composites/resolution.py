
"""Resolution-related image compositors."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import dask.array as da
import numpy as np
import xarray as xr

from .core import GenericCompositor, IncompatibleAreas, enhance2dataset
from .mask import MaskingCompositor

LOG = logging.getLogger(__name__)


class RatioSharpenedRGB(GenericCompositor):
    """Sharpen RGB bands with ratio of a high resolution band to a lower resolution version.

    Any pixels where the ratio is computed to be negative or infinity, it is
    reset to 1. Additionally, the ratio is limited to 1.5 on the high end to
    avoid high changes due to small discrepancies in instrument detector
    footprint. Note that the input data to this compositor must already be
    resampled so all data arrays are the same shape.

    Example::

        R_lo -  1000m resolution - shape=(2000, 2000)
        G - 1000m resolution - shape=(2000, 2000)
        B - 1000m resolution - shape=(2000, 2000)
        R_hi -  500m resolution - shape=(4000, 4000)

        ratio = R_hi / R_lo
        new_R = R_hi
        new_G = G * ratio
        new_B = B * ratio

    In some cases, there could be multiple high resolution bands::

        R_lo -  1000m resolution - shape=(2000, 2000)
        G_hi - 500m resolution - shape=(4000, 4000)
        B - 1000m resolution - shape=(2000, 2000)
        R_hi -  500m resolution - shape=(4000, 4000)

    To avoid the green band getting involved in calculating ratio or sharpening,
    add "neutral_resolution_band: green" in the YAML config file. This way
    only the blue band will get sharpened::

        ratio = R_hi / R_lo
        new_R = R_hi
        new_G = G_hi
        new_B = B * ratio

    """

    def __init__(self, *args, **kwargs):
        """Instanciate the ration sharpener."""
        self.high_resolution_color = kwargs.pop("high_resolution_band", "red")
        self.neutral_resolution_color = kwargs.pop("neutral_resolution_band", None)
        if self.high_resolution_color not in ["red", "green", "blue", None]:
            raise ValueError("RatioSharpenedRGB.high_resolution_band must "
                             "be one of ['red', 'green', 'blue', None]. Not "
                             "'{}'".format(self.high_resolution_color))
        if self.neutral_resolution_color not in ["red", "green", "blue", None]:
            raise ValueError("RatioSharpenedRGB.neutral_resolution_band must "
                             "be one of ['red', 'green', 'blue', None]. Not "
                             "'{}'".format(self.neutral_resolution_color))
        super(RatioSharpenedRGB, self).__init__(*args, **kwargs)

    def __call__(self, datasets, optional_datasets=None, **info):
        """Sharpen low resolution datasets by multiplying by the ratio of ``high_res / low_res``.

        The resulting RGB has the units attribute removed.
        """
        if len(datasets) != 3:
            raise ValueError("Expected 3 datasets, got %d" % (len(datasets), ))
        if not all(x.shape == datasets[0].shape for x in datasets[1:]) or \
                (optional_datasets and
                 optional_datasets[0].shape != datasets[0].shape):
            raise IncompatibleAreas("RatioSharpening requires datasets of "
                                    "the same size. Must resample first.")

        optional_datasets = tuple() if optional_datasets is None else optional_datasets
        datasets = self.match_data_arrays(datasets + optional_datasets)
        red, green, blue, new_attrs = self._get_and_sharpen_rgb_data_arrays_and_meta(datasets, optional_datasets)
        combined_info = self._combined_sharpened_info(info, new_attrs)
        res = super(RatioSharpenedRGB, self).__call__((red, green, blue,), **combined_info)
        res.attrs.pop("units", None)
        return res

    def _get_and_sharpen_rgb_data_arrays_and_meta(self, datasets, optional_datasets):
        new_attrs = {}
        low_res_red = datasets[0]
        low_res_green = datasets[1]
        low_res_blue = datasets[2]
        if optional_datasets and self.high_resolution_color is not None:
            LOG.debug("Sharpening image with high resolution {} band".format(self.high_resolution_color))
            high_res = datasets[3]
            if "rows_per_scan" in high_res.attrs:
                new_attrs.setdefault("rows_per_scan", high_res.attrs["rows_per_scan"])
            new_attrs.setdefault("resolution", high_res.attrs["resolution"])

        else:
            LOG.debug("No sharpening band specified for ratio sharpening")
            high_res = None

        bands = {"red": low_res_red, "green": low_res_green, "blue": low_res_blue}
        if high_res is not None:
            self._sharpen_bands_with_high_res(bands, high_res)

        return bands["red"], bands["green"], bands["blue"], new_attrs

    def _sharpen_bands_with_high_res(self, bands, high_res):
        ratio = da.map_blocks(
            _get_sharpening_ratio,
            high_res.data,
            bands[self.high_resolution_color].data,
            meta=np.array((), dtype=high_res.dtype),
            dtype=high_res.dtype,
            chunks=high_res.chunks,
        )

        bands[self.high_resolution_color] = high_res

        with xr.set_options(keep_attrs=True):
            for color in bands.keys():
                if color != self.neutral_resolution_color and color != self.high_resolution_color:
                    bands[color] = bands[color] * ratio

    def _combined_sharpened_info(self, info, new_attrs):
        combined_info = {}
        combined_info.update(info)
        combined_info.update(new_attrs)
        # Update that information with configured information (including name)
        combined_info.update(self.attrs)
        # Force certain pieces of metadata that we *know* to be true
        combined_info.setdefault("standard_name", "true_color")
        return combined_info


def _get_sharpening_ratio(high_res, low_res):
    with np.errstate(divide="ignore"):
        ratio = high_res / low_res
    # make ratio a no-op (multiply by 1) where the ratio is NaN, infinity,
    # or it is negative.
    ratio[~np.isfinite(ratio) | (ratio < 0)] = 1.0
    # we don't need ridiculously high ratios, they just make bright pixels
    np.clip(ratio, 0, 1.5, out=ratio)
    return ratio


def _mean4(data, offset=(0, 0), block_id=None):
    rows, cols = data.shape
    # we assume that the chunks except the first ones are aligned
    if block_id[0] == 0:
        row_offset = offset[0] % 2
    else:
        row_offset = 0
    if block_id[1] == 0:
        col_offset = offset[1] % 2
    else:
        col_offset = 0
    row_after = (row_offset + rows) % 2
    col_after = (col_offset + cols) % 2
    pad = ((row_offset, row_after), (col_offset, col_after))

    rows2 = rows + row_offset + row_after
    cols2 = cols + col_offset + col_after

    av_data = np.pad(data, pad, "edge")
    new_shape = (int(rows2 / 2.), 2, int(cols2 / 2.), 2)
    with np.errstate(invalid="ignore"):
        data_mean = np.nanmean(av_data.reshape(new_shape), axis=(1, 3))
    data_mean = np.repeat(np.repeat(data_mean, 2, axis=0), 2, axis=1)
    data_mean = data_mean[row_offset:row_offset + rows, col_offset:col_offset + cols]
    return data_mean


class SelfSharpenedRGB(RatioSharpenedRGB):
    """Sharpen RGB with ratio of a band with a strided-version of itself.

    Example::

        R -  500m resolution - shape=(4000, 4000)
        G - 1000m resolution - shape=(2000, 2000)
        B - 1000m resolution - shape=(2000, 2000)

        ratio = R / four_element_average(R)
        new_R = R
        new_G = G * ratio
        new_B = B * ratio

    """

    @staticmethod
    def four_element_average_dask(d):
        """Average every 4 elements (2x2) in a 2D array."""
        try:
            offset = d.attrs["area"].crop_offset
        except (KeyError, AttributeError):
            offset = (0, 0)

        res = d.data.map_blocks(_mean4, offset=offset, dtype=d.dtype, meta=np.ndarray((), dtype=d.dtype))
        return xr.DataArray(res, attrs=d.attrs, dims=d.dims, coords=d.coords)

    def __call__(self, datasets, optional_datasets=None, **attrs):
        """Generate the composite."""
        colors = ["red", "green", "blue"]
        if self.high_resolution_color not in colors:
            raise ValueError("SelfSharpenedRGB requires at least one high resolution band, not "
                             "'{}'".format(self.high_resolution_color))

        high_res = datasets[colors.index(self.high_resolution_color)]
        high_mean = self.four_element_average_dask(high_res)
        red = high_mean if self.high_resolution_color == "red" else datasets[0]
        green = high_mean if self.high_resolution_color == "green" else datasets[1]
        blue = high_mean if self.high_resolution_color == "blue" else datasets[2]
        return super(SelfSharpenedRGB, self).__call__((red, green, blue), optional_datasets=(high_res,), **attrs)


class LuminanceSharpeningCompositor(GenericCompositor):
    """Create a high resolution composite by sharpening a low resolution using high resolution luminance.

    This is done by converting to YCbCr colorspace, replacing Y, and convertin back to RGB.
    """

    def __call__(self, projectables, *args, **kwargs):
        """Generate the composite."""
        from trollimage.image import rgb2ycbcr, ycbcr2rgb
        projectables = self.match_data_arrays(projectables)
        luminance = projectables[0].copy()
        luminance /= 100.
        # Limit between min(luminance) ... 1.0
        luminance = da.where(luminance > 1., 1., luminance)

        # Get the enhanced version of the composite to be sharpened
        rgb_img = enhance2dataset(projectables[1])

        # This all will be eventually replaced with trollimage convert() method
        # ycbcr_img = rgb_img.convert('YCbCr')
        # ycbcr_img.data[0, :, :] = luminance
        # rgb_img = ycbcr_img.convert('RGB')

        # Replace luminance of the IR composite
        y__, cb_, cr_ = rgb2ycbcr(rgb_img.data[0, :, :],
                                  rgb_img.data[1, :, :],
                                  rgb_img.data[2, :, :])

        r__, g__, b__ = ycbcr2rgb(luminance, cb_, cr_)
        y_size, x_size = r__.shape
        r__ = da.reshape(r__, (1, y_size, x_size))
        g__ = da.reshape(g__, (1, y_size, x_size))
        b__ = da.reshape(b__, (1, y_size, x_size))

        rgb_img.data = da.vstack((r__, g__, b__))
        return super(LuminanceSharpeningCompositor, self).__call__(rgb_img, *args, **kwargs)


class SandwichCompositor(GenericCompositor):
    """Make a sandwich product."""

    def __call__(self, projectables, *args, **kwargs):
        """Generate the composite."""
        projectables = self.match_data_arrays(projectables)
        luminance = projectables[0]
        luminance = luminance / 100.
        # Limit between min(luminance) ... 1.0
        luminance = luminance.clip(max=1.)

        # Get the enhanced version of the RGB composite to be sharpened
        rgb_img = enhance2dataset(projectables[1])
        # Ignore alpha band when applying luminance
        rgb_img = rgb_img.where(rgb_img.bands == "A", rgb_img * luminance)
        return super(SandwichCompositor, self).__call__(rgb_img, *args, **kwargs)


class EdgeSmoothingMaskingCompositor(MaskingCompositor):
    """Smooth cloud-overlay alpha edges using high-resolution VIS/IR guidance.

    Cloud-type values are first mapped to baseline alpha with the configured
    ``conditions`` (the same behavior as :class:`MaskingCompositor`). The
    categorical mask is never interpolated. A guided filter is applied only
    within a narrow band around transitions in that alpha field; alpha in cloud
    interiors and transparent pixels remain unchanged. Filtered values are
    written only to pixels that already have non-zero alpha, so the filter can
    reduce opacity on the cloudy side of an edge but cannot paint opacity into
    clear-sky pixels.

    This is particularly useful for FCI operational imagery, where HRFI
    visible reflectance is available at 500 m SSP, the 10.5 µm infrared
    brightness temperature at 1 km SSP, and the EUMETSAT L2PF cloud mask at
    2 km SSP (as of December 2026). The finer-resolution channels guide the
    visual rendering of cloud edges in the coarser cloud mask.

    The filter uses visible reflectance during daytime and window-channel
    brightness temperature at night, blending the two guide signals across the
    configured SZA transition. It is intended for visual rendering of a
    cloud-only overlay, not scientific cloud classification.

    ``settings.day.signal_range`` and ``settings.night.signal_range`` are the
    low/high values used to normalize each guide to [0, 1]. Daytime VIS is used
    directly, so brighter values have a larger guide value. Nighttime BT is
    reversed, so colder values have a larger guide value. At SZA values up to
    ``settings.day.max_sza`` only VIS guides the filter; from
    ``settings.night.min_sza`` onward only BT does. The guide changes linearly
    between those limits.

    ``settings.edge.radius`` sets the local filter radius in output pixels
    (the guided-filter window is ``2 * radius + 1`` pixels wide).
    ``settings.edge.guide_sigma`` controls how strongly guide differences
    affect filtering: smaller values preserve guide edges more strongly, while
    larger values approach ordinary local smoothing. Filtering is restricted
    to pixels whose local alpha range exceeds ``settings.edge.alpha_threshold``;
    the threshold is in alpha units from 0 to 1. Even within this edge band,
    pixels with zero baseline alpha remain transparent; only existing cloud
    pixels have their opacity adjusted.

    Example settings (the ``conditions`` mapping for cloud-type transparency is
    still required)::

        settings:
          day:
            signal_range: [0.0, 100.0]
            max_sza: 85.0
          night:
            signal_range: [180.0, 330.0]
            min_sza: 88.0
          edge:
            radius: 2
            guide_sigma: 0.1
            alpha_threshold: 0.05
    """

    def __init__(self, name: str, settings: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
        """Configure guide signals and edge-filter parameters.

        Args:
            name: Composite name.
            settings: Mapping with ``day``, ``night``, and ``edge`` settings.
                Day settings contain ``signal_range`` (VIS reflectance low/high
                in percent) and ``max_sza``. Night settings contain
                ``signal_range`` (window BT low/high in K) and ``min_sza``.
                Edge settings contain ``radius`` (filter radius in output
                pixels), ``guide_sigma`` (normalized guide contrast scale),
                and ``alpha_threshold`` (minimum local alpha range to filter).
            **kwargs: Additional arguments passed to :class:`MaskingCompositor`.
        """
        settings = self._normalize_settings(settings, {"day": {}, "night": {}, "edge": {}}, "settings")
        self.day_settings = self._normalize_settings(
            settings["day"], {"signal_range": (0.0, 100.0), "max_sza": 85.0}, "settings.day")
        self.night_settings = self._normalize_settings(
            settings["night"], {"signal_range": (180.0, 330.0), "min_sza": 88.0}, "settings.night")
        self.edge_settings = self._normalize_settings(
            settings["edge"], {"radius": 2, "guide_sigma": 0.1, "alpha_threshold": 0.05}, "settings.edge")
        self._validate_signal_ranges()
        self._validate_sza_transition()
        self._validate_edge_settings()
        super().__init__(name, **kwargs)

    def _validate_signal_ranges(self) -> None:
        """Check that guide normalization ranges have positive widths."""
        day_low, day_high = self.day_settings["signal_range"]
        night_low, night_high = self.night_settings["signal_range"]
        if day_low >= day_high or night_low >= night_high:
            raise ValueError("Signal range lower bounds must be less than upper bounds")

    def _validate_sza_transition(self) -> None:
        """Check that daytime and nighttime SZA limits are ordered."""
        if self.day_settings["max_sza"] >= self.night_settings["min_sza"]:
            raise ValueError("day_settings max_sza must be less than night_settings min_sza")

    def _validate_edge_settings(self) -> None:
        """Check edge filter radius and thresholds."""
        if type(self.edge_settings["radius"]) is not int or self.edge_settings["radius"] < 1:
            raise ValueError("edge_settings radius must be a positive integer")
        if self.edge_settings["guide_sigma"] <= 0:
            raise ValueError("edge_settings guide_sigma must be positive")
        if not 0 <= self.edge_settings["alpha_threshold"] <= 1:
            raise ValueError("edge_settings alpha_threshold must be in [0, 1]")

    @staticmethod
    def _normalize_settings(settings: Mapping[str, Any] | None,
                            defaults: Mapping[str, Any], setting_name: str) -> dict[str, Any]:
        """Merge a YAML-friendly settings mapping with defaults."""
        if settings is None:
            settings = {}
        if not isinstance(settings, dict):
            raise TypeError(f"{setting_name} must be a dictionary")
        unexpected = set(settings) - set(defaults)
        if unexpected:
            raise ValueError(f"Unexpected {setting_name} keys: {sorted(unexpected)}")
        return {**defaults, **settings}

    # Match GenericCompositor's API; MaskingCompositor currently has a variadic override.
    def __call__(self, datasets: Sequence[xr.DataArray],  # type: ignore[override]
                 optional_datasets: Sequence[xr.DataArray] | None = None,
                 **info: Any) -> xr.DataArray:
        """Create the masked image and smooth only its alpha transition band."""
        if len(datasets) != 4:
            raise ValueError(f"Expected 4 datasets, got {len(datasets)}")
        image, cloud_type, reflectance, temperature = self.match_data_arrays(datasets)
        result = super().__call__([image, cloud_type], optional_datasets=optional_datasets, **info)
        alpha = result.sel(bands="A")
        reflectance = reflectance.squeeze(drop=True)
        temperature = temperature.squeeze(drop=True)

        from satpy.modifiers.angles import get_cos_sza

        cos_sza = get_cos_sza(image).clip(-1.0, 1.0)
        sza = np.rad2deg(np.arccos(cos_sza))
        day_max_sza = self.day_settings["max_sza"]
        night_min_sza = self.night_settings["min_sza"]
        day_weight = ((night_min_sza - sza) / (night_min_sza - day_max_sza)).clip(0.0, 1.0)

        day_low, day_high = self.day_settings["signal_range"]
        night_low, night_high = self.night_settings["signal_range"]
        day_guide = ((reflectance - day_low) / (day_high - day_low)).clip(0.0, 1.0)
        night_guide = 1.0 - ((temperature - night_low) / (night_high - night_low)).clip(0.0, 1.0)
        guide = day_weight * day_guide + (1.0 - day_weight) * night_guide
        guide_data = da.where(da.isfinite(guide.data), guide.data, 0.5).astype(np.float32)
        alpha_data = alpha.data.astype(np.float32)
        radius = self.edge_settings["radius"]
        filter_settings = (
            radius,
            self.edge_settings["guide_sigma"] ** 2,
            self.edge_settings["alpha_threshold"],
        )
        filtered_alpha = da.map_overlap(
            _edge_guided_filter,
            da.where(da.isfinite(alpha_data), alpha_data, 0.0),
            guide_data,
            depth=2 * radius,
            boundary="reflect",
            trim=True,
            dtype=np.float32,
            filter_settings=filter_settings,
        )
        cloudy_pixels = da.isfinite(alpha_data) & (alpha_data > 0.0)
        alpha.data = da.where(cloudy_pixels, filtered_alpha, alpha_data)
        result.loc[{"bands": "A"}] = alpha
        return result


def _edge_guided_filter(alpha: np.ndarray, guide: np.ndarray,
                        filter_settings: tuple[int, float, float]) -> np.ndarray:
    """Apply a guided filter only where the alpha field has a local edge."""
    from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

    radius, guide_epsilon, alpha_threshold = filter_settings
    size = 2 * radius + 1
    mean_guide = uniform_filter(guide, size=size, mode="reflect")
    mean_alpha = uniform_filter(alpha, size=size, mode="reflect")
    mean_guide_squared = uniform_filter(guide * guide, size=size, mode="reflect")
    mean_guide_alpha = uniform_filter(guide * alpha, size=size, mode="reflect")
    variance = mean_guide_squared - mean_guide * mean_guide
    covariance = mean_guide_alpha - mean_guide * mean_alpha
    a = covariance / (variance + guide_epsilon)
    b = mean_alpha - a * mean_guide
    mean_a = uniform_filter(a, size=size, mode="reflect")
    mean_b = uniform_filter(b, size=size, mode="reflect")
    guided_alpha = np.clip(mean_a * guide + mean_b, 0.0, 1.0)

    local_max = maximum_filter(alpha, size=size, mode="reflect")
    local_min = minimum_filter(alpha, size=size, mode="reflect")
    is_edge_band = (local_max - local_min) > alpha_threshold
    return np.where(is_edge_band, guided_alpha, alpha).astype(np.float32)
