
"""Composites."""

from __future__ import annotations

import logging

import dask.array as da
import numpy as np
import xarray as xr

from satpy.dataset import combine_metadata

from .core import CompositeBase, GenericCompositor, SingleBandCompositor

LOG = logging.getLogger(__name__)

MASKING_COMPOSITOR_METHODS = ["less", "less_equal", "equal", "greater_equal",
                              "greater", "not_equal", "isnan", "isfinite",
                              "isneginf", "isposinf"]


class MaskingCompositor(GenericCompositor):
    """A compositor that masks e.g. IR 10.8 channel data using cloud products from NWC SAF."""

    _supported_modes = {"LA", "RGBA"}

    def __init__(self, name, transparency=None, conditions=None, mode="LA",
                 **kwargs):
        """Collect custom configuration values.

        Kwargs:
            transparency (dict): transparency for each cloud type as
                                 key-value pairs in a dictionary.
                                 Will be converted to `conditions`.
                                 DEPRECATED.
            conditions (list): list of three items determining the masking
                               settings.
            mode (str, optional): Image mode to return.  For single-band input,
                                  this shall be "LA" (default) or "RGBA".  For
                                  multi-band input, this argument is ignored
                                  as the result is always RGBA.

        Each condition in *conditions* consists of three items:

        - `method`: Numpy method name.  The following are supported
            operations: `less`, `less_equal`, `equal`, `greater_equal`,
            `greater`, `not_equal`, `isnan`, `isfinite`, `isinf`,
            `isneginf`, or `isposinf`.
        - `value`: threshold value of the *mask* applied with the
            operator.  Can be a string, in which case the corresponding
            value will be determined from `flag_meanings` and
            `flag_values` attributes of the mask.
            NOTE: the `value` should not be given to 'is*` methods.
        - `transparency`: transparency from interval [0 ... 100] used
            for the method/threshold. Value of 100 is fully transparent.

        Example::

          >>> conditions = [{'method': 'greater_equal', 'value': 0,
                             'transparency': 100},
                            {'method': 'greater_equal', 'value': 1,
                             'transparency': 80},
                            {'method': 'greater_equal', 'value': 2,
                             'transparency': 0},
                            {'method': 'isnan',
                             'transparency': 100}]
          >>> compositor = MaskingCompositor("masking compositor",
                                             transparency=transparency)
          >>> result = compositor([data, mask])


        This will set transparency of `data` based on the values in
        the `mask` dataset.  Locations where `mask` has values of `0`
        will be fully transparent, locations with `1` will be
        semi-transparent and locations with `2` will be fully visible
        in the resulting image.  In the end all `NaN` areas in the mask are
        set to full transparency.  All the unlisted locations will be
        visible.

        The transparency is implemented by adding an alpha layer to
        the composite.  The locations with transparency of `100` will
        be set to NaN in the data.  If the input `data` contains an
        alpha channel, it will be discarded.

        """
        if transparency:
            LOG.warning("Using 'transparency' is deprecated in "
                        "MaskingCompositor, use 'conditions' instead.")
            self.conditions = []
            for key, transp in transparency.items():
                self.conditions.append({"method": "equal",
                                        "value": key,
                                        "transparency": transp})
            LOG.info("Converted 'transparency' to 'conditions': %s",
                     str(self.conditions))
        else:
            self.conditions = conditions
        if self.conditions is None:
            raise ValueError("Masking conditions not defined.")
        if mode not in self._supported_modes:
            raise ValueError(f"Invalid mode {mode!s}.  Supported modes: " +
                             ", ".join(self._supported_modes))
        self.mode = mode

        super(MaskingCompositor, self).__init__(name, **kwargs)

    def __call__(self, projectables, *args, **kwargs):
        """Call the compositor."""
        if len(projectables) != 2:
            raise ValueError("Expected 2 datasets, got %d" % (len(projectables),))
        projectables = self.match_data_arrays(projectables)
        data_in = projectables[0]
        mask_in = projectables[1]

        # remove "bands" dimension for single band masks (ex. "L")
        mask_in = mask_in.squeeze(drop=True)

        alpha_attrs = data_in.attrs.copy()
        data = self._select_data_bands(data_in)

        alpha = self._get_alpha_bands(data, mask_in, alpha_attrs)
        data.append(alpha)

        res = super(MaskingCompositor, self).__call__(data, **kwargs)
        return res

    def _get_mask(self, method, value, mask_data):
        """Get mask array from *mask_data* using *method* and threshold *value*.

        The *method* is the name of a numpy function.

        """
        if method not in MASKING_COMPOSITOR_METHODS:
            raise AttributeError("Unsupported Numpy method %s, use one of %s",
                                 method, str(MASKING_COMPOSITOR_METHODS))

        func = getattr(np, method)

        if value is None:
            return func(mask_data)
        return func(mask_data, value)

    def _set_data_nans(self, data, mask, attrs):
        """Set *data* to nans where *mask* is True.

        The attributes *attrs** will be written to each band in *data*.

        """
        for i, dat in enumerate(data):
            data[i] = xr.where(mask, np.nan, dat)
            data[i].attrs = attrs

        return data

    def _select_data_bands(self, data_in):
        """Select data to be composited from input data.

        From input data, select the bands that need to have masking applied.
        """
        if "bands" in data_in.dims:
            return [data_in.sel(bands=b) for b in data_in["bands"] if b != "A"]
        if self.mode == "RGBA":
            return [data_in, data_in, data_in]
        return [data_in]

    def _get_alpha_bands(self, data, mask_in, alpha_attrs):
        """Get alpha bands.

        From input data, masks, and attributes, get alpha band.
        """
        # Create alpha band
        mask_data = mask_in.data
        alpha = da.ones((data[0].sizes["y"],
                         data[0].sizes["x"]),
                        chunks=data[0].chunks)

        for condition in self.conditions:
            method = condition["method"]
            value = condition.get("value", None)
            if isinstance(value, str):
                value = _get_flag_value(mask_in, value)
            transparency = condition["transparency"]
            mask = self._get_mask(method, value, mask_data)

            if transparency == 100.0:
                data = self._set_data_nans(data, mask, alpha_attrs)
            alpha_val = 1. - transparency / 100.
            alpha = da.where(mask, alpha_val, alpha)

        return xr.DataArray(data=alpha, attrs=alpha_attrs,
                            dims=data[0].dims, coords=data[0].coords)


class SharpeningMaskingCompositor(MaskingCompositor):
    """Adjust cloud-overlay transparency using daytime reflectance and nighttime BT.

    The categorical mask and ``conditions`` provide baseline alpha values, as
    in :class:`MaskingCompositor`. This compositor leaves fully transparent
    mask pixels unchanged. For semi-transparent mask pixels, it redistributes
    alpha among the high-resolution subpixels while preserving their mean alpha
    within each ``block_size`` footprint. Fully opaque mask pixels may become
    slightly less opaque, but are never made more opaque.

    The prototype is motivated by FCI operational resolutions: HRFI visible
    reflectances are available at 500 m SSP and HRFI 10.5 µm brightness
    temperatures at 1 km SSP, while the EUMETSAT L2PF cloud mask is available
    only at 2 km SSP (as of December 2026). It assumes daytime visible
    reflectances and nighttime window-channel brightness temperatures. It is
    not scientifically validated and is intended purely to produce a more
    visually pleasing VIS/IR cloud-mask image.

    A block is sharpened only if its signal range exceeds the corresponding
    day/night homogeneity threshold. Corrections are based on subpixel
    departures from the block mean, not absolute signal values. Higher
    reflectances and colder temperatures favor greater opacity. SZA blends
    the daytime and nighttime corrections between the configured limits.

    Inputs must use matching grids, and ``block_size`` is expressed in pixels
    of that common grid. Blocks are anchored at the upper-left of the input
    arrays; the prototype assumes this grouping corresponds to the coarse mask
    pixel alignment. Resampling can reduce the apparent variability of the
    coarser infrared signal, so its homogeneity threshold is independently
    configurable.
    """

    def __init__(self, name, day_settings=None, night_settings=None,
                 block_size=4, max_adjustment=10.0, **kwargs):
        """Configure day/night signal ranges and block-scale thresholds.

        Args:
            name: Composite name.
            day_settings: Mapping with ``signal_range`` (low/high daytime
                reflectance, in percent), ``homogeneity_threshold``, and
                ``max_sza`` (upper solar zenith angle for the day correction).
            night_settings: Mapping with ``signal_range`` (low/high window
                brightness temperature, in K), ``homogeneity_threshold``, and
                ``min_sza`` (lower solar zenith angle for the night correction).
            block_size: Width and height of a coarse mask footprint, in common
                grid pixels.
            max_adjustment: Maximum alpha change, in percentage points, for
                opaque pixels (for example, 10 means 0.10). Semi-transparent
                pixels use this as a bound and preserve their block mean alpha.
            **kwargs: Additional arguments passed to :class:`MaskingCompositor`.
        """
        self.day_settings = self._normalize_signal_settings(
            day_settings, {"signal_range": (0.0, 100.0), "homogeneity_threshold": 15.0, "max_sza": 85.0},
            "day_settings")
        self.night_settings = self._normalize_signal_settings(
            night_settings, {"signal_range": (180.0, 330.0), "homogeneity_threshold": 5.0, "min_sza": 88.0},
            "night_settings")
        if self.day_settings["max_sza"] >= self.night_settings["min_sza"]:
            raise ValueError("day_settings max_sza must be less than night_settings min_sza")
        if block_size < 1:
            raise ValueError("block_size must be a positive integer")
        self.block_size = block_size
        self.max_adjustment = max_adjustment
        super().__init__(name, **kwargs)

    @staticmethod
    def _normalize_signal_settings(settings, defaults, setting_name):
        """Merge a YAML-friendly signal settings mapping with defaults."""
        if settings is None:
            settings = {}
        if not isinstance(settings, dict):
            raise TypeError(f"{setting_name} must be a dictionary")
        unexpected = set(settings) - set(defaults)
        if unexpected:
            raise ValueError(f"Unexpected {setting_name} keys: {sorted(unexpected)}")
        return {**defaults, **settings}

    def __call__(self, projectables, *args, **kwargs):
        """Generate the composite from image, mask, reflectance, and temperature."""
        if len(projectables) != 4:
            raise ValueError(f"Expected 4 datasets, got {len(projectables)}")
        image, cloud_type, reflectance, temperature = self.match_data_arrays(projectables)
        result = super().__call__([image, cloud_type], *args, **kwargs)
        reflectance = reflectance.squeeze(drop=True)
        temperature = temperature.squeeze(drop=True)
        baseline_alpha = result.sel(bands="A")

        from satpy.modifiers.angles import get_cos_sza

        cos_sza = get_cos_sza(image).clip(-1.0, 1.0)
        sza = np.rad2deg(np.arccos(cos_sza))
        day_max_sza = self.day_settings["max_sza"]
        night_min_sza = self.night_settings["min_sza"]
        day_weight = ((night_min_sza - sza) /
                      (night_min_sza - day_max_sza)).clip(0.0, 1.0)

        base_blocks = self._to_blocks(baseline_alpha.data)
        reflectance_blocks = self._to_blocks(reflectance.data)
        temperature_blocks = self._to_blocks(temperature.data)
        day_weight_blocks = self._to_blocks(day_weight.data)

        day_signal = self._normalize_signal(reflectance_blocks, self.day_settings["signal_range"])
        night_signal = self._normalize_signal(temperature_blocks, self.night_settings["signal_range"])
        day_mean = da.nanmean(day_signal, axis=(2, 3), keepdims=True)
        night_mean = da.nanmean(night_signal, axis=(2, 3), keepdims=True)
        day_raw_range = da.nanmax(reflectance_blocks, axis=(2, 3), keepdims=True) - da.nanmin(
            reflectance_blocks, axis=(2, 3), keepdims=True)
        night_raw_range = da.nanmax(temperature_blocks, axis=(2, 3), keepdims=True) - da.nanmin(
            temperature_blocks, axis=(2, 3), keepdims=True)
        day_heterogeneous = day_raw_range > self.day_settings["homogeneity_threshold"]
        night_heterogeneous = night_raw_range > self.night_settings["homogeneity_threshold"]

        day_anomaly = da.where(da.isfinite(day_signal), day_signal - day_mean, 0.0)
        night_anomaly = da.where(da.isfinite(night_signal), night_mean - night_signal, 0.0)
        day_contribution = da.where(day_heterogeneous, day_anomaly, 0.0)
        night_contribution = da.where(night_heterogeneous, night_anomaly, 0.0)
        day_weight_blocks = da.where(da.isfinite(day_weight_blocks), day_weight_blocks, 0.0)
        blended = (day_weight_blocks * day_contribution +
                   (1.0 - day_weight_blocks) * night_contribution)
        # SZA can vary within a coarse cell; re-center after blending to retain
        # zero-mean corrections for semi-transparent classes.
        blended -= da.nanmean(blended, axis=(2, 3), keepdims=True)

        base_mean = da.nanmean(base_blocks, axis=(2, 3), keepdims=True)
        base_min = da.nanmin(base_blocks, axis=(2, 3), keepdims=True)
        base_max = da.nanmax(base_blocks, axis=(2, 3), keepdims=True)
        baseline_is_uniform = (base_max - base_min) <= 1e-6
        transparent = baseline_is_uniform & (base_mean <= 1e-6)
        opaque = baseline_is_uniform & (base_mean >= (1.0 - 1e-6))
        semi_transparent = baseline_is_uniform & ~transparent & ~opaque
        full_y_blocks = baseline_alpha.sizes["y"] // self.block_size
        full_x_blocks = baseline_alpha.sizes["x"] // self.block_size
        full_blocks = ((da.arange(base_blocks.shape[0])[:, None] < full_y_blocks) &
                       (da.arange(base_blocks.shape[1])[None, :] < full_x_blocks))[:, :, None, None]
        semi_transparent &= full_blocks
        opaque &= full_blocks

        # Scale zero-mean corrections to stay within alpha bounds without
        # clipping (which would otherwise change the block mean).
        positive_max = da.max(da.maximum(blended, 0.0), axis=(2, 3), keepdims=True)
        negative_max = da.max(da.maximum(-blended, 0.0), axis=(2, 3), keepdims=True)
        positive_scale = da.where(positive_max > 0,
                                  (1.0 - base_mean) / da.maximum(positive_max, 1e-12), 1.0)
        negative_scale = da.where(negative_max > 0,
                                  base_mean / da.maximum(negative_max, 1e-12), 1.0)
        semi_scale = da.minimum(1.0, da.minimum(positive_scale, negative_scale))
        semi_alpha = base_blocks + blended * semi_scale

        # At fully opaque baseline alpha, bright/cold subpixels cannot become
        # more opaque. Permit only a bounded loss of opacity in relatively
        # darker/warmer subpixels, as requested for visual cloud-edge blending.
        safe_day_signal = da.where(da.isfinite(day_signal), day_signal, day_mean)
        safe_night_signal = da.where(da.isfinite(night_signal), night_signal, night_mean)
        less_cloud_like = (
            day_weight_blocks * da.maximum(day_mean - safe_day_signal, 0.0) * day_heterogeneous +
            (1.0 - day_weight_blocks) * da.maximum(safe_night_signal - night_mean, 0.0) * night_heterogeneous
        )
        opaque_alpha = da.maximum(0.0, base_blocks - less_cloud_like * (self.max_adjustment / 100.0))
        adjusted_blocks = da.where(semi_transparent, semi_alpha,
                                  da.where(opaque, opaque_alpha, base_blocks))
        adjusted_alpha = self._from_blocks(adjusted_blocks, baseline_alpha.shape)
        result.loc[{"bands": "A"}] = xr.DataArray(
            adjusted_alpha, dims=baseline_alpha.dims, coords=baseline_alpha.coords,
            attrs=baseline_alpha.attrs)
        return result

    def _to_blocks(self, data):
        """Pad and reshape a 2D dask array into coarse-pixel blocks."""
        y_size, x_size = data.shape
        pad_y = (-y_size) % self.block_size
        pad_x = (-x_size) % self.block_size
        padded = da.pad(data, ((0, pad_y), (0, pad_x)), mode="edge")
        return padded.reshape((padded.shape[0] // self.block_size, self.block_size,
                               padded.shape[1] // self.block_size, self.block_size)).transpose((0, 2, 1, 3))

    def _from_blocks(self, blocks, original_shape):
        """Restore a block array to its original 2D shape."""
        padded = blocks.transpose((0, 2, 1, 3)).reshape(
            (blocks.shape[0] * self.block_size, blocks.shape[1] * self.block_size))
        return padded[:original_shape[0], :original_shape[1]]

    @staticmethod
    def _normalize_signal(signal, signal_range):
        """Normalize signal values to [0, 1] using the configured range."""
        low, high = signal_range
        return ((signal - low) / (high - low)).clip(0.0, 1.0)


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

    The filter uses visible reflectance during daytime and window-channel
    brightness temperature at night, blending the two guide signals across the
    configured SZA transition. This prototype targets visual rendering of a
    cloud-only overlay, not scientific cloud classification.
    """

    def __init__(self, name, day_settings=None, night_settings=None,
                 edge_settings=None, **kwargs):
        """Configure the day/night guide signals and edge-filter parameters.

        Args:
            name: Composite name.
            day_settings: Mapping containing ``signal_range`` (VIS reflectance
                low/high in percent) and ``max_sza``.
            night_settings: Mapping containing ``signal_range`` (window BT
                low/high in K) and ``min_sza``.
            edge_settings: Mapping containing ``radius`` (filter radius in
                output pixels), ``guide_sigma`` (normalized guide contrast
                scale), and ``alpha_threshold`` (minimum local alpha range for
                filtering).
            **kwargs: Additional arguments passed to :class:`MaskingCompositor`.
        """
        self.day_settings = self._normalize_settings(
            day_settings, {"signal_range": (0.0, 100.0), "max_sza": 85.0}, "day_settings")
        self.night_settings = self._normalize_settings(
            night_settings, {"signal_range": (180.0, 330.0), "min_sza": 88.0}, "night_settings")
        self.edge_settings = self._normalize_settings(
            edge_settings, {"radius": 2, "guide_sigma": 0.1, "alpha_threshold": 0.05}, "edge_settings")
        if self.day_settings["max_sza"] >= self.night_settings["min_sza"]:
            raise ValueError("day_settings max_sza must be less than night_settings min_sza")
        if self.edge_settings["radius"] < 1:
            raise ValueError("edge_settings radius must be a positive integer")
        if self.edge_settings["guide_sigma"] <= 0:
            raise ValueError("edge_settings guide_sigma must be positive")
        if not 0 <= self.edge_settings["alpha_threshold"] <= 1:
            raise ValueError("edge_settings alpha_threshold must be in [0, 1]")
        super().__init__(name, **kwargs)

    @staticmethod
    def _normalize_settings(settings, defaults, setting_name):
        """Merge a YAML-friendly settings mapping with defaults."""
        if settings is None:
            settings = {}
        if not isinstance(settings, dict):
            raise TypeError(f"{setting_name} must be a dictionary")
        unexpected = set(settings) - set(defaults)
        if unexpected:
            raise ValueError(f"Unexpected {setting_name} keys: {sorted(unexpected)}")
        return {**defaults, **settings}

    def __call__(self, projectables, *args, **kwargs):
        """Create the masked image and smooth only its alpha transition band."""
        if len(projectables) != 4:
            raise ValueError(f"Expected 4 datasets, got {len(projectables)}")
        image, cloud_type, reflectance, temperature = self.match_data_arrays(projectables)
        result = super().__call__([image, cloud_type], *args, **kwargs)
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
        filtered_alpha = da.map_overlap(
            _edge_guided_filter,
            da.where(da.isfinite(alpha_data), alpha_data, 0.0),
            guide_data,
            depth=2 * radius,
            boundary="reflect",
            trim=True,
            dtype=np.float32,
            radius=radius,
            guide_epsilon=self.edge_settings["guide_sigma"] ** 2,
            alpha_threshold=self.edge_settings["alpha_threshold"],
        )
        cloudy_pixels = da.isfinite(alpha_data) & (alpha_data > 0.0)
        alpha.data = da.where(cloudy_pixels, filtered_alpha, alpha_data)
        result.loc[{"bands": "A"}] = alpha
        return result


def _edge_guided_filter(alpha, guide, radius, guide_epsilon, alpha_threshold):
    """Apply a guided filter only where the alpha field has a local edge."""
    from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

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


def _get_flag_value(mask, val):
    """Get a numerical value of the named flag.

    This function assumes the naming used in product generated with
    NWC SAF GEO/PPS softwares.

    """
    flag_meanings = mask.attrs["flag_meanings"]
    flag_values = mask.attrs["flag_values"]
    if isinstance(flag_meanings, str):
        flag_meanings = flag_meanings.split()

    index = flag_meanings.index(val)

    return flag_values[index]


class LongitudeMaskingCompositor(SingleBandCompositor):
    """Masks areas outside defined longitudes."""

    def __init__(self, name: str, lon_min: float = -180.0, lon_max: float = 180.0, **kwargs):  # noqa: D417
        """Collect custom configuration values.

        Args:
            lon_min: lower longitude limit
            lon_max: upper longitude limit
        """
        self.lon_min = lon_min
        self.lon_max = lon_max
        super().__init__(name, **kwargs)

    def __call__(self, projectables, nonprojectables=None, **info):
        """Generate the composite."""
        projectable = projectables[0]
        lons, lats = projectable.attrs["area"].get_lonlats()

        if self.lon_max > self.lon_min:
            lon_min_max = np.logical_and(lons >= self.lon_min, lons <= self.lon_max)
        else:
            lon_min_max = np.logical_or(lons >= self.lon_min, lons <= self.lon_max)

        masked_projectable = projectable.where(lon_min_max)
        return super().__call__([masked_projectable], **info)


class SimpleFireMaskCompositor(CompositeBase):
    """Class for a simple fire detection compositor."""

    def __call__(self, projectables, nonprojectables=None, **attrs):
        """Compute a simple fire detection to create a boolean mask to be used in "flames" composites.

        Expects 4 channel inputs, calibrated to BT/reflectances, in this order [µm]: 10.x, 3.x, 2.x, 0.6.

        It applies 4 spectral tests, for which the thresholds must be provided in the yaml as "test_thresholds":
        - Test 0: 10.x > thr0 (clouds filter)
        - Test 1: 3.x-10.x > thr1 (hotspot)
        - Test 2: 0.6 > thr2 (clouds, sunglint filter)
        - Test 3: 3.x+2.x > thr3 (hotspot)

        .. warning::
            This fire detection algorithm is extremely simple, so it is prone to false alarms and missed detections.
            It is intended only for PR-like visualisation of large fires, not for any other use.
            The tests have been designed for MTG-FCI.

        """
        projectables = self.match_data_arrays(projectables)
        info = combine_metadata(*projectables)
        info["name"] = self.attrs["name"]
        info.update(self.attrs)

        # fire spectral tests

        # test 0: # window channel should be warm (no clouds)
        ir_105_temp = projectables[0] > self.attrs["test_thresholds"][0]
        # test 1: # 3.8-10.5µm should be high (hotspot)
        temp_diff = projectables[1] - projectables[0] > self.attrs["test_thresholds"][1]
        # test 2: vis_06 should be low (no clouds, no sunglint)
        vis_06_bright = projectables[3] < self.attrs["test_thresholds"][2]
        # test 3: 3.8+2.2µm should be high (hotspot)
        ir38_plus_nir22 = projectables[1] + projectables[2] >= self.attrs["test_thresholds"][3]

        res = ir_105_temp & temp_diff & vis_06_bright & ir38_plus_nir22  # combine all tests

        res.attrs = info
        return res


class CloudCompositor(GenericCompositor):
    """Detect clouds based on thresholding and use it as a mask for compositing."""

    def __init__(self, name, transition_min=258.15, transition_max=298.15,  # noqa: D417
                 transition_gamma=3.0, invert_alpha=False, **kwargs):
        """Collect custom configuration values.

        Args:
            transition_min (float): Values below or equal to this are
                                    clouds -> opaque white
            transition_max (float): Values above this are
                                    cloud free -> transparent
            transition_gamma (float): Gamma correction to apply at the end
            invert_alpha (bool): Invert the alpha channel to make low data values transparent
                                 and high data values opaque.

        """
        self.transition_min = transition_min
        self.transition_max = transition_max
        self.transition_gamma = transition_gamma
        self.invert_alpha = invert_alpha
        super(CloudCompositor, self).__init__(name, **kwargs)

    def __call__(self, projectables, **kwargs):
        """Generate the composite."""
        data = projectables[0]

        # Default to rough IR thresholds
        # Values below or equal to this are clouds -> opaque white
        tr_min = self.transition_min
        # Values above this are cloud free -> transparent
        tr_max = self.transition_max
        # Gamma correction
        gamma = self.transition_gamma

        slope = 1 / (tr_min - tr_max)
        offset = 1 - slope * tr_min

        alpha = data.where(data > tr_min, 1.)
        alpha = alpha.where(data <= tr_max, 0.)
        alpha = alpha.where((data <= tr_min) | (data > tr_max), slope * data + offset)

        if self.invert_alpha:
            alpha.data = 1.0 - alpha.data

        # gamma adjustment
        alpha **= gamma
        res = super(CloudCompositor, self).__call__((data, alpha), **kwargs)
        return res


class HighCloudCompositor(CloudCompositor):
    """Detect high clouds based on latitude-dependent thresholding and use it as a mask for compositing.

    This compositor aims at identifying high clouds and assigning them a transparency based on the brightness
    temperature (cloud opacity). In contrast to the `CloudCompositor`, the brightness temperature threshold at
    the lower end, used to identify high opaque clouds, is made a function of the latitude in order to have
    tropopause level clouds appear opaque at both high and low latitudes. This follows the Geocolor
    implementation of high clouds in Miller et al. (2020, :doi:`10.1175/JTECH-D-19-0134.1`), but
    with some adjustments to the thresholds based on recent developments and feedback from CIRA.

    The two brightness temperature thresholds in `transition_min` are used together with the corresponding
    latitude limits in `latitude_min` to compute a modified version of `transition_min` that is later used
    when calling `CloudCompositor`. The modified version of `transition_min` will be an array with the same
    shape as the input projectable dataset, where the actual values of threshold_min are a function of the
    dataset `latitude`:

      - transition_min = transition_min[0] where abs(latitude) < latitude_min(0)
      - transition_min = transition_min[1] where abs(latitude) > latitude_min(0)
      - transition_min = linear interpolation between transition_min[0] and transition_min[1] as a function
                         of where abs(latitude).
    """

    def __init__(self, name, transition_min_limits=(210., 230.), latitude_min_limits=(30., 60.),  # noqa: D417
                 transition_max=300, transition_gamma=1.0, **kwargs):
        """Collect custom configuration values.

        Args:
            transition_min_limits (tuple): Brightness temperature values used to identify opaque white
                                           clouds at different latitudes
            transition_max (float): Brightness temperatures above this value are not considered to
                                    be high clouds -> transparent
            latitude_min_limits (tuple): Latitude values defining the intervals for computing latitude-dependent
                                         `transition_min` values from `transition_min_limits`.
            transition_gamma (float): Gamma correction to apply to the alpha channel within the brightness
                                      temperature range (`transition_min` to `transition_max`).

        """
        if len(transition_min_limits) != 2:
            raise ValueError(f"Expected 2 `transition_min_limits` values, got {len(transition_min_limits)}")
        if len(latitude_min_limits) != 2:
            raise ValueError(f"Expected 2 `latitude_min_limits` values, got {len(latitude_min_limits)}")
        if type(transition_max) in [list, tuple]:
            raise ValueError(f"Expected `transition_max` to be of type float, is of type {type(transition_max)}")

        self.transition_min_limits = transition_min_limits
        self.latitude_min_limits = latitude_min_limits
        super().__init__(name, transition_min=None, transition_max=transition_max,
                         transition_gamma=transition_gamma, **kwargs)

    def __call__(self, projectables, **kwargs):
        """Generate the composite.

        `projectables` is expected to be a list or tuple with a single element:
          - index 0: Brightness temperature of a thermal infrared window channel (e.g. 10.5 microns).
        """
        if len(projectables) != 1:
            raise ValueError(f"Expected 1 dataset, got {len(projectables)}")

        data = projectables[0]
        _, lats = data.attrs["area"].get_lonlats(chunks=data.chunks, dtype=data.dtype)
        lats = np.abs(lats)

        slope = (self.transition_min_limits[1] - self.transition_min_limits[0]) / \
                (self.latitude_min_limits[1] - self.latitude_min_limits[0])
        offset = self.transition_min_limits[0] - slope * self.latitude_min_limits[0]

        # Compute pixel-level latitude dependent transition_min values and pass to parent CloudCompositor class
        transition_min = xr.DataArray(name="transition_min", coords=data.coords, dims=data.dims).astype(data.dtype)
        transition_min = transition_min.where(lats >= self.latitude_min_limits[0], self.transition_min_limits[0])
        transition_min = transition_min.where(lats <= self.latitude_min_limits[1], self.transition_min_limits[1])
        transition_min = transition_min.where((lats < self.latitude_min_limits[0]) |
                                              (lats > self.latitude_min_limits[1]), slope * lats + offset)
        self.transition_min = transition_min

        return super().__call__(projectables, **kwargs)


class LowCloudCompositor(CloudCompositor):
    """Detect low-level clouds based on thresholding and use it as a mask for compositing during night-time.

    This compositor computes the brightness temperature difference between a window channel (e.g. 10.5 micron)
    and the near-infrared channel e.g. (3.8 micron) and uses this brightness temperature difference, `BTD`, to
    create a partially transparent mask for compositing.

    Pixels with `BTD` values below a given threshold  will be transparent, whereas pixels with `BTD` values
    above another threshold will be opaque. The transparency of all other `BTD` values will be a linear
    function of the `BTD` value itself. Two sets of thresholds are used, one set for land surface types
    (`range_land`) and another one for water surface types (`range_water`), respectively. Hence,
    this compositor requires a land-water-mask as a prerequisite input. This follows the GeoColor
    implementation of night-time low-level clouds in Miller et al. (2020, :doi:`10.1175/JTECH-D-19-0134.1`), but
    with some adjustments to the thresholds based on recent developments and feedback from CIRA.

    Please note that the spectral test and thus the output of the compositor (using the expected input data) is
    only applicable during night-time.
    """

    def __init__(self, name, values_land=(1,), values_water=(0,),  # noqa: D417
                 range_land=(0.0, 4.0),
                 range_water=(0.0, 4.0),
                 transition_gamma=1.0,
                 invert_alpha=True, **kwargs):
        """Init info.

        Collect custom configuration values.

        Args:
            values_land (list): List of values used to identify land surface pixels in the land-water-mask.
            values_water (list): List of values used to identify water surface pixels in the land-water-mask.
            range_land (tuple): Threshold values used for masking low-level clouds from the brightness temperature
                                difference over land surface types.
            range_water (tuple): Threshold values used for masking low-level clouds from the brightness temperature
                                 difference over water.
            transition_gamma (float): Gamma correction to apply to the alpha channel within the brightness
                                      temperature difference range.
            invert_alpha (bool): Invert the alpha channel to make low data values transparent
                                 and high data values opaque.
        """
        if len(range_land) != 2:
            raise ValueError(f"Expected 2 `range_land` values, got {len(range_land)}")
        if len(range_water) != 2:
            raise ValueError(f"Expected 2 `range_water` values, got {len(range_water)}")

        self.values_land = values_land if type(values_land) in [list, tuple] else [values_land]
        self.values_water = values_water if type(values_water) in [list, tuple] else [values_water]
        self.range_land = range_land
        self.range_water = range_water
        super().__init__(name, transition_min=None, transition_max=None,
                         transition_gamma=transition_gamma, invert_alpha=invert_alpha, **kwargs)

    def __call__(self, projectables, **kwargs):
        """Generate the composite.

        `projectables` is expected to be a list or tuple with the following three elements:
          - index 0: Brightness temperature difference between a window channel (e.g. 10.5 micron) and a
                     near-infrared channel e.g. (3.8 micron).
          - index 1. Brightness temperature of the window channel (used to filter out noise-induced false alarms).
          - index 2: Land-Sea-Mask.
        """
        if len(projectables) != 3:
            raise ValueError(f"Expected 3 datasets, got {len(projectables)}")

        projectables = self.match_data_arrays(projectables)
        btd, bt_win, lsm = projectables
        lsm = lsm.squeeze(drop=True)
        lsm = lsm.round()  # Make sure to have whole numbers in case of smearing from resampling

        # Call CloudCompositor for land surface pixels
        self.transition_min, self.transition_max = self.range_land
        res = super().__call__([btd.where(lsm.isin(self.values_land))], **kwargs)

        # Call CloudCompositor for /water surface pixels
        self.transition_min, self.transition_max = self.range_water
        res_water = super().__call__([btd.where(lsm.isin(self.values_water))], **kwargs)

        # Compine resutls for land and water surface pixels
        res = res.where(lsm.isin(self.values_land), res_water)

        # Make pixels with cold window channel brightness temperatures transparent to avoid spurious false
        # alarms caused by noise in the 3.9um channel that can occur for very cold cloud tops
        res.loc["A"] = res.sel(bands="A").where(bt_win >= 230, 0.0)

        return res
