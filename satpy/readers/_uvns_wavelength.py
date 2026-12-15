"""Wavelength dataset reconstruction for UVNS products.

Mission-specific wavelength handlers live here, separate from the
generic file handler in :mod:`satpy.readers.uvns`. Handlers receive
the file handler as a dependency and interact with it only through
its record index and item access, so this module has no import
dependency on the reader itself.

Contents:

* :class:`DatasetDerivations` - Chebyshev expansion utilities
* :class:`WavelengthSpec` - coefficient selection description
* :class:`WavelengthHandler` - base handler (no wavelength support)
* :class:`Sentinel5WavelengthHandler` - coefficient-based products
* :class:`Sentinel4WavelengthHandler` - spectral-map products
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


class WavelengthSpec(NamedTuple):
    """Describe which coefficients to use for a wavelength dataset."""

    coefficient_name: str
    long_name: str
    source: str


class DatasetDerivations:
    """Utilities for generating derived datasets."""

    @staticmethod
    def expand_wavelengths(
        coefficients,
        num_channels,
    ):
        """Expand Chebyshev wavelength coefficients.

        Input shape::

            (
                scanline,
                ground_pixel,
                wavelength_coefficients,
            )

        Output shape::

            (
                spectral_channel,
                scanline,
                ground_pixel,
            )
        """
        if coefficients.ndim != 3:
            raise ValueError(
                "Expected wavelength coefficients with shape "
                "(scanline, ground_pixel, wavelength_coefficients), "
                f"got {coefficients.shape!r}"
            )

        coeffs = np.moveaxis(
            coefficients,
            -1,
            0,
        )

        x = np.linspace(
            -1.0,
            1.0,
            num_channels,
        )

        wavelengths = np.polynomial.chebyshev.chebval(
            x,
            coeffs,
        )

        return np.moveaxis(
            wavelengths,
            -1,
            0,
        )


class WavelengthHandler:
    """Base class for UVNS wavelength support.

    Subclasses implement product-specific wavelength discovery and
    reconstruction logic while exposing a common interface to the file
    handler.

    The default implementation represents products that do not provide
    wavelength metadata suitable for generation of derived wavelength
    datasets.
    """

    def __init__(self, file_handler):
        """Initialise the wavelength handler."""
        self.fh = file_handler

    def discover(self):
        """No derived wavelength datasets available."""
        return {}

    def get_dataset(self, ds_info):
        """Return the requested wavelength dataset."""
        raise KeyError("No wavelength datasets are available for this product.")


class Sentinel5WavelengthHandler(WavelengthHandler):
    """Generate wavelength datasets from Sentinel-5 coefficient products.

    Sentinel-5 wavelength information is stored as Chebyshev polynomial
    coefficients. Derived datasets are generated lazily by expanding the
    coefficients across the instrument spectral dimension.

    Three dataset variants may be exposed:

        * wavelength
        * nominal_wavelength
        * calibrated_wavelength

    The generic wavelength dataset automatically selects the calibrated
    solution when available and otherwise falls back to the nominal
    solution.
    """

    _COEFFICIENT_NAMES = (
        "nominal_wavelength_coefficients",
        "calibrated_wavelength_coefficients",
    )

    def discover(self):
        """Discover derived Sentinel-5 wavelength datasets.

        Wavelength datasets are advertised only when the source coefficient
        datasets contain usable wavelength information. Coefficient datasets
        that contain only fill values, NaNs, or values outside the declared
        valid range are treated as unavailable.

        Returns:
        --------
        Mapping of derived dataset name to Satpy dataset metadata.
        """
        derived = {}
        processed_bands = set()

        for path, record in self.fh._records.items():
            if record.name not in self._COEFFICIENT_NAMES:
                continue

            band_path = path.rsplit(
                "/instrument_data/",
                1,
            )[0]

            if band_path in processed_bands:
                continue
            processed_bands.add(band_path)

            derived.update(self._discover_band(band_path))

        return derived

    def _discover_band(self, band_path):
        """Build the derived datasets advertised for one spectral band."""
        nominal_valid = self._coefficient_is_available(
            band_path,
            "nominal_wavelength_coefficients",
        )
        calibrated_valid = self._coefficient_is_available(
            band_path,
            "calibrated_wavelength_coefficients",
        )

        if not (nominal_valid or calibrated_valid):
            return {}

        prefix = band_path.replace("/", "__")
        file_type = self.fh.filetype_info["file_type"]

        derived = {
            f"{prefix}__wavelength": {
                "name": f"{prefix}__wavelength",
                "file_type": file_type,
                "derived_type": "best",
                "band_path": band_path,
            },
        }

        if nominal_valid:
            derived[f"{prefix}__nominal_wavelength"] = {
                "name": f"{prefix}__nominal_wavelength",
                "file_type": file_type,
                "derived_type": "nominal",
                "band_path": band_path,
            }

        if calibrated_valid:
            derived[f"{prefix}__calibrated_wavelength"] = {
                "name": f"{prefix}__calibrated_wavelength",
                "file_type": file_type,
                "derived_type": "calibrated",
                "band_path": band_path,
            }

        return derived

    def _coefficient_is_available(self, band_path, coefficient_name):
        """Return whether a coefficient variable exists and contains data."""
        path = f"{band_path}/instrument_data/{coefficient_name}"

        if path not in self.fh._records:
            return False

        return self._coefficients_have_data(band_path, coefficient_name)

    def _spectral_channel_count(
        self,
        band_path,
    ):
        """Return spectral channel count for a band."""
        return self.fh[f"{band_path}/spectral_channel"].size

    def _coefficients_have_data(
        self,
        band_path,
        coefficient_name,
    ):
        """Determine whether a coefficient dataset contains usable data.

        Values identified as fill values, NaNs, or values outside the
        declared valid range are ignored.

        A wavelength dataset is advertised only when at least one
        coefficient value remains after validity filtering.
        """
        da = self.fh[f"{band_path}/instrument_data/" f"{coefficient_name}"]

        fill_value = da.attrs.get("_FillValue")
        valid_min = da.attrs.get("valid_min")
        valid_max = da.attrs.get("valid_max")

        data = da.data

        valid = np.isfinite(data)

        if fill_value is not None:
            valid &= data != fill_value

        if valid_min is not None:
            valid &= data >= valid_min

        if valid_max is not None:
            valid &= data <= valid_max

        return bool(valid.any().compute())

    def _get_coefficients(
        self,
        band_path,
        coefficient_name,
    ):
        """Load a coefficient variable."""
        data = self.fh[f"{band_path}/instrument_data/" f"{coefficient_name}"]

        if isinstance(data, xr.DataArray):
            return data.data

        return data

    def _select_wavelength_coefficients(
        self,
        band_path,
    ):
        """Select best available wavelength coefficients."""
        if self._coefficients_have_data(
            band_path,
            "calibrated_wavelength_coefficients",
        ):
            logger.info("Using calibrated wavelength coefficients.")

            return (
                "calibrated_wavelength_coefficients",
                "calibrated",
            )

        logger.info(
            "Calibrated wavelength coefficients unavailable; "
            "using nominal wavelength coefficients."
        )

        return (
            "nominal_wavelength_coefficients",
            "nominal",
        )

    def _create_wavelength_dataset(
        self,
        *,
        band_path,
        dataset_name,
        spec,
    ):
        """Create a wavelength DataArray from a coefficient selection."""
        coeffs = self._get_coefficients(
            band_path,
            spec.coefficient_name,
        )

        wavelengths = DatasetDerivations.expand_wavelengths(
            coeffs,
            self._spectral_channel_count(band_path),
        )

        return xr.DataArray(
            wavelengths,
            dims=(
                "spectral_channel",
                "y",
                "x",
            ),
            name=dataset_name,
            attrs={
                "long_name": spec.long_name,
                "wavelength_source": spec.source,
                "derived_from": spec.coefficient_name,
            },
        )

    def _get_nominal_wavelength(
        self,
        band_path,
        dataset_name,
    ):
        """Generate wavelengths from nominal coefficients."""
        return self._create_wavelength_dataset(
            band_path=band_path,
            dataset_name=dataset_name,
            spec=WavelengthSpec(
                coefficient_name="nominal_wavelength_coefficients",
                long_name="Nominal wavelength",
                source="nominal",
            ),
        )

    def _get_calibrated_wavelength(
        self,
        band_path,
        dataset_name,
    ):
        """Generate wavelengths from calibrated coefficients."""
        if not self._coefficients_have_data(
            band_path,
            "calibrated_wavelength_coefficients",
        ):

            raise KeyError("No calibrated wavelength coefficients available.")

        return self._create_wavelength_dataset(
            band_path=band_path,
            dataset_name=dataset_name,
            spec=WavelengthSpec(
                coefficient_name="calibrated_wavelength_coefficients",
                long_name="Calibrated wavelength",
                source="calibrated",
            ),
        )

    def _get_best_wavelength(
        self,
        band_path,
        dataset_name,
    ):
        """Generate wavelengths using the preferred solution.

        Calibrated wavelength coefficients are preferred when they contain
        usable data. Otherwise the nominal wavelength solution is used.
        """
        coefficient_name, source = self._select_wavelength_coefficients(
            band_path,
        )

        return self._create_wavelength_dataset(
            band_path=band_path,
            dataset_name=dataset_name,
            spec=WavelengthSpec(
                coefficient_name=coefficient_name,
                long_name="Wavelength",
                source=source,
            ),
        )

    def get_dataset(
        self,
        ds_info,
    ):
        """Load a derived dataset."""
        band_path = ds_info["band_path"]
        dataset_name = ds_info["name"]

        match ds_info["derived_type"]:

            case "best":
                return self._get_best_wavelength(
                    band_path,
                    dataset_name,
                )

            case "nominal":
                return self._get_nominal_wavelength(
                    band_path,
                    dataset_name,
                )

            case "calibrated":
                return self._get_calibrated_wavelength(
                    band_path,
                    dataset_name,
                )

        raise KeyError(ds_info["derived_type"])


class Sentinel4WavelengthHandler(WavelengthHandler):
    """Generate wavelength datasets from Sentinel-4 spectral maps.

    Sentinel-4 products provide wavelength solutions as assigned and
    calibrated spectral-map coefficient datasets. These coefficients are
    evaluated using detector column metadata to reconstruct wavelength
    coordinates across the spectral axis.

    Three dataset variants may be exposed:

        * wavelength
        * assigned_wavelength
        * calibrated_wavelength

    The generic wavelength dataset automatically prefers the calibrated
    solution when available.
    """

    def discover(self):
        """Discover derived Sentinel-4 wavelength datasets.

        Assigned and calibrated wavelength datasets are advertised only when
        the corresponding spectral-map variables contain at least one
        Chebyshev coefficient.

        Products containing zero-length coefficient dimensions are treated
        as having no wavelength solution.

        Returns:
        --------
        Mapping of derived dataset name to Satpy dataset metadata.
        """
        derived = {}

        file_type = self.fh.filetype_info["file_type"]

        assigned_exists = set()
        calibrated_exists = set()

        for path, record in self.fh._records.items():

            if record.name not in (
                "assigned_spectral_map",
                "calibrated_spectral_map",
            ):
                continue

            detector_path = path.rsplit("/", 1)[0]

            prefix = detector_path.replace("/", "__")

            if record.name == "assigned_spectral_map" and self._has_coefficients(
                detector_path,
                "assigned_spectral_map",
            ):

                assigned_exists.add(detector_path)

                derived[f"{prefix}__assigned_wavelength"] = {
                    "name": f"{prefix}__assigned_wavelength",
                    "file_type": file_type,
                    "derived_type": "assigned",
                    "detector_path": detector_path,
                }

            elif record.name == "calibrated_spectral_map" and self._has_coefficients(
                detector_path,
                "calibrated_spectral_map",
            ):

                calibrated_exists.add(detector_path)

                derived[f"{prefix}__calibrated_wavelength"] = {
                    "name": f"{prefix}__calibrated_wavelength",
                    "file_type": file_type,
                    "derived_type": "calibrated",
                    "detector_path": detector_path,
                }

        for detector_path in assigned_exists | calibrated_exists:
            prefix = detector_path.replace("/", "__")

            derived[f"{prefix}__wavelength"] = {
                "name": f"{prefix}__wavelength",
                "file_type": file_type,
                "derived_type": "best",
                "detector_path": detector_path,
            }

        return derived

    def _has_calibrated(
        self,
        detector_path,
    ):
        """Return whether a calibrated spectral map is available."""
        return f"{detector_path}/calibrated_spectral_map" in self.fh._records

    def _get_best_wavelength(
        self,
        detector_path,
        dataset_name,
    ):
        """Generate wavelengths using the preferred Sentinel-4 solution.

        The calibrated spectral map is preferred when available. Otherwise
        the assigned spectral map is used.
        """
        if self._has_calibrated(detector_path):
            return self._create_dataset(
                detector_path=detector_path,
                coefficient_name=("calibrated_spectral_map"),
                dataset_name=dataset_name,
            )

        return self._create_dataset(
            detector_path=detector_path,
            coefficient_name=("assigned_spectral_map"),
            dataset_name=dataset_name,
        )

    def _chebyshev_axis(self, detector_path):
        """Construct the normalised Chebyshev evaluation axis.

        The axis is reconstructed from the detector column limits stored in
        the product metadata and spans the interval [-1, 1] required for
        Chebyshev polynomial evaluation.
        """
        i_min = int(self.fh[f"{detector_path}/column_min_spectral"])

        i_max = int(self.fh[f"{detector_path}/column_max_spectral"])

        ncols = abs(i_max - i_min) + 1

        i = np.arange(ncols)

        x = 2.0 * (i - i_min) / (i_max - i_min) - 1.0

        return x

    def _has_coefficients(
        self,
        detector_path,
        coefficient_name,
    ):
        """Return whether a Sentinel-4 spectral map contains any coefficients.

        Some Sentinel-4 calibration products contain spectral-map variables
        whose coefficient dimension has length zero, for example::

            (time_index, n_spatial, 0)

        These products do not provide a wavelength solution and derived
        wavelength datasets should not be advertised.
        """
        da = self.fh[f"{detector_path}/{coefficient_name}"]

        #
        # Empty coefficient dimension:
        #
        #     (time, spatial, 0)
        #
        # is used in some calibration products to indicate
        # that no wavelength solution is available.
        #
        if da.shape[-1] == 0:
            return False

        return True

    def _get_coefficients(
        self,
        detector_path,
        coefficient_name,
    ):
        """Load a Sentinel-4 spectral-map coefficient dataset.

        Raises:
        -------
        KeyError
            If the spectral map contains no Chebyshev coefficients.
        """
        da = self.fh[f"{detector_path}/{coefficient_name}"]

        if da.shape[-1] == 0:
            raise KeyError(f"{coefficient_name} contains no " f"Chebyshev coefficients")

        if isinstance(
            da,
            xr.DataArray,
        ):
            return da.data

        return da

    def _expand_wavelengths(
        self,
        coeffs,
        detector_path,
    ):
        """Evaluate Sentinel-4 spectral-map coefficients.

        Chebyshev coefficients are evaluated on the detector-specific
        spectral axis reconstructed from the detector column metadata.
        """
        x = self._chebyshev_axis(detector_path)

        wavelengths = np.polynomial.chebyshev.chebval(
            x,
            np.moveaxis(coeffs, -1, 0),
        )

        return np.moveaxis(
            wavelengths,
            -1,
            0,
        )

    def _create_dataset(
        self,
        *,
        detector_path,
        coefficient_name,
        dataset_name,
    ):

        coeffs = self._get_coefficients(
            detector_path,
            coefficient_name,
        )

        wavelengths = self._expand_wavelengths(
            coeffs,
            detector_path,
        )

        return xr.DataArray(
            wavelengths,
            dims=(
                "spectral_channel",
                "y",
                "x",
            ),
            name=dataset_name,
            attrs={
                "derived_from": coefficient_name,
            },
        )

    def get_dataset(
        self,
        ds_info,
    ):
        """Load a derived dataset."""
        detector_path = ds_info["detector_path"]

        dataset_name = ds_info["name"]
        match ds_info["derived_type"]:

            case "best":
                return self._get_best_wavelength(
                    detector_path,
                    dataset_name,
                )

            case "assigned":
                return self._create_dataset(
                    detector_path=detector_path,
                    coefficient_name=("assigned_spectral_map"),
                    dataset_name=dataset_name,
                )

            case "calibrated":
                return self._create_dataset(
                    detector_path=detector_path,
                    coefficient_name=("calibrated_spectral_map"),
                    dataset_name=dataset_name,
                )

        raise KeyError(ds_info["derived_type"])
