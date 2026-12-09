"""Unit tests for Sentinel-5 wavelength handling.

These tests cover discovery and generation of wavelength datasets
derived from Sentinel-5 nominal and calibrated wavelength coefficient
datasets.

The tests verify:

* wavelength dataset discovery
* nominal and calibrated coefficient selection
* wavelength generation from Chebyshev coefficients
* dataset dispatch behaviour
* handling of invalid wavelength coefficient datasets

Mission-independent wavelength utilities are tested separately in
``test_uvns_core.py``.
"""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from satpy.readers.uvns import (
    Sentinel5WavelengthHandler,
)
from satpy.tests.reader_tests._uvns_test_utils import (
    FakeFileHandler,
    make_record,
)


def valid_coeffs():
    """Create a valid coefficient dataset for discovery tests."""
    return xr.DataArray(
        da.ones((2, 3, 1), chunks=(2, 3, 1))
    )


def test_discover_nominal_wavelength_products():
    """Verify nominal coefficients generate nominal and best datasets."""
    records = {
        "band1/instrument_data/nominal_wavelength_coefficients":
            make_record(
                "band1/instrument_data/nominal_wavelength_coefficients"
            ),
    }

    coeffs = valid_coeffs()

    fh = FakeFileHandler(
        records,
        {
            "band1/instrument_data/nominal_wavelength_coefficients":
                coeffs,
        },
    )

    handler = Sentinel5WavelengthHandler(fh)

    datasets = handler.discover()

    assert "band1__wavelength" in datasets
    assert "band1__nominal_wavelength" in datasets
    assert "band1__calibrated_wavelength" not in datasets


def test_discover_nominal_and_calibrated_products():
    """Verify nominal and calibrated wavelength datasets are discovered.

    Non-coefficient variables in the same band (for example spectral
    channel indices) must not create additional bands or datasets.
    """
    records = {
        "band1/instrument_data/nominal_wavelength_coefficients":
            make_record(
                "band1/instrument_data/nominal_wavelength_coefficients"
            ),
        "band1/instrument_data/calibrated_wavelength_coefficients":
            make_record(
                "band1/instrument_data/calibrated_wavelength_coefficients"
            ),
        "band1/spectral_channel":
            make_record("band1/spectral_channel"),
    }

    coeffs = valid_coeffs()

    datasets = {
        "band1/instrument_data/nominal_wavelength_coefficients":
            coeffs,
        "band1/instrument_data/calibrated_wavelength_coefficients":
            coeffs,
    }

    fh = FakeFileHandler(records, datasets)

    handler = Sentinel5WavelengthHandler(fh)

    result = handler.discover()

    assert set(result) == {
        "band1__wavelength",
        "band1__nominal_wavelength",
        "band1__calibrated_wavelength",
    }


def test_select_calibrated_coefficients_when_available():
    """Verify calibrated coefficients are preferred when available."""
    records = {
        "band1/instrument_data/calibrated_wavelength_coefficients":
            make_record(
                "band1/instrument_data/calibrated_wavelength_coefficients"
            ),
    }

    coeffs = valid_coeffs()

    fh = FakeFileHandler(
        records,
        {
            "band1/instrument_data/calibrated_wavelength_coefficients":
                coeffs,
        },
    )

    handler = Sentinel5WavelengthHandler(fh)

    coeff_name, source = (
        handler._select_wavelength_coefficients(
            "band1"
        )
    )

    assert coeff_name == (
        "calibrated_wavelength_coefficients"
    )

    assert source == "calibrated"


def test_fallback_to_nominal_coefficients(monkeypatch):
    """Verify coefficient selection falls back to nominal data."""
    records = {
        "band1/instrument_data/nominal_wavelength_coefficients":
            make_record(
                "band1/instrument_data/nominal_wavelength_coefficients"
            ),
    }

    fh = FakeFileHandler(
        records,
        {},
    )

    handler = Sentinel5WavelengthHandler(fh)

    monkeypatch.setattr(
        handler,
        "_coefficients_have_data",
        lambda *args: False,
    )

    coeff_name, source = (
        handler._select_wavelength_coefficients(
            "band1"
        )
    )

    assert coeff_name == (
        "nominal_wavelength_coefficients"
    )

    assert source == "nominal"


def test_generate_nominal_wavelength_dataset():
    """Verify nominal coefficients generate a wavelength dataset."""
    coeffs = xr.DataArray(
        np.array([[[500.0]]]),
    )

    records = {
        "band1/instrument_data/nominal_wavelength_coefficients":
            make_record(
                "band1/instrument_data/nominal_wavelength_coefficients"
            ),
    }

    fh = FakeFileHandler(
        records,
        {
            "band1/instrument_data/nominal_wavelength_coefficients":
                coeffs,
            "band1/spectral_channel":
                np.arange(5),
        },
    )

    handler = Sentinel5WavelengthHandler(
        fh
    )

    ds = handler._get_nominal_wavelength(
        "band1",
        "band1__nominal_wavelength",
    )

    assert ds.shape == (5, 1, 1)

    np.testing.assert_allclose(
        ds.values,
        500.0,
    )

    assert (
        ds.attrs["wavelength_source"]
        == "nominal"
    )


def test_generate_linear_wavelengths():
    """Verify linear Chebyshev coefficients expand correctly."""
    coeffs = np.zeros(
        (1, 1, 2),
        dtype=np.float64,
    )

    coeffs[..., 0] = 500.0
    coeffs[..., 1] = 10.0

    coeffs = xr.DataArray(coeffs)

    records = {
        "band1/instrument_data/nominal_wavelength_coefficients":
            make_record(
                "band1/instrument_data/nominal_wavelength_coefficients"
            ),
    }

    fh = FakeFileHandler(
        records,
        {
            "band1/instrument_data/nominal_wavelength_coefficients":
                coeffs,
            "band1/spectral_channel":
                np.arange(5),
        },
    )

    handler = Sentinel5WavelengthHandler(
        fh
    )

    ds = handler._get_nominal_wavelength(
        "band1",
        "band1__nominal_wavelength",
    )

    expected = (
        500.0
        + 10.0 * np.linspace(-1, 1, 5)
    )

    np.testing.assert_allclose(
        ds[:, 0, 0].values,
        expected,
    )


@pytest.mark.parametrize(
    "coefficient_name",
    [
        pytest.param("nominal_wavelength_coefficients", id="nominal"),
        pytest.param("calibrated_wavelength_coefficients", id="calibrated"),
    ],
)
def test_discover_ignores_invalid_coefficients(coefficient_name):
    """Verify invalid coefficients do not generate datasets.

    Wavelength products should only be advertised when coefficient
    datasets contain at least one valid wavelength solution value.
    Datasets containing only invalid values must be ignored during
    discovery.
    """
    path = f"band1/instrument_data/{coefficient_name}"
    source = coefficient_name.removesuffix("_wavelength_coefficients")

    coeffs = xr.DataArray(
        da.full((2, 3, 1), np.nan, chunks=(2, 3, 1)),
    )

    fh = FakeFileHandler(
        {path: make_record(path)},
        {path: coeffs},
    )

    handler = Sentinel5WavelengthHandler(fh)

    result = handler.discover()

    assert f"band1__{source}_wavelength" not in result
    assert "band1__wavelength" not in result


@pytest.mark.parametrize(
    ("data", "attrs", "expected"),
    [
        pytest.param(
            np.array([[1.0, -999.0], [np.nan, 50.0]]),
            {"_FillValue": -999.0, "valid_min": 0.0, "valid_max": 100.0},
            True,
            id="partially-valid",
        ),
        pytest.param(
            np.full((2, 3), -999.0),
            {"_FillValue": -999.0},
            False,
            id="all-fill-values",
        ),
        pytest.param(
            np.full((2, 3, 1), np.nan),
            {},
            False,
            id="all-nans",
        ),
    ],
)
def test_coefficients_have_data(data, attrs, expected):
    """Verify coefficient validity filtering.

    Fill values, NaNs and values outside the declared valid range are
    filtered out; a wavelength dataset is advertised only when at least
    one valid value remains.
    """
    coeffs = xr.DataArray(data, attrs=attrs).chunk({})

    fh = FakeFileHandler(
        {},
        {"band1/instrument_data/nominal_wavelength_coefficients": coeffs},
    )

    handler = Sentinel5WavelengthHandler(fh)

    assert (
        handler._coefficients_have_data(
            "band1",
            "nominal_wavelength_coefficients",
        )
        is expected
    )


def test_calibrated_dataset_requires_valid_coefficients():
    """Verify calibrated wavelength generation rejects invalid coefficients.

    Calibrated wavelength datasets should only be generated when
    calibrated coefficients contain valid data. Requests for
    calibrated wavelengths must fail when no valid calibrated
    coefficients are available.
    """
    records = {
        "band1/instrument_data/calibrated_wavelength_coefficients":
            make_record(
                "band1/instrument_data/calibrated_wavelength_coefficients"
            ),
    }

    coeffs = xr.DataArray(
        da.full(
            (2, 3, 1),
            np.nan,
            chunks=(2, 3, 1),
        )
    )

    fh = FakeFileHandler(
        records,
        {
            "band1/instrument_data/calibrated_wavelength_coefficients":
                coeffs,
        },
    )

    handler = Sentinel5WavelengthHandler(
        fh
    )

    with pytest.raises(KeyError):
        handler._get_calibrated_wavelength(
            "band1",
            "band1__calibrated_wavelength",
        )



def test_get_coefficients_returns_raw_arrays_unchanged():
    """Coefficient reads that are not DataArrays are returned unchanged."""
    fh = FakeFileHandler(
        {},
        {
            "band1/instrument_data/nominal_wavelength_coefficients":
                np.zeros((4, 2, 3)),
        },
    )

    handler = Sentinel5WavelengthHandler(fh)

    coeffs = handler._get_coefficients(
        "band1",
        "nominal_wavelength_coefficients",
    )

    assert isinstance(coeffs, np.ndarray)
