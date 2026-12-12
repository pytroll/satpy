"""Unit tests for Sentinel-4 wavelength handling.

These tests cover discovery and generation of wavelength datasets
derived from Sentinel-4 assigned and calibrated spectral maps.

The tests verify:

* wavelength dataset discovery
* wavelength generation from Chebyshev coefficients
* best-wavelength selection
* dataset dispatch behaviour
* handling of spectral maps that contain no wavelength coefficients

Mission-independent wavelength utilities are tested separately in
``test_uvns_core.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from satpy.readers.uvns import (
    Sentinel4WavelengthHandler,
)
from satpy.tests.reader_tests._uvns_test_utils import (
    FakeFileHandler,
    make_record,
)


def test_discover_assigned_products():
    """Verify assigned spectral maps generate assigned and best datasets."""
    records = {
        "data/detector/uvvis/assigned_spectral_map":
            make_record(
                "data/detector/uvvis/assigned_spectral_map"
            ),
    }

    coeffs = xr.DataArray(
        np.ones(
            (1, 551, 1),
            dtype=np.float64,
        )
    )

    fh = FakeFileHandler(
        records,
        {
            "data/detector/uvvis/assigned_spectral_map":
                coeffs,
        },
    )

    handler = Sentinel4WavelengthHandler(fh)

    result = handler.discover()

    assert (
        "data__detector__uvvis__assigned_wavelength"
        in result
    )

    assert (
        "data__detector__uvvis__wavelength"
        in result
    )

    assert (
        "data__detector__uvvis__calibrated_wavelength"
        not in result
    )


def test_discover_assigned_and_calibrated_products():
    """Verify assigned and calibrated spectral maps are both discovered.

    Non-coefficient detector metadata (for example spectral column
    limits) must not contribute additional derived datasets.
    """
    records = {
        "data/detector/uvvis/assigned_spectral_map":
            make_record(
                "data/detector/uvvis/assigned_spectral_map"
            ),
        "data/detector/uvvis/calibrated_spectral_map":
            make_record(
                "data/detector/uvvis/calibrated_spectral_map"
            ),
        "data/detector/uvvis/column_min_spectral":
            make_record(
                "data/detector/uvvis/column_min_spectral"
            ),
    }

    coeffs = xr.DataArray(
        np.ones(
            (1, 551, 1),
            dtype=np.float64,
        )
    )

    fh = FakeFileHandler(
        records,
        {
            "data/detector/uvvis/assigned_spectral_map":
                coeffs,
            "data/detector/uvvis/calibrated_spectral_map":
                coeffs,
        },
    )

    handler = Sentinel4WavelengthHandler(fh)

    result = handler.discover()

    assert set(result) == {
        "data__detector__uvvis__assigned_wavelength",
        "data__detector__uvvis__calibrated_wavelength",
        "data__detector__uvvis__wavelength",
    }


def test_chebyshev_axis_handles_reversed_indices():
    """Verify reversed spectral-column indices produce a valid axis."""
    detector = "data/detector/uvvis"

    fh = FakeFileHandler(
        {},
        {
            f"{detector}/column_min_spectral": 684,
            f"{detector}/column_max_spectral": 0,
        },
    )

    handler = Sentinel4WavelengthHandler(
        fh
    )

    x = handler._chebyshev_axis(
        detector
    )

    assert len(x) == 685

    np.testing.assert_allclose(
        x[0],
        1.0,
    )

    np.testing.assert_allclose(
        x[-1],
        -1.0,
    )


def _constant_chebyshev_coeffs():
    """Build constant Chebyshev coefficients."""
    return np.ones((49, 551, 1), dtype=np.float64) * 500.0


def _linear_chebyshev_coeffs():
    """Build first-order Chebyshev coefficients."""
    coeffs = np.zeros((1, 1, 2), dtype=np.float64)
    coeffs[..., 0] = 500.0
    coeffs[..., 1] = 10.0
    return coeffs


@pytest.mark.parametrize(
    ("coeffs", "expected"),
    [
        pytest.param(
            _constant_chebyshev_coeffs(),
            np.full((5, 49, 551), 500.0),
            id="constant",
        ),
        pytest.param(
            _linear_chebyshev_coeffs(),
            (500.0 + 10.0 * np.linspace(1.0, -1.0, 5)).reshape(5, 1, 1),
            id="linear",
        ),
    ],
)
def test_expand_wavelengths_from_chebyshev_axis(coeffs, expected):
    """Verify Chebyshev coefficients expand on the detector axis."""
    detector = "data/detector/uvvis"

    fh = FakeFileHandler(
        {},
        {
            f"{detector}/column_min_spectral": 4,
            f"{detector}/column_max_spectral": 0,
        },
    )

    handler = Sentinel4WavelengthHandler(fh)

    wavelengths = handler._expand_wavelengths(coeffs, detector)

    np.testing.assert_allclose(wavelengths, expected)


def test_best_wavelength_prefers_calibrated():
    """Verify calibrated spectral maps are preferred when available."""
    detector = "data/detector/uvvis"

    records = {
        f"{detector}/calibrated_spectral_map":
            make_record(
                f"{detector}/calibrated_spectral_map"
            ),
    }

    fh = FakeFileHandler(
        records,
        {},
    )

    handler = Sentinel4WavelengthHandler(
        fh
    )

    assert handler._has_calibrated(
        detector
    )


def test_best_wavelength_uses_calibrated(
    monkeypatch,
):
    """Verify best-wavelength generation prefers calibrated data.

    When a calibrated spectral map exists, the Sentinel-4 wavelength
    handler should use it as the preferred wavelength solution.
    """
    detector = "data/detector/uvvis"

    records = {
        f"{detector}/calibrated_spectral_map":
            make_record(
                f"{detector}/calibrated_spectral_map"
            ),
    }

    handler = Sentinel4WavelengthHandler(
        FakeFileHandler(
            records,
            {},
        )
    )

    expected = object()

    called = {}

    def fake_create_dataset(**kwargs):
        called.update(kwargs)
        return expected

    monkeypatch.setattr(
        handler,
        "_create_dataset",
        fake_create_dataset,
    )

    result = handler._get_best_wavelength(
        detector,
        "test_wavelength",
    )

    assert result is expected

    assert called == {
        "detector_path": detector,
        "coefficient_name":
            "calibrated_spectral_map",
        "dataset_name":
            "test_wavelength",
    }


def test_best_wavelength_falls_back_to_assigned(
    monkeypatch,
):
    """Verify best-wavelength generation falls back to assigned data.

    When no calibrated spectral map exists for a detector, the
    assigned spectral map should be used as the best available
    wavelength solution.
    """
    detector = "data/detector/uvvis"

    handler = Sentinel4WavelengthHandler(
        FakeFileHandler({}, {})
    )

    expected = object()

    called = {}

    def fake_create_dataset(**kwargs):
        called.update(kwargs)
        return expected

    monkeypatch.setattr(
        handler,
        "_create_dataset",
        fake_create_dataset,
    )

    result = handler._get_best_wavelength(
        detector,
        "test_wavelength",
    )

    assert result is expected

    assert called == {
        "detector_path": detector,
        "coefficient_name":
            "assigned_spectral_map",
        "dataset_name":
            "test_wavelength",
    }


@pytest.mark.parametrize(
    "coefficient_name",
    [
        pytest.param("assigned_spectral_map", id="assigned"),
        pytest.param("calibrated_spectral_map", id="calibrated"),
    ],
)
def test_discover_ignores_empty_spectral_map(coefficient_name):
    """Verify spectral maps with no coefficients are not advertised.

    Some products may contain spectral-map datasets whose coefficient
    dimension has length zero. These datasets do not provide a valid
    wavelength solution and must not generate derived wavelength
    products.
    """
    path = f"data/detector/uvvis/{coefficient_name}"
    source = coefficient_name.removesuffix("_spectral_map")
    prefix = "data__detector__uvvis"

    fh = FakeFileHandler(
        {path: make_record(path)},
        {
            path: xr.DataArray(
                np.empty(
                    (1, 551, 0),
                    dtype=np.float64,
                )
            )
        },
    )

    handler = Sentinel4WavelengthHandler(fh)

    result = handler.discover()

    assert f"{prefix}__{source}_wavelength" not in result
    assert f"{prefix}__wavelength" not in result


def test_coefficients_have_data_rejects_empty_coefficients():
    """Verify zero-length coefficient dimensions are treated as missing.

    Some products contain spectral maps whose coefficient dimension has
    length zero, indicating that no wavelength solution is available.
    Such datasets must be excluded from wavelength discovery.
    """
    detector = "data/detector/uvvis"

    fh = FakeFileHandler(
        {},
        {
            f"{detector}/assigned_spectral_map":
                xr.DataArray(
                    np.empty(
                        (1, 551, 0),
                        dtype=np.float64,
                    )
                ),
        },
    )

    handler = Sentinel4WavelengthHandler(
        fh
    )

    assert not handler._has_coefficients(
        detector,
        "assigned_spectral_map",
    )

@pytest.mark.parametrize(
    ("data", "raises"),
    [
        pytest.param(
            np.empty((1, 551, 0), dtype=np.float64),
            True,
            id="empty",
        ),
        pytest.param(
            np.ones((2, 3, 4), dtype=np.float64),
            False,
            id="valid",
        ),
    ],
)
def test_get_coefficients(data, raises):
    """Verify coefficient retrieval for empty and populated maps.

    Empty coefficient dimensions indicate that no wavelength solution
    is available and must raise. Populated maps return their raw
    coefficient array unchanged.
    """
    detector = "data/detector/uvvis"

    fh = FakeFileHandler(
        {},
        {f"{detector}/assigned_spectral_map": xr.DataArray(data)},
    )

    handler = Sentinel4WavelengthHandler(fh)

    if raises:
        with pytest.raises(
            KeyError,
            match="contains no Chebyshev coefficients",
        ):
            handler._get_coefficients(detector, "assigned_spectral_map")
        return

    coeffs = handler._get_coefficients(detector, "assigned_spectral_map")

    assert isinstance(coeffs, np.ndarray)
