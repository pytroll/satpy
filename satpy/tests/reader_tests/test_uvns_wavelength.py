"""Unit tests for UVNS wavelength handler selection and dispatch.

Mission-specific wavelength discovery and generation is tested in the
Sentinel-4 and Sentinel-5 test modules; mission-independent metadata
structures in ``test_uvns_core.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from satpy.readers._uvns_wavelength import DatasetDerivations
from satpy.readers.uvns import (
    Sentinel4WavelengthHandler,
    Sentinel5WavelengthHandler,
    UVNSFileHandler,
    WavelengthHandler,
)
from satpy.tests.reader_tests._uvns_test_utils import make_record


def test_expand_wavelengths_constant_polynomial():
    """Verify constant polynomial coefficients expand correctly."""
    coeffs = np.ones(
        (2, 3, 1),
        dtype=np.float64,
    ) * 100.0

    result = DatasetDerivations.expand_wavelengths(
        coeffs,
        num_channels=5,
    )

    assert result.shape == (
        5,
        2,
        3,
    )

    np.testing.assert_allclose(
        result,
        100.0,
    )

def test_expand_wavelengths_linear_polynomial():
    """Verify linear polynomial coefficients expand correctly."""
    coeffs = np.zeros(
        (1, 1, 2),
        dtype=np.float64,
    )

    coeffs[..., 0] = 100.0
    coeffs[..., 1] = 10.0

    result = DatasetDerivations.expand_wavelengths(
        coeffs,
        num_channels=5,
    )

    expected_x = np.linspace(
        -1.0,
        1.0,
        5,
    )

    expected = 100.0 + 10.0 * expected_x

    np.testing.assert_allclose(
        result[:, 0, 0],
        expected,
    )

def test_expand_wavelengths_invalid_rank():
    """Verify invalid coefficient array ranks raise an error."""
    coeffs = np.zeros((10, 10))

    with pytest.raises(
        ValueError,
        match=r"Expected wavelength coefficients with shape",
    ):
        DatasetDerivations.expand_wavelengths(
            coeffs,
            num_channels=5,
        )

# -----------------------------------------------------------------------------
# Dimension normalisation
# -----------------------------------------------------------------------------

def test_wavelength_handler_selection_sentinel4():
    """Spectral-map products select the Sentinel-4 wavelength handler."""
    fh = object.__new__(UVNSFileHandler)
    fh._records = {
        "det1/assigned_spectral_map": make_record("det1/assigned_spectral_map"),
    }

    assert isinstance(fh._create_wavelength_handler(), Sentinel4WavelengthHandler)

def test_wavelength_handler_selection_sentinel5():
    """Wavelength-coefficient products select the Sentinel-5 handler."""
    path = "band1/instrument_data/nominal_wavelength_coefficients"
    fh = object.__new__(UVNSFileHandler)
    fh._records = {path: make_record(path)}

    assert isinstance(fh._create_wavelength_handler(), Sentinel5WavelengthHandler)

def test_wavelength_handler_selection_fallback():
    """Products without wavelength metadata use the base handler."""
    fh = object.__new__(UVNSFileHandler)
    fh._records = {"ozone": make_record("ozone")}

    assert type(fh._create_wavelength_handler()) is WavelengthHandler

def test_base_wavelength_handler_has_no_datasets():
    """The base handler advertises and loads no wavelength datasets."""
    fh = object.__new__(UVNSFileHandler)
    handler = WavelengthHandler(fh)

    assert handler.discover() == {}

    with pytest.raises(KeyError, match="No wavelength datasets"):
        handler.get_dataset({"name": "wavelength"})

class _S5HandlerStubFH:
    """Stub exposing coefficient and spectral-channel data for get_dataset."""

    def __init__(self, records, file_type="sentinel5_uvns"):
        """Store discovered records and the product file type."""
        self._records = records
        self.filetype_info = {"file_type": file_type}

    def __getitem__(self, key):
        """Return spectral channel indices or dask-backed coefficients."""
        import xarray as xr

        if key.endswith("/spectral_channel"):
            return xr.DataArray(np.arange(5))

        return xr.DataArray(np.full((2, 3, 4), 1000.0)).chunk({})

class _S4HandlerStubFH:
    """Stub exposing spectral maps and detector column limits."""

    def __init__(self, records, file_type="sentinel4_uvns"):
        """Store discovered records and the product file type."""
        self._records = records
        self.filetype_info = {"file_type": file_type}

    def __getitem__(self, key):
        """Return column limits as scalars or dask-backed spectral maps."""
        import xarray as xr

        if key.endswith("column_min_spectral"):
            return 0

        if key.endswith("column_max_spectral"):
            return 3

        return xr.DataArray(np.full((2, 3, 4), 1000.0)).chunk({})

@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "handler": Sentinel5WavelengthHandler,
                "stub": _S5HandlerStubFH,
                "path_key": "band_path",
                "path_value": "band1",
                "derived_type": "best",
                "records": {},
                "expected_derived": "calibrated_wavelength_coefficients",
                "expected_source": "calibrated",
            },
            id="s5-best",
        ),
        pytest.param(
            {
                "handler": Sentinel5WavelengthHandler,
                "stub": _S5HandlerStubFH,
                "path_key": "band_path",
                "path_value": "band1",
                "derived_type": "nominal",
                "records": {},
                "expected_derived": "nominal_wavelength_coefficients",
                "expected_source": "nominal",
            },
            id="s5-nominal",
        ),
        pytest.param(
            {
                "handler": Sentinel5WavelengthHandler,
                "stub": _S5HandlerStubFH,
                "path_key": "band_path",
                "path_value": "band1",
                "derived_type": "calibrated",
                "records": {},
                "expected_derived": "calibrated_wavelength_coefficients",
                "expected_source": "calibrated",
            },
            id="s5-calibrated",
        ),
        pytest.param(
            {
                "handler": Sentinel4WavelengthHandler,
                "stub": _S4HandlerStubFH,
                "path_key": "detector_path",
                "path_value": "det1",
                "derived_type": "best",
                "records": {
                    "det1/calibrated_spectral_map": make_record(
                        "det1/calibrated_spectral_map",
                    ),
                },
                "expected_derived": "calibrated_spectral_map",
            },
            id="s4-best-uses-calibrated",
        ),
        pytest.param(
            {
                "handler": Sentinel4WavelengthHandler,
                "stub": _S4HandlerStubFH,
                "path_key": "detector_path",
                "path_value": "det1",
                "derived_type": "best",
                "records": {},
                "expected_derived": "assigned_spectral_map",
            },
            id="s4-best-falls-back-to-assigned",
        ),
        pytest.param(
            {
                "handler": Sentinel4WavelengthHandler,
                "stub": _S4HandlerStubFH,
                "path_key": "detector_path",
                "path_value": "det1",
                "derived_type": "assigned",
                "records": {},
                "expected_derived": "assigned_spectral_map",
            },
            id="s4-assigned",
        ),
        pytest.param(
            {
                "handler": Sentinel4WavelengthHandler,
                "stub": _S4HandlerStubFH,
                "path_key": "detector_path",
                "path_value": "det1",
                "derived_type": "calibrated",
                "records": {},
                "expected_derived": "calibrated_spectral_map",
            },
            id="s4-calibrated",
        ),
    ],
)
def test_get_dataset_dispatch(case):
    """Derived dataset requests dispatch to the mission-specific loader.

    Each mission handler is exercised end-to-end through ``get_dataset``
    for every derived type it advertises, including the Sentinel-4
    best-wavelength preference for calibrated spectral maps.
    """
    handler = case["handler"](case["stub"](case["records"]))

    result = handler.get_dataset(
        {
            "name": f"{case['path_value']}__wavelength",
            "derived_type": case["derived_type"],
            case["path_key"]: case["path_value"],
        }
    )

    assert result.name == f"{case['path_value']}__wavelength"
    assert result.dims == ("spectral_channel", "y", "x")
    assert result.attrs["derived_from"] == case["expected_derived"]

    if "expected_source" in case:
        assert result.attrs["wavelength_source"] == case["expected_source"]

@pytest.mark.parametrize(
    ("handler_cls", "stub_cls", "path_key"),
    [
        pytest.param(
            Sentinel5WavelengthHandler,
            _S5HandlerStubFH,
            "band_path",
            id="s5",
        ),
        pytest.param(
            Sentinel4WavelengthHandler,
            _S4HandlerStubFH,
            "detector_path",
            id="s4",
        ),
    ],
)
def test_get_dataset_unknown_type(handler_cls, stub_cls, path_key):
    """Unsupported derived dataset types raise KeyError."""
    handler = handler_cls(stub_cls({}))

    with pytest.raises(KeyError):
        handler.get_dataset(
            {
                "name": "bad",
                "derived_type": "unknown",
                path_key: "path",
            }
        )
