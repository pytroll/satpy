"""Unit tests for the UVNS file handler.

These tests cover dimension normalisation, dataset availability
discovery, file handler metadata accessors, and the netCDF4 fallback
read path of :class:`~satpy.readers.uvns.UVNSFileHandler`.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from satpy.readers.uvns import (
    DatasetNameRegistry,
    UVNSFileHandler,
)
from satpy.tests.reader_tests._uvns_test_utils import make_record


def test_normalise_dimensions_renames_scanline_ground_pixel():
    """Verify mission-specific dimensions are normalized to y and x."""
    import xarray as xr

    data = xr.DataArray(
        np.zeros((2, 3)),
        dims=("scanline", "ground_pixel"),
    )

    result = UVNSFileHandler._normalise_dimensions(
        data
    )

    assert result.dims == (
        "y",
        "x",
    )

def test_normalise_dimensions_duplicate_names():
    """Verify duplicate dimension names are made unique.

    Matrix-style datasets may legitimately contain multiple dimensions
    with the same extent. xarray warns that duplicate dimension names
    are not fully supported. The UVNS reader therefore normalises
    duplicate names to distinct identifiers before further processing.
    """
    import xarray as xr

    with pytest.warns(
        UserWarning,
        match="Duplicate dimension names present",
    ):
        data = xr.DataArray(
            np.zeros((3, 3)),
            dims=("x", "x"),
        )

    result = UVNSFileHandler._normalise_dimensions(
        data
    )

    assert result.dims == (
        "x_x",
        "x_y",
    )


# -----------------------------------------------------------------------------
# Dataset availability discovery
# -----------------------------------------------------------------------------

def test_available_datasets_merges_matching_configured_dataset():
    """Verify configured datasets are merged with discovered metadata.

    When a configured dataset references a discovered file_key for the
    current file type, the configured metadata should be merged with the
    dynamically discovered metadata and the file_key normalised.
    """
    fh = object.__new__(UVNSFileHandler)

    record = make_record(
        "group/radiance",
    )

    fh._records = {
        record.path: record,
    }

    dynamic_name = DatasetNameRegistry(
        ["group/radiance"]
    ).dataset_name("group/radiance")

    fh._dataset_infos = {
        dynamic_name: {
            "name": dynamic_name,
            "file_key": record.path,
            "units": "W m-2 sr-1",
        },
    }

    fh._derived_dataset_infos = {}

    fh._name_registry = DatasetNameRegistry(
        ["group/radiance"]
    )

    fh.file_type_matches = (
        lambda file_type: file_type == "uvns"
    )

    configured = [
        (
            True,
            {
                "name": "configured_radiance",
                "file_key": "/group/radiance",
                "file_type": "uvns",
                "resolution": 1000,
            },
        )
    ]

    result = list(
        fh.available_datasets(
            configured
        )
    )

    assert len(result) == 1

    is_available, ds_info = result[0]

    assert is_available is True
    assert ds_info["resolution"] == 1000
    assert ds_info["units"] == "W m-2 sr-1"
    assert ds_info["name"] == "configured_radiance"
    assert ds_info["file_key"] == "group/radiance"

def test_available_datasets_returns_unmatched_dataset_unchanged():
    """Verify unmatched configured datasets are passed through unchanged."""
    fh = object.__new__(UVNSFileHandler)

    fh._records = {}
    fh._dataset_infos = {}
    fh._derived_dataset_infos = {}

    fh.file_type_matches = (
        lambda file_type: False
    )

    configured = [
        (
            False,
            {
                "name": "unknown",
                "file_key": "missing/path",
                "file_type": "other",
            },
        )
    ]

    result = list(
        fh.available_datasets(
            configured
        )
    )

    assert result == configured

def test_available_datasets_returns_unconfigured_discovered_dataset():
    """Verify discovered datasets are advertised automatically."""
    fh = object.__new__(UVNSFileHandler)

    record = make_record(
        "group/radiance",
    )

    fh._records = {
        record.path: record,
    }

    fh._dataset_infos = {
        record.dataset_name: {
            "name": record.dataset_name,
            "file_key": record.path,
        },
    }

    fh._derived_dataset_infos = {}

    result = list(
        fh.available_datasets()
    )

    assert result == [
        (
            True,
            {
                "name": record.dataset_name,
                "file_key": record.path,
            },
        )
    ]

def test_available_datasets_includes_derived_datasets():
    """Verify derived wavelength datasets are advertised."""
    fh = object.__new__(UVNSFileHandler)

    fh._records = {}
    fh._dataset_infos = {}

    fh._derived_dataset_infos = {
        "wavelength": {
            "name": "wavelength",
            "derived_type": "best",
        }
    }

    result = list(
        fh.available_datasets()
    )

    assert result == [
        (
            True,
            {
                "name": "wavelength",
                "derived_type": "best",
            },
        )
    ]

# --- codecov patch additions (auto) ---

def test_sensor_names_variants():
    """sensor_names normalises strings, sequences and missing values."""
    fh = object.__new__(UVNSFileHandler)
    fh.filetype_info = {}

    fh.filename_info = {"sensor": "uvns"}
    assert fh.sensor_names == {"uvns"}

    fh.filename_info = {"sensor": ["uvns", "other"]}
    assert fh.sensor_names == {"uvns", "other"}

    fh.filename_info = {}
    assert fh.sensor_names == set()

def test_dtype_is_vlen_edge_cases():
    """Missing and invalid dtypes must not be treated as VLEN storage."""
    assert UVNSFileHandler._dtype_is_vlen(None) is False
    assert UVNSFileHandler._dtype_is_vlen("not_a_dtype") is False
    assert UVNSFileHandler._dtype_is_vlen(np.dtype("int32")) is False
    assert UVNSFileHandler._dtype_is_vlen(np.dtype(object)) is True

def test_uvns_record_unavailable_before_discovery():
    """_uvns_record returns None when discovery has not populated records."""
    fh = object.__new__(UVNSFileHandler)

    assert fh._uvns_record("ozone") is None

    fh._records = {}

    assert fh._uvns_record("ozone") is None

def test_normalise_dimensions_mixed_and_repeated_names():
    """Non-repeated dimensions are kept; repeats get positional suffixes."""
    import xarray as xr

    with pytest.warns(UserWarning, match="Duplicate dimension names present"):
        data = xr.DataArray(
            np.zeros((2, 2, 2, 2, 2)),
            dims=("y", "x", "x", "x", "x"),
        )

    result = UVNSFileHandler._normalise_dimensions(data)

    assert result.dims == ("y", "x_x", "x_y", "x_z", "x_3")

def test_warn_for_synthetic_dimensions(caplog):
    """Synthetic backend dimensions are reported with a warning."""
    with caplog.at_level(logging.WARNING):
        UVNSFileHandler._warn_for_synthetic_dimensions(
            "group/ozone",
            ("phony_dim_0", "y"),
        )

    assert "synthetic dimensions" in caplog.text

def test_get_dataset_delegates_derived_type_to_wavelength_handler():
    """Derived dataset requests bypass normal variable loading."""

    class _RecordingHandler:
        def get_dataset(self, ds_info):
            """Return a sentinel instead of loading a variable."""
            return ("derived", ds_info["name"])

    fh = object.__new__(UVNSFileHandler)
    fh._wavelength_handler = _RecordingHandler()

    result = fh.get_dataset(
        {"name": "band1__wavelength"},
        {"name": "band1__wavelength", "derived_type": "best"},
    )

    assert result == ("derived", "band1__wavelength")

def test_available_datasets_skips_handled_paths():
    """Configured paths are not re-advertised by the discovery loop."""
    fh = object.__new__(UVNSFileHandler)

    radiance = make_record("radiance")
    quality = make_record("quality")

    registry = DatasetNameRegistry([radiance.path, quality.path])

    fh._records = {radiance.path: radiance, quality.path: quality}
    fh._dataset_infos = {
        record.dataset_name: {
            "name": record.dataset_name,
            "file_key": record.path,
        }
        for record in (radiance, quality)
    }
    fh._derived_dataset_infos = {}
    fh._name_registry = registry
    fh.file_type_matches = (lambda file_type: file_type == "uvns")

    configured = [
        (
            True,
            {
                "name": "configured_radiance",
                "file_key": "/radiance",
                "file_type": "uvns",
            },
        )
    ]

    result = list(fh.available_datasets(configured))

    names = [info["name"] for _, info in result]

    assert names == ["configured_radiance", "quality"]

def test_read_via_netcdf4_skips_unreadable_attributes(monkeypatch, caplog):
    """Unreadable variable attributes are skipped during fallback reads."""

    class _FakeVar:
        dimensions = ("y",)

        def __getitem__(self, _key):
            """Return fixed data for the variable."""
            return np.zeros(2, dtype="f4")

        def ncattrs(self):
            """List one readable and one corrupt attribute."""
            return ["units", "broken"]

        def getncattr(self, name):
            """Raise for the corrupt attribute, return a value otherwise."""
            if name == "broken":
                raise OSError("simulated corrupt attribute")
            return "1"

    class _FakeGroup:
        variables = {"quality": _FakeVar()}

    class _FakeDataset:
        def __init__(self, _filename):
            """Ignore the filename; the group content is fixed."""

        def __getitem__(self, _key):
            """Return the fake group."""
            return _FakeGroup()

        def close(self):
            """Close the fake dataset."""

    monkeypatch.setattr(
        "satpy.readers.uvns.netCDF4.Dataset",
        _FakeDataset,
    )

    fh = object.__new__(UVNSFileHandler)
    fh.filename = "unused.nc"

    with caplog.at_level(logging.WARNING):
        data = fh._read_via_netcdf4("instrument_data/quality")

    assert data.attrs == {"units": "1"}
    assert "Skipping unreadable attribute" in caplog.text

# --- dispatch dedup (auto) ---
