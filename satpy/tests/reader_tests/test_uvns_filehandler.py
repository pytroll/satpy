"""Unit tests for the UVNS file handler.

These tests cover dimension normalisation, dataset availability
discovery, file handler metadata accessors, and the netCDF4 fallback
read path of :class:`~satpy.readers.uvns.UVNSFileHandler`.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pytest

from satpy.readers.core.netcdf import NetCDF4FileHandler
from satpy.readers.uvns import (
    CoordinateResolver,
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

# --- compound-dtype eager fallback ---


def test_dtype_is_compound_edge_cases():
    """Missing, invalid and non-structured dtypes are not compound."""
    compound = np.dtype({"names": ["icid"], "formats": ["<f4"]})

    assert UVNSFileHandler._dtype_is_compound(None) is False
    assert UVNSFileHandler._dtype_is_compound("not_a_dtype") is False
    assert UVNSFileHandler._dtype_is_compound(np.dtype("int32")) is False
    assert UVNSFileHandler._dtype_is_compound(np.dtype(object)) is False
    assert UVNSFileHandler._dtype_is_compound(compound) is True


def test_build_variable_records_flags_compound_dtype(monkeypatch):
    """Indexed compound dtypes are flagged for the eager fallback."""

    class _Accessor:
        @staticmethod
        def is_variable(value):
            """Report only the variable object itself as a variable."""
            return value == "variable"

    monkeypatch.setattr(UVNSFileHandler, "accessor", _Accessor())

    fh = object.__new__(UVNSFileHandler)
    fh.file_content = {
        "instrument_settings": "variable",
        "instrument_settings/dimensions": ("settings",),
        "instrument_settings/shape": (1,),
        "instrument_settings/dtype": np.dtype(
            {"names": ["icid"], "formats": ["<f4"]},
        ),
    }

    records = fh._build_variable_records()

    assert records["instrument_settings"].is_compound is True
    assert records["instrument_settings"].is_vlen_string is False


def test_get_item_compound_variable_uses_netcdf4_fallback(monkeypatch):
    """Compound variables bypass the lazy opener, which cannot read them."""
    fh = object.__new__(UVNSFileHandler)
    fh.cached_variables = {}

    record = make_record(
        "instrument_data/instrument_settings",
        dimensions=("settings",),
        shape=(1,),
        is_compound=True,
    )
    fh._records = {record.path: record}

    standard_reads = []

    def _record_standard_read(self, key, always_cache):
        """Track calls; the lazy opener must not be reached."""
        standard_reads.append(key)
        return "standard-read"

    monkeypatch.setattr(NetCDF4FileHandler, "_get_item", _record_standard_read)
    monkeypatch.setattr(
        UVNSFileHandler,
        "_read_via_netcdf4",
        lambda self, key: "eager-fallback",
    )

    result = fh._get_item("instrument_data/instrument_settings", False)

    assert result == "eager-fallback"
    assert standard_reads == []
    assert (
        fh.cached_variables["instrument_data/instrument_settings"]
        == "eager-fallback"
    )


def test_get_item_compound_variable_returns_cached_value(monkeypatch):
    """A cached compound variable is not re-read from disk."""
    path = "instrument_data/instrument_settings"
    sentinel = object()

    fh = object.__new__(UVNSFileHandler)
    fh.cached_variables = {path: sentinel}

    record = make_record(path, dimensions=("settings",), shape=(1,), is_compound=True)
    fh._records = {record.path: record}

    def _unexpected_read(self, key):
        """The netCDF4 fallback must not run for a cached variable."""
        raise AssertionError(f"netCDF4 fallback re-read cached {key!r}")

    monkeypatch.setattr(UVNSFileHandler, "_read_via_netcdf4", _unexpected_read)

    assert fh._get_item(path, False) is sentinel


def test_get_item_non_compound_uses_standard_read(monkeypatch):
    """Non-compound variables keep going through the standard opener."""
    fh = object.__new__(UVNSFileHandler)
    fh.cached_variables = {}

    record = make_record("instrument_data/quality")
    fh._records = {record.path: record}

    expected = object()
    monkeypatch.setattr(
        NetCDF4FileHandler,
        "_get_item",
        lambda self, key, always_cache: expected,
    )

    assert fh._get_item("instrument_data/quality", False) is expected


def test_get_item_standard_read_failure_uses_netcdf4_fallback(monkeypatch):
    """A failing standard open falls back to the netCDF4 reader."""
    fh = object.__new__(UVNSFileHandler)
    fh.cached_variables = {}
    fh._records = {}

    def _raise_standard_read(self, key, always_cache):
        """Simulate the backend failing during the lazy read."""
        raise ValueError("dtype view mismatch")

    monkeypatch.setattr(NetCDF4FileHandler, "_get_item", _raise_standard_read)
    monkeypatch.setattr(
        UVNSFileHandler,
        "_read_via_netcdf4",
        lambda self, key: "fallback",
    )

    result = fh._get_item("group/variable", False)

    assert result == "fallback"
    assert fh.cached_variables["group/variable"] == "fallback"


# --- ancillary reference mapping ---


def _ancillary_fh(ancillary_value):
    """Build a handler whose radiance record carries ancillary metadata."""
    fh = object.__new__(UVNSFileHandler)
    fh.filetype_info = {"file_type": "uvns"}
    records = {
        "group/radiance": make_record(
            "group/radiance",
            attrs={"ancillary_variables": ancillary_value},
        ),
        "group/quality": make_record("group/quality"),
    }
    fh._records = records
    fh._name_registry = DatasetNameRegistry(records)
    fh._coordinate_resolver = CoordinateResolver(records, fh._name_registry)
    return fh, records["group/radiance"]


def test_build_dataset_info_maps_ancillary_paths_to_dataset_names():
    """Raw NetCDF ancillary paths are translated to Satpy dataset names."""
    fh, record = _ancillary_fh("quality")

    ds_info = fh._build_dataset_info(record)

    assert ds_info["ancillary_variables"] == ["group__quality"]


def test_build_dataset_info_maps_ancillary_path_list():
    """List-valued ancillary references resolve like string values."""
    fh, record = _ancillary_fh(["/group/quality"])

    ds_info = fh._build_dataset_info(record)

    assert ds_info["ancillary_variables"] == ["group__quality"]


def test_build_dataset_info_drops_unresolvable_ancillary_reference(caplog):
    """References missing from the file are dropped with one warning."""
    fh, record = _ancillary_fh("/group/not_in_file")

    with caplog.at_level(logging.DEBUG):
        ds_info = fh._build_dataset_info(record)

    assert "ancillary_variables" not in ds_info
    assert "unresolvable ancillary variable" in caplog.text


def test_build_dataset_info_ignores_unsupported_ancillary_type(caplog):
    """Unsupported ancillary metadata types are ignored with a warning."""
    fh, record = _ancillary_fh(42)

    with caplog.at_level(logging.WARNING):
        ds_info = fh._build_dataset_info(record)

    assert "ancillary_variables" not in ds_info
    assert "unsupported ancillary_variables type" in caplog.text


# --- start/end time resolution ---


def test_start_time_prefers_filename_metadata():
    """Pattern-derived datetimes are returned unchanged."""
    fh = object.__new__(UVNSFileHandler)
    fh.filename_info = {"start_time": datetime(2026, 9, 10, 8, 31, 16)}
    fh.file_content = {}

    assert fh.start_time == datetime(2026, 9, 10, 8, 31, 16)


def test_end_time_falls_back_to_start_time():
    """A missing end time falls back to the resolved start time."""
    fh = object.__new__(UVNSFileHandler)
    fh.filename_info = {"start_time": datetime(2026, 9, 10, 8, 31, 16)}
    fh.file_content = {}
    fh.filename = "S4UVN_test.nc"

    assert fh.end_time == datetime(2026, 9, 10, 8, 31, 16)


def test_start_time_from_global_attribute():
    """Global time attributes are parsed, including a trailing Z."""
    fh = object.__new__(UVNSFileHandler)
    fh.filename_info = {}
    fh.file_content = {"/attr/time_coverage_start": "2026-09-10T08:31:16.000000Z"}

    assert fh.start_time == datetime(2026, 9, 10, 8, 31, 16)


def test_global_attribute_time_normalised_to_naive_utc():
    """Offset-bearing attribute times are converted to naive UTC."""
    fh = object.__new__(UVNSFileHandler)
    fh.filename_info = {}
    fh.file_content = {"/attr/time_coverage_start": "2026-09-10T10:31:16+02:00"}

    assert fh.start_time == datetime(2026, 9, 10, 8, 31, 16)


def test_start_and_end_time_from_filename_text():
    """Compact filename timestamps give start and product end.

    The third stamp (090632) is the processing time; the product
    range is 083116-083616.
    """
    fh = object.__new__(UVNSFileHandler)
    fh.filename_info = {}
    fh.file_content = {}
    fh.filename = ("S5P_NRTI_L2__NO2____20260910T083116_"
                   "20260910T083616_46165_03_020901_20260910T090632.nc")

    assert fh.start_time == datetime(2026, 9, 10, 8, 31, 16)
    assert fh.end_time == datetime(2026, 9, 10, 8, 36, 16)


def test_filename_time_never_ends_before_it_starts():
    """EUMETSAT nominal/start/end filenames resolve a monotonic range."""
    fh = object.__new__(UVNSFileHandler)
    fh.filename_info = {}
    fh.file_content = {}
    fh.filename = ("W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--"
                   "CHK-BODY---NC4E_C_EUMT_20260826000000_IDPFI_OPE_"
                   "20260825235658_20260825235752_N__O_0144_0030.nc")

    assert fh.start_time == datetime(2026, 8, 25, 23, 56, 58)
    assert fh.end_time == datetime(2026, 8, 25, 23, 57, 52)


def test_build_dataset_info_resolves_ancillary_across_directories():
    """A reference to a variable stored in another group still resolves."""
    fh, record = _ancillary_fh("/other_group/quality")
    ds_info = fh._build_dataset_info(record)
    assert ds_info["ancillary_variables"] == ["group__quality"]
