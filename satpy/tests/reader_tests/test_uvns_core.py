"""Unit tests for core UVNS reader utilities.

These tests exercise mission-independent reader infrastructure shared
across the UVNS reader implementation, including dataset naming,
attribute normalization, coordinate resolution, wavelength derivation
helpers, and dimension normalization.

Mission-specific wavelength behaviour is tested separately in the
Sentinel-4 and Sentinel-5 test modules.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from satpy.readers.uvns import (
    AttributeNormalizer,
    CoordinateResolver,
    DatasetDerivations,
    DatasetNameRegistry,
    Sentinel4WavelengthHandler,
    Sentinel5WavelengthHandler,
    UVNSFileHandler,
    WavelengthHandler,
)
from satpy.tests.reader_tests._uvns_test_utils import make_record

# -----------------------------------------------------------------------------
# DatasetNameRegistry
# -----------------------------------------------------------------------------


def test_dataset_name_registry_preserves_unique_basenames():
    """Verify unique basenames are used unchanged as dataset names."""
    registry = DatasetNameRegistry(
        (
            "group1/radiance",
            "group2/geolocation",
        )
    )

    assert registry.dataset_name("group1/radiance") == "radiance"
    assert registry.dataset_name("group2/geolocation") == "geolocation"


def test_dataset_name_registry_disambiguates_duplicates():
    """Verify duplicate basenames are disambiguated using path components."""
    registry = DatasetNameRegistry(
        (
            "band1/radiance",
            "band2/radiance",
        )
    )

    assert registry.dataset_name("band1/radiance") == "band1__radiance"
    assert registry.dataset_name("band2/radiance") == "band2__radiance"


def test_dataset_name_registry_shortest_unique_suffix():
    """Verify the shortest unique suffix is used for duplicate paths."""
    registry = DatasetNameRegistry(
        (
            "a/b/radiance",
            "c/b/radiance",
            "c/d/radiance",
        )
    )

    assert registry.dataset_name("a/b/radiance") == "a__b__radiance"
    assert registry.dataset_name("c/b/radiance") == "c__b__radiance"
    assert registry.dataset_name("c/d/radiance") == "d__radiance"


def test_dataset_name_registry_roundtrip_lookup():
    """Verify dataset names can be resolved back to their variable path."""
    registry = DatasetNameRegistry(
        (
            "group/radiance",
        )
    )

    assert (
        registry.variable_path("radiance")
        == "group/radiance"
    )


# -----------------------------------------------------------------------------
# AttributeNormalizer
# -----------------------------------------------------------------------------


def test_normalise_string_removes_trailing_nul():
    """Verify trailing NUL characters are removed from strings."""
    assert (
        AttributeNormalizer.normalise_value(
            "hello\x00"
        )
        == "hello"
    )


def test_normalise_bytes_to_string():
    """Verify byte strings are decoded and cleaned."""
    assert (
        AttributeNormalizer.normalise_value(
            b"hello\x00"
        )
        == "hello"
    )


def test_normalise_numpy_bytes_array():
    """Verify NumPy byte arrays are converted to string arrays."""
    data = np.array(
        [b"a\x00", b"b\x00"],
        dtype="S2",
    )

    result = AttributeNormalizer.normalise_value(data)

    np.testing.assert_array_equal(
        result,
        np.array(["a", "b"]),
    )


def test_normalise_nested_structures():
    """Verify normalization is applied recursively to nested values."""
    value = (
        b"abc\x00",
        [b"def\x00"],
    )

    result = AttributeNormalizer.normalise_value(value)

    assert result == (
        "abc",
        ["def"],
    )


# -----------------------------------------------------------------------------
# CoordinateResolver
# -----------------------------------------------------------------------------

def test_geographic_role_standard_name_latitude():
    """Verify latitude standard names are recognized."""
    role = CoordinateResolver.geographic_role(
        {"standard_name": "latitude"}
    )

    assert role == "latitude"


def test_geographic_role_standard_name_longitude():
    """Verify longitude standard names are recognized."""
    role = CoordinateResolver.geographic_role(
        {"standard_name": "longitude"}
    )

    assert role == "longitude"


def test_geographic_role_from_units():
    """Verify geographic roles can be inferred from coordinate units."""
    assert (
        CoordinateResolver.geographic_role(
            {"units": "degrees_north"}
        )
        == "latitude"
    )

    assert (
        CoordinateResolver.geographic_role(
            {"units": "degrees_east"}
        )
        == "longitude"
    )


def test_parse_coordinate_paths_from_string():
    """Verify coordinate references are parsed from attribute strings."""
    paths = CoordinateResolver._parse_coordinate_paths(
        "longitude latitude"
    )

    assert paths == (
        "longitude",
        "latitude",
    )


def test_resolve_valid_coordinate_pair():
    """Verify valid longitude and latitude coordinates are resolved."""
    records = {
        "radiance": make_record(
            "radiance",
            attrs={
                "coordinates": "longitude latitude",
            },
        ),
        "longitude": make_record(
            "longitude",
            attrs={
                "standard_name": "longitude",
            },
        ),
        "latitude": make_record(
            "latitude",
            attrs={
                "standard_name": "latitude",
            },
        ),
    }

    names = DatasetNameRegistry(records)

    resolver = CoordinateResolver(
        records,
        names,
    )

    result = resolver.resolve(
        records["radiance"]
    )

    assert result == (
        "longitude",
        "latitude",
    )


def test_resolve_missing_coordinate_returns_empty_tuple():
    """Verify incomplete coordinate pairs are rejected."""
    records = {
        "radiance": make_record(
            "radiance",
            attrs={
                "coordinates": "longitude latitude",
            },
        ),
        "longitude": make_record(
            "longitude",
            attrs={
                "standard_name": "longitude",
            },
        ),
    }

    names = DatasetNameRegistry(records)

    resolver = CoordinateResolver(
        records,
        names,
    )

    assert (
        resolver.resolve(records["radiance"])
        == ()
    )


def test_coordinate_dimension_mismatch_rejected():
    """Verify coordinates with incompatible dimensions are rejected."""
    records = {
        "radiance": make_record(
            "radiance",
            dimensions=("y", "x"),
            shape=(10, 20),
            attrs={
                "coordinates": "longitude latitude",
            },
        ),
        "longitude": make_record(
            "longitude",
            dimensions=("y", "x"),
            shape=(10, 20),
            attrs={
                "standard_name": "longitude",
            },
        ),
        "latitude": make_record(
            "latitude",
            dimensions=("scanline", "pixel"),
            shape=(10, 20),
            attrs={
                "standard_name": "latitude",
            },
        ),
    }

    names = DatasetNameRegistry(records)

    resolver = CoordinateResolver(
        records,
        names,
    )

    assert (
        resolver.resolve(records["radiance"])
        == ()
    )


def test_parse_coordinate_paths_normalises_leading_slashes():
    """Verify leading slashes are removed from coordinate references."""
    paths = CoordinateResolver._parse_coordinate_paths(
        "/longitude /latitude"
    )

    assert paths == (
        "longitude",
        "latitude",
    )


def test_resolve_coordinate_same_group_lookup():
    """Verify coordinates can be resolved from the same group."""
    records = {
        "group/radiance": make_record(
            "group/radiance",
            attrs={
                "coordinates": "longitude latitude",
            },
        ),
        "group/longitude": make_record(
            "group/longitude",
            attrs={
                "standard_name": "longitude",
            },
        ),
        "group/latitude": make_record(
            "group/latitude",
            attrs={
                "standard_name": "latitude",
            },
        ),
    }

    names = DatasetNameRegistry(records)

    resolver = CoordinateResolver(
        records,
        names,
    )

    result = resolver.resolve(
        records["group/radiance"]
    )

    assert result == (
        "longitude",
        "latitude",
    )


def test_resolve_coordinate_unique_basename_lookup():
    """Verify uniquely named coordinates can be resolved by basename."""
    records = {
        "radiance": make_record(
            "radiance",
            attrs={
                "coordinates": "longitude latitude",
            },
        ),
        "geo/longitude": make_record(
            "geo/longitude",
            attrs={
                "standard_name": "longitude",
            },
        ),
        "geo/latitude": make_record(
            "geo/latitude",
            attrs={
                "standard_name": "latitude",
            },
        ),
    }

    names = DatasetNameRegistry(records)

    resolver = CoordinateResolver(
        records,
        names,
    )

    result = resolver.resolve(
        records["radiance"]
    )

    assert result == (
        "longitude",
        "latitude",
    )


def test_resolve_coordinate_ambiguous_basename_rejected():
    """Verify ambiguous coordinate references are rejected."""
    # Coordinate references must resolve uniquely. If more than one
    # variable shares the referenced basename the relationship is
    # considered ambiguous and is rejected.

    records = {
        "radiance": make_record(
            "radiance",
            attrs={
                "coordinates": "longitude latitude",
            },
        ),
        "geo1/longitude": make_record(
            "geo1/longitude",
            attrs={
                "standard_name": "longitude",
            },
        ),
        "geo2/longitude": make_record(
            "geo2/longitude",
            attrs={
                "standard_name": "longitude",
            },
        ),
        "latitude": make_record(
            "latitude",
            attrs={
                "standard_name": "latitude",
            },
        ),
    }

    names = DatasetNameRegistry(records)

    resolver = CoordinateResolver(
        records,
        names,
    )

    assert (
        resolver.resolve(
            records["radiance"]
        )
        == ()
    )


def test_referenced_coordinate_paths_tracked():
    """Verify successfully resolved coordinate paths are tracked."""
    # Coordinate datasets referenced by successful resolutions are
    # tracked so they can later be identified as coordinate-only
    # variables.

    records = {
        "radiance": make_record(
            "radiance",
            attrs={
                "coordinates": "longitude latitude",
            },
        ),
        "longitude": make_record(
            "longitude",
            attrs={
                "standard_name": "longitude",
            },
        ),
        "latitude": make_record(
            "latitude",
            attrs={
                "standard_name": "latitude",
            },
        ),
    }

    names = DatasetNameRegistry(records)

    resolver = CoordinateResolver(
        records,
        names,
    )

    resolver.resolve(
        records["radiance"]
    )

    assert (
        resolver.referenced_coordinate_paths
        == frozenset(
            (
                "longitude",
                "latitude",
            )
        )
    )


# -----------------------------------------------------------------------------
# DatasetDerivations
# -----------------------------------------------------------------------------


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


class _DiscoveryStubFH:
    """File handler stub exposing only what wavelength discovery needs."""

    def __init__(self, records, file_type="sentinel5_uvns", data=None, attrs=None):
        """Store records, file type and the data returned for each variable."""
        self._records = records
        self.filetype_info = {"file_type": file_type}
        self._data = np.ones((2, 3)) if data is None else data
        self._attrs = {} if attrs is None else attrs

    def __getitem__(self, _key):
        """Return a chunked DataArray so validity checks can compute."""
        import xarray as xr

        return xr.DataArray(self._data, attrs=self._attrs).chunk({})


class _ArrayStubFH:
    """File handler stub returning raw NumPy arrays for every variable."""

    def __init__(self, array):
        """Store the array returned for every variable."""
        self._array = array

    def __getitem__(self, _key):
        """Return the stored array."""
        return self._array


def test_dataset_name_registry_rejects_colliding_paths():
    """Suffix disambiguation that still collides cannot be accepted.

    Distinct paths whose shortest unique suffixes collide (here the
    literal path ``a__x`` versus the disambiguated ``a/x``) must be
    rejected. Literal duplicate inputs collapse silently in the internal
    mapping and never reach this validation.
    """
    with pytest.raises(
        ValueError,
        match="Could not generate unique dynamic dataset names",
    ):
        DatasetNameRegistry(("a/x", "b/x", "a__x"))


def test_dataset_name_registry_contains_path():
    """contains_path normalises leading slashes before lookup."""
    registry = DatasetNameRegistry(("group/radiance",))

    assert registry.contains_path("group/radiance")
    assert registry.contains_path("/group/radiance")
    assert not registry.contains_path("group/other")


def test_parse_coordinate_paths_from_sequence():
    """Sequence-valued coordinates attributes parse like strings."""
    paths = CoordinateResolver._parse_coordinate_paths(["longitude", "latitude"])

    assert paths == ("longitude", "latitude")


def test_parse_coordinate_paths_none_returns_empty():
    """A missing coordinates attribute resolves to no references."""
    assert CoordinateResolver._parse_coordinate_paths(None) == ()


def test_parse_coordinate_paths_unsupported_type(caplog):
    """Unsupported coordinates attribute types are ignored with a warning."""
    with caplog.at_level(logging.WARNING):
        paths = CoordinateResolver._parse_coordinate_paths(42)

    assert paths == ()
    assert "unsupported coordinates attribute type" in caplog.text


def test_geographic_role_without_metadata_returns_none():
    """Variables without geographic metadata have no geographic role."""
    assert CoordinateResolver.geographic_role({}) is None
    assert CoordinateResolver.geographic_role({"units": "1"}) is None


def test_geographic_role_standard_name_takes_precedence_over_units():
    """standard_name wins when units suggest the opposite role."""
    role = CoordinateResolver.geographic_role(
        {"standard_name": "latitude", "units": "degrees_east"},
    )

    assert role == "latitude"


def test_coordinates_shape_mismatch_rejected():
    """Coordinate pairs whose shapes differ are rejected."""
    records = {
        "radiance": make_record(
            "radiance",
            dimensions=("y", "x"),
            shape=(10, 20),
            attrs={"coordinates": "longitude latitude"},
        ),
        "longitude": make_record(
            "longitude",
            dimensions=("y", "x"),
            shape=(10, 20),
            attrs={"standard_name": "longitude"},
        ),
        "latitude": make_record(
            "latitude",
            dimensions=("y", "x"),
            shape=(10, 30),
            attrs={"standard_name": "latitude"},
        ),
    }

    names = DatasetNameRegistry(records)
    resolver = CoordinateResolver(records, names)

    assert resolver.resolve(records["radiance"]) == ()


def test_coordinates_foreign_nonsingleton_dimension_rejected():
    """Coordinate dimensions absent from the source variable are rejected."""
    records = {
        "radiance": make_record(
            "radiance",
            dimensions=("y", "x"),
            shape=(10, 20),
            attrs={"coordinates": "longitude latitude"},
        ),
        "longitude": make_record(
            "longitude",
            dimensions=("y", "spectral"),
            shape=(10, 20),
            attrs={"standard_name": "longitude"},
        ),
        "latitude": make_record(
            "latitude",
            dimensions=("y", "spectral"),
            shape=(10, 20),
            attrs={"standard_name": "latitude"},
        ),
    }

    names = DatasetNameRegistry(records)
    resolver = CoordinateResolver(records, names)

    assert resolver.resolve(records["radiance"]) == ()


def test_resolve_ignores_non_geographic_coordinates():
    """Referenced coordinates without a geographic role are skipped."""
    records = {
        "radiance": make_record(
            "radiance",
            attrs={"coordinates": "longitude latitude quality_flag"},
        ),
        "longitude": make_record(
            "longitude",
            attrs={"standard_name": "longitude"},
        ),
        "latitude": make_record(
            "latitude",
            attrs={"standard_name": "latitude"},
        ),
        "quality_flag": make_record(
            "quality_flag",
            attrs={"units": "1"},
        ),
    }

    names = DatasetNameRegistry(records)
    resolver = CoordinateResolver(records, names)

    assert resolver.resolve(records["radiance"]) == ("longitude", "latitude")


def test_resolve_rejects_duplicate_geographic_roles():
    """Two different references to the same geographic role are rejected."""
    records = {
        "radiance": make_record(
            "radiance",
            attrs={"coordinates": "longitude_a longitude_b latitude"},
        ),
        "longitude_a": make_record(
            "longitude_a",
            attrs={"standard_name": "longitude"},
        ),
        "longitude_b": make_record(
            "longitude_b",
            attrs={"standard_name": "longitude"},
        ),
        "latitude": make_record(
            "latitude",
            attrs={"standard_name": "latitude"},
        ),
    }

    names = DatasetNameRegistry(records)
    resolver = CoordinateResolver(records, names)

    assert resolver.resolve(records["radiance"]) == ()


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


def test_s5_discover_deduplicates_band_paths():
    """Nominal and calibrated coefficients in one band share one discovery."""
    nominal = make_record("band1/instrument_data/nominal_wavelength_coefficients")
    calibrated = make_record("band1/instrument_data/calibrated_wavelength_coefficients")
    fh = _DiscoveryStubFH({nominal.path: nominal, calibrated.path: calibrated})
    handler = Sentinel5WavelengthHandler(fh)

    derived = handler.discover()

    assert set(derived) == {
        "band1__wavelength",
        "band1__nominal_wavelength",
        "band1__calibrated_wavelength",
    }


def test_s4_discover_advertises_assigned_and_calibrated():
    """Both spectral maps contribute derived datasets for one detector."""
    assigned = make_record("det1/assigned_spectral_map")
    calibrated = make_record("det1/calibrated_spectral_map")
    fh = _DiscoveryStubFH(
        {assigned.path: assigned, calibrated.path: calibrated},
        file_type="sentinel4_uvns",
    )
    handler = Sentinel4WavelengthHandler(fh)

    derived = handler.discover()

    assert set(derived) == {
        "det1__assigned_wavelength",
        "det1__calibrated_wavelength",
        "det1__wavelength",
    }


def test_s5_coefficients_validity_filtering():
    """Fill values, NaNs and valid-range violations are filtered out."""
    data = np.array([[1.0, -999.0], [np.nan, 50.0]])
    attrs = {"_FillValue": -999.0, "valid_min": 0.0, "valid_max": 100.0}
    fh = _DiscoveryStubFH({}, data=data, attrs=attrs)
    handler = Sentinel5WavelengthHandler(fh)

    has_data = handler._coefficients_have_data(
        "band1",
        "nominal_wavelength_coefficients",
    )

    assert has_data is True


def test_s5_coefficients_all_values_invalid():
    """A coefficient variable with only invalid values has no data."""
    fh = _DiscoveryStubFH(
        {},
        data=np.full((2, 3), -999.0),
        attrs={"_FillValue": -999.0},
    )
    handler = Sentinel5WavelengthHandler(fh)

    has_data = handler._coefficients_have_data(
        "band1",
        "nominal_wavelength_coefficients",
    )

    assert has_data is False


def test_s5_get_coefficients_passes_raw_arrays_through():
    """Coefficient reads that are not DataArrays are returned unchanged."""
    fh = _ArrayStubFH(np.zeros((4, 2, 3)))
    handler = Sentinel5WavelengthHandler(fh)

    coeffs = handler._get_coefficients(
        "band1",
        "nominal_wavelength_coefficients",
    )

    assert isinstance(coeffs, np.ndarray)


def test_s4_get_coefficients_passes_raw_arrays_through():
    """Spectral-map reads that are not DataArrays are returned unchanged."""
    fh = _ArrayStubFH(np.zeros((4, 2, 3)))
    handler = Sentinel4WavelengthHandler(fh)

    coeffs = handler._get_coefficients("det1", "assigned_spectral_map")

    assert isinstance(coeffs, np.ndarray)

# --- codecov patch round 2 (auto) ---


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


def test_s5_discover_ignores_non_coefficient_records():
    """Variables that are not wavelength coefficients are skipped."""
    spectral_channel = make_record("band1/spectral_channel")
    nominal = make_record(
        "band1/instrument_data/nominal_wavelength_coefficients",
    )
    calibrated = make_record(
        "band1/instrument_data/calibrated_wavelength_coefficients",
    )
    fh = _DiscoveryStubFH(
        {
            spectral_channel.path: spectral_channel,
            nominal.path: nominal,
            calibrated.path: calibrated,
        }
    )
    handler = Sentinel5WavelengthHandler(fh)

    derived = handler.discover()

    assert set(derived) == {
        "band1__wavelength",
        "band1__nominal_wavelength",
        "band1__calibrated_wavelength",
    }


def test_s4_discover_ignores_non_spectral_map_records():
    """Detector metadata variables are skipped during discovery."""
    column_limits = make_record("det1/column_min_spectral")
    assigned = make_record("det1/assigned_spectral_map")
    calibrated = make_record("det1/calibrated_spectral_map")
    fh = _DiscoveryStubFH(
        {
            column_limits.path: column_limits,
            assigned.path: assigned,
            calibrated.path: calibrated,
        },
        file_type="sentinel4_uvns",
    )
    handler = Sentinel4WavelengthHandler(fh)

    derived = handler.discover()

    assert set(derived) == {
        "det1__assigned_wavelength",
        "det1__calibrated_wavelength",
        "det1__wavelength",
    }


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


@pytest.mark.parametrize(
    ("handler_cls", "stub_cls", "path_key", "path_value",
     "derived_type", "expected_derived", "expected_source"),
    [
        (Sentinel5WavelengthHandler, _S5HandlerStubFH, "band_path", "band1",
         "best", "calibrated_wavelength_coefficients", "calibrated"),
        (Sentinel5WavelengthHandler, _S5HandlerStubFH, "band_path", "band1",
         "nominal", "nominal_wavelength_coefficients", "nominal"),
        (Sentinel5WavelengthHandler, _S5HandlerStubFH, "band_path", "band1",
         "calibrated", "calibrated_wavelength_coefficients", "calibrated"),
        (Sentinel4WavelengthHandler, _S4HandlerStubFH, "detector_path", "det1",
         "best", "calibrated_spectral_map", None),
        (Sentinel4WavelengthHandler, _S4HandlerStubFH, "detector_path", "det1",
         "assigned", "assigned_spectral_map", None),
        (Sentinel4WavelengthHandler, _S4HandlerStubFH, "detector_path", "det1",
         "calibrated", "calibrated_spectral_map", None),
    ],
)
def test_get_dataset_dispatch(
    handler_cls,
    stub_cls,
    path_key,
    path_value,
    derived_type,
    expected_derived,
    expected_source,
):
    """Derived dataset requests dispatch to the mission-specific loader.

    This replaces the per-mission monkeypatch dispatch tests with real
    end-to-end calls through each handler's ``get_dataset``.
    """
    records = {}

    if handler_cls is Sentinel4WavelengthHandler:
        calibrated_path = f"{path_value}/calibrated_spectral_map"
        records[calibrated_path] = make_record(calibrated_path)

    handler = handler_cls(stub_cls(records))

    result = handler.get_dataset(
        {
            "name": f"{path_value}__wavelength",
            "derived_type": derived_type,
            path_key: path_value,
        }
    )

    assert result.name == f"{path_value}__wavelength"
    assert result.dims == ("spectral_channel", "y", "x")
    assert result.attrs["derived_from"] == expected_derived

    if expected_source is not None:
        assert result.attrs["wavelength_source"] == expected_source


@pytest.mark.parametrize(
    ("handler_cls", "stub_cls", "path_key"),
    [
        (Sentinel5WavelengthHandler, _S5HandlerStubFH, "band_path"),
        (Sentinel4WavelengthHandler, _S4HandlerStubFH, "detector_path"),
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
