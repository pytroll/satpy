"""Unit tests for core UVNS reader metadata utilities.

These tests exercise mission-independent metadata structures shared
across the UVNS reader: dataset naming, attribute normalisation and
coordinate resolution.

File handler behaviour is tested in ``test_uvns_filehandler.py``;
wavelength handler selection and dispatch in
``test_uvns_wavelength.py``; mission-specific wavelength behaviour in
the Sentinel-4 and Sentinel-5 test modules.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from satpy.readers._uvns_metadata import resolve_variable_reference
from satpy.readers.uvns import (
    AttributeNormalizer,
    CoordinateResolver,
    DatasetNameRegistry,
)
from satpy.tests.reader_tests._uvns_test_utils import make_record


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

def test_parse_coordinate_paths_normalises_leading_slashes():
    """Verify leading slashes are removed from coordinate references."""
    paths = CoordinateResolver._parse_coordinate_paths(
        "/longitude /latitude"
    )

    assert paths == (
        "longitude",
        "latitude",
    )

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

def _default_coordinate_records():
    """Build a radiance record with a valid longitude/latitude pair."""
    return {
        "radiance": make_record(
            "radiance",
            attrs={"coordinates": "longitude latitude"},
        ),
        "longitude": make_record(
            "longitude",
            attrs={"standard_name": "longitude"},
        ),
        "latitude": make_record(
            "latitude",
            attrs={"standard_name": "latitude"},
        ),
    }

def _coordinate_records_with(longitude=None, latitude=None):
    """Build coordinate records with one member replaced."""
    records = _default_coordinate_records()

    if longitude is not None:
        records["longitude"] = longitude

    if latitude is not None:
        records["latitude"] = latitude

    return records

def _records_missing_latitude():
    """Build coordinate records without a latitude variable."""
    records = _default_coordinate_records()
    del records["latitude"]
    return records

def _records_with_ambiguous_longitude():
    """Build records where the longitude basename is ambiguous."""
    records = _default_coordinate_records()
    del records["longitude"]
    records["geo1/longitude"] = make_record(
        "geo1/longitude",
        attrs={"standard_name": "longitude"},
    )
    records["geo2/longitude"] = make_record(
        "geo2/longitude",
        attrs={"standard_name": "longitude"},
    )
    return records

def _records_with_duplicate_roles():
    """Build records referencing two variables claiming longitude."""
    records = _default_coordinate_records()
    records["radiance"] = make_record(
        "radiance",
        attrs={"coordinates": "longitude_a longitude_b latitude"},
    )
    del records["longitude"]
    records["longitude_a"] = make_record(
        "longitude_a",
        attrs={"standard_name": "longitude"},
    )
    records["longitude_b"] = make_record(
        "longitude_b",
        attrs={"standard_name": "longitude"},
    )
    return records

def _records_with_non_geographic_coordinate():
    """Build records referencing an additional non-geographic variable."""
    records = _default_coordinate_records()
    records["radiance"] = make_record(
        "radiance",
        attrs={"coordinates": "longitude latitude quality_flag"},
    )
    records["quality_flag"] = make_record(
        "quality_flag",
        attrs={"units": "1"},
    )
    return records

def _records_with_grouped_coordinates():
    """Build records whose coordinates live in the same group."""
    return {
        "group/radiance": make_record(
            "group/radiance",
            attrs={"coordinates": "longitude latitude"},
        ),
        "group/longitude": make_record(
            "group/longitude",
            attrs={"standard_name": "longitude"},
        ),
        "group/latitude": make_record(
            "group/latitude",
            attrs={"standard_name": "latitude"},
        ),
    }

def _records_with_unique_basename_coordinates():
    """Build records whose coordinates need basename lookup."""
    return {
        "radiance": make_record(
            "radiance",
            attrs={"coordinates": "longitude latitude"},
        ),
        "geo/longitude": make_record(
            "geo/longitude",
            attrs={"standard_name": "longitude"},
        ),
        "geo/latitude": make_record(
            "geo/latitude",
            attrs={"standard_name": "latitude"},
        ),
    }

def _resolver_for(records):
    """Build a coordinate resolver over the supplied record mapping."""
    names = DatasetNameRegistry(records)
    return CoordinateResolver(records, names)

@pytest.mark.parametrize(
    ("records", "expected_names", "expected_paths"),
    [
        pytest.param(
            _default_coordinate_records(),
            ("longitude", "latitude"),
            frozenset({"longitude", "latitude"}),
            id="unique-basenames",
        ),
        pytest.param(
            _records_with_grouped_coordinates(),
            ("longitude", "latitude"),
            frozenset({"group/longitude", "group/latitude"}),
            id="same-group",
        ),
        pytest.param(
            _records_with_unique_basename_coordinates(),
            ("longitude", "latitude"),
            frozenset({"geo/longitude", "geo/latitude"}),
            id="unique-basename-lookup",
        ),
        pytest.param(
            _records_with_non_geographic_coordinate(),
            ("longitude", "latitude"),
            frozenset({"longitude", "latitude"}),
            id="non-geographic-ignored",
        ),
        pytest.param(
            _coordinate_records_with(
                latitude=make_record(
                    "latitude",
                    dimensions=("scanline", "pixel"),
                    shape=(10, 20),
                    attrs={"standard_name": "latitude"},
                ),
            ),
            (),
            frozenset(),
            id="dimension-mismatch",
        ),
        pytest.param(
            _coordinate_records_with(
                latitude=make_record(
                    "latitude",
                    shape=(10, 30),
                    attrs={"standard_name": "latitude"},
                ),
            ),
            (),
            frozenset(),
            id="shape-mismatch",
        ),
        pytest.param(
            _coordinate_records_with(
                longitude=make_record(
                    "longitude",
                    dimensions=("y", "spectral"),
                    shape=(10, 20),
                    attrs={"standard_name": "longitude"},
                ),
                latitude=make_record(
                    "latitude",
                    dimensions=("y", "spectral"),
                    shape=(10, 20),
                    attrs={"standard_name": "latitude"},
                ),
            ),
            (),
            frozenset(),
            id="foreign-nonsingleton-dimension",
        ),
        pytest.param(
            _records_missing_latitude(),
            (),
            frozenset(),
            id="missing-coordinate",
        ),
        pytest.param(
            _records_with_ambiguous_longitude(),
            (),
            frozenset(),
            id="ambiguous-basename",
        ),
        pytest.param(
            _records_with_duplicate_roles(),
            (),
            frozenset(),
            id="duplicate-roles",
        ),
    ],
)
def test_resolve_coordinate_references(records, expected_names, expected_paths):
    """Resolve explicit coordinate references to dataset names.

    Covers successful resolution (unique basenames, same-group and
    basename lookup) together with every rejection path (missing,
    mismatched, ambiguous or contradictory references) and which
    coordinate paths are tracked as coordinate-only datasets.
    """
    resolver = _resolver_for(records)

    source_key = next(key for key in records if key.endswith("radiance"))
    result = resolver.resolve(records[source_key])

    assert result == expected_names
    assert resolver.referenced_coordinate_paths == expected_paths


# -----------------------------------------------------------------------------
# resolve_variable_reference
# -----------------------------------------------------------------------------

def test_resolve_variable_reference_full_path():
    """Full internal paths resolve directly."""
    records = {"group/quality": make_record("group/quality")}

    record, status = resolve_variable_reference(
        records, "/group/quality", "other/radiance",
    )

    assert status == "resolved"
    assert record.path == "group/quality"


def test_resolve_variable_reference_same_group():
    """Bare names resolve within the source variable's group."""
    records = {"group/quality": make_record("group/quality")}

    record, status = resolve_variable_reference(
        records, "quality", "group/radiance",
    )

    assert status == "resolved"
    assert record.path == "group/quality"


def test_resolve_variable_reference_unique_basename():
    """Basename lookup resolves when exactly one candidate exists."""
    records = {"geo/quality": make_record("geo/quality")}

    record, status = resolve_variable_reference(
        records, "quality", "radiance",
    )

    assert status == "resolved"
    assert record.path == "geo/quality"


def test_resolve_variable_reference_missing():
    """References absent from the index report missing."""
    records = {"group/quality": make_record("group/quality")}

    record, status = resolve_variable_reference(
        records, "absent", "group/radiance",
    )

    assert record is None
    assert status == "missing"


def test_resolve_variable_reference_ambiguous(caplog):
    """Basename collisions report ambiguous and log a warning."""
    records = {
        "a/quality": make_record("a/quality"),
        "b/quality": make_record("b/quality"),
    }

    with caplog.at_level(logging.WARNING):
        record, status = resolve_variable_reference(
            records, "quality", "radiance",
        )

    assert record is None
    assert status == "ambiguous"
    assert "is ambiguous" in caplog.text
