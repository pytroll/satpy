"""Satellite-position fallback for scanline-level datasets.

S5P L1B RA_BD6 attaches a blanket ``coordinates`` attribute pointing at
the full geodetic grid ``(time, scanline, ground_pixel)`` to every
OBSERVATIONS variable, including ``measurement_quality`` whose own
dimensions are only ``(time, scanline)``.  The declared pair cannot be
attached there, but ``satellite_longitude``/``satellite_latitude`` sit
beneath the same directory with exactly matching dimensions and must be
used instead.  Products without such a pair (the Sentinel-4 CHK files)
keep the silent rejection.
"""

import logging
from types import SimpleNamespace

from satpy.readers._uvns_metadata import CoordinateResolver

LOGGER = "satpy.readers._uvns_metadata"


def _record(path, dims, shape, coordinates=None, units=None):
    """Build a VariableRecord stand-in."""
    attrs = {}
    if coordinates is not None:
        attrs["coordinates"] = coordinates
    if units is not None:
        attrs["units"] = units
    return SimpleNamespace(path=path, dimensions=dims, shape=shape, attrs=attrs)


def _resolver(records):
    """Build a CoordinateResolver bound to an in-memory record map."""
    resolver = CoordinateResolver.__new__(CoordinateResolver)
    resolver._records = records
    resolver._referenced_coordinate_paths = set()
    resolver._names = SimpleNamespace(dataset_name=lambda path: path)

    def _lookup(reference, source_record):
        for key in (reference, "/" + reference, reference.lstrip("/")):
            if key in records:
                return records[key]
        return None

    resolver._resolve_coordinate_reference = _lookup

    def _lookup_with_status(reference, source_record):
        found = _lookup(reference, source_record)
        return (found, "resolved") if found else (None, "missing")

    resolver._resolve_coordinate_reference_with_status = _lookup_with_status
    return resolver


DECLARED = "/GEODATA/longitude /GEODATA/latitude"


def _ra_bd6_records(include_satellite=True):
    """Records mirroring the RA_BD6 GEODATA group."""
    records = {
        "/GEODATA/longitude": _record(
            "/GEODATA/longitude",
            ("time", "scanline", "ground_pixel"),
            (1, 373, 448),
            units="degrees_east",
        ),
        "/GEODATA/latitude": _record(
            "/GEODATA/latitude",
            ("time", "scanline", "ground_pixel"),
            (1, 373, 448),
            units="degrees_north",
        ),
    }
    if include_satellite:
        records["/GEODATA/satellite_longitude"] = _record(
            "/GEODATA/satellite_longitude",
            ("time", "scanline"),
            (1, 373),
            units="degrees_east",
        )
        records["/GEODATA/satellite_latitude"] = _record(
            "/GEODATA/satellite_latitude",
            ("time", "scanline"),
            (1, 373),
            units="degrees_north",
        )
    return records


def _quality_record():
    """The RA_BD6 scanline-level quality flag with the blanket attribute."""
    return _record(
        "/OBSERVATIONS/measurement_quality",
        ("time", "scanline"),
        (1, 373),
        coordinates=DECLARED,
    )


def test_scanline_dataset_falls_back_to_satellite_pair():
    """A (time, scanline) flag gets the satellite pair, not the grid."""
    resolver = _resolver(_ra_bd6_records())
    names = resolver.resolve(_quality_record())
    assert names == (
        "/GEODATA/satellite_longitude",
        "/GEODATA/satellite_latitude",
    )
    assert resolver._referenced_coordinate_paths == {
        "/GEODATA/satellite_longitude",
        "/GEODATA/satellite_latitude",
    }


def test_fallback_reaches_subdirectory_pair():
    """PRODUCT/ declared pair may hold its satellite pair below a subdir."""
    records = {
        "/PRODUCT/latitude": _record(
            "/PRODUCT/latitude", ("time", "scanline", "ground_pixel"),
            (1, 75, 77), units="degrees_north",
        ),
        "/PRODUCT/longitude": _record(
            "/PRODUCT/longitude", ("time", "scanline", "ground_pixel"),
            (1, 75, 77), units="degrees_east",
        ),
        "/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/satellite_latitude": _record(
            "/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/satellite_latitude",
            ("time", "scanline"), (1, 75), units="degrees_north",
        ),
        "/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/satellite_longitude": _record(
            "/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/satellite_longitude",
            ("time", "scanline"), (1, 75), units="degrees_east",
        ),
    }
    resolver = _resolver(records)
    source = _record(
        "/PRODUCT/SUPPORT_DATA/QUALITY/flag",
        ("time", "scanline"), (1, 75),
        coordinates="/PRODUCT/latitude /PRODUCT/longitude",
    )
    names = resolver.resolve(source)
    assert names == (
        "/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/satellite_longitude",
        "/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/satellite_latitude",
    )


def test_full_grid_dataset_keeps_declared_pair():
    """A full-grid variable keeps its declared pixel geolocation."""
    resolver = _resolver(_ra_bd6_records())
    radiance = _record(
        "/OBSERVATIONS/radiance",
        ("time", "scanline", "ground_pixel", "spectral_channel"),
        (1, 373, 448, 497),
        coordinates=DECLARED,
    )
    names = resolver.resolve(radiance)
    assert names == ("/GEODATA/longitude", "/GEODATA/latitude")


def test_no_satellite_pair_returns_empty_silently(caplog):
    """Sentinel-4 CHK files: no satellite_* exists -> silent rejection."""
    resolver = _resolver(_ra_bd6_records(include_satellite=False))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        names = resolver.resolve(_quality_record())
    assert names == ()
    assert caplog.records == []


def test_declared_pair_incompatible_is_rejected_silently(caplog):
    """The incompatible declared pair itself never warns."""
    source = _record("/OBSERVATIONS/measurement_quality",
                     ("time", "scanline"), (1, 373))
    longitude = _record("/GEODATA/longitude",
                        ("time", "scanline", "ground_pixel"), (1, 373, 448))
    latitude = _record("/GEODATA/latitude",
                       ("time", "scanline", "ground_pixel"), (1, 373, 448))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        compatible = CoordinateResolver._coordinates_are_compatible(
            source, longitude, latitude,
        )
    assert compatible is False
    assert caplog.records == []


def test_complementary_axes_still_accepted():
    """1-D lon/lat axes spanning the source grid still broadcast."""
    source = _record("/data", ("scanline", "ground_pixel"), (6000, 16000))
    longitude = _record("/lon", ("scanline",), (6000,))
    latitude = _record("/lat", ("ground_pixel",), (16000,))
    assert CoordinateResolver._coordinates_are_compatible(
        source, longitude, latitude,
    )
