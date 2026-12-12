"""Ambiguous coordinate references must not surface as warnings.

FCI L1C defines a scalar ``data/mtg_geos_projection`` whose
``coordinates`` attribute names the bare dimension coordinates ``x``
and ``y``, while every channel group defines its own ``measured/x``
and ``measured/y``.  The reference is therefore genuinely ambiguous:
the resolver must refuse to guess, keep the candidate detail at debug,
and attach nothing - while genuinely missing references still warn.
"""

import logging
from types import SimpleNamespace

from satpy.readers._uvns_metadata import (
    CoordinateResolver,
    resolve_variable_reference,
)

LOGGER = "satpy.readers._uvns_metadata"


def _record(path, dims, shape, coordinates=None, units=None):
    """Build a VariableRecord stand-in."""
    attrs = {}
    if coordinates is not None:
        attrs["coordinates"] = coordinates
    if units is not None:
        attrs["units"] = units
    return SimpleNamespace(path=path, name=path.rsplit("/", 1)[-1],
                           dimensions=dims, shape=shape, attrs=attrs)


def _resolver(records):
    """Build a CoordinateResolver bound to an in-memory record map."""
    resolver = CoordinateResolver.__new__(CoordinateResolver)
    resolver._records = records
    resolver._referenced_coordinate_paths = set()
    resolver._names = SimpleNamespace(dataset_name=lambda path: path)
    return resolver


def _fci_records():
    """Records mirroring the FCI x/y-per-channel layout."""
    records = {}
    for ch, nx, ny in (("vis_04", 11136, 258), ("ir_105", 5568, 129)):
        records[f"data/{ch}/measured/x"] = _record(
            f"data/{ch}/measured/x", ("x",), (nx,), units="radian",
        )
        records[f"data/{ch}/measured/y"] = _record(
            f"data/{ch}/measured/y", ("y",), (ny,), units="radian",
        )
    records["data/mtg_geos_projection"] = _record(
        "data/mtg_geos_projection", (), (), coordinates="x y",
    )
    return records


def test_ambiguous_reference_refused_silently_at_warning(caplog):
    """Multiple same-named candidates: refuse, warn nothing."""
    records = _fci_records()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        record, status = resolve_variable_reference(
            records, "y", "data/mtg_geos_projection",
        )
    assert record is None
    assert status == "ambiguous"
    assert caplog.records == []


def test_ambiguous_reference_detail_kept_at_debug(caplog):
    """The candidate list must stay visible at DEBUG."""
    records = _fci_records()
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        resolve_variable_reference(
            records, "y", "data/mtg_geos_projection",
        )
    msgs = [r.getMessage() for r in caplog.records
            if "ambiguous" in r.getMessage()]
    assert msgs


def test_projection_variable_resolves_to_nothing_silently(caplog):
    """The scalar projection variable attaches nothing, no warnings."""
    resolver = _resolver(_fci_records())
    source = resolver._records["data/mtg_geos_projection"]
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        names = resolver.resolve(source)
    assert names == ()
    assert caplog.records == []


def test_genuinely_missing_reference_still_warns(caplog):
    """A reference that resolves to nothing at all remains a warning."""
    resolver = _resolver(_fci_records())
    source = _record(
        "data/other", (), (), coordinates="does_not_exist",
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        names = resolver.resolve(source)
    assert names == ()
    assert any("missing coordinate variable" in r.getMessage()
               for r in caplog.records)
