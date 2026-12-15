"""Tests for duplicate dimension rectification on the fallback read path."""
from satpy.readers.uvns import UVNSFileHandler

dedup = UVNSFileHandler._deduplicate_dimension_names


def test_unique_dims_unchanged():
    """Dimensions that are already distinct pass through untouched."""
    dims = ("y", "x")
    assert dedup(dims) == dims


def test_duplicates_made_distinct():
    """Repeated dimensions are renamed so every name is unique."""
    dims = ("scanline", "ground_pixel", "level", "level")
    out = dedup(dims)
    assert len(out) == len(dims)
    assert len(set(out)) == len(out)
    assert out[0] == "scanline"
    assert out[1] == "ground_pixel"
    assert out[2].startswith("level")
    assert out[3].startswith("level")
    assert out[2] != out[3]


def test_multiple_duplicates_all_renamed():
    """Every occurrence of a repeated dimension is renamed distinctly."""
    out = dedup(("a", "a", "a", "b"))
    assert len(out) == 4
    assert len(set(out)) == 4
    assert out[3] == "b"


def test_single_duplicate_pair():
    """Covariance-style ('level', 'level') becomes two distinct names."""
    out = dedup(("level", "level"))
    assert len(set(out)) == 2
