"""Tests for recovering compound (structured) attributes in the UVNS reader."""
import numpy as np
import pytest

from satpy.readers.uvns import _coerce_attribute, _read_raw_attribute

netCDF4 = pytest.importorskip("netCDF4")
h5py = pytest.importorskip("h5py")

DTYPE = np.dtype([("a", "<i4"), ("b", "<f4")])


def _make_file_with_compound_attrs(tmp_path):
    """Create a netCDF4 file whose variable carries compound attributes."""
    path = tmp_path / "compound_attrs.nc"
    dataset = netCDF4.Dataset(str(path), "w")
    group = dataset.createGroup("G")
    group.createDimension("x", 4)
    group.createVariable("v", "f4", ("x",))
    dataset.close()
    with h5py.File(str(path), "a") as h5f:
        h5f["G/v"].attrs["units"] = np.array([(7, 2.5)], dtype=DTYPE)
        h5f["G/v"].attrs["comment"] = np.array([(1, 0.5), (2, 1.5)], dtype=DTYPE)
        h5f["G/v"].attrs["label"] = b"plain"
    return str(path)


def test_coerce_scalar_record():
    """Structured scalar attributes become dicts."""
    value = np.array([(7, 2.5)], dtype=DTYPE).reshape(())
    assert _coerce_attribute(value) == {"a": 7, "b": 2.5}


def test_coerce_void_record():
    """np.void record values become dicts."""
    value = np.array([(7, 2.5)], dtype=DTYPE)[0]
    assert _coerce_attribute(value) == {"a": 7, "b": 2.5}


def test_coerce_record_array():
    """Structured arrays become lists of dicts."""
    value = np.array([(1, 0.5), (2, 1.5)], dtype=DTYPE)
    assert _coerce_attribute(value) == [{"a": 1, "b": 0.5}, {"a": 2, "b": 1.5}]


def test_coerce_scalars_and_strings():
    """Bytes decode to str; scalars pass through."""
    assert _coerce_attribute(b"hi") == "hi"
    assert _coerce_attribute("hi") == "hi"
    assert _coerce_attribute(np.float32(1.5)) == 1.5
    assert _coerce_attribute([b"x", "y"]) == ["x", "y"]


def test_netCDF4_refuses_compound_attribute(tmp_path):
    """netCDF4 cannot decode compound attributes."""
    path = _make_file_with_compound_attrs(tmp_path)
    dataset = netCDF4.Dataset(path)
    variable = dataset.groups["G"].variables["v"]
    with pytest.raises((KeyError, AttributeError, OSError)):
        variable.getncattr("units")
    dataset.close()


def test_raw_read_recovers_compound_attributes(tmp_path):
    """h5py recovers what netCDF4 refuses."""
    path = _make_file_with_compound_attrs(tmp_path)
    assert _read_raw_attribute(path, "G/v", "units") == [{"a": 7, "b": 2.5}]
    assert _read_raw_attribute(path, "G/v", "comment") == [
        {"a": 1, "b": 0.5},
        {"a": 2, "b": 1.5},
    ]
    assert _read_raw_attribute(path, "G/v", "label") == "plain"
    assert _read_raw_attribute(path, "G/v", "missing") is None
    assert _read_raw_attribute(path, "NOPE/v", "units") is None
