"""Tests for removal of old reader module paths."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "abi_base",
        "eum_base",
        "fci_base",
        "file_handlers",
        "fy4_base",
        "hdf4_utils",
        "hdf5_utils",
        "hdfeos_base",
        "hrit_base",
        "li_base_nc",
        "netcdf_utils",
        "seviri_base",
        "utils",
        "viirs_atms_sdr_base",
        "xmlformat",
        "yaml_reader",
    ],
)
def test_removed_reader_module(name):
    """The old reader module paths no longer resolve."""
    module = f"satpy.readers.{name}"
    with pytest.raises(ModuleNotFoundError) as exc_info:
        import_module(module)
    assert exc_info.value.name == module
