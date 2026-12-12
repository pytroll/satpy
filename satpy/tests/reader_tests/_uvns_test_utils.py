"""Shared scaffolding for UVNS wavelength test modules.

The Sentinel-4 and Sentinel-5 wavelength test modules historically kept
byte-identical copies of the file-handler stub and the variable-record
factory. Both live here so the mission modules only contain
mission-specific test logic.
"""

from __future__ import annotations

from satpy.readers.uvns import VariableRecord


class FakeFileHandler:
    """Minimal file-handler stub used by UVNS wavelength tests."""

    def __init__(self, records, datasets, file_type="uvns_l1"):
        """Store test records and datasets."""
        self._records = records
        self._datasets = datasets
        self.filetype_info = {"file_type": file_type}

    def __getitem__(self, key):
        """Return a dataset by key."""
        return self._datasets[key]


def make_record(
    path,
    *,
    dimensions=("y", "x"),
    shape=(10, 20),
    attrs=None,
    is_compound=False,
):
    """Create a minimal VariableRecord for UVNS tests."""
    return VariableRecord(
        path=path,
        name=path.rsplit("/", 1)[-1],
        dataset_name=path.replace("/", "__"),
        dimensions=dimensions,
        shape=shape,
        dtype="float32",
        attrs=attrs or {},
        is_compound=is_compound,
    )
