"""Test objects in writers init module."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "read_writer_config",
        "load_writer_configs",
        "load_writer",
        "configs_for_writer",
        "available_writers",
        "add_overlay",
        "add_text",
        "add_logo",
        "add_scale",
        "add_decorate",
        "get_enhanced_image",
        "split_results",
        "group_results_by_output_file",
        "compute_writer_results",
        "Writer",
        "ImageWriter",
    ],
)
def test_removed_imports(name: str):
    """Moved writer names are unavailable through the package."""
    from satpy import writers

    with pytest.raises(AttributeError, match=name):
        getattr(writers, name)
