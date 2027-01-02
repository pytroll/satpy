"""Tests that composites ask for the bands that their reader provides."""

import pytest

from satpy._config import config_search_paths
from satpy.composites.config_loader import load_compositor_configs_for_sensors
from satpy.readers.core.loading import load_reader


def _bands(sensor, reader, composite):
    """Get the central wavelength of each band that a composite asks for by name."""
    comps, _ = load_compositor_configs_for_sensors([sensor])
    comp = next(comp for data_id, comp in comps[sensor].items() if data_id["name"] == composite)
    names = [prereq["name"] for prereq in comp.attrs["prerequisites"]]
    ids = load_reader(config_search_paths(f"readers/{reader}.yaml")).all_ids
    wavelengths = {data_id["name"]: data_id["wavelength"].central for data_id in ids if data_id.get("wavelength")}
    return [wavelengths.get(name) for name in names]


@pytest.mark.parametrize(
    ("sensor", "reader", "composite", "expected"),
    [
        ("mersi-rm", "mersi_rm_l1b", "natural_color", [1.638, 0.862, 0.648]),
        ("mersi-rm", "mersi_rm_l1b", "cloudtop", [3.809, 10.736, 12.019]),
        ("mersi-rm", "mersi_rm_l1b", "day_microphysics", [0.862, 3.809, 10.736]),
        ("ami", "ami_l1b", "colorized_ir_clouds", [10.35]),
    ],
)
def test_composite_bands(sensor, reader, composite, expected):
    """Test that the bands exist in the reader and have the intended wavelength."""
    assert _bands(sensor, reader, composite) == expected
