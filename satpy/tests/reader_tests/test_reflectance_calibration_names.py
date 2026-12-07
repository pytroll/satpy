"""Tests for public reflectance calibration names."""

import pytest

from satpy.readers.core.config import configs_for_reader
from satpy.readers.core.loading import load_reader


@pytest.mark.parametrize("name", ["abi_l1b", "seviri_l1b_nc", "fci_l1c_nc", "agri_fy4b_l1", "mersi3_l1b"])
def test_legacy_reflectance_alias_is_not_advertised(name):
    """Readers with unnormalized reflectance no longer advertise its old alias."""
    reader = load_reader(next(configs_for_reader(name)))
    calibrations = {key["calibration"].name for key in reader.all_dataset_ids if "calibration" in key}
    assert "unnormalized_reflectance" in calibrations
    assert "reflectance" not in calibrations


def test_landsat_surface_reflectance_stays_available():
    """Landsat Level 2 surface reflectance keeps its calibration name."""
    reader = load_reader(next(configs_for_reader("oli_tirs_l2_tif")))
    assert any("calibration" in key and key["calibration"].name == "reflectance" for key in reader.all_dataset_ids)


def test_fci_low_level_moisture_can_find_reflective_bands():
    """Both prerequisites of the FCI moisture composite resolve after migration."""
    from satpy.composites.config_loader import load_compositor_configs_for_sensor

    reader = load_reader(next(configs_for_reader("fci_l1c_nc")))
    compositors, _, _ = load_compositor_configs_for_sensor("fci")
    recipe = next(comp for key, comp in compositors.items() if key["name"] == "essl_low_level_moisture")
    prerequisites = recipe.attrs["prerequisites"]
    assert len(prerequisites) == 2
    for prerequisite in prerequisites:
        candidates = prerequisite.filter_dataids(reader.all_dataset_ids)
        assert any(key["calibration"].name == "unnormalized_reflectance" for key in candidates)


def test_mersi3_uses_the_reflectance_coefficients(tmp_path):
    """The migrated MERSI-3 band is calibrated from counts."""
    import h5py
    import numpy as np

    from satpy.readers.mersi_l1b import MERSIL1B

    filename = tmp_path / "mersi3.h5"
    with h5py.File(filename, "w") as data_file:
        data_file.attrs["Satellite Name"] = np.bytes_("FY-3F")
        data_file["Data/EV_1KM_RefSB"] = np.full((1, 2, 2), 3, dtype=np.uint16)
        coefficients = np.zeros((5, 3), dtype=np.float32)
        coefficients[4] = [1, 2, 0]
        data_file["Calibration/VIS_Cal_Coeff"] = coefficients

    reader = load_reader(next(configs_for_reader("mersi3_l1b")))
    key = next(key for key in reader.all_dataset_ids
               if key["name"] == "5" and key.get("calibration") == "unnormalized_reflectance")
    handler = MERSIL1B(str(filename), {}, {"rows_per_scan": 10})
    dataset = handler.get_dataset(key, reader.all_ids[key])
    np.testing.assert_array_equal(dataset.values, np.full((2, 2), 7))
