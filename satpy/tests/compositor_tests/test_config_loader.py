
"""Tests for compositor config handling."""

import pytest

import satpy


def test_bad_sensor_yaml_configs(tmp_path):
    """Test composite YAML file with no sensor isn't loaded.

    But the bad YAML also shouldn't crash composite configuration loading.

    """
    from satpy.composites.config_loader import load_compositor_configs_for_sensors

    comp_dir = tmp_path / "composites"
    comp_dir.mkdir()
    comp_yaml = comp_dir / "fake_sensor.yaml"
    with satpy.config.set(config_path=[tmp_path]):
        _create_fake_composite_config(comp_yaml)

        # no sensor_name in YAML, quietly ignored
        comps, _ = load_compositor_configs_for_sensors(["fake_sensor"])
        assert "fake_sensor" in comps
        assert "fake_composite" not in comps["fake_sensor"]


@pytest.mark.parametrize("sensor_name", ["visir", "seviri"])
def test_circular_sensor_dependency_self(tmp_path, sensor_name):
    """Test that a composite YAML referencing itself raises ValueError instead of RecursionError."""
    from satpy.composites.config_loader import load_compositor_configs_for_sensor

    comp_dir = tmp_path / "composites"
    comp_dir.mkdir()
    (comp_dir / "visir.yaml").write_text("sensor_name: visir/seviri\n", encoding="utf-8")

    with satpy.config.set(config_path=[tmp_path]):
        with pytest.raises(ValueError, match=r"Circular sensor dependency.*visir -> visir"):
            load_compositor_configs_for_sensor(sensor_name)

    # Loading valid built-in config afterwards must still succeed (no leaked state).
    comps, _, _ = load_compositor_configs_for_sensor(sensor_name)
    assert comps


def test_circular_sensor_dependency_mutual(tmp_path):
    """Test that mutually cyclic sensor_name configs raise ValueError instead of RecursionError."""
    from satpy.composites.config_loader import load_compositor_configs_for_sensor

    comp_dir = tmp_path / "composites"
    comp_dir.mkdir()
    (comp_dir / "sensor_a.yaml").write_text("sensor_name: sensor_b/sensor_a\n", encoding="utf-8")
    (comp_dir / "sensor_b.yaml").write_text("sensor_name: sensor_a/sensor_b\n", encoding="utf-8")

    with satpy.config.set(config_path=[tmp_path]):
        with pytest.raises(ValueError, match=r"Circular sensor dependency.*sensor_a -> sensor_b -> sensor_a"):
            load_compositor_configs_for_sensor("sensor_a")


def test_multilevel_sensor_dependency_not_circular(tmp_path):
    """Test that valid multi-level sensor inheritance does not trigger false cycle detection."""
    from satpy.composites.config_loader import load_compositor_configs_for_sensor

    comp_dir = tmp_path / "composites"
    comp_dir.mkdir()
    (comp_dir / "base_s.yaml").write_text("sensor_name: base_s\n", encoding="utf-8")
    (comp_dir / "mid_s.yaml").write_text("sensor_name: base_s/mid_s\n", encoding="utf-8")
    (comp_dir / "leaf_s.yaml").write_text("sensor_name: base_s/mid_s/leaf_s\n", encoding="utf-8")

    with satpy.config.set(config_path=[tmp_path]):
        comps, mods, _ = load_compositor_configs_for_sensor("leaf_s")
        assert comps == {}
        assert mods == {}


def _create_fake_composite_config(yaml_filename: str):
    import yaml

    from satpy.composites.aux_data import StaticImageCompositor

    with open(yaml_filename, "w") as comp_file:
        yaml.dump({
            "composites": {
                "fake_composite": {
                    "compositor": StaticImageCompositor,
                    "url": "http://example.com/image.png",
                },
            },
        },
            comp_file,
        )
