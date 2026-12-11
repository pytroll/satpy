"""Tests for the packaging metadata in ``pyproject.toml``."""

import re
import tomllib
from pathlib import Path

import pytest

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
# Extras that are only meant for developers and not part of "all"
NON_USER_EXTRAS = {"all", "doc", "tests", "dev"}


@pytest.fixture(scope="module")
def optional_dependencies():
    """Get the optional dependencies table from the source tree's pyproject.toml."""
    if not PYPROJECT.is_file():
        pytest.skip("pyproject.toml is not available (not running from a source checkout)")
    with PYPROJECT.open("rb") as pyproject_file:
        return tomllib.load(pyproject_file)["project"]["optional-dependencies"]


def test_all_extra_includes_every_user_extra(optional_dependencies):
    """Check that the ``all`` extra exists and pulls in every user-facing extra."""
    assert "all" in optional_dependencies
    included = set()
    for requirement in optional_dependencies["all"]:
        match = re.fullmatch(r"satpy\[(?P<extras>[^\]]+)\]", requirement.replace(" ", ""))
        assert match is not None, f"'all' should only reference other satpy extras, got {requirement!r}"
        included.update(match.group("extras").split(","))
    expected = set(optional_dependencies) - NON_USER_EXTRAS
    assert sorted(expected - included) == []
    assert sorted(included - expected) == []
