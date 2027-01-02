"""Tests for the composites of the Landsat sensors.

The composites are generated through a Scene from the synthetic granules of the reader tests, and compared to the
values computed from the bands they should use.
"""

import contextlib
import warnings
from unittest import mock

import numpy as np
import pytest

from satpy import DataQuery, Scene
from satpy.enhancements.enhancer import get_enhanced_image
from satpy.tests.reader_tests.test_landsat import PRODUCTS, LandsatFiles

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path_factory
# - request

PRODUCTS_BY_ID = {product.id: product for product in PRODUCTS}
L2_IDS = [product.id for product in PRODUCTS if product.level == 2]

OLI_BANDS = {"blue": "B2", "green": "B3", "red": "B4", "nir": "B5", "swir1": "B6", "swir2": "B7", "thermal": "B10"}
TM_BANDS = {"blue": "B1", "green": "B2", "red": "B3", "nir": "B4", "swir1": "B5", "swir2": "B7", "thermal": "B6"}
# Band names by product id
BANDS = {"oli_tirs_l1": OLI_BANDS,
         "oli_tirs_l2": OLI_BANDS,
         "etm_l1": TM_BANDS | {"thermal": "B6_VCID_1"},
         "etm_l2": TM_BANDS,
         "tm_l1": TM_BANDS,
         "tm_l2": TM_BANDS,
         "mss_l1_landsat1": {"green": "B4", "red": "B5", "nir": "B7"},
         "mss_l1_landsat4": {"green": "B1", "red": "B2", "nir": "B4"}}

# Composites by name, without the "_l2" suffix, and the bands they use
RGBS = {"true_color": ("red", "green", "blue"),
        "natural_color": ("swir1", "nir", "red"),
        "urban_color": ("swir2", "swir1", "red"),
        "false_color": ("nir", "red", "green")}
# Spectral indices: (a - b) / (a + b)
INDICES = {"ndvi": ("nir", "red"),
           "ndmi": ("nir", "swir1"),
           "ndwi": ("green", "nir")}
SNOW = ("ndsi", "ndsi_with_true_color")
# Composites for level 1 data only, without the Rayleigh correction
UNCORRECTED_RGBS = {"true_color_uncorr": ("red", "green", "blue")}
RAW_RGBS = {"true_color_raw": ("red", "green", "blue"),
            "green_snow": ("swir1", "red", "thermal")}
OVERVIEWS = {"overview": ("red", "nir", "thermal"),
             "overview_raw": ("red", "nir", "thermal")}

AEROSOL_TYPES = {"true_color": "rayleigh_only"} | {
    f"true_color_{name}": f"{name}_aerosol"
    for name in ("antarctic", "continental_average", "continental_clean", "continental_polluted", "desert",
                 "marine_clean", "marine_polluted", "marine_tropical", "rural", "urban")}

# The bands of all the RGB composites above
RGB_ROLES = {name: RGBS["true_color"] for name in AEROSOL_TYPES} | RGBS | UNCORRECTED_RGBS | RAW_RGBS | OVERVIEWS

# The corrections which the composites for level 1 data can apply to the bands
ALL_CORRECTIONS = ("sunz", "rayleigh")
SUNZ_MODIFIER = "effective_solar_pathlength_corrected"
# The Rayleigh correction applied by the fake pyspectral class
RAYLEIGH_REFLECTANCE = 3
RAYLEIGH_ROLES = ("red", "green", "blue")


def _composite_names(product_id):
    """Get the names of the Landsat-specific composites expected for a product."""
    if product_id.startswith("mss"):
        return {"false_color", "ndvi", "ndwi"}
    if product_id in L2_IDS:
        return {_l2_name(name) for name in (*RGBS, *INDICES, *SNOW)}
    names = {*RGBS, *INDICES, *SNOW, *UNCORRECTED_RGBS, *RAW_RGBS}
    return names | (set(AEROSOL_TYPES) if product_id == "oli_tirs_l1" else set(OVERVIEWS))


def _l2_name(name):
    return "ndsi_l2_with_true_color_l2" if name == "ndsi_with_true_color" else f"{name}_l2"


def _cases(composites):
    """Parametrize a test by the products and those of ``composites`` which they have."""
    return pytest.mark.parametrize(
        ("product_id", "name"),
        [pytest.param(product_id, name, id=f"{product_id}-{name}")
         for product_id in BANDS for name in composites
         if {name, _l2_name(name)} & _composite_names(product_id)])


@pytest.fixture(scope="module")
def make_scene(tmp_path_factory):
    """Get a function creating a Scene with the whole granule of a product, which is written only on first use."""
    granules = {}

    def _make_scene(product_id):
        product = PRODUCTS_BY_ID[product_id]
        if product_id not in granules:
            granules[product_id] = LandsatFiles(product, tmp_path_factory.mktemp(product_id))
        return Scene(reader=product.reader, filenames=granules[product_id].all_paths)

    return _make_scene


@pytest.fixture(autouse=True)
def fake_rayleigh():
    """Replace the pyspectral Rayleigh correction, which needs to download data, by a constant."""
    with mock.patch("pyspectral.rayleigh.Rayleigh") as rayleigh:
        rayleigh.return_value.get_reflectance.side_effect = (
            lambda sunz, satz, azidiff, band, redband: redband * 0 + RAYLEIGH_REFLECTANCE)
        yield rayleigh


@contextlib.contextmanager
def _no_deprecated_calibration():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The 'reflectance' calibration for Landsat L1")
        yield


def _load_composite(scn, product_id, name):
    """Load the composite, which has a different name for level 2 data."""
    name = _l2_name(name) if product_id in L2_IDS else name
    with _no_deprecated_calibration():
        scn.load([name])
    return scn[name]


def _expected_band(scn, product_id, role, corrections=ALL_CORRECTIONS):
    """Get the values of a band with the ``corrections`` expected in the composite, if they apply to the band."""
    name = BANDS[product_id][role]
    if role == "thermal":
        query = DataQuery(name=name, calibration="brightness_temperature")
    elif product_id in L2_IDS:
        # The surface reflectance must be used as it is in the files
        query = DataQuery(name=name, calibration="reflectance")
    else:
        query = DataQuery(name=name, calibration="unnormalized_reflectance",
                          modifiers=(SUNZ_MODIFIER,) if "sunz" in corrections else ())
    scn.load([query])
    data = scn[query].values
    has_rayleigh = "rayleigh" in corrections and role in RAYLEIGH_ROLES and product_id.endswith("_l1")
    return data - RAYLEIGH_REFLECTANCE if has_rayleigh else data


def _expected_ratio(scn, product_id, roles):
    first, second = (_expected_band(scn, product_id, role) for role in roles)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (first - second) / (first + second)


def _check_rgb(scn, product_id, name, corrections=ALL_CORRECTIONS):
    rgb = _load_composite(scn, product_id, name)
    assert list(rgb["bands"].values) == ["R", "G", "B"]
    for channel, role in zip(rgb.transpose("bands", "y", "x").values, RGB_ROLES[name], strict=True):
        np.testing.assert_allclose(channel, _expected_band(scn, product_id, role, corrections), rtol=1e-5)


@pytest.mark.parametrize("product_id", BANDS)
def test_available_composites(product_id, make_scene):
    """Test that the composites for the level of the product are available, and those for the other level aren't."""
    available = set(make_scene(product_id).available_composite_names())
    expected = _composite_names(product_id)
    assert expected <= available

    all_names = set().union(*(_composite_names(other_id) for other_id in BANDS))
    other_level = {name for name in all_names if ("_l2" in name) != (product_id in L2_IDS)}
    assert not other_level & available


@_cases(RGBS)
def test_rgb(product_id, name, make_scene):
    """Test the bands and the corrections of the RGB composites."""
    _check_rgb(make_scene(product_id), product_id, name)


@_cases(UNCORRECTED_RGBS)
def test_rgb_without_rayleigh_correction(product_id, name, make_scene):
    """Test the RGB composites with only the Sun angle correction."""
    _check_rgb(make_scene(product_id), product_id, name, corrections=("sunz",))


@_cases(RAW_RGBS)
def test_raw_rgb(product_id, name, make_scene):
    """Test the RGB composites without corrections."""
    _check_rgb(make_scene(product_id), product_id, name, corrections=())


@_cases(OVERVIEWS)
def test_overview(product_id, name, make_scene):
    """Test that the overview uses the red band, which the generic recipe doesn't select for TM and ETM+."""
    _check_rgb(make_scene(product_id), product_id, name, corrections=("sunz",) if name == "overview" else ())


@_cases(INDICES)
def test_index(product_id, name, make_scene):
    """Test the values of the spectral indices and that their palette is applied."""
    scn = make_scene(product_id)
    index = _load_composite(scn, product_id, name)
    # The differences of similar bands lose some of the float32 precision
    np.testing.assert_allclose(index.squeeze().values, _expected_ratio(scn, product_id, INDICES[name]),
                               rtol=1e-3, atol=1e-5)
    # Without the palette the image would be greyscale ("L")
    assert get_enhanced_image(index).mode == ("P" if name == "ndvi" else "RGB")


@_cases(("ndsi",))
def test_snow_index(product_id, name, make_scene):
    """Test that only the snow is visible in the snow index, in a single color."""
    scn = make_scene(product_id)
    ndsi = _load_composite(scn, product_id, name)
    is_snow = _expected_ratio(scn, product_id, ("green", "swir1")) > 0.42
    assert is_snow.any()
    np.testing.assert_array_equal(ndsi.sel(bands="A").values == 1, is_snow)

    image = get_enhanced_image(ndsi)
    assert image.mode == "RGBA"
    snow_color = image.data.transpose("y", "x", "bands").values[is_snow]
    np.testing.assert_allclose(snow_color, np.broadcast_to([0, 240 / 255, 240 / 255, 1], snow_color.shape), atol=0.01)


@_cases(("ndsi_with_true_color",))
def test_snow_index_with_true_color(product_id, name, make_scene):
    """Test that the snow is drawn over the true color image, without stretching the result."""
    scn = make_scene(product_id)
    composite = _load_composite(scn, product_id, name)
    true_color = get_enhanced_image(_load_composite(scn, product_id, "true_color")).data
    is_snow = _expected_ratio(scn, product_id, ("green", "swir1")) > 0.42
    is_background = ~is_snow & np.isfinite(true_color.values).all(axis=true_color.dims.index("bands"))

    image = get_enhanced_image(composite).data.transpose("y", "x", "bands").values[..., :3]
    background = true_color.transpose("y", "x", "bands").values
    np.testing.assert_allclose(image[is_background], np.clip(background[is_background], 0, 1), atol=1e-5)
    np.testing.assert_allclose(image[is_snow],
                               np.broadcast_to([0, 240 / 255, 240 / 255], image[is_snow].shape), atol=0.01)


@pytest.mark.parametrize(("name", "aerosol_type"), AEROSOL_TYPES.items())
def test_oli_tirs_aerosol_types(name, aerosol_type, make_scene, fake_rayleigh):
    """Test the true color composites with the different aerosol types."""
    _check_rgb(make_scene("oli_tirs_l1"), "oli_tirs_l1", name)
    assert {call.kwargs["aerosol_type"] for call in fake_rayleigh.call_args_list} == {aerosol_type}
