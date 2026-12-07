"""Unittests for NWC SAF MSG (2013) reader."""

from collections import OrderedDict

import h5py
import numpy as np
import pytest
from pytest_lazy_fixtures import lf as lazy_fixture

from satpy.tests.reader_tests.utils import fill_h5
from satpy.tests.utils import RANDOM_GEN

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path_factory

CTYPE_TEST_FRAME = (np.arange(100).reshape(10, 10) / 100. * 20).astype(np.uint8)

_CTTH_HEIGHT_TEST_FRAME = (np.arange(100).reshape(10, 10) / 100. * 80).astype(np.uint8)

CTTH_HEIGHT_TEST_FRAME_RES = _CTTH_HEIGHT_TEST_FRAME.astype(np.float32) * 200 - 2000
CTTH_HEIGHT_TEST_FRAME_RES[0, 0:10] = np.nan
CTTH_HEIGHT_TEST_FRAME_RES[1, 0:3] = np.nan

_CTTH_PRESSURE_TEST_FRAME = (np.arange(100).reshape(10, 10) / 100. * 54).astype(np.uint8)

CTTH_PRESSURE_TEST_FRAME_RES = _CTTH_PRESSURE_TEST_FRAME.astype(np.float32) * 25 - 250
CTTH_PRESSURE_TEST_FRAME_RES[0, 0:10] = np.nan
CTTH_PRESSURE_TEST_FRAME_RES[1, 0:9] = np.nan

_CTTH_TEMPERATURE_TEST_FRAME = (np.arange(100).reshape(10, 10) / 100. * 140).astype(np.uint8)
_CTTH_TEMPERATURE_TEST_FRAME[8, 5] = 255

CTTH_TEMPERATURE_TEST_FRAME_RES = _CTTH_TEMPERATURE_TEST_FRAME.astype(np.float32) * 1.0 + 150
CTTH_TEMPERATURE_TEST_FRAME_RES[8, 5] = np.nan


def _full_disk(max_value, dtype, frame=None):
    """Create a random full disk image with an optional known frame in it."""
    arr = (RANDOM_GEN.random((1856, 3712)) * max_value).astype(dtype)
    if frame is not None:
        arr[1000:1010, 1000:1010] = frame
    return arr


def _fake_ct_contents():
    """Get the contents of a fake cloud type file."""
    contents = {
        "01-PALETTE": {
            "attrs": {
                "CLASS": b"PALETTE",
                "PAL_COLORMODEL": b"RGB",
                "PAL_TYPE": b"DIRECTINDEX",
            },
            "value": np.array(
                [
                    [100, 100, 100],
                    [0, 120, 0],
                    [0, 0, 0],
                    [250, 190, 250],
                    [220, 160, 220],
                    [255, 150, 0],
                    [255, 100, 0],
                    [255, 220, 0],
                    [255, 180, 0],
                    [255, 255, 140],
                    [240, 240, 0],
                    [250, 240, 200],
                    [215, 215, 150],
                    [255, 255, 255],
                    [230, 230, 230],
                    [0, 80, 215],
                    [0, 180, 230],
                    [0, 240, 240],
                    [90, 200, 160],
                    [200, 0, 200],
                    [95, 60, 30],
                ],
                dtype=np.uint8,
            ),
        },
        "02-PALETTE": {
            "attrs": {
                "CLASS": b"PALETTE",
                "PAL_COLORMODEL": b"RGB",
                "PAL_TYPE": b"DIRECTINDEX",
            },
            "value": np.array(
                [[100, 100, 100], [255, 100, 0], [0, 80, 215], [95, 60, 30]], dtype=np.uint8
            ),
        },
        "CT": {
            "attrs": {
                "CLASS": b"IMAGE",
                "ID": b"CT",
                "IMAGE_COLORMODEL": b"RGB",
                "IMAGE_SUBCLASS": b"IMAGE_INDEXED",
                "IMAGE_VERSION": b"1.0",
                "N_COLS": 3712,
                "N_LINES": 1856,
                "OFFSET": 0.0,
                "PALETTE": "<HDF5 object reference> 01-PALETTE",
                "PRODUCT": b"CT__",
                "SCALING_FACTOR": 1.0,
            },
            "value": _full_disk(255, np.uint8, CTYPE_TEST_FRAME),
        },
        "CT_PHASE": {
            "attrs": {
                "CLASS": b"IMAGE",
                "ID": b"CT_PHASE",
                "IMAGE_COLORMODEL": b"RGB",
                "IMAGE_SUBCLASS": b"IMAGE_INDEXED",
                "IMAGE_VERSION": b"1.0",
                "N_COLS": 3712,
                "N_LINES": 1856,
                "OFFSET": 0.0,
                "PALETTE": "<HDF5 object reference> 02-PALETTE",
                "PRODUCT": b"CT__",
                "SCALING_FACTOR": 1.0,
            },
            "value": _full_disk(255, np.uint8),
        },
        "CT_QUALITY": {
            "attrs": {
                "CLASS": b"IMAGE",
                "ID": b"CT_QUALITY",
                "IMAGE_COLORMODEL": b"RGB",
                "IMAGE_SUBCLASS": b"IMAGE_INDEXED",
                "IMAGE_VERSION": b"1.0",
                "N_COLS": 3712,
                "N_LINES": 1856,
                "OFFSET": 0.0,
                "PRODUCT": b"CT__",
                "SCALING_FACTOR": 1.0,
            },
            "value": _full_disk(65535, np.uint16),
        },
        "attrs": {
            "CFAC": 13642337,
            "COFF": 1856,
            "GP_SC_ID": 323,
            "IMAGE_ACQUISITION_TIME": b"201611090800",
            "LFAC": 13642337,
            "LOFF": 1856,
            "NB_PARAMETERS": 3,
            "NC": 3712,
            "NL": 1856,
            "NOMINAL_PRODUCT_TIME": b"201611090814",
            "PACKAGE": b"SAFNWC/MSG",
            "PRODUCT_ALGORITHM_VERSION": b"             2.2",
            "PRODUCT_NAME": b"CT__",
            "PROJECTION_NAME": b"GEOS<+000.0>",
            "REGION_NAME": b"MSG-N",
            "SAF": b"NWC",
            "SGS_PRODUCT_COMPLETENESS": 99,
            "SGS_PRODUCT_QUALITY": 79,
            "SPECTRAL_CHANNEL_ID": 0,
        },
    }

    return OrderedDict(sorted(contents.items(), key=lambda t: t[0]))

def _fake_ctth_contents():
    """Get the contents of a fake cloud top temperature and height file."""
    contents = {
        "01-PALETTE": {
            "attrs": {
                "CLASS": b"PALETTE",
                "PAL_COLORMODEL": b"RGB",
                "PAL_TYPE": b"DIRECTINDEX",
            },
            "value": np.array(
                [
                    [0, 0, 0],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [255, 255, 255],
                    [239, 239, 223],
                    [239, 239, 223],
                    [238, 214, 210],
                    [238, 214, 210],
                    [0, 255, 255],
                    [0, 255, 255],
                    [0, 216, 255],
                    [0, 216, 255],
                    [0, 178, 255],
                    [0, 178, 255],
                    [0, 140, 48],
                    [0, 140, 48],
                    [0, 255, 0],
                    [0, 255, 0],
                    [153, 255, 0],
                    [153, 255, 0],
                    [178, 255, 0],
                    [178, 255, 0],
                    [216, 255, 0],
                    [216, 255, 0],
                    [255, 255, 0],
                    [255, 255, 0],
                    [255, 216, 0],
                    [255, 216, 0],
                    [255, 164, 0],
                    [255, 164, 0],
                    [255, 102, 0],
                    [255, 102, 0],
                    [255, 76, 0],
                    [255, 76, 0],
                    [178, 51, 0],
                    [178, 51, 0],
                    [153, 20, 47],
                    [153, 20, 47],
                    [126, 0, 43],
                    [126, 0, 43],
                    [255, 0, 216],
                    [255, 0, 216],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                    [255, 0, 128],
                ],
                dtype=np.uint8,
            ),
        },
        "02-PALETTE": {
            "attrs": {
                "CLASS": b"PALETTE",
                "PAL_COLORMODEL": b"RGB",
                "PAL_TYPE": b"DIRECTINDEX",
            },
            "value": (RANDOM_GEN.random((128, 3)) * 255).astype(np.uint8),
        },
        "03-PALETTE": {
            "attrs": {
                "CLASS": b"PALETTE",
                "PAL_COLORMODEL": b"RGB",
                "PAL_TYPE": b"DIRECTINDEX",
            },
            "value": (RANDOM_GEN.random((256, 3)) * 255).astype(np.uint8),
        },
        "04-PALETTE": {
            "attrs": {
                "CLASS": b"PALETTE",
                "PAL_COLORMODEL": b"RGB",
                "PAL_TYPE": b"DIRECTINDEX",
            },
            "value": np.array(
                [
                    [78, 119, 145],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [12, 12, 12],
                    [24, 24, 24],
                    [36, 36, 36],
                    [48, 48, 48],
                    [60, 60, 60],
                    [72, 72, 72],
                    [84, 84, 84],
                    [96, 96, 96],
                    [108, 108, 108],
                    [120, 120, 120],
                    [132, 132, 132],
                    [144, 144, 144],
                    [156, 156, 156],
                    [168, 168, 168],
                    [180, 180, 180],
                    [192, 192, 192],
                    [204, 204, 204],
                    [216, 216, 216],
                    [228, 228, 228],
                    [240, 240, 240],
                    [240, 240, 240],
                ],
                dtype=np.uint8,
            ),
        },
        "CTTH_EFFECT": {
            "attrs": {
                "CLASS": b"IMAGE",
                "ID": b"CTTH_EFFECT",
                "IMAGE_COLORMODEL": b"RGB",
                "IMAGE_SUBCLASS": b"IMAGE_INDEXED",
                "IMAGE_VERSION": b"1.0",
                "N_COLS": 3712,
                "N_LINES": 1856,
                "OFFSET": -50.0,
                "PALETTE": "<HDF5 object reference> 04-PALETTE",
                "PRODUCT": b"CTTH",
                "SCALING_FACTOR": 5.0,
            },
            "value": _full_disk(255, np.uint8),
        },
        "CTTH_HEIGHT": {
            "attrs": {
                "CLASS": b"IMAGE",
                "ID": b"CTTH_HEIGHT",
                "IMAGE_COLORMODEL": b"RGB",
                "IMAGE_SUBCLASS": b"IMAGE_INDEXED",
                "IMAGE_VERSION": b"1.0",
                "N_COLS": 3712,
                "N_LINES": 1856,
                "OFFSET": -2000.0,
                "PALETTE": "<HDF5 object reference> 02-PALETTE",
                "PRODUCT": b"CTTH",
                "SCALING_FACTOR": 200.0,
            },
            "value": _full_disk(255, np.uint8, _CTTH_HEIGHT_TEST_FRAME),
        },
        "CTTH_PRESS": {
            "attrs": {
                "CLASS": b"IMAGE",
                "ID": b"CTTH_PRESS",
                "IMAGE_COLORMODEL": b"RGB",
                "IMAGE_SUBCLASS": b"IMAGE_INDEXED",
                "IMAGE_VERSION": b"1.0",
                "N_COLS": 3712,
                "N_LINES": 1856,
                "OFFSET": -250.0,
                "PALETTE": "<HDF5 object reference> 01-PALETTE",
                "PRODUCT": b"CTTH",
                "SCALING_FACTOR": 25.0,
            },
            "value": _full_disk(255, np.uint8, _CTTH_PRESSURE_TEST_FRAME),
        },
        "CTTH_QUALITY": {
            "attrs": {
                "CLASS": b"IMAGE",
                "ID": b"CTTH_QUALITY",
                "IMAGE_COLORMODEL": b"RGB",
                "IMAGE_SUBCLASS": b"IMAGE_INDEXED",
                "IMAGE_VERSION": b"1.0",
                "N_COLS": 3712,
                "N_LINES": 1856,
                "OFFSET": 0.0,
                "PRODUCT": b"CTTH",
                "SCALING_FACTOR": 1.0,
            },
            "value": _full_disk(65535, np.uint16),
        },
        "CTTH_TEMPER": {
            "attrs": {
                "CLASS": b"IMAGE",
                "ID": b"CTTH_TEMPER",
                "IMAGE_COLORMODEL": b"RGB",
                "IMAGE_SUBCLASS": b"IMAGE_INDEXED",
                "IMAGE_VERSION": b"1.0",
                "N_COLS": 3712,
                "N_LINES": 1856,
                "OFFSET": 150.0,
                "PALETTE": "<HDF5 object reference> 03-PALETTE",
                "PRODUCT": b"CTTH",
                "SCALING_FACTOR": 1.0,
            },
            "value": _full_disk(255, np.uint8, _CTTH_TEMPERATURE_TEST_FRAME),
        },
        "attrs": {
            "CFAC": 13642337,
            "COFF": 1856,
            "GP_SC_ID": 323,
            "IMAGE_ACQUISITION_TIME": b"201611090800",
            "LFAC": 13642337,
            "LOFF": 1856,
            "NB_PARAMETERS": 5,
            "NC": 3712,
            "NL": 1856,
            "NOMINAL_PRODUCT_TIME": b"201611090816",
            "PACKAGE": b"SAFNWC/MSG",
            "PRODUCT_ALGORITHM_VERSION": b"             2.2",
            "PRODUCT_NAME": b"CTTH",
            "PROJECTION_NAME": b"GEOS<+000.0>",
            "REGION_NAME": b"MSG-N",
            "SAF": b"NWC",
            "SGS_PRODUCT_COMPLETENESS": 87,
            "SGS_PRODUCT_QUALITY": 69,
            "SPECTRAL_CHANNEL_ID": 0,
        },
    }

    return OrderedDict(sorted(contents.items(), key=lambda t: t[0]))

PROJ_KM = {
    "gdal_projection": "+proj=geos +a=6378.137000 +b=6356.752300 +lon_0=0.000000 +h=35785.863000",
    "gdal_xgeo_up_left": -5569500.0,
    "gdal_ygeo_up_left": 5437500.0,
    "gdal_xgeo_low_right": 5566500.0,
    "gdal_ygeo_low_right": 2653500.0,
}
PROJ = {
    "gdal_projection": "+proj=geos +a=6378137.000 +b=6356752.300 +lon_0=0.000000 +h=35785863.000",
    "gdal_xgeo_up_left": -5569500.0,
    "gdal_ygeo_up_left": 5437500.0,
    "gdal_xgeo_low_right": 5566500.0,
    "gdal_ygeo_low_right": 2653500.0,
}

AREA_DEF_DICT = {
    "proj_dict": {"proj": "geos", "lon_0": 0, "h": 35785831, "x_0": 0, "y_0": 0,
                  "a": 6378169, "b": 6356583.8, "units": "m", "no_defs": None, "type": "crs"},
    "area_id": "MSG-N",
    "x_size": 3712,
    "y_size": 1856,
    "area_extent": (-5570248.2825, 1501.0099, 5567247.8793, 5570247.8784)
}


def _cut_h5_object_ref(root, attr):
    if isinstance(attr, str) and attr.startswith("<HDF5 object reference>"):
        return root[attr[24:]].ref
    return attr


def _write_fake_file(filename, contents):
    with h5py.File(filename, mode="w") as h5f:
        fill_h5(h5f, contents, attr_processor=_cut_h5_object_ref)
        for attr, val in contents["attrs"].items():
            h5f.attrs[attr] = val
    return filename


@pytest.fixture(scope="module")
def ct_file(tmp_path_factory):
    """Create a fake NWCSAF cloud type file."""
    filename = tmp_path_factory.mktemp("nwcsaf_msg") / "SAFNWC_MSG3_CT___201611090800_MSG-N_______.PLAX.CTTH.0.h5"
    return _write_fake_file(filename, _fake_ct_contents())


@pytest.fixture(scope="module")
def ctth_file(tmp_path_factory):
    """Create a fake NWCSAF cloud top temperature and height file."""
    filename = tmp_path_factory.mktemp("nwcsaf_msg") / "SAFNWC_MSG3_CTTH_201611090800_MSG-N_______.PLAX.CTTH.0.h5"
    return _write_fake_file(filename, _fake_ctth_contents())


def test_get_area_def(ct_file):
    """Get the area definition."""
    from pyproj import CRS

    from satpy.readers.nwcsaf_msg2013_hdf5 import Hdf5NWCSAF
    from satpy.tests.utils import make_dataid

    dsid = make_dataid(name="ct")
    test = Hdf5NWCSAF(ct_file, {}, {})

    area_def = test.get_area_def(dsid)

    np.testing.assert_allclose(area_def.area_extent, AREA_DEF_DICT["area_extent"], rtol=0, atol=1e-4)

    expected_crs = CRS(AREA_DEF_DICT["proj_dict"])
    assert expected_crs == area_def.crs

    assert AREA_DEF_DICT["x_size"] == area_def.width
    assert AREA_DEF_DICT["y_size"] == area_def.height

    assert AREA_DEF_DICT["area_id"] == area_def.area_id


@pytest.mark.parametrize(
    ("filename", "name", "file_key", "dtype", "expected_frame"),
    [
        (lazy_fixture("ct_file"), "ct", "CT", np.uint8, CTYPE_TEST_FRAME),
        (lazy_fixture("ctth_file"), "ctth_alti", "CTTH_HEIGHT", np.float32, CTTH_HEIGHT_TEST_FRAME_RES),
        (lazy_fixture("ctth_file"), "ctth_pres", "CTTH_PRESS", np.float32, CTTH_PRESSURE_TEST_FRAME_RES),
        (lazy_fixture("ctth_file"), "ctth_tempe", "CTTH_TEMPER", np.float32, CTTH_TEMPERATURE_TEST_FRAME_RES),
    ],
)
def test_get_dataset(filename, name, file_key, dtype, expected_frame):
    """Retrieve datasets from a NWCSAF msgv2013 hdf5 file."""
    from satpy.readers.nwcsaf_msg2013_hdf5 import Hdf5NWCSAF
    from satpy.tests.utils import make_dataid

    test = Hdf5NWCSAF(filename, {}, {})
    ds = test.get_dataset(make_dataid(name=name), {"file_key": file_key})
    assert ds.shape == (1856, 3712)
    assert ds.dtype == dtype
    np.testing.assert_allclose(ds.data[1000:1010, 1000:1010].compute(), expected_frame)
