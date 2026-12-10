"""Common utilities for writing LI L2 test files.

The written files follow the structure of the operational product files: groups, dimensions, variables
(including the ones the reader doesn't use), attributes and global attributes. Only the data are invented,
with small dimension sizes.
"""

import datetime as dt

import netCDF4
import numpy as np

# Sizes of the written test files, kept small on purpose.
# Number of events per sector in the LE and LEF files, in the order the sectors are written in those files:
LE_SECTOR_EVENTS = {"north": 20, "east": 24, "west": 16, "south": 12}
LEF_SECTOR_EVENTS = {"north": 20, "south": 12, "east": 24, "west": 16}
NUM_L1B_CHUNKS = 5
NUM_GROUPS = 20
NUM_FLASHES = 20
NUM_PIXELS = 100

# Seed of the random data written in the files:
DEFAULT_SEED = 0

EPOCH = dt.datetime(2000, 1, 1)
START_TIME = dt.datetime(2026, 1, 15, 12, 0, 0)
PROCESSING_TIME = START_TIME + dt.timedelta(seconds=25)
REPEAT_CYCLE_IN_DAY = 72
COUNT_IN_REPEAT_CYCLE = 3
# Epoch time and maximum time offset (in seconds) of the events in the LE and LEF sectors:
LE_EPOCH_TIME = START_TIME + dt.timedelta(milliseconds=123)
LE_MAX_TIME_OFFSET = 600.0

NUM_L2_FILTERS = 17
L2_FILTER_NAMES = ("G_L2Part G_L2SaturRad G_L2RelSobel G_L2DTPeaks G_L2Rad G_L2Size G_L2QA G_L2EarlyRej "
                   "F_L2SingleGroups F_L2Groups F_L2Foot F_L2TimeCorr F_L2DistCorr F_L2AvgRelSobel F_L2Rejection "
                   "F_ReIntroduction F_DuplicateFlash")

# mapping of netcdf type code to numpy data type:
TYPE_MAP = {
    "i1": np.int8,
    "i2": np.int16,
    "i4": np.int32,
    "i8": np.int64,
    "u1": np.uint8,
    "u2": np.uint16,
    "u4": np.uint32,
    "u8": np.uint64,
    "f4": np.float32,
    "f8": np.float64,
}

# Name and values of the enumeration type used for the auxiliary dataset status:
AUX_STATUS_ENUM_NAME = "auxiliary_dataset_status_type"
AUX_STATUS_ENUM = {"OK": 0, "out_of_validity_time": 1, "not_available": 2}

# Keys of the variable descriptions that are not written as attributes:
NON_ATTRIBUTE_KEYS = ("path", "format", "shape", "default_data", "fill_value", "registered")


def _seconds_since_epoch(time):
    return (time - EPOCH).total_seconds()


def _rand_type(rng, num, dtype):
    return rng.integers(low=np.iinfo(dtype).min, high=np.iinfo(dtype).max - 1, size=num, dtype=dtype)


def _warning_variable(long_name, shape=(), value=0):
    return {
        "format": "i1",
        "shape": shape,
        "long_name": long_name,
        "default_data": lambda: value,
    }


def auxiliary_dataset_variables(group=None):
    """Define the auxiliary dataset variables found in all the operational LI L2 files.

    These variables are not used by the reader, so they are not registered as datasets.

    Args:
        group: Group of the variables. The products with variables in the root group (``None``) and the
            ones with these variables in a group (LE and LEF) have a slightly different layout: in the latter, the
            status comes first and the identifier has no attributes.
    """
    status = {
        "format": "enum",
        "shape": ("auxiliary_dataset",),
        "long_name": "Status of auxiliary dataset",
        "meaning": "0 = OK, 1 = out_of_validity_time, 2 = not_available",
        "registered": False,
        "default_data": lambda: np.array([AUX_STATUS_ENUM["OK"], AUX_STATUS_ENUM["not_available"]], dtype=np.int8),
    }
    identifier = {
        "format": "str",
        "shape": ("auxiliary_dataset",),
        "registered": False,
        "default_data": lambda: np.array(["CM__L2-PROC_MTI1+LI_20260101000000_test.nc",
                                          "CM__L2-PIXEL-AREA_MTI1+LI_20260101000000_test.nc"], dtype=object),
    }
    if group is not None:
        return {"auxiliary_dataset_status": {**status, "path": group},
                "auxiliary_dataset_identifier": {**identifier, "path": group}}
    identifier["long_name"] = "Auxiliary dataset identifier"
    identifier["title"] = "Identifier of auxiliary dataset or type of auxiliary dataset used to produce this product"
    return {"auxiliary_dataset_identifier": identifier, "auxiliary_dataset_status": status}


def auxiliary_dataset_dimensions():
    """Define the dimensions used by the auxiliary dataset variables."""
    return {"enumtype_dim": 1, "auxiliary_dataset": 2}


def _le_epoch_time():
    return {
        "format": "f8",
        "shape": (),
        "long_name": "Start time of integration frame",
        "standard_name": "time",
        "units": "seconds since 2000-01-01 00:00:00.0",
        "precision": "0.001",
        "time_standard": "UTC",
        "default_data": lambda: _seconds_since_epoch(LE_EPOCH_TIME),
    }


def _le_detector():
    return {
        "format": "u1",
        "shape": (),
        "fill_value": 255,
        "long_name": "ID of detector for this group",
        "meaning": "1 = detector_1, 2 = detector_2, 3 = detector_3, 4 = detector_4",
        "default_data": lambda: 1,
    }


def _le_time_offset(dim, nobs):
    return {
        "format": "f4",
        "shape": (dim,),
        "fill_value": np.float32(9.96921e36),
        "long_name": "Time offset from epoch time",
        "units": "seconds",
        "default_data": lambda: np.linspace(0.0, LE_MAX_TIME_OFFSET, nobs),
    }


def _qa_variable(long_name, dim, default_data):
    """Define a quality or confidence variable, scaled to [0, 1] with a factor of 0.004."""
    return {
        "format": "u1",
        "shape": (dim,),
        "fill_value": 255,
        "long_name": long_name,
        "add_offset": np.float32(0.0),
        "scale_factor": np.float32(0.004),
        "default_data": default_data,
    }


def _random_qa_data(rng, nobs):
    return lambda: rng.integers(0, 251, nobs)


def _le_sector_variables(rng, nobs):
    nchunks = NUM_L1B_CHUNKS

    def _qa(long_name):
        return _qa_variable(long_name, "unfiltered_events", _random_qa_data(rng, nobs))

    return {
        "detector": _le_detector(),
        "epoch_time": _le_epoch_time(),
        "time_offset": _le_time_offset("unfiltered_events", nobs),
        "event_id": {
            "format": "u4",
            "shape": ("unfiltered_events",),
            "long_name": "ID of LI L2 Event",
            "default_data": lambda: np.arange(1, nobs + 1)
        },
        "group_id": {
            "format": "u4",
            "shape": ("unfiltered_events",),
            "long_name": "ID of associated LI L2 Group object",
            "default_data": lambda: np.arange(1, nobs + 1) // 2
        },
        "flash_id": {
            "format": "u4",
            "shape": ("unfiltered_events",),
            "long_name": "Unique ID of each L2 Flash considered in L2 clustering and analysis step",
            "default_data": lambda: np.arange(1, nobs + 1) // 4
        },
        "l1b_chunk_ids": {
            "format": "u4",
            "shape": ("l1b_chunks",),
            "long_name": "Array of L1b event chunk IDs",
            "default_data": lambda: _rand_type(rng, nchunks, np.uint32)
        },
        "l1b_chunk_offsets": {
            "format": "u4",
            "shape": ("l1b_chunks",),
            "long_name": "Array offsets for L1b event chunk boundaries",
            "default_data": lambda: np.arange(nchunks)
        },
        "l1b_window": {
            "format": "u4",
            "shape": ("unfiltered_events",),
            "long_name": "window index of associated L1b event",
            "default_data": lambda: rng.integers(0, 1000, nobs)
        },
        "filter_values": {
            "format": "u1",
            "shape": ("unfiltered_events", "filters"),
            "fill_value": 255,
            "long_name": "L2 filter results",
            "filter_names": L2_FILTER_NAMES,
            "scale_factor": np.float32(0.004),
            "add_offset": np.float32(0.0),
            "default_data": lambda: _rand_type(rng, (nobs, NUM_L2_FILTERS), np.uint8)
        },
        "l1b_filter_qa": _qa("L1b event  confidence"),
        "l2_group_filter_qa": _qa("L2 group confidence"),
        "l2_flash_filter_qa": _qa("L2 flash confidence"),
    }


def l2_le_schema(rng):
    """Define schema for LI L2 LE product."""
    return {
        "variable_path": "data/",
        "dimensions": {"enumtype_dim": 1},
        "group_dimensions": {
            "state/processor": {"auxiliary_dataset": 2},
            **{f"data/{sname}": {"filters": NUM_L2_FILTERS, "unfiltered_events": nobs, "l1b_chunks": NUM_L1B_CHUNKS}
               for sname, nobs in LE_SECTOR_EVENTS.items()},
        },
        "variables": auxiliary_dataset_variables(group="state/processor"),
        "sector_variables": {sname: _le_sector_variables(rng, nobs) for sname, nobs in LE_SECTOR_EVENTS.items()},
    }


def _lef_sector_variables(rng, nobs):
    return {
        "detector": _le_detector(),
        "epoch_time": _le_epoch_time(),
        "time_offset": _le_time_offset("events", nobs),
        "event_id": {
            "format": "u4",
            "shape": ("events",),
            "long_name": "ID of LI L2 Event",
            "default_data": lambda: np.arange(1, nobs + 1)
        },
        "detector_row": {
            "format": "u2",
            "shape": ("events",),
            "units": "1",
            "fill_value": 65535,
            "long_name": "Detector row position of event pixel",
            "default_data": lambda: rng.integers(1, 1000, nobs)
        },
        "detector_column": {
            "format": "u2",
            "shape": ("events",),
            "units": "1",
            "fill_value": 65535,
            "long_name": "Detector column position of event",
            "default_data": lambda: rng.integers(1, 1000, nobs)
        },
        **_lat_lon_variables("event", "events", nobs),
        "radiance": {
            "format": "u2",
            "shape": ("events",),
            "fill_value": 65535,
            "long_name": "Radiance of event pixel",
            "units": "mW.m-2.sr-1",
            "add_offset": np.float32(0.0),
            "scale_factor": np.float32(0.1),
            "default_data": lambda: np.clip(np.round(rng.normal(5000, 1000, nobs)), 1, 2 ** 16 - 2)
        },
        "group_id": {
            "format": "u4",
            "shape": ("events",),
            "long_name": "ID of associated LI L2 Group object",
            "default_data": lambda: np.arange(1, nobs + 1) // 2
        },
        "flash_id": {
            "format": "u4",
            "shape": ("events",),
            "long_name": "ID of associated LI L2 Flash object",
            "default_data": lambda: np.arange(1, nobs + 1) // 4
        },
        "event_filter_qa": _qa_variable("L2 event pre-filtering quality assurance value", "events",
                                        _random_qa_data(rng, nobs)),
    }


def l2_lef_schema(rng):
    """Define schema for LI L2 LEF product."""
    return {
        "variable_path": "data/",
        "dimensions": {"enumtype_dim": 1},
        "group_dimensions": {
            "state/processor": {"auxiliary_dataset": 2},
            **{f"data/{sname}": {"events": nobs} for sname, nobs in LEF_SECTOR_EVENTS.items()},
        },
        "variables": {
            **auxiliary_dataset_variables(group="state/processor"),
            "yaw_flip_summer": {
                "format": "u1",
                "shape": (),
                "fill_value": 255,
                "long_name": "Summer yaw flip configuration",
                "meaning": "0 = winter, 1 = summer",
                # The reader configuration doesn't list this variable:
                "registered": False,
                "default_data": lambda: 0,
            },
            "l1b_missing_warning": _warning_variable("Expected L1b inputs missing"),
            "l1b_geolocation_warning": _warning_variable("L1b event geolocation warning"),
            "l1b_radiometric_warning": _warning_variable("L1b event radiometric warning"),
        },
        "sector_variables": {sname: _lef_sector_variables(rng, nobs) for sname, nobs in LEF_SECTOR_EVENTS.items()},
    }


def _lat_lon_variables(object_name, dim, nobs):
    # Note: using a default range of [-88.3deg, 88.3deg] to stay in
    # the available type range [-32727,32727] with scaling:
    def _data():
        return np.linspace(-88.3 / 0.0027, 88.3 / 0.0027, nobs)

    variables = {}
    for name, units in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
        variables[name] = {
            "format": "i2",
            "shape": (dim,),
            "fill_value": -32767,
            "long_name": f"{name.capitalize()} of {object_name}",
            "units": units,
            "standard_name": name,
            "scale_factor": np.float32(0.0027),
            "add_offset": np.float32(0.0),
            "default_data": _data,
        }
    return variables


def l2_lgr_schema(rng):
    """Define schema for LI L2 LGR product."""
    ngrps = NUM_GROUPS
    stime = _seconds_since_epoch(START_TIME)
    etime = _seconds_since_epoch(_product_end_time("2-LGR"))

    return {
        "variable_path": "",
        "dimensions": {
            **auxiliary_dataset_dimensions(),
            "groups": ngrps,
        },
        "variables": {
            **auxiliary_dataset_variables(),
            # The reader configuration doesn't list this variable:
            "l1b_missing_warning": {**_warning_variable("Expected L1b inputs missing"), "registered": False},
            "l1b_geolocation_warning": _warning_variable("L1b event geolocation warning"),
            "l1b_radiometric_warning": _warning_variable("L1b event radiometric warning"),
            "group_time": {
                "format": "f8",
                "shape": ("groups",),
                "long_name": "Start time of integration frame",
                "standard_name": "time",
                "units": "seconds since 2000-01-01 00:00:00.0",
                "precision": "0.001",
                "time_standard": "UTC",
                "default_data": lambda: np.linspace(stime, etime, ngrps)
            },
            **_lat_lon_variables("group", "groups", ngrps),
            "radiance": {
                "format": "u2",
                "shape": ("groups",),
                "fill_value": 65535,
                "long_name": "Radiance of group",
                "units": "mW.m-2.sr-1",
                "scale_factor": np.float32(0.5),
                "add_offset": np.float32(0.0),
                "default_data": lambda: rng.integers(1, 2 ** 16 - 1, ngrps)
            },
            "group_id": {
                "format": "u4",
                "shape": ("groups",),
                "long_name": "LI L2 Group IDs",
                "default_data": lambda: np.arange(1, ngrps + 1)
            },
            "flash_id": {
                "format": "u4",
                "shape": ("groups",),
                "long_name": "ID of associated LI L2 Flash object with each group",
                "default_data": lambda: np.arange(1, ngrps + 1) // 2
            },
            "number_of_events": {
                "format": "u2",
                "shape": ("groups",),
                "long_name": "Number of events in each group",
                "default_data": lambda: rng.integers(1, 20, ngrps)
            },
            "group_filter_qa": _qa_variable("L2 filtered group quality assurance value", "groups",
                                            _random_qa_data(rng, ngrps)),
        }
    }


def l2_lfl_schema(rng):
    """Define schema for LI L2 LFL product."""
    nobs = NUM_FLASHES
    stime = _seconds_since_epoch(START_TIME)
    etime = _seconds_since_epoch(_product_end_time("2-LFL"))

    return {
        "variable_path": "",
        "dimensions": {
            **auxiliary_dataset_dimensions(),
            "flashes": nobs,
            # Unlimited dimension, empty when there are no truncated flashes:
            "truncated_flash": None,
        },
        "variables": {
            **auxiliary_dataset_variables(),
            # The reader configuration doesn't list this variable:
            "l1b_missing_warning": {**_warning_variable("Expected L1b inputs missing"), "registered": False},
            "l1b_geolocation_warning": _warning_variable("L1b geolocation warning", value=-127),
            "l1b_radiometric_warning": _warning_variable("L1b radiometric warning", value=-127),
            "flash_time": {
                "format": "f8",
                "shape": ("flashes",),
                "long_name": "Nominal flash time",
                "standard_name": "time",
                "units": "seconds since 2000-01-01 00:00:00.0",
                "precision": "0.001",
                "time_standard": "UTC",
                "default_data": lambda: rng.uniform(stime, etime, nobs)
            },
            **_lat_lon_variables("flash", "flashes", nobs),
            "radiance": {
                "format": "u2",
                "shape": ("flashes",),
                "fill_value": 65535,
                "long_name": "Radiance of flash",
                "units": "mW.m-2.sr-1",
                "scale_factor": np.float32(1.0),
                "add_offset": np.float32(0.0),
                "default_data": lambda: np.round(rng.normal(500, 100, nobs))
            },
            "flash_id": {
                "format": "u4",
                "shape": ("flashes",),
                "long_name": "LI L2 Flash IDs",
                "default_data": lambda: np.arange(1, nobs + 1)
            },
            "number_of_groups": {
                "format": "u2",
                "shape": ("flashes",),
                "long_name": "Number of groups in each flash",
                "default_data": lambda: rng.integers(1, 10, nobs)
            },
            "number_of_events": {
                "format": "u2",
                "shape": ("flashes",),
                "long_name": "Number of events in each flash",
                "default_data": lambda: rng.integers(10, 100, nobs)
            },
            "flash_duration": {
                "format": "u2",
                "shape": ("flashes",),
                "long_name": "Flash duration",
                "units": "ms",
                "default_data": lambda: np.linspace(0, 1000, nobs)
            },
            "flash_footprint": {
                "format": "u2",
                "shape": ("flashes",),
                "long_name": "Flash footprint size",
                "default_data": lambda: np.maximum(1, np.round(rng.normal(5, 3, nobs)))
            },
            "truncated_flashes": {
                "format": "u2",
                "shape": ("truncated_flash",),
                "long_name": "Truncated flash indices",
                "registered": False,
                "default_data": lambda: np.array([], dtype=np.uint16)
            },
            "flash_filter_confidence": _qa_variable(
                "L2 filtered flash confidence", "flashes",
                lambda: np.clip(np.round(rng.normal(20, 10, nobs)), 1, 2 ** 7 - 1)),
        }
    }


def _fci_grid_definition(axis, npix):
    """FCI grid definition on X or Y axis.

    The pixel positions are unique and stay well within the Earth disk.
    """
    scale_factor = 5.58871526031607e-5
    add_offset = -0.155617776423501
    positions = np.round(np.linspace(1500, 4000, npix))
    if axis == "X":
        long_name = "azimuth angle encoded as column"
        standard_name = "projection_x_coordinate"
        scale_factor *= -1
        add_offset *= -1
    else:
        long_name = "Elevation angle encoded as row"
        standard_name = "projection_y_coordinate"
        # Mix the rows so that the pixels are not all on the diagonal:
        positions = positions[np.argsort(np.arange(npix) * 7 % npix)]

    return {
        "format": "i2",
        "shape": ("pixels",),
        "long_name": long_name,
        "axis": axis,
        "units": "radian",
        "standard_name": standard_name,
        "scale_factor": scale_factor,
        "add_offset": add_offset,
        "valid_range": np.array([1, 5568], dtype=np.int16),
        "default_data": lambda: positions
    }


def _mtg_geos_projection():
    """MTG geos projection definition."""
    return {
        "format": "i4",
        "shape": (),
        "long_name": "MTG geostationary projection",
        "grid_mapping_name": "geostationary",
        "perspective_point_height": 35786400.0,
        "semi_major_axis": 6378137.0,
        "semi_minor_axis": 6356752.31424518,
        "inverse_flattening": 298.257223563,
        "latitude_of_projection_origin": 0.0,
        "longitude_of_projection_origin": 0.0,
        "sweep_angle_axis": "y",
        "default_data": lambda: -2147483647
    }


def _accumulated_product_schema(rng, gridded_variables):
    """Define the schema shared by the accumulated products (AF, AFA and AFR)."""
    nacc = 1
    npix = NUM_PIXELS
    stime = _seconds_since_epoch(START_TIME)
    etime = _seconds_since_epoch(_product_end_time("2-AF"))

    return {
        "variable_path": "",
        "dimensions": {
            **auxiliary_dataset_dimensions(),
            "pixels": npix,
            "accumulations": nacc,
        },
        "variables": {
            **auxiliary_dataset_variables(),
            "mtg_geos_projection": _mtg_geos_projection(),
            "accumulation_start_times": {
                "format": "f8",
                "shape": ("accumulations",),
                "long_name": "Accumulation start time",
                "units": "seconds since 2000-01-01 00:00:00.0",
                "precision": "0.001",
                "default_data": lambda: np.linspace(stime, etime, nacc, endpoint=False)
            },
            "accumulation_offsets": {
                "format": "u4",
                "shape": ("accumulations",),
                "default_data": lambda: np.zeros(nacc)
            },
            "x": _fci_grid_definition("X", npix),
            "y": _fci_grid_definition("Y", npix),
            **gridded_variables,
            # The reader configuration doesn't list this variable for the accumulated products:
            "l1b_missing_warning": {**_warning_variable("Expected L1b inputs missing", ("accumulations",)),
                                    "registered": False},
            "l1b_geolocation_warning": _warning_variable("L1b event geolocation warning", ("accumulations",)),
            "l1b_radiometric_warning": _warning_variable("L1b event radiometric warning", ("accumulations",)),
            "average_flash_qa": _qa_variable("average flash confidence value", "accumulations",
                                             _random_qa_data(rng, nacc)),
        }
    }


def l2_af_schema(rng):
    """Define schema for LI L2 AF product."""
    return _accumulated_product_schema(rng, {
        "flash_accumulation": {
            "format": "u2",
            "shape": ("pixels",),
            "fill_value": 65535,
            "scale_factor": 0.001,
            "long_name": "Per area accumulation of flashes",
            "grid_mapping": "mtg_geos_projection",
            "units": "flashes/pixel",
            "coordinate": "sparse: x y",
            "default_data": lambda: np.clip(np.round(rng.normal(500, 200, NUM_PIXELS)), 1, 2 ** 16 - 2)
        },
    })


def l2_afa_schema(rng):
    """Define schema for LI L2 AFA product."""
    return _accumulated_product_schema(rng, {
        "accumulated_flash_area": {
            "format": "u4",
            "shape": ("pixels",),
            "long_name": "Number of contributing unique flashes to each pixel",
            "grid_mapping": "mtg_geos_projection",
            "coordinate": "sparse: x y",
            "default_data": lambda: np.mod(np.arange(NUM_PIXELS), 10) + 1
        },
    })


def l2_afr_schema(rng):
    """Define schema for LI L2 AFR product."""
    return _accumulated_product_schema(rng, {
        "flash_radiance": {
            "format": "u2",
            "shape": ("pixels",),
            "fill_value": 65535,
            "long_name": "Area averaged flash radiance accumulation",
            "grid_mapping": "mtg_geos_projection",
            "coordinate": "sparse: x y",
            "units": "mW.m-2.sr-1",
            "scale_factor": np.float32(1.0),
            "add_offset": np.float32(0.0),
            "default_data": lambda: rng.integers(low=1, high=6548, size=NUM_PIXELS)
        },
    })


# Expected dtype of the dataset loaded from each registered variable:
expected_product_dtype = {
    "2-LE": {
        "event_id": np.uint32,
        "group_id": np.uint32,
        "l1b_chunk_ids": np.uint32,
        "l1b_chunk_offsets": np.uint32,
        "l1b_window": np.uint32,
        "filter_values": np.float32,
        "flash_id": np.uint32,
        "time_offset": np.dtype("timedelta64[ns]"),
        "epoch_time": np.dtype("datetime64[ns]"),
        "detector": np.float32,
        "l1b_filter_qa": np.float32,
        "l2_group_filter_qa": np.float32,
        "l2_flash_filter_qa": np.float32,
    },
    "2-LEF": {
        "l1b_geolocation_warning": np.int8,
        "l1b_radiometric_warning": np.int8,
        "l1b_missing_warning": np.int8,
        "event_id": np.uint32,
        "group_id": np.uint32,
        "flash_id": np.uint32,
        "detector": np.float32,
        "latitude": np.float32,
        "longitude": np.float32,
        "radiance": np.float32,
        "event_filter_qa": np.float32,
        "epoch_time": np.dtype("datetime64[ns]"),
        "time_offset": np.dtype("timedelta64[ns]"),
        "detector_row": np.float32,
        "detector_column": np.float32,
    },
    "2-LGR": {
        "group_time": np.dtype("datetime64[ns]"),
        "l1b_geolocation_warning": np.int8,
        "l1b_radiometric_warning": np.int8,
        "latitude": np.float32,
        "longitude": np.float32,
        "radiance": np.float32,
        "group_id": np.uint32,
        "flash_id": np.uint32,
        "number_of_events": np.uint16,
        "group_filter_qa": np.float32,
    },
    "2-LFL": {
        "latitude": np.float32,
        "longitude": np.float32,
        "radiance": np.float32,
        "flash_duration": np.dtype("timedelta64[ns]"),
        "flash_filter_confidence": np.float32,
        "flash_footprint": np.uint16,
        "flash_id": np.uint32,
        "flash_time": np.dtype("datetime64[ns]"),
        "l1b_geolocation_warning": np.int8,
        "l1b_radiometric_warning": np.int8,
        "l1b_missing_warning": np.int8,
        "number_of_events": np.uint16,
        "number_of_groups": np.uint16,
    },
    "2-AF": {
        "l1b_geolocation_warning": np.int8,
        "l1b_radiometric_warning": np.int8,
        "accumulation_offsets": np.uint32,
        "accumulation_start_times": np.dtype("datetime64[ns]"),
        "average_flash_qa": np.float32,
        "mtg_geos_projection": np.int32,
        "latitude": np.float32,
        "longitude": np.float32,
        "x": np.float64,
        "y": np.float64,
        # The scale_factor of flash_accumulation is a double in the product files:
        "flash_accumulation": np.float64,
    },
    "2-AFA": {
        "l1b_geolocation_warning": np.int8,
        "l1b_radiometric_warning": np.int8,
        "accumulation_offsets": np.uint32,
        "accumulation_start_times": np.dtype("datetime64[ns]"),
        "average_flash_qa": np.float32,
        "mtg_geos_projection": np.int32,
        "latitude": np.float32,
        "longitude": np.float32,
        "x": np.float64,
        "y": np.float64,
        "accumulated_flash_area": np.uint32,
    },
    "2-AFR": {
        "l1b_geolocation_warning": np.int8,
        "l1b_radiometric_warning": np.int8,
        "l1b_missing_warning": np.int8,
        "accumulation_offsets": np.uint32,
        "accumulation_start_times": np.dtype("datetime64[ns]"),
        "latitude": np.float32,
        "longitude": np.float32,
        "average_flash_qa": np.float32,
        "mtg_geos_projection": np.int32,
        "x": np.float64,
        "y": np.float64,
        "flash_radiance": np.float32,
    },
}


# File type, schema, product code in the filenames and time coverage (in seconds) of each product type:
products_dict = {
    "2-LE": {"ftype": "li_l2_le_nc", "schema": l2_le_schema, "file_code": "LE", "duration": 600},
    "2-LEF": {"ftype": "li_l2_lef_nc", "schema": l2_lef_schema, "file_code": "LEF", "duration": 600},
    "2-LGR": {"ftype": "li_l2_lgr_nc", "schema": l2_lgr_schema, "file_code": "LGR", "duration": 10},
    "2-LFL": {"ftype": "li_l2_lfl_nc", "schema": l2_lfl_schema, "file_code": "LFL", "duration": 10},
    "2-AF": {"ftype": "li_l2_af_nc", "schema": l2_af_schema, "file_code": "AF", "duration": 30},
    "2-AFA": {"ftype": "li_l2_afa_nc", "schema": l2_afa_schema, "file_code": "AFA", "duration": 30},
    "2-AFR": {"ftype": "li_l2_afr_nc", "schema": l2_afr_schema, "file_code": "AFR", "duration": 30},
}


def get_product_schema(pname, rng=None):
    """Retrieve an LI product schema given its name."""
    if rng is None:
        rng = np.random.default_rng(DEFAULT_SEED)
    return products_dict[pname]["schema"](rng)


def extract_filetype_info(filetype_infos, filetype):
    """Extract Satpy-conform filetype_info from filetype_infos fixture."""
    ftype_info = filetype_infos[filetype]
    ftype_info["file_type"] = filetype
    return ftype_info


def _product_end_time(product_type):
    return START_TIME + dt.timedelta(seconds=products_dict[product_type]["duration"])


def make_li_l2_filename(product_type):
    """Create a filename matching the reader file patterns for the given product type."""
    code = products_dict[product_type]["file_code"]
    fmt = "%Y%m%d%H%M%S"
    return (f"W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+LI-2-{code}--FD--CHK-BODY---NC4E_C_EUMT_"
            f"{PROCESSING_TIME:{fmt}}_L2PF_OPE_{START_TIME:{fmt}}_{_product_end_time(product_type):{fmt}}_"
            f"N__O_{REPEAT_CYCLE_IN_DAY:04d}_{COUNT_IN_REPEAT_CYCLE:04d}.nc")


def global_attributes(product_type):
    """Get the global attributes of an LI L2 product file, in the order used in the product files."""
    code = products_dict[product_type]["file_code"]
    fmt = "%Y%m%d%H%M%S"
    end_time = _product_end_time(product_type)
    empty = ""
    return {
        "title": empty,
        "summary": empty,
        "keywords": empty,
        "keywords_vocabulary": empty,
        "subtype": empty,
        "component1": empty,
        "component2": empty,
        "component3": empty,
        "algorithm_version": empty,
        "format_version": empty,
        "special_compression": empty,
        "subsetting": empty,
        "runtime_data": empty,
        "parent_data": empty,
        "group_tag": empty,
        "subsettable_groups": empty,
        "subsettable_groups_present": empty,
        "mtg_name": empty,
        "alternative_name": empty,
        "purpose": empty,
        "id": empty,
        "naming_authority": "EUMETSAT",
        "cdm_datatype": empty,
        "geospatial_lat_min": -82.0,
        "geospatial_lat_max": 82.0,
        "geospatial_lon_min": -82.0,
        "geospatial_lon_max": 82.0,
        "platform": "MTI1",
        "creator_url": "www.eumetsat.int",
        "linked_data": empty,
        "project": "MTG",
        "data_designator": "IMG+SAT",
        "time_coverage_resolution": empty,
        "release_version": "Original",
        "coverage": "FD",
        "history": "Original generated version",
        "baseline_version": empty,
        "date_time_position": "YYYYMMDDhhmmss",
        "license": empty,
        "format": "NC4E",
        "processing_mode": "N",
        "creator_type": "institution",
        "comment": "None",
        "references": "www.eumetsat.int",
        "standard_name_vocabulary": "CF Standard Name Table v27",
        "time_position": "hhmmss",
        "location_indicator": "XX-EUMETSAT-Darmstadt",
        "instrument_configuration_id_version": "0",
        "facility_or_tool": "L2PF",
        "instrument_configuration_id": "0",
        "Conventions": "CF-1.7",
        "creator_institution": "EUMETSAT",
        "processor_version": empty,
        "creator_name": empty,
        "creator_email": "ops@eumetsat.int",
        "institution": "EUMETSAT",
        "processing_level": "2",
        "source": "LI",
        "data_source": "LI",
        "repeat_cycle_in_day": f"{REPEAT_CYCLE_IN_DAY:04d}",
        "count_in_repeat_cycle": f"{COUNT_IN_REPEAT_CYCLE:04d}",
        "processed_count_in_repeat_cycle": f"{COUNT_IN_REPEAT_CYCLE:04d}",
        "date_created": f"{PROCESSING_TIME:{fmt}}",
        "time_coverage_start": f"{START_TIME:{fmt}}",
        "time_coverage_end": f"{end_time:{fmt}}",
        "environment": "OPE",
        "type": code,
        "product_id": f"LI-2-{code}-x-FD",
        "time_coverage_duration": str(products_dict[product_type]["duration"]),
        "disposition_mode": "O",
    }


def _variable_full_name(var_path, desc, vname, sname=""):
    """Get the full path of a (sector) variable in the file."""
    parts = [desc.get("path", var_path).strip("/"), sname, vname]
    return "/".join(part for part in parts if part)


def iter_schema_variables(settings):
    """Iterate over the (full name, variable name, sector name, description) of all the variables of a schema."""
    var_path = settings.get("variable_path", "")
    for vname, desc in settings.get("variables", {}).items():
        yield _variable_full_name(var_path, desc, vname), vname, "", desc
    for sname, sector_vars in settings.get("sector_variables", {}).items():
        for vname, desc in sector_vars.items():
            yield _variable_full_name(var_path, desc, vname, sname), vname, sname, desc


def write_li_l2_file(path, product_type, seed=DEFAULT_SEED):
    """Write an LI L2 test file for the given product type.

    Returns:
        The written (raw) data of each variable, keyed by the full variable path in the file.
    """
    settings = get_product_schema(product_type, np.random.default_rng(seed))
    content = {}
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.set_auto_maskandscale(False)
        for dname, size in settings["dimensions"].items():
            nc.createDimension(dname, size)
        for group_path, dims in settings.get("group_dimensions", {}).items():
            group = _get_group(nc, group_path.split("/"))
            for dname, size in dims.items():
                group.createDimension(dname, size)
        nc.setncatts(global_attributes(product_type))
        for full_name, _vname, _sname, desc in iter_schema_variables(settings):
            content[full_name] = _write_variable(nc, full_name, desc)
    return content


def _get_group(nc, group_names):
    group = nc
    for gname in group_names:
        group = group.groups[gname] if gname in group.groups else group.createGroup(gname)
    return group


def _get_enum_type(group):
    """Get the auxiliary dataset status enumeration type, defined in the group of the variables using it."""
    if AUX_STATUS_ENUM_NAME not in group.enumtypes:
        group.createEnumType(np.int8, AUX_STATUS_ENUM_NAME, AUX_STATUS_ENUM)
    return group.enumtypes[AUX_STATUS_ENUM_NAME]


def _write_variable(nc, full_name, desc):
    group = _get_group(nc, full_name.split("/")[:-1])
    vname = full_name.split("/")[-1]
    data = desc["default_data"]()
    fmt = desc["format"]
    if fmt == "str":
        var = group.createVariable(vname, str, desc["shape"])
        data = np.asarray(data, dtype=object)
    else:
        nc_dtype = _get_enum_type(group) if fmt == "enum" else TYPE_MAP[fmt]
        var = group.createVariable(vname, nc_dtype, desc["shape"], fill_value=desc.get("fill_value"))
        data = np.asarray(data).astype(nc_dtype.dtype if fmt == "enum" else nc_dtype)
        if data.size > 0 and data.shape != var.shape:
            # e.g. a single value for a variable along a dimension of size 1:
            data = np.broadcast_to(data, var.shape)
    if data.size > 0:
        var[...] = data
    attrs = {key: val for key, val in desc.items() if key not in NON_ATTRIBUTE_KEYS}
    if fmt.startswith("u"):
        # The product files flag the unsigned variables explicitly:
        attrs = {"_Unsigned": "true", **attrs}
    var.setncatts(attrs)
    return data
