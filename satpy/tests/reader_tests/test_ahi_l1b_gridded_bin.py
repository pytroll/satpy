"""The ahi_l1b_gridded_bin reader tests package."""

# NOTE:
# The following fixtures are not defined in this file, but are used and injected by Pytest:
# - tmp_path

import os
import tempfile
from unittest import mock

import dask.array as da
import numpy as np
import pytest
from pyresample.geometry import AreaDefinition

from satpy.readers.ahi_l1b_gridded_bin import AHI_LUT_NAMES, AHIGriddedFileHandler

FULLDISK_SIZES = {0.005: {"x_size": 24000,
                          "y_size": 24000},
                  0.01: {"x_size": 12000,
                         "y_size": 12000},
                  0.02: {"x_size": 6000,
                         "y_size": 6000}}

AHI_FULLDISK_EXTENT = [85., -60., 205., 60.]

DATASET_KEY = {"calibration": "counts",
               "name": "vis.01"}
DATASET_INFO = {"units": "unitless",
                "standard_name": "vis.01",
                "wavelength": 10.8,
                "resolution": 0.05}


def make_fh(filetype, area="fld", filename="somefile"):
    """Create a test file handler."""
    m = mock.mock_open()
    with mock.patch("satpy.readers.ahi_l1b_gridded_bin.open", m, create=True):
        return AHIGriddedFileHandler(filename,
                                     {"area": area},
                                     filetype_info={"file_type": filetype})


@pytest.mark.parametrize(
    ("filetype", "resolution"),
    [
        ("tir.01", 0.02),
        ("vis.02", 0.01),
        ("ext.01", 0.005),
    ],
    ids=["low_res_2km", "med_res_1km", "hi_res_0.5km"],
)
def test_grid_size(filetype, resolution):
    """Check the size of the grid for each resolution."""
    tmp_fh = make_fh(filetype)
    assert FULLDISK_SIZES[resolution]["x_size"] == tmp_fh.ncols
    assert FULLDISK_SIZES[resolution]["y_size"] == tmp_fh.nlines


def test_area_def():
    """Check that a valid full disk area is produced."""
    good_area = AreaDefinition("gridded_himawari",
                               "A gridded Himawari area",
                               "longlat",
                               "EPSG:4326",
                               FULLDISK_SIZES[0.01]["x_size"],
                               FULLDISK_SIZES[0.01]["y_size"],
                               AHI_FULLDISK_EXTENT)

    tmp_fh = make_fh("vis.01")
    tmp_fh.get_area_def(None)
    assert tmp_fh.area == good_area


def test_bad_area():
    """Ensure an error is raised for an usupported area."""
    tmp_fh = make_fh("ext.01")
    tmp_fh.areaname = "scanning"
    with pytest.raises(NotImplementedError):
        tmp_fh.get_area_def(None)
    with pytest.raises(NotImplementedError):
        make_fh("ext.01", area="scanning")


@mock.patch("satpy.readers.ahi_l1b_gridded_bin.AHIGriddedFileHandler._get_luts")
@mock.patch("satpy.readers.ahi_l1b_gridded_bin.os.path.exists")
@mock.patch("satpy.readers.ahi_l1b_gridded_bin.np.loadtxt")
def test_calibrate(np_loadtxt, os_exist, get_luts):
    """Test the calibration modes of AHI using the LUTs."""
    fh = make_fh("tir.01", filename="test_file")
    load_return = np.squeeze(np.dstack([np.arange(0, 2048, 1),
                                        np.arange(0, 120, 0.05859375)]))

    np_loadtxt.return_value = load_return
    get_luts.return_value = True

    in_data = np.array([[100., 300., 500.],
                       [800., 1500., 2040.]])

    refl_out = np.array([[5.859375, 17.578125, 29.296875],
                         [46.875, 87.890625, 119.53125]])

    os_exist.return_value = False
    # Check that the LUT download is called if we don't have the LUTS
    fh.calibrate(in_data, "reflectance")
    get_luts.assert_called()

    os_exist.return_value = True
    # Ensure results equal if no calibration applied
    out_data = fh.calibrate(in_data, "counts")
    np.testing.assert_equal(in_data, out_data)

    # Now ensure results equal if LUT calibration applied
    out_data = fh.calibrate(in_data, "reflectance")
    np.testing.assert_allclose(refl_out, out_data)

    # Check that exception is raised if bad calibration is passed
    with pytest.raises(NotImplementedError):
        fh.calibrate(in_data, "lasers")

    # Check that exception is raised if no file is present
    np_loadtxt.side_effect = FileNotFoundError
    with pytest.raises(FileNotFoundError):
        fh.calibrate(in_data, "reflectance")


def _fake_unzip(fname):
    """Fake unzipping."""
    if fname[-3:] == "bz2":
        return fname[:-4]


class TestAHIGriddedFileHandler:
    """Test case for the file reading."""

    @pytest.fixture
    def fh(self):
        """Create a test file handler for a bz2 compressed file."""
        in_fname = "test_file.bz2"
        with mock.patch("satpy.readers.ahi_l1b_gridded_bin.unzip_file", side_effect=_fake_unzip):
            fh = make_fh("tir.01", filename=in_fname)
        # Check that the filename is altered for bz2 format files
        assert in_fname != fh.filename
        return fh

    @mock.patch("satpy.readers.ahi_l1b_gridded_bin.np.memmap")
    def test_dataread(self, memmap, fh):
        """Check that a dask array is returned from the read function."""
        test_arr = np.zeros((10, 10))
        memmap.return_value = test_arr
        m = mock.mock_open()
        with mock.patch("satpy.readers.ahi_l1b_gridded_bin.open", m, create=True):
            res = fh._read_data(mock.MagicMock())
            np.testing.assert_allclose(res, da.from_array(test_arr))

    @mock.patch("satpy.readers.ahi_l1b_gridded_bin.AHIGriddedFileHandler._read_data")
    def test_get_dataset(self, mocked_read, fh):
        """Check that a good dataset is returned on request."""
        m = mock.mock_open()

        out_data = np.array([[100., 300., 500.],
                             [800., 1500., 2040.]])
        mocked_read.return_value = out_data
        with mock.patch("satpy.readers.ahi_l1b_gridded_bin.open", m, create=True):
            res = fh.get_dataset(DATASET_KEY, DATASET_INFO)
            mocked_read.assert_called()
            # Check output data is correct
            np.testing.assert_allclose(res.values, out_data)
            # Also check a couple of attributes
            assert res.attrs["name"] == DATASET_KEY["name"]
            assert res.attrs["wavelength"] == DATASET_INFO["wavelength"]

    @mock.patch("os.path.exists", return_value=True)
    @mock.patch("os.remove")
    def test_destructor(self, remove_patch, exist_patch, fh):
        """Check that file handler deletes files if needed."""
        fh.__del__()
        remove_patch.assert_called_once_with(fh.filename)


def _fake_lut_download(fname):
    """Fake download of LUT tar file by creating a local tar."""
    import tarfile

    with tarfile.open(fname, "w:gz") as tar_handle:
        for namer in AHI_LUT_NAMES:
            tmpf = os.path.join(tempfile.tempdir, namer)
            with open(tmpf, "w") as tmp_fid:
                tmp_fid.write("TEST\n")
            tar_handle.add(tmpf, arcname="count2tbb_v102/"+namer)
            os.remove(tmpf)


class TestAHIGriddedLUTs:
    """Test case for the downloading and preparing LUTs."""

    @pytest.fixture
    def fh(self, tmp_path):
        """Create a test file handler storing its LUTs in a temporary directory."""
        fh = make_fh("tir.01", filename="test_file")
        fh.lut_dir = str(tmp_path / "luts") + "/"
        return fh

    @mock.patch("satpy.readers.ahi_l1b_gridded_bin.AHIGriddedFileHandler._download_luts",
                side_effect=_fake_lut_download)
    def test_get_luts(self, download_luts, fh):
        """Check that the function to download LUTs operates successfully."""
        tempdir = tempfile.gettempdir()
        fh._get_luts()
        download_luts.assert_called_once()
        assert not os.path.exists(os.path.join(tempdir, "count2tbb_v102/"))
        for lut_name in AHI_LUT_NAMES:
            assert os.path.isfile(os.path.join(fh.lut_dir, lut_name))

    @mock.patch("urllib.request.urlopen")
    @mock.patch("shutil.copyfileobj")
    def test_download_luts(self, mock_copyfileobj, mock_urlopen, fh):
        """Test that the FTP library is called for downloading LUTS."""
        m = mock.mock_open()
        with mock.patch("satpy.readers.ahi_l1b_gridded_bin.open", m, create=True):
            fh._download_luts("/test_file")
            mock_urlopen.assert_called()
            mock_copyfileobj.assert_called()
