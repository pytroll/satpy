#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Satpy developers
#
# This file is part of satpy.
#
# satpy is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# satpy is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE.  See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# satpy.  If not, see <http://www.gnu.org/licenses/>.
"""Reader for COSMO-SkyMed (first generation) SAR data in ground range (DGM products).

A DGM (Detected Ground Multilook) product is an HDF5 file with the image in the ``MBI`` dataset, for one
polarization, and the description of the product as attributes. The ``MBI`` dataset is at the root of the file for
the ScanSAR modes, where the subswaths are mosaicked, and in the ``S01`` group for the other modes.

The format is close to the one of the second generation of the satellites, so this reader shares most of its
features with the :mod:`~satpy.readers.csg_sar_l1b_h5` reader: only products with the calibration constant applied
are supported, the data is provided in the geometry of the acquisition, and the geolocation is computed on the
ellipsoid from the orbit and provided both as longitude and latitude arrays and as ground control points.

The image is the amplitude of the signal, and sigma nought is obtained from its square by removing the rescaling
factor of the product, and the reference slant range and reference incidence angle used by the processor for
compensating the range spreading loss and the incidence angle. The thermal noise is not removed.

Format description:
COSMO-SkyMed SAR Products Handbook, and COSMO-SkyMed Mission and Products Description
https://www.asi.it/wp-content/uploads/2019/08/COSMO-SkyMed-Mission-and-Products-Description_rev3-2.pdf
"""

import numpy as np

from satpy.readers.csg_sar_l1b_h5 import SARCSGFileHandler, _decode

PLATFORM_NAMES = {"CSKS1": "CSK-1", "CSKS2": "CSK-2", "CSKS3": "CSK-3", "CSKS4": "CSK-4"}


class SARCSKFileHandler(SARCSGFileHandler):
    """File handler for COSMO-SkyMed ground range products."""

    platform_names = PLATFORM_NAMES

    def _get_image(self):
        """Get the image dataset of the file."""
        if "MBI" in self._h5_file:
            return self._h5_file["MBI"]
        return self._h5_file["S01/MBI"]

    def _get_polarization(self):
        """Get the polarization of the image."""
        return _decode(self._h5_file["S01"].attrs["Polarisation"])

    def _get_rescaling(self):
        """Get the factor to get sigma nought from the power of the signal."""
        root_attrs = self._h5_file.attrs
        rescaling = 1 / float(root_attrs["Rescaling Factor"]) ** 2
        if _decode(root_attrs["Range Spreading Loss Compensation Geometry"]) != "NONE":
            rescaling *= float(root_attrs["Reference Slant Range"]) ** (
                2 * float(root_attrs["Reference Slant Range Exponent"]))
        if _decode(root_attrs["Incidence Angle Compensation Geometry"]) != "NONE":
            rescaling *= np.sin(np.deg2rad(float(root_attrs["Reference Incidence Angle"])))
        return rescaling
