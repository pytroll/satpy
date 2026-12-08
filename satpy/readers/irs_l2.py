"""MTG IRS Level 2 reader compatibility module."""

from satpy.readers.irs_l1b_l2 import IRSNetCDFFileHandler


class IrsL2FileHandler(IRSNetCDFFileHandler):
    """Handler for IRS Level 2 NetCDF products."""
