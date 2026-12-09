"""MTG IRS Level 1B principal-components NetCDF reader."""

from satpy.readers.irs_base import IRSNetCDFFileHandler


class IRSL1BFileHandler(IRSNetCDFFileHandler):
    """Handler for IRS L1B PC NetCDF files (not L1B SSS files)."""

    product_type = "principal_components"
