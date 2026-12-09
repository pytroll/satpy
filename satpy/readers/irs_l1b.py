"""MTG IRS Level 1B reader compatibility module."""

from satpy.readers.irs_l1b_l2 import IRSNetCDFFileHandler


class IRSL1BFileHandler(IRSNetCDFFileHandler):
    """Handler for IRS Level 1B principal-component files."""

    product_type = "principal_components"
