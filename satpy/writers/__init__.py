"""Writers subpackage."""


def __getattr__(name: str):
    if name == "show":
        raise AttributeError("The 'show' function has been removed. Use 'get_enhanced_image(data_arr).show()' instead.")
    if name == "to_image":
        raise AttributeError("The 'to_image' function has been removed. Use 'trollimage.xrimage.XRImage' instead.")
    raise AttributeError(f"module {__name__} has no attribute {name!r}")
