"""Local two-host audio overviews from a document on your own machine."""

import warnings

# trafilatura imports urllib3, which warns when PySocks is absent. This program
# does not use SOCKS. pydub warns at import time when ffmpeg is missing; the
# CLI raises its own error for that case.
warnings.filterwarnings(
    "ignore",
    message="SOCKS support in urllib3 requires the installation of optional dependencies",
)
warnings.filterwarnings("ignore", message="Couldn't find ffmpeg or avconv")

__version__ = "0.1.0"
