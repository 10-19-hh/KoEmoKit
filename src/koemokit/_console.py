"""Output setup used only by command-line entry points."""

import sys


def configure_windows_stdio() -> None:
    """Use UTF-8 for Windows console output, including redirected streams."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")
