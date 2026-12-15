"""Small helpers shared by the command-line entry points."""

import sys


def ensure_utf8_stdout() -> None:
    """Print Devanagari labels without crashing on Windows consoles.

    Default Windows console encoding (cp1252) cannot encode Devanagari,
    so printing a label raises UnicodeEncodeError. Reconfiguring stdout
    to UTF-8 fixes the real terminal; under pytest capture (or any stream
    without reconfigure) this is a no-op.
    """
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
