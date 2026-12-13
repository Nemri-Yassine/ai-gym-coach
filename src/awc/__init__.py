"""AI Workout Coach: exercise recognition, form check and fatigue/risk prediction
from a phone camera and a smartwatch."""
__version__ = "0.1.0"

# Windows consoles and redirected output default to cp1252: characters such as
# "≥" or "→" in reports would raise UnicodeEncodeError mid-run. Replace instead.
import sys as _sys

for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
