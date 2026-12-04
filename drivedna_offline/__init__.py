"""Offline DriveDNA descriptive analysis."""

__version__ = "0.6.0"

# Keep plotting caches in the workspace for both CLI and Streamlit. This does
# not change simulation physics, policy parameters or validation calculations.
import os as _os
from pathlib import Path as _Path
_os.environ.setdefault("MPLCONFIGDIR", str(_Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
