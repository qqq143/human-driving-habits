"""Keep test scratch files in the project and isolated between OS accounts."""

from pathlib import Path
from uuid import uuid4


def pytest_configure(config):
    # pytest's shared system-temp directory may belong to another Windows
    # account after a sandbox run. Never reuse or delete that account's files.
    # Honor an explicitly supplied --basetemp for CI/custom test runners.
    if config.option.basetemp is None:
        root = Path(__file__).resolve().parents[1] / "outputs" / "verification" / "pytest-runs"
        root.mkdir(parents=True, exist_ok=True)
        config.option.basetemp = str(root / uuid4().hex)
