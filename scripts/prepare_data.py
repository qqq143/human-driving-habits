"""Repository convenience wrapper; install with pip install -e '.[dev]' first."""

from drivedna_offline.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
