"""Execute Round 20 in fresh batch directories, preserving archived Round 19 outputs."""
import argparse
from pathlib import Path
import sys

import round19_archive as archive


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    archive.BASE = archive.ROOT/"reports"/"round20"
    if not any(action in args for action in ("collect-solver", "verify")):
        from round19 import main as run
        return run(args)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("collect-solver").add_argument("--freeze", type=Path, required=True)
    verification = sub.add_parser("verify").add_mutually_exclusive_group(required=True)
    verification.add_argument("--development", type=Path)
    verification.add_argument("--evaluation", type=Path)
    a = parser.parse_args(args)
    if a.action == "collect-solver":
        from round20_solver_data import collect_solver
        return collect_solver(archive.new_stage("collect_solver", [a.freeze], a.batch), a.freeze)
    from verify_round19 import numeric
    source = a.development or a.evaluation
    out = archive.new_stage("numeric", [source], a.batch)
    try:
        return numeric(out, source, bool(a.development))
    except (Exception, KeyboardInterrupt) as exc:
        archive.finish(out, "numeric", "interrupted", error=str(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
