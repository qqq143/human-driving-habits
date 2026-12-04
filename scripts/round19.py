"""Model 3 fixed-input development, frozen confirmation and dual-gated MPC."""
import argparse
from pathlib import Path
import traceback

from round19_archive import new_stage


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, help="Existing or new batch_* directory for the current round")
    sub = p.add_subparsers(dest="action", required=True)
    for action, names in [
        ("collect-development", ()), ("develop", ("capture",)), ("freeze", ("development","verification")),
        ("collect-confirmation", ("freeze",)), ("confirm", ("freeze","capture")),
        ("replay-mpc", ("freeze",)), ("preflight", ("dynamics","numeric","solver")), ("run-short", ("preflight",))]:
        parser = sub.add_parser(action)
        for field in names:
            parser.add_argument("--"+field, type=Path, required=True)
        if action == "replay-mpc":
            parser.add_argument("--origins", type=Path, help="Bound acquisition with preregistered solver-only trips")
            parser.add_argument("--independent", type=Path, help="Fresh Round 20 solver acquisition")
    a = p.parse_args(argv)
    args = {k:v for k,v in vars(a).items() if k not in ("action","batch") and v is not None}
    out = new_stage(a.action.replace("-","_"),args.values(),a.batch)
    try:
        if a.action.startswith("collect-"):
            from round19_capture import collect
            return collect(out,args.get("freeze"))
        if a.action in ("develop","freeze","confirm"):
            import round19_dynamics
            return getattr(round19_dynamics,a.action)(out,**args)
        if a.action == "replay-mpc":
            from round19_replay import replay
            return replay(out,**args)
        from round19_runtime import preflight, run_short
        return (preflight if a.action == "preflight" else run_short)(out,**args)
    except (Exception, KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        if not (out/"manifest.json").exists():
            from round19_archive import finish
            finish(out,a.action,"interrupted",error=(out/"error.txt").read_text(encoding="utf8"))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
