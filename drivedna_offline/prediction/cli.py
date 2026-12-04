"""Explicit offline commands; no model fit from a page refresh."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
from .common import TASK, OUTPUT, REPORTS, dumps, utc_now, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Round-seven real driving speed prediction")
    sub = parser.add_subparsers(dest="command",required=True)
    for command in ("prepare","run"):
        p = sub.add_parser(command)
        p.add_argument("--config",type=Path,default=TASK)
        p.add_argument("--output",type=Path,default=OUTPUT)
    for command in ("train","evaluate","report"):
        p = sub.add_parser(command)
        p.add_argument("--run",type=Path,required=True)
    args = parser.parse_args(argv)
    folder = getattr(args,"run",None)
    try:
        from . import pipeline
        if args.command in ("prepare","run"):
            folder, state = pipeline.prepare(args.config,args.output)
            print("Run:",folder,flush=True)
            if state["preparation_status"] != "ready":
                print("Training 未执行:",state["reason"],flush=True)
                return 2
            if args.command == "prepare":
                print("Real inputs verified; training 未执行 until explicit train command")
                return 0
        if args.command in ("train","run"):
            frozen = pipeline.train(folder)
            print("Training completed; selected alpha:",frozen["selected_alpha"],flush=True)
            if args.command == "train":
                return 0
        if args.command in ("evaluate","run"):
            result = pipeline.evaluate(folder)
            print(dumps({k:result[k] for k in ("training_status","effect_status","sample_counts","expectations")}),flush=True)
        from .report import render
        report = render(folder)
        print("Report:",report/"report.html",flush=True)
        return 0
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        if folder is not None and Path(folder).is_dir():
            write_json(Path(folder)/("failure_"+uuid4().hex[:8]+".json"),
                       {"command":args.command,"at_utc":utc_now(),"error":str(exc),"result":"not_completed"})
        print("Prediction command failed:",exc,file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
