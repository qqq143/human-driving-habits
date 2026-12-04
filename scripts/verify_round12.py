"""Read-only confirmation replay with stdlib, NumPy and the archived stop model."""
import argparse
import csv
import json
import math
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from drivedna_offline.simulation.common import read_json,file_digest
from drivedna_offline.personal_driving.stop_transition import StopModel


def verify(folder, integrity=False):
    receipt=read_json(folder/"manifest.json")
    frozen=Path(receipt["freeze"])
    if file_digest(frozen/"freeze.json")!=receipt["freeze_sha256"]:
        raise ValueError("Freeze receipt changed")
    manifest=read_json(frozen/"freeze.json")
    for path,sha in manifest["files"].items():
        assert file_digest(frozen/path)==sha
    for path,sha in manifest["code"].items():
        assert file_digest(ROOT/path)==sha
    for name,sha in receipt["artifacts"].items():
        assert file_digest(folder/"paired"/name)==sha
    cap=Path(manifest["capture"])
    assert file_digest(cap/"manifest.json")==manifest["capture_sha256"]
    capture=read_json(cap/"manifest.json")
    for name,sha in capture["artifacts"].items():
        assert file_digest(cap/name)==sha
    narx=read_json(frozen/"narx.json")
    models=dict(candidate=StopModel(narx,read_json(frozen/"transition.json")),baseline=StopModel(narx))
    raw={}
    for name in receipt["runs"]:
        with (cap/"runs"/name/"steps.csv").open(encoding="utf8",newline="") as stream:
            raw[name]={int(row["frame"]):row for row in csv.DictReader(stream)}
    counts=dict(candidate=0,baseline=0)
    with (folder/"paired/steps.csv").open(encoding="utf8",newline="") as stream:
        for row in csv.DictReader(stream):
            name=row["model"]
            idx=int(row["frame"]);run=raw[row["run"]]
            v=float(run[idx-1]["speed_mps"])
            a=(v-float(run[idx-2]["speed_mps"]))/narx["dt"]
            pedals=[float(run[i][k]) for i in (idx,idx-1) for k in ("throttle","brake")]
            est=models[name].step(v,a,*pedals,row["previous_mode"] or None,enforce_support=False)
            for col,key in [("prediction","speed"),("raw","raw")]:
                assert math.isclose(est[key],float(row[col]),abs_tol=1e-8,rel_tol=0)
            assert (est["rule"],est["mode"])==(row["rule"],row["mode"])
            counts[name]+=1
    result=dict(python=sys.version.split()[0],replayed=counts,absolute_tolerance=1e-8)
    if integrity:
        snap=read_json(ROOT/"outputs/verification/low_speed/before.json")
        files={path:sha for path,sha in snap["files"].items() if Path(path).parts[0] in ("data","reports","models")}
        for path,sha in files.items():assert file_digest(ROOT/path)==sha,path
        with sqlite3.connect((ROOT/"data/runtime/profiles.sqlite3").as_uri()+"?mode=ro",uri=True) as con:
            for table,expected in snap["db"].items():
                assert [list(row) for row in con.execute("SELECT * FROM "+table)]==expected,table
        result.update(history_files=len(files),sqlite_tables=len(snap["db"]))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    parser.add_argument("--integrity",action="store_true")
    args=parser.parse_args()
    print(json.dumps(verify(args.evaluation,args.integrity),indent=2))

