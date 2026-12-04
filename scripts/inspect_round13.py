"""Read-only attribution of one scored braking step to its frozen training neighbours."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd

from audit_round12 import load_run
from audit_round13 import observed_rows
from round12_scoring import Replay
from round13 import CAPTURES, read_runs
from verify_round13 import checked
from drivedna_offline.personal_driving.brake_response import BrakeResponseModel, make_training_rows
from drivedna_offline.simulation.common import read_json


def inspect(evaluation,run,frame):
    manifest=read_json(evaluation/"manifest.json")
    frozen=Path(manifest["freeze"])
    checked(frozen,{"freeze.json":manifest["freeze_sha256"]})
    receipt=read_json(frozen/"freeze.json")
    checked(ROOT,receipt["code"])
    checked(frozen,receipt["files"])
    checked(evaluation/"paired",manifest["artifacts"])
    cap=Path(receipt["capture"])
    checked(cap,{"manifest.json":receipt["capture_sha256"]})
    if run not in manifest["runs"]:
        raise ValueError("Run is not in the scored confirmation")
    narx,tr,update=[read_json(frozen/f) for f in ("narx.json","transition.json","updates.json")]
    model=BrakeResponseModel(narx,tr,update)
    d=load_run(cap,run)
    checked(cap,{"runs/"+run+"/steps.csv":next(r["steps_sha256"] for r in receipt["roles"] if r["id"]==run)})
    obs,_=observed_rows(Replay(model,d),d,run,"opened_confirmation")
    row=obs.set_index("frame").loc[frame]
    if row["mode"]!="braking":
        raise ValueError("Select a braking target frame")
    x=row[["entry","prior_a","brake","delta_brake","delta_throttle"]].to_numpy(float)
    examples=np.asarray(update["response"]["examples"])
    dist=np.linalg.norm((examples-x)/model.scale,axis=1)
    ids=np.lexsort((np.arange(len(examples)),dist))[:model.response["k"]]
    train=read_runs(receipt["roles"],lambda r:r["role"]=="train",narx["dt"])
    data=dict(train)
    refs=[r for r in make_training_rows(train,narx) if r["phase"]=="braking" and r["v"]>.05]
    if len(refs)!=len(examples):
        raise ValueError("Training reference reconstruction differs")
    neighbours=[]
    for idx in ids:
        r=refs[idx]
        j=r["row_index"]
        d0=data[r["run_id"]]
        direct=r["x"][[1,2,4,8,7]]*np.array([1,1,-1,-1,1])
        if r["run_id"]!=model.response["runs"][idx] or not np.allclose(direct,examples[idx],rtol=0,atol=1e-10):
            raise ValueError("Training row identity differs")
        future=d0.speed_mps.iloc[j+1:j+7]
        neighbours.append(dict(run=r["run_id"],target_frame=int(d0.frame.iloc[j+1]),distance=dist[idx],
            reference_within_frozen_radius=dist[ids[-1]]<=model.response["radius"],
            entry=direct[0],prior_a=direct[1],brake=direct[2],delta_brake=direct[3],delta_throttle=direct[4],
            actual_next=future.iloc[0],min_next_6=future.min() if len(future)==6 else None,
            residual_mps=model.residual[idx],gear=d0.actual_gear.iloc[j]))
    return obs[obs.frame.between(frame-2,frame+1)],pd.DataFrame(neighbours)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    parser.add_argument("--run",required=True)
    parser.add_argument("--frame",type=int,required=True,help="Target frame immediately before stopping")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    frames,neighbours=inspect(args.evaluation,args.run,args.frame)
    if args.output:
        args.output.mkdir(parents=True,exist_ok=False)
        frames.to_csv(args.output/"approach_frames.csv",index=False)
        neighbours.to_csv(args.output/"training_neighbours.csv",index=False)
    print(frames[["frame","entry","prior_a","brake","measured","prediction","error","gear_before"]].to_string(index=False))
    print(neighbours.to_string(index=False))

