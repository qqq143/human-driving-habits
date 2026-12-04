"""Read-only frame reconciliation on the frozen round 11 receipt."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drivedna_offline.simulation.common import file_digest, read_json, write_json
from drivedna_offline.personal_driving.low_speed.evaluate import causal_frame
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.personal_driving.extensions.hybrid import regime

BASE = ROOT / "reports/low_speed/evaluation_20261125T021225.457481+0000_6f7edb1e"


def load_run(capture, name):
    folder = capture / "runs" / name
    raw = pd.read_csv(folder / "steps.csv")
    dyn = pd.read_json(folder / "dynamics.jsonl", lines=True)
    frame, _ = causal_frame(raw, dyn, .05, "speed_norm")
    if not ((frame.frame.diff().iloc[1:] == 1).all() and
            np.allclose(frame.simulation_time_s.diff().iloc[1:], .05, atol=1e-6, rtol=0)):
        raise ValueError("Non-contiguous capture: " + name)
    for column in ("actual_throttle","actual_brake","actual_gear","forward_speed_mps",
                   "forward_api_acceleration_mps2","phase_applied"):
        frame[column] = dyn[column]
    return frame


def stop_indices(v, threshold=.05, count=3):
    return [i for i in range(1, len(v)-count+1)
            if v[i-1] > threshold and np.all(v[i:i+count] <= threshold)]


def audit(output):
    output.mkdir(parents=True, exist_ok=False)
    receipt = read_json(BASE/"manifest.json")
    for path, sha in receipt["artifacts"].items():
        if file_digest(ROOT/path) != sha:
            raise ValueError(path)
    shutil.copy2(BASE/"manifest.json", output/"baseline_manifest.json")
    shutil.copy2(Path(receipt["model_directory"])/"model.json", output/"baseline_model.json")
    trace = pd.read_csv(BASE/"windows.csv")
    events, failures = [], []
    for cap in {x["capture"] for x in receipt["input_roles"]}:
        verify_capture(ROOT/"reports/low_speed"/cap)
    for item in receipt["input_roles"]:
        name = item["id"]
        d = load_run(ROOT/"reports/low_speed"/item["capture"], name)
        v = d.speed_mps.to_numpy()
        brake = d.actual_brake.to_numpy()
        state = None
        labels = []
        for i in range(len(d)-1):
            state = regime(v[i], d.throttle[i+1], d.brake[i+1], state, .03)
            labels.append(state)
        for i in range(1,len(d)-1):
            if v[i-1] < .5 or v[i] > .05 or brake[i]<=0 or d.actual_throttle[i]!=0 or d.actual_gear[i]<=0:
                continue
            event = dict(run=name, role=item["role"], capture=item["capture"],
                         from_mode=labels[i-1], next_mode=labels[i])
            for side,j in [("before",i-1),("after",i)]:
                for key in ("frame","speed_mps","forward_speed_mps","actual_brake","actual_throttle",
                            "actual_gear","acceleration_mps2","forward_api_acceleration_mps2","phase_applied"):
                    event[side+"_"+key] = d[key][j]
            events.append(event)
        stops = stop_indices(v)
        for record in trace[(trace.run_id==name) & (trace.reason!="completed")].to_dict("records"):
            j = int(record["state_frame"]-d.frame[0]); end = j+1
            first = int(record["start_frame"]-d.frame[0])
            last = first + round(record["horizon_s"]/.05)
            inside = [k for k in stops if first<=k<=last]
            record.update(actual_throttle=d.actual_throttle[end],actual_brake=brake[end],
                          actual_gear=d.actual_gear[end],real_mode=labels[j],
                          actual_stop_frames=",".join(str(d.frame[k]) for k in inside),
                          relation=("actual_already_near_zero" if v[j]<=.05 else
                                    "before_observed_stop" if any(k>j for k in inside) else "moving_no_later_stop_in_window"))
            failures.append(record)
    e = pd.DataFrame(events)
    e.to_csv(output/"stop_signals.csv",index=False)
    f = pd.DataFrame(failures)
    f.to_csv(output/"first_failures.csv",index=False)
    f.groupby(["run_id","horizon_s","reason","relation"]).size().rename("windows").to_csv(output/"failure_counts.csv")
    print(e.groupby(["role","from_mode","next_mode"]).size())
    print(f.groupby(["reason","relation"]).size())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    audit(parser.parse_args().output)

