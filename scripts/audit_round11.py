"""Reconcile original CARLA frames and compare two frozen models on common starts."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drivedna_offline.simulation.common import read_json, write_json, file_digest
from drivedna_offline.personal_driving.extensions.hybrid import samples, FEATURES
from drivedna_offline.personal_driving.low_speed.evaluate import causal_frame, rollout_validation, verify_capture


def training_stops(evaluation, output):
    """Describe observed forward braking transitions using training telemetry only."""
    manifest = read_json(evaluation / "manifest.json")
    rows = []
    for item in manifest["input_roles"]:
        if item["role"] != "train":
            continue
        run = ROOT / "reports/low_speed" / item["capture"] / "runs" / item["id"]
        assert file_digest(run / "steps.csv") == item["steps_sha256"]
        raw = pd.read_csv(run / "steps.csv")
        actual = pd.read_json(run / "dynamics.jsonl", lines=True)
        data, _ = causal_frame(raw, actual, manifest["config"]["model"]["dt"], "speed_norm")
        speed = data.speed_mps
        # Descriptive slice fixed for diagnosis after the gate. It does not change scoring.
        mask = (data.acceleration_mps2.notna() & (speed.shift() >= .5) & (speed <= .05)
                & (actual.actual_brake > 0) & (actual.actual_throttle == 0) & (actual.actual_gear > 0))
        for i in data.index[mask]:
            rows.append(dict(run=item["id"], capture=item["capture"], state_frame=int(data.frame[i-1]),
                target_frame=int(data.frame[i]), state_speed_mps=speed[i-1], target_speed_mps=speed[i],
                prior_acceleration_mps2=data.acceleration_mps2[i-1], measured_acceleration_mps2=data.acceleration_mps2[i],
                previous_brake=actual.actual_brake[i-1], applied_brake=actual.actual_brake[i],
                gear=int(actual.actual_gear[i]), phase=actual.phase_applied[i]))
    with output.open("x", encoding="utf-8", newline="") as handle:
        pd.DataFrame(rows, columns=("run","capture","state_frame","target_frame","state_speed_mps",
            "target_speed_mps","prior_acceleration_mps2","measured_acceleration_mps2","previous_brake",
            "applied_brake","gear","phase")).to_csv(handle, index=False)
    print("training stop transitions:", len(rows))


def audit(evaluation, baseline, output, external_baseline=False):
    current = read_json(evaluation / "manifest.json")
    capture = Path(current["capture"])
    receipt = verify_capture(capture)
    source = read_json(baseline / "manifest.json")
    if not external_baseline and current["capture_sha256"] != source["capture_sha256"]:
        raise ValueError("Common-window comparison requires the same capture")
    if external_baseline and any(current["config"][key] != source["config"][key]
                                 for key in ("velocity_signal", "model", "rollout")):
        raise ValueError("Incompatible comparison protocol")
    output.mkdir(parents=True, exist_ok=False)
    frames, alignment, spikes, one_step = {}, [], [], []
    cfg = receipt["config"]
    for plan in cfg["plans"]:
        name = plan["id"]
        run = capture / "runs" / name
        raw = pd.read_csv(run / "steps.csv")
        dynamics = pd.read_json(run / "dynamics.jsonl", lines=True)
        aligned, _ = causal_frame(raw, dynamics, cfg["model"]["dt"], cfg["velocity_signal"])
        peak = int(raw.jerk_mps3.abs().idxmax())
        alignment.append(dict(run=name, role=plan["role"], rows=len(raw),
            field_schema_sha256=file_digest(run / "field_schema.json"),
            frame_gaps=int((raw.frame.diff().iloc[1:] != 1).sum()),
            time_gaps=int((abs(raw.simulation_time_s.diff().iloc[1:]-.05)>1e-6).sum()),
            command_frame_mismatches=int((raw.command_frame.iloc[1:]!=raw.frame.iloc[1:]).sum()),
            max_throttle_delta=float(abs(raw.throttle-dynamics.actual_throttle).max()),
            max_brake_delta=float(abs(raw.brake-dynamics.actual_brake).max()),
            peak_frame=int(raw.frame[peak]),jerk_abs_peak=float(abs(raw.jerk_mps3[peak])),
            jerk_abs_p95=float(raw.jerk_mps3.abs().quantile(.95))))
        for i in range(max(0,peak-2),min(len(raw),peak+3)):
            spikes.append(dict(run=name,role=plan["role"],offset=i-peak,
                **raw.loc[i,["frame","speed_mps","acceleration_mps2","jerk_mps3"]].to_dict(),
                **dynamics.loc[i,["phase_applied","actual_gear","actual_throttle","actual_brake","forward_speed_mps","forward_api_acceleration_mps2"]].to_dict()))
        if plan["role"]=="validation":
            frames[name]=aligned
    summaries={}
    for label,manifest in [("prior" if external_baseline else "fixed",source),("selected",current)]:
        model=read_json(Path(manifest["model_directory"])/"model.json")
        settings=dict(cfg["model"],delay_steps=model["delay_steps"])
        rows=samples(list(frames.items()),settings)
        for row in rows:
            cell=model["modes"][row["mode"]]
            i=row["row_index"]
            d=frames[row["run_id"]]
            x=row["x"]
            outside=(x<np.array(cell["feature_lower"])-1e-8)|(x>np.array(cell["feature_upper"])+1e-8)
            error=None
            if "coefficients" in cell:
                error=(float(x/np.asarray(cell["scale"])@np.asarray(cell["coefficients"]))-row["target"])*model["dt"]
            one_step.append(dict(model=label,run=row["run_id"],state_frame=int(d.frame[i]),
                command_frame=int(d.frame[i+1-model["delay_steps"]]),target_frame=int(d.frame[i+1]),
                mode=row["mode"],actual_outside_features=",".join(np.asarray(FEATURES)[outside]),error_mps=error))
        trace=[]
        summaries[label]=rollout_validation(model,list(frames.items()),cfg["rollout"],trace=trace,start_index=3)
        pd.DataFrame(trace).to_csv(output/(label+"_common_windows.csv"),index=False)
    stats=pd.DataFrame(one_step)
    stats["transition_from"]=stats.groupby(["model","run"])["mode"].shift()
    stats["at_transition"]=stats.transition_from.notna() & (stats.transition_from!=stats["mode"])
    stats["near_transition"]=stats.groupby(["model","run"])["at_transition"].transform(lambda v:v.rolling(5,center=True,min_periods=1).max().astype(bool))
    stats.to_csv(output/"one_step.csv",index=False)
    pd.DataFrame(alignment).to_csv(output/"alignment.csv",index=False)
    pd.DataFrame(spikes).to_csv(output/"jerk_peaks.csv",index=False)
    write_json(output/"common_window_comparison.json",summaries)
    write_json(output/"provenance.json", {"evaluated_capture": str(capture),
        "baseline_evaluation": str(baseline.resolve()), "selected_evaluation": str(evaluation.resolve()),
        "common_start_index": 3, "external_frozen_baseline": external_baseline})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline",type=Path)
    mode.add_argument("--training-stops",action="store_true",
                      help="Inspect train-only abrupt stop transitions; --output is a new CSV")
    parser.add_argument("--external-baseline", action="store_true",
                        help="Score a previously frozen model on these new validation runs")
    args=parser.parse_args()
    if args.training_stops:
        training_stops(args.evaluation,args.output)
    else:
        audit(args.evaluation,args.baseline,args.output,args.external_baseline)
