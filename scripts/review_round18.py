"""Trace scored Model 3 failures against their frozen model and original training rows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from round18_archive import checked, frame_for, new_dir
from round18_models import load_snapshot, capture_roles
from drivedna_offline.personal_driving.extensions.hybrid import FEATURES, features
from drivedna_offline.personal_driving.launch_response import CausalReplay
from drivedna_offline.personal_driving.phase_dynamics import neighbours, transition_inputs
from drivedna_offline.round5.common import load_sealed
from drivedna_offline.simulation.common import file_digest, write_json


def phase_input(replay, j):
    return transition_inputs(
        replay.v[j], replay.a[j], replay.t[j+1], replay.b[j+1], replay.t[j], replay.b[j],
        replay.prior[j], replay.gear[j], replay.clock[j+1], replay.model.narx["hysteresis_mps"],
    )


def training_neighbours(model, source_rows, policy, query_replay, origin):
    """Map the exact indices used for the prediction back to source run and frame."""
    mode, cell, query = phase_input(query_replay, origin)
    key = cell if cell in model.cells else mode
    table = model.cells[key]
    ids, distances = neighbours(table.tree, table.z, np.asarray(query)/table.scale, table.k, table.decimals)
    weights = 1.0 / np.maximum(distances, 1e-7)**2
    rank_by_id = {int(index): rank for rank, index in enumerate(ids)}
    found = []
    index = 0
    for row in sorted(source_rows, key=lambda s: s["id"]):
        replay = CausalReplay(model, frame_for(row), policy)
        for j in range(1, len(replay.frames)-1):
            train_mode, train_cell, vector = phase_input(replay, j)
            if key not in (train_mode, train_cell):
                continue
            if index in rank_by_id:
                if not np.array_equal(table.x[index], vector) or table.y[index] != replay.v[j+1]:
                    raise ValueError("Training-row order differs from the frozen weights")
                rank = rank_by_id[index]
                found.append(dict(rank=rank+1, cell=key, index=index, distance=distances[rank],
                                  weight=weights[rank]/weights.sum(), run=row["id"], role=row["role"],
                                  state_frame=replay.frames[j], target_frame=replay.frames[j+1],
                                  speed_mps=replay.v[j], acceleration_mps2=replay.a[j], gear=int(replay.gear[j]),
                                  throttle=replay.t[j+1], brake=replay.b[j+1], outcome_mps=replay.v[j+1]))
            index += 1
    if index != len(table.x) or len(found) != len(ids):
        raise ValueError("Incomplete mapping to original training rows")
    return sorted(found, key=lambda x: x["rank"])


def bound_values(model, state, prev_throttle, prev_brake):
    if not state["outside"] or not hasattr(model, "bounds"):
        return None
    low, high = model.bounds[state["mode"]]
    x = features(state["input_speed"], state["input_acceleration"], state["throttle"], state["brake"],
                 prev_throttle, prev_brake)
    return json.dumps({field: {"value": v, "min": lo, "max": hi} for field, v, lo, hi in zip(FEATURES, x, low, high)
                       if field in state["outside"].split(",")}, allow_nan=False, separators=(",", ":"))


def cases(folder, result):
    choice = result["selected"]
    first = result["first_single_peak_failure"]
    if first is not None:
        yield "single_peak", first["run"], first["frame"]-4, first["frame"]+1
    windows = pd.read_csv(folder/"windows.csv")
    aborted = windows[(windows.model == choice) & windows.reason.notna()]
    if len(aborted):
        row = aborted.iloc[0]
        yield "first_aborted_window", row.run, int(row.start), int(row.end)
    events = pd.read_csv(folder/"events.csv")
    for row in events[(events.model == choice) & (~events.passed | ~events.complete)].itertuples():
        yield row.kind, row.run, int(row.start), int(row.end)
    controls = pd.read_csv(folder/"controls.csv")
    for row in controls[(controls.model == choice) & controls.eligible & ~controls.passed].itertuples():
        yield "moving_release", row.run, int(row.start), int(row.end)


def review(evaluation):
    result = load_sealed(evaluation/"manifest.json")
    if result["schema"] != "round18-confirm-v1" or not result["evaluation_complete"]:
        raise ValueError("Expected a complete sealed Round 18 evaluation")
    for name, sha in result["files"].items():
        checked(evaluation/name, sha)
    frozen, capture = Path(result["freeze"]), Path(result["capture"])
    checked(frozen/"freeze.json", result["freeze_sha256"])
    checked(capture/"manifest.json", result["capture_sha256"])
    receipt, cfg, limits, base, candidate = load_snapshot(frozen)
    roles = capture_roles(capture, frozen, receipt, cfg, limits, "confirmation")
    if roles != result["roles"] or result["selected"] != receipt["selected"]:
        raise ValueError("Evaluation roles or model differ from the freeze")
    models = {"R16": base, result["selected"]: candidate}
    policy = limits["round14_policy"]
    frames = {r["id"]: frame_for(r) for r in roles}
    out = new_dir("review")
    traces = []
    for kind, name, start, end in cases(evaluation/"paired", result):
        frame = frames[name]
        offset = int(frame.frame.iat[0])
        lo, hi = max(1, start-offset), min(end-offset, len(frame)-1)
        for label, model in models.items():
            replay = CausalReplay(model, frame, policy)
            free = {p["target_frame"]: p for p in replay.trajectory(lo, hi)}
            for j in range(lo, hi):
                observed = replay.single(j, True)
                n = int(replay.frames[j+1])
                step = free.get(n)
                traces.append(dict(case=kind, run=name, model=label, start=start, end=end, target_frame=n,
                    command_frame=int(frame.command_frame.iat[j+1]), gear=int(replay.gear[j]),
                    throttle=replay.t[j+1], brake=replay.b[j+1], actual_brake=frame.actual_brake.iat[j+1],
                    measured_origin=replay.v[j], measured_target=replay.v[j+1], forward_target=frame.forward_speed_mps.iat[j+1],
                    measured_origin_a=replay.a[j], reset_mode=observed["mode"], reset_rule=observed["rule"],
                    reset_raw=observed["raw"], reset_speed=observed["speed"], reset_reason=observed["reason"],
                    reset_outside=observed["outside"], free_entered=step is not None,
                    free_origin=step["input_speed"] if step else None, free_origin_a=step["input_acceleration"] if step else None,
                    free_mode=step["mode"] if step else None, free_raw=step["raw"] if step else None,
                    free_speed=step["speed"] if step else None, free_reason=step["reason"] if step else None,
                    free_outside=step["outside"] if step else None,
                    free_bounds=bound_values(model, step, replay.t[j], replay.b[j]) if step else None))
    files = {}
    if traces:
        pd.DataFrame(traces).to_csv(out/"reset_and_free.csv", index=False)
        files["reset_and_free.csv"] = file_digest(out/"reset_and_free.csv")
    first = result["first_single_peak_failure"]
    if first and result["selected"] == "phase":
        frame = frames[first["run"]]
        replay = CausalReplay(candidate, frame, policy)
        origin = int(first["frame"] - frame.frame.iat[0] - 1)
        nearest = training_neighbours(candidate, receipt["training"], policy, replay, origin)
        predicted_raw = sum(row["weight"]*row["outcome_mps"] for row in nearest)
        if not np.isclose(predicted_raw, replay.single(origin)["raw"], rtol=0, atol=1e-12):
            raise ValueError("Evidence does not reproduce the raw frozen prediction")
        with (out/"training_neighbours.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(nearest[0]))
            writer.writeheader()
            writer.writerows(nearest)
        files["training_neighbours.csv"] = file_digest(out/"training_neighbours.csv")
    write_json(out/"manifest.json", dict(evaluation=str(evaluation.resolve()),
               evaluation_sha256=file_digest(evaluation/"manifest.json"), selected=result["selected"],
               first_single_peak_failure=first, replay_rows=len(traces), files=files))
    print("Scored archive verified. Paired observed/free trace rows:", len(traces))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    review(parser.parse_args().evaluation)
