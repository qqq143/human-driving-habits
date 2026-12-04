"""Durable per-step CSV and event JSONL; partial runs remain inspectable."""

import csv
import json
import math
from pathlib import Path

from .common import write_json

STEP_COLUMNS = [
    "sample_index", "frame", "command_frame", "simulation_time_s", "elapsed_s",
    "x_m", "y_m", "z_m", "yaw_deg", "vx_mps", "vy_mps", "vz_mps", "speed_mps",
    "sim_ax_mps2", "sim_ay_mps2", "sim_az_mps2", "acceleration_mps2", "jerk_mps3",
    "route_station_m", "lateral_error_m", "distance_to_route_m", "goal_distance_m",
    "target_speed_mps", "throttle", "brake", "steer", "quality",
    "reference_acceleration_mps2", "reference_jerk_mps3", "emergency_reason",
    "preference_blend", "preference_acceleration_mps2", "preference_deceleration_mps2", "preference_cruise_mps",
    "preference_jerk_limit_mps3",
]

FIELD_SCHEMA = {
    "preference_blend": "smoothstep of episode elapsed time over frozen transition duration; null for legacy runs",
    "preference_parameters": "effective reference acceleration/deceleration in m/s^2 and cruise speed m/s; not measured vehicle acceleration",
    "coordinate_system": "CARLA/Unreal left-handed world frame: X forward, Y right, Z up; meters; yaw degrees",
    "source_kind": "carla_simulation", "ground_truth": "使用仿真真值",
    "frame": "CARLA server frame, not a reindexed timestamp",
    "elapsed_s": "snapshot elapsed_seconds minus episode first logged snapshot; warmup excluded",
    "speed_mps": "sqrt(vx^2 + vy^2 + vz^2) from actor snapshot velocity",
    "sim_a*_mps2": "CARLA actor snapshot acceleration vector; no finite-difference substitution",
    "acceleration_mps2": "(speed[t]-speed[t-1])/dt for consecutive frames and configured dt; first row null",
    "jerk_mps3": "(acceleration[t]-acceleration[t-1])/dt on consecutive valid intervals; first two rows null",
    "lateral_error_m": "signed XY cross product to closest frozen route segment divided by segment length; positive right in CARLA's handedness",
    "distance_to_route_m": "XY Euclidean distance to the closest point on the finite reference polyline",
    "goal_distance_m": "XY Euclidean distance from vehicle actor origin to fixed goal point; stop target is actor origin, not bumper",
    "controls": "throttle/brake in [0,1], steer in [-1,1]; command_frame identifies the resulting snapshot frame, null for initial observation",
    "missing": "empty CSV cell and JSON null; never substituted with zero",
    "reference_acceleration_mps2": "change in commanded reference speed / fixed dt; not physical measured acceleration",
    "reference_jerk_mps3": "change in reference acceleration / fixed dt; target/bounds clamps can override the nominal comfort ramp",
    "emergency_reason": "nullable reason for common full-brake override; comfort limits cannot suppress it",
}


class RunLog:
    def __init__(self, folder, delta_seconds):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.delta = delta_seconds
        self.previous = None
        self.rows = []
        self._stream = (self.folder / "steps.csv").open("x", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._stream, fieldnames=STEP_COLUMNS)
        self._writer.writeheader()
        self._stream.flush()
        self._events = (self.folder / "events.jsonl").open("x", encoding="utf-8")
        write_json(self.folder / "field_schema.json", FIELD_SCHEMA)

    def append(self, observation):
        row = {key: observation.get(key) for key in STEP_COLUMNS}
        row["sample_index"] = len(self.rows)
        row["acceleration_mps2"] = None
        row["jerk_mps3"] = None
        row["quality"] = "initial_observation"
        if self.previous:
            dt = row["simulation_time_s"] - self.previous["simulation_time_s"]
            if row["frame"] == self.previous["frame"] + 1 and math.isclose(dt, self.delta, abs_tol=1e-6):
                row["acceleration_mps2"] = (row["speed_mps"] - self.previous["speed_mps"]) / dt
                if self.previous["acceleration_mps2"] is not None:
                    row["jerk_mps3"] = (row["acceleration_mps2"] - self.previous["acceleration_mps2"]) / dt
                row["quality"] = "valid"
            else:
                row["quality"] = "frame_or_time_gap"
        for value in row.values():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Non-finite telemetry cannot be written as an observation")
        self._writer.writerow(row)
        self._stream.flush()
        self.rows.append(row)
        self.previous = row
        return row

    def event(self, event):
        self._events.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        self._events.flush()

    def close(self):
        self._stream.close()
        self._events.close()


def read_steps(path):
    result = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            result.append({key: (value or None) if key in {"quality", "emergency_reason"} else (None if value == "" else float(value))
                           for key, value in row.items()})
    return result
