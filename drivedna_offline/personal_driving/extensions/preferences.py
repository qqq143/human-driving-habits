"""Read-only frozen feedback-trip bridge; smooth, bounded episode transitions."""
import json
import math
from pathlib import Path
import sqlite3
from copy import deepcopy


def read_trip(database, dataset, driver, scenario, trip_id):
    path=Path(database).resolve()
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as connection:
        connection.row_factory=sqlite3.Row
        row=connection.execute("SELECT * FROM feedback_trips WHERE trip_id=?",(trip_id,)).fetchone()
    if row is None or (row["dataset_id"],row["driver_id"],row["scenario"])!=(dataset,driver,scenario):
        raise ValueError("Unknown or mismatched feedback trip")
    payload=json.loads(row["payload"])
    return {"status":row["status"],"snapshot":payload,"control_eligible":False,
            "scope":"Existing controller receipt does not authorize MPC; preview only"}


class PreferenceTransition:
    """Consumes a frozen snapshot, never accumulates repeated requests."""
    ALLOWED=("acceleration_ramp_mps2","stop_deceleration_mps2","reference_jerk_limit_mps3","cruise_speed_mps")
    def __init__(self, snapshot, identity, bounds):
        if tuple(snapshot[k] for k in ("dataset_id","driver_id","scenario","trip_id"))!=tuple(identity):
            raise ValueError("Preference episode identity mismatch")
        self.snapshot=deepcopy(snapshot);self.bounds=deepcopy(bounds);self.ended=False;self.last=-1.
        if not math.isfinite(snapshot["transition_seconds"]) or snapshot["transition_seconds"]<=0 or not math.isfinite(snapshot["effective_at_s"]) or snapshot["effective_at_s"]<0:
            raise ValueError("Invalid transition timing")
        for side in ("before","after"):
            values=snapshot[side][snapshot["scenario"]]
            if set(values)-set(self.ALLOWED):raise ValueError("Unsupported preference parameter")
            for k,v in values.items():
                if v is not None and (not math.isfinite(v) or not bounds[k][0]<=v<=bounds[k][1]):
                    raise ValueError("Preference outside validated engineering range")

    def step(self, elapsed, trip_status="running", emergency=False):
        if not math.isfinite(elapsed) or elapsed<self.last:raise ValueError("Nonmonotonic episode clock")
        self.last=elapsed
        if trip_status!="running":self.ended=True
        if self.ended:return {"status":"expired","overrides":{},"control_eligible":False}
        p=self.snapshot;scene=p["scenario"]
        u=min(1.,max(0.,(elapsed-p["effective_at_s"])/p["transition_seconds"]))
        alpha=u*u*(3-2*u);result={}
        for key,old in p["before"][scene].items():
            target=p["after"][scene][key]
            if old is None or target is None:
                # Null jerk means unlimited in the old reference controller.
                # Finite v2 bounds therefore need separate validation, not a guess.
                result[key]=None
            else:result[key]=old+alpha*(target-old)
        return {"status":"preview_only","overrides":result,"blend":alpha,"control_eligible":False,
                "emergency_override":emergency,"throttle":0. if emergency else None,"brake":1. if emergency else None,
                "null_parameter_reason":"unlimited_reference_not_automatically_transferred_to_mpc" if None in result.values() else None}
