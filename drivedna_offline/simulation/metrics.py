"""Per-run outcomes against predeclared scenario gates; never pool units."""

import math
import statistics


def _percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def calculate_metrics(rows, collision_events, route, rules, *, end_reason, cleanup):
    metrics = {"sample_count": len(rows), "route_completion": None, "lateral_rmse_m": None,
               "lateral_p95_abs_m": None, "lateral_max_abs_m": None, "endpoint_error_m": None,
               "stop_position_error_m": None, "final_speed_mps": None, "runtime_simulation_s": None,
               "collision_event_count": len(collision_events), "acceleration_valid_samples": 0,
               "jerk_valid_samples": 0, "jerk_p95_abs_mps3": None, "speed_max_mps": None,
               "gap_count": 0}
    if not rows:
        return {"status": "not_executed", "metrics": metrics, "failed_checks": [end_reason]}
    lateral = [abs(row["lateral_error_m"]) for row in rows if row["lateral_error_m"] is not None]
    jerk = [abs(row["jerk_mps3"]) for row in rows if row["jerk_mps3"] is not None]
    metrics.update(
        route_completion=min(1.0, max(row["route_station_m"] for row in rows) / route["goal_station_m"]),
        lateral_rmse_m=math.sqrt(statistics.fmean(v * v for v in lateral)) if lateral else None,
        lateral_p95_abs_m=_percentile(lateral, 0.95), lateral_max_abs_m=max(lateral) if lateral else None,
        endpoint_error_m=rows[-1]["goal_distance_m"],
        stop_position_error_m=rows[-1]["goal_distance_m"] if route["scenario"] == "stop" else None,
        final_speed_mps=rows[-1]["speed_mps"], runtime_simulation_s=rows[-1]["elapsed_s"] - rows[0]["elapsed_s"],
        acceleration_valid_samples=sum(row["acceleration_mps2"] is not None for row in rows),
        jerk_valid_samples=len(jerk), jerk_p95_abs_mps3=_percentile(jerk, 0.95),
        speed_max_mps=max(row["speed_mps"] for row in rows),
        gap_count=sum(row["quality"] == "frame_or_time_gap" for row in rows),
    )
    checks = {
        "scenario_completed": end_reason == "completed",
        "minimum_completion": metrics["route_completion"] >= rules["minimum_completion"],
        "lateral_error": metrics["lateral_max_abs_m"] is not None and metrics["lateral_max_abs_m"] <= rules["max_lateral_error_m"],
        "collision_events": len(collision_events) <= rules["max_collision_events"],
        "continuous_clock": metrics["gap_count"] == 0,
        "resources_cleaned": cleanup.get("success") is True,
    }
    if route["scenario"] == "stop":
        checks["stop_position"] = metrics["stop_position_error_m"] <= rules["max_stop_position_error_m"]
        checks["stopped_speed"] = metrics["final_speed_mps"] <= rules["stopped_speed_mps"]
        tail = []
        for row in reversed(rows):
            if row["speed_mps"] > rules["stopped_speed_mps"] or row["goal_distance_m"] > rules["max_stop_position_error_m"]:
                break
            tail.append(row)
        metrics["stopped_hold_s"] = tail[0]["elapsed_s"] - tail[-1]["elapsed_s"] if tail else 0.0
        checks["stop_hold"] = metrics["stopped_hold_s"] + 1e-6 >= rules["stop_hold_seconds"]
    else:
        checks["endpoint_error"] = metrics["endpoint_error_m"] <= rules["max_endpoint_error_m"]
    failed = [key for key, passed in checks.items() if not passed]
    return {"status": "failed" if failed else "passed", "metrics": metrics,
            "checks": checks, "failed_checks": failed}


def repeat_summary(reports):
    result = []
    for scenario in ("straight", "stop", "curve"):
        selected = [r for r in reports if r["scenario"] == scenario]
        differences = {}
        for field in ("route_completion", "lateral_max_abs_m", "stop_position_error_m", "runtime_simulation_s", "jerk_p95_abs_mps3"):
            values = [r.get("metrics", {}).get(field) for r in selected]
            values = [v for v in values if v is not None]
            differences[field] = {"n": len(values), "min": min(values) if values else None,
                                  "max": max(values) if values else None,
                                  "range": max(values) - min(values) if values else None,
                                  "mean": statistics.fmean(values) if values else None,
                                  "sample_std": statistics.stdev(values) if len(values) >= 2 else None}
        result.append({"scenario": scenario, "runs": len(selected),
                       "passed": sum(r["status"] == "passed" for r in selected),
                       "failed": sum(r["status"] == "failed" for r in selected),
                       "not_executed": sum(r["status"] == "not_executed" for r in selected),
                       "differences": differences})
    return result
