"""Discover and freeze routes from the connected server's actual road topology."""

import math
import random

from .common import digest
from .geometry import angle_delta, route_stations


def waypoint_record(wp):
    p, r = wp.transform.location, wp.transform.rotation
    return {"x": p.x, "y": p.y, "z": p.z, "yaw_deg": r.yaw,
            "pitch_deg": r.pitch, "roll_deg": r.roll, "road_id": wp.road_id,
            "lane_id": wp.lane_id, "s": wp.s, "lane_width_m": wp.lane_width,
            "is_junction": wp.is_junction}


def _key(wp):
    return wp.road_id, wp.lane_id, round(wp.s, 4)


def _straight(start, spacing, length):
    path, distance = [start], 0.0
    while distance < length:
        choices = [w for w in path[-1].next(spacing) if not w.is_junction
                   and abs(angle_delta(w.transform.rotation.yaw, start.transform.rotation.yaw)) < 3.0]
        if len(choices) != 1:
            return None
        nxt = choices[0]
        if _key(nxt) in {_key(w) for w in path}:
            return None
        distance += nxt.transform.location.distance(path[-1].transform.location)
        path.append(nxt)
    return path


def _curve(start, rules):
    spacing = rules["spacing_m"]
    # Bounded topology search; all branching is explicitly frozen in the output.
    stack = [([start], 0.0, 0.0, 0.0)]
    explored = 0
    while stack and explored < 5000:
        path, distance, turned, exit_distance = stack.pop()
        explored += 1
        current = path[-1]
        if (rules["curve_min_length_m"] <= distance <= rules["curve_max_length_m"]
                and rules["curve_min_heading_change_deg"] <= abs(turned) <= rules["curve_max_heading_change_deg"]
                and not current.is_junction and exit_distance >= 10.0):
            return path
        if distance >= rules["curve_max_length_m"] or abs(turned) > rules["curve_max_heading_change_deg"]:
            continue
        visited = {_key(w) for w in path}
        for nxt in reversed(sorted(current.next(spacing), key=_key)):
            if _key(nxt) in visited:
                continue
            step = current.transform.location.distance(nxt.transform.location)
            change = angle_delta(nxt.transform.rotation.yaw, current.transform.rotation.yaw)
            if step <= 0.01 or step > spacing * 2 or abs(change) > 40:
                continue
            new_turn = turned + change
            exiting = exit_distance + step if abs(new_turn) >= rules["curve_min_heading_change_deg"] and not nxt.is_junction else 0.0
            stack.append((path + [nxt], distance + step, new_turn, exiting))
    return None


def discover_routes(world, config):
    map_object = world.get_map()
    starts = [map_object.get_waypoint(t.location) for t in map_object.get_spawn_points()]
    starts = [wp for wp in starts if wp is not None and not wp.is_junction]
    starts.sort(key=_key)
    random.Random(config["seed"]).shuffle(starts)
    straight, curve = None, None
    for start in starts:
        if straight is None:
            straight = _straight(start, config["route"]["spacing_m"], config["route"]["straight_length_m"])
        if curve is None:
            curve = _curve(start, config["route"])
        if straight and curve:
            break
    if straight is None or curve is None:
        raise RuntimeError("Installed map does not provide the required straight and turning routes under this configuration")
    result = {}
    for scenario, waypoints in (("straight", straight), ("stop", straight), ("curve", curve)):
        points = [waypoint_record(wp) for wp in waypoints]
        stations = route_stations(points)
        goal = config["scenarios"]["stop"]["stop_station_m"] if scenario == "stop" else stations[-1]
        if goal <= 0 or goal > stations[-1]:
            raise ValueError("Stop position must lie on the frozen reference route")
        record = {"scenario": scenario, "map": map_object.name, "points": points,
                  "length_m": stations[-1], "goal_station_m": goal,
                  "total_heading_change_deg": sum(angle_delta(b["yaw_deg"], a["yaw_deg"]) for a, b in zip(points, points[1:])),
                  "source": "CARLA map waypoint topology; simulation ground truth"}
        record["route_id"] = digest(record)
        result[scenario] = record
    return result
