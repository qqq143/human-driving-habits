"""Reference polyline geometry in CARLA's left-handed world coordinates."""

import math


def angle_delta(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def route_stations(points):
    stations = [0.0]
    for a, b in zip(points, points[1:]):
        stations.append(stations[-1] + math.hypot(b["x"] - a["x"], b["y"] - a["y"]))
    if len(points) < 2 or stations[-1] <= 0:
        raise ValueError("Route must contain at least two distinct points")
    return stations


def project_route(x, y, points, stations=None):
    stations = stations or route_stations(points)
    best = None
    for i, (a, b) in enumerate(zip(points, points[1:])):
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        length2 = dx * dx + dy * dy
        if length2 <= 1e-12:
            continue
        t = min(1.0, max(0.0, ((x - a["x"]) * dx + (y - a["y"]) * dy) / length2))
        px, py = a["x"] + t * dx, a["y"] + t * dy
        distance2 = (x - px) ** 2 + (y - py) ** 2
        cross = dx * (y - a["y"]) - dy * (x - a["x"])
        row = {"station_m": stations[i] + t * math.sqrt(length2),
               "lateral_error_m": cross / math.sqrt(length2),
               "distance_to_route_m": math.sqrt(distance2), "segment": i}
        if best is None or distance2 < best[0]:
            best = distance2, row
    if best is None:
        raise ValueError("Route has no valid segment")
    return best[1]


def point_at_station(points, stations, station):
    station = min(stations[-1], max(0.0, station))
    for i in range(len(points) - 1):
        if stations[i + 1] >= station and stations[i + 1] > stations[i]:
            t = (station - stations[i]) / (stations[i + 1] - stations[i])
            return {axis: points[i][axis] + t * (points[i + 1][axis] - points[i][axis]) for axis in ("x", "y", "z")}
    return {axis: points[-1][axis] for axis in ("x", "y", "z")}


def target_speed(config, scenario, elapsed_s, remaining_m):
    rules, control = config["scenarios"][scenario], config["controller"]
    speed = min(rules["cruise_speed_mps"], max(0.0, elapsed_s - control["start_hold_seconds"]) * control["acceleration_ramp_mps2"])
    if scenario == "stop":
        usable = max(0.0, remaining_m - control["stop_buffer_m"])
        speed = min(speed, math.sqrt(2.0 * control["stop_deceleration_mps2"] * usable),
                    control["stop_position_gain_per_second"] * usable)
    return speed
