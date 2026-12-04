"""Strict artifact serialization and frozen protocol loading (stdlib only)."""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/simulation_baseline.json"
DEFAULT_OUTPUT = ROOT / "outputs/simulation"
STATUS_LABELS = {"passed": "已通过", "failed": "未通过", "not_executed": "未执行", "running": "未通过（运行中／未完成）"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def dumps(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(dumps(value).encode("utf-8")).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(dumps(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_config(path=DEFAULT_CONFIG):
    config = read_json(path)
    if config.get("protocol_version") != "carla-default-baseline-v1":
        raise ValueError("Unsupported baseline protocol")
    if set(config.get("scenarios", {})) != {"straight", "stop", "curve"}:
        raise ValueError("The protocol requires straight, stop and curve definitions")
    for key in ("fixed_delta_seconds", "rpc_timeout_seconds", "settle_seconds", "sensor_drain_seconds"):
        v = config[key]
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0:
            raise ValueError(key + " must be finite and positive")
    if config["fixed_delta_seconds"] > 0.1:
        raise ValueError("Physics delta must not exceed 0.1 s")
    for key in ("port", "repeats", "seed"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < (0 if key == "seed" else 1):
            raise ValueError("Invalid integer " + key)
    if config["port"] > 65533:
        raise ValueError("Invalid server port")
    for section in (config["route"], config["controller"]):
        for key, value in section.items():
            if isinstance(value, (int, float)):
                if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid route/controller parameter: " + key)
    for name in ("lateral", "longitudinal"):
        if set(config["controller"][name]) != {"K_P", "K_I", "K_D"}:
            raise ValueError("PID requires K_P, K_I and K_D")
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0
               for v in config["controller"][name].values()):
            raise ValueError("Invalid PID gain")
    for name in ("max_throttle", "max_brake", "max_steering"):
        if not 0 < config["controller"][name] <= 1:
            raise ValueError("Control limits must be in (0, 1]")
    if config["route"]["spacing_m"] <= 0 or config["controller"]["lookahead_base_m"] <= 0:
        raise ValueError("Route spacing and lookahead must be positive")
    for scenario, rules in config["scenarios"].items():
        for key, v in rules.items():
            if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0:
                raise ValueError("Invalid scenario threshold " + scenario + "." + key)
        if not 0 < rules["minimum_completion"] <= 1:
            raise ValueError("Completion must be in (0, 1]")
        for key in ("cruise_speed_mps", "timeout_seconds", "wall_timeout_seconds", "max_lateral_error_m"):
            if rules[key] <= 0:
                raise ValueError(key + " must be positive")
    return config
