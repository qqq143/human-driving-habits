"""Frozen, interpretable preference rules, also usable by Python 3.8."""
from copy import deepcopy
from drivedna_offline.simulation.common import ROOT, digest, file_digest, read_json
from drivedna_offline.simulation.personalization import ReferencePlanner

PROTOCOL_PATH = ROOT / "configs/feedback_protocol.json"
OUTPUT = ROOT / "reports/round6"
LABELS = {"softer_start": "起步希望更柔和", "smoother_deceleration": "正常减速希望更平顺", "slower_curve": "过弯希望更慢一些"}


def protocol():
    return read_json(PROTOCOL_PATH)


def code_hashes():
    paths = list((ROOT / "drivedna_offline/feedback").glob("*.py"))
    paths += list((ROOT / "drivedna_offline/simulation").glob("*.py"))
    paths += [PROTOCOL_PATH, ROOT / "configs/simulation_baseline.json"]
    return {str(p.relative_to(ROOT)): file_digest(p) for p in sorted(paths)}


def verify_code(expected):
    for path, checksum in expected.items():
        if file_digest(ROOT / path) != checksum:
            raise ValueError("Validation software changed; a new evaluation is required: " + path)


def defaults(config):
    return {scene: {"acceleration_ramp_mps2": config["controller"]["acceleration_ramp_mps2"],
                    "stop_deceleration_mps2": config["controller"]["stop_deceleration_mps2"],
                    "reference_jerk_limit_mps3": None,
                    "cruise_speed_mps": rules["cruise_speed_mps"]}
            for scene, rules in config["scenarios"].items()}


def adjust(before, kind, scene, rules):
    rule = rules["rules"][kind]
    if scene not in rule["scenarios"]:
        raise ValueError("Feedback does not apply to this scenario")
    after, changes = deepcopy(before), []
    for parameter, bounds in rule["changes"].items():
        old = before[scene][parameter]
        requested = bounds["default_request"] if old is None else old * bounds["multiplier"]
        adopted = min(bounds["maximum"], max(bounds["minimum"], requested))
        after[scene][parameter] = adopted
        changes.append({"parameter": parameter, "unit": bounds["unit"], "original": old,
                        "requested": requested, "adopted": adopted, "rule": bounds,
                        "limitation": "clamped_to_engineering_bounds" if adopted != requested else None})
    return after, changes


class FeedbackPlanner:
    """Smooth parameter transition at a frozen episode boundary, no DB hot reads.

    Bounds are engineering proposals until the exact target and context pass
    CARLA validation. Emergency control bypasses this reference planner.
    """
    def __init__(self, config, scene, before, after, transition_seconds, effective_at_s=0.0):
        self.config = deepcopy(config)
        self.scene, self.before, self.after = scene, before[scene], after[scene]
        self.duration, self.start = transition_seconds, effective_at_s
        self.planner = ReferencePlanner(self.config, scene, dict(self.before))
        self.alpha, self.parameters = 0.0, dict(self.before)

    @property
    def acceleration(self):
        return self.planner.acceleration

    def step(self, elapsed_s, remaining_m, *, emergency=False):
        u = min(1.0, max(0.0, (elapsed_s - self.start) / self.duration))
        self.alpha = u * u * (3 - 2 * u)
        for key, old in self.before.items():
            target = self.after[key]
            if old is None or target is None:
                # null denotes no jerk limiter. Blend its inverse from zero,
                # avoiding a discontinuous jump from infinity to a finite cap.
                inverse = (1 - self.alpha) * (0 if old is None else 1 / old) + self.alpha * (0 if target is None else 1 / target)
                self.parameters[key] = None if inverse == 0 else 1 / inverse
            else:
                self.parameters[key] = old + (target - old) * self.alpha
        self.config["scenarios"][self.scene]["cruise_speed_mps"] = self.parameters["cruise_speed_mps"]
        self.planner.targets = dict(self.parameters)
        return self.planner.step(elapsed_s, remaining_m, emergency=emergency)
