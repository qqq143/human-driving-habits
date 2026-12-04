"""Read-only reconstruction of round 16 models, including under Python 3.8."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from verify_round13 import checked
from drivedna_offline.personal_driving.coast_response import Response16
from drivedna_offline.personal_driving.low_speed_transitions import frozen_models
from drivedna_offline.simulation.common import read_json

WEIGHTS = ("narx.json", "transition.json", "updates.json", "launch.json", "release.json", "full_release_response.json")


def load_snapshot(folder):
    receipt = read_json(folder/"freeze.json")
    if receipt.get("schema") != "round16-dynamics-v1" or receipt.get("status") != "frozen":
        raise ValueError("Expected a sealed round 16 snapshot")
    checked(ROOT, receipt["code"])
    checked(folder, receipt["files"])
    config = read_json(folder/"config.json")
    parent = ROOT/config["parent_freeze"]
    if receipt["parent_sha256"] != config["parent_sha256"]:
        raise ValueError("Primary baseline binding changed")
    checked(parent, {"freeze.json": receipt["parent_sha256"]})
    inherited = read_json(parent/"freeze.json")
    checked(folder, {name: inherited["files"][name] for name in WEIGHTS})
    selection = read_json(folder/"selection.json")
    if receipt["components"] != selection["selected"]:
        raise ValueError("Snapshot differs from the selected development candidate")
    fit = read_json(folder/"response.json")
    train = {r["id"] for r in receipt["roles"] if r["role"]=="train"}
    if (len(train) != len(receipt["training"]) or train != set(receipt["training"])
            or train & {r["id"] for r in receipt["confirmation"]}):
        raise ValueError("Inconsistent train/confirmation roles")
    source_lists = [fit["coast"]["runs"], fit["waiting"]["runs"]]
    source_lists.extend(cell.get("matched_range_runs",cell["runs"]) for cell in fit["release"].values())
    if any(not set(group)<=train for group in source_lists):
        raise ValueError("Candidate has support from outside training")
    primary, historical = frozen_models(folder, inherited, config)
    round15 = historical["candidate"]
    return receipt, config, primary, {"round14": historical["round14"], "round15": round15,
                                      "candidate": Response16(round15,fit,receipt["components"])}

