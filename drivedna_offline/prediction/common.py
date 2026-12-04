"""Strict, auditable prediction artifacts and fixed task configuration."""
import importlib.metadata
from pathlib import Path
import sys

import numpy as np

from drivedna_offline.simulation.common import ROOT, digest, dumps, file_digest, read_json, utc_now, write_json
from drivedna_offline.round5.common import seal, load_sealed, require_inside

TASK = ROOT / "configs/prediction_task.json"
OUTPUT = ROOT / "outputs/prediction"
REPORTS = ROOT / "reports/round7"
METHODS = ("constant_speed", "constant_acceleration", "ridge")
STRATA = ("stopped", "near_constant", "accelerating", "decelerating")


def load_task(path=TASK):
    config = read_json(path)
    fixed = {"task_version": "speed-forecast-v1", "history_seconds": 5.0, "future_seconds": 3.0,
             "sample_step_seconds": 0.1, "anchor_stride_seconds": 1.0,
             "input_fields": ["speed_mps", "accel_mps2"], "output_unit": "m/s",
             "holdout_conclusion": "exploratory_previously_exposed_holdout"}
    for key, expected in fixed.items():
        if config.get(key) != expected:
            raise ValueError("Unsupported or changed task definition: " + key)
    if not 0 < config["timestamp_tolerance_seconds"] < 1e-4:
        raise ValueError("Timestamp tolerance must not hide missing samples")
    alphas = config["ridge"]["alphas"]
    if not alphas or len(alphas) > 5 or len(set(alphas)) != len(alphas) or any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("Use at most five unique positive finite ridge alphas")
    if config["postprocess"] != {"minimum_mps": 0.0, "maximum_mps": 90.0, "applies_to": list(METHODS)}:
        raise ValueError("Postprocessing must be predeclared and identical for all methods")
    if config["ridge"]["refit_on_validation"] or not config["ridge"]["fit_intercept"]:
        raise ValueError("This task fits only train data with an unpenalized intercept")
    if config["ridge"]["solver"] != "numpy_svd" or config["ridge"]["standardize_ddof"] != 0 or config["ridge"]["constant_scale"] != 1.0:
        raise ValueError("Unsupported Ridge preprocessing or solver")
    if config["evaluation"]["horizons_seconds"] != [1.0,2.0,3.0]:
        raise ValueError("Report the frozen 1/2/3-second horizons")
    if config["strata"]["lookback_seconds"] != 1.0 or any(not np.isfinite(config["strata"][k]) or config["strata"][k] < 0 for k in ("stopped_max_mps","near_constant_abs_acceleration_mps2")):
        raise ValueError("Invalid fixed input-only classification rules")
    return config


def source_hashes():
    paths = list((ROOT / "drivedna_offline/prediction").glob("*.py"))
    for folder in ("data", "features", "evaluation"):
        paths += list((ROOT / "drivedna_offline" / folder).rglob("*.py"))
    paths += [ROOT / "drivedna_offline/round5/data.py", ROOT / "drivedna_offline/round5/common.py", ROOT / "drivedna_offline/simulation/common.py"]
    return {str(p.relative_to(ROOT)): file_digest(p) for p in sorted(paths)}


def check_sources(expected):
    for name, checksum in expected.items():
        if file_digest(ROOT / name) != checksum:
            raise ValueError("Code changed after freeze; create a new documented experiment: " + name)


def versions():
    return {"python": sys.version, "numpy": np.__version__,
            **{name: importlib.metadata.version(name) for name in ("pandas", "matplotlib", "streamlit")},
            "ridge_implementation": "NumPy float64 SVD; no scikit-learn or neural network dependency",
            "requirements_lock_sha256": file_digest(ROOT/"requirements-lock.txt")}


def check_raw(manifest):
    if file_digest(manifest["index_path"]) != manifest["index_sha256"]:
        raise ValueError("Source index changed")
    for entry in manifest["entries"]:
        if file_digest(entry["actual_path"]) != entry["sha256"]:
            raise ValueError("Source CSV changed: " + entry["session_id"])


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError("Refusing to overwrite an immutable experiment artifact: " + str(path))
    else:
        write_json(path, value)
