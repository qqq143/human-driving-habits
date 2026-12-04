"""Round 19 batch directories, immutable receipts and inherited physical experiment."""
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drivedna_offline.round5.common import load_sealed, seal
from drivedna_offline.simulation.common import file_digest, read_json, write_json
from round18_archive import checked

BASE = ROOT / "reports/round19"
CONFIG = ROOT / "configs/round19.json"
CORE = ["configs/round19.json", "scripts/round19_archive.py"]
CAPTURE = CORE + ["scripts/round19_capture.py", "scripts/collect_round17.py",
                  "drivedna_offline/personal_driving/low_speed/collect.py", "drivedna_offline/simulation/session.py"]
MODEL = CORE + ["scripts/round19_dynamics.py", "scripts/round19_history.py", "scripts/verify_round19.py",
                "scripts/round17_scoring.py", "scripts/verify_round18.py", "scripts/round18.py"]
CONTROL = CORE + ["scripts/round19_solver.py", "scripts/round19_replay.py", "scripts/round19_runtime.py",
                  "scripts/replay_round18_mpc.py", "drivedna_offline/personal_driving/control.py",
                  "drivedna_offline/personal_driving/low_speed/integration.py", "configs/personal_driving.json"]


def uid():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "_" + uuid4().hex[:8]


def protocol():
    c = read_json(CONFIG)
    checked(ROOT / c["parent"] / "freeze.json", c["parent_sha256"])
    checked(ROOT / c["opened"] / "manifest.json", c["opened_sha256"])
    plans = c["plans"]
    if len({p["id"] for p in plans}) != len(plans) or len({p["seed"] for p in plans}) != len(plans):
        raise ValueError("Repeated acquisition plan")
    return c


def new_stage(name, sources=(), batch=None):
    batch = batch or os.environ.get("DRIVEDNA_ROUND19_BATCH")
    if not batch:
        for source in sources:
            parents = Path(source).resolve().parents
            batch = next((p for p in parents if p.parent == BASE and p.name.startswith("batch_")), None)
            if batch:
                break
    batch = Path(batch).resolve() if batch else BASE / ("batch_" + uid())
    if batch.parent != BASE or not batch.name.startswith("batch_"):
        raise ValueError("Expected a batch under reports/round19")
    folder = batch / (name + "_" + uid())
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    return folder


def link(folder, filename="manifest.json"):
    folder = Path(folder).resolve()
    return dict(path=str(folder), filename=filename, sha256=file_digest(folder / filename))


def deref(binding):
    folder = Path(binding["path"])
    checked(folder / binding["filename"], binding["sha256"])
    return folder


def finish(folder, kind, status, code=CORE, **values):
    files = {p.relative_to(folder).as_posix(): file_digest(p) for p in folder.rglob("*")
             if p.is_file() and p != folder / "manifest.json"}
    receipt = dict(schema="round19-v1", kind=kind, status=status, utc=datetime.now(timezone.utc).isoformat(),
                   code={s: file_digest(ROOT / s) for s in code}, files=files, **values)
    write_json(folder / "manifest.json", seal(receipt))
    print(kind, status, flush=True)
    return 0 if status == "passed" else 2


def receipt(folder, kind=None, passed=False):
    folder = Path(folder).resolve()
    r = load_sealed(folder / "manifest.json")
    if r.get("schema") != "round19-v1" or (kind and r.get("kind") != kind):
        raise ValueError("Wrong stage type: " + str(folder))
    if passed and r["status"] != "passed":
        raise ValueError(str(folder) + " status=" + r["status"])
    for name, checksum in r["code"].items():
        checked(ROOT / name, checksum)
    for name, checksum in r["files"].items():
        path = (folder / name).resolve()
        path.relative_to(folder)
        checked(path, checksum)
    return r


def table(path, rows, columns=None):
    rows = list(rows)
    fields = columns or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
