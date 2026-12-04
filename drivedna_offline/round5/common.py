"""Standard-library artifact helpers, also importable under CARLA Python 3.8."""
from pathlib import Path

from drivedna_offline.simulation.common import ROOT, digest, file_digest, read_json, utc_now, write_json

PROTOCOL = ROOT / "configs/round5_protocol.json"
OUTPUT = ROOT / "reports/round5"


def seal(value):
    result = dict(value)
    result.pop("content_hash", None)
    result["content_hash"] = digest(result)
    return result


def verify(value):
    if value.get("content_hash") != digest({k: v for k, v in value.items() if k != "content_hash"}):
        raise ValueError("Frozen round-five artifact was modified")
    return value


def load_sealed(path):
    return verify(read_json(path))


def source_hashes():
    files = list((ROOT / "drivedna_offline").rglob("*.py"))
    files += [PROTOCOL, ROOT / "configs/simulation_baseline.json"]
    return {str(p.relative_to(ROOT)): file_digest(p) for p in sorted(files)}


def verify_sources(expected):
    for name, checksum in expected.items():
        if file_digest(ROOT / name) != checksum:
            raise ValueError("Code changed after freezing: " + name)


def require_inside(path, root=ROOT):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path != root and root not in path.parents:
        raise ValueError("Path must stay within " + str(root))
    return path
