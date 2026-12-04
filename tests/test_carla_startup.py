"""Synthetic connection faults test the startup verifier without a CARLA server."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def load_verifier(monkeypatch):
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace())
    path = Path(__file__).resolve().parents[1] / "scripts/verify_carla.py"
    spec = importlib.util.spec_from_file_location("carla_startup_verifier_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "version", lambda _: "0.9.15")
    return module


@pytest.mark.parametrize("server_becomes_ready", [True, False])
def test_startup_reconnects_and_preserves_timeout_evidence(tmp_path, monkeypatch, server_becomes_ready):
    verifier = load_verifier(monkeypatch)
    attempts = []
    ticks = iter(range(10, 14))
    clock = [0.0]
    monkeypatch.setattr(verifier.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(verifier.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    world = SimpleNamespace(
        get_map=lambda: SimpleNamespace(name="SYNTHETIC_TEST_MAP", get_spawn_points=lambda: []),
        get_blueprint_library=lambda: SimpleNamespace(filter=lambda _: []),
        get_settings=lambda: SimpleNamespace(synchronous_mode=False),
    )

    def snapshot(_):
        frame = next(ticks)
        return SimpleNamespace(frame=frame, timestamp=SimpleNamespace(elapsed_seconds=frame * 0.05))

    world.wait_for_tick = snapshot

    class Client:
        def __init__(self, host, port):
            attempts.append(self)
            self.ready = server_becomes_ready and len(attempts) > 1

        def set_timeout(self, seconds):
            pass

        def get_client_version(self):
            return "0.9.15"

        def get_server_version(self):
            if not self.ready:
                raise RuntimeError("TEST FIXTURE: old transport cannot reconnect")
            return "0.9.15"

        def set_files_base_folder(self, path):
            return True

        def get_world(self):
            return world

    verifier.carla.Client = Client
    output = tmp_path / "startup.json"
    monkeypatch.setattr(sys, "argv", ["verify_carla.py", "--startup-timeout", "2", "--output", str(output)])
    code = verifier.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["connection_attempts"] == len(attempts)
    assert "TEST FIXTURE" in result["last_connection_error"]
    if server_becomes_ready:
        assert code == 0 and result["status"] == "passed"
        assert len(attempts) == 2 and result["frames"] == [10, 11, 12, 13]
    else:
        assert code == 1 and result["status"] == "failed"
        assert len(attempts) == 3 and "TEST FIXTURE" in result["error"]
        assert "frames" not in result
