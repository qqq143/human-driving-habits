"""Read-only connection, exact version and world-tick verification (Python 3.8+)."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import carla


def main():
    parser = argparse.ArgumentParser(description="Verify an already started CARLA server without changing its world.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--expected-version", default="0.9.15")
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/carla/startup_verification.json")
    args = parser.parse_args()
    result = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": args.host, "port": args.port, "expected_version": args.expected_version,
        "python": sys.version, "executable": sys.executable,
        "package_version": version("carla"), "status": "failed",
        "scope": "version, map, blueprint catalogue and advancing world snapshots; no actors spawned or world settings changed",
    }
    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(3.0)
        result["client_version"] = client.get_client_version()
        if result["client_version"] != args.expected_version or result["package_version"] != args.expected_version:
            raise RuntimeError("Local client/package does not match the required version")
        deadline = time.monotonic() + args.startup_timeout
        result["connection_attempts"] = 0
        while True:
            result["connection_attempts"] += 1
            try:
                result["server_version"] = client.get_server_version()
                break
            except RuntimeError as exc:
                result["last_connection_error"] = str(exc)
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1.0)
                # A client created before the server listens can retain a failed
                # transport. Reconnect instead of repeatedly using that client.
                client = carla.Client(args.host, args.port)
                client.set_timeout(3.0)
        if result["server_version"] != args.expected_version:
            raise RuntimeError("Server version does not exactly match client and required version")
        cache = args.output.resolve().parent / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        if not client.set_files_base_folder(str(cache)):
            raise RuntimeError("Could not set the client map cache directory")
        result["client_cache"] = str(cache)
        client.set_timeout(20.0)
        world = client.get_world()
        map_object = world.get_map()
        result["map"] = map_object.name
        result["spawn_points"] = len(map_object.get_spawn_points())
        result["vehicle_blueprints"] = len(world.get_blueprint_library().filter("vehicle.*"))
        result["synchronous_mode"] = world.get_settings().synchronous_mode
        if result["synchronous_mode"]:
            raise RuntimeError("World is synchronous; another client must tick it. Verification does not alter settings.")
        snapshots = [world.wait_for_tick(20.0) for _ in range(4)]
        result["frames"] = [item.frame for item in snapshots]
        result["simulation_seconds"] = [item.timestamp.elapsed_seconds for item in snapshots]
        if not all(a < b for a, b in zip(result["frames"], result["frames"][1:])):
            raise RuntimeError("World frames did not advance")
        if not all(a < b for a, b in zip(result["simulation_seconds"], result["simulation_seconds"][1:])):
            raise RuntimeError("Simulation clock did not advance")
        result["status"] = "passed"
    except Exception as exc:
        result["error"] = str(exc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print("Report:", args.output.resolve())
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
