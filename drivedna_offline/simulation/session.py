"""Exclusive tick ownership and restoration of resources/world settings."""

import os
from pathlib import Path

from .common import ROOT, digest

SETTING_FIELDS = ("synchronous_mode", "fixed_delta_seconds", "no_rendering_mode", "substepping",
                  "max_substep_delta_time", "max_substeps", "deterministic_ragdolls")


def settings_record(settings):
    return {key: getattr(settings, key) for key in SETTING_FIELDS if hasattr(settings, key)}


class TickLease:
    """OS-owned file lock prevents two project clients from advancing one server."""
    def __init__(self, host, port, directory=None):
        self.path = Path(directory or ROOT / "data/runtime") / ("carla_tick_" + digest([host, port])[:20] + ".lock")
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        self.stream.seek(0, 2)
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            self.stream = None
            raise RuntimeError("Another baseline client owns this CARLA tick lease") from exc
        return self

    def __exit__(self, *args):
        if self.stream is not None:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()


class WorldSession:
    def __init__(self, client, carla_module, config):
        self.client, self.carla, self.config = client, carla_module, config
        self.world = None
        self.original_settings = None
        self.original_weather = None
        self.actors = []
        self.pending_actor_ids = []
        self.last_frame = None
        self.cleanup = {"success": False, "errors": [], "actor_ids": [], "remaining_actor_ids": None}
        self.initialization = {}

    def initialize(self, map_name):
        self.world = self.client.get_world()
        original = self.world.get_settings()
        if original.synchronous_mode:
            raise RuntimeError("Server already synchronous; refuse to take over another tick owner")
        active = [a.id for a in self.world.get_actors() if a.type_id.startswith(("vehicle.", "walker.", "sensor."))]
        if active:
            raise RuntimeError("Refuse to reload a world containing other actors: " + str(active))
        self.original_settings = original
        self.original_weather = self.world.get_weather()
        if self.world.get_map().name.rsplit("/", 1)[-1] != map_name.rsplit("/", 1)[-1]:
            raise RuntimeError("World map changed after route freezing; prepare a new suite on the intended map")
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.config["fixed_delta_seconds"]
        settings.no_rendering_mode = self.config["no_rendering_mode"]
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        if hasattr(settings, "deterministic_ragdolls"):
            settings.deterministic_ragdolls = True
        self.world.apply_settings(settings)
        self.world = self.client.reload_world(False)
        self.world.set_pedestrians_seed(self.config["seed"])
        weather = self.world.get_weather()
        for key, value in self.config["weather"].items():
            setattr(weather, key, value)
        self.world.set_weather(weather)
        self.last_frame = self.world.get_snapshot().frame
        self.initialization = {"original_settings": settings_record(original),
                               "experiment_settings": settings_record(self.world.get_settings()),
                               "world_reloaded": True, "traffic_manager_used": False,
                               "seed": self.config["seed"]}
        return self.world

    def track(self, actor):
        self.actors.append(actor)
        if actor.id not in self.pending_actor_ids:
            self.pending_actor_ids.append(actor.id)
        return actor

    def tick(self):
        frame = self.world.tick(self.config["rpc_timeout_seconds"])
        snapshot = self.world.get_snapshot()
        if snapshot.frame != frame or (self.last_frame is not None and frame != self.last_frame + 1):
            raise RuntimeError("Unexpected frame advance; another client may be ticking")
        self.last_frame = frame
        return snapshot

    def close(self):
        errors = []
        ids = list(self.pending_actor_ids)
        self.cleanup["actor_ids"] = ids
        for actor in reversed(self.actors):
            if actor.type_id.startswith("sensor."):
                try:
                    actor.stop()
                except Exception as exc:
                    errors.append("sensor.stop: " + str(exc))
        if ids:
            try:
                replies = self.client.apply_batch_sync([self.carla.command.DestroyActor(i) for i in reversed(ids)], False)
                errors.extend("destroy: " + r.error for r in replies if r.error)
                # Server destruction and client actor-cache removal need not be
                # visible on the first returned frame. Check authoritative
                # snapshots with bounded drain ticks instead of stale proxies.
                for attempt in range(5):
                    frame = self.world.tick(self.config["rpc_timeout_seconds"])
                    snapshot = self.world.get_snapshot()
                    if snapshot.frame != frame:
                        continue
                    self.cleanup["remaining_actor_ids"] = [i for i in ids if snapshot.find(i) is not None]
                    self.cleanup["verification_frame"] = frame
                    self.cleanup["drain_ticks"] = attempt + 1
                    if not self.cleanup["remaining_actor_ids"]:
                        break
            except Exception as exc:
                errors.append("destroy/verify: " + str(exc))
        else:
            self.cleanup["remaining_actor_ids"] = []
        if self.original_settings is not None and self.world is not None:
            try:
                self.world.set_weather(self.original_weather)
                restored_weather = self.world.get_weather()
                self.cleanup["restored_weather"] = {k: getattr(restored_weather, k) for k in self.config["weather"]}
                if any(abs(getattr(restored_weather, k) - getattr(self.original_weather, k)) > 1e-5
                       for k in self.config["weather"]):
                    errors.append("Weather restoration did not match original")
            except Exception as exc:
                errors.append("restore_weather: " + str(exc))
            try:
                self.world.apply_settings(self.original_settings)
                restored = settings_record(self.world.get_settings())
                self.cleanup["restored_settings"] = restored
                if restored != settings_record(self.original_settings):
                    errors.append("World settings restoration did not match original")
            except Exception as exc:
                errors.append("restore_settings: " + str(exc))
        self.cleanup["errors"] = errors
        self.cleanup["success"] = not errors and self.cleanup["remaining_actor_ids"] == []
        return self.cleanup
