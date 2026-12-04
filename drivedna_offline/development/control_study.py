"""Bounded CARLA actuator candidate; the original runner still owns all ticks.

Python 3.8 runtime. Reporting uses the main Python environment. Old controllers,
source hashes, results and policy pointers are not rewritten.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

from drivedna_offline.simulation.common import ROOT, read_json, write_json, digest, file_digest, load_config


class ActuationLimiter:
    """Bound only ordinary actuator increases. Emergency bypasses every ramp."""
    def __init__(self, throttle_rate, brake_rate, dt):
        if any(not math.isfinite(x) or x <= 0 for x in (throttle_rate, brake_rate, dt)):
            raise ValueError("Positive finite actuator rates and timestep required")
        self.throttle_rate, self.brake_rate, self.dt = throttle_rate, brake_rate, dt
        self.throttle = self.brake = 0.

    def step(self, throttle, brake, emergency=False):
        if emergency:
            self.throttle, self.brake = 0., 1.
        else:
            if any(not math.isfinite(x) or not 0 <= x <= 1 for x in (throttle, brake)):
                raise ValueError("Invalid normalized control")
            if brake > 0:
                self.throttle = 0.
                self.brake = min(brake, self.brake+self.brake_rate*self.dt)
            else:
                self.brake = 0.
                self.throttle = min(throttle, self.throttle+self.throttle_rate*self.dt)
        return self.throttle, self.brake


@contextmanager
def installed_candidate(settings):
    from drivedna_offline.simulation import runner
    original = runner.load_controller

    def factory(config):
        official = original(config)
        class Candidate(official):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.limiter = ActuationLimiter(settings["throttle_rise_per_second"],
                    settings["brake_rise_per_second"], config["fixed_delta_seconds"])

            def run_step(self, speed, waypoint):
                control = super().run_step(speed, waypoint)
                control.throttle, control.brake = self.limiter.step(control.throttle, control.brake)
                # runner applies stop-hold and emergency full braking AFTER this.
                return control
        return Candidate

    runner.load_controller = factory
    try:
        yield
    finally:
        runner.load_controller = original


def run(phase="development", gate=None, config_path=ROOT/"configs/control_development.json"):
    from drivedna_offline.contextual.policy import ContextEngine, region_rules
    from drivedna_offline.contextual.runtime import installed_observer, sources
    from drivedna_offline.simulation import runner
    from drivedna_offline.simulation.cli import prepare_suite, summarize_suite
    from drivedna_offline.simulation.session import TickLease
    config = read_json(config_path)
    if config["protocol"] != "actuator-slew-development-v1" or config["candidate_budget"] != 1:
        raise ValueError("Unsupported candidate protocol")
    ctx = read_json(ROOT/config["context_config"])
    geometry = read_json(ROOT/config["geometry"])
    if digest({k: v for k, v in geometry.items() if k != "geometry_hash"}) != geometry["geometry_hash"] or digest(ctx) != geometry["config_hash"]:
        raise ValueError("Frozen geometry/context changed")
    code_hash = file_digest(__file__)
    if phase == "confirmation":
        if gate is None:
            raise ValueError("Confirmation requires passed development gate")
        previous = read_json(Path(gate)/"control_evaluation.json")
        if previous["status"] != "passed" or previous["phase"] != "development" or previous["config_hash"] != digest(config) or previous["source_hash"] != code_hash:
            raise ValueError("Development candidate did not pass unchanged")
        for name, expected in previous["artifacts"].items():
            if file_digest(Path(gate)/name) != expected:
                raise ValueError("Development evidence changed")
    baseline = load_config()
    route = geometry["development" if phase == "development" else "confirmation"]
    repeats = config["repeats_"+phase]
    plans = [{"scenario": "stop", "case_id": case, "repeat": n, "mode": mode, "pair_id": case+"_"+str(n),
              "run_id": case+"_"+str(n)+"_"+mode+"_"+uuid4().hex[:6]}
             for case in ctx["cases"] for n in range(1, repeats+1) for mode in ("uniform", "slew_candidate")]
    folder, suite = prepare_suite(baseline, ROOT/"reports/control_development", ["stop"], repeats, "control_"+phase, plans=plans)
    # Discovery checks the original baseline routes first; then bind the longer
    # already-frozen contextual route and its termination criteria together.
    baseline = suite["config"]
    for key, value in ctx["continuous"].items():
        if key in baseline["scenarios"]["stop"]:
            baseline["scenarios"]["stop"][key] = value
    baseline["scenarios"]["stop"].update(stop_station_m=route["goal_station_m"], cruise_speed_mps=ctx["policy"]["cruise_speed_mps"])
    suite["config_hash"] = digest(baseline)
    suite.update(routes={"stop": route}, shared_safety=ctx["safety"], control_development=config,
                 candidate_code_hash=code_hash, context_code=sources(), geometry_hash=geometry["geometry_hash"])
    suite["manifest_hash"] = digest({k: v for k, v in suite.items() if k != "manifest_hash"})
    write_json(folder/"suite.json", suite)
    manifest = {"phase": phase, "config": config, "context": ctx, "source_hash": code_hash,
        "context_sources": sources(), "gate": str(gate) if gate else None, "status": "running", "map_hash": geometry["opendrive_sha256"]}
    write_json(folder/"control_manifest.json", manifest)
    print(folder, flush=True)
    try:
        with TickLease(baseline["host"], baseline["port"]):
            for plan in plans:
                if file_digest(__file__) != code_hash or sources() != manifest["context_sources"]:
                    raise RuntimeError("Implementation changed during frozen experiment")
                client, _, _ = runner.connect(baseline)
                actual_map = client.get_world().get_map()
                if actual_map.name != geometry["map"] or hashlib.sha256(actual_map.to_opendrive().encode()).hexdigest() != geometry["opendrive_sha256"]:
                    raise ValueError("Map differs from frozen geometry")
                rf = folder/"runs"/plan["run_id"]
                engine = ContextEngine(plan["run_id"], route, geometry["opendrive_sha256"],
                    region_rules(route, geometry["opendrive_sha256"], plan["case_id"], ctx["policy"]), ctx["policy"])
                with installed_observer(engine, rf, True, suite["config"]):
                    if plan["mode"] == "slew_candidate":
                        with installed_candidate(config):
                            result = runner.run_one(suite, plan, rf)
                    else:
                        result = runner.run_one(suite, plan, rf)
                print(plan["run_id"], result["status"], result["end_reason"], flush=True)
                summarize_suite(folder)
                if result.get("interrupted") or not result["cleanup"]["success"]:
                    break
    except (Exception, KeyboardInterrupt) as exc:
        manifest["error"] = repr(exc)
    manifest["status"] = "finished"
    manifest["artifacts"] = {str(p.relative_to(folder)): file_digest(p) for p in (folder/"runs").rglob("*") if p.is_file()}
    write_json(folder/"control_manifest.json", manifest)
    summarize_suite(folder)
    print(folder, flush=True)
    return folder


def report(folder):
    import pandas as pd
    from drivedna_offline.simulation.report import render_suite
    folder = Path(folder).resolve()
    manifest = read_json(folder/"control_manifest.json")
    suite = read_json(folder/"suite.json")
    config, ctx = manifest["config"], manifest["context"]
    for name, checksum in manifest["artifacts"].items():
        if file_digest(folder/name) != checksum:
            raise ValueError("Control experiment artifact changed")
    rows = []
    for plan in suite["plans"]:
        rf = folder/"runs"/plan["run_id"]
        r = read_json(rf/"report.json")
        entry = {**plan, "status": "not_executed", "metrics": r.get("metrics", {}), "end_reason": r["end_reason"]}
        path = rf/"steps.csv"
        if path.exists():
            d = pd.read_csv(path)
            if len(d):
                context = pd.read_json(rf/"context.jsonl", lines=True)
                jerk = d.jerk_mps3.dropna().abs()
                matched = d.merge(context[["frame", "active_cap_mps"]], on="frame", validate="one_to_one")
                entry.update(jerk_p95_mps3=float(jerk.quantile(.95)) if len(jerk) else None,
                    jerk_peak_mps3=float(jerk.max()) if len(jerk) else None,
                    active_cap_overshoot_mps=float((matched.speed_mps-matched.active_cap_mps).clip(lower=0).max()),
                    emergency_frames=int(d.emergency_reason.notna().sum()),
                    initial_state={k: float(d.iloc[0][k]) for k in ("x_m", "y_m", "z_m", "yaw_deg", "speed_mps")})
                checks = {"driving": r["status"] == "passed", "cleanup": r["cleanup"]["success"],
                    "context_coverage": len(context) == len(d),
                    "valid_context": context.quality.eq("verified_simulation_ground_truth").all().item(),
                    "cap": entry["active_cap_overshoot_mps"] <= ctx["continuous"]["max_speed_overshoot_mps"],
                    "legacy_comfort": entry["jerk_p95_mps3"] is not None and entry["jerk_p95_mps3"] <= ctx["continuous"]["max_jerk_p95_mps3"]}
                if plan["mode"] == "slew_candidate":
                    checks.update(jerk_p95=entry["jerk_p95_mps3"] is not None and entry["jerk_p95_mps3"] <= config["max_jerk_p95_mps3"],
                        jerk_peak=entry["jerk_peak_mps3"] is not None and entry["jerk_peak_mps3"] <= config["max_jerk_peak_mps3"],
                        normal_run_no_emergency=entry["emergency_frames"] == 0)
                entry.update(checks=checks, status="passed" if all(checks.values()) else "failed")
        rows.append(entry)
    pairs = []
    for pair_id in sorted({p["pair_id"] for p in rows}):
        a, b = [r for r in rows if r["pair_id"] == pair_id]
        ar, br = [read_json(folder/"runs"/x["run_id"]/"report.json") for x in (a, b)]
        same = (all(ar.get(k) == br.get(k) for k in ("route_id", "map", "vehicle", "seed", "config_hash", "software"))
            and bool(a.get("initial_state") and b.get("initial_state"))
            and all(abs(a["initial_state"][k]-b["initial_state"][k]) <= 1e-4 for k in a.get("initial_state", {})))
        gain = 1-b["jerk_p95_mps3"]/a["jerk_p95_mps3"] if a.get("jerk_p95_mps3") and b.get("jerk_p95_mps3") is not None else None
        pairs.append({"pair_id": pair_id, "comparable": same, "jerk_p95_relative_gain": gain,
            "status": "passed" if same and a["status"] == b["status"] == "passed" and gain is not None and gain >= config["minimum_relative_jerk_p95_gain"] else "failed"})
    evaluation = {"phase": manifest["phase"], "config_hash": digest(config), "source_hash": manifest["source_hash"],
        "status": "passed" if all(x["status"] == "passed" for x in rows+pairs) and not manifest.get("error") else "failed",
        "actual_runs": sum(x["status"] != "not_executed" for x in rows), "planned_runs": len(rows), "runs": rows, "pairs": pairs,
        "artifacts": {**manifest["artifacts"], "suite.json": file_digest(folder/"suite.json"),
                      "control_manifest.json": file_digest(folder/"control_manifest.json")},
        "activation": "none", "personal_mapping": "not_executed", "source_kind": "carla_simulation"}
    if evaluation["actual_runs"] == 0:
        evaluation["status"] = "not_executed"
    target = folder/"control_evaluation.json"
    if target.exists() and read_json(target) != evaluation:
        raise ValueError("Existing evaluation differs; preserve original and create a new review")
    write_json(target, evaluation)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("metrics", "checks", "initial_state")} for r in rows]).to_csv(folder/"control_metrics.csv", index=False)
    render_suite(folder)
    lines = ["# 低速控制增强：有界开发对照", "", "使用仿真真值；开发状态：**"+evaluation["status"]+"**。",
        "实际运行 "+str(evaluation["actual_runs"])+" / "+str(evaluation["planned_runs"])+"；个人参数校准未执行，未启用新策略。",
        "保留普通 PID、参考规划、车辆物理、步长与约束。候选只限制常规油门／刹车指令上升速度；紧急制动和停车保持优先。",
        "旧路线已曝光；新门槛是工程开发筛选，不是道路安全或用户舒适性认证。", "",
        "| 运行 | 完整状态 | jerk p95 m/s³ | jerk peak m/s³ | 失败项 |", "|---|---|---:|---:|---|"]
    for r in rows:
        lines.append("| "+" | ".join(str(v) for v in (r["run_id"], r["status"], r.get("jerk_p95_mps3"),
            r.get("jerk_peak_mps3"), ", ".join(k for k, passed in r.get("checks", {}).items() if not passed)))+" |")
    lines += ["", "配对结果见 control_evaluation.json；曲线见 report.html。后者保留原 runner 的路线完成状态，完整候选结论以本报告为准。"]
    (folder/"control_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(evaluation, ensure_ascii=False), flush=True)
    return evaluation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "report"])
    p.add_argument("--phase", choices=["development", "confirmation"], default="development")
    p.add_argument("--gate", type=Path)
    p.add_argument("--folder", type=Path)
    args = p.parse_args()
    if args.action == "run":
        run(args.phase, args.gate)
    else:
        if args.folder is None:
            p.error("report needs --folder")
        report(args.folder)


if __name__ == "__main__":
    main()
