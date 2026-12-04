"""Source-verified, whole-trip comparison of three frozen human habit references."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from collect_round17 import new_folder
from drivedna_offline.contextual.events import extract_events
from drivedna_offline.features.extract import extract_features
from drivedna_offline.round5.common import load_sealed, seal
from drivedna_offline.round5.data import load_entry
from drivedna_offline.simulation.common import file_digest, read_json, write_json

BEHAVIORS = ("launch", "normal_deceleration")
CONFIG = ROOT/"configs/round17.json"


def subjects(roles, primary):
    counts = {}
    for r in roles:
        counts.setdefault(r["driver_id"], Counter())[r["role"]] += 1
        if r["role"] == "test" and r["test_exposure"] == primary:
            counts[r["driver_id"]]["reserved"] += 1
    target = sorted(counts, key=lambda k:(-counts[k]["reserved"], -counts[k]["train"], k))[0]
    vehicles = {r["vehicle_id"] for r in roles if r["driver_id"] == target}
    others = [k for k in counts if k != target and counts[k]["train"] >= 2]
    others.sort(key=lambda k:(-len(vehicles & {r["vehicle_id"] for r in roles if r["driver_id"]==k and r["role"]=="train"}),-counts[k]["train"],k))
    return target, others[0] if others else None


def archive(cfg):
    where, report = ROOT/cfg["processed"], ROOT/cfg["report"]
    manifest = load_sealed(where/"manifest.json")
    roles = load_sealed(where/"splits.json")["assignments"]
    if len({r["trip_key"] for r in roles})!=len(roles) or len({r["sha256"] for r in roles})!=len(roles):
        raise ValueError("Duplicate original trip or source bytes across roles")
    source = {r["trip_key"]:r for r in manifest["entries"]}
    if len(source)!=len(manifest["entries"]) or {k for k,v in source.items() if v["status"]=="usable"}!={r["trip_key"] for r in roles}:
        raise ValueError("Source inventory and inherited split disagree")
    index=Path(manifest["index_path"])
    if file_digest(index)!=manifest["index_sha256"]:
        raise ValueError("Original DriveDNA index changed")
    assigned={r["trip_key"]:r for r in roles}
    for k,r in assigned.items():
        if any(r[field]!=source[k][field] for field in ("sha256","driver_id","vehicle_id","dataset_id","session_id")):
            raise ValueError("Indexed identity or frozen source differs: "+k)
    paths=set()
    for r in source.values():
        if r.get("sha256"):
            path=Path(r["actual_path"])
            if file_digest(path)!=r["sha256"]:raise ValueError("Changed raw CSV: "+str(path))
            paths.add(path.resolve())
    if paths!={p.resolve() for p in index.parent.rglob("*.csv") if p.resolve()!=index.resolve()}:
        raise ValueError("Local collection changed; inventory new files before evaluation")
    receipt=load_sealed(report/"receipt.json")
    if file_digest(report/"quality.json")!=receipt["artifacts"]["quality.json"]:
        raise ValueError("Historical row quality digest changed")
    quality={r["trip_key"]:r.get("quality") or {} for r in read_json(report/"quality.json")}
    inventory=[]
    for key,r in source.items():
        q=quality[key];a=assigned.get(key,{})
        inventory.append(dict(trip_key=key,dataset=r["dataset_id"],driver=r["driver_id"],vehicle=r["vehicle_id"],trip=r["session_id"],
            role=a.get("role"),test_exposure=a.get("test_exposure"),sha256=r.get("sha256"),path=r.get("actual_path"),
            status=r["status"],reason=r.get("reason"),human_seconds=q.get("valid_seconds"),segments=q.get("segment_count"),
            human_valid_rows=q.get("valid_rows"),excluded_rows=q.get("excluded_rows"),gaps=q.get("time_gap_count"),road="unknown",location="unknown",
            valid_fields=",".join(k for k,v in q.get("field_quality",{}).items() if v["fraction"]<1),
            missing_fields=",".join(q.get("missing_fields",[])),field_missing_fraction=str({k:v["fraction"] for k,v in q.get("field_quality",{}).items()})))
    return roles,source,inventory


def launches(frame, settings):
    events=[]; rejected=Counter()
    for segment, part in frame[frame.valid_for_profile.eq(True)].groupby("segment_id"):
        t=part.t_rel_s.to_numpy(float);v=part.speed_mps.to_numpy(float);idx=part.index.to_numpy()
        stopped=v<=settings["stopped_mps"]
        starts=np.flatnonzero(stopped & ~np.r_[False,stopped[:-1]])
        for start in starts:
            end=start
            while end+1<len(v) and stopped[end+1]:end+=1
            if end+1==len(v):
                rejected["stationary_to_segment_end"]+=1
                continue
            if t[end]-t[start]+1e-8<settings["minimum_standstill_s"]:
                rejected["short_stationary_plateau"]+=1
                continue
            j=end+1
            while j<len(v) and not stopped[j] and v[j]<settings["end_mps"] and t[j]-t[end]<=settings["max_duration_s"]:j+=1
            if j>=len(v) or v[j]<settings["end_mps"] or t[j]-t[end]>settings["max_duration_s"]:
                rejected["no_target_before_stop_gap_or_timeout"]+=1
                continue
            duration=t[j]-t[end];intensity=(v[j]-v[end])/duration
            if duration+1e-8<settings["min_duration_s"] or not settings["minimum_mps2"]<=intensity<=settings["maximum_mps2"]:
                rejected["duration_or_intensity_outside_protocol"]+=1
                continue
            events.append(dict(behavior="launch",value_mps2=float(intensity),start_row=int(idx[end]),end_row=int(idx[j]),
                               start_s=t[end],end_s=t[j],segment=int(segment),entry_mps=v[end],exit_mps=v[j]))
    return events,rejected


def measure(entry, role, cfg, protocol, event_spec):
    drive=extract_features(load_entry(entry,protocol))
    frame=drive.frame
    if not frame.loc[frame.valid_for_profile,"is_human"].eq(1).all():
        raise ValueError("Unverified manual control")
    normal,diag=extract_events(frame,{},event_spec)
    events,excluded=launches(frame,cfg["launch"])
    rows=[]
    for e in normal:
        if e["maneuver"]=="regular_deceleration_proxy" and e["speed_band_mps"]==cfg["decel_band"]:
            i,j=e["start_row"],e["end_row"]
            rows.append(dict(behavior="normal_deceleration",value_mps2=e["magnitude_p50_mps2"],
                start_row=i,end_row=j,segment=e["segment_id"],start_s=e["start_s"],end_s=e["end_s"],
                entry_mps=frame.speed_mps.iloc[i-1],exit_mps=frame.speed_mps.iloc[j]))
    meta={k:role[k] for k in ("driver_id","vehicle_id","trip_key","session_id","role","sha256","test_exposure")}
    summaries=[]
    for name,group in (("launch",events),("normal_deceleration",rows)):
        values=[e["value_mps2"] for e in group]
        rejections=dict(excluded) if name=="launch" else dict(outside_speed_band=sum(e["maneuver"]=="regular_deceleration_proxy" and e["speed_band_mps"]!=cfg["decel_band"] for e in normal),
            eligible_intensity_rows_too_short=int(((frame.accel_mps2<=-event_spec["min_abs_acceleration_mps2"]) &
                (frame.accel_mps2>=-event_spec["max_abs_acceleration_mps2"]) & (frame.speed_mps>=cfg["decel_band"][0]) & (frame.speed_mps<cfg["decel_band"][1])).sum())-sum(e["end_row"]-e["start_row"]+1 for e in rows))
        summaries.append(dict(meta,behavior=name,event_count=len(values),observed_mps2=float(np.median(values)) if values else None,
            qualifies=len(values)>=cfg["minimum_events_each_trip"],exclusions=rejections,
            invalid_or_nonhuman_rows=len(frame)-diag["human_valid_rows"],unavailable_derivative_rows=len(frame)-diag["derivative_rows"]))
    return [dict(meta,**e) for e in events+rows],summaries


def references(stats,cfg):
    if not stats or any(r["role"]!="train" for r in stats):
        raise ValueError("Reference statistics require training only")
    output={}
    for behavior in BEHAVIORS:
        trips=[r for r in stats if r["behavior"]==behavior and r["qualifies"]]
        by_driver={}
        for d in sorted({r["driver_id"] for r in trips}):
            group=[r for r in trips if r["driver_id"]==d]
            if len(group)>=cfg["minimum_train_trips"]:
                by_driver[d]=dict(value=float(np.mean([r["observed_mps2"] for r in group])),trips=[r["trip_key"] for r in group],
                                  events=sum(r["event_count"] for r in group),vehicles=sorted({r["vehicle_id"] for r in group}))
        output[behavior]=dict(eligible_sources=by_driver,unified=float(np.mean([v["value"] for v in by_driver.values()])) if by_driver else None,
            correct=by_driver.get(cfg["target"],{}).get("value"),mismatch=by_driver.get(cfg["mismatch"],{}).get("value"))
    return output


def prepare(out):
    cfg=read_json(CONFIG)["human"]
    roles,source,inventory=archive(cfg)
    if subjects(roles,cfg["primary_test_exposure"])!=(cfg["target"],cfg["mismatch"]):
        raise ValueError("Predeclared selection differs from role coverage")
    pd.DataFrame(inventory).to_csv(out/"human_inventory.csv",index=False)
    protocol=read_json(ROOT/cfg["source"]);event_spec=read_json(ROOT/cfg["context_events"])["events"]
    events=[];stats=[]
    for r in roles:
        if r["role"]=="train":
            e,s=measure(source[r["trip_key"]],r,cfg,protocol,event_spec);events.extend(e);stats.extend(s)
    refs=references(stats,cfg)
    pd.DataFrame(events).to_csv(out/"training_events.csv",index=False)
    pd.DataFrame(stats).to_csv(out/"training_trips.csv",index=False)
    result=seal(dict(schema="round17-habits-frozen",config=cfg,protocol=protocol,event_spec=event_spec,
        implementation_sha256=file_digest(Path(__file__)),index_sha256=file_digest(ROOT/"data/raw/drivedna_sample/index.csv"),
        roles=roles,references=refs,held=[r for r in roles if r["driver_id"]==cfg["target"] and r["role"]=="test"],
        files={p.name:file_digest(p) for p in out.glob("*.csv")}))
    write_json(out/"freeze.json",result)
    print("Frozen target, mismatch, train trips, held trips:",cfg["target"],cfg["mismatch"],sum(r["role"]=="train" for r in roles),len(result["held"]))


def compare(stats,refs):
    rows=[]
    for s in stats:
        group=refs[s["behavior"]]
        row=dict(s)
        for arm in ("unified","correct","mismatch"):
            pred=group[arm];row[arm+"_mps2"]=pred
            signed=None if s["observed_mps2"] is None or pred is None else pred-s["observed_mps2"]
            row[arm+"_signed"]=signed
            row[arm+"_absolute"]=None if signed is None else abs(signed)
        for other in ("unified","mismatch"):
            a=row[other+"_absolute"];b=row["correct_absolute"]
            row["gain_vs_"+other]=a-b if a is not None and b is not None else None
        rows.append(row)
    return rows


def score(out,folder):
    frozen=load_sealed(folder/"freeze.json");cfg=frozen["config"]
    if frozen["schema"]!="round17-habits-frozen" or file_digest(Path(__file__))!=frozen["implementation_sha256"]:
        raise ValueError("Frozen human scoring implementation mismatch")
    for name,sha in frozen["files"].items():
        if file_digest(folder/name)!=sha:raise ValueError("Frozen evidence changed")
    roles,source,_=archive(cfg)
    expected=[r for r in roles if r["driver_id"]==cfg["target"] and r["role"]=="test"]
    if roles!=frozen["roles"] or frozen["held"]!=expected:raise ValueError("Holdout role mismatch")
    events=[];stats=[]
    for r in expected:
        e,s=measure(source[r["trip_key"]],r,cfg,frozen["protocol"],frozen["event_spec"]);events.extend(e);stats.extend(s)
    pairs=compare(stats,frozen["references"])
    pd.DataFrame(events).to_csv(out/"held_events.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"trip_comparisons.csv",index=False)
    results={}
    for name in BEHAVIORS:
        rows=[p for p in pairs if p["behavior"]==name and p["qualifies"] and p["test_exposure"]==cfg["primary_test_exposure"]]
        cells={}
        for other in ("unified","mismatch"):
            available=[r["gain_vs_"+other] for r in rows if r["gain_vs_"+other] is not None]
            cells[other]=dict(trips=len(available),mean_reduction_mps2=float(np.mean(available)) if available else None,
                better_trips=sum(v>0 for v in available),complete=bool(rows) and len(available)==len(rows))
        enough=(len(rows)>=cfg["minimum_held_trips"] and all(v["complete"] for v in cells.values()))
        passed=enough and all(v["better_trips"]==len(rows) for v in cells.values())
        results[name]=dict(status="passed" if passed else "failed" if enough else "insufficient_evidence",
            qualified_primary_trips=[r["session_id"] for r in rows],eligible_for_mapping=passed,arms=cells)
    write_json(out/"manifest.json",seal(dict(schema="round17-habits-comparison",freeze=str(folder.resolve()),freeze_sha256=file_digest(folder/"freeze.json"),
        target=cfg["target"],mismatch=cfg["mismatch"],behaviors=results,files={p.name:file_digest(p) for p in out.glob("*.csv")})))
    print(results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="command",required=True);sub.add_parser("prepare")
    sub.add_parser("score").add_argument("--freeze",type=Path,required=True)
    args=cli.parse_args()
    if args.command=="prepare":prepare(new_folder("human_freeze"))
    else:score(new_folder("human_score"),args.freeze)
