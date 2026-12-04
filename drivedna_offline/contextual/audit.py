"""Read only frozen development roles; preserve test content and previous artifacts."""
import argparse
from pathlib import Path
from uuid import uuid4
import numpy as np
import pandas as pd
from drivedna_offline.round8.pipeline import context
from drivedna_offline.simulation.common import ROOT, read_json, write_json, file_digest, digest, utc_now
from .events import extract_events, aggregate_evidence


def audit(config_path=ROOT/'configs/round10_context.json', output=None):
    config = read_json(config_path)
    run = utc_now().replace(':','').replace('-','').replace('+0000','Z')+'_'+uuid4().hex[:8]
    folder = Path(output) if output else ROOT/'reports/round10'/('audit_'+run)
    folder.mkdir(parents=True,exist_ok=False)
    write_json(folder/'config.json',config)
    _, prep, _, _, manifest, split, _ = context(ROOT/config['source_run'],require_code=False)
    roles = {a['trip_key']:a for a in split['assignments']}
    if len(roles)!=len(split['assignments']) or len({a['sha256'] for a in roles.values()})!=len(roles):
        raise ValueError('Duplicate or overlapping frozen assignments')
    write_json(folder/'frozen_splits.json',split)
    events, diagnostics = [], []
    for entry in manifest['entries']:
        if entry['status']!='usable': continue
        role = roles[entry['trip_key']]['role']
        info = {k:entry[k] for k in ('dataset_id','driver_id','vehicle_id','trip_key','session_id','sha256')}
        info.update(role=role, normalized_sha256=entry['normalized_sha256'],dataset_revision=entry['dataset_revision'],
                    source_ref=str(Path(manifest['index_path']).parent/'Dataset'/entry['vehicle_id']/entry['driver_id']/(entry['session_id']+'.csv')))
        if role=='test':
            diagnostics.append(dict(info, content_read=False, status='locked_previous_test'))
            continue
        if file_digest(entry['normalized_file'])!=entry['normalized_sha256']:
            raise ValueError('Frozen normalized data changed')
        frame = pd.read_csv(entry['normalized_file'],low_memory=False)
        found, quality = extract_events(frame,info,config['events']); events.extend(found)
        fields = {}
        for name in ('aEgo','actual_curvature','curv_measured','yawRate','yaw_rate','steeringAngleDeg','leadOne_dRel'):
            x = pd.to_numeric(frame.get(name,pd.Series(dtype=float)), errors='coerce')
            good = x[np.isfinite(x)]
            fields[name] = {'present':name in frame, 'missing_fraction':float(1-len(good)/len(frame)),
                'unique_values':int(good.nunique()), 'constant':bool(len(good)>0 and good.nunique()==1),
                'changed_fraction':float(x.diff().ne(0).mean()) if len(good) else None,
                'unit_semantics_verified':False, 'enabled_for_learning':False}
        aliases = {}
        for a,b in [('actual_curvature','curv_measured'),('yawRate','yaw_rate')]:
            if a in frame and b in frame:
                mask=np.isfinite(frame[a]) & np.isfinite(frame[b])
                aliases[a+'/'+b]={'joint_samples':int(mask.sum()),'max_abs_difference':float((frame.loc[mask,a]-frame.loc[mask,b]).abs().max()) if mask.any() else None,
                                 'equivalence_assumed':False}
        diagnostics.append(dict(info,content_read=True,status='audited',quality=quality,fields=fields,aliases=aliases,
            normalization=entry['quality']['conversions'], source_quality=entry['quality'],field_diagnostic_scope='all original rows of train/validation; event extraction uses valid human segments only',
            valid_human_seconds=entry['quality']['valid_human_seconds'] if 'valid_human_seconds' in entry['quality'] else entry.get('valid_human_seconds')))
    evidence = aggregate_evidence(events,split['assignments'],config['events'])
    write_json(folder/'events.json',events); write_json(folder/'data_quality.json',diagnostics)
    write_json(folder/'evidence.json',evidence)
    result={'protocol':config['protocol'],'created_at_utc':utc_now(),'status':'passed',
        'source_kind':'real_driving','source_preparation_hash':file_digest(ROOT/config['source_run']/'preparation.json'),
        'split_hash':digest(split),'config_hash':digest(config),'events':len(events),'development_trips_read':sum(d['content_read'] for d in diagnostics),
        'test_trips_content_read':0,'locked_test_trips':sum(not d['content_read'] for d in diagnostics),
        'eligible_fields':sum(e['evidence_status']=='eligible_for_calibration' for e in evidence),
        'same_vehicle_low_speed_eligible_fields':sum(e['evidence_status']=='eligible_for_calibration' and e['vehicle_id']=='TESLA_AP3_MODEL_3' and e['speed_band_mps']==[0,5] for e in evidence),
        'curve_personalization':'not_enabled_unverified_units','activation':'not_requested',
        'artifacts':{p.name:file_digest(p) for p in folder.glob('*.json')}}
    write_json(folder/'audit.json',result)
    print(folder,flush=True); print(result,flush=True)
    return folder


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);args=parser.parse_args();audit(output=args.output)
