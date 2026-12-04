"""Scan every index row; preserve identity namespaces, source order and old roles."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import numpy as np
import pandas as pd

from drivedna_offline.data.adapters.drivedna import load_index
from drivedna_offline.round5.data import load_entry, quality_report
from drivedna_offline.evaluation.splits import validate_sources
from drivedna_offline.features.extract import extract_features
from .common import key_of, require_inside, file_digest, digest


def scan(root, protocol):
    root=require_inside(root)
    index=load_index(root/'index.csv')
    entries=[]; matched=set()
    for _, row in index.iterrows():
        base=Path(row.car_model)/row.driver
        paths=[root/'Dataset'/base/(row.drive+'.csv'), root/'Dataset'/base/row.drive/(row.drive+'.csv'),
               root/'Dataest'/base/row.drive.replace('drive_','driver_',1)/(row.drive+'.csv'),
               root/'Dataest'/base/(row.drive+'.csv')]
        existing=[require_inside(p,root) for p in paths if p.is_file()]
        entry={'dataset_id':protocol['dataset_id'],'driver_id':str(row.driver),'vehicle_id':str(row.car_model),
            'session_id':str(row.drive),'csv_schema':str(row.csv_schema),'dataset_revision':protocol['dataset_revision'],
            'source_kind':'real','index_row':{k:None if pd.isna(v) else v for k,v in row.items()},
            'expected_path':str(paths[0]),'actual_path':None,'sha256':None,'upstream_commit':'unknown',
            'status':'not_downloaded','checked_paths':[str(p) for p in paths]}
        matched.update(existing)
        if len(existing)>1:
            entry.update(status='ambiguous_locations',reason='Multiple copies; resolve before inclusion',
                         copies=[{'path':str(p),'sha256':file_digest(p)} for p in existing])
        elif existing:
            p=existing[0]
            entry.update(actual_path=str(p),sha256=file_digest(p),bytes=p.stat().st_size,
                         layout_override=p!=paths[0].resolve(),status='found')
        entry['trip_key']=key_of(entry); entries.append(entry)
    extras=[str(p.resolve()) for p in sorted(root.rglob('*.csv')) if p.name!='index.csv' and p.resolve() not in matched]
    return {'index_path':str(root/'index.csv'),'index_sha256':file_digest(root/'index.csv'),
        'index_rows':len(index),'entries':entries,'unindexed_files':extras,'unit_basis':protocol['unit_basis']}


def archived_source_path(entry, root):
    """Resolve an archived source after relocation; identity and bytes must match.

    Old evidence is not rewritten. An existing but changed original must fail,
    rather than silently switching to another file with the expected bytes.
    """
    root=require_inside(root)
    original=require_inside(entry['actual_path'],root)
    path=original if original.is_file() else require_inside(
        root/'Dataset'/entry['vehicle_id']/entry['driver_id']/(entry['session_id']+'.csv'),root)
    if not path.is_file() or file_digest(path)!=entry['sha256']:
        raise ValueError('Archived source missing or changed: '+entry['session_id'])
    return path


def inspect(manifest, protocol, output):
    """Fixed quality rules only. No forecast test labels or learned statistics."""
    drives=[]; output=Path(output); output.mkdir(parents=True,exist_ok=True)
    for e in manifest['entries']:
        if e['status']!='found': continue
        if e['csv_schema']!='drivedna_v1':
            e.update(status='unsupported_format',reason='Legacy lacks human control labels; excluded from learning')
            continue
        try:
            d=load_entry(e,protocol)
            q=quality_report(d,e,protocol)
            e['quality']=q
            if q['status']!='qualified':
                e.update(status='quality_rejected',reason='; '.join(q['rejection_reasons'])); continue
            e['status']='usable'; drives.append(d)
            name=e['driver_id']+'__'+e['session_id']+'.csv.gz'
            normalized=extract_features(d).frame
            normalized.to_csv(output/name,index=False,encoding='utf-8',compression={'method':'gzip','mtime':0})
            e['normalized_file']=str(output/name)
            e['normalized_sha256']=file_digest(output/name)
            e['valid_human_seconds']=q['valid_seconds']
            e['segments']=int(d.frame.segment_id.nunique())
        except (ValueError,OSError,TypeError) as exc:
            e.update(status='read_failed',reason=str(exc))
    # Existing robust exact-byte, normalized-content, parent and dynamic-block checks.
    # Any ambiguity blocks training, instead of silently choosing a preferred copy.
    if drives: validate_sources(drives)
    manifest['status_counts']=dict(Counter(e['status'] for e in manifest['entries']))
    manifest['found_files']=sum(e['actual_path'] is not None for e in manifest['entries'])
    manifest['coverage']='complete' if manifest['found_files']==manifest['index_rows'] and not manifest['unindexed_files'] else 'partial'
    manifest['usable_trips']=len(drives)
    return drives


def inherited(previous, entries):
    roles={}; evidence=[]
    for record in previous['sources']:
        dataset,driver,trip=record['trip_key']
        key='/'.join((dataset,driver,trip))
        side=next(role for role, ids in previous['assignments'].items() if trip in ids)
        found=[e for e in entries if e['trip_key']==key]
        if len(found)!=1 or found[0]['sha256']!=record['sha256']:
            raise ValueError('Frozen source missing or modified: '+key)
        if found[0]['status']!='usable': raise ValueError('Old frozen trip no longer qualifies: '+key)
        roles[key]=side
        evidence.append({'trip_key':key,'role':side,'sha256':record['sha256'],
            'old_path':record['source_ref'],'current_path':found[0]['actual_path'],
            'path_relocated_same_bytes':record['source_ref']!=found[0]['actual_path']})
    return roles,evidence


def make_split(entries, locked, config):
    usable={e['trip_key']:e for e in entries if e['status']=='usable'}
    if set(locked)-set(usable): raise ValueError('Frozen trips cannot disappear or return to training')
    roles=dict(locked)
    groups=defaultdict(list)
    for key,e in usable.items(): groups[(e['dataset_id'],e['driver_id'])].append(key)
    rank=lambda key:digest([config['seed'],key])
    def assign(keys):
        ordered=sorted(keys,key=rank); n=len(ordered)
        if n<4: return
        wanted={'validation':max(1,math.floor(n*config['split']['validation_fraction'])),
                'test':max(1,math.floor(n*config['split']['test_fraction']))}
        for side in ('validation','test'):
            deficit=max(0,wanted[side]-sum(roles.get(k)==side for k in ordered))
            for k in [k for k in ordered if k not in roles][:deficit]: roles[k]=side
        for k in ordered: roles.setdefault(k,'train')
    for _,keys in sorted(groups.items()):
        vehicles=defaultdict(list)
        for k in keys: vehicles[usable[k]['vehicle_id']].append(k)
        for _,car_keys in sorted(vehicles.items()): assign(car_keys)
        # For drivers spread across small vehicle groups, split those remaining together.
        remaining=[k for k in keys if k not in roles]
        if not {'train','validation','test'} <= {roles.get(k) for k in keys} and len(remaining)>=4:
            assign(remaining)
        for k in keys: roles.setdefault(k,'train')
    assignments=[{'trip_key':k,'role':roles[k],'dataset_id':usable[k]['dataset_id'],'driver_id':usable[k]['driver_id'],
        'vehicle_id':usable[k]['vehicle_id'],'session_id':usable[k]['session_id'],
        'sha256':usable[k]['sha256'],'valid_human_seconds':usable[k]['valid_human_seconds'],
        'inherited':k in locked,'test_exposure':'previously_exposed_exploratory' if k in locked and roles[k]=='test' else
        ('new_to_this_pipeline_external_exposure_unknown' if roles[k]=='test' else 'development')} for k in sorted(usable)]
    validate_assignment(assignments,locked)
    return {'assignments':assignments,'rule':config['split'],'seed':config['seed'],
        'overlap_checks':['whole namespaced trip','raw SHA256','normalized full file','identical dynamic five raw rows','parent identity'],
        'note':'IDs are not dates; no chronology or unseen-driver adaptation claim'}


def validate_assignment(rows, locked=None):
    keys=set(); hashes=set()
    for e in rows:
        if e['trip_key'] in keys or e['sha256'] in hashes or e['role'] not in ('train','validation','test'):
            raise ValueError('Duplicate source/trip or overlapping roles')
        if locked and e['trip_key'] in locked and e['role']!=locked[e['trip_key']]:
            raise ValueError('Frozen role changed')
        keys.add(e['trip_key']); hashes.add(e['sha256'])
