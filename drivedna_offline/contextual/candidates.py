"""Persist training-only context evidence using the existing immutable version store."""
import argparse
from copy import deepcopy
from pathlib import Path
import sqlite3
import pandas as pd
from drivedna_offline.data.schema import LoadedDrive
from drivedna_offline.profiles.estimate import estimate_profiles
from drivedna_offline.memory.store import ProfileStore
from drivedna_offline.memory.schema import get_database_path
from drivedna_offline.round8.pipeline import context
from drivedna_offline.round8.data import archived_source_path
from drivedna_offline.simulation.common import ROOT, read_json, write_json, file_digest


def save_candidate(audit_folder, mapping_file, database=None):
    audit_folder=Path(audit_folder);mapping_file=Path(mapping_file)
    audit=read_json(audit_folder/'audit.json');config=read_json(audit_folder/'config.json');mapping=read_json(mapping_file)
    for name,expected in audit['artifacts'].items():
        if file_digest(audit_folder/name)!=expected:raise ValueError('Audit evidence changed')
    if audit['test_trips_content_read']!=0:raise ValueError('Test contamination')
    _,_,_,_,manifest,split,_=context(ROOT/config['source_run'],require_code=False)
    roles={a['trip_key']:a['role'] for a in split['assignments']}
    eligible=[d['source_evidence'] for d in mapping['decisions'] if d.get('source_evidence')]
    if not eligible:raise ValueError('Candidate requires genuine training evidence')
    identity={(e['dataset_id'],e['driver_id'],e['vehicle_id']) for e in eligible}
    if len(identity)!=1:raise ValueError('Mixed candidate subjects or vehicles')
    source,driver,vehicle=next(iter(identity));drives=[]
    for e in manifest['entries']:
        if e.get('trip_key') not in roles or roles[e['trip_key']]!='train':continue
        if (e['dataset_id'],e['driver_id'],e['vehicle_id'])!=(source,driver,vehicle):continue
        if file_digest(e['normalized_file'])!=e['normalized_sha256']:raise ValueError('Normalized source changed')
        frame=pd.read_csv(e['normalized_file'],low_memory=False)
        metadata={k:e[k] for k in ('dataset_id','driver_id','vehicle_id','session_id','sha256','dataset_revision')}
        metadata.update(source_kind='real',source_ref=str(archived_source_path(e,Path(manifest['index_path']).parent)),
                        speed_unit='m/s',time_unit='s',distance_unit='m',gap_threshold_s=.5,min_headway_speed_mps=1.)
        drives.append(LoadedDrive(frame=frame,report=e['quality'],metadata=metadata))
    payload=estimate_profiles(drives);profile=payload['drivers'][0]
    profile['contextual_evidence']=eligible
    profile['contextual_mapping']=deepcopy(mapping)
    profile['contextual_mapping']['mapping_sha256']=file_digest(mapping_file)
    profile['candidate_status']=('experimental_pending_confirmation_not_activated' if mapping['status']=='ready_for_confirmation'
                                 else 'calibration_failed_not_activated')
    profile['context']['source_vehicle']=vehicle
    analysis=payload['analysis'];analysis['algorithm_version']='context-events-v1+offline-statistics-v1'
    analysis['generated_at_utc']=audit['created_at_utc']
    analysis['context_weighting']='equal independent training trip medians; original pooled observation statistics retained separately'
    analysis['scope']='round10_context_candidate_only'
    db=get_database_path(database)
    # Backup uses SQLite's API so WAL contents are included, without moving history.
    backup=ROOT/'data/runtime/backups'/('round10_'+mapping_file.parent.name+'.sqlite3')
    if db.exists() and not backup.exists():
        backup.parent.mkdir(parents=True,exist_ok=True)
        with sqlite3.connect(str(db)) as src,sqlite3.connect(str(backup)) as dst:src.backup(dst)
    with ProfileStore(db) as store:
        before=store.get_current(source,driver)
        saved=store.save_profile(profile,analysis=analysis,select_current=False)
        after=store.get_current(source,driver)
        if before!=after:raise RuntimeError('Offline pointer unexpectedly changed')
    receipt={'database':str(db),'backup':str(backup),'dataset_id':source,'driver_id':driver,'vehicle_id':vehicle,
        'version':saved.record['version'],'content_hash':saved.record['content_hash'],'created':saved.created,
        'offline_pointer_preserved':True,'active_pointer_modified':False,'test_trip_content_read':False,
        'source_sessions':[d.metadata['session_id'] for d in drives],'candidate_status':profile['candidate_status']}
    write_json(mapping_file.parent/'candidate_receipt.json',receipt)
    write_json(mapping_file.parent/'candidate_snapshot.json',{'profile':profile,'analysis':analysis})
    write_json(mapping_file.parent/'mapping_candidate.json',dict(mapping,profile_version=receipt,
        candidate_snapshot_sha256=file_digest(mapping_file.parent/'candidate_snapshot.json')))
    print(receipt);return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',required=True,type=Path);p.add_argument('--mapping',required=True,type=Path);p.add_argument('--database',type=Path)
    a=p.parse_args();save_candidate(a.audit,a.mapping,a.database)
