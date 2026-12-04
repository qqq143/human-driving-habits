"""Explicit CARLA CLI. Original runner owns every tick, actor, PID and cleanup."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4
from drivedna_offline.simulation import runner
from drivedna_offline.simulation.cli import prepare_suite, summarize_suite
from drivedna_offline.simulation.common import ROOT, load_config, read_json, write_json, digest, file_digest, utc_now
from drivedna_offline.simulation.session import TickLease
from .policy import ContextEngine, ContextPlanner, region_rules
from .routes import discover


def sources():
    return {str(p.relative_to(ROOT)):file_digest(p) for p in Path(__file__).parent.glob('*.py') if p.name not in ('report.py','page.py','audit.py','events.py','candidates.py')}


def check_gate(folder, stage, config):
    folder=Path(folder);gate=read_json(folder/'evaluation.json');manifest=read_json(folder/'context_manifest.json')
    if gate['status']!='passed' or manifest['stage']!=stage or manifest['phase']!='formal':raise ValueError('Previous stage has not passed its formal gate')
    if gate['manifest_hash']!=file_digest(folder/'context_manifest.json'):raise ValueError('Gate manifest changed')
    if gate['evaluation_code_hash']!=file_digest(Path(__file__).with_name('report.py')):raise ValueError('Gate evaluation code changed; re-evaluate original logs')
    expected=18 if stage=='observe' else 9
    if gate['actual_runs']!=expected or gate['planned_runs']!=expected:raise ValueError('Formal gate has incomplete run coverage')
    if manifest['context_code']!=sources():raise ValueError('Context code changed; repeat the previous formal gate')
    if manifest['config']!=config:raise ValueError('Protocol changed after gate')
    for name,expected in gate['artifact_hashes'].items():
        if file_digest(folder/name)!=expected:raise ValueError('Previous gate artifact changed')
    return {'folder':str(folder.resolve()),'evaluation_sha256':file_digest(folder/'evaluation.json'),'stage':stage}


def prepare_geometry(output=None):
    config=read_json(ROOT/'configs/round10_context.json');baseline=load_config()
    client,_,versions=runner.connect(baseline)
    geometry=discover(client.get_world(),baseline,config)
    geometry.update(versions=versions,created_at_utc=utc_now(),config_hash=digest(config))
    geometry['geometry_hash']=digest(geometry)
    folder=Path(output) if output else ROOT/'reports/round10'/('geometry_'+uuid4().hex[:12])
    folder.mkdir(parents=True,exist_ok=False);write_json(folder/'geometry.json',geometry)
    print(folder,flush=True);return folder


@contextmanager
def installed_observer(engine, folder, controlling, config):
    original_log,original_planner=runner.RunLog,runner.ReferencePlanner
    stream=(Path(folder)/'context.jsonl').open('x',encoding='utf-8')
    class ObservedLog(original_log):
        def append(self,observation):
            row=super().append(observation)
            decision=engine.observe(dict(row))
            stream.write(json.dumps(decision,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            return row
    runner.RunLog=ObservedLog
    if controlling:runner.ReferencePlanner=lambda *_args,**_kwargs:ContextPlanner(config,engine)
    try:yield
    finally:
        runner.RunLog,runner.ReferencePlanner=original_log,original_planner
        stream.close()


def execute(stage,phase='formal',geometry_folder=None,gate_folder=None,audit_folder=None,mapping_file=None,interrupt_after_steps=None):
    config=read_json(ROOT/'configs/round10_context.json');baseline=load_config();gate=None
    if stage!='observe':gate=check_gate(gate_folder,'observe' if stage=='uniform' else 'uniform',config)
    geometry=None
    if stage!='observe':
        geometry=read_json(Path(geometry_folder)/'geometry.json')
        if digest({k:v for k,v in geometry.items() if k!='geometry_hash'})!=geometry['geometry_hash'] or geometry['config_hash']!=digest(config):
            raise ValueError('Geometry or config changed')
    plans=[];repeats=3 if phase=='formal' else 1
    scenarios=['straight','stop','curve'] if stage=='observe' else config['cases']
    if stage=='calibrate':scenarios=['curve_stop']
    mapping=None
    if stage=='personal':
        mapping=read_json(mapping_file)
        if mapping['status']!='ready_for_confirmation' or mapping['policy_hash']!=digest(config):raise ValueError('No eligible frozen calibration')
        if not mapping['targets']:raise ValueError('No personal targets')
        for name,expected in mapping['artifact_hashes'].items():
            if file_digest(Path(mapping['calibration_folder'])/name)!=expected:raise ValueError('Calibration evidence changed')
    calibration=[]
    if stage=='calibrate':
        audit_record=read_json(Path(audit_folder)/'audit.json')
        for name,expected in audit_record['artifacts'].items():
            if file_digest(Path(audit_folder)/name)!=expected:raise ValueError('Audited evidence changed')
        if audit_record['test_trips_content_read']!=0:raise ValueError('Test leakage in candidate evidence')
        evidence=read_json(Path(audit_folder)/'evidence.json')
        for key,maneuver in [('acceleration_mps2','regular_acceleration_proxy'),('deceleration_mps2','regular_deceleration_proxy')]:
            eligible=[e for e in evidence if e['evidence_status']=='eligible_for_calibration' and e['vehicle_id']=='TESLA_AP3_MODEL_3' and e['speed_band_mps']==[0,5] and e['maneuver']==maneuver]
            if not eligible:continue
            e=eligible[0];lo,hi=config['policy']['bounds'][key]
            for mult in config['calibration_multipliers']:
                value=min(hi,max(lo,config['policy'][key]*mult))
                calibration.append({'parameter':key,'value':value,'evidence':e,'preference':{key:value}})
        if not calibration:raise ValueError('No same-vehicle low-speed eligible evidence')
        plans=[{'scenario':'stop','case_id':'curve_stop','repeat':1,'mode':'calibration','run_id':'calibrate_'+str(i)+'_'+uuid4().hex[:8], 'calibration':c} for i,c in enumerate(calibration)]
    else:
        for case in scenarios:
            for n in range(1,repeats+1):
                modes=('default','context_shadow') if stage=='observe' else ('uniform','context_personal') if stage=='personal' else ('uniform',)
                for mode in modes:
                    plans.append({'scenario':case if stage=='observe' else 'stop','case_id':case,'repeat':n,'pair_id':case+'_'+str(n),'mode':mode,'run_id':case+'_'+str(n)+'_'+mode+'_'+uuid4().hex[:8]})
    folder,suite=prepare_suite(baseline,ROOT/'reports/round10',[p['scenario'] for p in plans],repeats,'round10_'+stage+'_'+phase,plans=plans)
    print('Suite:',folder,flush=True)
    manifest={'stage':stage,'phase':phase,'created_at_utc':utc_now(),'config':config,'context_code':sources(),'source_kind':'carla_simulation',
        'gate':gate,'geometry':geometry,'audit_folder':str(audit_folder) if audit_folder else None,'mapping':mapping,
        'planned_runs':len(plans),'status':'running','binding':'original run_one + observation hook; ContextPlanner only for controlled phases; original PID/emergency/cleanup',
        'clock':'simulation snapshot elapsed_seconds; no cross-process inference',
        'capabilities_not_enabled':['Ridge control','traffic following','personal curve','geographical semantic inference','automatic profile activation']}
    write_json(folder/'context_manifest.json',manifest)
    try:
        with TickLease(baseline['host'],baseline['port']):
            for plan in plans:
                if manifest['context_code']!=sources():raise RuntimeError('Context implementation changed during frozen experiment')
                run_folder=folder/'runs'/plan['run_id'];effective=deepcopy(suite)
                client,_,_=runner.connect(baseline);m=client.get_world().get_map();map_hash=hashlib.sha256(m.to_opendrive().encode()).hexdigest()
                if geometry:
                    if geometry['map']!=m.name or geometry['opendrive_sha256']!=map_hash:raise ValueError('Actual map differs from frozen geometry')
                    route=geometry['confirmation' if phase=='formal' else 'development']
                    effective['routes']={'stop':route};effective['shared_safety']=config['safety']
                    rules=effective['config']['scenarios']['stop'];rules.update({k:v for k,v in config['continuous'].items() if k in rules})
                    rules.update(stop_station_m=route['goal_station_m'],cruise_speed_mps=config['policy']['cruise_speed_mps'])
                    effective['config_hash']=digest(effective['config'])
                else:route=effective['routes'].get(plan['scenario'])
                if route is None:raise RuntimeError(effective.get('preparation_error','Missing route'))
                regions=region_rules(route,map_hash,plan['case_id'],config['policy'])
                preference=plan.get('calibration',{}).get('preference',{})
                if plan['mode']=='context_personal':preference=mapping['targets']
                engine=ContextEngine(plan['run_id'],route,map_hash,regions,config['policy'],preference)
                write_json(run_folder/'context_config.json',{'episode_id':plan['run_id'],'map_hash':map_hash,'regions':regions,'policy':config['policy'],'preference':preference,
                    'validation_scene':plan['case_id'],'phase':phase,'route_id':route['route_id'],'controls_context':stage!='observe','scenario_adapter':'stop termination only; not a legacy feedback certificate'})
                if plan['mode']=='default':result=runner.run_one(effective,plan,run_folder)
                else:
                    with installed_observer(engine,run_folder,stage!='observe',effective['config']):
                        result=runner.run_one(effective,plan,run_folder,interrupt_after_steps=interrupt_after_steps)
                print(plan['case_id'],plan['repeat'],plan['mode'],result['status'],result['end_reason'],flush=True)
                summarize_suite(folder)
                if result.get('interrupted') or not result['cleanup']['success']:break
    except KeyboardInterrupt:manifest['execution_error']='interrupted'
    except Exception as exc:manifest['execution_error']=str(exc)
    manifest.update(status='finished',finished_at_utc=utc_now())
    manifest['artifacts']={str(p.relative_to(folder)):file_digest(p) for p in (folder/'runs').rglob('*') if p.is_file()}
    write_json(folder/'context_manifest.json',manifest);summarize_suite(folder)
    print(folder,flush=True);return folder


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['geometry','observe','uniform','calibrate','personal'])
    p.add_argument('--phase',choices=['development','formal','fault'],default='formal')
    p.add_argument('--geometry',type=Path);p.add_argument('--gate',type=Path);p.add_argument('--audit',type=Path);p.add_argument('--mapping',type=Path)
    p.add_argument('--interrupt-after-steps',type=int);args=p.parse_args()
    if args.interrupt_after_steps and args.phase!='fault':p.error('Fault injection requires fault phase')
    if args.stage=='calibrate' and args.phase!='development':p.error('Calibration only on development route')
    if args.stage=='geometry':prepare_geometry();return 0
    folder=execute(args.stage,args.phase,args.geometry,args.gate,args.audit,args.mapping,args.interrupt_after_steps)
    return 0 if not read_json(folder/'context_manifest.json').get('execution_error') else 2


if __name__=='__main__':sys.exit(main())
