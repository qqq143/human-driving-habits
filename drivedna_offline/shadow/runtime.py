"""Python 3.8 CARLA runner reusing frozen default controls unchanged."""
import argparse
from pathlib import Path
import shutil
import sys
from uuid import uuid4
from drivedna_offline.simulation import runner
from drivedna_offline.simulation.cli import prepare_suite, summarize_suite
from drivedna_offline.simulation.common import ROOT, read_json, write_json, digest, file_digest, load_config, utc_now
from drivedna_offline.simulation.session import TickLease
from .bridge import Bridge


def run(audit_folder, scenarios, repeats, phase, fault='none', interrupt_after_steps=None):
    audit_folder=Path(audit_folder).resolve()
    preflight=read_json(audit_folder/'preflight.json')
    if preflight['status']!='passed': raise ValueError('Preflight blocked')
    config=read_json(audit_folder/'resolved_config.json'); contract=read_json(audit_folder/'model_contract.json')
    if contract['contract_hash']!=preflight['contract_hash']: raise ValueError('Audited contract changed')
    if digest({k:v for k,v in contract.items() if k!='contract_hash'})!=contract['contract_hash']: raise ValueError('Contract modified')
    baseline=load_config(audit_folder/'baseline_config.json')
    if phase=='formal' and (scenarios!=['straight','stop','curve'] or repeats!=3 or fault!='none' or interrupt_after_steps):
        raise ValueError('Formal suite requires all 18 predeclared runs, no fault injection')
    plans=[]
    for scenario in scenarios:
        for n in range(1,repeats+1):
            pair=scenario+'_'+str(n)
            for mode in ('default','shadow'):
                plans.append({'scenario':scenario,'repeat':n,'pair_id':pair,'mode':mode,
                              'run_id':pair+'_'+mode+'_'+uuid4().hex[:8]})
    folder,suite=prepare_suite(baseline,ROOT/'reports/round9',scenarios,repeats,'round9_'+phase,plans=plans)
    for name in ('preflight.json','preflight.md','resolved_config.json','model_contract.json','baseline_config.json'):
        shutil.copyfile(audit_folder/name,folder/name)
    manifest={'protocol':'round9-shadow-v1','created_at_utc':utc_now(),'phase':phase,'fault':fault,
              'interrupt_after_steps':interrupt_after_steps,'suite_hash':suite['manifest_hash'],'config':config,
              'config_hash':digest(config),'contract_hash':contract['contract_hash'],'planned_runs':len(plans),
              'code':{str(p.relative_to(ROOT)):file_digest(p) for p in Path(__file__).parent.glob('*.py')},
              'controller_policy':'unchanged original simulation.runner.run_one; logging observer only; shared model cannot control',
              'randomness':'seed/weather/route/vehicle/world reset frozen; no other actors/TM; OS/GPU scheduling uncontrolled',
              'status':'running'}
    write_json(folder/'run_manifest.json',manifest)
    print('Suite:',folder,flush=True)
    try:
        with TickLease(baseline['host'],baseline['port']):
            for plan in plans:
                run_folder=folder/'runs'/plan['run_id']; bridge=None
                original_log=runner.RunLog
                if plan['mode']=='shadow':
                    bridge=Bridge(run_folder,plan['run_id'],folder/'model_contract.json',contract['task'],config,baseline['fixed_delta_seconds'],fault)
                    class ObservedLog(original_log):
                        def append(self, observation):
                            row=super().append(observation)
                            try: bridge.observe(dict(row))
                            except Exception as exc:
                                bridge.disabled='observer_error'
                                bridge.write({'kind':'observer_error','status':'failed','reason':str(exc),'frame':row['frame']})
                            return row
                    runner.RunLog=ObservedLog
                try:
                    result=runner.run_one(suite,plan,run_folder,interrupt_after_steps=interrupt_after_steps if plan['mode']=='shadow' else None)
                finally:
                    runner.RunLog=original_log
                    if bridge is not None: bridge.close()
                print(plan['scenario'],plan['repeat'],plan['mode'],result['status'],result['end_reason'],flush=True)
                summarize_suite(folder)
                if result.get('interrupted') or not result['cleanup']['success']: break
    except KeyboardInterrupt:
        manifest['execution_error']='KeyboardInterrupt'
    except Exception as exc:
        manifest['execution_error']=str(exc)
    summary=summarize_suite(folder)
    manifest.update(status='finished',finished_at_utc=utc_now(),driving_status=summary['status'])
    manifest['artifacts']={str(p.relative_to(folder)):file_digest(p) for p in (folder/'runs').rglob('*') if p.is_file()}
    write_json(folder/'run_manifest.json',manifest)
    return folder


def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit',required=True,type=Path)
    p.add_argument('--scenario',choices=['all','straight','stop','curve'],default='all')
    p.add_argument('--repeats',type=int,default=3); p.add_argument('--phase',choices=['smoke','formal','fault'],default='formal')
    p.add_argument('--fault',choices=['none','exception','timeout','nan','load_failure'],default='none')
    p.add_argument('--interrupt-after-steps',type=int)
    a=p.parse_args()
    if a.repeats<1: p.error('repeats must be positive')
    if (a.fault!='none' or a.interrupt_after_steps) and a.phase!='fault': p.error('Fault probes must be separate')
    folder=run(a.audit,['straight','stop','curve'] if a.scenario=='all' else [a.scenario],a.repeats,a.phase,a.fault,a.interrupt_after_steps)
    print(folder)
    return 0 if read_json(folder/'summary.json')['status']=='passed' else 2


if __name__=='__main__': sys.exit(main())
