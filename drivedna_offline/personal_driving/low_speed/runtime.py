"""Development MPC only after immutable full-domain and recursive receipts pass."""
import argparse
from pathlib import Path
from uuid import uuid4
from drivedna_offline.simulation.common import ROOT,read_json,write_json,utc_now,load_config,digest
from drivedna_offline.simulation.session import TickLease
from drivedna_offline.simulation import runner
from ..runtime import run_one
from .integration import AcceptedPlant,HybridMPC,map_preview,measured_horizon_caps


def execute(evaluation):
    folder=ROOT/'reports/low_speed'/('mpc_'+utc_now().replace(':','').replace('-','')+'_'+uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    record=dict(status='not_executed',actual_runs=0,evaluation=str(evaluation),profile_enabled=False,independent_confirmation='not_executed')
    try:
        adapter=AcceptedPlant(evaluation)  # Gate precedes even a server connection.
        baseline=load_config();candidate=read_json(ROOT/'configs/personal_driving.json')
        source=adapter.receipt['suite'];client,_,_=runner.connect(baseline)
        if client.get_world().get_map().name!=source['map'] or digest(client.get_world().get_map().to_opendrive())!=source['map_hash'] or baseline['vehicle']!=source['vehicle']:
            raise ValueError('Vehicle/map differ from validated identification')
        from drivedna_offline.simulation.cli import prepare_suite
        plans=[dict(scenario=s,repeat=i,mode='universal_hybrid_mpc',run_id=s+'_'+str(i)) for s in ('straight','stop','curve') for i in range(1,4)]
        with TickLease(baseline['host'],baseline['port']):
            suite_folder,suite=prepare_suite(baseline,folder,['straight','stop','curve'],3,'hybrid_mpc_development',plans=plans)
            def preview(route,stations,row,cap):
                settings=candidate['mpc']
                envelope=map_preview(route,stations,cap,source['map_hash'],settings['deceleration_mps2'],settings['jerk_mps3'])
                return measured_horizon_caps(envelope,row['route_station_m'],row['speed_mps'],row['acceleration_mps2'],settings['dt'],int(settings['horizon']),adapter.model['delay_steps'],source['map_hash'],settings['acceleration_mps2'],settings['deceleration_mps2'])
            record['results']=[]
            for plan in plans:
                result=run_one(suite,plan,suite_folder/'runs'/plan['run_id'],adapter.model,candidate,
                               controller_factory=lambda _p,c:HybridMPC(adapter,c),preview_provider=preview)
                record['results'].append(result);record['actual_runs']+=int(result.get('metrics',{}).get('sample_count',0)>0)
                if result['status']!='passed':break
            record['status']='passed' if len(record['results'])==len(plans) and all(r['status']=='passed' for r in record['results']) else 'failed' if record['actual_runs'] else 'not_executed'
    except (Exception,KeyboardInterrupt) as exc:record['reason']=str(exc)
    write_json(folder/'attempt.json',record);print(folder,flush=True);return record


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation',required=True,type=Path);a=p.parse_args()
    return 0 if execute(a.evaluation)['status']=='passed' else 2

if __name__=='__main__':raise SystemExit(main())
