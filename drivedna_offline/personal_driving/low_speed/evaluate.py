"""Train-only identification and recursive validation on immutable whole runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from uuid import uuid4
import numpy as np
import pandas as pd
import scipy
from drivedna_offline.simulation.common import ROOT,read_json,write_json,file_digest,utc_now
from ..extensions.hybrid import fit_hybrid,samples,predict_hybrid,regime,features,FEATURES
from .selection import select_delay
from .receipts import verify_capture, parent_training_capture


def causal_frame(raw,forward,dt,signal='signed_forward'):
    """Keep raw files intact. Forward-speed finite differences are separate SI channels."""
    if len(raw)!=len(forward) or raw.frame.duplicated().any() or forward.frame.duplicated().any() or not np.array_equal(raw.frame,forward.frame):
        raise ValueError('Unaligned/duplicate dynamics frames')
    d=raw.copy();signed=forward.forward_speed_mps.to_numpy(float);t=raw.simulation_time_s.to_numpy(float)
    if signal not in ('signed_forward','speed_norm'):raise ValueError('Explicit velocity signal required')
    v=signed if signal=='signed_forward' else raw.speed_mps.to_numpy(float)
    valid=np.isfinite(v)&(v>=0)&np.isfinite(t)
    continuous=np.r_[False,(np.diff(raw.frame)==1)&np.isclose(np.diff(t),dt,atol=1e-6,rtol=0)]
    edges=continuous&valid&np.r_[False,valid[:-1]]
    a=np.full(len(v),np.nan);a[edges]=(v-np.r_[np.nan,v[:-1]])[edges]/dt
    d['speed_mps']=np.where(valid,v,np.nan);d['acceleration_mps2']=a
    # Do not replace any invalid or reversed speed by zero.
    raw_acc=raw.acceleration_mps2.dropna().to_numpy(float)
    forward_a=(np.diff(signed)/dt)[continuous[1:] & np.isfinite(signed[:-1]) & np.isfinite(signed[1:])]
    metrics={'raw_norm_acceleration_peak_mps2':float(np.max(abs(raw_acc))) if len(raw_acc) else None,
             'model_difference_peak_mps2':float(np.nanmax(abs(a))) if np.isfinite(a).any() else None,
             'forward_difference_peak_mps2':float(np.max(abs(forward_a))) if forward_a.size else None,
             'negative_signed_forward_rows':int((signed<0).sum()),'min_signed_forward_mps':float(np.nanmin(signed)),
             'invalid_model_rows':int((~valid).sum()),'valid_derivative_rows':int(edges.sum()),
             'rows':len(raw),'speed_definition':signal+'; no clipping, raw channels retained'}
    return d,metrics


def rollout_validation(model,runs,settings,*,trace=None,start_index=None):
    dt=model['dt'];delay=model['delay_steps'];reports=[]
    for run_id,frame in runs:
        cols=frame[['speed_mps','acceleration_mps2','throttle','brake','frame','simulation_time_s']].to_numpy(float)
        modes=[];previous=None
        for i,row in enumerate(cols):
            if i and (row[4]!=cols[i-1,4]+1 or abs(row[5]-cols[i-1,5]-dt)>1e-6):
                previous=None
            if i<delay or i+1-delay>=len(cols) or not np.isfinite(cols[max(0,i-delay):i+1]).all():previous=None
            else:previous=regime(row[0],cols[i-delay+1,2],cols[i-delay+1,3],previous,model.get('hysteresis_mps',0.))
            modes.append(previous)
        for seconds in settings['horizons_seconds']:
            n=round(seconds/dt);errors=[];failures=Counter();eligible=0
            for i in range(max(2,delay+1,start_index or 0),len(cols)-n,max(1,round(settings['stride_seconds']/dt))):
                block=cols[i-delay:i+n+1]
                if not np.isfinite(block).all() or not np.all(np.diff(block[:,4])==1) or not np.allclose(np.diff(block[:,5]),dt,atol=1e-6,rtol=0):continue
                eligible+=1;v,a=cols[i,:2];previous_mode=modes[i-1];predicted=[]
                record=dict(run_id=run_id,horizon_s=seconds,start_frame=int(cols[i,4]),first_failure_step=None)
                for step in range(n):
                    j=i+step+1-delay
                    mode=regime(v,*cols[j,2:4],previous_mode,model.get('hysteresis_mps',0.))
                    cell=model['modes'][mode];x=features(v,a,*cols[j,2:4],*cols[j-1,2:4])
                    record.update(state_frame=int(cols[i+step,4]),command_frame=int(cols[j,4]),
                                  target_frame=int(cols[i+step+1,4]),mode=mode,input_speed=v,input_acceleration=a)
                    if 'feature_lower' in cell and (np.any(x<np.array(cell['feature_lower'])-1e-8) or np.any(x>np.array(cell['feature_upper'])+1e-8)):
                        mask=(x<np.array(cell['feature_lower'])-1e-8)|(x>np.array(cell['feature_upper'])+1e-8)
                        record.update(reason='outside_full_feature_support',outside_features=','.join(np.array(FEATURES)[mask]))
                        failures['outside_full_feature_support']+=1;break
                    # Future inputs are the predeclared experiment schedule, not future driving labels.
                    p=predict_hybrid(model,v,a,*cols[j,2:4],*cols[j-1,2:4],previous_mode=previous_mode)
                    if p.get('speed_mps') is None:
                        record['reason']=p.get('reason','unsupported')
                        failures[p.get('reason','unsupported')]+=1;break
                    if not np.isfinite([p['speed_mps'],p['acceleration_mps2']]).all() or p['speed_mps']<0:
                        record.update(reason='nonphysical_rollout',raw_next_speed=p['speed_mps'])
                        failures['nonphysical_rollout']+=1;break
                    v,a,previous_mode=p['speed_mps'],p['acceleration_mps2'],p['mode'];predicted.append(v)
                else:
                    # True future speed is accessed only to score the completed free rollout.
                    errors.extend(np.asarray(predicted)-cols[i+1:i+n+1,0])
                if trace is not None:
                    if len(predicted)<n:
                        record['first_failure_step']=len(predicted)+1
                    else:
                        record.update(reason='completed',window_peak_mps=float(np.max(abs(np.asarray(predicted)-cols[i+1:i+n+1,0]))))
                    record['actual_state_speed']=cols[i+step,0]
                    record['actual_state_acceleration']=cols[i+step,1]
                    record['actual_target_speed']=cols[i+step+1,0]
                    trace.append(record)
            completed=eligible-sum(failures.values());coverage=completed/eligible if eligible else 0.
            rmse=float(np.sqrt(np.mean(np.square(errors)))) if errors else None
            peak=float(np.max(abs(np.asarray(errors)))) if errors else None
            checks={'windows':completed>=settings['minimum_windows_per_run'],'support':coverage>=settings['minimum_supported_fraction'],
                    'error':rmse is not None and rmse<=settings['max_rmse_mps'] and peak<=settings['max_peak_mps']}
            reports.append(dict(run_id=run_id,horizon_seconds=seconds,eligible_windows=eligible,completed_windows=completed,supported_fraction=coverage,
                                failures=dict(failures),rmse_mps=rmse,peak_mps=peak,checks=checks,status='passed' if all(checks.values()) else 'failed'))
    return {'status':'passed' if reports and all(r['status']=='passed' for r in reports) else 'failed','runs':reports,
            'scope':'recursive speed and acceleration; no teacher forcing; support failures remain in denominator'}


def evaluate(capture):
    capture=Path(capture).resolve();receipt=verify_capture(capture);config=receipt['config']
    run_id='evaluation_'+utc_now().replace(':','').replace('-','')+'_'+uuid4().hex[:8]
    folder=ROOT/'reports/low_speed'/run_id;folder.mkdir(parents=True,exist_ok=False)
    model_dir=ROOT/'models/low_speed'/run_id;model_dir.mkdir(parents=True,exist_ok=False)
    manifest=dict(schema='low-speed-evaluation-v1',status='running',source_kind=receipt['source_kind'],capture=str(capture),
        capture_sha256=file_digest(capture/'manifest.json'),config=config,model_directory=str(model_dir),development_mpc_eligible=False,
        new_mpc_runs=0,sqlite_writes=0,test_samples_read=0,software={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__},
        code={str(p.relative_to(ROOT)):file_digest(p) for p in list(Path(__file__).parent.glob('*.py'))+[Path(__file__).parents[1]/'extensions/hybrid.py',Path(__file__).parents[1]/'runtime.py'] if p.name!='page.py'})
    write_json(folder/'manifest.json',manifest)
    try:
        if receipt['status']!='passed' or receipt.get('actual_runs')!=len(config['plans']):raise ValueError('Incomplete capture: preserve failure, do not fit')
        train=[];validation=[];quality={};seen=set()
        inputs = [(capture,p) for p in config['plans']]
        parent = parent_training_capture(receipt)
        if parent:
            parent_folder,parent_receipt=parent
            inputs.extend((parent_folder,p) for p in parent_receipt['config']['plans'] if p['role']=='train')
        manifest['input_roles']=[]
        for source_folder,p in inputs:
            if p['id'] in seen:raise ValueError('Whole run overlap')
            seen.add(p['id']);source=source_folder/'runs'/p['id'];status=read_json(source/'report.json')
            manifest['input_roles'].append(dict(id=p['id'],role=p['role'],capture=source_folder.name,steps_sha256=file_digest(source/'steps.csv')))
            if status['status']!='passed' or status['role']!=p['role']:raise ValueError('Run role/status mismatch')
            raw=pd.read_csv(source/'steps.csv');forward=pd.read_json(source/'dynamics.jsonl',lines=True)
            frame,quality[p['id']]=causal_frame(raw,forward,config['model']['dt'],config.get('velocity_signal','signed_forward'))
            (train if p['role']=='train' else validation).append((p['id'],frame))
        hashes=[row['steps_sha256'] for row in manifest['input_roles']]
        if len(set(hashes))!=len(hashes):raise ValueError('Duplicate source telemetry across identification runs')
        # Reuse the pre-existing fixed delay grid; choose using TRAIN runs only.
        delay_grid=read_json(ROOT/'configs/personal_driving.json')['identification']['delays']
        selection=select_delay(train,config['model'],delay_grid)
        write_json(folder/'delay_selection.json',selection)
        model_settings=dict(config['model'],delay_steps=selection['selected_delay_steps'])
        manifest['effective_model_settings']=model_settings
        model=fit_hybrid(train,validation,model_settings)
        # Full feature support includes previous applied pedals and their changes.
        rows=samples(train,model_settings)
        for mode,cell in model['modes'].items():
            x=[r['x'] for r in rows if r['mode']==mode]
            if x:cell.update(feature_lower=np.min(x,axis=0).tolist(),feature_upper=np.max(x,axis=0).tolist())
        windows=[]
        free=rollout_validation(model,validation,config['rollout'],trace=windows)
        pd.DataFrame(windows).to_csv(folder/'windows.csv',index=False)
        checks={'capture_completed':True,'all_modes_one_step':model['offline_mode_checks_passed'],'recursive_validation':free['status']=='passed',
                'valid_signal_samples':all(q['valid_derivative_rows']>40 for q in quality.values())}
        write_json(model_dir/'model.json',model);write_json(model_dir/'config.json',config)
        write_json(folder/'quality.json',quality);write_json(folder/'rollout.json',free)
        manifest.update(status='passed' if all(checks.values()) else 'failed',checks=checks,
                        development_mpc_eligible=bool(all(checks.values())),suite=receipt['suite'],modes={k:v['status'] for k,v in model['modes'].items()})
    except (Exception,KeyboardInterrupt) as exc:manifest.update(status='not_executed',error=str(exc))
    manifest['artifacts']={str(p.relative_to(ROOT)):file_digest(p) for directory in (folder,model_dir) for p in directory.glob('*') if p.is_file() and p.name!='manifest.json'}
    write_json(folder/'manifest.json',manifest)
    from .report import render
    render(folder,manifest)
    manifest['artifacts'].update({str(p.relative_to(ROOT)):file_digest(p) for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json'})
    write_json(folder/'manifest.json',manifest)
    print(folder,flush=True);return folder


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True);a=p.parse_args()
    folder=evaluate(a.capture);return 0 if read_json(folder/'manifest.json')['status']=='passed' else 2

if __name__=='__main__':raise SystemExit(main())
