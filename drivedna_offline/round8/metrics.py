"""Common-sample grouped errors; macro MSE/MAE give each user equal mass."""
import numpy as np
from drivedna_offline.prediction.common import STRATA
from drivedna_offline.prediction.metrics import errors
from .learning import balanced_weights


def grouped_metrics(batch,forecasts,task,experiment):
    if not forecasts or any(v.shape!=batch.y.shape or not np.isfinite(v).all() for v in forecasts.values()):
        raise ValueError('Every method must use identical finite samples')
    meta=batch.metadata
    if len(meta)!=len(batch.y) or meta.sample_id.duplicated().any(): raise ValueError('Duplicate or mismatched sample IDs')
    groups=[('window_all','all',np.ones(len(meta),dtype=bool)),('driver_equal','all',np.ones(len(meta),dtype=bool))]
    for scope,columns in [('trip',['trip_key']),('driver',['dataset_id','driver_id']),('vehicle',['vehicle_id']),
        ('driver_vehicle',['dataset_id','driver_id','vehicle_id']),('scene',['scene']),('test_exposure',['test_exposure'])]:
        for key,ids in meta.groupby(columns,sort=True).indices.items():
            mask=np.zeros(len(meta),bool); mask[ids]=True
            groups.append((scope,'/'.join(map(str,key)) if isinstance(key,tuple) else str(key),mask))
    horizons=[(f'{int(h)}s',[round(h/task['sample_step_seconds'])-1]) for h in task['evaluation']['horizons_seconds']]+[('sequence',list(range(batch.y.shape[1])))]
    rows=[]
    for scope,key,group in groups:
        for stratum in ('all',*STRATA):
            mask=group if stratum=='all' else group & meta.stratum.eq(stratum).to_numpy()
            sub=meta.loc[mask]; n=int(mask.sum())
            weights=balanced_weights(sub) if scope=='driver_equal' and n else np.ones(n)
            for method,pred in forecasts.items():
                for horizon,cols in horizons:
                    diff=pred[mask][:,cols]-batch.y[mask][:,cols]
                    mae=float(np.average(np.mean(np.abs(diff),axis=1),weights=weights)) if n else None
                    rmse=float(np.sqrt(np.average(np.mean(diff**2,axis=1),weights=weights))) if n else None
                    rows.append({'experiment':experiment,'role':meta.role.iloc[0],'scope':scope,'group':key,'stratum':stratum,
                        'method':method,'horizon':horizon,'sample_windows':n,'independent_trips':int(sub.trip_key.nunique()),
                        'users':int(sub[['dataset_id','driver_id']].drop_duplicates().shape[0]),'forecast_points':n*len(cols),
                        'mae_mps':mae,'rmse_mps':rmse,'unit':'m/s'})
    return rows


def cases_for(batch,forecasts,task,experiment):
    selected={}; losses={name:np.sqrt(np.mean((pred-batch.y)**2,axis=1)) for name,pred in forecasts.items()}
    for _,ids in batch.metadata.groupby('trip_key',sort=True).indices.items():
        for tag,i in zip(('first','middle','last'),[ids[0],ids[len(ids)//2],ids[-1]]): selected.setdefault(int(i),[]).append('fixed_'+tag)
        for name,loss in losses.items():
            worst=sorted(ids,key=lambda i:(-loss[i],batch.metadata.iloc[i].sample_id))[:task['cases']['worst_per_model_trip']]
            for rank,i in enumerate(worst,1): selected.setdefault(int(i),[]).append(f'worst_{name}_{rank}')
    return [{'experiment':experiment,'sample':batch.metadata.iloc[i].to_dict(),'selection_reasons':reasons,
        'history_speed_mps':batch.history[i].tolist(),'true_future_speed_mps':batch.y[i].tolist(),
        'predictions_mps':{k:v[i].tolist() for k,v in forecasts.items()},
        'sequence_errors':{k:errors(batch.y[i],v[i]) for k,v in forecasts.items()}} for i,reasons in sorted(selected.items())]


def effect_summary(metrics):
    rows=[r for r in metrics if r['role']=='test' and r['stratum']=='all' and r['horizon']=='sequence']
    result=[]
    for experiment in ('shared','personal'):
        for scope in ('driver_equal','window_all','driver','driver_vehicle','test_exposure'):
            groups=sorted({r['group'] for r in rows if r['experiment']==experiment and r['scope']==scope})
            for group in groups:
                lookup={r['method']:r for r in rows if r['experiment']==experiment and r['scope']==scope and r['group']==group}
                base=min(lookup[k]['rmse_mps'] for k in ('constant_speed','constant_acceleration')) if experiment=='shared' else lookup['matched_ridge']['rmse_mps']
                new=lookup['ridge' if experiment=='shared' else 'profile_ridge']['rmse_mps']
                delta=(base-new)/base if base else None
                status='improved' if new<base-1e-12 else 'degraded' if new>base+1e-12 else 'unchanged'
                result.append({'experiment':experiment,'scope':scope,'group':group,'baseline_rmse_mps':base,
                    'model_rmse_mps':new,'relative_gain':delta,'numeric_effect':status,
                    'wrong_profile_rmse_mps':lookup.get('wrong_profile',{}).get('rmse_mps'),
                    'conclusion':'limited observational evidence; no deployment or causal claim'})
    return result
