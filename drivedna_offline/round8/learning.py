"""Driver-balanced Ridge and train-only historical observation features."""
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from drivedna_offline.prediction.models import RidgeModel, postprocess
from drivedna_offline.prediction.windows import Samples, feature_names
from drivedna_offline.round5.data import regular_profile
from .common import key_of


def user_keys(metadata):
    return (metadata.dataset_id.astype(str)+'/'+metadata.driver_id.astype(str)).to_numpy()


def balanced_weights(metadata):
    users=user_keys(metadata); counts=Counter(users)
    if not len(users): raise ValueError('No training samples')
    return np.array([len(users)/(len(counts)*counts[u]) for u in users],dtype=float)


def fit_weighted_grid(X,y,weights,alphas,names):
    X=np.asarray(X,float); y=np.asarray(y,float); w=np.asarray(weights,float)
    if X.ndim!=2 or y.ndim!=2 or len(X)<2 or len(y)!=len(X) or w.shape!=(len(X),) or X.shape[1]!=len(names):
        raise ValueError('Invalid training arrays')
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w<=0):
        raise ValueError('Invalid finite training values/weights')
    mean=np.average(X,axis=0,weights=w)
    variance=np.average((X-mean)**2,axis=0,weights=w)
    scale=np.sqrt(variance); scale=np.where(scale<1e-12,1.,scale)
    intercept=np.average(y,axis=0,weights=w)
    U,s,Vt=np.linalg.svd((X-mean)/scale*np.sqrt(w[:,None]),full_matrices=False)
    projected=U.T@((y-intercept)*np.sqrt(w[:,None]))
    result=[]
    for alpha in sorted(alphas):
        if not np.isfinite(alpha) or alpha<=0: raise ValueError('Invalid alpha')
        coefficients=Vt.T@((s/(s*s+alpha))[:,None]*projected)
        result.append(RidgeModel(mean.copy(),scale.copy(),coefficients,intercept.copy(),float(alpha),list(names)))
    return result


def macro_rmse(y,prediction,metadata):
    if y.shape!=prediction.shape or len(y)!=len(metadata): raise ValueError('Mismatched evaluation samples')
    users=user_keys(metadata)
    return float(np.sqrt(np.mean([np.mean((y[users==u]-prediction[users==u])**2) for u in sorted(set(users))])))


def choose_model(training,validation,X_train,X_validation,names,task):
    weights=balanced_weights(training.metadata)
    candidates=fit_weighted_grid(X_train,training.y,weights,task['ridge']['alphas'],names)
    scores=[{'alpha':m.alpha,'validation_driver_equal_rmse_mps':macro_rmse(validation.y,postprocess(m.predict(X_validation),task),validation.metadata)} for m in candidates]
    choice=min(range(len(scores)),key=lambda i:(scores[i]['validation_driver_equal_rmse_mps'],scores[i]['alpha']))
    return candidates[choice],scores,weights


def profile_plan(entries,assignments,train_drives,protocol,config):
    """Never loads a validation/test drive. Current WHOLE train trip is excluded."""
    groups=defaultdict(list)
    for row in assignments: groups[(row['dataset_id'],row['driver_id'])].append(row)
    train={('/'.join((d.metadata['dataset_id'],d.metadata['driver_id'],d.metadata['session_id']))):d for d in train_drives}
    if set(train)!={r['trip_key'] for r in assignments if r['role']=='train'}:
        raise ValueError('Profile estimator requires exactly TRAIN trips')
    snapshots={}; eligible=[]; gaps=[]; candidates={}
    for user,rows in sorted(groups.items()):
        counts=Counter(r['role'] for r in rows)
        if counts['train']<2 or counts['validation']<1 or counts['test']<1:
            gaps.append({'user':'/'.join(user),'reason':'requires at least 2 train / 1 validation / 1 test trips','counts':dict(counts)}); continue
        for target in rows:
            support=[r for r in rows if r['role']=='train' and r['trip_key']!=target['trip_key']]
            if not support: raise ValueError('Profile cannot cite current trip')
            support_drives=[train[r['trip_key']] for r in support]
            observed=regular_profile(support_drives,protocol)['drivers']
            if len(observed)!=1 or (observed[0]['dataset_id'],observed[0]['driver_id'])!=user:
                raise ValueError('Wrong user association in historical profile')
            p=observed[0]; values=[]; reasons=[]
            for spec in config['profiles']['features']:
                field,stat=spec.split('.'); item=p['observed_statistics'][field]
                value=item[stat]
                if value is None or item['n']<config['profiles']['minimum_metric_samples']:
                    reasons.append('insufficient_'+spec)
                values.append(value)
            snapshots[target['trip_key']]={'target':target,'support_trips':[r['trip_key'] for r in support],
                'support_sha256':[r['sha256'] for r in support],'support_role':'train','values':values,
                'feature_order':config['profiles']['features'],'observed_statistics':p['observed_statistics'],
                'evidence':p['evidence'],'context':p['context'],'explicit_preferences_used':False,'exclusion_reasons':reasons}
        valid=[r for r in rows if not snapshots[r['trip_key']]['exclusion_reasons']]
        remaining=Counter(r['role'] for r in valid)
        if remaining['train']>=2 and remaining['validation']>=1 and remaining['test']>=1:
            eligible.append('/'.join(user)); candidates.update({r['trip_key']:r for r in valid})
        else: gaps.append({'user':'/'.join(user),'reason':'profile fields missing after joint exclusions','counts':dict(remaining)})
    status='ready' if len(eligible)>=config['profiles']['minimum_users'] else 'insufficient_data'
    eligible=sorted(eligible)
    wrong={u:eligible[(i+1)%len(eligible)] for i,u in enumerate(eligible)} if status=='ready' else {}
    return {'status':status,'eligible_users':eligible,'eligible_trips':sorted(candidates) if status=='ready' else [],
            'snapshots':snapshots,'gaps':gaps,'wrong_mapping':wrong,
            'diagnostic_limit':'Wrong profiles may differ in vehicle/scene; this is not a causal personal-style test'}


def matched_samples(batch,plan):
    keep=batch.metadata.trip_key.isin(plan['eligible_trips']).to_numpy()
    return Samples(batch.X[keep],batch.y[keep],batch.history[keep],batch.metadata.loc[keep].reset_index(drop=True),batch.diagnostics)


def profile_matrix(metadata,plan,wrong=False):
    values=[]
    for row in metadata.itertuples():
        target=row.trip_key; expected=row.dataset_id+'/'+row.driver_id
        if wrong:
            other=plan['wrong_mapping'][expected]
            if other==expected: raise ValueError('Wrong profile mapping includes self')
            options=[p for p in plan['snapshots'].values() if p['target']['role'] in ('validation','test') and
                p['target']['dataset_id']+'/'+p['target']['driver_id']==other and not p['exclusion_reasons']]
            if not options: raise ValueError('No other-user TRAIN-only profile')
            p=sorted(options,key=lambda p:p['target']['trip_key'])[0]
        else:
            p=plan['snapshots'][target]
            if p['target']['dataset_id']+'/'+p['target']['driver_id']!=expected or target in p['support_trips']:
                raise ValueError('Profile references wrong user or current prediction trip')
        if p['support_role']!='train' or p['exclusion_reasons']: raise ValueError('Invalid historical profile')
        values.append(p['values'])
    return np.asarray(values,float)
