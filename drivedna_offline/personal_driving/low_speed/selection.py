"""Leave-one-training-run-out delay selection; development validation is excluded."""
from copy import deepcopy
import numpy as np
from ..extensions.hybrid import fit_hybrid,samples


def select_delay(train_runs,settings,candidates):
    if len(train_runs)<3 or len({name for name,_ in train_runs})!=len(train_runs):raise ValueError('Distinct training runs required')
    if any(not isinstance(d,int) or not 0<=d<=20 for d in candidates):raise ValueError('Invalid fixed delay grid')
    candidates=sorted(set(candidates))
    if not candidates:raise ValueError('Empty delay grid')
    common_start=max(1,max(candidates))+1
    common={name:set.intersection(*[{r['row_index'] for r in samples([(name,frame)],dict(settings,delay_steps=d)) if r['row_index']>=common_start} for d in candidates]) for name,frame in train_runs}
    results=[]
    for delay in candidates:
        c=dict(settings,delay_steps=delay);scores=[]
        for i,(name,held) in enumerate(train_runs):
            fitted=fit_hybrid(train_runs[:i]+train_runs[i+1:],[],c)
            errors=[];missing=0
            for row in samples([(name,held)],c):
                if row['row_index'] not in common[name]:continue
                cell=fitted['modes'][row['mode']]
                if 'coefficients' not in cell:missing+=1;continue
                prediction=float(row['x']/np.asarray(cell['scale'])@np.asarray(cell['coefficients']))
                errors.append((prediction-row['target'])*c['dt'])
            scores.append({'held_training_run':name,'samples':len(errors),'missing_predictions':missing,
                           'rmse_mps':float(np.sqrt(np.mean(np.square(errors)))) if errors and not missing else None})
        usable=all(r['rmse_mps'] is not None for r in scores)
        results.append({'delay_steps':delay,'training_folds':scores,'mean_rmse_mps':float(np.mean([r['rmse_mps'] for r in scores])) if usable else None})
    available=[r for r in results if r['mean_rmse_mps'] is not None]
    if not available:raise ValueError('No delay with complete training-fold support')
    best=min(available,key=lambda r:(r['mean_rmse_mps'],r['delay_steps']))
    return {'selected_delay_steps':best['delay_steps'],'candidates':results,'selection_role':'train',
            'training_runs':[n for n,_ in train_runs],'common_row_start':common_start,'common_samples':{n:len(v) for n,v in common.items()},'criterion':'equal whole-run validation RMSE inside training roles only'}
