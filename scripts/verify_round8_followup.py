"""Verify candidate replay and the real read-only UI without loading test labels."""
import argparse
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import hashlib
import sqlite3
import sys
import uuid
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from drivedna_offline.round8.common import ROOT,load_sealed,read_json,write_json,verify_files,utc_now
from drivedna_offline.development.round8_followup import development_batch,interaction_inputs,stop_predict
from drivedna_offline.round8.learning import matched_samples,profile_matrix,balanced_weights,fit_weighted_grid
from drivedna_offline.prediction.models import RidgeModel,postprocess,predictions


from scripts.ui_test_helpers import select_view


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path);args=parser.parse_args()
    folder=args.run.resolve();summary=load_sealed(folder/'summary.json');verify_files(folder,summary['artifacts'])
    config=load_sealed(folder/'config.json');source=ROOT/config['source_run'];task=read_json(source/'task.json')
    plan=load_sealed(folder/'profile_support.json');loaded=[];original_load=np.load
    def guarded_load(path,*a,**k):
        name=Path(path).name
        if 'test' in name.lower(): raise AssertionError('Verification must not load test tensors')
        loaded.append(str(path));return original_load(path,*a,**k)
    checks={}
    with patch('numpy.load',side_effect=guarded_load):
        for role in ('train','validation'):
            b=development_batch(source,role)
            fs=predictions(b.X,RidgeModel.load(source/'shared_model.npz'),task)
            threshold=summary['stop']['threshold_mps']
            if threshold is not None:fs['stop_candidate']=stop_predict(b.X,fs['ridge'],threshold,task)[0]
            with np.load(folder/('stop_'+role+'_predictions.npz'),allow_pickle=False) as z:
                np.testing.assert_array_equal(z['sample_id'],b.metadata.sample_id.to_numpy(str))
                for name,v in fs.items():np.testing.assert_array_equal(v,z[name])
            b=matched_samples(b,plan);pv=profile_matrix(b.metadata,plan)
            model=RidgeModel.load(folder/'interaction_ridge.npz')
            fs={'matched_ridge':postprocess(RidgeModel.load(folder/'matched_ridge.npz').predict(b.X),task),
                'interaction_ridge':postprocess(model.predict(interaction_inputs(b.X,pv,task)),task)}
            if role=='validation':fs['wrong_profile_diagnostic']=postprocess(model.predict(interaction_inputs(b.X,profile_matrix(b.metadata,plan,wrong=True),task)),task)
            with np.load(folder/('profile_'+role+'_predictions.npz'),allow_pickle=False) as z:
                np.testing.assert_array_equal(z['sample_id'],b.metadata.sample_id.to_numpy(str))
                for name,v in fs.items():np.testing.assert_array_equal(v,z[name])
            if role=='train':
                for name in ('matched_ridge','interaction_ridge'):
                    m=RidgeModel.load(folder/(name+'.npz'));X=interaction_inputs(b.X,pv,task) if name=='interaction_ridge' else b.X
                    replay=fit_weighted_grid(X,b.y,balanced_weights(b.metadata),[m.alpha],m.feature_order)[0]
                    for attr in ('mean','scale','coefficients','intercept'):np.testing.assert_array_equal(getattr(m,attr),getattr(replay,attr))
                    with np.load(folder/(name+'_reload_probe.npz'),allow_pickle=False) as z:np.testing.assert_array_equal(m.predict(z['X']),z['predictions'])
            checks[role]={'predictions_exact':True}
    assert summary['test_status']=='not_executed' and not summary['deployment_enabled']
    db=ROOT/'data/runtime/profiles.sqlite3'
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as con:
        db_hash=hashlib.sha256('\n'.join(con.iterdump()).encode()).hexdigest()
    assert db_hash==read_json(ROOT/'reports/round8/pre_run_state.json')['sqlite_logical_sha256']
    from streamlit.testing.v1 import AppTest
    with ExitStack() as stack:
        tmp=ROOT/'outputs/verification/round8-remaining'/('ui-'+uuid.uuid4().hex);tmp.mkdir(parents=True)
        stack.enter_context(patch.dict('os.environ',{'DRIVEDNA_DB_PATH':str(tmp/'ui.sqlite3')}))
        run=stack.enter_context(patch('drivedna_offline.development.round8_followup.run',side_effect=AssertionError('Read-only UI')))
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=45).run()
        select_view(app, '改进候选')
        for value in app.selectbox(key='development_experiment').options:
            app.selectbox(key='development_experiment').set_value(value).run()
            app.selectbox(key='development_case').set_value(len(app.selectbox(key='development_case').options)-1).run()
            app.run();assert not app.error and not app.exception
        run.assert_not_called()
    path=ROOT/config['report_root']/summary['run_id']/'verification.json'
    write_json(path,{'status':'passed','at_utc':utc_now(),'checks':checks,'numpy_paths_loaded':loaded,
        'test_npz_loads':0,'train_only_fixed_alpha_replay_exact':True,'reload_probe_exact':True,
        'sqlite_unchanged':True,'ui_training_calls':0})
    print('Verified:',path)


if __name__=='__main__':main()
