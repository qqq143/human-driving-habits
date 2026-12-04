"""Recompute archived forecasts without refitting; verify the real read-only UI."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import json
import hashlib
import sqlite3
import sys
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from drivedna_offline.round8.common import ROOT, read_json, load_sealed, write_json, file_digest, utc_now
from drivedna_offline.round8.pipeline import context, read_batch
from drivedna_offline.round8.report import load_result
from drivedna_offline.round8.learning import profile_matrix, matched_samples, balanced_weights, fit_weighted_grid
from drivedna_offline.prediction.models import RidgeModel, predictions, postprocess
from drivedna_offline.prediction.report import load_result as old_result


from scripts.ui_test_helpers import select_view


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run',required=True,type=Path); args=parser.parse_args()
    folder,prep,c,task,manifest,split,protocol=context(args.run,require_code=False)
    # Only archive lookup/cache wrappers may change for path relocation. All
    # prediction math, preprocessing, window and profile functions stay pinned.
    lookup_files={'drivedna_offline/round8/data.py','drivedna_offline/round8/pipeline.py',
                  'drivedna_offline/round5/data.py','drivedna_offline/data/adapters/drivedna.py',
                  'drivedna_offline/prediction/pipeline.py'}
    code_changes=[]
    for name,checksum in prep['code'].items():
        if file_digest(ROOT/name)!=checksum:
            if name.replace('\\','/') not in lookup_files:
                raise ValueError('Frozen algorithm code changed; archive replay is not verified: '+name)
            code_changes.append(name)
    result=load_result(folder); assert result['evaluation_status']=='completed'
    for entry in manifest['entries']:
        if entry.get('normalized_file'):
            assert file_digest(entry['normalized_file'])==entry['normalized_sha256']
    assert result['test_opened']['opened_at_utc']>load_sealed(folder/'shared_frozen.json')['frozen_at_utc']
    assert result['test_opened']['opened_at_utc']>load_sealed(folder/'personal_frozen.json')['frozen_at_utc']
    plan=load_sealed(Path(prep['processed_folder'])/'profile_plan.json')
    checks={}; before={p.name:file_digest(p) for p in folder.glob('*') if p.is_file()}
    for name in ('shared_model','matched_model','profile_model'):
        if not (folder/(name+'.npz')).exists(): continue
        model=RidgeModel.load(folder/(name+'.npz'))
        with np.load(folder/(name+'_probe.npz'),allow_pickle=False) as z: np.testing.assert_array_equal(model.predict(z['X']),z['predictions'])
        # Fixed-alpha replay on train only is a reproducibility audit, no search or output overwrite.
        b=read_batch(folder,'train')
        if name!='shared_model': b=matched_samples(b,plan)
        X=np.column_stack([b.X,profile_matrix(b.metadata,plan)]) if name=='profile_model' else b.X
        replay=fit_weighted_grid(X,b.y,balanced_weights(b.metadata),[model.alpha],model.feature_order)[0]
        for attr in ('mean','scale','coefficients','intercept'): np.testing.assert_array_equal(getattr(model,attr),getattr(replay,attr))
        checks[name]={'reload_exact':True,'train_only_fixed_alpha_replay_exact':True,'alpha':model.alpha}
    for role in ('train','validation','test'):
        b=read_batch(folder,role); forecast=predictions(b.X,RidgeModel.load(folder/'shared_model.npz'),task)
        with np.load(folder/('shared_'+role+'_predictions.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['sample_id'],b.metadata.sample_id.to_numpy(str))
            for method,values in forecast.items(): np.testing.assert_array_equal(values,z[method])
        assert (b.metadata.anchor_s-b.metadata.input_start_s).between(5-1e-6,5+1e-6).all()
        assert (b.metadata.label_end_s-b.metadata.anchor_s).between(3-1e-6,3+1e-6).all()
        assert b.metadata.sample_id.is_unique
        if result['profile_status']=='completed':
            b=matched_samples(b,plan)
            expected={'matched_ridge':postprocess(RidgeModel.load(folder/'matched_model.npz').predict(b.X),task)}
            model=RidgeModel.load(folder/'profile_model.npz')
            expected['profile_ridge']=postprocess(model.predict(np.column_stack([b.X,profile_matrix(b.metadata,plan)])),task)
            if role=='test': expected['wrong_profile']=postprocess(model.predict(np.column_stack([b.X,profile_matrix(b.metadata,plan,wrong=True)])),task)
            with np.load(folder/('personal_'+role+'_predictions.npz'),allow_pickle=False) as z:
                np.testing.assert_array_equal(z['sample_id'],b.metadata.sample_id.to_numpy(str))
                for method,values in expected.items(): np.testing.assert_array_equal(values,z[method])
        checks[role]={'forecast_replay_exact':True,'sample_ids_aligned':True}
    previous=old_result(ROOT/c['previous_run']); checks['round7_archive_intact']=previous['training_status']=='completed'
    for target,p in plan['snapshots'].items():
        assert target not in p['support_trips'] and p['support_role']=='train'
        assert all(next(r for r in split['assignments'] if r['trip_key']==s)['role']=='train' for s in p['support_trips'])
    assert before=={p.name:file_digest(p) for p in folder.glob('*') if p.is_file()}
    # UI uses an isolated copy; no ordinary profile database writes.
    from streamlit.testing.v1 import AppTest
    temporary=ROOT/'outputs/verification'/('round8-ui-'+uuid.uuid4().hex); temporary.mkdir(parents=True)
    source=ROOT/'data/runtime/profiles.sqlite3'; backup=temporary/'profiles.sqlite3'
    with sqlite3.connect(source.as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(backup) as dst:
        logical_hash=hashlib.sha256('\n'.join(src.iterdump()).encode()).hexdigest()
        checkpoint=ROOT/'reports/round8/pre_run_state.json'
        if checkpoint.exists(): assert logical_hash==read_json(checkpoint)['sqlite_logical_sha256']
        src.backup(dst)
    with ExitStack() as stack:
        stack.enter_context(patch.dict('os.environ',{'DRIVEDNA_DB_PATH':str(backup)}))
        spies=[stack.enter_context(patch('drivedna_offline.round8.pipeline.'+name,side_effect=AssertionError('Read-only archive')))
            for name in ('prepare','train_shared','train_personal','evaluate')]
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
        select_view(app, '训练结果')
        archive=next(p for p in app.selectbox(key='round8_run').options if p==prep['run_id'])
        # Widget actual value is a Path, options are display strings.
        selected=next(p for p in (ROOT/c['report_root']).glob('*/artifact_location.json') if p.parent.name==archive)
        app.selectbox(key='round8_run').set_value(selected).run()
        visits=[]
        for experiment in app.selectbox(key='round8_experiment').options:
            app.selectbox(key='round8_experiment').set_value(experiment).run()
            app.selectbox(key='round8_scope').set_value('driver').run()
            for user in app.selectbox(key='round8_group').options:
                app.selectbox(key='round8_group').set_value(user).run()
                assert not app.error and not app.exception; visits.append([experiment,user])
            app.selectbox(key='round8_case').set_value(len(app.selectbox(key='round8_case').options)-1).run()
            app.run(); assert not app.error and not app.exception
        for spy in spies: spy.assert_not_called()
    output=ROOT/c['report_root']/prep['run_id']/'delivery_verification.json'
    if output.exists(): output=output.with_name('delivery_verification_'+uuid.uuid4().hex[:8]+'.json')
    write_json(output,{'status':'passed','run_id':prep['run_id'],'verified_at_utc':utc_now(),'checks':checks,
        'profile_support_train_only':True,'models_and_results_unchanged':True,'sqlite_logical_sha256':logical_hash,
        'normalized_files_verified':True,'lookup_code_changes':code_changes,
        'execution_mode':'archive tensor replay and train-only fixed-alpha math check; not a new end-to-end training run',
        'ui_visits':visits,'ui_training_evaluation_calls':0})
    print(json.dumps({'status':'passed','report':str(output),'ui_visits':visits},ensure_ascii=False))


if __name__=='__main__': main()
