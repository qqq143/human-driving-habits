"""Audit real prediction artifacts and read-only UI without retuning a model."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4
from unittest.mock import patch

import numpy as np
import pandas as pd

from drivedna_offline.prediction.common import ROOT, REPORTS, METHODS, load_sealed, write_json, utc_now
from drivedna_offline.prediction.pipeline import verify_frozen
from drivedna_offline.prediction.models import RidgeModel, fit_grid, predictions
from drivedna_offline.prediction.report import load_result


from scripts.ui_test_helpers import select_view


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    folder=args.run.resolve()
    frozen=verify_frozen(folder)
    result=load_result(folder)
    assert datetime.fromisoformat(frozen['frozen_at_utc']) < datetime.fromisoformat(result['test_opened']['opened_at_utc'])
    assert frozen['test_targets_used'] is False
    model=RidgeModel.load(folder/'model.npz')
    batches={}
    sampling={}
    for role in ('train','validation','test'):
        with np.load(folder/(role+'_predictions.npz'),allow_pickle=False) as z:
            batches[role]={key:z[key].copy() for key in z.files}
        saved=batches[role]
        metadata=pd.read_csv(folder/(role+'_samples.csv'))
        assert metadata.sample_id.tolist()==saved['sample_id'].tolist()
        np.testing.assert_allclose(metadata.anchor_s-metadata.input_start_s,5,atol=1e-9)
        np.testing.assert_allclose(metadata.label_end_s-metadata.anchor_s,3,atol=1e-9)
        assert ((metadata.anchor_source_row-metadata.input_first_source_row)==50).all()
        assert ((metadata.label_last_source_row-metadata.anchor_source_row)==30).all()
        forecasts=predictions(saved['X'],model,result['task'])
        for name in METHODS:
            np.testing.assert_array_equal(forecasts[name],saved[name])
        sampling[role]={'windows':len(saved['X']), 'nonzero_current_acceleration':int(np.count_nonzero(saved['X'][:,-1])),
            'constant_methods_max_abs_difference_mps':float(np.max(np.abs(saved['constant_speed']-saved['constant_acceleration'])))}
    replay=fit_grid(batches['train']['X'],batches['train']['y'],[model.alpha],model.feature_order)[0]
    np.testing.assert_array_equal(replay.coefficients,model.coefficients)
    np.testing.assert_array_equal(replay.mean,model.mean)
    np.testing.assert_array_equal(replay.scale,model.scale)
    with np.load(folder/'reload_probe.npz',allow_pickle=False) as probe:
        np.testing.assert_array_equal(model.predict(probe['X']),probe['predictions'])
    split=load_sealed(folder/'split_manifest.json')['assignments']
    assert not set(split['train']) & (set(split['validation']) | set(split['test']))
    assert not set(split['validation']) & set(split['test'])
    # A database backup is used only by AppTest; production profile memory is read-only.
    scratch=REPORTS/'verification'/uuid4().hex
    scratch.mkdir(parents=True)
    db=ROOT/'data/runtime/profiles.sqlite3'
    with sqlite3.connect('file:'+db.as_posix()+'?mode=ro',uri=True) as source, sqlite3.connect(scratch/'profiles.sqlite3') as target:
        source.backup(target)
        state=source.execute("SELECT active_version,scheduled_version FROM feedback_state WHERE dataset_id='DriveDNA-Sample' AND driver_id='driver_078'").fetchone()
        versions=[r[0] for r in source.execute("SELECT version FROM profile_versions WHERE dataset_id='DriveDNA-Sample' AND driver_id='driver_078' ORDER BY version")]
        newest_feedback=source.execute('SELECT MAX(at_utc) FROM feedback_history').fetchone()[0]
    assert state==(1,None) and versions==[1,2,3,4]
    prepared=load_sealed(folder/'preparation.json')['prepared_at_utc']
    assert datetime.fromisoformat(newest_feedback) < datetime.fromisoformat(prepared)
    os.environ['DRIVEDNA_DB_PATH']=str(scratch/'profiles.sqlite3')
    from streamlit.testing.v1 import AppTest
    with patch('drivedna_offline.prediction.pipeline.train',side_effect=AssertionError('read-only')) as train, patch('drivedna_offline.prediction.pipeline.evaluate',side_effect=AssertionError('read-only')) as evaluate, patch('drivedna_offline.simulation.runner.connect',side_effect=AssertionError('no CARLA')) as carla:
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=40).run()
        select_view(app, '行为预测')
        assert not app.error and not app.exception
        for trip in ('drive_204','drive_206','drive_210','drive_211'):
            app.selectbox(key='prediction_trip').set_value(trip).run()
            app.selectbox(key='prediction_case').set_value(len(app.selectbox(key='prediction_case').options)-1).run()
            assert not app.error and not app.exception
        app.run()
        train.assert_not_called(); evaluate.assert_not_called(); carla.assert_not_called()
    audit={'status':'passed','checked_at_utc':utc_now(),'run_id':result['run_id'],
        'training_replay_fixed_alpha_exact_match':True,'reload_probe_exact_match':True,
        'all_saved_forecasts_exactly_reproduced':True,'preprocessing_fit_only_train':True,
        'model_frozen_before_test_opened':True,'whole_trip_roles':split,'sampling_diagnostic':sampling,
        'active_driving_version':state[0],'profile_versions_unchanged':versions,'feedback_events_unchanged_since_before_preparation':True,
        'ui_real_trips_viewed':4,'ui_train_evaluate_carla_calls':0,'test_scope':result['test_exposure']['classification']}
    write_json(REPORTS/'delivery_verification.json',audit)
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':
    main()
