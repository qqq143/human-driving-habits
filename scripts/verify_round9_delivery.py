"""Verify real shadow archives, unchanged old artifacts and read-only UI."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from drivedna_offline.simulation.common import ROOT, read_json, write_json, file_digest, utc_now
from drivedna_offline.shadow.audit import sqlite_digest
from drivedna_offline.shadow.predictor import Predictor
from drivedna_offline.shadow.report import read_events, evaluate
from drivedna_offline.round8.pipeline import context


from scripts.ui_test_helpers import select_view


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run',required=True,type=Path); args=parser.parse_args()
    folder=args.run.resolve(); preflight=read_json(folder/'preflight.json'); config=read_json(folder/'resolved_config.json')
    model_folder=ROOT/config['model_run']
    for name,checksum in preflight['model_files'].items(): assert file_digest(model_folder/name)==checksum
    context(model_folder,require_code=False)  # Source/index/normalized/split checks; no fit or label opening.
    assert sqlite_digest()==preflight['sqlite_logical_sha256']
    predictor=Predictor(folder/'model_contract.json'); verified=0
    for logfile in folder.glob('runs/*/shadow_events.jsonl'):
        events=read_events(logfile); tasks={e['task_id']:e for e in events if e['kind']=='trigger'}
        for e in events:
            if e['kind']=='completion' and e['status']=='success':
                t=tasks[e['task_id']]; assert t['episode_id']==e['episode_id']
                replay=predictor.predict(t['features'])
                for method,values in replay['predictions'].items():
                    np.testing.assert_allclose(values,e['predictions'][method],atol=1e-8,rtol=1e-10)
                assert t['input_end_sim_time_s']<=t['cutoff_sim_time_s']
                assert abs(t['input_end_sim_time_s']-t['input_start_sim_time_s']-5)<1e-6
                verified+=1
    summary=evaluate(folder)
    # Execute the real page with a copy of the DB. Refresh must not infer or run.
    from streamlit.testing.v1 import AppTest
    temporary=ROOT/'outputs/verification'/('round9-ui-'+uuid4().hex); temporary.mkdir(parents=True)
    backup=temporary/'profiles.sqlite3'
    with sqlite3.connect((ROOT/'data/runtime/profiles.sqlite3').as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(backup) as dst:
        src.backup(dst)
    with ExitStack() as stack:
        stack.enter_context(patch.dict('os.environ',{'DRIVEDNA_DB_PATH':str(backup)}))
        spies=[stack.enter_context(patch(name,side_effect=AssertionError('UI must be read-only'))) for name in
               ('drivedna_offline.shadow.runtime.run','drivedna_offline.shadow.audit.audit','drivedna_offline.shadow.predictor.Predictor.predict')]
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
        select_view(app, '影子预测')
        app.selectbox(key='shadow_run').set_value(folder/'shadow_summary.json').run()
        visits=[]
        for scenario in app.selectbox(key='shadow_scenario').options:
            app.selectbox(key='shadow_scenario').set_value(scenario).run()
            if app.selectbox(key='shadow_case').options:
                app.selectbox(key='shadow_case').set_value(len(app.selectbox(key='shadow_case').options)-1).run()
            app.run(); assert not app.exception and not app.error; visits.append(scenario)
        for spy in spies: spy.assert_not_called()
    receipt={'status':'passed','verified_at_utc':utc_now(),'run_id':folder.name,'replayed_real_forecasts':verified,
             'input_history_seconds':5,'numeric_tolerance':{'atol':1e-8,'rtol':1e-10},
             'original_model_and_sources_unchanged':True,'sqlite_unchanged':True,'sqlite_logical_sha256':sqlite_digest(),
             'ui_scenarios':visits,'ui_runtime_inference_calls':0,'actual_runs':summary['actual_runs'],
             'verification_scope':'archive integrity, real forecast replay, source isolation, real read-only UI; not new training or CARLA execution'}
    output=folder/('delivery_verification_'+uuid4().hex[:8]+'.json'); write_json(output,receipt)
    print(json.dumps({'status':'passed','report':str(output),'replayed_forecasts':verified},ensure_ascii=False))


if __name__=='__main__': main()
