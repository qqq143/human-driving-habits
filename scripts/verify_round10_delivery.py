"""Read-only replay of actual context decisions, frozen inputs and UI archives."""
import argparse
import math
import os
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from drivedna_offline.simulation.common import read_json,write_json,file_digest,utc_now
from drivedna_offline.simulation.logging import read_steps
from drivedna_offline.contextual.policy import ContextEngine
from drivedna_offline.contextual.report import context_rows
from drivedna_offline.round8.pipeline import context


def equivalent(a,b):
    # Python 3.8/3.13 math.hypot differ at ~1e-14 m; categorical states stay exact.
    if isinstance(a,bool) or isinstance(b,bool):return type(a) is type(b) and a==b
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):return math.isclose(a,b,abs_tol=1e-9,rel_tol=0)
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return a==b


from scripts.ui_test_helpers import select_view


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',required=True,type=Path);a=p.parse_args()
    out=ROOT/'outputs/verification/round10'/('delivery_'+uuid4().hex[:10]);out.mkdir(parents=True)
    # All old sources, processed inputs, indices, split roles and original model artifacts remain verified.
    frozen=ROOT/'models/round8/20261110T175135.327959Z_9a2a03f5'
    context(frozen,require_code=False)
    from drivedna_offline.shadow.predictor import Predictor
    contract=ROOT/'reports/round9/20261111T070105.139775Z_ab3a80e3ac/model_contract.json'
    Predictor(contract)
    replays=[];actual=0;gate_receipts=[]
    for folder in a.runs:
        folder=folder.resolve();manifest=read_json(folder/'context_manifest.json');evaluation=read_json(folder/'evaluation.json')
        assert evaluation['manifest_hash']==file_digest(folder/'context_manifest.json')
        for name,expected in manifest['artifacts'].items():assert file_digest(folder/name)==expected,name
        gate=manifest.get('gate')
        if gate:
            found=[p for p in Path(gate['folder']).glob('evaluation*.json') if file_digest(p)==gate['evaluation_sha256']]
            assert found,'Frozen gate receipt not available'
            gate_receipts.append({'suite':folder.name,'sha256':gate['evaluation_sha256'],'receipt':str(found[0])})
        for run in evaluation['reports']:
            rf=folder/'runs'/run['run_id']
            if not (rf/'steps.csv').exists():continue
            actual+=1;observed=context_rows(rf)
            if not observed:continue
            config=read_json(rf/'context_config.json');route=read_json(rf/'route.json')
            engine=ContextEngine(config['episode_id'],route,config['map_hash'],config['regions'],config['policy'],config['preference'])
            replay=[engine.observe(row) for row in read_steps(rf/'steps.csv')]
            assert equivalent(replay,observed),'Context replay mismatch: '+run['run_id']
            replays.append({'run_id':run['run_id'],'frames':len(replay),'categorical_exact':True,'numeric_absolute_tolerance':1e-9})
    # UI uses a backup DB and cannot connect/run/activate. It displays the actual archives.
    from streamlit.testing.v1 import AppTest
    db=ROOT/'data/runtime/profiles.sqlite3';copy=out/'ui.sqlite3'
    with sqlite3.connect(str(db)) as src,sqlite3.connect(str(copy)) as dst:src.backup(dst)
    os.environ['DRIVEDNA_DB_PATH']=str(copy)
    with patch('drivedna_offline.simulation.runner.connect',side_effect=AssertionError('UI tried to connect')) as connect, \
         patch('drivedna_offline.simulation.runner.run_one',side_effect=AssertionError('UI tried to drive')) as run:
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        select_view(app, '情境驾驶')
        for folder in a.runs:
            app.selectbox(key='context_archive').select(folder.resolve()/'evaluation.json').run()
            app.run();assert not app.exception
            if app.error:
                assert app.selectbox(key='context_run').value['status']=='failed'
                assert all(error.value.startswith('本次运行未通过：') for error in app.error)
        assert connect.call_count==0 and run.call_count==0
    with sqlite3.connect(str(db)) as conn:
        versions=conn.execute('SELECT dataset_id,driver_id,current_version FROM drivers').fetchall()
        immutable=conn.execute('SELECT dataset_id,driver_id,version,content_hash FROM profile_versions ORDER BY dataset_id,driver_id,version').fetchall()
        activation=conn.execute('SELECT * FROM feedback_state').fetchall()
        conn.row_factory=sqlite3.Row
        before=read_json(ROOT/'reports/round10/sqlite_before.json')
        for name,records in before.items():
            current=[dict(r) for r in conn.execute('SELECT * FROM '+name)]
            if name=='profile_versions':assert all(record in current for record in records),'Old profile version modified'
            else:assert current==records,'Previous state changed: '+name
    receipt={'status':'passed','verified_at_utc':utc_now(),'actual_runs_checked':actual,'context_replays':replays,
        'old_sources_and_models_verified':True,'old_test_labels_read':False,'ui_runs':len(a.runs),'ui_runtime_calls':0,
        'frozen_gate_receipts':gate_receipts,
        'offline_current_versions':versions,'profile_versions':immutable,'activation_records':activation,
        'scope':'Archive provenance, causal decision replay and actual read-only UI; no new CARLA driving'}
    write_json(out/'delivery.json',receipt);print(out,flush=True)


if __name__=='__main__':main()
