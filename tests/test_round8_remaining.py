"""Synthetic fixtures for development isolation and guarded data acquisition."""

from scripts.ui_test_helpers import select_view
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
from urllib.request import Request
from urllib.error import HTTPError
import importlib.util
import io
import numpy as np
import pandas as pd
import pytest

from drivedna_offline.development.round8_followup import (development_batch,stop_predict,interaction_inputs,select_stop,CONFIG)
from drivedna_offline.round8.common import ROOT,read_json,write_json,file_digest,seal
from drivedna_offline.prediction.common import load_task
from drivedna_offline.prediction.windows import Samples

spec=importlib.util.spec_from_file_location('download_drivedna_missing',ROOT/'scripts/download_drivedna_missing.py')
download=importlib.util.module_from_spec(spec);spec.loader.exec_module(download)


def test_development_reader_refuses_test_before_any_io(tmp_path):
    with patch('drivedna_offline.development.round8_followup.read_batch',side_effect=AssertionError('no test')) as read:
        with pytest.raises(ValueError,match='forbids test'): development_batch(tmp_path,'test')
        read.assert_not_called()


def test_gate_and_interactions_are_causal_shape_and_preserve_input():
    task=load_task();X=np.zeros((3,101));X[0,:51]=.03;X[1,:51]=.4;X[2,:51]=4
    profile=np.array([[1,2,3],[2,3,4],[3,4,5]],float);ridge=np.full((3,30),1.)
    before=X.copy();pred,gate=stop_predict(X,ridge,.1,task)
    np.testing.assert_array_equal(gate,[True,False,False]);np.testing.assert_allclose(pred[0],.03)
    np.testing.assert_array_equal(pred[1:],ridge[1:]);np.testing.assert_array_equal(X,before)
    z=interaction_inputs(X,profile,task);assert z.shape==(3,110)
    np.testing.assert_allclose(z[:,104:107],profile*X[:,50,None])
    np.testing.assert_array_equal(z[:,107:110],np.zeros((3,3)))
    with pytest.raises(ValueError): interaction_inputs(X,profile[:2],task)


def test_gate_selection_refuses_rmse_regression_and_no_stopped_samples():
    c=read_json(CONFIG);task=load_task();X=np.zeros((4,101));y=np.zeros((4,30));ridge=np.ones_like(y)*.2
    meta=pd.DataFrame({'dataset_id':['fixture']*4,'driver_id':['A','A','B','B'],'stratum':['stopped']*4})
    b=Samples(X,y,X[:,:51],meta,[])
    chosen,scores,ref=select_stop(b,{'ridge':ridge,'constant_speed':y,'constant_acceleration':y},c,task)
    assert chosen==.05 and all(s['eligible'] for s in scores)
    # A legitimate future departure makes holding still worse; do not claim improvement.
    b.y=np.ones_like(y)*.2
    chosen,scores,ref=select_stop(b,{'ridge':ridge,'constant_speed':y,'constant_acceleration':y},c,task)
    assert chosen is None and not any(s['eligible'] for s in scores)
    b.metadata['stratum']='accelerating';assert select_stop(b,{'ridge':ridge},c,task)==(None,[],{})


class Opener:
    def __init__(self,responses): self.responses=list(responses);self.calls=[]
    def open(self,request,timeout):
        self.calls.append(request)
        response=self.responses.pop(0)
        if isinstance(response,Exception): raise response
        return io.BytesIO(response)


def dataset(tmp_path):
    root=tmp_path/'raw';root.mkdir()
    rows=[{'car_model':'SYNTHETIC_CAR','driver':'driver_A','drive':'drive_001','csv_schema':'drivedna_v1','csv_rows':2,'csv_cols':3},
          {'car_model':'SYNTHETIC_CAR','driver':'driver_B','drive':'drive_001','csv_schema':'drivedna_v1','csv_rows':2,'csv_cols':3}]
    pd.DataFrame(rows).to_csv(root/'index.csv',index=False)
    p=root/'Dataset/SYNTHETIC_CAR/driver_A/drive_001.csv';p.parent.mkdir(parents=True)
    p.write_text('time_s,vEgo,is_human\n0,1,1\n0.1,1,1\n',encoding='utf-8')
    return root,p


def test_download_plan_never_fetches_and_uses_canonical_user_path(tmp_path):
    root,old=dataset(tmp_path);opener=Opener([])
    folder,result=download.acquire(root,tmp_path/'plan',opener=opener)
    assert result['status']=='planned' and result['missing_count']==1 and not opener.calls
    assert Path(result['entries'][0]['destination'])==root/'Dataset/SYNTHETIC_CAR/driver_B/drive_001.csv'
    assert result['entries'][0]['upstream_path']=='Dataset/SYNTHETIC_CAR/driver_B/drive_001/drive_001.csv'


def test_download_missing_auth_is_explicit_and_preserves_existing(tmp_path,monkeypatch):
    root,old=dataset(tmp_path);checksum=file_digest(old)
    monkeypatch.delenv('HF_TOKEN',raising=False);monkeypatch.delenv('HUGGING_FACE_HUB_TOKEN',raising=False)
    folder,result=download.acquire(root,tmp_path/'no-auth',execute=True,opener=Opener([]))
    assert result['status']=='access_required' and file_digest(old)==checksum
    assert len(list(root.rglob('drive_001.csv')))==1


@pytest.mark.parametrize('issue',['401','index_changed','bad_csv'])
def test_download_rejects_bad_access_revision_and_csv(tmp_path,issue):
    root,old=dataset(tmp_path);index=(root/'index.csv').read_bytes();checksum=file_digest(old)
    responses=[HTTPError('https://huggingface.co/data',401,'unauthorized',{},None)] if issue=='401' else [b'wrong index'] if issue=='index_changed' else [index,b'<html>not csv</html>']
    folder,result=download.acquire(root,tmp_path/'rejected',revision='a'*40,execute=True,token='synthetic-test-token',opener=Opener(responses))
    assert result['status'] in ('access_required','download_failed') and result['downloaded']==[]
    assert file_digest(old)==checksum and len(list(root.rglob('drive_001.csv')))==1
    assert 'synthetic-test-token' not in (folder/'result.json').read_text(encoding='utf-8')


def test_download_fixed_revision_atomic_success_does_not_overwrite(tmp_path):
    root,old=dataset(tmp_path);checksum=file_digest(old);index=(root/'index.csv').read_bytes()
    csv=b'time_s,vEgo,is_human\n0,2,1\n0.1,3,1\n'
    opener=Opener([index,csv])
    folder,result=download.acquire(root,tmp_path/'success',revision='b'*40,execute=True,token='synthetic-test-token',opener=opener)
    target=root/'Dataset/SYNTHETIC_CAR/driver_B/drive_001.csv'
    assert result['status']=='complete' and target.read_bytes()==csv and file_digest(old)==checksum
    assert result['downloaded'][0]['upstream_commit']=='b'*40
    assert not list(target.parent.glob('*.partial-*'))
    assert all('/'+'b'*40+'/' in r.full_url for r in opener.calls)


def test_auth_header_removed_on_cross_host_redirect():
    redirect=download.SafeRedirect();request=Request('https://huggingface.co/file',headers={'Authorization':'Bearer synthetic-test-token'})
    target=redirect.redirect_request(request,None,302,'found',{},'https://cdn-lfs.hf.co/file')
    assert target.get_header('Authorization') is None
    with pytest.raises(ValueError,match='HTTPS'): redirect.redirect_request(request,None,302,'found',{},'http://cdn-lfs.hf.co/file')


def test_completed_old_cli_cannot_fit_or_open_test_after_code_change(tmp_path):
    from drivedna_offline.prediction import pipeline
    (tmp_path/'evaluation.json').write_text('{}',encoding='utf-8')
    with patch('drivedna_offline.prediction.archive.completed',return_value=({'old_result':True},{'old_model':True})) as archive, patch.object(pipeline,'context',side_effect=AssertionError('No execution context')):
        assert pipeline.train(tmp_path)=={'old_model':True}
        assert pipeline.evaluate(tmp_path)=={'old_result':True}
        assert archive.call_count==2


def test_development_empty_page_has_no_training(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from drivedna_offline.development import page
    monkeypatch.setattr(page,'REPORTS',tmp_path/'empty');monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'ui.sqlite3'))
    with patch('drivedna_offline.development.round8_followup.run',side_effect=AssertionError('read only')) as train:
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        select_view(app, '改进候选');app.run()
        assert not app.error and not app.exception;train.assert_not_called()
