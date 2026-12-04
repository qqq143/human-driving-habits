"""Read-only UI; archived synthetic metadata is explicitly a fixture."""

from scripts.ui_test_helpers import select_view
from unittest.mock import patch
import pytest
from streamlit.testing.v1 import AppTest
from drivedna_offline.simulation.common import ROOT,write_json


def test_empty_context_page_never_connects(tmp_path,monkeypatch):
    import drivedna_offline.contextual.page as module
    monkeypatch.setattr(module,'REPORTS',tmp_path/'archives')
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'db.sqlite3'))
    with patch('drivedna_offline.simulation.runner.connect',side_effect=AssertionError('UI connected')) as connect:
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
        select_view(app, '情境驾驶');app.run()
        assert not app.exception and not app.error
        assert '尚无评价归档' in app.info[0].value
        connect.assert_not_called()


def test_unexecuted_archive_visible_without_runtime(tmp_path,monkeypatch):
    import drivedna_offline.contextual.page as module
    monkeypatch.setattr(module,'REPORTS',tmp_path/'archives');monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'db.sqlite3'))
    write_json(tmp_path/'archives/fixture/evaluation.json',{'stage':'fixture','phase':'fault','status':'failed','actual_runs':0,'planned_runs':1,'activation':'none',
        'reports':[{'case_id':'fixture','repeat':1,'mode':'uniform','status':'not_executed','end_reason':'synthetic connection failure','run_id':'fixture',
                    'metrics':{},'behavior':{},'checks':{}}],'pairs':[]})
    with patch('drivedna_offline.simulation.runner.run_one',side_effect=AssertionError('UI ran simulation')) as run:
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
        select_view(app, '情境驾驶');app.run()
        assert not app.exception and not app.error
        assert '未执行' in app.dataframe[0].value['状态'].tolist()
        run.assert_not_called()


@pytest.mark.parametrize(('actual_runs','status','show_notice'),[
    (1,'passed',False),(1,'failed',False),(0,'not_executed',True),
])
def test_personal_run_supersedes_old_not_executed_notice(tmp_path,monkeypatch,actual_runs,status,show_notice):
    import drivedna_offline.contextual.page as module
    archive=tmp_path/'archives'
    monkeypatch.setattr(module,'REPORTS',archive)
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'db.sqlite3'))
    write_json(archive/'personal_not_executed.json',{'status':'not_executed'})
    write_json(archive/'synthetic_personal/evaluation.json',{
        'source_kind':'synthetic_fixture','stage':'personal','phase':'formal','status':status,
        'actual_runs':actual_runs,'planned_runs':1,'activation':'none','pairs':[],
        'reports':[{'case_id':'fixture','repeat':1,'mode':'context_personal','status':status,
            'end_reason':'synthetic fixture','run_id':'fixture','metrics':{},'behavior':{},'checks':{}}],
    })
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
    select_view(app, '情境驾驶')
    assert not app.exception
    if status == 'failed':
        assert any('本次运行未通过' in error.value for error in app.error)
    else:
        assert not app.error
    assert any('个人正式对照未执行' in warning.value for warning in app.warning) is show_notice
