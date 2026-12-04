"""Current navigation and browser upgrades use isolated synthetic state."""
from unittest.mock import patch
import pytest
from streamlit.testing.v1 import AppTest
from drivedna_offline.pipeline import PROJECT_ROOT
from drivedna_offline.ui.navigation import migrate_state
from scripts.ui_test_helpers import select_view


def test_four_primary_pages_and_real_import_default(tmp_path,monkeypatch):
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'db.sqlite3'))
    with patch('drivedna_offline.pipeline.load_demo',side_effect=AssertionError('No implicit synthetic data')):
        app=AppTest.from_file(str(PROJECT_ROOT/'app.py'),default_timeout=20).run()
        assert not app.exception and not app.error
        assert app.radio(key='workspace_mode').options==['驾驶画像','情境驾驶','反馈与成长','实验报告']
        assert app.radio(key='profile_view').value=='导入驾驶记录'
        assert app.radio(key='input_mode').options==['本地 index.csv','上传 CSV']
        assert app.text_input(key='index_path').value=='data/raw/drivedna_sample/index.csv'
        assert not app.metric


@pytest.mark.parametrize(('legacy','main','sub'),[
    ('已保存画像','驾驶画像','已保存画像'),
    ('训练结果','实验报告','共享模型训练'),
    ('第五轮对照','实验报告','历史个性化对照'),
])
def test_old_session_route_migrates_without_changing_identity(legacy,main,sub):
    state={'workspace_mode':legacy,'saved_user':'fixture_user','history_version':3}
    migrate_state(state,True)
    assert state['workspace_mode']==main
    assert state['profile_view' if main=='驾驶画像' else 'report_view']==sub
    assert state['saved_user']=='fixture_user' and state['history_version']==3


def test_demo_is_an_explicit_secondary_action(tmp_path,monkeypatch):
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'db.sqlite3'))
    app=AppTest.from_file(str(PROJECT_ROOT/'app.py'),default_timeout=20).run()
    select_view(app,'合成数据演示')
    assert not app.exception and not app.error
    assert app.radio(key='workspace_mode').value=='实验报告'
    assert app.radio(key='report_group').value=='演示与测试'
    assert any('合成测试夹具' in warning.value for warning in app.warning)
    assert app.button(key='save_profile')
