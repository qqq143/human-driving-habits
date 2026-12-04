"""Read-only refresh; all test state is isolated and synthetic."""

from scripts.ui_test_helpers import select_view
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from drivedna_offline.simulation.common import ROOT
from test_feedback import memory


def test_feedback_empty_page_refresh_does_not_run_or_write_feedback(tmp_path,monkeypatch):
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'feedback.sqlite3'))
    with patch('drivedna_offline.feedback.experiment.execute_validation',side_effect=AssertionError('must be explicit CLI')) as run, patch('drivedna_offline.simulation.runner.connect',side_effect=AssertionError('no CARLA on refresh')) as connect:
        app = AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
        select_view(app, '反馈与成长')
        app.run()
        assert not app.exception and not app.error
        run.assert_not_called(); connect.assert_not_called()


def test_scope_fields_submit_isolated_preferences_and_hide_bootstrap(memory,monkeypatch):
    store,dataset,driver=memory
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(store.path))
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
    select_view(app,'反馈与成长')
    assert not app.exception and not app.error
    assert 'feedback_bootstrap' not in [button.key for button in app.button]
    assert 'feedback_trip' not in [field.key for field in app.text_input]
    app.selectbox(key='feedback_experiment').set_value('straight').run()
    app.radio(key='feedback_scope').set_value('temporary').run()
    app.text_input(key='feedback_trip').set_value('synthetic_future_trip')
    next(b for b in app.button if b.label=='保存反馈并创建候选').click().run()
    assert not app.exception and not app.error
    temporary=store.candidates(dataset,driver)[0]
    assert temporary['scope']=='temporary' and temporary['trip_id']=='synthetic_future_trip'
    app.radio(key='feedback_scope').set_value('long_term').run()
    app.button(key='feedback_new').click().run()
    assert 'feedback_trip' not in [field.key for field in app.text_input]
    next(b for b in app.button if b.label=='保存反馈并创建候选').click().run()
    assert not app.exception and not app.error
    candidates=store.candidates(dataset,driver)
    assert len(candidates)==2
    assert next(c for c in candidates if c['scope']=='long_term')['trip_id'] is None
    assert store.state(dataset,driver)['active_version']==1
    assert store.state(dataset,driver)['scheduled_version'] is None
