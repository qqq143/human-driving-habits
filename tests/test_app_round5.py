"""The fifth-round workspace is strictly an archive reader."""

from scripts.ui_test_helpers import select_view
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from drivedna_offline.pipeline import PROJECT_ROOT


def test_empty_round5_workspace_does_not_connect_or_execute(tmp_path,monkeypatch):
    from drivedna_offline.round5 import page as viewer
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'profiles.sqlite3'))
    monkeypatch.setattr(viewer,'OUTPUT',tmp_path/'no_studies')
    with patch('drivedna_offline.round5.experiment.prepare_pairs',side_effect=AssertionError('read-only')) as prepare, patch('drivedna_offline.simulation.runner.connect',side_effect=AssertionError('read-only')) as connect:
        page=AppTest.from_file(str(PROJECT_ROOT/'app.py'),default_timeout=20).run()
        select_view(page, '第五轮对照')
        page.run()
        assert not page.error and not page.exception and len(page.button)==0
        assert any('未执行' in msg.value for msg in page.info)
        prepare.assert_not_called();connect.assert_not_called()
