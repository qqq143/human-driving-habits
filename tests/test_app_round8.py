"""UI refresh must only read existing archives, never train/test/open CARLA."""

from scripts.ui_test_helpers import select_view
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from drivedna_offline.round8.common import ROOT


def test_round8_empty_page_read_only(tmp_path,monkeypatch):
    from drivedna_offline.round8 import page
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'isolated.sqlite3'))
    monkeypatch.setattr(page,'REPORTS',tmp_path/'empty')
    with patch('drivedna_offline.round8.pipeline.train_shared',side_effect=AssertionError('No fit')) as fit, patch('drivedna_offline.round8.pipeline.evaluate',side_effect=AssertionError('No eval')) as evaluate:
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=25).run()
        select_view(app, '训练结果'); app.run()
        assert not app.error and not app.exception
        fit.assert_not_called(); evaluate.assert_not_called()
