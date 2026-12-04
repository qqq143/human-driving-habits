"""The prediction workspace must never train or open test targets on refresh."""

from scripts.ui_test_helpers import select_view
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from drivedna_offline.simulation.common import ROOT


def test_prediction_page_does_not_train_or_evaluate(tmp_path,monkeypatch):
    from drivedna_offline.prediction import page
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'ui.sqlite3'))
    monkeypatch.setattr(page,'REPORTS',tmp_path/'empty')
    with patch('drivedna_offline.prediction.pipeline.train',side_effect=AssertionError('read-only')) as train, patch('drivedna_offline.prediction.pipeline.evaluate',side_effect=AssertionError('read-only')) as evaluate:
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=20).run()
        select_view(app, '行为预测')
        app.run()
        assert not app.error and not app.exception
        train.assert_not_called(); evaluate.assert_not_called()
