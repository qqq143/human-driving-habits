"""Streamlit script execution and key interaction smoke tests."""

from streamlit.testing.v1 import AppTest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import pytest

from drivedna_offline.pipeline import PROJECT_ROOT, load_demo
from scripts.ui_test_helpers import select_view


@pytest.fixture(autouse=True)
def isolated_profile_database(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIVEDNA_DB_PATH", str(tmp_path / "app-profiles.sqlite3"))


def test_demo_page_and_driver_session_switching():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    select_view(app, "合成数据演示")
    assert not app.exception
    assert not app.error
    assert "合成测试夹具" in app.warning[0].value
    assert [metric.value for metric in app.metric] == ["120", "108", "12", "5"]
    assert len(app.selectbox(key="selected_session").options) == 2
    app.selectbox(key="selected_session").select("fixture_drive_002").run()
    assert not app.exception
    assert not app.error
    driver_choices = app.selectbox(key="selected_driver").options
    app.selectbox(key="selected_driver").select(driver_choices[1]).run()
    assert len(app.selectbox(key="selected_session").options) == 1
    assert not app.exception
    assert not app.error


def test_upload_mode_starts_without_invented_identity_or_profile():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    app.radio(key="input_mode").set_value("上传 CSV").run()
    assert not app.exception
    assert not app.error
    assert len(app.metric) == 0
    assert app.button[0].disabled


def test_local_index_failure_has_actionable_message():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    app.radio(key="input_mode").set_value("本地 index.csv").run()
    app.text_input(key="index_path").set_value("data/raw/drivedna_sample/missing-index.csv")
    app.button[0].click().run()
    assert not app.exception
    assert "无法分析这些数据" in app.error[0].value
    assert len(app.metric) == 0


def test_local_index_success_and_failed_reimport_clears_old_profile():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    app.radio(key="input_mode").set_value("本地 index.csv").run()
    app.text_input(key="index_path").set_value("fixtures/drivedna_sample/index.csv")
    app.checkbox[0].check()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert [metric.value for metric in app.metric] == ["120", "108", "12", "5"]
    app.text_input(key="index_path").set_value("data/raw/drivedna_sample/missing-index.csv")
    app.button[0].click().run()
    assert not app.exception
    assert app.error
    assert len(app.metric) == 0


def test_uploaded_csv_requires_identity_then_renders_profile():
    upload = BytesIO(Path(load_demo()[0].metadata["source_ref"]).read_bytes())
    upload.name = "uploaded-trip.csv"
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    with patch("streamlit.file_uploader", return_value=[upload]):
        app.radio(key="input_mode").set_value("上传 CSV").run()
        app.button[0].click().run()
        assert not app.exception
        assert app.error
        assert len(app.metric) == 0
        app.text_input(key="driver_0_uploaded-trip.csv").set_value("test-driver")
        app.text_input(key="session_0_uploaded-trip.csv").set_value("test-trip")
        app.checkbox[0].check()
        app.button[0].click().run()
        assert not app.exception
        assert not app.error
        assert [metric.value for metric in app.metric] == ["120", "108", "12", "5"]


def test_uploaded_legacy_csv_displays_raw_signal_and_empty_human_statistics():
    upload = BytesIO((PROJECT_ROOT / "fixtures/drivedna_sample/legacy/synthetic_legacy.csv").read_bytes())
    upload.name = "legacy.csv"
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    with patch("streamlit.file_uploader", return_value=[upload]):
        app.radio(key="input_mode").set_value("上传 CSV").run()
        app.text_input(key="driver_0_legacy.csv").set_value("legacy-driver")
        app.text_input(key="session_0_legacy.csv").set_value("legacy-trip")
        app.checkbox[0].check()
        app.button[0].click().run()
        assert not app.exception
        assert not app.error
        assert [metric.value for metric in app.metric] == ["40", "0", "40", "0"]
        assert any("no_valid_human_samples" in item.value for item in app.markdown)
