"""Persistence workflows through fresh Streamlit sessions, using synthetic data."""

from scripts.ui_test_helpers import select_view

from copy import deepcopy
import json
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from drivedna_offline.memory.store import ProfileStore
from drivedna_offline.pipeline import PROJECT_ROOT, analyze_drives, load_demo


@pytest.fixture
def database_path(tmp_path, monkeypatch):
    path = tmp_path / "ui-profiles.sqlite3"
    monkeypatch.setenv("DRIVEDNA_DB_PATH", str(path))
    return path


def app(demo=False):
    page = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    return select_view(page, "合成数据演示") if demo else page


def assert_healthy(page):
    assert not page.exception
    assert not page.error


def test_save_repeat_and_new_app_restores_without_loading_csv(database_path):
    page = app(demo=True)
    assert_healthy(page)
    page.button(key="save_profile").click().run()
    assert_healthy(page)
    assert any("已保存版本 v1" in item.value for item in page.success)
    page.button(key="save_profile").click().run()
    assert_healthy(page)
    assert any("未新增版本" in item.value for item in page.info)
    with ProfileStore(database_path) as store:
        assert len(store.list_users()) == 1
        user = store.list_users()[0]
        assert user["version_count"] == 1
    with patch("drivedna_offline.pipeline.load_demo", side_effect=AssertionError("CSV must not load on recovery")):
        restarted = app()
        assert_healthy(restarted)
        assert restarted.radio(key="workspace_mode").value == "驾驶画像"
        assert restarted.radio(key="profile_view").value == "已保存画像"
        assert [metric.value for metric in restarted.metric] == ["v1", "216", "2", "1"]
        assert "合成测试夹具" in restarted.warning[0].value


def test_history_preview_does_not_switch_until_clicked_and_rollback_persists(database_path):
    loaded = load_demo()
    first = analyze_drives(loaded).profiles
    second = analyze_drives(loaded[:1]).profiles
    driver = first["drivers"][0]
    identity = (driver["dataset_id"], driver["driver_id"])
    with ProfileStore(database_path) as store:
        store.save_profile(driver, analysis=first["analysis"])
        store.save_profile(second["drivers"][0], analysis=second["analysis"])
    page = app()
    assert_healthy(page)
    assert page.metric[0].value == "v2"
    page.selectbox(key="history_version").set_value(1).run()
    assert_healthy(page)
    with ProfileStore(database_path) as store:
        assert store.get_current(*identity)["version"] == 2
    page.button(key="switch_version").click().run()
    assert_healthy(page)
    assert page.metric[0].value == "v1"
    with patch("drivedna_offline.pipeline.load_demo", side_effect=AssertionError("No CSV on restart")):
        restarted = app()
        assert_healthy(restarted)
        assert restarted.metric[0].value == "v1"
    with ProfileStore(database_path) as store:
        assert len(store.list_versions(*identity)) == 2


def test_users_with_colliding_display_text_select_the_correct_identity(database_path):
    payload = analyze_drives(load_demo()).profiles
    base = payload["drivers"][0]
    identities = [("a / b", "c"), ("a", "b / c")]
    with ProfileStore(database_path) as store:
        for dataset, driver in identities:
            profile = deepcopy(base)
            profile["dataset_id"], profile["driver_id"] = dataset, driver
            for source in profile["evidence"]["sources"]:
                source["dataset_id"], source["driver_id"] = dataset, driver
            for session in profile["sessions"]:
                for source in session["evidence"]["sources"]:
                    source["dataset_id"], source["driver_id"] = dataset, driver
            store.save_profile(profile, analysis=payload["analysis"])
    page = app()
    for identity in identities:
        key = json.dumps(identity, ensure_ascii=False)
        page.selectbox(key="saved_user").select(key).run()
        assert_healthy(page)
        assert page.selectbox(key="saved_user").value == key
        assert any(f"当前用户：**{identity[1]}** · 数据来源：**{identity[0]}**" in item.value for item in page.markdown)


def test_switching_database_does_not_show_previous_users(database_path, tmp_path):
    page = app(demo=True)
    page.button(key="save_profile").click().run()
    select_view(page, "已保存画像")
    assert_healthy(page)
    assert page.metric[0].value == "v1"
    page.text_input(key="database_path").set_value(str(tmp_path / "empty.sqlite3")).run()
    assert_healthy(page)
    assert len(page.metric) == 0
    assert any("尚无画像" in item.value for item in page.info)


def test_unusable_database_keeps_csv_analysis_available(database_path):
    database_path.write_bytes(b"not a sqlite database")
    page = app(demo=True)
    assert not page.exception
    assert any("数据库不可用" in item.value for item in page.error)
    assert [metric.value for metric in page.metric] == ["120", "108", "12", "5"]
    assert not page.button
