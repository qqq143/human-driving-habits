"""Evaluation UI with isolated synthetic files and an isolated SQLite database."""

from scripts.ui_test_helpers import select_view

from streamlit.testing.v1 import AppTest

from drivedna_offline.memory.store import ProfileStore
from drivedna_offline.pipeline import PROJECT_ROOT


def test_evaluate_export_replay_and_existing_profile_remains_unchanged(tmp_path, monkeypatch):
    database = tmp_path / "profiles.sqlite3"
    monkeypatch.setenv("DRIVEDNA_DB_PATH", str(database))
    page = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    select_view(page, "合成数据演示")
    page.button(key="save_profile").click().run()
    with ProfileStore(database) as store:
        before = store.get_current("synthetic-fixture", "fixture_driver_a")
        # Use persisted identity rather than assuming demo naming conventions.
        user = store.list_users()[0]
        identity = (user["dataset_id"], user["driver_id"])
        before = store.get_current(*identity)
    select_view(page, "跨行程验证")
    assert not page.error and not page.exception
    page.button(key="run_evaluation").click().run()
    assert not page.error and not page.exception
    assert any("退化" in row.value for row in page.markdown) is False  # Speed is the initial selection.
    page.selectbox(key="evaluation_metric").select("headway_s").run()
    assert any("退化" in row.value for row in page.markdown)
    page.text_input(key="evaluation_output").set_value(str(tmp_path / "reports"))
    page.button(key="save_evaluation").click().run()
    assert not page.error and not page.exception and page.success
    report = next((tmp_path / "reports").glob("*/report.json"))
    split = report.with_name("split_manifest.json")
    page.text_input(key="evaluation_manifest").set_value(str(split)).run()
    page.button(key="run_evaluation").click().run()
    assert not page.error and not page.exception
    with ProfileStore(database) as store:
        assert store.get_current(*identity) == before
        assert len(store.list_users()) == 1 and len(store.list_versions(*identity)) == 1
    restarted = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    assert restarted.radio(key="workspace_mode").value == "驾驶画像"
    assert restarted.radio(key="profile_view").value == "已保存画像"
    assert not restarted.exception and not restarted.error


def test_changed_config_or_failed_input_clears_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIVEDNA_DB_PATH", str(tmp_path / "profiles.sqlite3"))
    page = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    select_view(page, "跨行程验证")
    page.button(key="run_evaluation").click().run()
    assert len(page.selectbox(key="evaluation_trip").options) == 2
    page.number_input(key="evaluation_holdouts").set_value(3).run()
    assert "evaluation_trip" not in [w.key for w in page.selectbox]
    page.button(key="run_evaluation").click().run()
    assert not page.exception and not page.error
    assert any("独立行程不足" in item.value for item in page.info)
    page.radio(key="evaluation_source").set_value("本地评估 index.csv").run()
    assert page.error and not page.exception
    assert "save_evaluation" not in [w.key for w in page.button]
