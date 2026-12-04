"""Synthetic archived fixtures verify that viewing never executes CARLA."""

from scripts.ui_test_helpers import select_view

from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from drivedna_offline.pipeline import PROJECT_ROOT
from drivedna_offline.simulation.common import write_json


def test_empty_simulation_page_is_read_only(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIVEDNA_DB_PATH", str(tmp_path / "profiles.sqlite3"))
    monkeypatch.setenv("DRIVEDNA_SIMULATION_DIR", str(tmp_path / "simulation"))
    page = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    with patch("drivedna_offline.simulation.runner.connect", side_effect=AssertionError("UI must not connect")) as connect:
        select_view(page, "仿真实验")
        page.run()
        assert not page.error and not page.exception
        assert any("未执行" in item.value for item in page.info)
        assert len(page.button) == 0
        connect.assert_not_called()


def test_archived_failure_visible_without_carla_or_new_run(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIVEDNA_DB_PATH", str(tmp_path / "profiles.sqlite3"))
    archive = tmp_path / "simulation"
    monkeypatch.setenv("DRIVEDNA_SIMULATION_DIR", str(archive))
    path = archive / "synthetic_suite/runs/synthetic_run/report.json"
    write_json(path, {"suite_id": "synthetic_suite", "run_id": "synthetic_run", "scenario": "straight", "repeat": 1,
                      "phase": "verification_fault", "source_kind": "synthetic_fixture", "status": "failed",
                      "error": "TEST FIXTURE: injected failure", "end_reason": "interrupted", "metrics": {"route_completion": 0.2}})
    page = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    with patch("drivedna_offline.simulation.runner.run_one", side_effect=AssertionError("UI must not run")) as run:
        select_view(page, "仿真实验")
        page.run()
        assert not page.error and not page.exception
        assert any("TEST FIXTURE" in item.value for item in page.warning)
        assert any("测试夹具" in item.value for item in page.warning)
        assert len(list(archive.glob("*/runs/*/report.json"))) == 1
        run.assert_not_called()
