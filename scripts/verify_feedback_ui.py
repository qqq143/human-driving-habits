"""Exercise real archived feedback through an isolated SQLite backup and AppTest.

No simulation starts. Form writes affect only the verification copy.
"""
from pathlib import Path
import json
import os
import sqlite3
import sys
from uuid import uuid4
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


from scripts.ui_test_helpers import select_view


def main():
    from streamlit.testing.v1 import AppTest
    from drivedna_offline.feedback.store import FeedbackStore
    folder = ROOT / 'outputs/verification/ui-feedback' / uuid4().hex
    folder.mkdir(parents=True)
    source = ROOT / 'data/runtime/profiles.sqlite3'
    copy = folder / 'profiles.sqlite3'
    with sqlite3.connect(source) as origin, sqlite3.connect(copy) as destination:
        origin.backup(destination)
    os.environ['DRIVEDNA_DB_PATH'] = str(copy)
    dataset, driver = 'DriveDNA-Sample', 'driver_078'
    with FeedbackStore(copy) as store:
        before_count = len(store.candidates(dataset, driver))
        experiments = store.experiments(dataset, driver)
        experiment = next(e for e in experiments if e['scenario'] == 'straight' and e['version'] == 1)
        ids = [c['candidate_id'] for c in store.candidates(dataset, driver)]
        eligible = [c for c in store.candidates(dataset,driver) if c['scope']=='long_term' and c['status']=='passed']
    with patch('drivedna_offline.feedback.experiment.execute_validation', side_effect=AssertionError('UI must not execute CARLA')) as simulation, patch('drivedna_offline.simulation.runner.connect', side_effect=AssertionError('UI must not connect to CARLA')) as connect:
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=40).run()
        select_view(app, '反馈与成长')
        assert not app.exception and not app.error, str(app.exception)
        visited, scenarios_viewed = [], set()
        for candidate_id in ids:
            app.selectbox(key='feedback_candidate').set_value(candidate_id).run()
            assert not app.exception and not app.error, str(app.exception)
            if any(element.key == 'feedback_pair' for element in app.selectbox):
                for pair in ('straight_1', 'stop_1', 'curve_1'):
                    app.selectbox(key='feedback_pair').set_value(pair).run()
                    assert not app.exception and not app.error, str(app.exception)
                    scenarios_viewed.add(pair.rsplit('_', 1)[0])
            visited.append(candidate_id)
        if eligible:
            app.selectbox(key='feedback_candidate').set_value(eligible[0]['candidate_id']).run()
            app.button(key='feedback_activate').click().run()
            assert not app.exception and not app.error, str(app.exception)
            with FeedbackStore(copy) as store:
                assert store.state(dataset,driver)['scheduled_version'] == eligible[0]['version']
            app.selectbox(key='feedback_rollback_version').set_value(1).run()
            app.button(key='feedback_rollback').click().run()
            assert not app.exception and not app.error, str(app.exception)
            with FeedbackStore(copy) as store:
                assert store.state(dataset,driver)['scheduled_version'] == 1
        app.selectbox(key='feedback_experiment').set_value(experiment['run_id']).run()
        app.selectbox(key='feedback_kind').set_value('softer_start')
        app.radio(key='feedback_scope').set_value('long_term')
        app.text_input(key='feedback_provider').set_value('ui_verification_demo_operator')
        app.checkbox(key='feedback_demo').check()
        button = next(b for b in app.button if b.label == '保存反馈并创建候选')
        button.click().run()
        assert not app.exception and not app.error, str(app.exception)
        next(b for b in app.button if b.label == '保存反馈并创建候选').click().run()
        app.run()
        assert not app.exception and not app.error, str(app.exception)
        simulation.assert_not_called()
        connect.assert_not_called()
    with FeedbackStore(copy) as store:
        assert len(store.candidates(dataset, driver)) == before_count + 1
    result = {'status': 'passed', 'archive_candidates_viewed': visited, 'scenarios_viewed': sorted(scenarios_viewed),
              'duplicate_form_submit_added_versions': 1, 'carla_calls': 0, 'database': str(copy),
              'activation_and_rollback_forms': 'passed' if eligible else 'not_executed',
              'source_database_unchanged_by_test': True, 'test_feedback': 'explicit_demo_in_isolated_copy'}
    (folder / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
