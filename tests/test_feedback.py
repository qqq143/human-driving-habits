"""Synthetic fixtures and mocked validation only; never CARLA acceptance evidence."""
from copy import deepcopy
import json
import sqlite3
from types import SimpleNamespace

import pytest

from drivedna_offline.feedback.store import FeedbackStore
from drivedna_offline.feedback.store import strict_json_valid
from drivedna_offline.feedback.policy import adjust, defaults, protocol, FeedbackPlanner
from drivedna_offline.feedback.evaluate import statistics, pair_result, evaluate
from drivedna_offline.feedback.experiment import prepare_validation, execute_validation
from drivedna_offline.memory import ProfileStore
from drivedna_offline.pipeline import analyze_drives, load_demo
from drivedna_offline.simulation.common import load_config, write_json, file_digest, dumps
from drivedna_offline.simulation.personalization import ReferencePlanner, apply_emergency_override


@pytest.fixture
def memory(tmp_path):
    bundle = analyze_drives(load_demo()).profiles
    with ProfileStore(tmp_path / 'feedback.sqlite3') as profiles:
        record = profiles.save_profile(bundle['drivers'][0], analysis=bundle['analysis']).record
    dataset, driver = record['dataset_id'], record['driver_id']
    store = FeedbackStore(tmp_path / 'feedback.sqlite3')
    config = load_config()
    # Mock a baseline authorization. These synthetic rows are NOT real run evidence.
    root = {'version': 1, 'config': config, 'policy': defaults(config), 'source_kind': 'carla_simulation', 'test_fixture': True}
    with store.transaction():
        store.conn.execute('INSERT INTO feedback_roots VALUES(?,?,?,?)', (dataset, driver, 1, dumps(root)))
        store.conn.execute('INSERT INTO feedback_state VALUES(?,?,1,NULL)', (dataset, driver))
        for scene in config['scenarios']:
            path = tmp_path / (scene + '.json')
            write_json(path, {'synthetic_fixture': True, 'scenario': scene})
            store.conn.execute('INSERT INTO feedback_experiments VALUES(?,?,?,?,?,?,?)', (scene, dataset, driver, 1, scene, str(path), file_digest(path)))
    yield store, dataset, driver
    store.conn.close()


def submit(memory, **kwargs):
    store, dataset, driver = memory
    args = dict(dataset_id=dataset, driver_id=driver, base_version=1, run_id='straight', kind='softer_start',
                scenario='straight', scope='long_term', provider='synthetic_operator', source='synthetic_test_fixture',
                provider_role='demo', idempotency_key='feedback-1')
    args.update(kwargs)
    return store.submit(**args)


def allow_mock_candidate(monkeypatch, store):
    # Unit-test authorization substitution only, never persisted as a real pass.
    monkeypatch.setattr(store, '_validated', lambda candidate: None)


def test_candidate_preserves_observations_and_does_not_activate(memory):
    store, dataset, driver = memory
    old = store.profile(dataset, driver, 1)
    candidate = submit(memory)
    new = store.profile(dataset, driver, 2)
    assert new['profile']['observed_statistics'] == old['profile']['observed_statistics']
    assert new['profile']['evidence'] == old['profile']['evidence']
    assert candidate['status'] == 'pending_validation' and candidate['version'] == 2
    assert store.state(dataset, driver)['active_version'] == 1
    with ProfileStore(store.path) as profiles:
        assert profiles.get_current(dataset, driver)['version'] == 1
    with pytest.raises(ValueError, match='pending or failed'):
        store.schedule(dataset, driver, 2, 'test_operator')


def test_duplicate_feedback_and_key_conflict(memory):
    a, b = submit(memory), submit(memory)
    assert a['candidate_id'] == b['candidate_id'] and a['after'] == b['after']
    assert len(memory[0].candidates(*memory[1:])) == 1
    with pytest.raises(ValueError, match='Idempotency'):
        submit(memory, provider='another_operator')


def test_atomic_failed_candidate_write_rolls_back_profile_and_feedback(memory):
    store, dataset, driver = memory
    store.conn.execute("CREATE TRIGGER fail_feedback BEFORE INSERT ON feedback_candidates BEGIN SELECT RAISE(ABORT,'injected failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        submit(memory)
    assert not store.candidates(dataset, driver)
    assert store.conn.execute('SELECT COUNT(*) FROM feedback_records').fetchone()[0] == 0
    assert store.conn.execute('SELECT MAX(version) FROM profile_versions WHERE dataset_id=? AND driver_id=?', (dataset, driver)).fetchone()[0] == 1


def test_activation_next_boundary_rollback_and_non_reused_versions(memory, monkeypatch):
    store, dataset, driver = memory
    submit(memory)
    allow_mock_candidate(monkeypatch, store)
    store.schedule(dataset, driver, 2, 'synthetic_operator')
    assert store.state(dataset, driver)['active_version'] == 1
    first = store.begin_trip(dataset, driver, 'straight', 'trip-1', load_config())
    assert first['profile_version'] == 2 and store.state(dataset, driver)['active_version'] == 2
    store.schedule(dataset, driver, 1, 'synthetic_operator')
    assert store.get_trip('trip-1')['payload'] == first
    store.end_trip('trip-1')
    second = store.begin_trip(dataset, driver, 'curve', 'trip-2', load_config())
    assert second['profile_version'] == 1
    assert submit(memory, idempotency_key='feedback-2')['version'] == 3
    assert len(store.candidates(dataset, driver)) == 2


def test_activation_and_history_transaction_failure(memory, monkeypatch):
    store, dataset, driver = memory
    submit(memory)
    allow_mock_candidate(monkeypatch, store)
    store.schedule(dataset, driver, 2, 'test')
    store.conn.execute("CREATE TRIGGER fail_history BEFORE INSERT ON feedback_history WHEN NEW.event='activation_effective' BEGIN SELECT RAISE(ABORT,'injected'); END")
    with pytest.raises(sqlite3.IntegrityError):
        store.begin_trip(dataset, driver, 'straight', 'failed-boundary', load_config())
    assert store.state(dataset, driver)['active_version'] == 1
    assert store.state(dataset, driver)['scheduled_version'] == 2
    assert store.get_trip('failed-boundary') is None


def test_restart_preserves_candidate_feedback_and_scheduled_version(memory, monkeypatch):
    store, dataset, driver = memory
    candidate = submit(memory)
    allow_mock_candidate(monkeypatch, store)
    store.schedule(dataset, driver, 2, 'test')
    with FeedbackStore(store.path) as reopened:
        assert reopened.candidate(candidate['candidate_id'])['after'] == candidate['after']
        assert reopened.state(dataset, driver)['scheduled_version'] == 2
        assert len(reopened.history(dataset, driver)) == 2


def test_temporary_lifetime_scope_and_no_long_term_version(memory, monkeypatch):
    store, dataset, driver = memory
    candidate = submit(memory, scope='temporary', trip_id='only-trip')
    assert candidate['version'] is None
    with pytest.raises(ValueError, match='pending or failed'):
        store.begin_trip(dataset, driver, 'straight', 'only-trip', load_config())
    allow_mock_candidate(monkeypatch, store)
    unrelated = store.begin_trip(dataset, driver, 'curve', 'other-trip', load_config())
    assert unrelated['temporary_candidate_id'] is None
    with pytest.raises(ValueError, match='different scene'):
        store.begin_trip(dataset, driver, 'curve', 'only-trip', load_config())
    active = store.begin_trip(dataset, driver, 'straight', 'only-trip', load_config())
    assert active['temporary_candidate_id'] == candidate['candidate_id']
    store.end_trip('only-trip', 'interrupted')
    assert store.get_trip('only-trip')['status'] == 'interrupted'
    with pytest.raises(ValueError, match='single use'):
        store.begin_trip(dataset, driver, 'straight', 'only-trip', load_config())
    later = store.begin_trip(dataset, driver, 'straight', 'later-trip', load_config())
    assert later['temporary_candidate_id'] is None and later['after'] == defaults(load_config())
    assert store.state(dataset, driver)['active_version'] == 1


def test_expired_temporary_and_started_trip_rejected(memory, monkeypatch):
    store, dataset, driver = memory
    submit(memory, scope='temporary', trip_id='expired-trip')
    allow_mock_candidate(monkeypatch, store)
    original = store.candidates
    def expired(*args):
        values = original(*args)
        values[0]['expires_at_utc'] = '2000-01-01T00:00:00+00:00'
        return values
    monkeypatch.setattr(store, 'candidates', expired)
    with pytest.raises(ValueError, match='expired'):
        store.begin_trip(dataset, driver, 'straight', 'expired-trip', load_config())
    store.begin_trip(dataset, driver, 'straight', 'already-running', load_config())
    with pytest.raises(ValueError, match='precede'):
        submit(memory, idempotency_key='late', scope='temporary', trip_id='already-running')


@pytest.mark.parametrize('override', [{'driver_id':'wrong_driver'}, {'dataset_id':'different_source'}, {'scenario':'curve'}, {'base_version':999}])
def test_user_source_version_scene_isolation(memory, override):
    with pytest.raises(ValueError):
        submit(memory, **override)
    assert not memory[0].candidates(*memory[1:])


@pytest.mark.parametrize('kind,scene', [('softer_start','straight'),('smoother_deceleration','stop'),('slower_curve','curve')])
def test_bounded_rules_and_scenario_isolation(kind, scene):
    before = defaults(load_config())
    after, changes = adjust(before, kind, scene, protocol())
    assert all(after[s] == before[s] for s in before if s != scene)
    for change in changes:
        assert change['rule']['minimum'] <= change['adopted'] <= change['rule']['maximum']
    for _ in range(30):
        after, changes = adjust(after, kind, scene, protocol())
    assert all(change['limitation'] == 'clamped_to_engineering_bounds' for change in changes)


def test_transition_is_smooth_and_emergency_brake_has_priority():
    config = load_config()
    before = defaults(config)
    after, _ = adjust(before, 'slower_curve', 'curve', protocol())
    planner = FeedbackPlanner(config, 'curve', before, after, 2.0)
    values = []
    for index in range(45):
        planner.step(index * .05, 50)
        values.append(planner.parameters['cruise_speed_mps'])
    assert values[0] == 4 and values[-1] == pytest.approx(3.4)
    assert all(0 <= a-b < .025 for a,b in zip(values,values[1:]))
    assert planner.step(2.3,0,emergency=True) == 0
    control = apply_emergency_override(SimpleNamespace(throttle=.5,brake=.1), 'forced')
    assert control.throttle == 0 and control.brake == 1


@pytest.mark.parametrize('scene', ['straight','stop','curve'])
def test_unmodified_feedback_policy_exactly_matches_round5(scene):
    config = load_config()
    params = defaults(config)
    a = ReferencePlanner(config, scene)
    b = FeedbackPlanner(config, scene, params, params, 2)
    for i in range(600):
        elapsed, remaining = i*.05, max(0,45-i*.1)
        assert a.step(elapsed,remaining) == b.step(elapsed,remaining)
        assert a.acceleration == b.acceleration


def test_missing_metrics_and_emergencies_never_become_zero_conclusions():
    empty = statistics([],None,.05)
    assert all(v['value'] is None and v['n'] == 0 for v in empty.values())
    rows = [dict(elapsed_s=2,quality='frame_or_time_gap',acceleration_mps2=1,jerk_mps3=2,speed_mps=2,route_station_m=10)]
    assert statistics(rows,{'goal_station_m':20},.05)['start_acceleration_p90_mps2']['value'] is None


def test_connection_failure_keeps_candidate_pending_and_logs(memory, monkeypatch, tmp_path):
    import drivedna_offline.simulation.cli as simulation_cli
    import drivedna_offline.feedback.experiment as experiment
    from drivedna_offline.simulation.session import TickLease
    monkeypatch.setattr(experiment, 'TickLease', lambda host,port: TickLease(host,port,tmp_path/'isolated-locks'))
    candidate = submit(memory)
    monkeypatch.setattr(simulation_cli, 'connect', lambda config: (_ for _ in ()).throw(RuntimeError('synthetic connection failure')))
    folder, suite = prepare_validation(memory[0], candidate['candidate_id'], tmp_path/'runs')
    result = execute_validation(folder,suite)
    assert result['status'] == 'pending_validation' and len(result['runs']) == 18
    assert all(r['status'] == 'not_executed' for r in result['runs'])
    memory[0].record_evaluation(folder)
    assert memory[0].candidate(candidate['candidate_id'])['status'] == 'pending_validation'
    assert result['independent_test_used'] is False


def test_unimproved_result_fails_instead_of_declaring_success(memory):
    candidate = submit(memory)
    metric = {'runtime_simulation_s':10,'lateral_max_abs_m':.1,'stop_position_error_m':None,'jerk_p95_abs_mps3':1}
    report = dict(status='passed',scenario='straight',run_id='synthetic',repeat=1,pair_id='synthetic',metrics=metric,
        initial_state={k:0.0 for k in ('x_m','y_m','z_m','yaw_deg','vx_mps','vy_mps','vz_mps','speed_mps')})
    for key in ('map','vehicle','seed','route_id','config','software','shared_safety','feedback_context'):
        report[key] = {'synthetic':True}
    rows = [dict(elapsed_s=1+i*.05,quality='valid',acceleration_mps2=1,jerk_mps3=1,speed_mps=3,route_station_m=10) for i in range(40)]
    result = pair_result((report,rows,{'goal_station_m':50}),(deepcopy(report),rows,{'goal_station_m':50}),candidate)
    assert result['relative_improvement'] == 0 and not result['passed']
    assert 'requested_metric_not_improved_by_predeclared_threshold' in result['failed_checks']


@pytest.mark.parametrize('value,expected', [('{"x":null}',1), ('[1,2]',1), ('{"x":NaN}',0), ('{"x":Infinity}',0), ('{broken}',0), (None,0)])
def test_python38_json1_compatibility_is_strict(value,expected):
    assert strict_json_valid(value) == expected


def test_python38_runtime_can_write_feedback_receipts_and_trip_events(memory):
    import subprocess
    from pathlib import Path
    runtime = Path(__file__).resolve().parents[1] / '.venv-carla-0915/Scripts/python.exe'
    if not runtime.is_file():
        pytest.skip('Separate CARLA Python is not installed on this host')
    store, dataset, driver = memory
    code = "from drivedna_offline.feedback.store import FeedbackStore; import sys; s=FeedbackStore(sys.argv[1],initialize_profiles=False); s.schedule(sys.argv[2],sys.argv[3],1,'synthetic_json1_probe'); print(s.state(sys.argv[2],sys.argv[3])['scheduled_version'])"
    result = subprocess.run([str(runtime),'-c',code,str(store.path),dataset,driver],capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '1'


def test_restart_restores_effective_version_and_immutable_running_snapshot(memory, monkeypatch):
    store, dataset, driver = memory
    submit(memory)
    allow_mock_candidate(monkeypatch, store)
    store.schedule(dataset, driver, 2, 'synthetic_operator')
    frozen = store.begin_trip(dataset, driver, 'straight', 'restart-trip', load_config())
    with FeedbackStore(store.path) as reopened:
        assert reopened.state(dataset, driver)['active_version'] == 2
        assert reopened.get_trip('restart-trip')['payload'] == frozen
        reopened.schedule(dataset, driver, 1, 'synthetic_operator')
        assert reopened.get_trip('restart-trip')['payload'] == frozen
        reopened.end_trip('restart-trip', 'abandoned')
        assert reopened.get_trip('restart-trip')['status'] == 'abandoned'


def test_offline_view_pointer_does_not_authorize_unvalidated_preference(memory):
    store, dataset, driver = memory
    submit(memory)
    with ProfileStore(store.path) as offline:
        offline.set_current(dataset, driver, 2)
    assert store.state(dataset, driver)['active_version'] == 1
    with pytest.raises(ValueError, match='pending or failed'):
        store.schedule(dataset, driver, 2, 'synthetic_operator')


def test_evaluation_receipt_tampering_and_mock_sources_are_rejected(tmp_path):
    from drivedna_offline.feedback.evaluate import verify_receipt
    from drivedna_offline.simulation.common import digest
    value = {'status':'passed','source_kind':'synthetic_fixture','artifact_sha256':{}}
    value['content_hash'] = digest(value)
    write_json(tmp_path/'evaluation.json',value)
    with pytest.raises(ValueError, match='Actual CARLA'):
        verify_receipt(tmp_path)
    value['source_kind'] = 'carla_simulation'
    write_json(tmp_path/'evaluation.json',value)
    with pytest.raises(ValueError, match='content hash'):
        verify_receipt(tmp_path)


def test_temporary_trip_reservation_cannot_be_consumed_by_another_user(memory):
    store, dataset, driver = memory
    submit(memory, scope='temporary', trip_id='reserved-id')
    with pytest.raises(ValueError, match='another user'):
        store.begin_trip('another_source','another_driver','straight','reserved-id',load_config())


def test_concurrent_duplicate_feedback_creates_one_version(memory):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    store, dataset, driver = memory
    barrier = Barrier(2)
    def attempt():
        with FeedbackStore(store.path) as worker:
            barrier.wait(timeout=10)
            return submit((worker,dataset,driver))['candidate_id']
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))
    assert results[0] == results[1]
    assert len(store.candidates(dataset,driver)) == 1
