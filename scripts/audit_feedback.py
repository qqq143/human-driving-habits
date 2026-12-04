"""Audit archived evidence and SQLite lineage without any CARLA control calls."""
from pathlib import Path
from collections import Counter
import json
from uuid import uuid4

from drivedna_offline.feedback.store import FeedbackStore
from drivedna_offline.feedback.evaluate import evaluate, verify_receipt
from drivedna_offline.feedback.policy import OUTPUT, verify_code
from drivedna_offline.simulation.common import ROOT, file_digest, read_json, utc_now, write_json
from drivedna_offline.simulation.report import load_run
from drivedna_offline.round8.data import archived_source_path


def main():
    study = ROOT / 'reports/round5/20261105T093452.525536Z_7bfad31d'
    manifest = read_json(study/'source_manifest.json')
    assert file_digest(manifest['index_path']) == manifest['index_sha256']
    raw = []
    for entry in manifest['entries']:
        path = archived_source_path(entry, Path(manifest['index_path']).parent)
        raw.append({'trip':entry['session_id'],'sha256':entry['sha256'],'source_path':str(path),'unchanged':True})
    summaries, all_runs = [], []
    with FeedbackStore() as store:
        original = store.profile('DriveDNA-Sample','driver_078',1)
        old = read_json(study/'sqlite_candidate.json')
        assert original['content_hash'] == old['content_hash']
        observed = original['profile']['observed_statistics']
        candidates = store.candidates('DriveDNA-Sample','driver_078')
        for candidate in candidates:
            if candidate['version'] is not None:
                record = store.profile('DriveDNA-Sample','driver_078',candidate['version'])
                assert record['profile']['observed_statistics'] == observed
                assert record['profile']['evidence'] == original['profile']['evidence']
            assert candidate['public_driver_endorsement'] is False and candidate['demo_feedback'] is True
            if candidate['evaluation']:
                folder = Path(candidate['evaluation']['path']).parent
                result = evaluate(folder)
                assert read_json(folder/'evaluation.json') == result
                if result['status'] == 'passed':
                    verify_receipt(folder)
                    verify_code(result['software_sources'])
                assert result['independent_test_used'] is False
                assert len(result['runs']) == 18
                summaries.append({'version':candidate['version'],'candidate_id':candidate['candidate_id'],'kind':candidate['kind'],
                    'scope':candidate['scope'],'status':result['status'],'suite':str(folder),
                    'target_pairs':[p for p in result['pairs'] if p['target_scene']]})
                all_runs.extend(result['runs'])
        state = store.state('DriveDNA-Sample','driver_078')
        history = store.history('DriveDNA-Sample','driver_078')
        trips = [dict(row,payload=json.loads(row['payload'])) for row in store.conn.execute('SELECT * FROM feedback_trips ORDER BY rowid')]
        assert all(t['status'] != 'running' for t in trips)
        assert state['active_version'] == 1 and state['scheduled_version'] is None
        versions = [r[0] for r in store.conn.execute('SELECT version FROM profile_versions WHERE dataset_id=? AND driver_id=? ORDER BY version',('DriveDNA-Sample','driver_078'))]
        assert versions == sorted(set(versions))
    active_runs = []
    for path in sorted((OUTPUT/'active').glob('*/runs/*/report.json')):
        report, rows, route = load_run(path)
        assert report['status'] == 'passed' and report['cleanup']['success']
        assert report['metrics']['collision_event_count'] == 0 and report['metrics']['gap_count'] == 0
        context = report['feedback_context']
        trip = next(t for t in trips if t['trip_id'] == context['trip_id'])
        assert trip['payload'] == context
        comparison_candidate = next(c for c in candidates if c['kind']=='smoother_deceleration' and c['scope']=='long_term')
        reference_folder = Path(comparison_candidate['evaluation']['path']).parent
        reference_result = read_json(reference_folder/'evaluation.json')
        pair = next(p for p in reference_result['pairs'] if p['pair_id']=='stop_1')
        mode = 'after' if context['temporary_candidate_id'] or context['profile_version'] == comparison_candidate['version'] else 'before'
        _, reference_rows, _ = load_run(reference_folder/'runs'/pair[mode+'_run_id']/'report.json')
        assert len(rows) == len(reference_rows)
        differences = {}
        for field in ('x_m','y_m','speed_mps','acceleration_mps2','jerk_mps3','throttle','brake','steer'):
            values = [abs(a[field]-b[field]) for a,b in zip(rows,reference_rows) if a[field] is not None and b[field] is not None]
            differences[field] = max(values) if values else None
        assert all(v is not None and v < 1e-6 for v in differences.values())
        active_runs.append({'trip_id':context['trip_id'],'profile_version':context['profile_version'],
                           'temporary_candidate_id':context['temporary_candidate_id'],'matches_validated_mode':mode,
                           'trace_max_absolute_differences':differences,'run_id':report['run_id'],'path':str(path)})
    preflight = [load_run(path)[0] for path in (OUTPUT/'preflight').glob('*/runs/*/report.json')]
    assert len(preflight) == 3 and all(r['status']=='passed' for r in preflight)
    result = {'status':'passed','at_utc':utc_now(),'raw_files':raw,'observations_unchanged':True,'candidates':summaries,
              'validation_run_counts':dict(Counter(r['status'] for r in all_runs)), 'state':state,'profile_versions':versions,
              'trips':trips,'active_runs':active_runs,'preflight_runs':len(preflight),
              'history':history,'independent_test_reused_for_tuning':False,'all_feedback_is_operator_demo':True}
    output = ROOT/'outputs/verification/feedback_audit'/uuid4().hex/'delivery_audit.json'
    write_json(output,result)
    print(json.dumps({'audit':result['status'],'output':str(output),'validation_runs':result['validation_run_counts'],'versions':versions,
                      'completed_trips':len(trips),'active_version':state['active_version']}))


if __name__ == '__main__':
    main()
